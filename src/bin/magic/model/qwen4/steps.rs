//! Records the pass of the exact model, and the steps its guesser shares.

use std::io;

use super::load::raw_width;
use super::{BLOCK, Before, Body, DENSE, EXPERTS, Experts, Gates, HEAD, Held, Layer, Mix, Net, PAST_WORDS, Qwen4, S, SCOUT, SCOUTS, Sizes, USED};
use crate::gpu::{Acts, Buf, Cmd, FIRST, Gpu, Heads, Input, Mat, Pipe, Pipes, Place, Quant, SECOND, Tape, Turn, WRITE, spv};
use crate::rows::{MAX_ROWS, PLACES};

/// Rows of x that matf.comp takes at a time.
const LOOSE: u32 = 4;
/// Size of the buffer in experts.glsl.
const PLAN_WORDS: usize = 8 + EXPERTS + EXPERTS * MAX_ROWS + 3 * MAX_ROWS * USED + MAX_ROWS + 4 * EXPERTS;
/// Bytes that a workgroup of swap.comp moves each way.
const PIECE: u32 = 16 << 10;
/// Blocks that a workgroup of index.comp scores.
const CHUNK: u32 = 256;

/// Blocks of a text that index.comp has room for, in units of 1024.
pub fn most_blocks(ctx: usize) -> u32 {
    ctx.div_ceil(BLOCK).div_ceil(1024) as u32
}

/// Bytes of the scores of all blocks for every row of a pass.
pub fn score_bytes(ctx: usize) -> u64 {
    MAX_ROWS as u64 * most_blocks(ctx) as u64 * 1024 * 4
}

/// What a small matrix that is not packed looks like, and the rows it takes.
#[derive(Clone, Copy, Debug)]
pub enum Loose {
    F32,
    Bf16,
    /// f32, and the rows are f16 as for the matrix cores
    Half,
}

/// Rows of a delta net's state that one workgroup keeps.
pub const ROWS_EACH: u32 = 16;

pub fn delta(gpu: &Gpu) -> io::Result<Pipe> {
    gpu.pipeline(spv!("delta"), 64, &[])
}

/// The kernels only this model has.
pub struct Extra {
    /// without and with adding the last result
    streams: [Pipe; 2],
    middle: Pipe,
    mix: Pipe,
    conv: Pipe,
    delta: Pipe,
    gnorm: Pipe,
    route: [Pipe; 2],
    hold: Pipe,
    swap: Pipe,
    blend: [Pipe; 2],
    ngram: [Pipe; 2],
    loose: Pipe,
    loose_bf16: Pipe,
    /// f32, for rows that are f16 already
    loose_half: Pipe,
    /// the steps of index.comp, and how often each runs per row
    index: [(Pipe, u32); 4],
}

impl Extra {
    pub fn new(gpu: &Gpu, ctx: usize, s: &Sizes) -> io::Result<Extra> {
        // without streams the gate of the delta nets goes through silu, not sigmoid
        let silu = s.streams == 1;
        // 64 experts each
        let (used, parts) = (s.used.max(1) as u32, (s.experts as u32 / 64).max(1));
        let pipe = |spv: &[u8], spec: &[u32]| gpu.pipeline(spv, 64, spec);
        let (streams, route, blend, index) = (spv!("streams"), spv!("route"), spv!("blend"), spv!("index"));
        let (grams, loose) = (spv!("ngram"), spv!("matf"));
        let most = most_blocks(ctx);
        Ok(Extra {
            streams: [pipe(streams, &[0, 0, 0, 512])?, pipe(streams, &[0, 1, 0, 512])?],
            middle: pipe(streams, &[1, 0, 0, 128])?,
            mix: pipe(streams, &[2, 0, 0, 512])?,
            conv: pipe(spv!("conv"), &[])?,
            delta: delta(gpu)?,
            gnorm: pipe(spv!("gnorm"), &[silu as u32])?,
            route: [pipe(route, &[0, used, parts])?, pipe(route, &[1, used, parts])?],
            hold: pipe(spv!("hold"), &[parts])?,
            swap: pipe(spv!("swap"), &[])?,
            blend: [pipe(blend, &[0, used, 0, 256])?, pipe(blend, &[1, used, 0, 512])?],
            ngram: [pipe(grams, &[0, 0, 0, 512])?, pipe(grams, &[1, 0, 0, 512])?],
            loose: pipe(loose, &[LOOSE, 0, 0, 1024])?,
            loose_bf16: pipe(loose, &[LOOSE, 1, 0, 1024])?,
            loose_half: pipe(loose, &[LOOSE, 0, 1, 1024])?,
            index: [(pipe(index, &[0, 1, 0, 64])?, 1), (pipe(index, &[1, 1, 0, 64])?, 1), (pipe(index, &[2, most, 0, 64])?, most * 1024 / CHUNK), (pipe(index, &[3, most, 0, 1024])?, 1)],
        })
    }
}

impl Extra {
    /// Finds slots for the experts in `plan` and starts to bring in those that
    /// are not there; whoever reads them has to wait with `barrier_args`.
    #[allow(clippy::too_many_arguments)]
    pub fn bring(&self, g: &Gpu, c: &Cmd, plan: &Buf, h: &Held, cells: [&Buf; 2], each: [u32; 2], found: impl FnOnce()) {
        let pieces = (each[0] + each[1]).div_ceil(PIECE);
        let [a, b, x, y] = [cells[0], cells[1], &h.first, &h.second].map(|b| b.addr);
        g.dispatch(c, self.hold, [plan.addr, h.book.addr, a, b, x, y], [each[0], each[1], h.room.slots as u32, pieces], [1, 1, 1]);
        found();
        g.barrier_args(c);
        g.dispatch_from(c, self.swap, [h.book.addr, a, b, x, y], each, &h.book, 0);
    }

    /// `t` rows of x times a small matrix that stays as it is in the file.
    #[allow(clippy::too_many_arguments)]
    pub fn loose(&self, g: &Gpu, c: &Cmd, how: Loose, [m, x, y]: [&Buf; 3], t: usize, (rows, cols): (usize, usize), stride: usize) {
        let pipe = match how {
            Loose::F32 => self.loose,
            Loose::Bf16 => self.loose_bf16,
            Loose::Half => self.loose_half,
        };
        g.dispatch(c, pipe, [m.addr, x.addr, y.addr], [cols as u32, rows as u32, cols as u32, stride as u32], [(t as u32).div_ceil(LOOSE), rows.div_ceil(64) as u32, 1]);
    }
}

/// What the steps of a pass hand to each other.
pub struct Work {
    pub x: Buf,
    normed: Buf,
    normed_h: Buf,
    low: Buf,
    low_h: Buf,
    gate: Buf,
    mixed: Buf,
    pub mixed_h: Buf,
    y: Buf,
    gates: Buf,
    q: Buf,
    att: Buf,
    att_h: Buf,
    result: Buf,
    router: Buf,
    shared: Buf,
    shared_h: Buf,
    shared_out: Buf,
    plan: Buf,
    firsts: Buf,
    firsts_h: Buf,
    seconds: Buf,
    pub table: Buf,
    key: Buf,
    value: Buf,
    wish: Buf,
    pub past: Buf,
    /// states of a delta net where the tree branches
    left: Buf,
    /// for `Index`: queries and keys, the queries turned, and the choice
    scout: Buf,
    scout_q: Buf,
    block_scores: Buf,
    picks: Buf,
}

impl Work {
    pub fn new(gpu: &Gpu, ctx: usize, s: &Sizes) -> io::Result<Work> {
        let r = MAX_ROWS;
        // what only streams and experts need stays empty without them
        let (streams, moe) = (s.streams, (s.streams > 1) as usize);
        let floats = |n: usize| gpu.buffer((r * n * 4) as u64, Place::Vram);
        let halves = |n: usize| gpu.buffer((r * n * 2) as u64, Place::Vram);
        let mapped = |n: usize| gpu.buffer((n * 4) as u64, Place::VramMapped);
        let (qd, kd, zd) = (s.nh * s.hd, s.nkv * s.hd, s.nv * HEAD);
        Ok(Work {
            x: mapped(r * streams * s.d)?,
            normed: floats(moe * S * s.d)?,
            normed_h: halves(moe * S * s.d)?,
            low: floats(moe * S * s.low_stride())?,
            low_h: halves(moe * s.low.next_multiple_of(256))?,
            gate: floats(moe * S * s.d)?,
            mixed: floats(moe * s.d)?,
            mixed_h: halves(s.d)?,
            y: floats((raw_width(s) + zd).max(2 * qd + 2 * kd))?,
            gates: floats((2 * s.nv).next_multiple_of(64))?,
            q: floats(qd.max(s.nk * HEAD))?,
            att: floats(qd.max(zd))?,
            att_h: halves(qd.max(zd))?,
            result: floats(s.d)?,
            router: floats(moe * s.scores())?,
            // without experts, gate and up of the whole feed-forward
            shared: floats(2 * s.ffn)?,
            shared_h: halves(s.wide())?,
            shared_out: floats(moe * s.d)?,
            plan: gpu.buffer((moe * PLAN_WORDS * 4) as u64, Place::Vram)?,
            // every expert may be asked for, by all rows
            firsts: floats(moe * s.experts * 2 * s.ffn)?,
            firsts_h: halves(moe * s.experts * s.wide())?,
            seconds: floats(moe * s.used * s.d)?,
            table: mapped(moe * r * s.d)?,
            key: floats(moe * S * s.d)?,
            value: floats(moe * s.d)?,
            wish: floats(moe * S)?,
            past: mapped(PAST_WORDS)?,
            left: gpu.buffer((PLACES * s.nv * HEAD * HEAD * 4) as u64, Place::Vram)?,
            scout: floats((SCOUTS + 1) * SCOUT)?,
            scout_q: floats(SCOUTS * SCOUT)?,
            block_scores: gpu.buffer(moe as u64 * score_bytes(ctx), Place::Vram)?,
            picks: floats(1 + DENSE / BLOCK)?,
        })
    }
}

impl Mix {
    pub fn need(&self, p: &mut Pipes, gpu: &Gpu) -> io::Result<()> {
        p.need(gpu, &self.down, WRITE)?;
        p.need(gpu, &self.up, WRITE)
    }
}

impl Before {
    pub fn need(&self, p: &mut Pipes, gpu: &Gpu, d: usize) -> io::Result<()> {
        match self {
            Before::Mix(m) => m.need(p, gpu),
            Before::Norm(_) => {
                p.need_quant(gpu, Acts::Normed, d, true)?;
                p.need_quant(gpu, Acts::Added, d, true)
            }
        }
    }
}

impl Layer {
    pub fn need(&self, p: &mut Pipes, gpu: &Gpu, d: usize) -> io::Result<()> {
        self.before_body.need(p, gpu, d)?;
        self.before_ffn.need(p, gpu, d)?;
        match &self.body {
            Body::Delta { qkvz, gates, out, .. } => {
                p.need_tall(gpu, qkvz, WRITE)?;
                if let Gates::Packed(m) = gates {
                    p.need(gpu, m, WRITE)?;
                }
                p.need(gpu, out, WRITE)?
            }
            Body::Full { qkvg, out, .. } => {
                p.need_tall(gpu, qkvg, WRITE)?;
                p.need(gpu, out, WRITE)?
            }
        }
        match &self.net {
            Net::Experts(x) => {
                p.need_tall(gpu, &x.shared_first, WRITE)?;
                p.need(gpu, &x.shared_second, WRITE)?;
                p.need(gpu, &x.first, FIRST)?;
                p.need(gpu, &x.second, SECOND)
            }
            Net::Dense { pair, down } => {
                p.need(gpu, pair, WRITE)?;
                p.need(gpu, down, WRITE)
            }
        }
    }
}

impl Qwen4 {
    /// The whole pass for `t` rows; `limited` as in `Answers::record`, `long`
    /// as in `layer`.
    pub fn record(&self, (t, limited, long): (usize, Option<bool>, usize), stamps: Option<&mut Vec<&'static str>>) -> io::Result<Cmd> {
        let (g, w, d, x) = (&self.gpu, &self.w, self.s.d, self.w.x.addr);
        let c = g.cmd()?;
        let mut r = Tape { g, c: &c, p: &self.p, rope: self.turns.addr(), ps: self.pass.addr(), t: t as u32, eps: self.s.eps, stamps };
        r.begin()?;
        for (i, l) in self.layers.iter().enumerate() {
            if let Some(n) = self.ngram.as_ref().filter(|n| n.layer == i) {
                self.join(&mut r, x);
                self.loose(&r, n.key.1, &n.key.0, &w.table, &w.key, (S * d, d), S * d);
                self.loose(&r, n.value.1, &n.value.0, &w.table, &w.value, (d, d), d);
                r.mark("n-grams");
                for p in self.e.ngram {
                    r.go(p, [x, w.key.addr, w.value.addr, n.weights.addr, n.slots.addr, w.wish.addr, w.past.addr], [d as u32, self.s.eps.to_bits()], [r.t, S as u32, 1]);
                    r.mark("n-grams");
                }
            }
            let joined = i > 0 && self.ngram.as_ref().is_none_or(|n| n.layer != i);
            self.layer(&mut r, x, l, joined, long);
        }
        // also adds the last result to the streams, where the guesser reads
        self.before(&mut r, x, &self.last, true);
        if let Some(limited) = limited {
            self.answers.record(&mut r, &self.head, Input::half(&w.mixed_h), limited);
        }
        g.end(&c)?;
        Ok(c)
    }

    /// Makes the input of the next step from the streams at `x`.
    pub fn before(&self, r: &mut Tape, x: u64, b: &Before, joined: bool) {
        match b {
            Before::Mix(m) => self.mix(r, x, m, joined),
            Before::Norm(gain) => {
                let (w, d) = (&self.w, self.s.d);
                let how = if joined { Acts::Added } else { Acts::Normed };
                r.quant(how, true, Quant { x, n: d, stride: d, gain: gain.addr, y: w.result.addr, stride2: d, ..Default::default() }, Input::half(&w.mixed_h), d);
                r.mark("norm");
            }
        }
    }

    /// One layer over the streams at `x`; `joined`: the last result still has
    /// to go into them.  Its own result is left for the next step.  `long`: in
    /// how many stretches the matrix cores read the older part of the text
    /// (`reach_far`).
    pub fn layer(&self, r: &mut Tape, x: u64, l: &Layer, joined: bool, long: usize) {
        self.before(r, x, &l.before_body, joined);
        self.body(r, &l.body, long);
        self.before(r, x, &l.before_ffn, true);
        match &l.net {
            Net::Experts(l) => {
                experts(&self.e, &self.w, &self.s, r, l, (&self.w.mixed, &self.w.mixed_h));
            }
            Net::Dense { pair, down } => self.dense(r, pair, down),
        }
    }

    fn dense(&self, r: &mut Tape, pair: &Mat, down: &Mat) {
        let (w, d, ffn) = (&self.w, self.s.d, self.s.ffn);
        r.mul(WRITE, pair, Input::half(&w.mixed_h), w.shared.addr, 2 * ffn);
        r.mark("ffn matmul");
        r.input(down, Acts::Silu, Quant { x: w.shared.addr, n: ffn, stride: 2 * ffn, ..Default::default() }, Input::half(&w.shared_h));
        r.mark("ffn gate");
        r.mul(WRITE, down, Input::half(&w.shared_h), w.result.addr, d);
        r.mark("ffn matmul");
    }

    /// Adds the last result to the streams if there is one, then mixes them.
    pub fn mix(&self, r: &mut Tape, x: u64, m: &Mix, joined: bool) {
        let (w, n) = (&self.w, self.s.d);
        let to = |h: &Buf| [x, m.norm.addr, w.low.addr, w.result.addr, w.normed.addr, w.gate.addr, h.addr, w.mixed.addr];
        let stride = self.s.low_stride();
        let sizes = [n as u32, stride as u32, self.s.low as u32, self.s.eps.to_bits()];
        r.go(self.e.streams[joined as usize], to(&w.normed_h), sizes, [r.t, S as u32, 1]);
        r.mark("streams");
        for s in 0..S {
            let rows = (MAX_ROWS * s) as u64;
            let from = Input { half: w.normed_h.addr + rows * n as u64 * 2, ..Default::default() };
            r.mul_part(WRITE, &m.down, s, from, w.low.addr + rows * stride as u64 * 4, stride, (r.t, m.down.groups));
        }
        r.mark("stream matmul");
        r.go(self.e.middle, to(&w.low_h), sizes, [r.t, 1, 1]);
        r.mark("streams");
        r.mul(WRITE, &m.up, Input::half(&w.low_h), w.gate.addr, S * n);
        r.mark("stream matmul");
        r.go(self.e.mix, to(&w.mixed_h), sizes, [r.t, 1, 1]);
        r.mark("streams");
    }

    /// Only adds the last result to the streams.
    pub fn join(&self, r: &mut Tape, x: u64) {
        let w = &self.w;
        r.go(self.e.streams[1], [x, 0, w.low.addr, w.result.addr, 0, 0, 0, 0], [self.s.d as u32, self.s.low_stride() as u32, self.s.low as u32, 0f32.to_bits()], [r.t, S as u32, 1]);
        r.mark("streams");
    }

    fn body(&self, r: &mut Tape, b: &Body, long: usize) {
        let (w, s, t) = (&self.w, &self.s, r.t);
        let (nk, nv, eps) = (s.nk as u32, s.nv as u32, s.eps.to_bits());
        let rows = Input::half(&w.mixed_h);
        match b {
            Body::Delta { qkvz, gates, filter, norm, out, raw, kv, state } => {
                let (stride, narrow) = (raw_width(s) + s.nv * HEAD, (2 * s.nv).next_multiple_of(64));
                r.mul_tall(WRITE, qkvz, rows, w.y.addr, stride);
                match gates {
                    Gates::Packed(m) => r.mul(WRITE, m, rows, w.gates.addr, narrow),
                    Gates::Loose(m) => self.loose(r, Loose::Half, m, &w.mixed_h, &w.gates, (2 * s.nv, s.d), narrow),
                }
                r.mark("memory matmul");
                r.go(self.e.conv, [w.y.addr, raw.addr, filter.addr, w.gates.addr, w.q.addr, kv.addr, w.past.addr], [nk, nv, stride as u32, narrow as u32, eps], [t, 2 * nk + nv, 1]);
                r.mark("memory filter");
                r.go(self.e.delta, [self.state.addr + state, w.q.addr, kv.addr, w.att.addr, w.past.addr, w.left.addr], [nk, nv, t], [nv, HEAD as u32 / ROWS_EACH, 1]);
                r.mark("memory");
                r.go(self.e.gnorm, [w.att.addr, norm.addr, w.y.addr + (raw_width(s) * 4) as u64, w.att_h.addr], [nv, stride as u32, eps], [t, nv, 1]);
                r.mark("memory norm");
                r.mul(WRITE, out, Input::half(&w.att_h), w.result.addr, s.d);
                r.mark("memory matmul");
            }
            Body::Full { out, .. } => {
                let (qd, kd) = (s.nh * s.hd, s.nkv * s.hd);
                let stride = 2 * qd + 2 * kd;
                let h = self.heads(r, b).expect("a full layer has heads");
                match &self.long {
                    Some(far) if long > 0 => far.attn(r, h, long),
                    _ => r.attn(h, w.picks.addr),
                }
                r.mark("attention");
                r.input(out, Acts::Gated, Quant { x: w.att.addr, n: qd, stride: qd, y: w.y.addr + ((qd + 2 * kd) * 4) as u64, stride2: stride, ..Default::default() }, Input::half(&w.att_h));
                r.mark("attention");
                r.mul(WRITE, out, Input::half(&w.att_h), w.result.addr, s.d);
                r.mark("attention matmul");
            }
        }
    }

    /// Queries, keys and values of the rows in `mixed`: the keys and values go
    /// where later rows look for them.  None for a layer without.
    fn heads(&self, r: &mut Tape, b: &Body) -> Option<Heads> {
        let Body::Full { qkvg, norms, k, v, index, .. } = b else { return None };
        let (w, s) = (&self.w, &self.s);
        let stride = 2 * (s.nh + s.nkv) * s.hd;
        if let Some(i) = index {
            let width = (SCOUTS + 1) * SCOUT;
            self.loose(r, Loose::Bf16, &i.proj, &w.mixed, &w.scout, (width, s.d), width);
        }
        r.mul_tall(WRITE, qkvg, Input::half(&w.mixed_h), w.y.addr, stride);
        r.mark("attention matmul");
        if let Some(i) = index {
            for (pipe, runs) in self.e.index {
                r.go(pipe, [w.scout.addr, i.norms.addr, self.turns.addr(), i.keys.addr, w.scout_q.addr, w.picks.addr, r.ps, w.block_scores.addr], [s.hd as u32 / 2, s.eps.to_bits()], [r.t, runs, 1]);
                r.mark("choice of blocks");
            }
        }
        let h = Heads { nh: s.nh, nkv: s.nkv, hd: s.hd, window: 0, turn: Turn::Front, qk_norm: norms.addr, q: w.q.addr, att: w.att.addr, k: k.addr, v: v.addr, ps: r.ps };
        r.split(w.y.addr, stride, h);
        r.mark("split heads");
        Some(h)
    }

    /// As much of a layer over the streams at `x` as later rows need to look
    /// back at these: its own result is not made.
    pub fn show(&self, r: &mut Tape, x: u64, l: &Layer) {
        self.before(r, x, &l.before_body, false);
        self.heads(r, &l.body);
    }

    /// A small matrix that stays as it is in the file.
    #[allow(clippy::too_many_arguments)]
    fn loose(&self, r: &Tape, how: Loose, m: &Buf, x: &Buf, y: &Buf, (rows, cols): (usize, usize), stride: usize) {
        self.e.loose(r.g, r.c, how, [m, x, y], r.t as usize, (rows, cols), stride);
    }
}

/// The feed-forward made of experts for the rows in `mixed`, given as f32 and
/// as f16 for the matrix cores; returns where the result is.
pub fn experts<'a>(e: &Extra, w: &'a Work, s: &Sizes, r: &mut Tape, l: &Experts, (mixed, mixed_h): (&Buf, &Buf)) -> &'a Buf {
    let (d, ffn, t) = (s.d, s.ffn, r.t);
    let batch = t.next_multiple_of(16);
    let (experts, scores, wide) = (s.experts, s.scores(), s.wide() as u32);
    let rows = Input::half(mixed_h);
    e.loose(r.g, r.c, Loose::F32, [&l.router, mixed, &w.router], t as usize, (experts + 1, d), scores);
    r.mark("router scores");
    r.mul_tall(WRITE, &l.shared_first, rows, w.shared.addr, 2 * ffn);
    r.mark("shared expert");
    let runs = |m: &Mat, mode: u32| r.p.mul(m, mode, t, m.groups).1;
    let ([a, first, _], [b, second, _]) = (runs(&l.first, FIRST), runs(&l.second, SECOND));
    let each = [&l.first, &l.second].map(|m| m.each as u32);
    let route = [experts as u32, scores as u32, t, first, second, a, b, each[0], each[1]];
    let places = [w.router.addr, w.plan.addr, l.first.buf.addr, l.second.buf.addr];
    r.go(e.route[0], places, route, [t, 1, 1]);
    r.input(&l.shared_second, Acts::Silu, Quant { x: w.shared.addr, n: ffn, stride: 2 * ffn, ..Default::default() }, Input::half(&w.shared_h));
    r.mark("router best");
    r.go(e.route[1], places, route, [1, 1, 1]);
    r.mark("router plan");
    if let Some(h) = &l.held {
        e.bring(r.g, r.c, &w.plan, h, [&l.first.buf, &l.second.buf], each, || r.stamp("experts held"));
        r.stamp("experts swapped");
    }
    r.mul(WRITE, &l.shared_second, Input::half(&w.shared_h), w.shared_out.addr, d);
    r.stamp("shared expert");
    r.g.barrier_args(r.c);
    // the plan starts with how often each of the two has to run
    r.mul_planned(FIRST, &l.first, rows, w.firsts.addr, 2 * ffn, &w.plan, 0);
    r.mark("experts first");
    let blend = |y: &Buf| [y.addr, w.shared_out.addr, w.plan.addr, w.firsts_h.addr, w.result.addr];
    r.go(e.blend[0], blend(&w.firsts), [ffn as u32, batch, wide], [t, s.used as u32, 1]);
    r.mark("experts blend");
    r.mul_planned(SECOND, &l.second, Input::half(&w.firsts_h), w.seconds.addr, d, &w.plan, 16);
    r.mark("experts second");
    r.go(e.blend[1], blend(&w.seconds), [d as u32, batch, 0], [t, 1, 1]);
    r.mark("experts blend");
    &w.result
}
