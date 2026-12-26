//! Models made of attention and feed-forward layers only.  One pass takes up
//! to 64 rows that form a tree of guesses; the weights are read once however
//! many rows there are.

use std::io;

use super::dflash::{Desk, Flash, Host};
use super::park::{self, Parked};
use super::kept::Group;
use super::{Copied, Facts, Family, Model, Plan, Recorded, Saved, Shelf};
use crate::gpu::{ADD, Acts, Answers, Buf, Cmd, Far, Gpu, Heads, Input, Loader, Mat, Pass, Pipes, Place, Quant, STRETCH, Slots, Tape, Turn, WIDEST_HEAD, WRITE};
use crate::guess::{Draft, Lattice};
use crate::loader::gguf::GgufFileIndex;
use crate::mem;
use crate::rows::{MAX_ROWS, Said, Sampling, WIDE_ROWS};
use crate::weights::{Kind, Raw, Source, invalid};

pub const FAMILY: Family = Family { names: &["qwen3", "muse-glimmer"], supports, sees: false, own_layer: false, load: |p| Ok(Box::new(Dense::load(p)?)) };

/// Positions beyond its window that a layer keeps, so that a chat can go back
/// that far without being read again.
const BACK: usize = 14336;

struct Layer {
    norms: Buf, // attention, ffn, query, key, then the two after attention and ffn
    qkv: Mat,   // with the attention gate, if the model has one
    wo: Mat,
    gu: Mat,
    wd: Mat,
    k: Buf,
    v: Buf,
    /// Positions a row sees at most, 0 = all.
    window: u32,
}

struct Shape {
    layers: usize,
    d: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    ffn: usize,
    vocab: usize,
    eps: f32,
    theta: f32,
    /// Muse Glimmer: normalized embeddings, a sigmoid gate on the attention
    /// output, a norm after attention and ffn, and its own rotation.
    gated: bool,
    logit_scale: f32,
    logit_cap: f32,
}

impl Shape {
    /// Sizes from the file end up in buffers and shaders, so they have to be sane.
    fn check(&self) -> io::Result<()> {
        let sane = |v: usize| (1..=1 << 20).contains(&v);
        let ok = [self.layers, self.d, self.nh, self.nkv, self.hd, self.ffn].into_iter().all(sane) && self.nh * self.hd <= 1 << 20 && self.hd <= WIDEST_HEAD && self.nh.is_multiple_of(self.nkv) && [self.d, self.hd, self.ffn].iter().all(|v| v.is_multiple_of(32));
        if ok { Ok(()) } else { Err(invalid("the sizes in the file make no sense")) }
    }

    fn read(src: &Source, arch: &str) -> io::Result<Shape> {
        let gated = arch == "muse-glimmer";
        Ok(Shape {
            layers: src.int("block_count")?,
            d: src.int("embedding_length")?,
            nh: src.int("attention.head_count")?,
            nkv: src.int("attention.head_count_kv")?,
            hd: src.int("attention.key_length")?,
            ffn: src.int("feed_forward_length")?,
            vocab: 0,
            eps: src.float("attention.layer_norm_rms_epsilon")?,
            theta: src.float("rope.freq_base")?,
            gated,
            logit_scale: src.float("logit_scale").unwrap_or(1.0),
            logit_cap: src.float("final_logit_softcapping").unwrap_or(0.0),
        })
    }
}

struct Work {
    x: Buf,
    y: Buf,
    /// input of a matrix as int8 with scales, and as f16
    ints: Buf,
    scales: Buf,
    half: Buf,
    q: Buf,
    att: Buf,
}

impl Work {
    fn desk(&self) -> Desk {
        let to = Input { half: self.half.addr, ints: self.ints.addr, scales: self.scales.addr };
        Desk { x: self.x.addr, y: self.y.addr, to, q: self.q.addr, att: self.att.addr }
    }
}

/// What `truncate(n)` leaves of `len` tokens whose layers with a window have
/// the slots `near`: all of the cut or, if it goes too far back for them,
/// nothing.
fn cut_to(near: &Slots, len: usize, n: usize) -> usize {
    if n >= len {
        len
    } else if near.window() == 0 || near.reaches(n) {
        n
    } else {
        0
    }
}

/// Is a copy of the text `old` worth nothing next to one of `text`, whose
/// layers with a window have the slots `near`?
fn replaces(near: &Slots, text: &[u32], old: &[u32]) -> bool {
    text.starts_with(old) && cut_to(near, text.len(), old.len()) == old.len()
}

/// What a recorded pass depends on: its rows, whether it says what comes next,
/// and in how many stretches the matrix cores read the older part of the text
/// (`reach_far`).
type Shaped = (usize, bool, usize);

struct Dense {
    gpu: Gpu,
    shape: Shape,
    embd: Raw,
    head: Mat,
    out_norm: Buf,
    rope: Buf,
    layers: Vec<Layer>,
    p: Pipes,
    w: Work,
    answers: Answers,
    cmds: Recorded<Shaped>,
    long: Option<Far>,
    text: Vec<u32>,
    /// for layers that look at the whole text
    far: Slots,
    far_pass: Pass,
    /// for layers with a window: they keep the last positions only
    near: Slots,
    near_pass: Pass,
    flash: Option<Flash>,
    /// other texts, with who had which slot: far, near; the newest last
    parked: Vec<Parked<(Slots, Slots)>>,
    /// copies them out and back
    copies: Cmd,
    ctx: usize,
    weight_bytes: u64,
}

fn supports(idx: &GgufFileIndex) -> Result<(), String> {
    // positions that are stretched for long texts would silently come out wrong
    let scaling = idx.architecture().and_then(|a| idx.metadata(&format!("{a}.rope.scaling.type"))).and_then(|v| v.as_str());
    if let Some(how) = scaling.filter(|s| *s != "none") {
        return Err(format!("rope scaling '{how}' is not supported"));
    }
    match idx.tensors.iter().find(|t| t.dimensions.len() == 2 && Kind::of(t.ggml_type).is_none_or(|k| !k.plain())) {
        Some(t) => Err(format!("weight type {} is not supported, only Q8_0 and Q4_K", t.ggml_type)),
        None => Ok(()),
    }
}

impl Dense {
    fn load(plan: Plan) -> io::Result<Dense> {
        let arch = plan.idx.architecture().unwrap_or("unknown").to_string();
        let src = Source::open(&plan.path, plan.idx)?;
        let tied = !src.has("output.weight");
        let mut s = Shape::read(&src, &arch)?;
        let windows: Vec<u32> = match (src.int("attention.sliding_window"), src.list("attention.sliding_window_pattern")) {
            (Ok(w), Ok(p)) if p.len() == s.layers => p.iter().map(|&on| if on == 1 { w as u32 } else { 0 }).collect(),
            // its layers read positions by whether they have a window
            _ if s.gated => return Err(invalid("the file does not say which layers have a window")),
            _ => vec![0; s.layers],
        };

        let gpu = Gpu::open()?;
        s.check()?;
        let window = windows.iter().copied().max().unwrap_or(0) as usize;
        // bytes of keys and values that a position leaves in one layer
        let each = (s.nkv * s.hd * 2 * 2) as u64;
        let near_layers = windows.iter().filter(|&&w| w > 0).count() as u64;
        let mut near_each = near_layers * each;
        // the rotation, the slots, and two lists of them for every block of rows
        let mut far_each = (s.layers as u64 - near_layers) * each + s.hd as u64 * 4 + 4 * (1 + 2 * WIDE_ROWS / MAX_ROWS) as u64 + Far::each(s.nh, s.hd);
        let mut need = src.size(None) + (256 << 20) + Far::work(s.nh, s.hd);
        if let Some(d) = &plan.drafter {
            need += std::fs::metadata(d)?.len() + (256 << 20);
            let (w, bytes) = Flash::cache(d)?;
            *(if w > 0 && w <= window { &mut near_each } else { &mut far_each }) += bytes;
        }
        need += near_each * (window + BACK + WIDE_ROWS) as u64;
        let widest = s.d.max(s.nh * s.hd).max(s.ffn) as u64;
        let wide_y = ((2 * s.nh + 2 * s.nkv) * s.hd).max(2 * s.ffn).max(s.d) as u64;
        // what `Work` takes for more rows than one block
        need += (WIDE_ROWS - MAX_ROWS) as u64 * (4 * (s.d as u64 + wide_y + 2 * (s.nh * s.hd) as u64) + widest * if s.gated { 13 } else { 5 } / 4);
        let longest = src.int("context_length").unwrap_or(mem::USUAL);
        let (ctx, _) = mem::context(gpu.vram_free(), (0, 0), need, far_each, plan.ctx, longest, &[])?;
        mem::report(plan.ctx, ctx, longest, None);
        let kv_slots = ctx + MAX_ROWS;
        let near_keep = if window == 0 { 0 } else { ctx.min(window + BACK) };
        let near_slots = near_keep + WIDE_ROWS;
        let kv_bytes = |window: u32| (if window > 0 { near_slots } else { kv_slots }) as u64 * each / 2;

        let mut up = Loader::new(&gpu)?;
        let embd = src.matrix("token_embd.weight")?;
        s.vocab = embd.rows;
        let embd = embd.sized("token_embd.weight", s.vocab, s.d)?;
        let mat = |name: &str, rows: usize, cols: usize| src.matrix(name)?.sized(name, rows, cols);
        // matmul_f16 only replaces its output, which is all the gated layers need
        let put = |up: &mut Loader, parts: &[Raw]| if s.gated { up.mat_wide(parts) } else { up.mat(parts) };
        let head = if tied { put(&mut up, std::slice::from_ref(&embd))? } else { put(&mut up, &[mat("output.weight", s.vocab, s.d)?])? };
        let out_norm = up.floats(&src.vector("output_norm.weight", s.d)?)?;
        let rope = up.rotation(kv_slots, s.hd / 2, |p, i| {
            let (sin, cos) = (p as f32 * s.theta.powf(-(2.0 * i as f32) / s.hd as f32)).sin_cos();
            (cos, sin)
        })?;
        let mut layers = Vec::with_capacity(s.layers);
        for (l, &window) in windows.iter().enumerate() {
            let n = |t: &str| format!("blk.{l}.{t}.weight");
            let mut norms = Vec::new();
            for (t, len) in [("attn_norm", s.d), ("ffn_norm", s.d), ("attn_q_norm", s.hd), ("attn_k_norm", s.hd)] {
                norms.extend(src.vector(&n(t), len)?);
            }
            let (qd, kd) = (s.nh * s.hd, s.nkv * s.hd);
            let mut qkv = vec![mat(&n("attn_q"), qd, s.d)?, mat(&n("attn_k"), kd, s.d)?, mat(&n("attn_v"), kd, s.d)?];
            if s.gated {
                norms.extend(src.vector(&n("post_attention_norm"), s.d)?);
                norms.extend(src.vector(&n("post_ffw_norm"), s.d)?);
                qkv.push(mat(&n("attn_gate"), qd, s.d)?);
            }
            layers.push(Layer {
                norms: up.floats(&norms)?,
                qkv: put(&mut up, &qkv)?,
                wo: put(&mut up, &[mat(&n("attn_output"), s.d, qd)?])?,
                gu: put(&mut up, &[mat(&n("ffn_gate"), s.ffn, s.d)?, mat(&n("ffn_up"), s.ffn, s.d)?])?,
                wd: put(&mut up, &[mat(&n("ffn_down"), s.d, s.ffn)?])?,
                k: gpu.buffer(kv_bytes(window), Place::Vram)?,
                v: gpu.buffer(kv_bytes(window), Place::Vram)?,
                window,
            });
        }

        let seen = kv_slots.min(STRETCH);
        let mut p = Pipes::new(&gpu, seen, false)?;
        p.widest = WIDE_ROWS;
        let long = Far::new(&up, (s.nh, s.nkv, s.hd), kv_slots, seen, WIDE_ROWS)?;
        let answers = Answers::new(&gpu, &mut p, &head)?;
        let into_x = if s.gated { WRITE } else { ADD };
        for l in &layers {
            for (m, mode) in [(&l.qkv, WRITE), (&l.wo, into_x), (&l.gu, WRITE), (&l.wd, into_x)] {
                p.need(&gpu, m, mode)?;
            }
        }
        for (how, n) in [(Acts::Normed, s.d), (Acts::Joined, s.d), (Acts::Plain, s.nh * s.hd), (Acts::Gated, s.nh * s.hd), (Acts::Silu, s.ffn)] {
            p.need_quant(&gpu, how, n, false)?;
            p.need_quant(&gpu, how, n, s.gated && up.wide)?;
        }

        let host = Host { layers: s.layers, d: s.d, nh: s.nh, hd: s.hd, vocab: s.vocab, eps: s.eps, theta: s.theta, head: &head, kv_slots, near: (window as u32, near_slots) };
        let flash = plan.drafter.as_ref().map(|d| Flash::load(d, &mut up, &mut p, &host)).transpose()?;
        let r = WIDE_ROWS as u64;
        let (df, dy) = flash.as_ref().map_or((0, 0), |f| f.widths());
        let (widest, wide_y) = (widest.max(df as u64), wide_y.max(dy as u64));
        let v = |n: u64| gpu.buffer(n, Place::Vram);
        let w = Work {
            x: gpu.buffer(r * s.d as u64 * 4, Place::VramMapped)?,
            y: v(r * wide_y * 4)?,
            ints: v(r * widest)?,
            scales: v(r * widest / 4)?,
            half: v(if s.gated || flash.is_some() { r * widest * 2 } else { 0 })?,
            q: v(r * (s.nh * s.hd) as u64 * 4)?,
            att: v(r * (s.nh * s.hd) as u64 * 4)?,
        };
        let weight_bytes = up.done();
        let (far_pass, near_pass) = (Pass::wide(&gpu, kv_slots, WIDE_ROWS)?, Pass::wide(&gpu, kv_slots, WIDE_ROWS)?);
        let copies = gpu.cmd()?;
        Ok(Dense {
            gpu,
            shape: s,
            embd,
            head,
            out_norm,
            rope,
            layers,
            p,
            w,
            answers,
            cmds: Recorded::new(),
            long,
            text: Vec::new(),
            far: Slots::whole(kv_slots),
            far_pass,
            near: Slots::new(near_slots, near_keep, window),
            near_pass,
            flash,
            parked: Vec::new(),
            copies,
            ctx,
            weight_bytes,
        })
    }

    /// Records the whole pass.
    fn record(&self, (t, says, long): Shaped, stamps: Option<&mut Vec<&'static str>>) -> io::Result<Cmd> {
        let (g, s, desk) = (&self.gpu, &self.shape, self.w.desk());
        let Desk { x: xs, y: ys, to, .. } = desk;
        let c = g.cmd()?;
        let mut r = Tape { g, c: &c, p: &self.p, rope: self.rope.addr, ps: self.far_pass.addr(), t: t as u32, eps: s.eps, stamps };
        let (d, qd, qkv) = (s.d, s.nh * s.hd, (s.nh + 2 * s.nkv) * s.hd);
        let wide = if s.gated { qkv + qd } else { qkv };
        let x = Quant { x: xs, n: d, stride: d, y: ys, stride2: d, ..Default::default() };
        r.begin()?;
        for (i, l) in self.layers.iter().enumerate() {
            let nrm = |at: usize| l.norms.addr + at as u64 * 4;
            if i == 0 || !s.gated {
                r.input(&l.qkv, Acts::Normed, Quant { gain: nrm(0), ..x }, to);
                r.mark("quant");
            }
            if let Some(f) = &self.flash {
                f.tap(&r, i, xs);
            }
            r.mul(WRITE, &l.qkv, to, ys, wide);
            r.mark("matmul");
            // Muse Glimmer: only the layers with a window know positions
            let turn = match (s.gated, l.window) {
                (false, _) => Turn::Halves,
                (true, 0) => Turn::None,
                (true, _) => Turn::Neighbours,
            };
            let ps = if l.window > 0 { &self.near_pass } else { &self.far_pass }.addr();
            let h = Heads { nh: s.nh, nkv: s.nkv, hd: s.hd, window: l.window, turn, qk_norm: nrm(2 * d), q: desk.q, att: desk.att, k: l.k.addr, v: l.v.addr, ps, next: self.far_pass.next() };
            r.split(ys, wide, h);
            r.mark("split heads");
            if !says && i + 1 == self.layers.len() {
                // later rows look at what is in the caches now, and nobody
                // looks at the rest
                break;
            }
            match &self.long {
                Some(far) if long > 0 => far.attn(&r, h, long),
                _ => r.attn(h, 0),
            }
            r.mark("attention");
            let att = Quant { x: desk.att, n: qd, stride: qd, y: ys + qkv as u64 * 4, stride2: wide, ..Default::default() };
            let gu = Quant { x: ys, n: s.ffn, stride: 2 * s.ffn, ..Default::default() };
            // where the result of a matrix goes, and what makes the next input:
            // gated models norm the result before they add it
            let post = |at: usize| nrm(2 * d + 2 * s.hd + at * d);
            let (how, mode, into) = if s.gated { (Acts::Gated, WRITE, ys) } else { (Acts::Plain, ADD, xs) };
            r.input(&l.wo, how, att, to);
            r.mark("quant");
            r.mul(mode, &l.wo, to, into, d);
            r.mark("matmul");
            let ffn_in = Quant { gain: nrm(d), ..x };
            match s.gated {
                true => r.input(&l.gu, Acts::Joined, Quant { post: post(0), ..ffn_in }, to),
                false => r.input(&l.gu, Acts::Normed, ffn_in, to),
            }
            r.mark("quant");
            r.mul(WRITE, &l.gu, to, ys, 2 * s.ffn);
            r.mark("matmul");
            r.input(&l.wd, Acts::Silu, gu, to);
            r.mark("quant");
            r.mul(mode, &l.wd, to, into, d);
            r.mark("matmul");
            if s.gated {
                let (next, gain) = self.layers.get(i + 1).map_or((&self.head, self.out_norm.addr), |l| (&l.qkv, l.norms.addr));
                r.input(next, Acts::Joined, Quant { gain, post: post(1), ..x }, to);
                r.mark("quant");
            }
        }
        if says && !s.gated {
            r.input(&self.head, Acts::Normed, Quant { gain: self.out_norm.addr, ..x }, to);
            r.mark("quant");
        }
        if says {
            self.answers.record(&mut r, &self.head, to);
        }
        if let Some(f) = &self.flash {
            f.inject(&mut r, desk, if f.near { &self.near_pass } else { &self.far_pass }.addr());
        }
        g.end(&c)?;
        Ok(c)
    }

    /// `park` in a system memory of (free, total).
    fn park_in(&mut self, keep: Option<usize>, memory: (u64, u64)) -> io::Result<()> {
        let need = self.in_use().iter().map(|c| c.1).sum();
        let (near, text) = (&self.near, &self.text);
        let Some(gone) = park::room(&mut self.parked, keep, memory, need, |old| replaces(near, text, &old.text), Parked::bytes) else { return Ok(()) };
        gone.into_iter().for_each(|old| {
            old.free(&self.gpu);
        });
        let new = Parked::save(&self.gpu, &self.copies, self.text.clone(), (self.far.clone(), self.near.clone()), &self.in_use())?;
        self.parked.push(new);
        Ok(())
    }

    /// Every cache with the bytes of it that the text uses.
    fn in_use(&self) -> Vec<(&Buf, u64)> {
        let used = |(b, near): (_, bool)| {
            let slots = if near { &self.near } else { &self.far };
            let b: &Buf = b;
            (b, b.size / slots.count() as u64 * slots.rows_used() as u64)
        };
        self.caches().into_iter().map(used).collect()
    }

    /// Everything that is kept per slot, and whether in the near slots.
    fn caches(&self) -> Vec<(&Buf, bool)> {
        let own = self.layers.iter().flat_map(|l| [(&l.k, l.window > 0), (&l.v, l.window > 0)]);
        let drafters = self.flash.iter().flat_map(|f| f.caches().map(|b| (b, f.near)));
        own.chain(drafters).collect()
    }

    /// The caches by the slots they use: far, and near if any layer has a
    /// window.  Without one nobody writes down who has the near slots.
    fn groups<'a>(&'a self, far: &'a Slots, near: &'a Slots) -> Vec<Group<'a>> {
        let of = |wanted: bool| self.caches().into_iter().filter(|c| c.1 == wanted).map(|c| c.0).collect();
        let mut all = vec![Group { slots: far, caches: of(false) }];
        if near.window() > 0 {
            all.push(Group { slots: near, caches: of(true) });
        }
        all
    }

    /// The rows of `text` are in the caches, in these slots.
    fn go_on_from(&mut self, text: Vec<u32>, far: Slots, near: Slots) {
        (self.text, self.far, self.near) = (text, far, near);
        self.far.restore(&self.far_pass);
        self.near.restore(&self.near_pass);
        if let Some(f) = &self.flash {
            if f.near { &self.near } else { &self.far }.restore(&f.pass);
        }
    }

    /// Runs a pass over `tokens`, whose `Pass` is written.
    fn run(&self, tokens: &[u32], key: Shaped) -> io::Result<()> {
        let s = &self.shape;
        let mut row = vec![0f32; s.d];
        for (to, &tok) in self.w.x.slice::<f32>().chunks_exact_mut(s.d).zip(tokens) {
            self.embd.token(tok, &mut row)?;
            if s.gated {
                let mean = row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32;
                let inv = 1.0 / (mean + s.eps).sqrt();
                row.iter_mut().for_each(|v| *v *= inv);
            }
            to.copy_from_slice(&row);
        }
        self.gpu.run(&self.cmds[&key])
    }

    /// Is there room for `t` rows, and which pass do they need?
    fn ready(&mut self, t: usize, says: bool) -> io::Result<Shaped> {
        if self.text.len() + t > self.ctx {
            return Err(io::Error::other("context is full"));
        }
        let key = (t, says, self.reach_far(t));
        if !self.cmds.contains_key(&key) {
            self.cmds.insert(key, self.record(key, None)?);
        }
        Ok(key)
    }

    /// Before a pass of `t` rows: tells the matrix cores how much of the text
    /// they have to read, and says in how many stretches.
    fn reach_far(&self, t: usize) -> usize {
        let s = &self.shape;
        self.long.as_ref().map_or(0, |far| far.prepare(self.text.len(), self.near.window(), t, (s.nh, s.nkv, s.hd)))
    }
}

impl Model for Dense {
    fn facts(&self) -> Facts {
        Facts { ctx: self.ctx, weight_bytes: self.weight_bytes, batch: if self.head.wide { 16 } else { 1 }, drafts: self.flash.is_some(), rewinds: true, fetches: false }
    }

    fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    fn text(&self) -> &[u32] {
        &self.text
    }

    fn forward(&mut self, tokens: &[u32], parents: &[usize], sm: Sampling) -> io::Result<Vec<u32>> {
        let t = tokens.len();
        assert!((1..=MAX_ROWS).contains(&t) && parents.len() == t);
        let key = self.ready(t, true)?;
        let (s, past) = (&self.shape, self.text.len());
        self.far_pass.write(past, sm, (s.logit_scale, s.logit_cap), &self.far.rows(parents));
        if self.near.window() > 0 {
            self.near_pass.write(past, sm, (s.logit_scale, s.logit_cap), &self.near.rows(parents));
        }
        self.run(tokens, key)?;
        Ok(self.answers.read(t))
    }

    fn widest(&self) -> usize {
        WIDE_ROWS
    }

    fn swallow(&mut self, tokens: &[u32]) -> io::Result<()> {
        let t = tokens.len();
        assert!((1..=WIDE_ROWS).contains(&t));
        let key = self.ready(t, false)?;
        for (slots, pass) in [(&self.far, &self.far_pass), (&self.near, &self.near_pass)] {
            if slots.window() > 0 {
                pass.chain(self.text.len(), &(0..t).map(|i| slots.of(i)).collect::<Vec<_>>());
            }
        }
        self.run(tokens, key)?;
        self.commit(tokens, &(0..t).collect::<Vec<_>>());
        Ok(())
    }

    fn list(&self, row: usize) -> &[Said] {
        self.answers.list(row)
    }

    fn commit(&mut self, tokens: &[u32], rows: &[usize]) {
        let at = self.text.len();
        for (slots, pass, near) in [(&mut self.far, &self.far_pass, false), (&mut self.near, &self.near_pass, true)] {
            if slots.window() == 0 {
                continue;
            }
            let keep = slots.commit(rows);
            pass.keep(at, &keep);
            if let Some(f) = self.flash.as_ref().filter(|f| f.near == near) {
                f.pass.keep(at, &keep);
            }
        }
        self.text.extend(rows.iter().map(|&r| tokens[r]));
    }

    fn truncate(&mut self, n: usize) -> io::Result<()> {
        if n < self.text.len() {
            let left = self.left(None, n);
            self.near.truncate(left);
            self.far.truncate(left);
            self.text.truncate(left);
        }
        Ok(())
    }

    fn park(&mut self, keep: Option<usize>) -> io::Result<()> {
        self.park_in(keep, mem::system(self.gpu.ram_free()))
    }

    fn parked(&self) -> Vec<Copied<'_>> {
        self.parked.iter().map(|p| (&p.text[..], Vec::new())).collect()
    }

    fn left(&self, copy: Option<usize>, n: usize) -> usize {
        let (near, len) = copy.map_or((&self.near, self.text.len()), |i| (&self.parked[i].rest.1, self.parked[i].text.len()));
        cut_to(near, len, n)
    }

    fn resume(&mut self, i: usize) -> io::Result<()> {
        // should the copy fail, no text is left, rather than a broken one
        self.truncate(0)?;
        let into: Vec<&Buf> = self.caches().into_iter().map(|c| c.0).collect();
        let p = &self.parked[i];
        p.load(&self.gpu, &self.copies, &into)?;
        let (text, (far, near)) = (p.text.clone(), p.rest.clone());
        self.go_on_from(text, far, near);
        let p = self.parked.remove(i);
        self.parked.push(p);
        Ok(())
    }

    fn keep(&mut self, shelf: &mut Shelf, stop: &mut dyn FnMut() -> bool) -> io::Result<Saved> {
        if self.text.is_empty() {
            return Ok(Saved::Unfit);
        }
        shelf.save(&self.gpu, &self.text, &self.groups(&self.far, &self.near), &[], stop)
    }

    fn recall(&mut self, shelf: &Shelf, i: usize, n: usize) -> io::Result<()> {
        // should anything fail, no text is left, rather than a broken one
        self.truncate(0)?;
        let none = || invalid("the kept chat has nothing to go on from");
        let head = &shelf.kept.chats.get(i).ok_or_else(none)?.head;
        let left = head.left(n);
        let sets = if self.near.window() > 0 { 2 } else { 1 };
        if left == 0 || head.slots.len() != sets {
            return Err(none());
        }
        let mut far = self.far.again(head.slots[0].from, head.slots[0].used.clone()).ok_or_else(none)?;
        let mut near = match head.slots.get(1) {
            Some(s) => self.near.again(s.from, s.used.clone()).ok_or_else(none)?,
            None => self.near.clone(),
        };
        shelf.load(&self.gpu, i, left, &self.groups(&far, &near))?;
        if !far.truncate(left) || !near.truncate(left) {
            return Err(none());
        }
        self.go_on_from(head.text[..left].to_vec(), far, near);
        Ok(())
    }

    fn draft(&mut self, pending: u32, sm: Sampling) -> io::Result<Option<Draft>> {
        let Some(f) = &mut self.flash else { return Ok(None) };
        let (past, d) = (self.text.len(), self.shape.d);
        let slots = if f.near { &self.near } else { &self.far };
        let slots: Vec<u32> = (0..f.block).map(|i| slots.of(i)).collect();
        let (mut first, mut mask) = (vec![0f32; d], vec![0f32; d]);
        self.embd.token(pending, &mut first)?;
        self.embd.token(f.mask, &mut mask)?;
        for (i, to) in self.w.x.slice::<f32>().chunks_exact_mut(d).take(f.block).enumerate() {
            to.copy_from_slice(if i == 0 { &first } else { &mask });
        }
        f.run(&self.gpu, &self.p, &self.head, self.rope.addr, self.w.desk(), past, &slots)?;
        Ok(Some(Draft::Lattice(Lattice::new(f.steps(pending), past, sm))))
    }

    fn stamped(&self, t: usize, stamps: &mut Vec<&'static str>) -> io::Result<Cmd> {
        self.record((t, t <= MAX_ROWS, self.reach_far(t)), Some(stamps))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rows::ROOT;

    /// attn.comp has registers for heads of 512 values.
    #[test]
    fn heads_wider_than_the_shader_are_refused() {
        let shape = |hd: usize| Shape { layers: 2, d: 1024, nh: 4, nkv: 4, hd, ffn: 2048, vocab: 0, eps: 1e-6, theta: 1e4, gated: false, logit_scale: 1.0, logit_cap: 0.0 };
        assert!([64, 128, 512].into_iter().all(|hd| shape(hd).check().is_ok()));
        assert!([0, 48, 544, 1024].into_iter().all(|hd| shape(hd).check().is_err()));
    }

    /// A chat that went on for longer than its window layers keep cannot go
    /// back to the start that other chats share: the copy of that start stays.
    #[test]
    fn a_copy_of_a_start_goes_only_if_the_longer_text_can_go_back_to_it() {
        let text: Vec<u32> = (0..2000).collect();
        let near = |keep: usize, window: usize| {
            let mut s = Slots::new(keep + MAX_ROWS, keep, window);
            (0..text.len()).for_each(|_| drop(s.commit(&[0])));
            s
        };
        // positions 1500 to 1999 are there, and a row sees 100
        let s = near(500, 100);
        for (n, goes) in [(1600, true), (1999, true), (2000, true), (1599, false), (300, false)] {
            assert_eq!(cut_to(&s, text.len(), n) == n, goes, "{n}");
            assert_eq!(replaces(&s, &text, &text[..n]), goes, "a copy of {n}");
        }
        assert!(!replaces(&s, &text, &[7, 8]), "another text");
        // all of it is there, or no layer has a window
        assert!(replaces(&near(2000, 100), &text, &text[..300]));
        assert!(replaces(&Slots::new(MAX_ROWS, 0, 0), &text, &text[..300]));
    }

    /// A parked text, taken up again, has to say and draft what it said before.
    /// Needs a model: MAGIC_DENSE=<file> and `--ignored`; MAGIC_DRAFTER and
    /// MAGIC_DEPTH as wanted.
    #[test]
    #[ignore]
    fn a_parked_text_reads_the_same() {
        let path = std::path::PathBuf::from(std::env::var("MAGIC_DENSE").expect("the model file in MAGIC_DENSE"));
        let drafter = std::env::var_os("MAGIC_DRAFTER").map(std::path::PathBuf::from);
        let depth: usize = std::env::var("MAGIC_DEPTH").map_or(3000, |d| d.parse().expect("a length"));
        let idx = crate::loader::gguf::scan_gguf(&path).expect("a model file");
        let mut m = Dense::load(Plan { path, idx, ctx: depth.max(5000) + 1000, drafter, held: None, eyes: (0, 0) }).expect("a model");
        let text = |n: usize, k: usize| (0..n).map(|i| 300 + ((i / 7 * k + i % 7 * 1013) % 40_000) as u32).collect::<Vec<u32>>();
        let (a, a2, b) = (text(depth + 200, 97)[..depth].to_vec(), text(depth + 200, 97)[depth..].to_vec(), text(5000, 131));
        let sm = Sampling::default();
        // what the model says while it reads, and what it drafts after that
        let say = |m: &mut Dense| {
            let next = m.feed(&a2, sm).expect("read");
            let draft = m.draft(next[next.len() - 1], sm).expect("draft").map(|d| {
                let Draft::Lattice(l) = d else { panic!("another kind of draft") };
                l.steps.iter().map(|s| (s.ids, s.score.map(|r| r.map(f32::to_bits)))).collect::<Vec<_>>()
            });
            (next, draft)
        };
        // every cut leaves what `left` said before it
        let cut = |m: &mut Dense, n: usize| {
            let left = m.left(None, n);
            m.truncate(n).expect("cut");
            assert_eq!(m.text().len(), left, "cut to {n}");
        };
        // two tokens with a wrong guess between them, as in a real chat: else
        // every text has the same slots, and wrong tables go unseen
        let guessed = |m: &mut Dense, t: &[u32]| {
            let rows = [t[0], 7, t[1]];
            m.forward(&rows, &[ROOT, ROOT, 0], sm).expect("a tree");
            m.commit(&rows, &[0, 2]);
        };
        m.feed(&a[..depth - 2], sm).expect("read");
        guessed(&mut m, &a[depth - 2..]);
        let first = say(&mut m);
        cut(&mut m, depth);
        assert_eq!(m.text(), a);
        let t = std::time::Instant::now();
        m.park(None).expect("park");
        println!("save: {:.3} GB in {:.0} ms", m.parked[0].bytes() as f64 / 1e9, t.elapsed().as_secs_f64() * 1e3);
        assert_eq!(m.text(), a, "parking leaves the present text");
        for round in 1..=2 {
            cut(&mut m, 0);
            guessed(&mut m, &b);
            m.feed(&b[2..], sm).expect("read");
            let t = std::time::Instant::now();
            m.resume(0).expect("resume");
            println!("load: {:.3} GB in {:.0} ms", m.parked[0].bytes() as f64 / 1e9, t.elapsed().as_secs_f64() * 1e3);
            assert_eq!(m.text(), a);
            let again = say(&mut m);
            let same = again.0.iter().zip(&first.0).filter(|(a, b)| a == b).count();
            println!("round {round}: {same}/{} the same, draft {}", first.0.len(), match (&first.1, again.1 == first.1) {
                (None, _) => "none",
                (_, true) => "the same",
                (_, false) => "differs",
            });
            assert_eq!(again.0, first.0);
            assert!(again.1 == first.1, "the draft differs");
        }
        m.park(None).expect("park");
        let parked = m.parked();
        println!("parked after the longer text: {}", parked.len());
        assert_eq!(parked.len(), 1);
        assert_eq!(parked[0].0, [&a[..], &a2].concat());
        // what `left` says of a copy is what is there after taking it up; at
        // 25000 the layers with a window cannot go back to the start
        let end = depth + a2.len();
        let too_far = m.near.window() > 0 && depth >= 25_000;
        for (n, want) in [(end, end), (end - 1, end - 1), (end / 2, end / 2), (100, if too_far { 0 } else { 100 })] {
            cut(&mut m, 0);
            m.feed(&b[..300], sm).expect("read");
            let left = m.left(Some(0), n);
            m.resume(0).expect("resume");
            cut(&mut m, n);
            println!("copy cut to {n}: {left} left");
            assert_eq!((left, m.text().len()), (want, want), "cut to {n}");
        }
    }

    /// A text kept on the disk says and drafts after a new start what it said
    /// before.  Needs a model, as above.
    #[test]
    #[ignore]
    fn a_kept_text_reads_the_same() {
        let path = std::path::PathBuf::from(std::env::var("MAGIC_DENSE").expect("the model file in MAGIC_DENSE"));
        let drafter = std::env::var_os("MAGIC_DRAFTER").map(std::path::PathBuf::from);
        let depth: usize = std::env::var("MAGIC_DEPTH").map_or(3000, |d| d.parse().expect("a length"));
        let ctx = depth + 1000;
        let root = std::env::temp_dir().join(format!("magic-kept-dense-{}", std::process::id()));
        let start = || {
            let idx = crate::loader::gguf::scan_gguf(&path).expect("a model file");
            let m = Dense::load(Plan { path: path.clone(), idx, ctx, drafter: drafter.clone(), held: None, eyes: (0, 0) }).expect("a model");
            let shelf = Shelf::open(&m.gpu, &root, &[&path], ctx, 30 << 30).expect("a shelf");
            (m, shelf)
        };
        let sm = Sampling::default();
        let full: Vec<u32> = (0..depth + 200).map(|i| 300 + ((i / 7 * 97 + i % 7 * 1013) % 40_000) as u32).collect();
        // a wrong guess first, so that the slots are not simply in order
        let guessed = |m: &mut Dense, t: &[u32]| {
            m.truncate(0).expect("cut");
            let rows = [t[0], 7, t[1]];
            m.forward(&rows, &[ROOT, ROOT, 0], sm).expect("a tree");
            m.commit(&rows, &[0, 2]);
            m.feed(&t[2..], sm).expect("read");
        };
        let say = |m: &mut Dense, t: &[u32]| {
            let next = m.feed(t, sm).expect("read");
            let draft = m.draft(next[next.len() - 1], sm).expect("draft").map(|d| {
                let Draft::Lattice(l) = d else { panic!("another kind of draft") };
                l.steps.iter().map(|s| (s.ids, s.score.map(|r| r.map(f32::to_bits)))).collect::<Vec<_>>()
            });
            (next, draft)
        };
        let (mut m, mut shelf) = start();
        guessed(&mut m, &full[..depth]);
        let keep = |m: &mut Dense, shelf: &mut Shelf| {
            let t = std::time::Instant::now();
            let Saved::Whole { rows, .. } = m.keep(shelf, &mut || false).expect("keep") else { panic!("not kept") };
            println!("keep: {rows:?} rows in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
            rows
        };
        let sets = if m.near.window() > 0 { 2 } else { 1 };
        let rows = keep(&mut m, &mut shelf);
        assert_eq!((rows.len(), rows[0]), (sets, depth));
        assert_eq!(m.text(), &full[..depth], "keeping leaves the present text");
        let want = say(&mut m, &full[depth..]);
        assert_eq!(keep(&mut m, &mut shelf)[0], 200, "old rows written twice");

        shelf.free(&m.gpu);
        drop(m);
        let (mut m, shelf) = start();
        let same = |have: &[u32]| have.iter().zip(&full[..depth]).take_while(|(a, b)| a == b).count();
        for n in [depth, depth - 100] {
            m.truncate(0).expect("cut");
            m.feed(&full[depth - 300..depth], sm).expect("another text");
            let (i, best) = shelf.kept.best(|t| same(t).min(n)).expect("a kept chat");
            assert_eq!(best, n);
            let t = std::time::Instant::now();
            m.recall(&shelf, i, n).expect("recall");
            println!("recall: {n} tokens in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
            assert_eq!(m.text(), &full[..n]);
            for (pass, slots) in [(&m.far_pass, &m.far), (&m.near_pass, &m.near)] {
                assert!(slots.window() == 0 || pass.kept(n) == slots.used().1, "the table of the slots");
            }
            m.feed(&full[n..depth], sm).expect("read");
            let got = say(&mut m, &full[depth..]);
            assert_eq!(got.0, want.0, "after {n}");
            assert!(got.1 == want.1, "the draft differs after {n}");
        }
        shelf.free(&m.gpu);
        std::fs::remove_dir_all(&root).expect("the folder");
    }

    /// Reading a prompt asks only for the answer after its last token.  That
    /// must leave the same caches as reading with all answers, which takes 64
    /// rows at a time.  Needs a model: MAGIC_DENSE=<file> and `--ignored`, and
    /// a drafter in MAGIC_DRAFTER for a model that has one.
    #[test]
    #[ignore]
    fn a_prompt_read_without_answers_leaves_the_same() {
        let path = std::path::PathBuf::from(std::env::var("MAGIC_DENSE").expect("the model file in MAGIC_DENSE"));
        let drafter = std::env::var_os("MAGIC_DRAFTER").map(std::path::PathBuf::from);
        let idx = crate::loader::gguf::scan_gguf(&path).expect("a model file");
        let mut m = Dense::load(Plan { path, idx, ctx: 10_000, drafter, held: None, eyes: (0, 0) }).expect("a model");
        let sm = Sampling::default();
        let text: Vec<u32> = (0..9400).map(|i| 300 + ((i / 7 * 97 + i % 7 * 1013) % 40_000) as u32).collect();
        let mut run = |all: bool| {
            m.truncate(0).expect("empty");
            // a wrong guess first, so that the slots are not simply in order
            let rows = [text[0], 7, text[1]];
            m.forward(&rows, &[ROOT, ROOT, 0], sm).expect("a tree");
            m.commit(&rows, &[0, 2]);
            let t = std::time::Instant::now();
            let says = m.feed_while(&text[2..9000], sm, all, &|_| true).expect("read");
            println!("all answers {all}: {:.0} tokens/s", 8998.0 / t.elapsed().as_secs_f64());
            assert_eq!(says.len(), if all { 8998 } else { 1 });
            let draft = m.draft(says[says.len() - 1], sm).expect("draft").map(|d| {
                let Draft::Lattice(l) = d else { panic!("another kind of draft") };
                l.steps.iter().map(|s| (s.ids, s.score.map(|r| r.map(f32::to_bits)))).collect::<Vec<_>>()
            });
            let next = m.feed(&text[9000..], sm).expect("read");
            let lists: Vec<_> = (0..next.len() % MAX_ROWS).map(|r| m.list(r).iter().map(|s| (s.token, s.logit.to_bits())).collect::<Vec<_>>()).collect();
            // what is left of the caches after going back as far as they allow
            m.truncate(8900).expect("cut");
            assert_eq!(m.text().len(), 8900);
            (says[says.len() - 1], draft, next, lists, m.feed(&text[8900..9100], sm).expect("read"))
        };
        let (with, without) = (run(true), run(false));
        assert!(with.3.len() > 10 && with.2.iter().collect::<std::collections::HashSet<_>>().len() > 10, "too little to compare");
        assert!(with == without, "a prompt read in wide passes leaves something else");
    }

    /// Many texts in turn with room for three: the newest stay and the rest is
    /// given back.  Needs a model, as above.
    #[test]
    #[ignore]
    fn parked_texts_stay_within_their_room() {
        const GB: u64 = 1 << 30;
        let path = std::path::PathBuf::from(std::env::var("MAGIC_DENSE").expect("the model file in MAGIC_DENSE"));
        let drafter = std::env::var_os("MAGIC_DRAFTER").map(std::path::PathBuf::from);
        let idx = crate::loader::gguf::scan_gguf(&path).expect("a model file");
        let mut m = Dense::load(Plan { path, idx, ctx: 5000, drafter, held: None, eyes: (0, 0) }).expect("a model");
        let text = |k: usize| (0..3000).map(|i| 300 + ((i / 7 * (97 + k) + i % 7 * 1013) % 40_000) as u32).collect::<Vec<u32>>();
        let sm = Sampling::default();
        let read = |m: &mut Dense, k: usize| {
            m.truncate(0).expect("cut");
            m.feed(&text(k), sm).expect("read");
        };
        let (mut room, mut copy, mut early) = (0, 0, 0);
        for k in 1..=30 {
            read(&mut m, k);
            let held: u64 = m.parked.iter().map(|p| p.bytes()).sum();
            // half of what would be free without the list is the room
            let memory = if k == 1 { (u64::MAX / 2, 100 * GB) } else { (10 * GB + 2 * room - held, 100 * GB) };
            m.park_in(None, memory).expect("park");
            if k == 1 {
                copy = m.parked[0].bytes();
                room = copy * 7 / 2;
            }
            let first = k.saturating_sub(2).max(1);
            let parked = m.parked();
            assert_eq!(parked.len(), k - first + 1, "after {k}");
            for (p, k) in parked.iter().zip(first..) {
                assert!(p.0 == text(k), "text {k} is not there");
            }
            if k == 4 {
                early = mem::ram().0;
            }
        }
        let late = mem::ram().0;
        let gb = |b: u64| b as f64 / 1e9;
        println!("free after 4: {:.2} GB, after 30: {:.2} GB, a copy {:.3} GB", gb(early), gb(late), gb(copy));
        assert!(early.saturating_sub(late) < 5 * copy, "memory is not given back");
        let more = text(32)[..200].to_vec();
        read(&mut m, 31);
        let want = m.feed(&more, sm).expect("read");
        read(&mut m, 31);
        m.park_in(None, (0, 100 * GB)).expect("park");
        assert!(m.parked().iter().map(|p| p.0.to_vec()).eq((28..=30).map(text)), "no room, yet the list changed");
        assert_eq!(m.feed(&more, sm).expect("read"), want);
        println!("30 switches and no room: ok");
    }
}
