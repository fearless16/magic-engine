//! Records the steps of one pass.  Every model writes its layers with these,
//! so there is one place that knows how each shader takes its arguments.

use std::io;

use super::mat::{Loader, Mat, Tall};
use super::pipes::{Acts, Pipes, WIDEST_HEAD, WRITE, attention};
use super::vk::{Buf, Cmd, Gpu, Pipe, Place};
use crate::rows::{LISTED, MAX_ROWS, Said};

/// As in far.glsl: positions per workgroup of far_sum.comp, and how many a
/// row has to see before it is worth it.
const SEG: usize = 8192;
const LEAST: usize = 512;
/// Bytes of the lists that index.comp makes for `MAX_ROWS` rows: BEST in
/// attn.comp, and a number before them.
pub const PICKS: u64 = (MAX_ROWS * (1 + 512) * 4) as u64;

/// Where rows wait for a matrix: as f16 for the matrix cores, or as int8 with
/// scales.
#[derive(Clone, Copy, Default)]
pub struct Input {
    pub half: u64,
    pub ints: u64,
    pub scales: u64,
}

impl Input {
    pub fn half(b: &Buf) -> Input {
        Input { half: b.addr, ..Default::default() }
    }
}

/// What `quant.comp` works on; see `Acts` for what it does with it.
#[derive(Clone, Copy, Default)]
pub struct Quant {
    pub x: u64,
    pub n: usize,
    pub stride: usize,
    pub gain: u64,
    pub y: u64,
    pub stride2: usize,
    pub post: u64,
}

/// How queries and keys carry their position.
#[derive(Clone, Copy)]
pub enum Turn {
    /// Rotation pairs the two halves of a head.
    Halves,
    /// Rotation pairs neighbours.
    Neighbours,
    /// Not at all.
    None,
    /// As `Halves` within the first 64 values of a head, the rest stays.
    Front,
}

/// Sizes and places of one attention layer.
#[derive(Clone, Copy)]
pub struct Heads {
    pub nh: usize,
    pub nkv: usize,
    pub hd: usize,
    pub window: u32,
    pub turn: Turn,
    /// query norm; the key norm follows it
    pub qk_norm: u64,
    /// queries of this pass, and what attention makes of them
    pub q: u64,
    pub att: u64,
    pub k: u64,
    pub v: u64,
    /// the `Pass` that says which slots its cache uses, and how many bytes
    /// after it that of the next `MAX_ROWS` rows lies
    pub ps: u64,
    pub next: u64,
}

impl Heads {
    /// The same for block `b` of `MAX_ROWS` rows.
    fn block(self, b: u64) -> Heads {
        let row = (self.nh * self.hd * 4 * MAX_ROWS) as u64;
        Heads { q: self.q + b * row, att: self.att + b * row, ps: self.ps + b * self.next, ..self }
    }
}

pub struct Tape<'a> {
    pub g: &'a Gpu,
    pub c: &'a Cmd,
    pub p: &'a Pipes,
    pub rope: u64,
    pub ps: u64,
    /// rows of the pass
    pub t: u32,
    pub eps: f32,
    /// With it, the time after every step is written down under its name.
    pub stamps: Option<&'a mut Vec<&'static str>>,
}

impl Tape<'_> {
    pub fn begin(&self) -> io::Result<()> {
        self.g.begin(self.c)?;
        if self.stamps.is_some() {
            self.g.reset_stamps(self.c);
            self.g.stamp(self.c, 0);
        }
        Ok(())
    }

    /// Everything recorded so far finishes before what comes next.
    pub fn mark(&mut self, what: &'static str) {
        self.stamp(what);
        self.g.barrier(self.c);
    }

    pub fn stamp(&mut self, what: &'static str) {
        if let Some(v) = &mut self.stamps {
            v.push(what);
            self.g.stamp(self.c, v.len() as u32);
        }
    }

    pub fn go<const A: usize, const N: usize>(&self, pipe: Pipe, addrs: [u64; A], nums: [u32; N], groups: [u32; 3]) {
        self.g.dispatch(self.c, pipe, addrs, nums, groups);
    }

    /// Makes the input of `m`, in the form it wants.
    pub fn input(&self, m: &Mat, how: Acts, q: Quant, to: Input) {
        // a matrix for the matrix cores may be wider than its input: zeros follow
        self.quant(how, m.wide, q, to, if m.wide { m.nb as usize * 32 } else { q.n });
    }

    /// The same in a given form; rows are `width` values apart.
    pub fn quant(&self, how: Acts, half: bool, q: Quant, to: Input, width: usize) {
        let [a, b] = if half { [to.half, 0] } else { [to.ints, to.scales] };
        let nums = [q.n as u32, q.stride as u32, q.stride2 as u32, (width / 32) as u32, self.eps.to_bits()];
        self.go(self.p.quant(how, q.n, half), [q.x, q.gain, a, b, q.y, q.post], nums, [self.t, 1, 1]);
    }

    /// Every row times `m`, to `y` with `stride` values per row.
    pub fn mul(&self, mode: u32, m: &Mat, from: Input, y: u64, stride: usize) {
        self.mul_part(mode, m, 0, from, y, stride, (self.t, m.groups));
    }

    /// `mul` with every part of `m`, each to its own columns of `y`.
    pub fn mul_tall(&self, mode: u32, m: &Tall, from: Input, y: u64, stride: usize) {
        m.parts.iter().for_each(|(m, at)| self.mul(mode, m, from, y + *at as u64 * 4, stride));
    }

    /// Matrix number `which` of a buffer that holds several, for that many
    /// rows, and only the first `groups` of 64 weight rows.
    #[allow(clippy::too_many_arguments)]
    pub fn mul_part(&self, mode: u32, m: &Mat, which: usize, from: Input, y: u64, stride: usize, (rows, groups): (u32, u32)) {
        let (pipe, runs) = self.p.mul(m, mode, rows, groups);
        self.go(pipe, Self::places(m, which, from, y), self.sizes(m, stride), runs);
    }

    /// One matrix of every expert that `plan` lists; byte `at` of it says how
    /// many there are.
    #[allow(clippy::too_many_arguments)]
    pub fn mul_planned(&self, mode: u32, m: &Mat, from: Input, y: u64, stride: usize, plan: &Buf, at: u64) {
        let mut places = Self::places(m, 0, from, y);
        places[1] = plan.addr;
        self.g.dispatch_from(self.c, self.p.mul(m, mode, self.t, m.groups).0, places, self.sizes(m, stride), plan, at);
    }

    /// The same for batches of 16 rows: `crowd` lists the expert of each, and
    /// byte `at` of it says how many batches there are.
    #[allow(clippy::too_many_arguments)]
    pub fn mul_crowd(&self, mode: u32, m: &Mat, from: Input, y: u64, stride: usize, (plan, crowd, list): (&Buf, &Buf, u64), at: u64) {
        let mut places = Self::places(m, 0, from, y);
        (places[1], places[3]) = (plan.addr, crowd.addr + list);
        let mut sizes = self.sizes(m, stride);
        sizes[4] = 16;
        self.g.dispatch_from(self.c, self.p.mul(m, mode, 16, m.groups).0, places, sizes, crowd, at);
    }

    fn places(m: &Mat, which: usize, from: Input, y: u64) -> [u64; 5] {
        let (x, xs) = if m.wide { (from.half, 0) } else { (from.ints, from.scales) };
        [m.buf.addr + m.each * which as u64, m.scales, x, xs, y]
    }

    fn sizes(&self, m: &Mat, stride: usize) -> [u32; 5] {
        [m.nb, m.rows, stride as u32, m.groups, self.t.next_multiple_of(16)]
    }

    /// The blocks of `MAX_ROWS` rows of the pass, and how many rows each has.
    pub fn blocks(&self) -> impl Iterator<Item = (u64, u32)> + use<> {
        let (t, most) = (self.t, MAX_ROWS as u32);
        (0..t.div_ceil(most)).map(move |b| (b as u64, (t - b * most).min(most)))
    }

    /// Cuts rows of `width` values into heads: queries go to the work buffer,
    /// keys and values into the cache.
    pub fn split(&self, y: u64, width: usize, h: Heads) {
        let nums = [h.nh as u32, h.nkv as u32, h.hd as u32, self.eps.to_bits(), width as u32, h.turn as u32];
        for (b, t) in self.blocks() {
            let (h, y) = (h.block(b), y + b * (MAX_ROWS * width * 4) as u64);
            let places = [y, h.qk_norm, h.qk_norm + h.hd as u64 * 4, self.rope, h.q, h.k, h.v, h.ps];
            self.go(self.p.split, places, nums, [t, (h.nh + 2 * h.nkv) as u32, 1]);
        }
    }

    /// `picks`: the list of index.comp if it chose what to look at, else 0.
    pub fn attn(&self, h: Heads, picks: u64) {
        if let (Some(pipe), 0) = (self.p.shared, h.window) {
            for (b, t) in self.blocks() {
                let (h, picks) = (h.block(b), picks_of(picks, b));
                let nums = [h.nh as u32, h.nkv as u32, picks as u32, (picks >> 32) as u32];
                self.go(pipe, [h.q, h.k, h.v, h.att, h.ps], nums, [t, h.nkv as u32, 1]);
            }
            return;
        }
        for (b, t) in self.blocks() {
            self.attn_with(self.p.attn, h.block(b), t, picks_of(picks, b), 0);
        }
    }

    fn attn_with(&self, pipe: Pipe, h: Heads, t: u32, more: u64, segs: u32) {
        // one more address follows the numbers in this shader
        let nums = [h.nh as u32, h.nkv as u32, h.hd as u32, h.window, more as u32, (more >> 32) as u32, segs];
        self.go(pipe, [h.q, h.k, h.v, h.att, h.ps], nums, [t, h.nh as u32, 1]);
    }
}

/// The list of block `b`, if there are lists.
fn picks_of(picks: u64, b: u64) -> u64 {
    if picks == 0 { 0 } else { picks + b * PICKS }
}

/// Attention over a long text: the older part runs on the matrix cores, in
/// two steps.  far_score.comp says how much every query looks at every
/// position, far_sum.comp adds up the values.  Up to 64 queries share what is
/// read.  The weights in between take `weights` bytes, little enough for the
/// cache of the GPU, so a long text goes through in stretches.
pub struct Far {
    /// first the queries as f16, in the order `score` reads them
    ask: Pipe,
    asked: Buf,
    /// by blocks of 16 queries that a workgroup takes, less one
    score: [Pipe; 2],
    sum: [Pipe; 2],
    /// the same with other loads, for `MANY` blocks and more
    sum_many: Pipe,
    rest: Pipe,
    /// from the first step to the second: weights, then the highest scores
    weights: Buf,
    /// what the second step hands to `rest`, and how many parts per query
    parts: Buf,
    segs: u32,
    /// how often the two steps have to run, by block of rows and stretch: for
    /// layers that look at the whole text, then for those with a window
    args: Buf,
    most: usize,
}

/// How the queries of a pass share the work.
#[derive(Clone, Copy)]
struct Share {
    /// blocks of 16 queries per workgroup, and workgroups per key head
    at_once: usize,
    groups: usize,
    /// parts of the text in a stretch
    segs: usize,
}

impl Far {
    /// None if the GPU or the model cannot do it.  `seen` as in `Pipes::new`,
    /// `rows`: those of the widest pass.
    pub fn new(up: &Loader, (nh, nkv, hd): (usize, usize, usize), kv_slots: usize, seen: usize, rows: usize) -> io::Result<Option<Far>> {
        if !up.far || hd % 64 != 0 || hd > WIDEST_HEAD || nh % nkv != 0 {
            return Ok(None);
        }
        let one = |spv: &[u8], lanes: u32, blocks: u32, swap: u32| up.gpu.pipeline(spv, 32, &[hd as u32, blocks, (nh / nkv) as u32, lanes, swap]);
        let each = |spv: &[u8], lanes: u32| -> io::Result<[Pipe; 2]> { Ok([one(spv, lanes, 1, 1)?, one(spv, lanes, Self::AT_ONCE as u32, 1)?]) };
        let segs = kv_slots.div_ceil(SEG);
        let most = segs.div_ceil(Self::share(MAX_ROWS, (nh, nkv)).segs);
        Ok(Some(Far {
            ask: up.gpu.pipeline(spv!("far_ask"), 64, &[hd as u32, 0, (nh / nkv) as u32])?,
            asked: up.gpu.buffer(Self::asked(nh, hd) as u64, Place::Vram)?,
            score: each(spv!("far_score"), 32)?,
            sum: each(spv!("far_sum"), 256)?,
            sum_many: one(spv!("far_sum"), 256, Self::AT_ONCE as u32, 0)?,
            rest: attention(up.gpu, seen, false, true)?,
            weights: up.gpu.buffer((Self::weights(nh) + Self::weights(nh) / MAX_ROWS * 2) as u64, Place::Vram)?,
            parts: up.gpu.buffer((segs * Self::part(nh, hd)) as u64, Place::Vram)?,
            segs: segs as u32,
            args: up.gpu.buffer((rows.div_ceil(MAX_ROWS) * 2 * most) as u64 * Self::ARGS, Place::VramMapped)?,
            most,
        }))
    }

    /// Bytes of weights, f16: what the GPU's cache holds well, but at least
    /// one part of the text for a full pass.
    fn weights(nh: usize) -> usize {
        (32 << 20).max(MAX_ROWS * nh * 2 * SEG)
    }

    /// Bytes of the queries of a full pass as f16.
    fn asked(nh: usize, hd: usize) -> usize {
        MAX_ROWS * nh * hd * 2
    }

    /// Bytes it takes besides those per position: queries, weights, and an f32 for
    /// every `MAX_ROWS` of them.
    pub fn work(nh: usize, hd: usize) -> u64 {
        (Self::weights(nh) + Self::weights(nh) / MAX_ROWS * 2 + Self::asked(nh, hd)) as u64
    }

    /// Blocks of 16 queries per key head from which arithmetic is the limit,
    /// not memory (R9700, 60,000 positions, sums: 8 blocks take 405 us with
    /// swapped loads and 540 without, 12 blocks 560 and 510).
    const MANY: usize = 12;

    /// Blocks that one workgroup does together, where there are more than `FEW`:
    /// then reading the keys once for all of them wins.  Up to `FEW` go one by
    /// one, because more groups keep the GPU busier (one layer of RVN after
    /// 60,000 positions, 3 blocks: 520 us against 880, 8 blocks: 685 and 799).
    const FEW: usize = 8;
    const AT_ONCE: usize = 4;

    /// Bytes per stretch in `args`: x, y, z and nothing, for both steps.
    const ARGS: u64 = 32;

    /// Bytes for one part of the text: a score, a sum and the values.
    fn part(nh: usize, hd: usize) -> usize {
        MAX_ROWS * nh * (hd + 2) * 4
    }

    /// Bytes that every position of context costs.
    pub fn each(nh: usize, hd: usize) -> u64 {
        Self::part(nh, hd).div_ceil(SEG) as u64
    }

    fn share(t: usize, (nh, nkv): (usize, usize)) -> Share {
        let blocks = (t * (nh / nkv)).div_ceil(16);
        let at_once = if blocks <= Self::FEW { 1 } else { Self::AT_ONCE };
        let groups = blocks.div_ceil(at_once);
        Share { at_once, groups, segs: Self::weights(nh) / (groups * at_once * 16 * nkv * 2 * SEG) }
    }

    /// Before a pass of `t` rows after `past` positions: writes down how much
    /// there is to do, and says in how many stretches at most.  0: nothing for
    /// it.
    pub fn prepare(&self, past: usize, window: usize, t: usize, heads: (usize, usize, usize)) -> usize {
        let args = self.args.slice::<[[u32; 4]; 2]>();
        args.fill([[0; 4]; 2]);
        let blocks = args.chunks_exact_mut(2 * self.most).zip((0..t).step_by(MAX_ROWS));
        blocks.map(|(args, b)| self.block(args, past + b, window, (t - b).min(MAX_ROWS), heads)).max().unwrap_or(0)
    }

    /// The same for one block of rows.
    fn block(&self, args: &mut [[[u32; 4]; 2]], past: usize, window: usize, t: usize, (nh, nkv, hd): (usize, usize, usize)) -> usize {
        if past < LEAST {
            return 0;
        }
        let share = Self::share(t, (nh, nkv));
        let [whole, _] = [0, window].map(|window| {
            // the first position any row of this block sees
            let from = if window == 0 { 0 } else { (past + 1).saturating_sub(window).next_multiple_of(MAX_ROWS) / SEG * SEG };
            let tiles = (past.saturating_sub(from)) / MAX_ROWS;
            let each = share.segs * SEG / MAX_ROWS;
            let n = tiles.div_ceil(each);
            for i in 0..n {
                let tiles = (tiles - i * each).min(each);
                let runs = [[share.groups * nkv, tiles, 1, 0], [share.groups * nkv * (hd / 64), tiles.div_ceil(SEG / MAX_ROWS), 1, 0]];
                args[if window == 0 { 0 } else { self.most } + i] = runs.map(|r| r.map(|v| v as u32));
            }
            n
        });
        whole
    }

    /// Takes the place of `Tape::attn`.  `stretches`: from `prepare`.
    pub fn attn(&self, r: &Tape, h: Heads, stretches: usize) {
        for (b, t) in r.blocks() {
            if b > 0 {
                // the blocks share the buffers in between
                r.g.barrier(r.c);
            }
            self.attn_block(r, h.block(b), stretches, b * (2 * self.most) as u64, t);
        }
    }

    fn attn_block(&self, r: &Tape, h: Heads, stretches: usize, args: u64, t: u32) {
        let share = Self::share(t as usize, (h.nh, h.nkv));
        let (tiles, blocks) = (share.segs * SEG / MAX_ROWS, share.groups * share.at_once);
        let tops = self.weights.addr + Self::weights(h.nh) as u64;
        let (first, n) = if h.window == 0 { (0, stretches) } else { (self.most, stretches.min((h.window as usize / SEG + 2).div_ceil(share.segs))) };
        let pick = (share.at_once > 1) as usize;
        let sum = if blocks < Self::MANY { self.sum[pick] } else { self.sum_many };
        if n > 0 {
            r.go(self.ask, [h.q, self.asked.addr], [h.nh as u32, t, blocks as u32], [h.nh as u32, t, 1]);
            r.g.barrier(r.c);
        }
        for i in 0..n {
            let nums = [h.nh as u32, h.nkv as u32, h.window, t, (i * share.segs) as u32, tiles as u32, blocks as u32];
            let at = (args + (first + i) as u64) * Self::ARGS;
            r.g.dispatch_from(r.c, self.score[pick], [self.asked.addr, h.k, self.weights.addr, tops, h.ps], nums, &self.args, at);
            r.g.barrier(r.c);
            let [a, b, c, d, e, f, g] = nums;
            r.g.dispatch_from(r.c, sum, [h.v, self.weights.addr, tops, self.parts.addr, h.ps], [a, b, c, d, e, f, g, self.segs], &self.args, at + 16);
            r.g.barrier(r.c);
        }
        r.attn_with(self.rest, h, t, self.parts.addr, self.segs);
    }
}

/// The end of a pass: which token the exact model picks after every row.
pub struct Answers {
    logits: Buf,
    out: Buf,
    /// the likeliest tokens after every row
    list: Buf,
}

impl Answers {
    pub fn new(gpu: &Gpu, p: &mut Pipes, head: &Mat) -> io::Result<Answers> {
        p.need(gpu, head, WRITE)?;
        let rows = MAX_ROWS as u64;
        Ok(Answers {
            logits: gpu.buffer(rows * head.groups as u64 * 64 * 4, Place::Vram)?,
            out: gpu.buffer(rows * 4, Place::Readback)?,
            list: gpu.buffer(rows * (LISTED * size_of::<Said>()) as u64, Place::Readback)?,
        })
    }

    pub fn record(&self, r: &mut Tape, head: &Mat, from: Input) {
        let stride = head.groups * 64;
        r.mul(WRITE, head, from, self.logits.addr, stride as usize);
        r.mark("output head");
        r.go(r.p.choose, [self.logits.addr, r.ps, self.out.addr, self.list.addr], [head.rows, stride], [r.t, 1, 1]);
        r.mark("draw");
    }

    pub fn read(&self, t: usize) -> Vec<u32> {
        self.out.slice::<u32>()[..t].to_vec()
    }

    /// The likeliest tokens after row `row` of the last pass, best first.
    pub fn list(&self, row: usize) -> &[Said] {
        &self.list.slice::<Said>()[row * LISTED..][..LISTED]
    }
}

/// Where the time of a pass goes: (step, count, ms), slowest first.
pub type Steps = Vec<(&'static str, usize, f64)>;

/// Runs a recorded pass with one stamp after every step a few times and adds
/// up the time by name: (step, count, ms), slowest first.
pub fn profile(gpu: &Gpu, c: &Cmd, names: &[&'static str]) -> io::Result<Steps> {
    let mut sum: Steps = Vec::new();
    const RUNS: usize = 10;
    for _ in 0..RUNS {
        gpu.run(c)?;
        let ts = gpu.stamps(names.len() as u32 + 1)?;
        for (i, n) in names.iter().enumerate() {
            let ms = (ts[i + 1] - ts[i]) / 1e6 / RUNS as f64;
            match sum.iter_mut().find(|s| s.0 == *n) {
                Some(s) => {
                    s.1 += 1;
                    s.2 += ms;
                }
                None => sum.push((n, 1, ms)),
            }
        }
    }
    sum.iter_mut().for_each(|s| s.1 /= RUNS);
    sum.sort_by(|a, b| b.2.total_cmp(&a.2));
    Ok(sum)
}
