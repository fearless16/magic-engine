//! Records the steps of one pass.  Every model writes its layers with these,
//! so there is one place that knows how each shader takes its arguments.

use std::io;

use super::mat::{Loader, Mat, Tall};
use super::pipes::{Acts, PICK, Pipes, WRITE, attention};
use super::vk::{Buf, Cmd, Gpu, Pipe, Place};
use crate::rows::MAX_ROWS;

/// As in far.glsl: positions per workgroup of attn_cm.comp, and how many a
/// row has to see before it is worth it.
const SEG: usize = 2048;
const LEAST: usize = 1024;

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
    /// the `Pass` that says which slots its cache uses
    pub ps: u64,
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
        self.quant(how, m.wide, q, to, q.n);
    }

    /// The same in a given form; int8 rows are `width` values apart.
    pub fn quant(&self, how: Acts, half: bool, q: Quant, to: Input, width: usize) {
        let ([a, b], width) = if half { ([to.half, 0], 0) } else { ([to.ints, to.scales], width) };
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
        self.go(pipe, Self::places(m, which, from, y, 0, self.ps), self.sizes(m, stride), runs);
    }

    /// One matrix of every expert that `plan` lists; byte `at` of it says how
    /// many there are.
    #[allow(clippy::too_many_arguments)]
    pub fn mul_planned(&self, mode: u32, m: &Mat, from: Input, y: u64, stride: usize, plan: &Buf, at: u64) {
        let mut places = Self::places(m, 0, from, y, 0, self.ps);
        places[1] = plan.addr;
        self.g.dispatch_from(self.c, self.p.mul(m, mode, self.t, m.groups).0, places, self.sizes(m, stride), plan, at);
    }

    fn places(m: &Mat, which: usize, from: Input, y: u64, best: u64, ps: u64) -> [u64; 7] {
        let (x, xs) = if m.wide { (from.half, 0) } else { (from.ints, from.scales) };
        [m.buf.addr + m.each * which as u64, m.scales, x, xs, y, best, ps]
    }

    fn sizes(&self, m: &Mat, stride: usize) -> [u32; 5] {
        [m.nb, m.rows, stride as u32, m.groups, self.t.next_multiple_of(16)]
    }

    /// Cuts rows of `width` values into heads: queries go to the work buffer,
    /// keys and values into the cache.
    pub fn split(&self, y: u64, width: usize, h: Heads) {
        let places = [y, h.qk_norm, h.qk_norm + h.hd as u64 * 4, self.rope, h.q, h.k, h.v, h.ps];
        let nums = [h.nh as u32, h.nkv as u32, h.hd as u32, self.eps.to_bits(), width as u32, h.turn as u32];
        self.go(self.p.split, places, nums, [self.t, (h.nh + 2 * h.nkv) as u32, 1]);
    }

    /// `picks`: the list of index.comp if it chose what to look at, else 0.
    pub fn attn(&self, h: Heads, picks: u64) {
        self.attn_with(self.p.attn, h, picks, 0);
    }

    fn attn_with(&self, pipe: Pipe, h: Heads, more: u64, segs: u32) {
        // one more address follows the numbers in this shader
        let nums = [h.nh as u32, h.nkv as u32, h.hd as u32, h.window, more as u32, (more >> 32) as u32, segs];
        self.go(pipe, [h.q, h.k, h.v, h.att, h.ps], nums, [self.t, h.nh as u32, 1]);
    }
}

/// Attention over a long text: the older part runs on the matrix cores.
pub struct Far {
    cores: Pipe,
    rest: Pipe,
    /// what the first step hands to the second, and how many parts per query
    parts: Buf,
    segs: u32,
    /// how often the first step has to run: for layers that look at the whole
    /// text, then for those with a window
    args: Buf,
}

impl Far {
    /// None if the GPU or the model cannot do it.  `seen` as in `Pipes::new`.
    pub fn new(up: &Loader, (nh, hd): (usize, usize), kv_slots: usize, seen: usize) -> io::Result<Option<Far>> {
        // the shader as built for so many values per head, and its lanes
        let (cores, lanes) = match hd {
            128 => (&spv!("attn_cm")[..], 512),
            256 => (&spv!("attn_cm_256")[..], 256),
            _ => return Ok(None),
        };
        if !up.far {
            return Ok(None);
        }
        let segs = kv_slots.div_ceil(SEG);
        Ok(Some(Far {
            cores: up.gpu.pipeline(cores, 32, &[0, 0, 0, lanes])?,
            rest: attention(up.gpu, seen, false, true)?,
            parts: up.gpu.buffer((segs * Self::part(nh, hd)) as u64, Place::Vram)?,
            segs: segs as u32,
            args: up.gpu.buffer(32, Place::VramMapped)?,
        }))
    }

    /// Bytes for one part of the text: a score, a sum and the values.
    fn part(nh: usize, hd: usize) -> usize {
        MAX_ROWS * nh * (hd + 2) * 4
    }

    /// Bytes that every position of context costs.
    pub fn each(nh: usize, hd: usize) -> u64 {
        Self::part(nh, hd).div_ceil(SEG) as u64
    }

    /// Could a row after `past` positions have anything to do for it?
    pub fn useful(past: usize) -> bool {
        past >= LEAST
    }

    /// How often attn_cm.comp runs for `t` rows after `past` positions: 16 queries
    /// at a time, parts of the text, and key heads.  Queries change fastest, so
    /// those that read the same keys run together and share the cache.
    pub(super) fn runs(past: usize, window: usize, t: usize, (nh, nkv): (usize, usize)) -> [u32; 3] {
        // the first position any row of this pass sees
        let from = if window == 0 { 0 } else { (past + 1).saturating_sub(window).next_multiple_of(MAX_ROWS) };
        [(t * (nh / nkv)).div_ceil(16), past.div_ceil(SEG) - from / SEG, nkv].map(|v| v as u32)
    }

    /// Before a pass of `t` rows that uses it.
    pub fn prepare(&self, past: usize, window: usize, t: usize, heads: (usize, usize)) {
        for (at, window) in [(0, 0), (4, window)] {
            self.args.slice::<u32>()[at..at + 3].copy_from_slice(&Self::runs(past, window, t, heads));
        }
    }

    /// Takes the place of `Tape::attn`.
    pub fn attn(&self, r: &Tape, h: Heads) {
        let nums = [h.nh as u32, h.nkv as u32, h.hd as u32, h.window, r.t, self.segs];
        let at = if h.window > 0 { 16 } else { 0 };
        r.g.dispatch_from(r.c, self.cores, [h.q, h.k, h.v, self.parts.addr, h.ps], nums, &self.args, at);
        r.g.barrier(r.c);
        r.attn_with(self.rest, h, self.parts.addr, self.segs);
    }
}

/// The end of a pass: which token the exact model picks after every row.
pub struct Answers {
    best: Buf,
    logits: Buf,
    out: Buf,
}

impl Answers {
    pub fn new(gpu: &Gpu, p: &mut Pipes, head: &Mat) -> io::Result<Answers> {
        p.need(gpu, head, PICK)?;
        p.need(gpu, head, WRITE)?;
        let (rows, teams, groups) = (MAX_ROWS as u64, head.teams(head.groups) as u64, head.groups as u64);
        Ok(Answers { best: gpu.buffer(rows * teams * 8, Place::Vram)?, logits: gpu.buffer(rows * groups * 64 * 4, Place::Vram)?, out: gpu.buffer(MAX_ROWS as u64 * 4, Place::Readback)? })
    }

    /// `limited`: draws from the likeliest tokens only (`Sampling::limited`).
    pub fn record(&self, r: &mut Tape, head: &Mat, from: Input, limited: bool) {
        if limited {
            let stride = head.groups * 64;
            r.mul(WRITE, head, from, self.logits.addr, stride as usize);
            r.mark("output head");
            r.go(r.p.choose, [self.logits.addr, r.ps, self.out.addr], [head.rows, stride], [r.t, 1, 1]);
        } else {
            let (pipe, runs) = r.p.mul(head, PICK, r.t, head.groups);
            r.go(pipe, Tape::places(head, 0, from, 0, self.best.addr, r.ps), r.sizes(head, 0), runs);
            r.mark("output head");
            r.go(r.p.pick, [self.best.addr, self.out.addr], [runs[1]], [r.t, 1, 1]);
        }
    }

    pub fn read(&self, t: usize) -> Vec<u32> {
        self.out.slice::<u32>()[..t].to_vec()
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
