//! The exact model on the GPU.  One pass takes up to 64 rows that form a tree
//! of guesses; the weights are read once however many rows there are.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::io;
use std::path::Path;

use crate::draft::Guess;
use crate::flash::{Flash, Step};
use crate::loader::gguf::{GgufFileIndex, scan_gguf};
use crate::mem;
use crate::vk::{Buf, Cmd, Gpu, Pipe, Place};
use crate::weights::{Kind, LANES, Raw, Source, f32_to_f16, interleave, interleave_rows, interleave_wide, invalid};

pub const MAX_ROWS: usize = 64;
/// Parent of a row that follows the committed text directly.
pub const ROOT: usize = usize::MAX;
/// Subgroups that share the work of one attention head.
const ATTN_WAVES: u32 = 8;
/// Subgroups a matmul should keep busy to reach full memory speed.
const BUSY: u32 = 512;

/// Matrix on the GPU, 64 rows interleaved word by word.
pub struct Mat {
    pub buf: Buf,
    scales: u64,
    pub rows: u32,
    pub kind: Kind,
    /// 32-value blocks per row
    pub nb: u32,
    /// of 64 rows; of one matrix, if the buffer holds several
    pub groups: u32,
    /// Bytes of one matrix, if the buffer holds several.
    pub each: u64,
    /// log2 of the subgroups per workgroup; fixed per matrix, so results do
    /// not depend on how many rows a pass has
    waves: usize,
    /// Laid out for the matrix cores, which take f16 activations.
    pub wide: bool,
    pub split: Split,
}

/// How matmul_f16.comp shares out one matrix.  Fixed per matrix, so results
/// do not depend on the number of rows in a pass.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Split {
    /// Sets of 16 weight rows per subgroup.
    sets: u32,
    /// Subgroups that share the columns.
    stretches: u32,
    /// Rows of x at a time, at most.
    pub most: u32,
}

impl Split {
    /// The fastest one for all matrix sizes of a 30B model (`magic probe`).
    const BIG: Split = Split { sets: 2, stretches: 2, most: 64 };

    pub fn new(sets: u32, stretches: u32, most: u32) -> Split {
        assert!(stretches * most <= 128 && 128 / sets * stretches <= 1024, "32 KB of shared memory, 1024 lanes");
        Split { sets, stretches, most }
    }
}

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

pub struct Shape {
    pub layers: usize,
    pub d: usize,
    pub nh: usize,
    nkv: usize,
    pub hd: usize,
    ffn: usize,
    pub vocab: usize,
    pub eps: f32,
    pub theta: f32,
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
        let ok = [self.layers, self.d, self.nh, self.nkv, self.hd, self.ffn].into_iter().all(sane) && self.nh * self.hd <= 1 << 20 && self.nh.is_multiple_of(self.nkv) && [self.d, self.hd, self.ffn].iter().all(|v| v.is_multiple_of(32));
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

/// Matmul modes of matmul.glsl.
pub const WRITE: u32 = 0;
const ADD: u32 = 1;
pub const PICK: u32 = 2;

/// Lanes for a step over `n` values in blocks of 32.
fn lanes(n: usize) -> u32 {
    (n as u32 / 32).next_power_of_two().clamp(64, 512)
}

pub struct Pipes {
    /// by weight type, mode and subgroups per workgroup: 1, 2, 4 and 8 rows
    /// at a time
    mul: HashMap<(Kind, u32, usize), [Pipe; 4]>,
    /// by mode, lanes and whether the values go out as f16 for `wide`
    quant: HashMap<(u32, u32, bool), Pipe>,
    /// matmul_f16 by weight type, mode and split: 16, 32, 48 and 64 rows at a time
    wide: HashMap<(Kind, u32, Split), Vec<Pipe>>,
    pub split: Pipe,
    pub attn: Pipe,
    pub pick: Pipe,
}

impl Pipes {
    pub fn new(gpu: &Gpu, kv_slots: usize) -> io::Result<Pipes> {
        Ok(Pipes {
            mul: HashMap::new(),
            quant: HashMap::new(),
            wide: HashMap::new(),
            split: gpu.pipeline(include_bytes!("shaders/split.spv"), 64, &[])?,
            attn: gpu.pipeline(include_bytes!("shaders/attn.spv"), 64, &[kv_slots as u32, 0, 0, 64 * ATTN_WAVES])?,
            pick: gpu.pipeline(include_bytes!("shaders/pick.spv"), 64, &[])?,
        })
    }

    /// The matmul_f16 pipeline for `rows` rows, and how often it has to run.
    pub fn cores(&self, m: &Mat, mode: u32, rows: u32) -> (Pipe, u32) {
        let at_once = rows.min(m.split.most);
        (self.wide[&(m.kind, mode, m.split)][(at_once - 1) as usize / 16], rows.div_ceil(at_once.next_multiple_of(16)))
    }

    pub fn quantizer(&self, mode: u32, n: usize) -> Pipe {
        self.quant[&(mode, lanes(n), true)]
    }

    pub fn need(&mut self, gpu: &Gpu, m: &Mat, mode: u32) -> io::Result<()> {
        if m.wide {
            if let Entry::Vacant(e) = self.wide.entry((m.kind, mode, m.split)) {
                let Split { sets, stretches, most } = m.split;
                let one = |rows: u32| gpu.pipeline(include_bytes!("shaders/matmul_f16.spv"), 32, &[rows, mode, sets, 32 * (4 / sets) * stretches, m.kind.code()]);
                e.insert((1..=most / 16).map(|n| one(n * 16)).collect::<io::Result<_>>()?);
            }
            return Ok(());
        }
        if let Entry::Vacant(e) = self.mul.entry((m.kind, mode, m.waves)) {
            let spv: &[u8] = match m.kind {
                Kind::Q8 => include_bytes!("shaders/matmul.spv"),
                Kind::Q4K => include_bytes!("shaders/matmul_q4k.spv"),
                k => return Err(invalid(format!("{k:?} weights need a GPU with matrix cores"))),
            };
            let one = |rows: u32| gpu.pipeline(spv, 64, &[rows, mode, 0, 64 << m.waves]);
            e.insert([one(1)?, one(2)?, one(4)?, one(8)?]);
        }
        Ok(())
    }

    pub fn need_quant(&mut self, gpu: &Gpu, mode: u32, n: usize, half: bool) -> io::Result<()> {
        if let Entry::Vacant(e) = self.quant.entry((mode, lanes(n), half)) {
            e.insert(gpu.pipeline(include_bytes!("shaders/quant.spv"), 64, &[mode, half as u32, 0, lanes(n)])?);
        }
        Ok(())
    }
}

pub struct Work {
    pub x: Buf,
    pub y: Buf,
    pub xq: Buf,
    pub xs: Buf,
    /// activations as f16, 16 rows by 16 columns at a time
    pub xh: Buf,
    pub q: Buf,
    pub att: Buf,
    best: Buf,
    out: Buf,
    pub pass: Buf,
}

/// Which text is in the KV cache, and where.
struct Slots {
    text: Vec<u32>,
    used: Vec<u32>,
    free: Vec<u32>,
}

/// Asks the GPU how it spreads a 16x16 matrix over 32 lanes.  The Vulkan spec
/// leaves that open; matmul_f16.comp needs lane r + 16h to hold 8 neighbours.
fn matrix_cores(gpu: &Gpu) -> io::Result<bool> {
    if !gpu.matrix_cores {
        return Ok(false);
    }
    let (index, seen) = (gpu.buffer(512, Place::VramMapped)?, gpu.buffer(1024, Place::VramMapped)?);
    index.slice::<u16>().iter_mut().enumerate().for_each(|(i, v)| *v = f32_to_f16(i as f32));
    let p = gpu.pipeline(include_bytes!("shaders/owner.spv"), 32, &[0, 0, 0, 32])?;
    let c = gpu.cmd()?;
    gpu.begin(&c)?;
    gpu.dispatch(&c, p, &[index.addr, seen.addr], [1, 1, 1]);
    gpu.end(&c)?;
    gpu.run(&c)?;
    let ok = seen.slice::<u32>().iter().enumerate().all(|(i, &v)| {
        let (lane, e) = (i / 8, i % 8);
        v as usize == lane % 16 * 16 + lane / 16 * 8 + e
    });
    gpu.free(index);
    gpu.free(seen);
    Ok(ok)
}

/// Puts data into GPU memory while a model loads.
pub struct Loader<'a> {
    pub gpu: &'a Gpu,
    stage: Buf,
    up: Cmd,
    /// The GPU has matrix cores that work the way matmul_f16.comp needs.
    pub wide: bool,
    weights: u64,
}

impl<'a> Loader<'a> {
    pub fn new(gpu: &'a Gpu) -> io::Result<Loader<'a>> {
        Ok(Loader { stage: gpu.buffer(64 << 20, Place::Ram)?, up: gpu.cmd()?, wide: matrix_cores(gpu)?, gpu, weights: 0 })
    }

    pub fn put(&mut self, data: &[u8]) -> io::Result<Buf> {
        let b = self.gpu.buffer(data.len() as u64, Place::Vram)?;
        self.gpu.upload(&self.up, &self.stage, &b, 0, data)?;
        Ok(b)
    }

    pub fn floats(&mut self, v: &[f32]) -> io::Result<Buf> {
        self.put(&v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>())
    }

    pub fn mat(&mut self, parts: &[Raw]) -> io::Result<Mat> {
        let kind = parts[0].kind;
        let rows: usize = parts.iter().map(|p| p.rows).sum();
        let (data, scales) = interleave(parts)?;
        self.weights += data.len() as u64;
        let buf = self.put(&data)?;
        let (nb, groups) = ((parts[0].cols / 32) as u32, rows.div_ceil(LANES) as u32);
        // a subgroup should get at least 4 blocks, and whole units
        let least = kind.unit().max(4);
        let waves = (0..4).find(|w| groups << w >= BUSY || nb >> (w + 1) < least).unwrap_or(4);
        Ok(Mat { scales: buf.addr + scales as u64, buf, rows: rows as u32, kind, nb, groups, each: 0, waves, wide: false, split: Split::BIG })
    }

    /// For the matrix cores if they can take it, else as `mat`.
    pub fn mat_wide(&mut self, parts: &[Raw]) -> io::Result<Mat> {
        let rows: usize = parts.iter().map(|p| p.rows).sum();
        if !self.wide || !rows.is_multiple_of(LANES) || parts.iter().any(|p| p.kind != Kind::Q4K || p.cols != parts[0].cols) {
            return self.mat(parts);
        }
        let data = interleave_wide(&parts.iter().collect::<Vec<_>>());
        self.weights += data.len() as u64;
        let buf = self.put(&data)?;
        Ok(Mat { scales: 0, buf, rows: rows as u32, kind: Kind::Q4K, nb: (parts[0].cols / 32) as u32, groups: rows.div_ceil(LANES) as u32, each: 0, waves: 0, wide: true, split: Split::BIG })
    }

    /// `count` matrices for the matrix cores in one buffer; `row(r)` is row r
    /// of all of them.  Every matrix but the last needs whole groups of 64.
    pub fn cores<'b>(&mut self, split: Split, kind: Kind, count: usize, rows: usize, cols: usize, row: impl Fn(usize) -> Option<&'b [u8]> + Sync) -> io::Result<Mat> {
        if !self.wide {
            return Err(invalid("this model needs a GPU with 16x16 matrix cores"));
        }
        if !cols.is_multiple_of(256) || count > 1 && !rows.is_multiple_of(LANES) {
            return Err(invalid(format!("a matrix of {rows} x {cols} does not fit the matrix cores")));
        }
        let data = interleave_rows(kind, count * rows, cols, row);
        self.weights += data.len() as u64;
        Ok(Mat { scales: 0, buf: self.put(&data)?, rows: rows as u32, kind, nb: (cols / 32) as u32, groups: rows.div_ceil(LANES) as u32, each: (data.len() / count) as u64, waves: 0, wide: true, split })
    }

    /// Bytes of weights one pass reads.
    pub fn done(self) -> u64 {
        self.gpu.free(self.stage);
        self.weights
    }
}

/// Models made of attention and feed-forward layers only.
pub struct Dense {
    gpu: Gpu,
    pub shape: Shape,
    embd: Raw,
    head: Mat,
    out_norm: Buf,
    rope: Buf,
    layers: Vec<Layer>,
    p: Pipes,
    w: Work,
    cmds: Vec<Option<Cmd>>,
    slots: Slots,
    flash: Option<Flash>,
    pub ctx: usize,
    pub weight_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MatPush {
    pub p: [u64; 7],
    pub nb: u32,
    pub rows: u32,
    pub stride: u32,
    pub groups: u32,
    pub batch: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct QuantPush {
    pub p: [u64; 6],
    pub n: u32,
    pub stride: u32,
    pub stride2: u32,
    pub ostride: u32,
    pub eps: f32,
    pub pad: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SplitPush {
    pub p: [u64; 8],
    pub nh: u32,
    pub nkv: u32,
    pub hd: u32,
    pub eps: f32,
    pub width: u32,
    pub turn: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AttnPush {
    pub p: [u64; 5],
    pub nh: u32,
    pub nkv: u32,
    pub hd: u32,
    pub window: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PickPush {
    pub p: [u64; 2],
    pub groups: u32,
    pub pad: u32,
}

/// Word offsets inside the `Pass` buffer of common.glsl.
pub const POS: usize = 8;
pub const SLOT: usize = POS + MAX_ROWS;
pub const NANC: usize = SLOT + MAX_ROWS;
pub const ANC: usize = NANC + MAX_ROWS;
pub const PAST: usize = ANC + MAX_ROWS * MAX_ROWS;

pub fn pass_bytes(kv_slots: usize) -> u64 {
    ((PAST + kv_slots) * 4) as u64
}

fn width(rows: usize) -> (usize, u32) {
    match rows {
        1 => (0, 1),
        2 => (1, 2),
        3 | 4 => (2, 4),
        _ => (3, 8),
    }
}

#[derive(Clone, Copy, Default)]
pub struct Sampling {
    /// 0 picks the most likely token.
    pub temperature: f32,
    pub seed: u32,
}

/// What `quant.comp` works on; see there for the modes.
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
    pub k: u64,
    pub v: u64,
}

/// Records the steps of one pass over `t` rows.
pub struct Rec<'a> {
    pub g: &'a Gpu,
    pub c: &'a Cmd,
    pub p: &'a Pipes,
    pub w: &'a Work,
    pub rope: u64,
    pub ps: u64,
    pub t: u32,
    pub eps: f32,
    pub stamps: Option<&'a mut Vec<&'static str>>,
}

impl Rec<'_> {
    /// Everything recorded so far finishes before what comes next.
    pub fn mark(&mut self, what: &'static str) {
        if let Some(v) = &mut self.stamps {
            v.push(what);
            self.g.stamp(self.c, v.len() as u32);
        }
        self.g.barrier(self.c);
    }

    /// Quantize to the usual place.
    pub fn quant(&self, mode: u32, q: Quant) {
        self.quant_to(mode, false, q, [self.w.xq.addr, self.w.xs.addr], q.n);
    }

    pub fn quant_to(&self, mode: u32, half: bool, q: Quant, [xq, xs]: [u64; 2], ostride: usize) {
        let push = QuantPush {
            p: [q.x, q.gain, xq, xs, q.y, q.post],
            n: q.n as u32,
            stride: q.stride as u32,
            stride2: q.stride2 as u32,
            ostride: (ostride / 32) as u32,
            eps: self.eps,
            pad: 0,
        };
        self.g.dispatch(self.c, self.p.quant[&(mode, lanes(q.n), half)], &push, [self.t, 1, 1]);
    }

    pub fn mul(&self, mode: u32, m: &Mat, y: u64, stride: usize) {
        self.mul_from(mode, m, self.w.xq.addr, self.w.xs.addr, y, stride);
    }

    /// The input of `m`, in the form it wants.
    pub fn input(&self, m: &Mat, mode: u32, q: Quant) {
        if m.wide {
            self.quant_to(mode, true, q, [self.w.xh.addr, 0], 0);
        } else {
            self.quant(mode, q);
        }
    }

    pub fn mul_from(&self, mode: u32, m: &Mat, xq: u64, xs: u64, y: u64, stride: usize) {
        if m.wide {
            let (pipe, runs) = self.p.cores(m, mode, self.t);
            let push = MatPush { p: [m.buf.addr, 0, self.w.xh.addr, 0, y, self.w.best.addr, self.ps], nb: m.nb, rows: m.rows, stride: stride as u32, groups: m.groups, batch: 0 };
            self.g.dispatch(self.c, pipe, &push, [runs, m.groups, 1]);
            return;
        }
        let pipes = &self.p.mul[&(m.kind, mode, m.waves)];
        let (ix, nt) = width(self.t as usize);
        let push = MatPush { p: [m.buf.addr, m.scales, xq, xs, y, self.w.best.addr, self.ps], nb: m.nb, rows: m.rows, stride: stride as u32, groups: m.groups, batch: 0 };
        self.g.dispatch(self.c, pipes[ix], &push, [self.t.div_ceil(nt), m.groups, 1]);
    }

    /// Queries go to the work buffer, keys and values into the cache.
    pub fn split(&self, y: u64, width: usize, h: Heads) {
        let push = SplitPush {
            p: [y, h.qk_norm, h.qk_norm + h.hd as u64 * 4, self.rope, self.w.q.addr, h.k, h.v, self.ps],
            nh: h.nh as u32,
            nkv: h.nkv as u32,
            hd: h.hd as u32,
            eps: self.eps,
            width: width as u32,
            turn: h.turn as u32,
        };
        self.g.dispatch(self.c, self.p.split, &push, [self.t, (h.nh + 2 * h.nkv) as u32, 1]);
    }

    pub fn attn(&self, h: Heads) {
        let push = AttnPush { p: [self.w.q.addr, h.k, h.v, self.w.att.addr, self.ps], nh: h.nh as u32, nkv: h.nkv as u32, hd: h.hd as u32, window: h.window };
        self.g.dispatch(self.c, self.p.attn, &push, [self.t, h.nh as u32, 1]);
    }
}

/// Parents of `n` rows that follow each other.
pub fn chain(n: usize) -> Vec<usize> {
    (0..n).map(|i| if i == 0 { ROOT } else { i - 1 }).collect()
}

/// Chooses this pass's cache slots and says what every row sees.
pub fn write_pass(ps: &mut [u32], past: usize, sm: Sampling, (scale, cap): (f32, f32), rows: &[(usize, u32)]) {
    ps[0] = past as u32;
    ps[1] = if sm.temperature > 0.0 { 1.0 / sm.temperature } else { 0.0f32 }.to_bits();
    ps[2] = sm.seed;
    ps[3] = scale.to_bits();
    ps[4] = cap.to_bits();
    let mut seen: Vec<Vec<u32>> = Vec::with_capacity(rows.len());
    for (i, &(parent, slot)) in rows.iter().enumerate() {
        let mut a = if parent == ROOT {
            Vec::new()
        } else {
            assert!(parent < i, "a parent comes before its children");
            seen[parent].clone()
        };
        a.push(slot);
        ps[POS + i] = (past + a.len() - 1) as u32;
        ps[SLOT + i] = slot;
        ps[NANC + i] = a.len() as u32;
        ps[ANC + i * MAX_ROWS..][..a.len()].copy_from_slice(&a);
        seen.push(a);
    }
}

impl Dense {
    /// Can this engine run the model?  Says why not.
    pub fn supports(idx: &GgufFileIndex) -> Result<(), String> {
        let arch = idx.architecture().unwrap_or("unknown");
        if !["qwen3", "muse-glimmer"].contains(&arch) {
            return Err(format!("architecture '{arch}' is not supported"));
        }
        match idx.tensors.iter().find(|t| t.dimensions.len() == 2 && Kind::of(t.ggml_type).is_none_or(|k| !k.plain())) {
            Some(t) => Err(format!("weight type {} is not supported, only Q8_0 and Q4_K", t.ggml_type)),
            None => Ok(()),
        }
    }

    pub fn load(path: &Path, ctx: usize, drafter: Option<&Path>) -> io::Result<Dense> {
        let idx = scan_gguf(path)?;
        Self::supports(&idx).map_err(invalid)?;
        let arch = idx.architecture().unwrap_or("unknown").to_string();
        let tied = idx.tensor("output.weight").is_none();
        let src = Source::open(path, idx)?;
        let mut s = Shape::read(&src, &arch)?;
        // attention keeps one score per position in 32 KB of shared GPU memory
        let ctx = ctx.min(6900);
        let kv_slots = ctx + MAX_ROWS;
        let windows: Vec<u32> = match (src.int("attention.sliding_window"), src.list("attention.sliding_window_pattern")) {
            (Ok(w), Ok(p)) if p.len() == s.layers => p.iter().map(|&on| if on == 1 { w as u32 } else { 0 }).collect(),
            _ => vec![0; s.layers],
        };

        let gpu = Gpu::open()?;
        s.check()?;
        let kv_bytes = (kv_slots * s.nkv * s.hd * 2) as u64;
        let mut need = std::fs::metadata(path)?.len() + kv_bytes * 2 * s.layers as u64 + (256 << 20);
        if let Some(d) = drafter {
            need += std::fs::metadata(d)?.len() + (256 << 20);
        }
        mem::check_vram(&gpu, need)?;

        let mut up = Loader::new(&gpu)?;
        let embd = src.matrix("token_embd.weight")?;
        s.vocab = embd.rows;
        let embd = embd.sized("token_embd.weight", s.vocab, s.d)?;
        let mat = |name: &str, rows: usize, cols: usize| src.matrix(name)?.sized(name, rows, cols);
        // matmul_f16 only replaces its output, which is all the gated layers need
        let put = |up: &mut Loader, parts: &[Raw]| if s.gated { up.mat_wide(parts) } else { up.mat(parts) };
        let head = if tied { put(&mut up, std::slice::from_ref(&embd))? } else { put(&mut up, &[mat("output.weight", s.vocab, s.d)?])? };
        let out_norm = up.floats(&src.vector("output_norm.weight", s.d)?)?;
        let half = s.hd / 2;
        let mut rope = Vec::with_capacity(kv_slots * s.hd);
        for p in 0..kv_slots {
            for i in 0..half {
                let (sn, c) = (p as f32 * s.theta.powf(-(2.0 * i as f32) / s.hd as f32)).sin_cos();
                rope.extend([c, sn]);
            }
        }
        let rope = up.floats(&rope)?;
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
                k: gpu.buffer(kv_bytes, Place::Vram)?,
                v: gpu.buffer(kv_bytes, Place::Vram)?,
                window,
            });
        }

        let mut p = Pipes::new(&gpu, kv_slots)?;
        p.need(&gpu, &head, PICK)?;
        let into_x = if s.gated { WRITE } else { ADD };
        for l in &layers {
            for (m, mode) in [(&l.qkv, WRITE), (&l.wo, into_x), (&l.gu, WRITE), (&l.wd, into_x)] {
                p.need(&gpu, m, mode)?;
            }
        }
        for (mode, n) in [(1, s.d), (4, s.d), (0, s.nh * s.hd), (3, s.nh * s.hd), (2, s.ffn)] {
            p.need_quant(&gpu, mode, n, false)?;
            p.need_quant(&gpu, mode, n, s.gated && up.wide)?;
        }

        let flash = match drafter {
            Some(d) => Some(Flash::load(d, &mut up, &mut p, &s, &head, kv_slots)?),
            None => None,
        };
        let r = MAX_ROWS as u64;
        let (df, dy) = flash.as_ref().map_or((0, 0), |f| f.widths());
        let widest = s.d.max(s.nh * s.hd).max(s.ffn).max(df) as u64;
        let wide_y = ((2 * s.nh + 2 * s.nkv) * s.hd).max(2 * s.ffn).max(s.d).max(dy) as u64;
        let v = |n: u64| gpu.buffer(n, Place::Vram);
        let w = Work {
            x: gpu.buffer(r * s.d as u64 * 4, Place::VramMapped)?,
            y: v(r * wide_y * 4)?,
            xq: v(r * widest)?,
            xs: v(r * widest / 4)?,
            xh: v(if s.gated || flash.is_some() { r * widest * 2 } else { 0 })?,
            q: v(r * (s.nh * s.hd) as u64 * 4)?,
            att: v(r * (s.nh * s.hd) as u64 * 4)?,
            best: v(r * head.groups as u64 * 8)?,
            out: gpu.buffer(r * 4, Place::Readback)?,
            pass: gpu.buffer(pass_bytes(kv_slots), Place::VramMapped)?,
        };
        let weight_bytes = up.done();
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
            cmds: (0..=MAX_ROWS).map(|_| None).collect(),
            slots: Slots { text: Vec::new(), used: Vec::new(), free: (0..kv_slots as u32).rev().collect() },
            flash,
            ctx,
            weight_bytes,
        })
    }

    pub fn gpu_name(&self) -> &str {
        &self.gpu.name
    }

    pub fn vram_used(&self) -> u64 {
        self.gpu.vram_used()
    }

    pub fn has_drafter(&self) -> bool {
        self.flash.is_some()
    }

    /// Record the whole forward pass for `t` rows.
    /// With `stamps`, the time after every step is written down under its name.
    fn record(&self, t: usize, stamps: Option<&mut Vec<&'static str>>) -> io::Result<Cmd> {
        let (g, s, w) = (&self.gpu, &self.shape, &self.w);
        let c = g.cmd()?;
        let mut r = Rec { g, c: &c, p: &self.p, w, rope: self.rope.addr, ps: w.pass.addr, t: t as u32, eps: s.eps, stamps };
        let (d, qd, qkv) = (s.d, s.nh * s.hd, (s.nh + 2 * s.nkv) * s.hd);
        let wide = if s.gated { qkv + qd } else { qkv };
        let x = Quant { x: w.x.addr, n: d, stride: d, y: w.y.addr, stride2: d, ..Default::default() };
        g.begin(&c)?;
        g.reset_stamps(&c);
        g.stamp(&c, 0);
        for (i, l) in self.layers.iter().enumerate() {
            let nrm = |at: usize| l.norms.addr + at as u64 * 4;
            if i == 0 || !s.gated {
                r.input(&l.qkv, 1, Quant { gain: nrm(0), ..x });
                r.mark("quant");
            }
            if let Some(f) = &self.flash {
                f.tap(&r, i, w.x.addr);
            }
            r.mul(WRITE, &l.qkv, w.y.addr, wide);
            r.mark("matmul");
            // Muse Glimmer: only the layers with a window know positions
            let turn = match (s.gated, l.window) {
                (false, _) => Turn::Halves,
                (true, 0) => Turn::None,
                (true, _) => Turn::Neighbours,
            };
            let h = Heads { nh: s.nh, nkv: s.nkv, hd: s.hd, window: l.window, turn, qk_norm: nrm(2 * d), k: l.k.addr, v: l.v.addr };
            r.split(w.y.addr, wide, h);
            r.mark("split heads");
            r.attn(h);
            r.mark("attention");
            let att = Quant { x: w.att.addr, n: qd, stride: qd, y: w.y.addr + qkv as u64 * 4, stride2: wide, ..Default::default() };
            let gu = Quant { x: w.y.addr, n: s.ffn, stride: 2 * s.ffn, ..Default::default() };
            if s.gated {
                let post = |at: usize| nrm(2 * d + 2 * s.hd + at * d);
                let (into, next) = self.layers.get(i + 1).map_or((&self.head, self.out_norm.addr), |l| (&l.qkv, l.norms.addr));
                r.input(&l.wo, 3, att);
                r.mark("quant");
                r.mul(WRITE, &l.wo, w.y.addr, d);
                r.mark("matmul");
                r.input(&l.gu, 4, Quant { gain: nrm(d), post: post(0), ..x });
                r.mark("quant");
                r.mul(WRITE, &l.gu, w.y.addr, 2 * s.ffn);
                r.mark("matmul");
                r.input(&l.wd, 2, gu);
                r.mark("quant");
                r.mul(WRITE, &l.wd, w.y.addr, d);
                r.mark("matmul");
                r.input(into, 4, Quant { gain: next, post: post(1), ..x });
                r.mark("quant");
            } else {
                r.quant(0, att);
                r.mark("quant");
                r.mul(ADD, &l.wo, w.x.addr, d);
                r.mark("matmul");
                r.quant(1, Quant { gain: nrm(d), ..x });
                r.mark("quant");
                r.mul(WRITE, &l.gu, w.y.addr, 2 * s.ffn);
                r.mark("matmul");
                r.quant(2, gu);
                r.mark("quant");
                r.mul(ADD, &l.wd, w.x.addr, d);
                r.mark("matmul");
            }
        }
        if !s.gated {
            r.quant(1, Quant { gain: self.out_norm.addr, ..x });
            r.mark("quant");
        }
        r.mul(PICK, &self.head, 0, 0);
        r.mark("output head");
        g.dispatch(&c, self.p.pick, &PickPush { p: [w.best.addr, w.out.addr], groups: self.head.groups, pad: 0 }, [r.t, 1, 1]);
        if let Some(f) = &self.flash {
            f.inject(&mut r);
        }
        g.end(&c)?;
        Ok(c)
    }

    fn embed(&self, tok: u32, norm: bool, out: &mut [f32]) -> io::Result<()> {
        if !self.embd.read(tok as usize, out) {
            return Err(invalid("token outside the vocabulary"));
        }
        if norm {
            let s = out.iter().map(|v| v * v).sum::<f32>() / out.len() as f32;
            let inv = 1.0 / (s + self.shape.eps).sqrt();
            out.iter_mut().for_each(|v| *v *= inv);
        }
        Ok(())
    }

    /// The slot row `i` of a pass writes to; `commit` keeps some of them.
    fn slot(&self, i: usize) -> u32 {
        self.slots.free[self.slots.free.len() - 1 - i]
    }

    /// Runs a tree of rows after the committed text and returns the model's
    /// next token after each row.  `parents[i]` is an earlier row or `ROOT`.
    /// Nothing is committed: call `commit` with the rows to keep, first.
    pub fn forward(&mut self, tokens: &[u32], parents: &[usize], sm: Sampling) -> io::Result<Vec<u32>> {
        let t = tokens.len();
        assert!((1..=MAX_ROWS).contains(&t) && parents.len() == t);
        let past = self.slots.used.len();
        if past + t > self.ctx + MAX_ROWS {
            return Err(io::Error::other("context is full"));
        }
        let rows: Vec<(usize, u32)> = parents.iter().enumerate().map(|(i, &p)| (p, self.slot(i))).collect();
        write_pass(self.w.pass.slice(), past, sm, (self.shape.logit_scale, self.shape.logit_cap), &rows);
        let d = self.shape.d;
        let x = self.w.x.slice::<f32>();
        let mut row = vec![0f32; d];
        for (i, &tok) in tokens.iter().enumerate() {
            self.embed(tok, self.shape.gated, &mut row)?;
            x[i * d..(i + 1) * d].copy_from_slice(&row);
        }
        if self.cmds[t].is_none() {
            self.cmds[t] = Some(self.record(t, None)?);
        }
        let c = self.cmds[t].as_ref().expect("recorded above");
        self.gpu.run(c)?;
        Ok(self.w.out.slice::<u32>()[..t].to_vec())
    }

    /// Runs a plain chain of tokens after the committed text and keeps it.
    /// Returns the model's next token after each one.
    pub fn feed(&mut self, tokens: &[u32], sm: Sampling) -> io::Result<Vec<u32>> {
        let mut next = Vec::with_capacity(tokens.len());
        for ch in tokens.chunks(MAX_ROWS) {
            next.extend(self.forward(ch, &chain(ch.len()), sm)?);
            self.commit(ch, &(0..ch.len()).collect::<Vec<_>>());
        }
        Ok(next)
    }

    /// The drafter's guesses for what follows `pending`, the token after the
    /// committed text.  None without a drafter.
    pub fn draft(&mut self, pending: u32) -> io::Result<Option<Guess>> {
        let Some(mut f) = self.flash.take() else { return Ok(None) };
        let r = self.draft_with(&mut f, pending);
        self.flash = Some(f);
        r.map(|l| Some(Guess::Lattice(l)))
    }

    fn draft_with(&mut self, f: &mut Flash, pending: u32) -> io::Result<Vec<Step>> {
        let past = self.slots.used.len();
        let (d, n) = (self.shape.d, f.block);
        // every row of the block sees all of it
        let slots: Vec<u32> = (0..n).map(|i| self.slot(i)).collect();
        let ps = f.pass.slice::<u32>();
        ps[0] = past as u32;
        for (i, &slot) in slots.iter().enumerate() {
            ps[POS + i] = (past + i) as u32;
            ps[SLOT + i] = slot;
            ps[NANC + i] = n as u32;
            ps[ANC + i * MAX_ROWS..][..n].copy_from_slice(&slots);
        }
        let x = self.w.x.slice::<f32>();
        let mut row = vec![0f32; d];
        self.embed(pending, false, &mut row)?;
        x[..d].copy_from_slice(&row);
        self.embed(f.mask, false, &mut row)?;
        for i in 1..n {
            x[i * d..(i + 1) * d].copy_from_slice(&row);
        }
        if f.cmd.is_none() {
            let c = self.gpu.cmd()?;
            let mut r = Rec { g: &self.gpu, c: &c, p: &self.p, w: &self.w, rope: self.rope.addr, ps: f.pass.addr, t: n as u32, eps: self.shape.eps, stamps: None };
            f.record(&mut r, &self.head, self.shape.vocab)?;
            f.cmd = Some(c);
        }
        self.gpu.run(f.cmd.as_ref().expect("recorded above"))?;
        Ok(f.lattice(pending))
    }

    /// GPU time per kind of step in ms for a `t`-row pass over the inputs of
    /// the last pass: (step, count, ms), slowest first.
    pub fn profile(&self, t: usize) -> io::Result<Vec<(&'static str, usize, f64)>> {
        let mut names = Vec::new();
        let c = self.record(t, Some(&mut names))?;
        profile(&self.gpu, &c, &names)
    }

    /// Keep `rows` of the last pass, in this order, as part of the text.
    pub fn commit(&mut self, tokens: &[u32], rows: &[usize]) {
        let keep: Vec<u32> = rows.iter().map(|&r| self.slot(r)).collect();
        let at = PAST + self.slots.used.len();
        self.w.pass.slice::<u32>()[at..][..keep.len()].copy_from_slice(&keep);
        if let Some(f) = &self.flash {
            f.pass.slice::<u32>()[at..][..keep.len()].copy_from_slice(&keep);
        }
        self.slots.text.extend(rows.iter().map(|&r| tokens[r]));
        self.slots.used.extend(&keep);
        self.slots.free.retain(|s| !keep.contains(s));
    }

    /// Rows that cost the same as one.
    pub fn batch(&self) -> usize {
        if self.head.wide { 16 } else { 1 }
    }

    pub fn text(&self) -> &[u32] {
        &self.slots.text
    }

    /// Forget everything after the first `n` tokens.
    pub fn truncate(&mut self, n: usize) -> io::Result<()> {
        while self.slots.used.len() > n {
            self.slots.free.push(self.slots.used.pop().expect("not empty"));
        }
        self.slots.text.truncate(n);
        Ok(())
    }
}

/// Runs a recorded pass with one stamp after every step a few times and adds
/// up the time by name: (step, count, ms), slowest first.
pub fn profile(gpu: &Gpu, c: &Cmd, names: &[&'static str]) -> io::Result<Vec<(&'static str, usize, f64)>> {
    let mut sum: Vec<(&'static str, usize, f64)> = Vec::new();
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::wide_bytes;

    /// Every matmul and quantize step against plain float arithmetic.
    #[test]
    fn kernels_match_plain_arithmetic() {
        let gpu = Gpu::open().expect("a GPU");
        let mut up = Loader::new(&gpu).expect("loader");
        let mut seed = 1u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 13
        };
        const N: usize = 6656;
        let mut p = Pipes::new(&gpu, 64).expect("pipelines");
        let b = |n: usize| gpu.buffer(n as u64 * 4, Place::VramMapped).expect("buffer");
        let rows = 8;
        let w = Work { x: b(rows * 2 * N), y: b(rows * 2 * N), xq: b(rows * 2 * N), xs: b(rows * 2 * N), xh: b(32 * N), q: b(16), att: b(rows * N), best: b(16), out: b(16), pass: b(16) };
        let (gain, post) = (b(N), b(N));
        for t in [&w.x, &w.y, &gain, &post] {
            t.slice::<f32>().iter_mut().for_each(|v| *v = (next() % 2001) as f32 / 1000.0 - 1.0);
        }
        let (x0, y0) = (w.x.slice::<f32>().to_vec(), w.y.slice::<f32>().to_vec());
        let (g0, p0) = (gain.slice::<f32>().to_vec(), post.slice::<f32>().to_vec());
        let rms = |v: &[f32]| (v.iter().map(|v| v * v).sum::<f32>() / v.len() as f32).sqrt();
        let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
        let input = |mode: u32, t: usize| -> Vec<f32> {
            let (x, up, y) = (&x0[t * 2 * N..][..N], &x0[t * 2 * N + N..][..N], &y0[t * 2 * N..][..N]);
            let normed = |v: Vec<f32>| -> Vec<f32> {
                let r = rms(&v);
                v.iter().zip(&g0).map(|(v, g)| v / r * g).collect()
            };
            match mode {
                0 => x.to_vec(),
                1 => normed(x.to_vec()),
                2 => x.iter().zip(up).map(|(x, u)| x * sig(*x) * u).collect(),
                3 => x.iter().zip(y).map(|(x, y)| x * sig(*y)).collect(),
                _ => {
                    let r = rms(y);
                    normed(x.iter().zip(y).zip(&p0).map(|((x, y), p)| x + y / r * p).collect())
                }
            }
        };
        for kind in [Kind::Q8, Kind::Q4K] {
            let raw = Raw::noise(kind, 200, N, &mut next);
            let mut weights = vec![0f32; 200 * N];
            for (r, o) in weights.chunks_exact_mut(N).enumerate() {
                assert!(raw.read(r, o));
            }
            for waves in [0, 2, 3] {
                let mut m = up.mat(std::slice::from_ref(&raw)).expect("matrix");
                m.waves = waves;
                p.need(&gpu, &m, WRITE).expect("pipeline");
                for (mode, t) in [(0, 1), (0, 8), (1, 3), (2, 8), (3, 2), (4, 8)] {
                    p.need_quant(&gpu, mode, N, false).expect("pipeline");
                    w.x.slice::<f32>().copy_from_slice(&x0);
                    let c = gpu.cmd().expect("commands");
                    let mut r = Rec { g: &gpu, c: &c, p: &p, w: &w, rope: 0, ps: w.pass.addr, t: t as u32, eps: 1e-6, stamps: None };
                    gpu.begin(&c).expect("begin");
                    r.quant(mode, Quant { x: w.x.addr, n: N, stride: 2 * N, gain: gain.addr, y: w.y.addr, stride2: 2 * N, post: post.addr });
                    r.mark("");
                    let out = b(rows * 200);
                    r.mul(WRITE, &m, out.addr, 200);
                    gpu.end(&c).expect("end");
                    gpu.run(&c).expect("run");
                    for i in 0..t {
                        let v = input(mode, i);
                        let got = &out.slice::<f32>()[i * 200..][..200];
                        let want: Vec<f32> = weights.chunks_exact(N).map(|w| w.iter().zip(&v).map(|(w, v)| w * v).sum()).collect();
                        let off = rms(&got.iter().zip(&want).map(|(a, b)| a - b).collect::<Vec<_>>()) / rms(&want);
                        assert!(off < 0.02, "{kind:?} waves {waves} mode {mode} row {i} of {t}: off by {off}");
                    }
                    gpu.free(out);
                }
            }
        }
    }

    /// The matrix cores against plain float arithmetic; a row has to give the
    /// same bits wherever it sits in a pass and however many rows there are.
    #[test]
    fn matrix_cores_match_plain_arithmetic() {
        let gpu = Gpu::open().expect("a GPU");
        let mut up = Loader::new(&gpu).expect("loader");
        if !up.wide {
            return;
        }
        let mut seed = 1u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 13
        };
        const N: usize = 1536;
        const R: usize = 128;
        let (x, half, y) = (gpu.buffer(64 * N as u64 * 4, Place::VramMapped).expect("x"), gpu.buffer(64 * N as u64 * 2, Place::Vram).expect("half"), gpu.buffer(64 * R as u64 * 4, Place::Readback).expect("y"));
        let x0: Vec<f32> = (0..64 * N).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();
        let quant = gpu.pipeline(include_bytes!("shaders/quant.spv"), 64, &[0, 1, 0, 256]).expect("quant");
        for kind in [Kind::Q4K, Kind::Q5K, Kind::Q6K, Kind::Iq4, Kind::Q8] {
            let raw = Raw::noise(kind, R, N, &mut next);
            let data = interleave_wide(&[&raw]);
            assert_eq!(data.len(), wide_bytes(kind, R, N));
            let w = up.put(&data).expect("weights");
            let run = |nt: u32, first: usize| -> Vec<f32> {
                // the rows start with row `first` of x0
                x.slice::<f32>().iter_mut().enumerate().for_each(|(i, v)| *v = x0[(i + first * N) % x0.len()]);
                let pipe = gpu.pipeline(include_bytes!("shaders/matmul_f16.spv"), 32, &[nt, WRITE, 2, 128, kind.code()]).expect("pipeline");
                let c = gpu.cmd().expect("commands");
                gpu.begin(&c).expect("begin");
                gpu.dispatch(&c, quant, &QuantPush { p: [x.addr, 0, half.addr, 0, 0, 0], n: N as u32, stride: N as u32, stride2: 0, ostride: 0, eps: 1e-6, pad: 0 }, [64, 1, 1]);
                gpu.barrier(&c);
                gpu.dispatch(&c, pipe, &MatPush { p: [w.addr, 0, half.addr, 0, y.addr, 0, 0], nb: N as u32 / 32, rows: R as u32, stride: R as u32, groups: 2, batch: 0 }, [1, 2, 1]);
                gpu.end(&c).expect("end");
                gpu.run(&c).expect("run");
                y.slice::<f32>()[..nt as usize * R].to_vec()
            };
            let all = run(64, 0);
            let mut w = vec![0f32; N];
            let (mut off, mut size) = (0f64, 0f64);
            for r in 0..R {
                assert!(raw.read(r, &mut w));
                for t in 0..64 {
                    let want: f64 = w.iter().zip(&x0[t * N..]).map(|(a, b)| *a as f64 * *b as f64).sum();
                    off += (all[t * R + r] as f64 - want).powi(2);
                    size += want * want;
                }
            }
            let off = (off / size).sqrt();
            assert!(off < 1e-3, "{kind:?}: off by {off}");
            for nt in [16, 32, 48] {
                assert!(run(nt, 0) == all[..nt as usize * R], "{kind:?}: {nt} rows at a time give other bits");
                assert!(run(nt, 5)[..11 * R] == all[5 * R..16 * R], "{kind:?}: {nt} rows, moved by 5, give other bits");
            }
        }
    }
}
