//! Qwen4 (`qwen4exp`): four parallel streams of text, 30 layers with a memory
//! of fixed size (gated delta nets), 10 with full attention, 256 experts per
//! layer of which a token uses 8, and a table of what the last 2 and 3 tokens
//! mean that stays in its file.
//!
//! A pass takes a tree of rows like the dense models do.  Layers with a memory
//! read their state once per pass; rows that are kept go into it at the start
//! of the next pass, when it is known which ones those are.

use std::collections::HashMap;
use std::io;
use std::path::Path;

use rayon::prelude::*;

use crate::draft::Guess;
use crate::flash::TOP;
use crate::gpu::{ANC, AttnPush, Loader, MAX_ROWS, Mat, MatPush, NANC, PAST, POS, PICK, PickPush, Pipes, QuantPush, ROOT, SLOT, Sampling, Split, SplitPush, Turn, WRITE, chain, pass_bytes, profile, write_pass};
use crate::loader::gguf::{GgufFileIndex, scan_gguf};
use crate::mem;
use crate::vk::{Buf, Cmd, Gpu, Pipe, Place};
use crate::weights::{Kind, Raw, Source, Table, interleave_words, invalid};

/// Parallel streams; fixed in the shaders.
const S: usize = 4;
/// Middle of the gate that mixes the streams.
const LOW: usize = 256;
/// Room for the middle and one share per stream, in whole groups of 64.
const LOW_STRIDE: usize = 320;
/// Values per delta-net head; fixed in the shaders.
const HEAD: usize = 128;
const EXPERTS: usize = 256;
/// Experts a token uses; fixed in the shaders.
const USED: usize = 8;
/// Tokens back that a layer may look at: three steps of three.
const BACK: usize = 9;
/// Beyond this many positions the model attends to a selection of the text,
/// which is not built yet; up to it the selection is all of the text.
const DENSE: usize = 2048;
const SNAPS: usize = 4;
/// Slots for what a row leaves to later ones: this pass, the rows of the last
/// pass, and the history of the text and of every snapshot.
const POOL: usize = 2 * MAX_ROWS + BACK * (SNAPS + 1);
/// modes of matmul_f16.comp for the two matrices of an expert
const FIRST: u32 = 3;
const SECOND: u32 = 4;
/// Rows of x that matf.comp takes at a time.
const LOOSE: u32 = 4;

/// Word offsets inside the `Past` buffer of past.glsl.
const KEEP: usize = 4;
const OWN: usize = KEEP + MAX_ROWS;
const PARENT: usize = OWN + MAX_ROWS;
const DEPTH: usize = PARENT + MAX_ROWS;
const PATH: usize = DEPTH + MAX_ROWS;
const BACKS: usize = PATH + MAX_ROWS * MAX_ROWS;
const PAST_WORDS: usize = BACKS + MAX_ROWS * BACK;
/// Marks a row of the same pass in `back`.
const ROW: u32 = 0x10000;
const NONE: u32 = u32::MAX;

/// How the streams become the one input of a step.
struct Mix {
    norm: Buf,
    down: Mat,
    up: Mat,
}

enum Body {
    /// Gated delta net.
    Delta { qkvz: Mat, gates: Mat, filter: Buf, norm: Buf, out: Mat, raw: Buf, kv: Buf, state: u64 },
    Full { qkvg: Mat, norms: Buf, out: Mat, k: Buf, v: Buf },
}

struct Layer {
    before_body: Mix,
    body: Body,
    before_ffn: Mix,
    router: Buf,
    first: Mat,
    second: Mat,
    shared_first: Mat,
    shared_second: Mat,
}

struct Ngram {
    layer: usize,
    table: Table,
    heads: Vec<(u64, u64)>, // size and start of each part of the table
    factors: Vec<u64>,
    end: u32,
    key: Buf,
    value: Buf,
    weights: Buf,
    slots: Buf,
}

/// The layer the model brings along to guess: from what the streams hold after
/// a token and from the token that follows, it says what comes after that.
struct Guesser {
    join: Mat,
    gains: Buf,
    layer: Layer,
    last: Mix,
    input: Pipe,
    top_pipe: Pipe,
    /// embeddings of its rows, and which row of the streams belongs to each
    e: Buf,
    from: Buf,
    h: Buf,
    x: Buf,
    logits: Buf,
    top: Buf,
    pass: Buf,
    /// by row count, by where the streams come from (0: the exact model, 1:
    /// its own last pass) and whether anyone wants to know the tokens
    cmds: HashMap<(usize, bool, bool), Cmd>,
    /// rows of the last exact pass that became text
    due: Vec<usize>,
    /// whether it has been shown those
    shown: bool,
}

/// Token ids the guesser chooses from.  Ids are ordered by how early the
/// tokenizer learned them, so nearly all text uses the first quarter, and the
/// output matrix is the largest one there is.
const COMMON: usize = 65536;
/// Rows the guesser takes per step, and steps.
const FAN: usize = 4;
const STEPS: usize = 8;
/// Guesses less likely than this are not followed further: a step has to
/// bring more than the 0.7 ms it takes.
const FOLLOW: f32 = 0.35;

/// State of all delta nets after the first `at` tokens.
struct Snap {
    at: usize,
    trail: Vec<u32>,
    state: Buf,
}

struct Work {
    x: Buf,
    normed: Buf,
    normed_h: Buf,
    low: Buf,
    low_h: Buf,
    gate: Buf,
    mixed: Buf,
    mixed_h: Buf,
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
    table: Buf,
    key: Buf,
    value: Buf,
    wish: Buf,
    best: Buf,
    out: Buf,
    pass: Buf,
    past: Buf,
}

struct Extra {
    /// without and with adding the last result
    streams: [Pipe; 2],
    middle: Pipe,
    mix: Pipe,
    conv: Pipe,
    delta: Pipe,
    gnorm: Pipe,
    route: [Pipe; 2],
    blend: [Pipe; 2],
    ngram: [Pipe; 2],
    loose: Pipe,
    loose_bf16: Pipe,
}

struct Sizes {
    d: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    ffn: usize,
    nk: usize,
    nv: usize,
    eps: f32,
}

pub struct Qwen4 {
    gpu: Gpu,
    s: Sizes,
    embd: Raw,
    rope: Buf,
    layers: Vec<Layer>,
    ngram: Ngram,
    last: Mix,
    head: Mat,
    p: Pipes,
    e: Extra,
    w: Work,
    guesser: Option<Guesser>,
    state: Buf,
    state_cmd: Cmd,
    snaps: Vec<Snap>,
    cmds: Vec<Option<Cmd>>,
    text: Vec<u32>,
    /// KV slots of the text, and the ones nobody uses
    used: Vec<u32>,
    free: Vec<u32>,
    /// slots of the last tokens of the text: all that are not in the state
    /// yet and `BACK` before them
    trail: Vec<u32>,
    /// tokens of the text that are in the state
    folded: usize,
    /// slots of the rows of the last pass
    own: Vec<u32>,
    want_snap: bool,
    pub ctx: usize,
    pub weight_bytes: u64,
}

/// Addresses, then numbers: how every shader here takes its arguments.
#[repr(C)]
#[derive(Clone, Copy)]
struct Push<const A: usize, const N: usize> {
    p: [u64; A],
    n: [u32; N],
}

/// Records the steps of one pass.
struct Tape<'a> {
    g: &'a Gpu,
    c: &'a Cmd,
    p: &'a Pipes,
    w: &'a Work,
    x: &'a Buf,
    pass: &'a Buf,
    t: u32,
    stamps: Option<&'a mut Vec<&'static str>>,
}

impl Tape<'_> {
    /// Everything recorded so far finishes before what comes next.
    fn mark(&mut self, what: &'static str) {
        self.stamp(what);
        self.g.barrier(self.c);
    }

    fn stamp(&mut self, what: &'static str) {
        if let Some(v) = &mut self.stamps {
            v.push(what);
            self.g.stamp(self.c, v.len() as u32);
        }
    }

    fn go<const A: usize, const N: usize>(&self, pipe: Pipe, p: [u64; A], n: [u32; N], groups: [u32; 3]) {
        self.g.dispatch(self.c, pipe, &Push { p, n }, groups);
    }

    fn push(&self, m: &Mat, x: u64, y: u64, stride: usize) -> MatPush {
        MatPush { p: [m.buf.addr, self.w.plan.addr, x, 0, y, self.w.best.addr, self.pass.addr], nb: m.nb, rows: m.rows, stride: stride as u32, groups: m.groups, batch: self.t.next_multiple_of(16) }
    }

    fn mul(&self, mode: u32, m: &Mat, x: &Buf, y: &Buf, stride: usize) {
        self.mul_at(mode, m, 0, x.addr, y.addr, stride);
    }

    /// `skip`: where in the buffer the matrix starts, if there are several.
    fn mul_at(&self, mode: u32, m: &Mat, skip: u64, x: u64, y: u64, stride: usize) {
        self.mul_rows(mode, m, skip, x, y, stride, self.t);
    }

    #[allow(clippy::too_many_arguments)]
    fn mul_rows(&self, mode: u32, m: &Mat, skip: u64, x: u64, y: u64, stride: usize, rows: u32) {
        let (pipe, runs) = self.p.cores(m, mode, rows);
        let mut push = self.push(m, x, y, stride);
        push.p[0] += skip;
        self.g.dispatch(self.c, pipe, &push, [runs, m.groups, 1]);
    }

    /// One matrix of every expert the plan lists.
    fn mul_experts(&self, mode: u32, m: &Mat, x: &Buf, y: &Buf, stride: usize) {
        let at = if mode == FIRST { 0 } else { 16 };
        self.g.dispatch_from(self.c, self.p.cores(m, mode, self.t).0, &self.push(m, x.addr, y.addr, stride), &self.w.plan, at);
    }

    #[allow(clippy::too_many_arguments)]
    fn half(&self, mode: u32, x: u64, n: usize, stride: usize, gate: u64, stride2: usize, to: &Buf) {
        let push = QuantPush { p: [x, 0, to.addr, 0, gate, 0], n: n as u32, stride: stride as u32, stride2: stride2 as u32, ostride: 0, eps: 0.0, pad: 0 };
        self.g.dispatch(self.c, self.p.quantizer(mode, n), &push, [self.t, 1, 1]);
    }
}

/// The fastest way to share out a matrix, from `magic probe` on the sizes of
/// this model.
fn split(kind: Kind) -> Split {
    if kind == Kind::Iq4 { Split::new(2, 2, 64) } else { Split::new(1, 2, 64) }
}

/// The same for the two matrices of an expert: many of them run side by side.
fn split_expert(kind: Kind) -> Split {
    if kind == Kind::Iq4 { Split::new(2, 2, 64) } else { Split::new(1, 1, 64) }
}

impl Qwen4 {
    pub fn supports(idx: &GgufFileIndex) -> Result<(), String> {
        match idx.tensors.iter().find(|t| ![0, 1, 30].contains(&t.ggml_type) && Kind::of(t.ggml_type).is_none()) {
            Some(t) => Err(format!("{}: weight type {} is not supported", t.name, t.ggml_type)),
            None => Ok(()),
        }
    }

    pub fn load(path: &Path, ctx: usize) -> io::Result<Qwen4> {
        let idx = scan_gguf(path)?;
        Self::supports(&idx).map_err(invalid)?;
        let src = Source::open(path, idx)?;
        let layers = src.int("block_count")? - src.int("nextn_predict_layers").unwrap_or(0);
        let s = Sizes {
            d: src.int("embedding_length")?,
            nh: src.int("attention.head_count")?,
            nkv: src.int("attention.head_count_kv")?,
            hd: src.int("attention.key_length")?,
            ffn: src.int("expert_feed_forward_length")?,
            nk: src.int("ssm.group_count")?,
            nv: src.int("ssm.time_step_rank")?,
            eps: src.float("attention.layer_norm_rms_epsilon")?,
        };
        let sane = |v: usize| (1..=1 << 16).contains(&v);
        let whole = [s.d, s.nh * s.hd, s.ffn, s.nk * HEAD, s.nv * HEAD].iter().all(|v| v.is_multiple_of(256));
        let fixed = [
            ("hyper_connection.count", S),
            ("hyper_connection.low_rank", LOW),
            ("ssm.state_size", HEAD),
            ("ssm.conv_kernel", 4),
            ("ssm.inner_size", s.nv * HEAD),
            ("expert_count", EXPERTS),
            ("expert_used_count", USED),
            ("expert_shared_feed_forward_length", s.ffn),
            ("attention.value_length", s.hd),
            ("rope.dimension_count", 64),
            ("ple.ngram_size", 3),
            ("ple.conv_kernel", 4),
        ];
        for (key, want) in fixed {
            if src.int(key)? != want {
                return Err(invalid(format!("{key} is {}, the engine only knows {want}", src.int(key)?)));
            }
        }
        if ![layers, s.d, s.nh, s.nkv, s.hd, s.ffn, s.nk, s.nv].into_iter().all(sane) || !whole || !s.nh.is_multiple_of(s.nkv) || !s.nv.is_multiple_of(s.nk) || s.hd < 64 {
            return Err(invalid("the sizes in the file make no sense"));
        }
        let kinds = src.list("attention.recurrent_layers")?;
        if kinds.len() < layers {
            return Err(invalid("the file does not say what kind every layer is"));
        }

        let gpu = Gpu::open()?;
        let ctx = ctx.min(DENSE);
        let kv_slots = ctx + MAX_ROWS;
        let r = MAX_ROWS;
        let deltas = kinds[..layers].iter().filter(|&&k| k == 1).count();
        let state_bytes = (deltas * s.nv * HEAD * HEAD * 4) as u64;
        let kv_bytes = (kv_slots * s.nkv * s.hd * 2) as u64;
        // raw values of the filter, and what a row adds to the state
        let raw_width = (2 * s.nk + s.nv) * HEAD;
        let kv_width = (s.nk + s.nv) * HEAD + 2 * s.nv;
        let slot_bytes = (POOL * (raw_width + kv_width) * 4) as u64;
        let need = std::fs::metadata(path)?.len() + state_bytes * (1 + SNAPS as u64) + slot_bytes * deltas as u64 + kv_bytes * 2 * (layers - deltas) as u64 + (256 << 20);
        mem::check_vram(&gpu, need)?;

        let mut up = Loader::new(&gpu)?;
        let mat = |name: &str, rows: usize, cols: usize| src.matrix(name)?.sized(name, rows, cols);
        let one = |up: &mut Loader, name: &str, rows: usize, cols: usize| -> io::Result<Mat> {
            let m = mat(name, rows, cols)?;
            up.cores(split(m.kind), m.kind, 1, rows, cols, |r| m.row(r))
        };
        let mix = |up: &mut Loader, norm: &str, down: &str, up_: &str, shares: usize| -> io::Result<Mix> {
            // one matrix per stream: a matrix with this few rows would keep
            // only a few parts of the GPU busy
            let m = mat(down, LOW + shares, S * s.d)?;
            let down = up.cores(split(m.kind), m.kind, S, LOW_STRIDE, s.d, |r| m.piece(r % LOW_STRIDE, r / LOW_STRIDE, s.d))?;
            Ok(Mix { norm: up.floats(&src.vector(norm, S * s.d)?)?, down, up: one(up, up_, S * s.d, LOW)? })
        };
        let embd = src.matrix("token_embd.weight")?;
        let vocab = embd.rows;
        let embd = embd.sized("token_embd.weight", vocab, s.d)?;
        let (qd, kd, zd) = (s.nh * s.hd, s.nkv * s.hd, s.nv * HEAD);
        let finish = |up: &mut Loader, l: usize, body: Body| -> io::Result<Layer> {
            let n = |t: &str| format!("blk.{l}.{t}");
            let mut router = src.loose(&n("ffn_gate_inp.weight"), EXPERTS, s.d)?;
            let gate = src.loose(&n("ffn_gate_inp_shexp.weight"), 1, s.d)?;
            if router.1 || gate.1 {
                return Err(invalid(format!("layer {l}: the router is not f32")));
            }
            router.0.extend(gate.0);
            let pair = |up: &mut Loader, a: Raw, b: Raw, count: usize| -> io::Result<Mat> {
                if a.kind != b.kind {
                    return Err(invalid(format!("layer {l}: the two halves of an expert have different weight types")));
                }
                // for every expert its gate, then its values
                up.cores(if count > 1 { split_expert(a.kind) } else { split(a.kind) }, a.kind, count, 2 * s.ffn, s.d, |r| {
                    let (e, r) = (r / (2 * s.ffn), r % (2 * s.ffn));
                    if r < s.ffn { a.row(e * s.ffn + r) } else { b.row(e * s.ffn + r - s.ffn) }
                })
            };
            let stack = |t: &str, rows: usize, cols: usize| src.stack(&n(t), EXPERTS, rows, cols);
            let down = stack("ffn_down_exps.weight", s.d, s.ffn)?;
            Ok(Layer {
                before_body: mix(up, &n("hc_attn_norm.weight"), &n("hc_attn_down_inject.weight"), &n("hc_attn_up.weight"), S)?,
                body,
                before_ffn: mix(up, &n("hc_ffn_norm.weight"), &n("hc_ffn_down_inject.weight"), &n("hc_ffn_up.weight"), S)?,
                router: up.put(&interleave_words(&router.0, s.d * 4))?,
                first: pair(up, stack("ffn_gate_exps.weight", s.ffn, s.d)?, stack("ffn_up_exps.weight", s.ffn, s.d)?, EXPERTS)?,
                second: up.cores(split_expert(down.kind), down.kind, EXPERTS, s.d, s.ffn, |r| down.row(r))?,
                shared_first: pair(up, mat(&n("ffn_gate_shexp.weight"), s.ffn, s.d)?, mat(&n("ffn_up_shexp.weight"), s.ffn, s.d)?, 1)?,
                shared_second: one(up, &n("ffn_down_shexp.weight"), s.d, s.ffn)?,
            })
        };
        let mut all = Vec::with_capacity(layers);
        let mut state_at = 0;
        for (l, &kind) in kinds[..layers].iter().enumerate() {
            let n = |t: &str| format!("blk.{l}.{t}");
            let body = if kind == 1 {
                let mut filter = src.vector(&n("ssm_conv1d.weight"), raw_width * 4)?;
                filter.extend(src.vector(&n("ssm_dt.bias"), s.nv)?);
                filter.extend(src.vector(&n("ssm_a"), s.nv)?);
                state_at += 1;
                Body::Delta {
                    qkvz: one(&mut up, &n("attn_qkv_gate.weight"), raw_width + zd, s.d)?,
                    gates: one(&mut up, &n("ssm_beta_alpha.weight"), 2 * s.nv, s.d)?,
                    filter: up.floats(&filter)?,
                    norm: up.floats(&src.vector(&n("ssm_norm.weight"), HEAD)?)?,
                    out: one(&mut up, &n("ssm_out.weight"), s.d, zd)?,
                    raw: gpu.buffer((POOL * raw_width * 4) as u64, Place::Vram)?,
                    kv: gpu.buffer((POOL * kv_width * 4) as u64, Place::Vram)?,
                    state: ((state_at - 1) * s.nv * HEAD * HEAD * 4) as u64,
                }
            } else {
                Self::full(&mut up, &src, l, &s, kv_bytes)?
            };
            all.push(finish(&mut up, l, body)?);
        }
        let ngram = Self::ngram(&mut up, &src, &s, layers)?;
        let last = mix(&mut up, "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", 0)?;
        let head = one(&mut up, "output.weight", vocab, s.d)?;
        let guesser = if src.int("nextn_predict_layers").unwrap_or(0) == 1 && vocab >= COMMON {
            let n = |t: &str| format!("blk.{layers}.{t}.weight");
            let body = Self::full(&mut up, &src, layers, &s, kv_bytes)?;
            let mut gains = src.vector(&n("nextn.enorm"), s.d)?;
            gains.extend(src.vector(&n("nextn.hnorm"), S * s.d)?);
            let mapped = |n: usize| gpu.buffer((n * 4) as u64, Place::VramMapped);
            let vram = |n: usize| gpu.buffer(n as u64, Place::Vram);
            Some(Guesser {
                join: one(&mut up, &n("nextn.eh_proj"), s.d, 2 * s.d)?,
                gains: up.floats(&gains)?,
                layer: finish(&mut up, layers, body)?,
                last: mix(&mut up, &n("nextn.hc_head_norm"), &n("nextn.hc_head_down"), &n("nextn.hc_head_up"), 0)?,
                input: gpu.pipeline(include_bytes!("shaders/mtp.spv"), 64, &[0, 0, 0, 512])?,
                top_pipe: gpu.pipeline(include_bytes!("shaders/topk.spv"), 64, &[TOP as u32, 0, 0, 1024])?,
                e: mapped(r * s.d)?,
                from: mapped(r)?,
                h: vram(r * S * 2 * s.d * 2)?,
                x: vram(r * S * s.d * 4)?,
                logits: vram(r * COMMON * 4)?,
                top: gpu.buffer((r * TOP * 8) as u64, Place::Readback)?,
                pass: gpu.buffer(pass_bytes(kv_slots), Place::VramMapped)?,
                cmds: HashMap::new(),
                due: Vec::new(),
                shown: true,
            })
        } else {
            None
        };

        // the first 32 pairs of a head turn, the others stand still
        let mut rope = Vec::with_capacity(kv_slots * s.hd);
        let theta = src.float("rope.freq_base")?;
        for p in 0..kv_slots {
            for i in 0..s.hd / 2 {
                let (sn, c) = if i < 32 { (p as f32 * theta.powf(-(i as f32) / 32.0)).sin_cos() } else { (0.0, 1.0) };
                rope.extend([c, sn]);
            }
        }
        let rope = up.floats(&rope)?;

        let mut p = Pipes::new(&gpu, kv_slots)?;
        p.need(&gpu, &head, PICK)?;
        for m in [&last.down, &last.up].into_iter().chain(guesser.iter().flat_map(|g| [&g.join, &g.last.down, &g.last.up, &head])) {
            p.need(&gpu, m, WRITE)?;
        }
        for l in all.iter().chain(guesser.iter().map(|g| &g.layer)) {
            for m in [&l.before_body.down, &l.before_body.up, &l.before_ffn.down, &l.before_ffn.up, &l.shared_first, &l.shared_second] {
                p.need(&gpu, m, WRITE)?;
            }
            match &l.body {
                Body::Delta { qkvz, gates, out, .. } => [qkvz, gates, out].into_iter().try_for_each(|m| p.need(&gpu, m, WRITE))?,
                Body::Full { qkvg, out, .. } => [qkvg, out].into_iter().try_for_each(|m| p.need(&gpu, m, WRITE))?,
            }
            p.need(&gpu, &l.first, FIRST)?;
            p.need(&gpu, &l.second, SECOND)?;
        }
        p.need_quant(&gpu, 2, s.ffn, true)?;
        p.need_quant(&gpu, 3, qd, true)?;
        let pipe = |spv: &[u8], spec: &[u32]| gpu.pipeline(spv, 64, spec);
        let streams = include_bytes!("shaders/streams.spv");
        let (route, blend) = (include_bytes!("shaders/route.spv"), include_bytes!("shaders/blend.spv"));
        let (grams, loose) = (include_bytes!("shaders/ngram.spv"), include_bytes!("shaders/matf.spv"));
        let e = Extra {
            streams: [pipe(streams, &[0, 0, 0, 512])?, pipe(streams, &[0, 1, 0, 512])?],
            middle: pipe(streams, &[1, 0, 0, 128])?,
            mix: pipe(streams, &[2, 0, 0, 512])?,
            conv: pipe(include_bytes!("shaders/conv.spv"), &[])?,
            delta: pipe(include_bytes!("shaders/delta.spv"), &[])?,
            gnorm: pipe(include_bytes!("shaders/gnorm.spv"), &[])?,
            route: [pipe(route, &[0])?, pipe(route, &[1])?],
            blend: [pipe(blend, &[0, 0, 0, 256])?, pipe(blend, &[1, 0, 0, 512])?],
            ngram: [pipe(grams, &[0, 0, 0, 512])?, pipe(grams, &[1, 0, 0, 512])?],
            loose: pipe(loose, &[LOOSE, 0, 0, 1024])?,
            loose_bf16: pipe(loose, &[LOOSE, 1, 0, 1024])?,
        };

        let floats = |n: usize| gpu.buffer((r * n * 4) as u64, Place::Vram);
        let halves = |n: usize| gpu.buffer((r * n * 2) as u64, Place::Vram);
        let widest = (raw_width + zd).max(2 * qd + 2 * kd);
        let w = Work {
            x: gpu.buffer((r * S * s.d * 4) as u64, Place::VramMapped)?,
            normed: floats(S * s.d)?,
            normed_h: halves(S * s.d)?,
            low: floats(S * LOW_STRIDE)?,
            low_h: halves(LOW)?,
            gate: floats(S * s.d)?,
            mixed: floats(s.d)?,
            mixed_h: halves(s.d)?,
            y: floats(widest)?,
            gates: floats((2 * s.nv).next_multiple_of(64))?,
            q: floats(qd.max(s.nk * HEAD))?,
            att: floats(qd.max(zd))?,
            att_h: halves(qd.max(zd))?,
            result: floats(s.d)?,
            router: floats(LOW_STRIDE)?,
            shared: floats(2 * s.ffn)?,
            shared_h: halves(s.ffn)?,
            shared_out: floats(s.d)?,
            plan: gpu.buffer(((8 + EXPERTS + EXPERTS * r + 3 * r * USED + r) * 4) as u64, Place::Vram)?,
            // every expert may be asked for, by all rows
            firsts: floats(EXPERTS * 2 * s.ffn)?,
            firsts_h: halves(EXPERTS * s.ffn)?,
            seconds: floats(USED * s.d)?,
            table: gpu.buffer((r * s.d * 4) as u64, Place::VramMapped)?,
            key: floats(S * s.d)?,
            value: floats(s.d)?,
            wish: floats(S)?,
            best: gpu.buffer((r * head.groups as usize * 8) as u64, Place::Vram)?,
            out: gpu.buffer((r * 4) as u64, Place::Readback)?,
            pass: gpu.buffer(pass_bytes(kv_slots), Place::VramMapped)?,
            past: gpu.buffer((PAST_WORDS * 4) as u64, Place::VramMapped)?,
        };
        let weight_bytes = up.done();
        let (state, state_cmd) = (gpu.buffer(state_bytes, Place::Vram)?, gpu.cmd()?);
        let mut q = Qwen4 {
            gpu,
            s,
            embd,
            rope,
            layers: all,
            ngram,
            last,
            head,
            guesser,
            p,
            e,
            w,
            state,
            state_cmd,
            snaps: Vec::new(),
            cmds: (0..=MAX_ROWS).map(|_| None).collect(),
            text: Vec::new(),
            used: Vec::new(),
            free: (0..kv_slots as u32).rev().collect(),
            trail: Vec::new(),
            folded: 0,
            own: Vec::new(),
            want_snap: false,
            ctx,
            weight_bytes,
        };
        q.restore(None)?;
        Ok(q)
    }

    fn full(up: &mut Loader, src: &Source, l: usize, s: &Sizes, kv_bytes: u64) -> io::Result<Body> {
        let n = |t: &str| format!("blk.{l}.{t}.weight");
        let mat = |t: &str, rows: usize, cols: usize| src.matrix(&n(t))?.sized(&n(t), rows, cols);
        let (qd, kd) = (s.nh * s.hd, s.nkv * s.hd);
        let (q, k, v) = (mat("attn_q", 2 * qd, s.d)?, mat("attn_k", kd, s.d)?, mat("attn_v", kd, s.d)?);
        let out = mat("attn_output", s.d, qd)?;
        if q.kind != k.kind || q.kind != v.kind {
            return Err(invalid(format!("layer {l}: queries, keys and values have different weight types")));
        }
        // the file has queries and gate of each head side by side; here all
        // queries come first, then keys, values and all gates
        let of_head = |r: usize, gate: usize| (r / s.hd * 2 + gate) * s.hd + r % s.hd;
        let row = |r: usize| {
            if r < qd {
                q.row(of_head(r, 0))
            } else if r < qd + kd {
                k.row(r - qd)
            } else if r < qd + 2 * kd {
                v.row(r - qd - kd)
            } else {
                q.row(of_head(r - qd - 2 * kd, 1))
            }
        };
        let mut norms = src.vector(&n("attn_q_norm"), s.hd)?;
        norms.extend(src.vector(&n("attn_k_norm"), s.hd)?);
        Ok(Body::Full {
            qkvg: up.cores(split(q.kind), q.kind, 1, 2 * qd + 2 * kd, s.d, row)?,
            norms: up.floats(&norms)?,
            out: up.cores(split(out.kind), out.kind, 1, s.d, qd, |r| out.row(r))?,
            k: up.gpu.buffer(kv_bytes, Place::Vram)?,
            v: up.gpu.buffer(kv_bytes, Place::Vram)?,
        })
    }

    fn ngram(up: &mut Loader, src: &Source, s: &Sizes, layers: usize) -> io::Result<Ngram> {
        let &[layer] = src.list("ple.layers")?.as_slice() else { return Err(invalid("expected one layer that reads the n-gram table")) };
        let table = src.table("per_layer_token_embd.weight")?;
        let (sizes, starts) = (src.list("ple.head_vocab_sizes")?, src.list("ple.head_offsets")?);
        let factors: Vec<u64> = src.list("ple.layer_multipliers")?.into_iter().map(|v| v as u64).collect();
        let fits = sizes.iter().zip(&starts).all(|(&n, &at)| n > 0 && at.checked_add(n).is_some_and(|end| end as u64 <= table.rows));
        if !(1..layers).contains(&layer) || sizes.len() != starts.len() || sizes.len() != 2 * src.int("ple.heads_per_ngram")? || sizes.len() * table.cols != s.d || factors.len() != 3 || !fits {
            return Err(invalid("the sizes of the n-gram table make no sense"));
        }
        let n = |t: &str| format!("blk.{layer}.{t}.weight");
        let (key, value) = (src.loose(&n("ple_key"), S * s.d, s.d)?, src.loose(&n("ple_value"), s.d, s.d)?);
        if !key.1 || !value.1 {
            return Err(invalid("the n-gram matrices are not bf16"));
        }
        let mut weights = Vec::new();
        for t in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
            weights.extend(src.vector(&n(t), S * s.d)?);
        }
        weights.extend(src.vector(&n("ple_conv1d"), S * s.d * 4)?);
        Ok(Ngram {
            layer,
            table,
            heads: sizes.into_iter().zip(starts).map(|(n, at)| (n as u64, at as u64)).collect(),
            factors,
            end: src.int("ple.eos_token_id")? as u32,
            key: up.put(&interleave_words(&key.0, s.d * 2))?,
            value: up.put(&interleave_words(&value.0, s.d * 2))?,
            weights: up.floats(&weights)?,
            slots: up.gpu.buffer((POOL * S * s.d * 4) as u64, Place::Vram)?,
        })
    }

    pub fn gpu_name(&self) -> &str {
        &self.gpu.name
    }

    pub fn vram_used(&self) -> u64 {
        self.gpu.vram_used()
    }

    /// Work for the background, once nothing is being measured any more.
    pub fn warm(&self) -> io::Result<()> {
        self.ngram.table.warm()
    }

    pub fn has_drafter(&self) -> bool {
        self.guesser.is_some()
    }

    /// A tree of guesses for what follows `pending`, most likely first.
    pub fn draft(&mut self, pending: u32) -> io::Result<Option<Guess>> {
        let Some(mut g) = self.guesser.take_if(|g| !g.due.is_empty()) else { return Ok(None) };
        let r = self.draft_with(&mut g, pending);
        self.guesser = Some(g);
        r.map(Some)
    }

    fn draft_with(&mut self, g: &mut Guesser, pending: u32) -> io::Result<Guess> {
        let rows = self.catch_up(g, pending, true)?;
        // what the guesser said after its row `row`
        let read = |g: &Guesser, row: usize| -> [(u32, f32); TOP] {
            let top = &g.top.slice::<[u32; 2]>()[row * TOP..][..TOP];
            let v: [f32; TOP] = std::array::from_fn(|i| f32::from_bits(top[i][0]));
            let e = v.map(|x| (x - v[0]).exp());
            let sum: f32 = e.iter().sum();
            std::array::from_fn(|i| (top[i][1], e[i] / sum))
        };
        struct Node {
            parent: usize,
            token: u32,
            p: f32,
        }
        let mut all: Vec<Node> = read(g, rows - 1).into_iter().map(|(token, p)| Node { parent: ROOT, token, p }).collect();
        // its rows of the last step: the guess each one follows, and the slots
        // of the guesses before it
        let mut step: Vec<(usize, Vec<u32>)> = vec![(ROOT, Vec::new())];
        let (mut first, mut used) = (0, 0);
        let mut base = rows - 1;
        let past = self.used.len();
        for _ in 1..STEPS {
            let mut next: Vec<usize> = (first..all.len()).filter(|&i| all[i].p >= FOLLOW).collect();
            next.sort_by(|&a, &b| all[b].p.total_cmp(&all[a].p));
            next.truncate(FAN);
            if next.is_empty() || past + used + next.len() > self.ctx {
                break;
            }
            let ps = g.pass.slice::<u32>();
            ps[0] = past as u32;
            let mut now = Vec::with_capacity(next.len());
            for (t, &i) in next.iter().enumerate() {
                let from = step.iter().position(|s| s.0 == all[i].parent).expect("its parent was followed");
                let mut path = step[from].1.clone();
                path.push(self.free[self.free.len() - 1 - used]);
                used += 1;
                g.from.slice::<u32>()[t] = (base + from) as u32;
                ps[POS + t] = (past + path.len() - 1) as u32;
                ps[SLOT + t] = *path.last().expect("just added");
                ps[NANC + t] = path.len() as u32;
                ps[ANC + t * MAX_ROWS..][..path.len()].copy_from_slice(&path);
                self.embed(all[i].token, &mut g.e.slice::<f32>()[t * self.s.d..][..self.s.d])?;
                now.push((i, path));
            }
            self.guess(g, now.len(), true, true)?;
            (first, base) = (all.len(), 0);
            for (t, &(i, _)) in now.iter().enumerate() {
                let p = all[i].p;
                all.extend(read(g, t).into_iter().map(|(token, q)| Node { parent: i, token, p: p * q }));
            }
            step = now;
        }
        // most likely first; a guess is never more likely than its parent and
        // comes after it, so a stable sort keeps parents in front
        let mut order: Vec<usize> = (0..all.len()).collect();
        order.sort_by(|&a, &b| all[b].p.total_cmp(&all[a].p));
        order.truncate(MAX_ROWS - 1);
        let mut place = vec![ROOT; all.len()];
        order.iter().enumerate().for_each(|(i, &n)| place[n] = i);
        let nodes = order.iter().map(|&n| (if all[n].parent == ROOT { ROOT } else { place[all[n].parent] }, all[n].token)).collect();
        Ok(Guess::Tree(nodes, order.iter().map(|&n| all[n].p).collect()))
    }

    /// Shows the guesser the rows that became text since its last turn; `next`
    /// is the token after the text.  Returns how many there were.
    fn catch_up(&self, g: &mut Guesser, next: u32, say: bool) -> io::Result<usize> {
        let t = g.due.len();
        let past = self.used.len() - t;
        let rows: Vec<(usize, u32)> = (0..t).map(|i| (if i == 0 { ROOT } else { i - 1 }, self.used[past + i])).collect();
        write_pass(g.pass.slice(), past, Sampling::default(), (1.0, 0.0), &rows);
        for (i, &row) in g.due.iter().enumerate() {
            g.from.slice::<u32>()[i] = row as u32;
            let tok = self.text.get(past + i + 1).copied().unwrap_or(next);
            self.embed(tok, &mut g.e.slice::<f32>()[i * self.s.d..][..self.s.d])?;
        }
        self.guess(g, t, false, say)?;
        g.shown = true;
        Ok(t)
    }

    fn embed(&self, tok: u32, out: &mut [f32]) -> io::Result<()> {
        if self.embd.read(tok as usize, out) { Ok(()) } else { Err(invalid("token outside the vocabulary")) }
    }

    /// One pass of the guesser over `t` rows.
    fn guess(&self, g: &mut Guesser, t: usize, own: bool, say: bool) -> io::Result<()> {
        if !g.cmds.contains_key(&(t, own, say)) {
            let c = self.record_guess(g, t, own, say)?;
            g.cmds.insert((t, own, say), c);
        }
        self.gpu.run(&g.cmds[&(t, own, say)])
    }

    fn record_guess(&self, m: &Guesser, t: usize, own: bool, say: bool) -> io::Result<Cmd> {
        let (g, w, d) = (&self.gpu, &self.w, self.s.d);
        let c = g.cmd()?;
        let mut r = Tape { g, c: &c, p: &self.p, w, x: &m.x, pass: &m.pass, t: t as u32, stamps: None };
        g.begin(&c)?;
        let x = if own { &m.x } else { &w.x };
        r.go(m.input, [m.e.addr, x.addr, m.gains.addr, m.from.addr, m.h.addr], [d as u32, self.s.eps.to_bits()], [r.t, 1, 1]);
        r.mark("guess");
        r.mul_rows(WRITE, &m.join, 0, m.h.addr, m.x.addr, d, r.t * S as u32);
        r.mark("guess");
        self.mix(&mut r, &m.layer.before_body, false);
        self.body(&mut r, &m.layer.body);
        self.mix(&mut r, &m.layer.before_ffn, true);
        self.experts(&mut r, &m.layer);
        if say {
            self.mix(&mut r, &m.last, true);
            let (pipe, runs) = self.p.cores(&self.head, WRITE, r.t);
            g.dispatch(&c, pipe, &r.push(&self.head, w.mixed_h.addr, m.logits.addr, COMMON), [runs, (COMMON / 64) as u32, 1]);
            r.mark("guess");
            r.go(m.top_pipe, [m.logits.addr, m.top.addr], [COMMON as u32, COMMON as u32], [r.t, 1, 1]);
        } else {
            self.join(&mut r);
        }
        g.end(&c)?;
        Ok(c)
    }

    pub fn batch(&self) -> usize {
        1
    }

    pub fn text(&self) -> &[u32] {
        &self.text
    }

    pub fn profile(&self, t: usize) -> io::Result<Vec<(&'static str, usize, f64)>> {
        let mut names = Vec::new();
        let c = self.record(t, Some(&mut names))?;
        profile(&self.gpu, &c, &names)
    }

    /// Adds the last result to the streams if there is one, then mixes them.
    fn mix(&self, r: &mut Tape, m: &Mix, joined: bool) {
        let (w, n) = (r.w, self.s.d);
        let p = [r.x.addr, m.norm.addr, w.low.addr, w.result.addr, w.normed.addr, w.gate.addr, w.normed_h.addr, w.mixed.addr];
        let sizes = [n as u32, LOW_STRIDE as u32, LOW as u32, self.s.eps.to_bits()];
        r.go(self.e.streams[joined as usize], p, sizes, [r.t, S as u32, 1]);
        r.mark("streams");
        for s in 0..S as u64 {
            let rows = MAX_ROWS as u64 * s;
            r.mul_at(WRITE, &m.down, m.down.each * s, w.normed_h.addr + rows * n as u64 * 2, w.low.addr + rows * LOW_STRIDE as u64 * 4, LOW_STRIDE);
        }
        r.mark("stream matmul");
        let to = |h: &Buf| [p[0], p[1], p[2], p[3], p[4], p[5], h.addr, p[7]];
        r.go(self.e.middle, to(&w.low_h), sizes, [r.t, 1, 1]);
        r.mark("streams");
        r.mul(WRITE, &m.up, &w.low_h, &w.gate, S * n);
        r.mark("stream matmul");
        r.go(self.e.mix, to(&w.mixed_h), sizes, [r.t, 1, 1]);
        r.mark("streams");
    }

    /// Only adds the last result to the streams.
    fn join(&self, r: &mut Tape) {
        let w = r.w;
        let p = [r.x.addr, 0, w.low.addr, w.result.addr, 0, 0, 0, 0];
        r.go(self.e.streams[1], p, [self.s.d as u32, LOW_STRIDE as u32, LOW as u32, 0f32.to_bits()], [r.t, S as u32, 1]);
        r.mark("streams");
    }

    fn body(&self, r: &mut Tape, b: &Body) {
        let (w, s, t) = (r.w, &self.s, r.t);
        let (nk, nv, eps) = (s.nk as u32, s.nv as u32, s.eps.to_bits());
        match b {
            Body::Delta { qkvz, gates, filter, norm, out, raw, kv, state } => {
                let (raw_width, zd) = ((2 * s.nk + s.nv) * HEAD, s.nv * HEAD);
                let (stride, narrow) = (raw_width + zd, (2 * s.nv).next_multiple_of(64));
                r.mul(WRITE, qkvz, &w.mixed_h, &w.y, stride);
                r.mul(WRITE, gates, &w.mixed_h, &w.gates, narrow);
                r.mark("memory matmul");
                r.go(self.e.conv, [w.y.addr, raw.addr, filter.addr, w.gates.addr, w.q.addr, kv.addr, w.past.addr], [nk, nv, stride as u32, narrow as u32, eps], [t, 2 * nk + nv, 1]);
                r.mark("memory filter");
                r.go(self.e.delta, [self.state.addr + state, w.q.addr, kv.addr, w.att.addr, w.past.addr], [nk, nv, t], [nv, HEAD as u32 / 8, 1]);
                r.mark("memory");
                r.go(self.e.gnorm, [w.att.addr, norm.addr, w.y.addr + (raw_width * 4) as u64, w.att_h.addr], [nv, stride as u32, eps], [t, nv, 1]);
                r.mark("memory norm");
                r.mul(WRITE, out, &w.att_h, &w.result, s.d);
                r.mark("memory matmul");
            }
            Body::Full { qkvg, norms, out, k, v } => {
                let (qd, kd) = (s.nh * s.hd, s.nkv * s.hd);
                let stride = 2 * qd + 2 * kd;
                r.mul(WRITE, qkvg, &w.mixed_h, &w.y, stride);
                r.mark("attention matmul");
                let (nh, nkv, hd) = (s.nh as u32, s.nkv as u32, s.hd as u32);
                let split = SplitPush {
                    p: [w.y.addr, norms.addr, norms.addr + s.hd as u64 * 4, self.rope.addr, w.q.addr, k.addr, v.addr, r.pass.addr],
                    nh,
                    nkv,
                    hd,
                    eps: s.eps,
                    width: stride as u32,
                    turn: Turn::Front as u32,
                };
                r.g.dispatch(r.c, r.p.split, &split, [t, nh + 2 * nkv, 1]);
                r.mark("split heads");
                r.g.dispatch(r.c, r.p.attn, &AttnPush { p: [w.q.addr, k.addr, v.addr, w.att.addr, r.pass.addr], nh, nkv, hd, window: 0 }, [t, nh, 1]);
                r.mark("attention");
                r.half(3, w.att.addr, qd, qd, w.y.addr + ((qd + 2 * kd) * 4) as u64, stride, &w.att_h);
                r.mark("attention");
                r.mul(WRITE, out, &w.att_h, &w.result, s.d);
                r.mark("attention matmul");
            }
        }
    }

    fn experts(&self, r: &mut Tape, l: &Layer) {
        let (w, d, ffn, t) = (r.w, self.s.d, self.s.ffn, r.t);
        let batch = t.next_multiple_of(16);
        self.loose(r, false, &l.router, &w.mixed, &w.router, (EXPERTS + 1, d), LOW_STRIDE);
        r.mark("router scores");
        r.mul(WRITE, &l.shared_first, &w.mixed_h, &w.shared, 2 * ffn);
        r.mark("shared expert");
        let route = [EXPERTS as u32, LOW_STRIDE as u32, t, l.first.groups, l.second.groups, r.p.cores(&l.first, FIRST, t).1, r.p.cores(&l.second, SECOND, t).1];
        r.go(self.e.route[0], [w.router.addr, w.plan.addr], route, [t, 1, 1]);
        r.half(2, w.shared.addr, ffn, 2 * ffn, 0, 0, &w.shared_h);
        r.mark("router top 8");
        r.go(self.e.route[1], [w.router.addr, w.plan.addr], route, [1, 1, 1]);
        r.mark("router plan");
        r.mul(WRITE, &l.shared_second, &w.shared_h, &w.shared_out, d);
        r.stamp("shared expert");
        r.g.barrier_args(r.c);
        r.mul_experts(FIRST, &l.first, &w.mixed_h, &w.firsts, 2 * ffn);
        r.mark("experts first");
        let blend = |y: &Buf| [y.addr, w.shared_out.addr, w.plan.addr, w.firsts_h.addr, w.result.addr];
        r.go(self.e.blend[0], blend(&w.firsts), [ffn as u32, batch], [t, USED as u32, 1]);
        r.mark("experts blend");
        r.mul_experts(SECOND, &l.second, &w.firsts_h, &w.seconds, d);
        r.mark("experts second");
        r.go(self.e.blend[1], blend(&w.seconds), [d as u32, batch], [t, 1, 1]);
        r.mark("experts blend");
    }

    #[allow(clippy::too_many_arguments)]
    fn loose(&self, r: &Tape, bf16: bool, m: &Buf, x: &Buf, y: &Buf, (rows, cols): (usize, usize), stride: usize) {
        let pipe = if bf16 { self.e.loose_bf16 } else { self.e.loose };
        r.go(pipe, [m.addr, x.addr, y.addr], [cols as u32, rows as u32, cols as u32, stride as u32], [r.t.div_ceil(LOOSE), rows.div_ceil(64) as u32, 1]);
    }

    fn record(&self, t: usize, stamps: Option<&mut Vec<&'static str>>) -> io::Result<Cmd> {
        let (g, w, d) = (&self.gpu, &self.w, self.s.d);
        let c = g.cmd()?;
        let mut r = Tape { g, c: &c, p: &self.p, w, x: &w.x, pass: &w.pass, t: t as u32, stamps };
        g.begin(&c)?;
        g.reset_stamps(&c);
        g.stamp(&c, 0);
        for (i, l) in self.layers.iter().enumerate() {
            let mut joined = i > 0;
            if i == self.ngram.layer {
                let n = &self.ngram;
                self.join(&mut r);
                joined = false;
                self.loose(&r, true, &n.key, &w.table, &w.key, (S * d, d), S * d);
                self.loose(&r, true, &n.value, &w.table, &w.value, (d, d), d);
                r.mark("n-grams");
                for p in self.e.ngram {
                    r.go(p, [w.x.addr, w.key.addr, w.value.addr, n.weights.addr, n.slots.addr, w.wish.addr, w.past.addr], [d as u32, self.s.eps.to_bits()], [r.t, S as u32, 1]);
                    r.mark("n-grams");
                }
            }
            self.mix(&mut r, &l.before_body, joined);
            self.body(&mut r, &l.body);
            self.mix(&mut r, &l.before_ffn, true);
            self.experts(&mut r, l);
        }
        self.mix(&mut r, &self.last, true);
        r.mul(PICK, &self.head, &w.mixed_h, &w.y, 0);
        r.mark("output head");
        g.dispatch(&c, self.p.pick, &PickPush { p: [w.best.addr, w.out.addr], groups: self.head.groups, pad: 0 }, [r.t, 1, 1]);
        g.end(&c)?;
        Ok(c)
    }

    /// Rows of the n-gram table for a token and the two before it.
    fn grams(&self, now: u32, before: [Option<u32>; 2]) -> impl Iterator<Item = u64> {
        let n = &self.ngram;
        // the end of a text hides everything before it, but not from itself
        let first = before[0].filter(|&t| t != n.end);
        let second = before[1].filter(|&t| first.is_some() && t != n.end);
        let parts = [now, first.unwrap_or(n.end), second.unwrap_or(n.end)];
        let mut mixed = (now as u64).wrapping_mul(n.factors[0]);
        let per = n.heads.len() / 2;
        let mut keys = [0u64; 2];
        for (k, key) in keys.iter_mut().enumerate() {
            mixed ^= (parts[k + 1] as u64).wrapping_mul(n.factors[k + 1]);
            *key = mixed;
        }
        n.heads.iter().enumerate().map(move |(h, &(size, at))| keys[h / per] % size + at)
    }

    /// Slots no kept row needs any more.
    fn spare(&self, n: usize) -> Vec<u32> {
        let busy = |s: &u32| self.trail.contains(s) || self.snaps.iter().any(|p| p.trail.contains(s));
        (0..POOL as u32).filter(|s| !busy(s)).take(n).collect()
    }

    /// Copies the state to or from `snap`; None empties it.
    fn restore(&mut self, snap: Option<usize>) -> io::Result<()> {
        let c = &self.state_cmd;
        self.gpu.begin(c)?;
        match snap {
            Some(i) => self.gpu.copy(c, &self.snaps[i].state, 0, &self.state, 0, self.state.size),
            None => self.gpu.zero(c, &self.state),
        }
        self.gpu.end(c)?;
        self.gpu.run(c)?;
        (self.folded, self.trail) = snap.map_or((0, Vec::new()), |i| (self.snaps[i].at, self.snaps[i].trail.clone()));
        Ok(())
    }

    /// Remembers the state, so the text can be cut here later.
    fn snap(&mut self) -> io::Result<()> {
        if self.folded == 0 || self.snaps.iter().any(|s| s.at == self.folded) {
            return Ok(());
        }
        let state = if self.snaps.len() == SNAPS { self.snaps.remove(0).state } else { self.gpu.buffer(self.state.size, Place::Vram)? };
        let c = &self.state_cmd;
        self.gpu.begin(c)?;
        self.gpu.copy(c, &self.state, 0, &state, 0, state.size);
        self.gpu.end(c)?;
        self.gpu.run(c)?;
        self.snaps.push(Snap { at: self.folded, trail: self.trail.clone(), state });
        Ok(())
    }

    pub fn forward(&mut self, tokens: &[u32], parents: &[usize], sm: Sampling) -> io::Result<Vec<u32>> {
        let t = tokens.len();
        assert!((1..=MAX_ROWS).contains(&t) && parents.len() == t);
        let past = self.used.len();
        if past + t > self.ctx + MAX_ROWS {
            return Err(io::Error::other("context is full"));
        }
        if let Some(mut g) = self.guesser.take() {
            let seen = if g.shown || g.due.is_empty() { Ok(0) } else { self.catch_up(&mut g, tokens[0], false) };
            // the pass overwrites what these rows left in the streams
            g.due.clear();
            self.guesser = Some(g);
            seen?;
        }
        let rows: Vec<(usize, u32)> = parents.iter().enumerate().map(|(i, &p)| (p, self.free[self.free.len() - 1 - i])).collect();
        write_pass(self.w.pass.slice(), past, sm, (1.0, 0.0), &rows);

        let own = self.spare(t);
        assert!(own.len() == t, "a slot for every row");
        let ps = self.w.past.slice::<u32>();
        let new = &self.trail[self.trail.len() - (past - self.folded)..];
        ps[0] = new.len() as u32;
        ps[KEEP..][..new.len()].copy_from_slice(new);
        ps[OWN..][..t].copy_from_slice(&own);
        let mut paths: Vec<Vec<u32>> = Vec::with_capacity(t);
        let mut grams = Vec::with_capacity(t * self.ngram.heads.len());
        for (i, &parent) in parents.iter().enumerate() {
            let path = if parent == ROOT { Vec::new() } else { [&paths[parent][..], &[parent as u32]].concat() };
            ps[PARENT + i] = if parent == ROOT { NONE } else { parent as u32 };
            ps[DEPTH + i] = path.len() as u32;
            ps[PATH + i * MAX_ROWS..][..path.len()].copy_from_slice(&path);
            let before = path.iter().rev().map(|&r| r | ROW).chain(self.trail.iter().rev().copied()).chain(std::iter::repeat(NONE));
            ps[BACKS + i * BACK..][..BACK].iter_mut().zip(before).for_each(|(to, from)| *to = from);
            let mut words = path.iter().rev().map(|&r| tokens[r as usize]).chain(self.text.iter().rev().copied());
            grams.extend(self.grams(tokens[i], [words.next(), words.next()]));
            paths.push(path);
        }
        let (d, cols) = (self.s.d, self.ngram.table.cols);
        let mut meant = vec![0f32; t * d];
        meant.par_chunks_mut(cols).zip(&grams).try_for_each(|(to, &row)| self.ngram.table.read(row, to))?;
        self.w.table.slice::<f32>()[..t * d].copy_from_slice(&meant);
        let x = self.w.x.slice::<f32>();
        let mut row = vec![0f32; d];
        for (to, &tok) in x.chunks_exact_mut(S * d).zip(tokens) {
            self.embed(tok, &mut row)?;
            to.chunks_exact_mut(d).for_each(|to| to.copy_from_slice(&row));
        }
        if self.cmds[t].is_none() {
            self.cmds[t] = Some(self.record(t, None)?);
        }
        self.gpu.run(self.cmds[t].as_ref().expect("recorded above"))?;
        // the state now holds the whole text; running the pass again must not
        // add the last rows twice
        self.w.past.slice::<u32>()[0] = 0;
        self.folded = past;
        self.trail.drain(..self.trail.len().saturating_sub(BACK));
        self.own = own;
        if self.want_snap {
            self.want_snap = false;
            self.snap()?;
        }
        Ok(self.w.out.slice::<u32>()[..t].to_vec())
    }

    pub fn feed(&mut self, tokens: &[u32], sm: Sampling) -> io::Result<Vec<u32>> {
        let mut next = Vec::with_capacity(tokens.len());
        for (i, ch) in tokens.chunks(MAX_ROWS).enumerate() {
            // the next request most likely starts with the same prompt
            self.want_snap |= (i + 1) * MAX_ROWS >= tokens.len();
            next.extend(self.forward(ch, &chain(ch.len()), sm)?);
            self.commit(ch, &(0..ch.len()).collect::<Vec<_>>());
        }
        self.want_snap = true;
        Ok(next)
    }

    pub fn commit(&mut self, tokens: &[u32], rows: &[usize]) {
        let last = self.free.len() - 1;
        let keep: Vec<u32> = rows.iter().map(|&r| self.free[last - r]).collect();
        let at = PAST + self.used.len();
        self.w.pass.slice::<u32>()[at..][..keep.len()].copy_from_slice(&keep);
        if let Some(g) = &mut self.guesser {
            g.pass.slice::<u32>()[at..][..keep.len()].copy_from_slice(&keep);
            g.due = rows.to_vec();
            g.shown = false;
        }
        self.free.retain(|s| !keep.contains(s));
        self.used.extend(&keep);
        self.trail.extend(rows.iter().map(|&r| self.own[r]));
        self.text.extend(rows.iter().map(|&r| tokens[r]));
    }

    /// Forget everything after the first `n` tokens.  The state cannot go
    /// back, so it starts again from the last snapshot before that.
    pub fn truncate(&mut self, n: usize) -> io::Result<()> {
        if n >= self.text.len() {
            return Ok(());
        }
        let gone = self.text.len() - n;
        if let Some(g) = &mut self.guesser {
            g.due.truncate(g.due.len().saturating_sub(gone));
            g.shown = false;
        }
        let mut again = Vec::new();
        let keep = if n >= self.folded {
            self.trail.truncate(self.trail.len() - (self.text.len() - n));
            n
        } else {
            for i in (0..self.snaps.len()).rev().filter(|&i| self.snaps[i].at > n).collect::<Vec<_>>() {
                let s = self.snaps.remove(i);
                self.gpu.free(s.state);
            }
            let best = (0..self.snaps.len()).max_by_key(|&i| self.snaps[i].at);
            self.restore(best)?;
            if let Some(g) = &mut self.guesser {
                g.due.clear();
            }
            again = self.text[self.folded..n].to_vec();
            self.folded
        };
        self.text.truncate(keep);
        self.free.extend(self.used.drain(keep..).rev());
        self.want_snap = false;
        for ch in again.chunks(MAX_ROWS) {
            self.forward(ch, &chain(ch.len()), Sampling::default())?;
            self.commit(ch, &(0..ch.len()).collect::<Vec<_>>());
        }
        Ok(())
    }
}
