//! DFlash2 block drafter: a small model that reads what the exact model
//! thinks at a few of its layers and guesses the next 15 positions at once,
//! 16 candidates each, with a score for every pair of neighbours.  Its guesses
//! are only ever checked, never trusted.

use std::io;
use std::path::Path;

use crate::gpu::{Heads, Loader, MAX_ROWS, Mat, Pipes, Quant, Rec, Shape, Turn, WRITE, pass_bytes};
use crate::loader::gguf::scan_gguf;
use crate::vk::{Buf, Cmd, Pipe, Place};
use crate::weights::{Source, bf16_to_f32, invalid, whole};

/// Candidates per position; fixed in topk.comp.
pub const TOP: usize = 16;

/// The candidates of one position after the pending token.
pub struct Step {
    pub ids: [u32; TOP],
    /// score[p][c]: candidate c after candidate p of the step before; the
    /// first step only has row 0.
    pub score: [[f32; TOP]; TOP],
}

struct Conv {
    base: Buf,
    proj: Mat,
}

struct Layer {
    norms: Buf, // attention, ffn, query, key
    qkv: Mat,
    wo: Mat,
    gu: Mat,
    wd: Mat,
    around_attn: Conv,
    around_ffn: Conv,
    k: Buf,
    v: Buf,
    window: u32,
}

pub struct Flash {
    /// Rows of one block, the pending token included.
    pub block: usize,
    pub mask: u32,
    pub pass: Buf,
    pub cmd: Option<Cmd>,
    taps: Vec<usize>,
    d: usize,
    ffn: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    group: usize,
    rank: usize,
    // reading the exact model
    fc: Mat,
    fc_norm: Buf,
    kv: Mat, // keys and values of all layers
    fq: Buf,
    fs: Buf,
    // guessing
    layers: Vec<Layer>,
    out_norm: Buf,
    hidden: Mat,
    before: Vec<u16>,
    after: Vec<u16>,
    nn: Buf,
    dynamic: Buf,
    mixed: Buf,
    logits: Buf,
    top: Buf,
    gate: Buf,
    norm_pipe: Pipe,
    conv_pipe: [Pipe; 2],
    top_pipe: Pipe,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DraftPush {
    p: [u64; 4],
    n: u32,
    group: u32,
    taps: u32,
    dstride: u32,
    eps: f32,
    pad: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct TopPush {
    p: [u64; 2],
    n: u32,
    stride: u32,
}

const TAPS: usize = 2;

impl Flash {
    pub fn load(path: &Path, up: &mut Loader, p: &mut Pipes, s: &Shape, head: &Mat, kv_slots: usize) -> io::Result<Flash> {
        let src = Source::open(path, scan_gguf(path)?)?;
        let (d, nh, hd) = (src.int("embedding_length")?, src.int("attention.head_count")?, src.int("attention.key_length")?);
        let (nkv, ffn, n) = (src.int("attention.head_count_kv")?, src.int("feed_forward_length")?, src.int("block_count")?);
        let (rank, group) = (src.int("selector_rank")?, src.int("conv_group_size")?);
        let same = d == s.d && nh == s.nh && hd == s.hd && src.float("rope.freq_base")? == s.theta && src.float("attention.layer_norm_rms_epsilon")? == s.eps;
        if !same || src.int("selector_top_k")? != TOP || src.int("conv_kernel_size")? != TAPS {
            return Err(invalid("this drafter has a shape the engine does not know"));
        }
        let block = src.int("block_size")?;
        if !(2..=MAX_ROWS).contains(&block) {
            return Err(invalid(format!("the drafter guesses {block} rows at once, the engine takes 2 to {MAX_ROWS}")));
        }
        let mask = src.idx.metadata("tokenizer.ggml.mask_token_id").and_then(whole).ok_or_else(|| invalid("the drafter has no mask token"))? as u32;
        let taps = src.list("target_layers")?;
        if taps.iter().any(|&l| l >= s.layers) {
            return Err(invalid("the drafter reads layers the model does not have"));
        }
        let window = src.int("attention.sliding_window").unwrap_or(0) as u32;
        let sane = |v: usize| (1..=1 << 20).contains(&v);
        if ![nkv, ffn, n, rank, group, taps.len()].into_iter().all(sane) || !nh.is_multiple_of(nkv) || !ffn.is_multiple_of(32) || !d.is_multiple_of(group) || !rank.is_multiple_of(8) || taps.len() > 64 {
            return Err(invalid("the sizes in the drafter file make no sense"));
        }
        let mat = |name: &str, rows: usize, cols: usize| src.guesser_matrix(name)?.sized(name, rows, cols);
        let (qd, kd, dynamic) = (nh * hd, nkv * hd, d / group * TAPS * 2);
        let gpu = up.gpu;
        let kv_bytes = (kv_slots * nkv * hd * 2) as u64;
        let mut kv = Vec::new();
        let mut layers = Vec::with_capacity(n);
        for l in 0..n {
            let nm = |t: &str| format!("blk.{l}.{t}.weight");
            let mut norms = Vec::new();
            for (t, len) in [("attn_norm", d), ("ffn_norm", d), ("attn_q_norm", hd), ("attn_k_norm", hd)] {
                norms.extend(src.vector(&nm(t), len)?);
            }
            kv.push(mat(&nm("attn_k"), kd, d)?);
            kv.push(mat(&nm("attn_v"), kd, d)?);
            let qkv = [mat(&nm("attn_q"), qd, d)?, mat(&nm("attn_k"), kd, d)?, mat(&nm("attn_v"), kd, d)?];
            let conv = |t: &str, up: &mut Loader| -> io::Result<Conv> {
                Ok(Conv { base: up.floats(&src.vector(&format!("blk.{l}.{t}_conv_base"), 2 * TAPS * d)?)?, proj: up.mat(&[mat(&nm(&format!("{t}_conv_proj")), dynamic, d)?])? })
            };
            let (around_attn, around_ffn) = (conv("attn", up)?, conv("ffn", up)?);
            layers.push(Layer {
                norms: up.floats(&norms)?,
                qkv: up.mat_wide(&qkv)?,
                wo: up.mat_wide(&[mat(&nm("attn_output"), d, qd)?])?,
                gu: up.mat_wide(&[mat(&nm("ffn_gate"), ffn, d)?, mat(&nm("ffn_up"), ffn, d)?])?,
                wd: up.mat_wide(&[mat(&nm("ffn_down"), d, ffn)?])?,
                around_attn,
                around_ffn,
                k: gpu.buffer(kv_bytes, Place::Vram)?,
                v: gpu.buffer(kv_bytes, Place::Vram)?,
                window,
            });
        }
        let fc = up.mat(&[mat("fc.weight", d, taps.len() * d)?])?;
        let kv = up.mat(&kv)?;
        let hidden = up.mat(&[mat("selector_hidden.weight", rank, d)?])?;
        for m in layers.iter().flat_map(|l| [&l.qkv, &l.wo, &l.gu, &l.wd, &l.around_attn.proj, &l.around_ffn.proj]).chain([&fc, &kv, &hidden, head]) {
            p.need(gpu, m, WRITE)?;
        }
        for (mode, n) in [(0, d), (1, d), (0, nh * hd), (2, ffn)] {
            p.need_quant(gpu, mode, n, false)?;
            p.need_quant(gpu, mode, n, up.wide)?;
        }
        let (before, after) = (src.bf16("selector_predecessor.weight")?, src.bf16("selector_successor.weight")?);
        if before.len() != s.vocab * rank || after.len() != s.vocab * rank {
            return Err(invalid("the drafter has another vocabulary than the model"));
        }
        let rows = MAX_ROWS as u64;
        // shaders write whole batches of up to 16 rows
        let floats = |n: usize| (block.next_multiple_of(16) * n * 4) as u64;
        let v = |n: u64| gpu.buffer(n, Place::Vram);
        let wide = (rows * (taps.len() * d) as u64, 256u32);
        let spv = include_bytes!("shaders/draft.spv");
        Ok(Flash {
            block,
            mask,
            pass: gpu.buffer(pass_bytes(kv_slots), Place::VramMapped)?,
            cmd: None,
            fq: v(wide.0)?,
            fs: v(wide.0 / 4)?,
            taps,
            d,
            ffn,
            nh,
            nkv,
            hd,
            group,
            rank,
            fc,
            fc_norm: up.floats(&src.vector("enc.output_norm.weight", d)?)?,
            kv,
            layers,
            out_norm: up.floats(&src.vector("output_norm.weight", d)?)?,
            hidden,
            before,
            after,
            nn: v(floats(d))?,
            dynamic: v(floats(d / group * TAPS * 2))?,
            mixed: v(floats(d))?,
            logits: v(floats(s.vocab))?,
            top: gpu.buffer(floats(TOP * 2), Place::Readback)?,
            gate: gpu.buffer(floats(rank), Place::Readback)?,
            norm_pipe: gpu.pipeline(spv, 64, &[0, 0, 0, wide.1])?,
            conv_pipe: [gpu.pipeline(spv, 64, &[1, 0, 0, wide.1])?, gpu.pipeline(spv, 64, &[1, 1, 0, wide.1])?],
            top_pipe: gpu.pipeline(include_bytes!("shaders/topk.spv"), 64, &[TOP as u32, 0, 0, 1024])?,
        })
    }

    /// Widest input and output row this drafter puts into the shared buffers.
    pub fn widths(&self) -> (usize, usize) {
        let kv = 2 * self.nkv * self.hd;
        (self.ffn, (2 * self.ffn).max(kv * self.layers.len()).max(self.nh * self.hd + kv))
    }

    /// Notes what enters layer `l` of the exact model, if the drafter wants it.
    pub fn tap(&self, r: &Rec, l: usize, x: u64) {
        for k in (0..self.taps.len()).filter(|&k| self.taps[k] == l) {
            let at = (k * self.d) as u64;
            r.quant_to(0, false, Quant { x, n: self.d, stride: self.d, ..Default::default() }, [self.fq.addr + at, self.fs.addr + at / 4], self.taps.len() * self.d);
        }
    }

    fn heads(&self, l: &Layer, nh: usize) -> Heads {
        Heads { nh, nkv: self.nkv, hd: self.hd, window: l.window, turn: Turn::Halves, qk_norm: l.norms.addr + 2 * self.d as u64 * 4, k: l.k.addr, v: l.v.addr }
    }

    /// Part of the exact pass: every row leaves its keys and values in the
    /// drafter's cache too, in the slots the exact model uses for it.
    pub fn inject(&self, r: &mut Rec) {
        let y = r.w.y.addr;
        r.mul_from(WRITE, &self.fc, self.fq.addr, self.fs.addr, y, self.d);
        r.mark("drafter input");
        r.quant(1, Quant { x: y, n: self.d, stride: self.d, gain: self.fc_norm.addr, ..Default::default() });
        r.mark("drafter input");
        let each = 2 * self.nkv * self.hd;
        let all = each * self.layers.len();
        r.mul(WRITE, &self.kv, y, all);
        r.mark("drafter input");
        for (i, l) in self.layers.iter().enumerate() {
            r.split(y + (i * each * 4) as u64, all, self.heads(l, 0));
        }
        r.mark("drafter input");
    }

    /// The pass that guesses: `block` rows, the first one is the pending token.
    pub fn record(&self, r: &mut Rec, head: &Mat, vocab: usize) -> io::Result<()> {
        let (g, c, w, d, t) = (r.g, r.c, r.w, self.d, r.t);
        let (qd, kv) = (self.nh * self.hd, 2 * self.nkv * self.hd);
        let (x, y) = (w.x.addr, w.y.addr);
        let groups = d / self.group;
        let push = |p: [u64; 4], eps: f32| DraftPush { p, n: d as u32, group: self.group as u32, taps: TAPS as u32, dstride: (groups * TAPS * 2) as u32, eps, pad: 0 };
        // filter over this row and the one before; `side` 0 before a step, 1 after it
        let conv = |c: &Cmd, k: &Conv, side: usize, from: u64, to: u64| {
            let base = k.base.addr + (side * TAPS * d * 4) as u64;
            let dynamic = self.dynamic.addr + (side * TAPS * groups * 4) as u64;
            g.dispatch(c, self.conv_pipe[side], &push([from, base, dynamic, to], 0.0), [t, 1, 1]);
        };
        let plain = |x: u64, n: usize| Quant { x, n, stride: n, ..Default::default() };
        g.begin(c)?;
        g.reset_stamps(c);
        for l in &self.layers {
            for (k, gain) in [(&l.around_attn, l.norms.addr), (&l.around_ffn, l.norms.addr + d as u64 * 4)] {
                g.dispatch(c, self.norm_pipe, &push([x, gain, 0, self.nn.addr], r.eps), [t, 1, 1]);
                r.mark("draft");
                r.quant(0, plain(self.nn.addr, d));
                r.mark("draft");
                r.mul(WRITE, &k.proj, self.dynamic.addr, groups * TAPS * 2);
                r.mark("draft");
                conv(c, k, 0, self.nn.addr, self.mixed.addr);
                r.mark("draft");
                r.input(if gain == l.norms.addr { &l.qkv } else { &l.gu }, 0, plain(self.mixed.addr, d));
                r.mark("draft");
                if gain == l.norms.addr {
                    let h = self.heads(l, self.nh);
                    r.mul(WRITE, &l.qkv, y, qd + kv);
                    r.mark("draft");
                    r.split(y, qd + kv, h);
                    r.mark("draft");
                    r.attn(h);
                    r.mark("draft");
                    r.input(&l.wo, 0, plain(w.att.addr, qd));
                    r.mark("draft");
                    r.mul(WRITE, &l.wo, y, d);
                } else {
                    r.mul(WRITE, &l.gu, y, 2 * self.ffn);
                    r.mark("draft");
                    r.input(&l.wd, 2, Quant { x: y, n: self.ffn, stride: 2 * self.ffn, ..Default::default() });
                    r.mark("draft");
                    r.mul(WRITE, &l.wd, y, d);
                }
                r.mark("draft");
                conv(c, k, 1, y, x);
                r.mark("draft");
            }
        }
        let out = Quant { gain: self.out_norm.addr, ..plain(x, d) };
        r.quant(1, out);
        if head.wide {
            r.input(head, 1, out);
        }
        r.mark("draft");
        r.mul(WRITE, head, self.logits.addr, vocab);
        r.mul(WRITE, &self.hidden, self.gate.addr, self.rank);
        r.mark("draft");
        g.dispatch(c, self.top_pipe, &TopPush { p: [self.logits.addr, self.top.addr], n: vocab as u32, stride: vocab as u32 }, [t, 1, 1]);
        g.end(c)
    }

    /// Scores the candidates of the last guessing pass, which started from the
    /// token `pending`.
    pub fn lattice(&self, pending: u32) -> Vec<Step> {
        let (top, gate) = (self.top.slice::<[u32; 2]>(), self.gate.slice::<f32>());
        let table = |t: &[u16], id: u32, out: &mut [f32]| {
            for (o, &h) in out.iter_mut().zip(&t[id as usize * self.rank..]) {
                *o = bf16_to_f32(h);
            }
        };
        let mut out: Vec<Step> = Vec::with_capacity(self.block - 1);
        let mut p = vec![0f32; self.rank];
        let mut a = vec![0f32; self.rank * TOP];
        for i in 1..self.block {
            let row = &top[i * TOP..][..TOP];
            let ids: [u32; TOP] = std::array::from_fn(|c| row[c][1]);
            let g = &gate[i * self.rank..][..self.rank];
            for (c, a) in a.chunks_exact_mut(self.rank).enumerate() {
                table(&self.after, ids[c], a);
                a.iter_mut().zip(g).for_each(|(a, g)| *a *= g);
            }
            let mut score = [[0f32; TOP]; TOP];
            let from = out.last().map_or(vec![pending], |s| s.ids.to_vec());
            for (s, id) in score.iter_mut().zip(from) {
                table(&self.before, id, &mut p);
                for (c, a) in a.chunks_exact(self.rank).enumerate() {
                    // eight sums side by side, so the compiler can use wide registers
                    let mut sum = [0f32; 8];
                    for (a, p) in a.chunks_exact(8).zip(p.chunks_exact(8)) {
                        for k in 0..8 {
                            sum[k] += a[k] * p[k];
                        }
                    }
                    s[c] = f32::from_bits(row[c][0]) + sum.iter().sum::<f32>();
                }
            }
            out.push(Step { ids, score });
        }
        out
    }
}
