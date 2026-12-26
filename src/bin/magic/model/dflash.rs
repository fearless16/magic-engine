//! DFlash2 block drafter: a small model that reads what the exact model
//! thinks at a few of its layers and guesses the next 15 positions at once,
//! 16 candidates each, with a score for every pair of neighbours.  Its guesses
//! are only ever checked, never trusted.

use std::io;
use std::path::Path;

use crate::gpu::{Acts, Buf, Cmd, Gpu, Heads, Input, Loader, Mat, Pass, Pipe, Pipes, Place, Quant, Tape, Turn, WRITE, spv};
use crate::guess::{Step, TOP};
use crate::loader::gguf::scan_gguf;
use crate::rows::MAX_ROWS;
use crate::weights::{Source, bf16_to_f32, invalid, whole};

/// What the drafter has to know about the model it was made for.
pub struct Host<'a> {
    pub layers: usize,
    pub d: usize,
    pub nh: usize,
    pub hd: usize,
    pub vocab: usize,
    pub eps: f32,
    pub theta: f32,
    pub head: &'a Mat,
    pub kv_slots: usize,
    /// Window of its layers that have one, and the slots of those.
    pub near: (u32, usize),
}

/// The places in GPU memory that the model and its drafter take turns in.
#[derive(Clone, Copy)]
pub struct Desk {
    /// rows on their way through the layers
    pub x: u64,
    /// what a matrix made of them
    pub y: u64,
    /// what the next matrix gets
    pub to: Input,
    /// queries, and what attention makes of them
    pub q: u64,
    pub att: u64,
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
    /// Its cache uses the slots of the model's layers with a window.
    pub near: bool,
    /// Rows of one block, the pending token included.
    pub block: usize,
    pub mask: u32,
    pub pass: Pass,
    cmd: Option<Cmd>,
    taps: Vec<usize>,
    d: usize,
    ffn: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    group: usize,
    rank: usize,
    vocab: usize,
    eps: f32,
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

const TAPS: usize = 2;

impl Flash {
    /// The window of the drafter in this file, and the bytes that every
    /// position leaves in its cache.
    pub fn cache(path: &Path) -> io::Result<(usize, u64)> {
        let src = Source::open(path, scan_gguf(path)?)?;
        let bytes = src.int("block_count")? * src.int("attention.head_count_kv")? * src.int("attention.key_length")? * 4;
        Ok((src.int("attention.sliding_window").unwrap_or(0), bytes as u64))
    }

    pub fn load(path: &Path, up: &mut Loader, p: &mut Pipes, s: &Host) -> io::Result<Flash> {
        let (near_window, near_slots) = s.near;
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
        // it can share the slots of the model's own layers with a window
        let near = window > 0 && window <= near_window;
        let kv_bytes = (if near { near_slots } else { s.kv_slots } * nkv * hd * 2) as u64;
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
        for m in layers.iter().flat_map(|l| [&l.qkv, &l.wo, &l.gu, &l.wd, &l.around_attn.proj, &l.around_ffn.proj]).chain([&fc, &kv, &hidden, s.head]) {
            p.need(gpu, m, WRITE)?;
        }
        for (how, n) in [(Acts::Plain, d), (Acts::Normed, d), (Acts::Plain, nh * hd), (Acts::Silu, ffn)] {
            p.need_quant(gpu, how, n, false)?;
            p.need_quant(gpu, how, n, up.wide)?;
        }
        let (before, after) = (src.bf16("selector_predecessor.weight")?, src.bf16("selector_successor.weight")?);
        if before.len() != s.vocab * rank || after.len() != s.vocab * rank {
            return Err(invalid("the drafter has another vocabulary than the model"));
        }
        let rows = p.widest as u64;
        // shaders write whole batches of up to 16 rows
        let floats = |n: usize| (block.next_multiple_of(16) * n * 4) as u64;
        let v = |n: u64| gpu.buffer(n, Place::Vram);
        let wide = (rows * (taps.len() * d) as u64, 256u32);
        let steps = spv!("draft");
        Ok(Flash {
            near,
            block,
            mask,
            pass: Pass::new(gpu, s.kv_slots)?,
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
            vocab: s.vocab,
            eps: s.eps,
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
            norm_pipe: gpu.pipeline(steps, 64, &[0, 0, 0, wide.1])?,
            conv_pipe: [gpu.pipeline(steps, 64, &[1, 0, 0, wide.1])?, gpu.pipeline(steps, 64, &[1, 1, 0, wide.1])?],
            top_pipe: gpu.pipeline(spv!("topk"), 64, &[TOP as u32, 0, 0, 1024])?,
        })
    }

    /// Keys and values of its layers, one row per slot.
    pub fn caches(&self) -> impl Iterator<Item = &Buf> {
        self.layers.iter().flat_map(|l| [&l.k, &l.v])
    }

    /// Widest input and output row this drafter puts into the shared buffers.
    pub fn widths(&self) -> (usize, usize) {
        let kv = 2 * self.nkv * self.hd;
        (self.ffn, (2 * self.ffn).max(kv * self.layers.len()).max(self.nh * self.hd + kv))
    }

    /// Notes what enters layer `l` of the exact model, if the drafter wants it.
    pub fn tap(&self, r: &Tape, l: usize, x: u64) {
        for k in (0..self.taps.len()).filter(|&k| self.taps[k] == l) {
            let at = (k * self.d) as u64;
            let to = Input { half: 0, ints: self.fq.addr + at, scales: self.fs.addr + at / 4 };
            r.quant(Acts::Plain, false, Quant { x, n: self.d, stride: self.d, ..Default::default() }, to, self.taps.len() * self.d);
        }
    }

    fn heads(&self, l: &Layer, nh: usize, desk: Desk, ps: u64) -> Heads {
        Heads { nh, nkv: self.nkv, hd: self.hd, window: l.window, turn: Turn::Halves, qk_norm: l.norms.addr + 2 * self.d as u64 * 4, q: desk.q, att: desk.att, k: l.k.addr, v: l.v.addr, ps, next: self.pass.next() }
    }

    /// Part of the exact pass: every row leaves its keys and values in the
    /// drafter's cache too, in the slots the exact model uses for it.
    pub fn inject(&self, r: &mut Tape, desk: Desk, ps: u64) {
        let y = desk.y;
        r.mul(WRITE, &self.fc, Input { half: 0, ints: self.fq.addr, scales: self.fs.addr }, y, self.d);
        r.mark("drafter input");
        r.input(&self.kv, Acts::Normed, Quant { x: y, n: self.d, stride: self.d, gain: self.fc_norm.addr, ..Default::default() }, desk.to);
        r.mark("drafter input");
        let each = 2 * self.nkv * self.hd;
        let all = each * self.layers.len();
        r.mul(WRITE, &self.kv, desk.to, y, all);
        r.mark("drafter input");
        for (i, l) in self.layers.iter().enumerate() {
            r.split(y + (i * each * 4) as u64, all, self.heads(l, 0, desk, ps));
        }
        r.mark("drafter input");
    }

    /// Guesses the rows after `past` positions, which use these cache slots.
    /// Row 0 of the desk is the pending token, the others are masks.
    #[allow(clippy::too_many_arguments)]
    pub fn run(&mut self, g: &Gpu, p: &Pipes, head: &Mat, rope: u64, desk: Desk, past: usize, slots: &[u32]) -> io::Result<()> {
        // every row of the block sees all of it
        self.pass.after(past);
        slots.iter().enumerate().for_each(|(i, &slot)| self.pass.row(i, past + i, slot, slots));
        if self.cmd.is_none() {
            let c = g.cmd()?;
            self.record(&mut Tape { g, c: &c, p, rope, ps: self.pass.addr(), t: self.block as u32, eps: self.eps, stamps: None }, desk, head)?;
            self.cmd = Some(c);
        }
        g.run(self.cmd.as_ref().expect("recorded above"))
    }

    fn record(&self, r: &mut Tape, desk: Desk, head: &Mat) -> io::Result<()> {
        let (d, t) = (self.d, r.t);
        let (qd, kv) = (self.nh * self.hd, 2 * self.nkv * self.hd);
        let Desk { x, y, to, .. } = desk;
        let groups = d / self.group;
        let width = groups * TAPS * 2;
        // one of the steps of draft.comp
        let small = |r: &Tape, pipe: Pipe, p: [u64; 4], eps: f32| r.go(pipe, p, [d as u32, self.group as u32, TAPS as u32, width as u32, eps.to_bits()], [t, 1, 1]);
        // filter over this row and the one before; `side` 0 before a step, 1 after it
        let conv = |r: &Tape, k: &Conv, side: usize, from: u64, to: u64| {
            let base = k.base.addr + (side * TAPS * d * 4) as u64;
            let dynamic = self.dynamic.addr + (side * TAPS * groups * 4) as u64;
            small(r, self.conv_pipe[side], [from, base, dynamic, to], 0.0);
        };
        let plain = |x: u64, n: usize| Quant { x, n, stride: n, ..Default::default() };
        r.begin()?;
        for l in &self.layers {
            for (k, attends) in [(&l.around_attn, true), (&l.around_ffn, false)] {
                let gain = l.norms.addr + if attends { 0 } else { d as u64 * 4 };
                small(r, self.norm_pipe, [x, gain, 0, self.nn.addr], r.eps);
                r.mark("draft");
                r.input(&k.proj, Acts::Plain, plain(self.nn.addr, d), to);
                r.mark("draft");
                r.mul(WRITE, &k.proj, to, self.dynamic.addr, width);
                r.mark("draft");
                conv(r, k, 0, self.nn.addr, self.mixed.addr);
                r.mark("draft");
                r.input(if attends { &l.qkv } else { &l.gu }, Acts::Plain, plain(self.mixed.addr, d), to);
                r.mark("draft");
                if attends {
                    let h = self.heads(l, self.nh, desk, self.pass.addr());
                    r.mul(WRITE, &l.qkv, to, y, qd + kv);
                    r.mark("draft");
                    r.split(y, qd + kv, h);
                    r.mark("draft");
                    r.attn(h, 0);
                    r.mark("draft");
                    r.input(&l.wo, Acts::Plain, plain(desk.att, qd), to);
                    r.mark("draft");
                    r.mul(WRITE, &l.wo, to, y, d);
                } else {
                    r.mul(WRITE, &l.gu, to, y, 2 * self.ffn);
                    r.mark("draft");
                    r.input(&l.wd, Acts::Silu, Quant { x: y, n: self.ffn, stride: 2 * self.ffn, ..Default::default() }, to);
                    r.mark("draft");
                    r.mul(WRITE, &l.wd, to, y, d);
                }
                r.mark("draft");
                conv(r, k, 1, y, x);
                r.mark("draft");
            }
        }
        let out = Quant { gain: self.out_norm.addr, ..plain(x, d) };
        r.input(&self.hidden, Acts::Normed, out, to);
        if head.wide != self.hidden.wide {
            r.input(head, Acts::Normed, out, to);
        }
        r.mark("draft");
        r.mul(WRITE, head, to, self.logits.addr, self.vocab);
        r.mul(WRITE, &self.hidden, to, self.gate.addr, self.rank);
        r.mark("draft");
        r.go(self.top_pipe, [self.logits.addr, self.top.addr], [self.vocab as u32; 2], [t, 1, 1]);
        r.g.end(r.c)
    }

    /// Scores the candidates of the last guessing pass, which started from the
    /// token `pending`.
    pub fn steps(&self, pending: u32) -> Vec<Step> {
        let (top, gate) = (self.top.slice::<[u32; 2]>(), self.gate.slice::<f32>());
        lattice(&top[..self.block * TOP], gate, (&self.before, &self.after), self.rank, pending)
    }
}

/// A step for each row but the first, from its best tokens in `top` and its
/// `gate`; the tables have a line of `rank` numbers per token.
fn lattice(top: &[[u32; 2]], gate: &[f32], (before, after): (&[u16], &[u16]), rank: usize, pending: u32) -> Vec<Step> {
    let table = |t: &[u16], id: u32, out: &mut [f32]| {
        for (o, &h) in out.iter_mut().zip(&t[id as usize * rank..]) {
            *o = bf16_to_f32(h);
        }
    };
    let mut out: Vec<Step> = Vec::with_capacity(top.len() / TOP - 1);
    let mut p = vec![0f32; rank];
    let mut a = vec![0f32; rank * TOP];
    for i in 1..top.len() / TOP {
        let row = &top[i * TOP..][..TOP];
        let ids: [u32; TOP] = std::array::from_fn(|c| row[c][1]);
        if ids.iter().any(|&id| id as usize >= after.len() / rank) {
            break; // numbers out of hand name no token, and nothing follows from them
        }
        let g = &gate[i * rank..][..rank];
        for (c, a) in a.chunks_exact_mut(rank).enumerate() {
            table(after, ids[c], a);
            a.iter_mut().zip(g).for_each(|(a, g)| *a *= g);
        }
        let mut score = [[0f32; TOP]; TOP];
        let from = out.last().map_or(vec![pending], |s| s.ids.to_vec());
        for (s, id) in score.iter_mut().zip(from) {
            table(before, id, &mut p);
            for (c, a) in a.chunks_exact(rank).enumerate() {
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
        out.push(Step { ids, score, plain: std::array::from_fn(|c| f32::from_bits(row[c][0])) });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rows::NOBODY;

    /// Where the numbers of the drafter got out of hand, no token is the best.
    #[test]
    fn a_step_without_tokens_ends_the_lattice() {
        const VOCAB: usize = 40;
        let table = vec![0x3f80u16; VOCAB * 8]; // ones
        let gate = vec![1f32; 4 * 8];
        let steps = |bad: Option<(usize, usize)>| {
            let mut top: Vec<[u32; 2]> = (0..4 * TOP).map(|i| [2f32.to_bits(), (i % TOP) as u32]).collect();
            if let Some((row, place)) = bad {
                top[row * TOP + place..(row + 1) * TOP].fill([(-3.4e38f32).to_bits(), NOBODY]);
            }
            lattice(&top, &gate, (&table, &table), 8, VOCAB as u32 - 1)
        };
        let whole = steps(None);
        // eight products of ones, and the score of the token itself
        assert!(whole.len() == 3 && whole[0].score[0] == [10.0; TOP] && whole[1..].iter().all(|s| s.score == [[10.0; TOP]; TOP]) && whole.iter().all(|s| s.plain == [2.0; TOP]));
        // the first row is the pending token, nobody looks at it
        assert_eq!([(0, 0), (1, 0), (2, 0), (3, 0), (3, TOP - 1)].map(|bad| steps(Some(bad)).len()), [3, 0, 1, 2, 2]);
    }
}
