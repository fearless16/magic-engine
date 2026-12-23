//! Models made of attention and feed-forward layers only.  One pass takes up
//! to 64 rows that form a tree of guesses; the weights are read once however
//! many rows there are.

use std::io;

use super::dflash::{Desk, Flash, Host};
use super::{Facts, Family, Model, Plan, Recorded};
use crate::gpu::{ADD, Acts, Answers, Buf, Cmd, Far, Gpu, Heads, Input, Loader, Mat, Pass, Pipes, Place, Quant, STRETCH, Slots, Tape, Turn, WIDEST_HEAD, WRITE};
use crate::guess::{Draft, Lattice};
use crate::loader::gguf::GgufFileIndex;
use crate::mem;
use crate::rows::{MAX_ROWS, Sampling};
use crate::weights::{Kind, Raw, Source, invalid};

pub const FAMILY: Family = Family { names: &["qwen3", "muse-glimmer"], supports, sees: false, load: |p| Ok(Box::new(Dense::load(p)?)) };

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
    /// by rows, whether the draw is limited and the text long
    cmds: Recorded<(usize, bool, bool)>,
    long: Option<Far>,
    text: Vec<u32>,
    /// for layers that look at the whole text
    far: Slots,
    far_pass: Pass,
    /// for layers with a window: they keep the last positions only
    near: Slots,
    near_pass: Pass,
    flash: Option<Flash>,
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
        let tied = plan.idx.tensor("output.weight").is_none();
        let src = Source::open(&plan.path, plan.idx)?;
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
        // the rotation and two lists of slots
        let mut far_each = (s.layers as u64 - near_layers) * each + s.hd as u64 * 4 + 12 + Far::each(s.nh, s.hd);
        let mut need = src.size() + (256 << 20);
        if let Some(d) = &plan.drafter {
            need += std::fs::metadata(d)?.len() + (256 << 20);
            let (w, bytes) = Flash::cache(d)?;
            *(if w > 0 && w <= window { &mut near_each } else { &mut far_each }) += bytes;
        }
        need += near_each * (window + BACK) as u64;
        let ctx = mem::context(gpu.vram_free(), need, far_each, plan.ctx, src.int("context_length").unwrap_or(mem::USUAL))?;
        let kv_slots = ctx + MAX_ROWS;
        let near_keep = if window == 0 { 0 } else { ctx.min(window + BACK) };
        let near_slots = near_keep + MAX_ROWS;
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
        let long = Far::new(&up, (s.nh, s.hd), kv_slots, seen)?;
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
        let r = MAX_ROWS as u64;
        let (df, dy) = flash.as_ref().map_or((0, 0), |f| f.widths());
        let widest = s.d.max(s.nh * s.hd).max(s.ffn).max(df) as u64;
        let wide_y = ((2 * s.nh + 2 * s.nkv) * s.hd).max(2 * s.ffn).max(s.d).max(dy) as u64;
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
        let (far_pass, near_pass) = (Pass::new(&gpu, kv_slots)?, Pass::new(&gpu, kv_slots)?);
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
            ctx,
            weight_bytes,
        })
    }

    /// Records the whole pass for `t` rows.  `limited` as in `Answers::record`,
    /// `long`: the matrix cores read the older part of the text.
    fn record(&self, (t, limited, long): (usize, bool, bool), stamps: Option<&mut Vec<&'static str>>) -> io::Result<Cmd> {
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
            let h = Heads { nh: s.nh, nkv: s.nkv, hd: s.hd, window: l.window, turn, qk_norm: nrm(2 * d), q: desk.q, att: desk.att, k: l.k.addr, v: l.v.addr, ps };
            r.split(ys, wide, h);
            r.mark("split heads");
            match &self.long {
                Some(far) if long => far.attn(&r, h),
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
        if !s.gated {
            r.input(&self.head, Acts::Normed, Quant { gain: self.out_norm.addr, ..x }, to);
            r.mark("quant");
        }
        self.answers.record(&mut r, &self.head, to, limited);
        if let Some(f) = &self.flash {
            f.inject(&mut r, desk, if f.near { &self.near_pass } else { &self.far_pass }.addr());
        }
        g.end(&c)?;
        Ok(c)
    }

    /// Could a row of the next pass leave something to the matrix cores?
    fn is_long(&self) -> bool {
        self.long.is_some() && Far::useful(self.text.len())
    }
}

impl Model for Dense {
    fn facts(&self) -> Facts {
        Facts { ctx: self.ctx, weight_bytes: self.weight_bytes, batch: if self.head.wide { 16 } else { 1 }, drafts: self.flash.is_some(), rewinds: true }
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
        let past = self.text.len();
        if past + t > self.ctx {
            return Err(io::Error::other("context is full"));
        }
        let s = &self.shape;
        self.far_pass.write(past, sm, (s.logit_scale, s.logit_cap), &self.far.rows(parents));
        if self.near.window() > 0 {
            self.near_pass.write(past, sm, (s.logit_scale, s.logit_cap), &self.near.rows(parents));
        }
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
        let long = self.is_long();
        if let Some(far) = self.long.as_ref().filter(|_| long) {
            far.prepare(past, self.near.window(), t, (s.nh, s.nkv));
        }
        let key = (t, sm.limited(), long);
        if !self.cmds.contains_key(&key) {
            self.cmds.insert(key, self.record(key, None)?);
        }
        self.gpu.run(&self.cmds[&key])?;
        Ok(self.answers.read(t))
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
        if n >= self.text.len() {
            return Ok(());
        }
        self.text.truncate(n);
        if self.near.window() == 0 || self.near.truncate(n) {
            self.far.truncate(n);
            return Ok(());
        }
        // too far back for the layers with a window: read the start again
        self.far.truncate(0);
        let start = std::mem::take(&mut self.text);
        self.feed(&start, Sampling::default()).map(|_| ())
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
        self.record((t, false, self.is_long()), Some(stamps))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// attn.comp has registers for heads of 512 values.
    #[test]
    fn heads_wider_than_the_shader_are_refused() {
        let shape = |hd: usize| Shape { layers: 2, d: 1024, nh: 4, nkv: 4, hd, ffn: 2048, vocab: 0, eps: 1e-6, theta: 1e4, gated: false, logit_scale: 1.0, logit_cap: 0.0 };
        assert!([64, 128, 512].into_iter().all(|hd| shape(hd).check().is_ok()));
        assert!([0, 48, 544, 1024].into_iter().all(|hd| shape(hd).check().is_err()));
    }
}
