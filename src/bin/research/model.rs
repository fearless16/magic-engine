//! Self-contained Qwen3 reference model for research experiments.
//!
//! Weights are held as f32 (dequantized from Q8_0), and the raw Q8_0 int8
//! payload is kept alongside so experiments can re-quantize (bit-plane
//! slicing etc.).  Every matmul input passes through a `Probe`, which lets
//! experiments observe or rewrite activations without touching the forward
//! pass itself.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

use rayon::prelude::*;

use crate::loader::gguf::{GgufFileIndex, GgufTensorInfo, scan_gguf};

const GGML_F32: u32 = 0;
const GGML_F16: u32 = 1;
const GGML_Q8_0: u32 = 8;
pub const Q8_BLOCK: usize = 32;

// ---------------------------------------------------------------------------
// Basic dense matrix
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Mat {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self { rows, cols, data: vec![0.0; rows * cols] }
    }

    pub fn row(&self, r: usize) -> &[f32] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    pub fn row_mut(&mut self, r: usize) -> &mut [f32] {
        &mut self.data[r * self.cols..(r + 1) * self.cols]
    }

    pub fn select_rows(&self, rows: &[usize]) -> Mat {
        let mut out = Mat::zeros(rows.len(), self.cols);
        for (i, &r) in rows.iter().enumerate() {
            out.row_mut(i).copy_from_slice(self.row(r));
        }
        out
    }
}

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0_f32; 16];
    let ca = a.chunks_exact(16);
    let cb = b.chunks_exact(16);
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..16 {
            acc[i] = x[i].mul_add(y[i], acc[i]);
        }
    }
    let mut sum: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        sum += x * y;
    }
    sum
}

/// y[t, o] = sum_i x[t, i] * w[o, i]   (w is row-major [out, in]).
pub fn matmul(x: &Mat, w: &[f32], out_dim: usize) -> Mat {
    let t = x.rows;
    let k = x.cols;
    assert_eq!(w.len(), out_dim * k, "matmul shape mismatch");
    const RB: usize = 16;
    const TB: usize = 64;
    let mut yt = vec![0.0_f32; out_dim * t];
    yt.par_chunks_mut(RB * t).enumerate().for_each(|(ci, chunk)| {
        let r0 = ci * RB;
        let nr = chunk.len() / t;
        for t0 in (0..t).step_by(TB) {
            let t1 = (t0 + TB).min(t);
            for r in 0..nr {
                let wr = &w[(r0 + r) * k..(r0 + r + 1) * k];
                for tt in t0..t1 {
                    chunk[r * t + tt] = dot(wr, &x.data[tt * k..(tt + 1) * k]);
                }
            }
        }
    });
    let mut y = Mat::zeros(t, out_dim);
    y.data.par_chunks_mut(out_dim).enumerate().for_each(|(tt, row)| {
        for (o, v) in row.iter_mut().enumerate() {
            *v = yt[o * t + tt];
        }
    });
    y
}

pub fn rmsnorm_rows(x: &Mat, w: &[f32], eps: f32) -> Mat {
    let mut out = x.clone();
    out.data.par_chunks_mut(x.cols).for_each(|row| rmsnorm_inplace(row, w, eps));
    out
}

pub fn rmsnorm_inplace(row: &mut [f32], w: &[f32], eps: f32) {
    let ms = row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    for (v, g) in row.iter_mut().zip(w) {
        *v *= inv * g;
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn log_softmax(row: &[f32]) -> Vec<f32> {
    let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let lse = row.iter().map(|v| ((v - m) as f64).exp()).sum::<f64>().ln() as f32 + m;
    row.iter().map(|v| v - lse).collect()
}

pub fn argmax(row: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best
}

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct Q8Raw {
    pub qs: Vec<i8>,
    /// One scale per 32-element block, row-major.
    pub scales: Vec<f32>,
}

#[derive(Clone)]
pub struct Linear {
    pub name: String,
    pub out: usize,
    pub inp: usize,
    pub w: Vec<f32>,
    pub q8: Option<Q8Raw>,
}

impl Linear {
    pub fn apply(&self, x: &Mat) -> Mat {
        assert_eq!(x.cols, self.inp, "{}: input width", self.name);
        matmul(x, &self.w, self.out)
    }

    pub fn bytes_q8(&self) -> usize {
        self.out * self.inp / Q8_BLOCK * 34
    }
}

#[derive(Clone)]
pub struct Layer {
    pub attn_norm: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub wq: Linear,
    pub wk: Linear,
    pub wv: Linear,
    pub wo: Linear,
    pub wg: Linear,
    pub wu: Linear,
    pub wd: Linear,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub n_layer: usize,
    pub d: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub vocab: usize,
    pub eps: f32,
    pub theta: f32,
}

#[derive(Clone)]
pub struct Model {
    pub cfg: Config,
    pub embd: Linear,
    pub out_norm: Vec<f32>,
    pub layers: Vec<Layer>,
}

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as f32;
    if exp == 0 {
        sign * mant * 2f32.powi(-24)
    } else if exp == 31 {
        if mant == 0.0 { sign * f32::INFINITY } else { f32::NAN }
    } else {
        sign * (1.0 + mant / 1024.0) * 2f32.powi(exp - 15)
    }
}

pub fn read_bytes(path: &Path, info: &GgufTensorInfo, len: usize) -> io::Result<Vec<u8>> {
    let mut f = File::open(path)?;
    f.seek(SeekFrom::Start(info.data_offset))?;
    let mut buf = vec![0_u8; len];
    f.read_exact(&mut buf)?;
    Ok(buf)
}

pub fn load_vec(path: &Path, idx: &GgufFileIndex, name: &str) -> io::Result<Vec<f32>> {
    let info = idx.tensor(name).ok_or_else(|| invalid(format!("missing {name}")))?;
    let n: usize = info.dimensions.iter().product::<u64>() as usize;
    match info.ggml_type {
        GGML_F32 => {
            let b = read_bytes(path, info, n * 4)?;
            Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        }
        GGML_F16 => {
            let b = read_bytes(path, info, n * 2)?;
            Ok(b.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect())
        }
        t => Err(invalid(format!("{name}: unsupported vector type {t}"))),
    }
}

fn load_linear(path: &Path, idx: &GgufFileIndex, name: &str) -> io::Result<Linear> {
    let info = idx.tensor(name).ok_or_else(|| invalid(format!("missing {name}")))?;
    if info.dimensions.len() != 2 {
        return Err(invalid(format!("{name}: expected 2-D tensor")));
    }
    // GGML order is [in, out]; rows of `out` are contiguous.
    let inp = info.dimensions[0] as usize;
    let out = info.dimensions[1] as usize;
    let n = inp * out;
    match info.ggml_type {
        GGML_Q8_0 => {
            let nb = n / Q8_BLOCK;
            let b = read_bytes(path, info, nb * 34)?;
            let mut qs = vec![0_i8; n];
            let mut scales = vec![0_f32; nb];
            let mut w = vec![0_f32; n];
            for (bi, blk) in b.chunks_exact(34).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                scales[bi] = d;
                for j in 0..Q8_BLOCK {
                    let q = blk[2 + j] as i8;
                    qs[bi * Q8_BLOCK + j] = q;
                    w[bi * Q8_BLOCK + j] = d * q as f32;
                }
            }
            Ok(Linear { name: name.to_string(), out, inp, w, q8: Some(Q8Raw { qs, scales }) })
        }
        GGML_F32 | GGML_F16 => {
            let w = load_vec(path, idx, name)?;
            Ok(Linear { name: name.to_string(), out, inp, w, q8: None })
        }
        t => Err(invalid(format!("{name}: unsupported matrix type {t}"))),
    }
}

impl Model {
    pub fn load(path: &Path) -> io::Result<(Self, GgufFileIndex)> {
        let idx = scan_gguf(path)?;
        let arch = idx.architecture().unwrap_or("?").to_string();
        if arch != "qwen3" {
            return Err(invalid(format!("research model supports qwen3 only, got {arch}")));
        }
        let u = |k: &str| -> io::Result<usize> {
            idx.metadata(&format!("qwen3.{k}"))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .ok_or_else(|| invalid(format!("missing qwen3.{k}")))
        };
        let f = |k: &str| -> io::Result<f32> {
            idx.metadata(&format!("qwen3.{k}"))
                .and_then(|v| v.as_f32())
                .ok_or_else(|| invalid(format!("missing qwen3.{k}")))
        };
        let n_layer = u("block_count")?;
        let embd = load_linear(path, &idx, "token_embd.weight")?;
        let cfg = Config {
            n_layer,
            d: u("embedding_length")?,
            n_head: u("attention.head_count")?,
            n_kv: u("attention.head_count_kv")?,
            head_dim: u("attention.key_length")?,
            ffn: u("feed_forward_length")?,
            vocab: embd.out,
            eps: f("attention.layer_norm_rms_epsilon")?,
            theta: f("rope.freq_base")?,
        };
        let layers = (0..n_layer)
            .into_par_iter()
            .map(|l| -> io::Result<Layer> {
                let p = |s: &str| format!("blk.{l}.{s}.weight");
                Ok(Layer {
                    attn_norm: load_vec(path, &idx, &p("attn_norm"))?,
                    q_norm: load_vec(path, &idx, &p("attn_q_norm"))?,
                    k_norm: load_vec(path, &idx, &p("attn_k_norm"))?,
                    ffn_norm: load_vec(path, &idx, &p("ffn_norm"))?,
                    wq: load_linear(path, &idx, &p("attn_q"))?,
                    wk: load_linear(path, &idx, &p("attn_k"))?,
                    wv: load_linear(path, &idx, &p("attn_v"))?,
                    wo: load_linear(path, &idx, &p("attn_output"))?,
                    wg: load_linear(path, &idx, &p("ffn_gate"))?,
                    wu: load_linear(path, &idx, &p("ffn_up"))?,
                    wd: load_linear(path, &idx, &p("ffn_down"))?,
                })
            })
            .collect::<io::Result<Vec<_>>>()?;
        let out_norm = load_vec(path, &idx, "output_norm.weight")?;
        if idx.tensor("output.weight").is_some() {
            return Err(invalid("untied output.weight not supported in research model yet"));
        }
        Ok((Self { cfg, embd, out_norm, layers }, idx))
    }

    pub fn linears_mut(&mut self) -> Vec<&mut Linear> {
        let mut v: Vec<&mut Linear> = vec![&mut self.embd];
        for l in &mut self.layers {
            v.extend([&mut l.wq, &mut l.wk, &mut l.wv, &mut l.wo, &mut l.wg, &mut l.wu, &mut l.wd]);
        }
        v
    }

    pub fn total_q8_bytes(&self) -> usize {
        let mut b = self.embd.bytes_q8();
        for l in &self.layers {
            for lin in [&l.wq, &l.wk, &l.wv, &l.wo, &l.wg, &l.wu, &l.wd] {
                b += lin.bytes_q8();
            }
        }
        b
    }
}

// ---------------------------------------------------------------------------
// Probe hooks
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Site {
    /// Input to q/k/v projections (after attn RMSNorm).
    AttnIn,
    /// Input to output projection (concatenated head outputs).
    AttnOut,
    /// Input to gate/up projections (after ffn RMSNorm).
    FfnIn,
    /// Input to down projection (silu(gate) * up).
    FfnDown,
    /// Input to LM head (after final norm). `layer == n_layer`.
    Head,
}

pub const LAYER_SITES: [Site; 4] = [Site::AttnIn, Site::AttnOut, Site::FfnIn, Site::FfnDown];

impl Site {
    pub fn name(self) -> &'static str {
        match self {
            Site::AttnIn => "attn_in",
            Site::AttnOut => "attn_out",
            Site::FfnIn => "ffn_in",
            Site::FfnDown => "ffn_down",
            Site::Head => "head",
        }
    }

    pub fn index(self) -> usize {
        match self {
            Site::AttnIn => 0,
            Site::AttnOut => 1,
            Site::FfnIn => 2,
            Site::FfnDown => 3,
            Site::Head => 4,
        }
    }

    pub fn width(self, cfg: &Config) -> usize {
        match self {
            Site::AttnIn | Site::FfnIn | Site::Head => cfg.d,
            Site::AttnOut => cfg.n_head * cfg.head_dim,
            Site::FfnDown => cfg.ffn,
        }
    }
}

pub trait Probe {
    /// Called with every matmul input; may rewrite it in place.
    fn on_input(&mut self, _layer: usize, _site: Site, _x: &mut Mat) {}
    /// Gate pre-activations (before silu).
    fn on_gate(&mut self, _layer: usize, _g: &Mat) {}
    /// Residual stream entering `layer` (layer == n_layer means after the last block).
    fn on_residual(&mut self, _layer: usize, _x: &Mat) {}
}

pub struct NoProbe;
impl Probe for NoProbe {}

// ---------------------------------------------------------------------------
// KV cache and row metadata
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct KvCache {
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    pub len: usize,
    kv_dim: usize,
}

impl KvCache {
    pub fn new(cfg: &Config) -> Self {
        Self {
            k: vec![Vec::new(); cfg.n_layer],
            v: vec![Vec::new(); cfg.n_layer],
            len: 0,
            kv_dim: cfg.n_kv * cfg.head_dim,
        }
    }

    pub fn truncate(&mut self, len: usize) {
        for l in 0..self.k.len() {
            self.k[l].truncate(len * self.kv_dim);
            self.v[l].truncate(len * self.kv_dim);
        }
        self.len = len;
    }
}

/// Per-row metadata for a block of rows pushed through the layers.
#[derive(Clone, Copy, Debug)]
pub struct RowMeta {
    /// RoPE position.
    pub pos: usize,
    /// Rows attend to block rows with the same `seq` and lower index.
    pub seq: u32,
    /// Number of cached positions (0..past_len) this row may attend to.
    pub past_len: usize,
}

pub enum Kv<'a> {
    None,
    ReadOnly(&'a KvCache),
    Append(&'a mut KvCache),
}

impl Kv<'_> {
    fn cache(&self) -> Option<&KvCache> {
        match self {
            Kv::None => None,
            Kv::ReadOnly(c) => Some(c),
            Kv::Append(c) => Some(c),
        }
    }
}

fn rope_inplace(v: &mut [f32], pos: usize, head_dim: usize, theta: f32) {
    let half = head_dim / 2;
    for i in 0..half {
        let freq = theta.powf(-(2.0 * i as f32) / head_dim as f32);
        let ang = pos as f32 * freq;
        let (s, c) = ang.sin_cos();
        let a = v[i];
        let b = v[i + half];
        v[i] = a * c - b * s;
        v[i + half] = a * s + b * c;
    }
}

// ---------------------------------------------------------------------------
// Forward pass
// ---------------------------------------------------------------------------

impl Model {
    pub fn embed(&self, tokens: &[usize]) -> Mat {
        let d = self.cfg.d;
        let mut x = Mat::zeros(tokens.len(), d);
        for (i, &t) in tokens.iter().enumerate() {
            x.row_mut(i).copy_from_slice(&self.embd.w[t * d..(t + 1) * d]);
        }
        x
    }

    /// Push rows through layers `l0..l1`.
    pub fn run_layers(
        &self,
        mut x: Mat,
        l0: usize,
        l1: usize,
        meta: &[RowMeta],
        mut kv: Kv<'_>,
        probe: &mut dyn Probe,
    ) -> Mat {
        let cfg = &self.cfg;
        let (hd, nh, nkv) = (cfg.head_dim, cfg.n_head, cfg.n_kv);
        let kvd = nkv * hd;
        let group = nh / nkv;
        let scale = 1.0 / (hd as f32).sqrt();
        assert_eq!(meta.len(), x.rows);

        for l in l0..l1 {
            let lay = &self.layers[l];
            probe.on_residual(l, &x);

            // ---- attention ----
            let mut h = rmsnorm_rows(&x, &lay.attn_norm, cfg.eps);
            probe.on_input(l, Site::AttnIn, &mut h);
            let mut q = lay.wq.apply(&h);
            let mut k = lay.wk.apply(&h);
            let v = lay.wv.apply(&h);
            q.data.par_chunks_mut(nh * hd).zip(meta.par_iter()).for_each(|(row, m)| {
                for hh in 0..nh {
                    let s = &mut row[hh * hd..(hh + 1) * hd];
                    rmsnorm_inplace(s, &lay.q_norm, cfg.eps);
                    rope_inplace(s, m.pos, hd, cfg.theta);
                }
            });
            k.data.par_chunks_mut(kvd).zip(meta.par_iter()).for_each(|(row, m)| {
                for hh in 0..nkv {
                    let s = &mut row[hh * hd..(hh + 1) * hd];
                    rmsnorm_inplace(s, &lay.k_norm, cfg.eps);
                    rope_inplace(s, m.pos, hd, cfg.theta);
                }
            });

            let (pk, pv): (&[f32], &[f32]) = match kv.cache() {
                Some(c) => (&c.k[l], &c.v[l]),
                None => (&[], &[]),
            };
            let mut att = Mat::zeros(x.rows, nh * hd);
            att.data.par_chunks_mut(nh * hd).enumerate().for_each(|(t, out)| {
                let m = meta[t];
                let block: Vec<usize> =
                    (0..=t).filter(|&j| meta[j].seq == m.seq).collect();
                let n_keys = m.past_len + block.len();
                let mut sc = vec![0.0_f32; n_keys];
                for hh in 0..nh {
                    let kh = hh / group;
                    let qh = &q.data[t * nh * hd + hh * hd..t * nh * hd + (hh + 1) * hd];
                    for j in 0..m.past_len {
                        sc[j] = dot(qh, &pk[j * kvd + kh * hd..j * kvd + (kh + 1) * hd]) * scale;
                    }
                    for (bi, &j) in block.iter().enumerate() {
                        sc[m.past_len + bi] =
                            dot(qh, &k.data[j * kvd + kh * hd..j * kvd + (kh + 1) * hd]) * scale;
                    }
                    let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0;
                    for s in sc.iter_mut() {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    let o = &mut out[hh * hd..(hh + 1) * hd];
                    for j in 0..m.past_len {
                        let p = sc[j] / sum;
                        let vr = &pv[j * kvd + kh * hd..j * kvd + (kh + 1) * hd];
                        for (a, b) in o.iter_mut().zip(vr) {
                            *a += p * b;
                        }
                    }
                    for (bi, &j) in block.iter().enumerate() {
                        let p = sc[m.past_len + bi] / sum;
                        let vr = &v.data[j * kvd + kh * hd..j * kvd + (kh + 1) * hd];
                        for (a, b) in o.iter_mut().zip(vr) {
                            *a += p * b;
                        }
                    }
                }
            });
            if let Kv::Append(c) = &mut kv {
                c.k[l].extend_from_slice(&k.data);
                c.v[l].extend_from_slice(&v.data);
            }
            probe.on_input(l, Site::AttnOut, &mut att);
            let o = lay.wo.apply(&att);
            for (a, b) in x.data.iter_mut().zip(&o.data) {
                *a += b;
            }

            // ---- feed-forward ----
            let mut h = rmsnorm_rows(&x, &lay.ffn_norm, cfg.eps);
            probe.on_input(l, Site::FfnIn, &mut h);
            let g = lay.wg.apply(&h);
            probe.on_gate(l, &g);
            let u = lay.wu.apply(&h);
            let mut a = Mat::zeros(x.rows, cfg.ffn);
            a.data.par_iter_mut().zip(g.data.par_iter().zip(u.data.par_iter())).for_each(
                |(o, (gv, uv))| *o = silu(*gv) * uv,
            );
            probe.on_input(l, Site::FfnDown, &mut a);
            let dn = lay.wd.apply(&a);
            for (a, b) in x.data.iter_mut().zip(&dn.data) {
                *a += b;
            }
        }
        if let Kv::Append(c) = &mut kv {
            c.len += x.rows;
        }
        if l1 == self.cfg.n_layer {
            probe.on_residual(l1, &x);
        }
        x
    }

    /// Final norm + LM head.
    pub fn head(&self, x: &Mat, probe: &mut dyn Probe) -> Mat {
        let mut h = rmsnorm_rows(x, &self.out_norm, self.cfg.eps);
        probe.on_input(self.cfg.n_layer, Site::Head, &mut h);
        self.embd.apply(&h)
    }

    /// Standard causal forward of `tokens`, appending to `cache`. Returns logits.
    pub fn forward(&self, tokens: &[usize], cache: &mut KvCache, probe: &mut dyn Probe) -> Mat {
        let p0 = cache.len;
        let meta: Vec<RowMeta> = (0..tokens.len())
            .map(|i| RowMeta { pos: p0 + i, seq: 0, past_len: p0 })
            .collect();
        let x = self.embed(tokens);
        let x = self.run_layers(x, 0, self.cfg.n_layer, &meta, Kv::Append(cache), probe);
        self.head(&x, probe)
    }

    /// Greedy generation (decode loop with KV cache).
    pub fn generate(&self, prompt: &[usize], n: usize, stop: &[usize]) -> Vec<usize> {
        let mut cache = KvCache::new(&self.cfg);
        let logits = self.forward(prompt, &mut cache, &mut NoProbe);
        let mut next = argmax(logits.row(logits.rows - 1));
        let mut out = Vec::new();
        for _ in 0..n {
            out.push(next);
            if stop.contains(&next) {
                break;
            }
            let logits = self.forward(&[next], &mut cache, &mut NoProbe);
            next = argmax(logits.row(0));
        }
        out
    }

    /// One decode step for many independent sequences at once: row i is the
    /// next token of the sequence owning `caches[i]`.  Every weight matrix is
    /// read once for all rows (the amortization the decode loop lacks).
    pub fn decode_multi(&self, tokens: &[usize], caches: &mut [KvCache]) -> Mat {
        let cfg = &self.cfg;
        let (hd, nh, nkv) = (cfg.head_dim, cfg.n_head, cfg.n_kv);
        let kvd = nkv * hd;
        let group = nh / nkv;
        let scale = 1.0 / (hd as f32).sqrt();
        assert_eq!(tokens.len(), caches.len());
        let mut x = self.embed(tokens);
        for l in 0..cfg.n_layer {
            let lay = &self.layers[l];
            let h = rmsnorm_rows(&x, &lay.attn_norm, cfg.eps);
            let mut q = lay.wq.apply(&h);
            let mut k = lay.wk.apply(&h);
            let v = lay.wv.apply(&h);
            let pos: Vec<usize> = caches.iter().map(|c| c.len).collect();
            q.data.par_chunks_mut(nh * hd).zip(pos.par_iter()).for_each(|(row, &p)| {
                for hh in 0..nh {
                    let s = &mut row[hh * hd..(hh + 1) * hd];
                    rmsnorm_inplace(s, &lay.q_norm, cfg.eps);
                    rope_inplace(s, p, hd, cfg.theta);
                }
            });
            k.data.par_chunks_mut(kvd).zip(pos.par_iter()).for_each(|(row, &p)| {
                for hh in 0..nkv {
                    let s = &mut row[hh * hd..(hh + 1) * hd];
                    rmsnorm_inplace(s, &lay.k_norm, cfg.eps);
                    rope_inplace(s, p, hd, cfg.theta);
                }
            });
            // Append this step's k/v first, so each row attends to past + itself.
            for (i, c) in caches.iter_mut().enumerate() {
                c.k[l].extend_from_slice(&k.data[i * kvd..(i + 1) * kvd]);
                c.v[l].extend_from_slice(&v.data[i * kvd..(i + 1) * kvd]);
            }
            let cs: &[KvCache] = caches;
            let mut att = Mat::zeros(x.rows, nh * hd);
            att.data.par_chunks_mut(nh * hd).enumerate().for_each(|(t, out)| {
                let (pk, pv) = (&cs[t].k[l], &cs[t].v[l]);
                let n = pk.len() / kvd;
                let mut sc = vec![0.0_f32; n];
                for hh in 0..nh {
                    let kh = hh / group;
                    let qh = &q.data[t * nh * hd + hh * hd..t * nh * hd + (hh + 1) * hd];
                    for j in 0..n {
                        sc[j] = dot(qh, &pk[j * kvd + kh * hd..j * kvd + (kh + 1) * hd]) * scale;
                    }
                    let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0;
                    for s in sc.iter_mut() {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    let o = &mut out[hh * hd..(hh + 1) * hd];
                    for j in 0..n {
                        let p = sc[j] / sum;
                        let vr = &pv[j * kvd + kh * hd..j * kvd + (kh + 1) * hd];
                        for (a, b) in o.iter_mut().zip(vr) {
                            *a += p * b;
                        }
                    }
                }
            });
            let o = lay.wo.apply(&att);
            for (a, b) in x.data.iter_mut().zip(&o.data) {
                *a += b;
            }
            let h = rmsnorm_rows(&x, &lay.ffn_norm, cfg.eps);
            let g = lay.wg.apply(&h);
            let u = lay.wu.apply(&h);
            let mut a = Mat::zeros(x.rows, cfg.ffn);
            a.data.par_iter_mut().zip(g.data.par_iter().zip(u.data.par_iter())).for_each(
                |(o, (gv, uv))| *o = silu(*gv) * uv,
            );
            let dn = lay.wd.apply(&a);
            for (a, b) in x.data.iter_mut().zip(&dn.data) {
                *a += b;
            }
        }
        for c in caches.iter_mut() {
            c.len += 1;
        }
        self.head(&x, &mut NoProbe)
    }
}
