//! E8: the master equation in wall-clock, on a real CPU engine.
//!
//!   tok/s = E * BW / B          (speedup = E(K) * t(1) / t(K+1))
//!
//! A from-scratch Q8_0 decode engine for Qwen3 (int8 weights, int8
//! activations, AVX-512 VNNI), whose forward pass takes a *tree* of rows:
//! every weight row is read from DRAM once and multiplied against all rows
//! of the tree while it sits in L1.  Row i attends to the KV cache plus its
//! own ancestors in the tree, in position order, so every row computes the
//! exact same numbers it would compute in plain one-token decode: the output
//! is bit-identical to greedy decoding (checked at run time).
//!
//! The drafter is the hash-bucket memory of E7 (self-generated corpus plus
//! the live context).  Reported: plain decode tok/s vs tree decode tok/s on
//! held-out and out-of-distribution prompts, E, and the time split.

use std::arch::x86_64::*;
use std::io;
use std::path::Path;
use std::time::Instant;

use rayon::prelude::*;

use crate::spin_pool::pool;
use crate::e7_amortize::{Memory, Seq, Src, build_tree, parse_seqs, prompts};
use crate::e10_hybrid::{RidgeDraft, build_tree_hybrid};
use crate::loader::gguf::{GgufFileIndex, scan_gguf};
use crate::model::{f16_to_f32, load_vec, read_bytes};
use crate::tokenizer::{Gpt2BpeTokenizer, render_qwen_chat_prompt};

const GGML_Q8_0: u32 = 8;
const MAX_POS: usize = 4096;
const NONE: usize = usize::MAX;

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
pub static PROF: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
pub const PROF_NAMES: [&str; 8] = ["setup", "norm+quant", "matmul", "qk-norm+rope", "attention", "resid+silu", "head+argmax", "-"];
#[inline]
fn lap(i: usize, t: &mut Instant) {
    let n = Instant::now();
    PROF[i].fetch_add((n - *t).as_nanos() as u64, Relaxed);
    *t = n;
}

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

// ---------------------------------------------------------------------------
// int8 weights / activations
// ---------------------------------------------------------------------------

/// Q8_0 matrix, row-major [rows, cols]; weights stored as u8 = q + 128 so the
/// VNNI u8 x i8 dot needs no sign juggling (the +128 is removed exactly with
/// a per-token correction term).
pub struct QMat {
    pub rows: usize,
    pub cols: usize,
    pub nb: usize,
    pub qs: Vec<u8>,
    pub d: Vec<u16>,
    /// row-interleaved copy (E14 format), the only layout the matmul reads:
    /// group g = rows 16g..16g+16, per block 8 chunks x 16 lanes x 4 bytes
    pub il: Vec<u8>,
    /// f16 scales, [group, block, lane]
    pub ils: Vec<u16>,
}

impl QMat {
    pub(crate) fn load(path: &Path, idx: &GgufFileIndex, name: &str) -> io::Result<Self> {
        let info = idx.tensor(name).ok_or_else(|| invalid(format!("missing {name}")))?;
        if info.ggml_type != GGML_Q8_0 || info.dimensions.len() != 2 {
            return Err(invalid(format!("{name}: need 2-D Q8_0")));
        }
        let cols = info.dimensions[0] as usize;
        let rows = info.dimensions[1] as usize;
        let nb = cols / 32;
        if cols % 256 != 0 {
            return Err(invalid(format!("{name}: cols {cols} not a multiple of 256")));
        }
        let raw = read_bytes(path, info, rows * nb * 34)?;
        let mut qs = vec![0u8; rows * cols];
        let mut d = vec![0u16; rows * nb];
        qs.par_chunks_mut(32).zip(d.par_iter_mut()).zip(raw.par_chunks(34)).for_each(|((q, dd), b)| {
            *dd = u16::from_le_bytes([b[0], b[1]]);
            for j in 0..32 {
                q[j] = (b[2 + j] as i8 as i16 + 128) as u8;
            }
        });
        Ok(QMat { rows, cols, nb, qs, d, il: Vec::new(), ils: Vec::new() })
    }

    pub(crate) fn concat(parts: Vec<QMat>) -> QMat {
        let cols = parts[0].cols;
        let mut out = QMat { rows: 0, cols, nb: cols / 32, qs: Vec::new(), d: Vec::new(), il: Vec::new(), ils: Vec::new() };
        for p in parts {
            assert_eq!(p.cols, cols);
            out.rows += p.rows;
            out.qs.extend_from_slice(&p.qs);
            out.d.extend_from_slice(&p.d);
        }
        out
    }

    pub(crate) fn row_f32(&self, r: usize, out: &mut [f32]) {
        for b in 0..self.nb {
            let s = f16_to_f32(self.d[r * self.nb + b]);
            for j in 0..32 {
                out[b * 32 + j] = s * (self.qs[r * self.cols + b * 32 + j] as i16 - 128) as f32;
            }
        }
    }

    /// bytes one matmul streams (interleaved copy + its scales)
    pub fn bytes(&self) -> usize {
        self.il.len() + self.ils.len() * 2
    }

    /// Free the row-major copy once interleaved (only the embedding keeps
    /// it, for row lookups).
    pub(crate) fn drop_rows(&mut self) {
        self.qs = Vec::new();
        self.d = Vec::new();
    }

    /// Build the row-interleaved copy (same bytes per pass, different order).
    pub(crate) fn interleave(&mut self) {
        let (nb, cols, rows) = (self.nb, self.cols, self.rows);
        let ng = rows.div_ceil(16);
        let mut il = vec![128u8; ng * nb * 512];
        let mut ils = vec![0u16; ng * nb * 16];
        let (qs, d) = (&self.qs, &self.d);
        il.par_chunks_mut(nb * 512).zip(ils.par_chunks_mut(nb * 16)).enumerate().for_each(|(g, (qg, sg))| {
            for lane in 0..16 {
                let r = g * 16 + lane;
                if r >= rows {
                    continue;
                }
                for b in 0..nb {
                    sg[b * 16 + lane] = d[r * nb + b];
                    for k in 0..8 {
                        let src = r * cols + b * 32 + k * 4;
                        let dst = (b * 8 + k) * 64 + lane * 4;
                        qg[dst..dst + 4].copy_from_slice(&qs[src..src + 4]);
                    }
                }
            }
        });
        self.il = il;
        self.ils = ils;
    }
}

/// int8 activations for `t` rows: per 32-block scale, plus the exact
/// correction for the +128 weight offset.
#[derive(Default)]
pub struct QAct {
    t: usize,
    cols: usize,
    nb: usize,
    q: Vec<i8>,
    /// block scale, one per block
    xs: Vec<f32>,
    /// -128 * sum(q) per block, int32: cancels the +128 weight offset exactly
    ci: Vec<i32>,
}

impl QAct {
    /// Per-block activation scales of row `i` (one f32 per 32 columns).
    pub(crate) fn block_scales(&self, i: usize) -> &[f32] {
        &self.xs[i * self.nb..(i + 1) * self.nb]
    }

    /// Quantize `t` rows of `x` (optionally RMS-normalized with gain `norm`
    /// first).  Every row goes through the same code path, so a row's int8
    /// image does not depend on how many rows share the pass.
    pub(crate) fn quantize(&mut self, x: &[f32], t: usize, cols: usize, norm: Option<(&[f32], f32)>) {
        let nb = cols / 32;
        self.t = t;
        self.cols = cols;
        self.nb = nb;
        self.q.resize(t * cols, 0);
        self.xs.resize(t * nb, 0.0);
        self.ci.resize(t * nb, 0);
        let (qp, sp, ip) = (SendPtr(self.q.as_mut_ptr()), SendPtr(self.xs.as_mut_ptr()), SendPtr(self.ci.as_mut_ptr()));
        let row = |i: usize| unsafe {
            let (qp, sp, ip) = (qp, sp, ip);
            quant_row(
                &x[i * cols..(i + 1) * cols],
                norm,
                std::slice::from_raw_parts_mut(qp.0.add(i * cols), cols),
                std::slice::from_raw_parts_mut(sp.0.add(i * nb), nb),
                std::slice::from_raw_parts_mut(ip.0.add(i * nb), nb),
            )
        };
        if t >= 4 {
            pool().par_for(t, 1, |r| r.for_each(row));
        } else {
            (0..t).for_each(row);
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct SendPtr<T>(pub(crate) *mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn quant_row(x: &[f32], norm: Option<(&[f32], f32)>, q: &mut [i8], xs: &mut [f32], ci: &mut [i32]) {
    unsafe {
        let cols = x.len();
        let nb = cols / 32;
        let xp = x.as_ptr();
        let (gp, inv) = match norm {
            Some((g, eps)) => {
                let mut acc = _mm512_setzero_ps();
                let mut i = 0;
                while i < cols {
                    let v = _mm512_loadu_ps(xp.add(i));
                    acc = _mm512_fmadd_ps(v, v, acc);
                    i += 16;
                }
                let ms = _mm512_reduce_add_ps(acc) / cols as f32;
                (g.as_ptr(), 1.0 / (ms + eps).sqrt())
            }
            None => (std::ptr::null(), 1.0),
        };
        let vinv = _mm512_set1_ps(inv);
        for b in 0..nb {
            let mut v0 = _mm512_loadu_ps(xp.add(b * 32));
            let mut v1 = _mm512_loadu_ps(xp.add(b * 32 + 16));
            if !gp.is_null() {
                v0 = _mm512_mul_ps(_mm512_mul_ps(v0, vinv), _mm512_loadu_ps(gp.add(b * 32)));
                v1 = _mm512_mul_ps(_mm512_mul_ps(v1, vinv), _mm512_loadu_ps(gp.add(b * 32 + 16)));
            }
            let amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1)));
            let d = amax / 127.0;
            let id = _mm512_set1_ps(if d > 0.0 { 1.0 / d } else { 0.0 });
            let i0 = _mm512_cvtps_epi32(_mm512_mul_ps(v0, id));
            let i1 = _mm512_cvtps_epi32(_mm512_mul_ps(v1, id));
            _mm_storeu_si128(q.as_mut_ptr().add(b * 32) as *mut __m128i, _mm512_cvtsepi32_epi8(i0));
            _mm_storeu_si128(q.as_mut_ptr().add(b * 32 + 16) as *mut __m128i, _mm512_cvtsepi32_epi8(i1));
            let s = _mm512_reduce_add_epi32(_mm512_add_epi32(i0, i1));
            xs[b] = d;
            ci[b] = -128 * s;
        }
    }
}

/// e^x for |x| < 88, ~1e-7 relative.
#[inline(always)]
unsafe fn exp512(x: __m512) -> __m512 {
    unsafe {
        let x = _mm512_max_ps(_mm512_min_ps(x, _mm512_set1_ps(88.0)), _mm512_set1_ps(-88.0));
        let t = _mm512_mul_ps(x, _mm512_set1_ps(std::f32::consts::LOG2_E));
        let n = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(t);
        let r = _mm512_mul_ps(_mm512_sub_ps(t, n), _mm512_set1_ps(std::f32::consts::LN_2));
        let mut p = _mm512_set1_ps(1.0 / 720.0);
        for c in [1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
            p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c));
        }
        _mm512_scalef_ps(p, n)
    }
}

/// out[j] = silu(g[j]) * u[j]
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn silu_mul(g: &[f32], u: &[f32], out: &mut [f32]) {
    unsafe {
        let one = _mm512_set1_ps(1.0);
        let mut j = 0;
        while j < g.len() {
            let gv = _mm512_loadu_ps(g.as_ptr().add(j));
            let e = exp512(_mm512_sub_ps(_mm512_setzero_ps(), gv));
            let s = _mm512_div_ps(gv, _mm512_add_ps(one, e));
            _mm512_storeu_ps(out.as_mut_ptr().add(j), _mm512_mul_ps(s, _mm512_loadu_ps(u.as_ptr().add(j))));
            j += 16;
        }
    }
}


/// Row-interleaved kernel (E14): 16 weight rows per zmm (one row per lane),
/// N activation rows broadcast 4 bytes at a time.  Per block: 8 VPDPBUSD per
/// token into an int32 accumulator seeded with -128*sum(x) (the +128 weight
/// offset cancels exactly in int32), then one convert + one scale FMA.
/// Per (row, token) the arithmetic never depends on N, the group or the tree
/// shape, so a row's result is the same in a 1-row and a 64-row pass.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,f16c,fma")]
unsafe fn igroup<const N: usize>(w: &QMat, g: usize, a: &QAct, t0: usize, out: &mut [[f32; 16]; 8]) {
    unsafe {
        let (nb, cols) = (w.nb, w.cols);
        let qb = w.il.as_ptr().add(g * nb * 512);
        let sb = w.ils.as_ptr().add(g * nb * 16);
        let xq: [*const i32; N] = std::array::from_fn(|j| a.q.as_ptr().add((t0 + j) * cols) as *const i32);
        let xs: [*const f32; N] = std::array::from_fn(|j| a.xs.as_ptr().add((t0 + j) * nb));
        let xc: [*const i32; N] = std::array::from_fn(|j| a.ci.as_ptr().add((t0 + j) * nb));
        let mut acc = [_mm512_setzero_ps(); N];
        for b in 0..nb {
            let wp = qb.add(b * 512);
            let ws = _mm512_cvtph_ps(_mm256_loadu_si256(sb.add(b * 16) as *const __m256i));
            let mut d = [_mm512_setzero_si512(); N];
            for j in 0..N {
                d[j] = _mm512_set1_epi32(*xc[j].add(b));
            }
            for k in 0..8 {
                let wv = _mm512_loadu_si512(wp.add(k * 64) as *const _);
                for j in 0..N {
                    d[j] = _mm512_dpbusd_epi32(d[j], wv, _mm512_set1_epi32(*xq[j].add(b * 8 + k)));
                }
            }
            for j in 0..N {
                let sc = _mm512_mul_ps(ws, _mm512_set1_ps(*xs[j].add(b)));
                acc[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d[j]), sc, acc[j]);
            }
        }
        for j in 0..N {
            _mm512_storeu_ps(out[j].as_mut_ptr(), acc[j]);
        }
    }
}

unsafe fn idispatch(n: usize, w: &QMat, g: usize, a: &QAct, t0: usize, out: &mut [[f32; 16]; 8]) {
    unsafe {
        match n {
            1 => igroup::<1>(w, g, a, t0, out),
            2 => igroup::<2>(w, g, a, t0, out),
            3 => igroup::<3>(w, g, a, t0, out),
            4 => igroup::<4>(w, g, a, t0, out),
            5 => igroup::<5>(w, g, a, t0, out),
            6 => igroup::<6>(w, g, a, t0, out),
            7 => igroup::<7>(w, g, a, t0, out),
            _ => igroup::<8>(w, g, a, t0, out),
        }
    }
}

/// Groups gr of an interleaved W against all t activation rows; calls
/// `put(t_index, r, value)`, rows in increasing order for each t_index.
#[inline(always)]
pub(crate) fn groups_dot(w: &QMat, a: &QAct, gr: std::ops::Range<usize>, mut put: impl FnMut(usize, usize, f32)) {
    let t = a.t;
    let mut out = [[0.0f32; 16]; 8];
    for g in gr {
        let r0 = g * 16;
        let nr = (w.rows - r0).min(16);
        let mut t0 = 0;
        while t0 < t {
            let n = (t - t0).min(8);
            unsafe { idispatch(n, w, g, a, t0, &mut out) };
            for (j, o) in out.iter().enumerate().take(n) {
                for (i, &v) in o.iter().enumerate().take(nr) {
                    put(t0 + j, r0 + i, v);
                }
            }
            t0 += n;
        }
    }
}

pub(crate) fn group_chunk(ng: usize) -> usize {
    (ng / (pool().threads() * 6)).clamp(1, 32)
}

/// y[t, r] = W[r, :] . x[t, :]   (y is [t, rows]); each weight byte is read once.
pub(crate) fn qmatmul(w: &QMat, a: &QAct, y: &mut Vec<f32>) {
    assert_eq!(w.cols, a.cols);
    assert!(!w.il.is_empty(), "QMat not interleaved");
    let t = a.t;
    let rows = w.rows;
    y.resize(t * rows, 0.0);
    let yp = SendPtr(y.as_mut_ptr());
    let ng = rows.div_ceil(16);
    pool().par_for(ng, group_chunk(ng), |gr| {
        let yp = yp;
        groups_dot(w, a, gr, |ti, r, v| unsafe { *yp.0.add(ti * rows + r) = v });
    });
}

/// argmax_r (W x_t) for every activation row t, without materializing the
/// logits.  Ties go to the lowest index (same as a sequential scan).
pub(crate) fn qmatmul_argmax(w: &QMat, a: &QAct) -> Vec<usize> {
    assert_eq!(w.cols, a.cols);
    assert!(!w.il.is_empty(), "QMat not interleaved");
    let t = a.t;
    let ng = w.rows.div_ceil(16);
    let ch = group_chunk(ng);
    let nch = ng.div_ceil(ch);
    let mut best = vec![(f32::NEG_INFINITY, usize::MAX); nch * t];
    let bp = SendPtr(best.as_mut_ptr());
    pool().par_for(ng, ch, |gr| {
        let bp = bp;
        let ci = gr.start / ch;
        let mut loc = vec![(f32::NEG_INFINITY, usize::MAX); t];
        groups_dot(w, a, gr, |ti, r, v| {
            if v > loc[ti].0 {
                loc[ti] = (v, r);
            }
        });
        for ti in 0..t {
            unsafe { *bp.0.add(ci * t + ti) = loc[ti] };
        }
    });
    (0..t)
        .map(|ti| {
            let mut b = (f32::NEG_INFINITY, 0usize);
            for ci in 0..nch {
                let c = best[ci * t + ti];
                if c.0 > b.0 {
                    b = c;
                }
            }
            b.1
        })
        .collect()
}

pub(crate) fn rmsnorm(x: &[f32], g: &[f32], eps: f32, out: &mut [f32]) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    for ((o, v), w) in out.iter_mut().zip(x).zip(g) {
        *o = v * inv * w;
    }
}

/// One query head against the cache rows 0..past and then its in-block
/// ancestors (position order).  Same code and summation order for every
/// row, whatever the tree around it.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,fma")]
pub(crate) unsafe fn attend(
    qh: &[f32],
    pk: &[f32],
    pv: &[f32],
    past: usize,
    bk: &[f32],
    bv: &[f32],
    anc: &[usize],
    kvd: usize,
    off: usize,
    scale: f32,
    sc: &mut Vec<f32>,
    o: &mut [f32],
) {
    unsafe {
        let hd = qh.len();
        let n = past + anc.len();
        sc.clear();
        sc.resize(n.div_ceil(16) * 16, f32::NEG_INFINITY);
        let dot = |kp: *const f32| -> f32 {
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut i = 0;
            while i < hd {
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(qh.as_ptr().add(i)), _mm512_loadu_ps(kp.add(i)), a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(qh.as_ptr().add(i + 16)), _mm512_loadu_ps(kp.add(i + 16)), a1);
                i += 32;
            }
            _mm512_reduce_add_ps(_mm512_add_ps(a0, a1))
        };
        for j in 0..past {
            sc[j] = dot(pk.as_ptr().add(j * kvd + off)) * scale;
        }
        for (bi, &j) in anc.iter().enumerate() {
            sc[past + bi] = dot(bk.as_ptr().add(j * kvd + off)) * scale;
        }
        let mut mxv = _mm512_set1_ps(f32::NEG_INFINITY);
        for c in sc.chunks_exact(16) {
            mxv = _mm512_max_ps(mxv, _mm512_loadu_ps(c.as_ptr()));
        }
        let mx = _mm512_set1_ps(_mm512_reduce_max_ps(mxv));
        let mut sv = _mm512_setzero_ps();
        for c in sc.chunks_exact_mut(16) {
            // padding is -inf: exp512 clamps to e^-88 so mask it to 0
            let x = _mm512_loadu_ps(c.as_ptr());
            let m = _mm512_cmp_ps_mask::<_CMP_NEQ_OQ>(x, _mm512_set1_ps(f32::NEG_INFINITY));
            let e = _mm512_maskz_mov_ps(m, exp512(_mm512_sub_ps(x, mx)));
            _mm512_storeu_ps(c.as_mut_ptr(), e);
            sv = _mm512_add_ps(sv, e);
        }
        let inv = 1.0 / _mm512_reduce_add_ps(sv);
        let mut acc = [_mm512_setzero_ps(); 8]; // hd <= 128
        let nv = hd / 16;
        let mut axpy = |p: f32, vp: *const f32| {
            let pv = _mm512_set1_ps(p);
            for (u, a) in acc.iter_mut().enumerate().take(nv) {
                *a = _mm512_fmadd_ps(pv, _mm512_loadu_ps(vp.add(u * 16)), *a);
            }
        };
        for j in 0..past {
            axpy(sc[j] * inv, pv.as_ptr().add(j * kvd + off));
        }
        for (bi, &j) in anc.iter().enumerate() {
            axpy(sc[past + bi] * inv, bv.as_ptr().add(j * kvd + off));
        }
        for (u, a) in acc.iter().enumerate().take(nv) {
            _mm512_storeu_ps(o.as_mut_ptr().add(u * 16), *a);
        }
    }
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

struct FLayer {
    attn_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    qkv: QMat,
    wo: QMat,
    gu: QMat,
    wd: QMat,
}

pub struct Engine {
    n_layer: usize,
    pub d: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    ffn: usize,
    pub vocab: usize,
    eps: f32,
    pub embd: QMat,
    out_norm: Vec<f32>,
    layers: Vec<FLayer>,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

pub struct Cache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    pub len: usize,
}

/// K/V of the rows of the last pass, per layer (committed selectively).
pub struct BlockKv {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl Drop for BlockKv {
    fn drop(&mut self) {
        let mut f = FREE.lock().unwrap();
        for b in self.k.drain(..).chain(self.v.drain(..)) {
            if f.len() < 512 {
                f.push(b);
            }
        }
    }
}

#[derive(Default)]
struct Scratch {
    qa: QAct,
    y: Vec<f32>,
    x: Vec<f32>,
    att: Vec<f32>,
    act: Vec<f32>,
    q: Vec<f32>,
}
static SCRATCH: std::sync::Mutex<Option<Scratch>> = std::sync::Mutex::new(None);
static FREE: std::sync::Mutex<Vec<Vec<f32>>> = std::sync::Mutex::new(Vec::new());

/// A recycled f32 buffer of length `len` (contents are overwritten by the caller).
fn take_buf(len: usize) -> Vec<f32> {
    let got = {
        let mut f = FREE.lock().unwrap();
        f.iter().position(|v| v.capacity() >= len).map(|i| f.swap_remove(i))
    };
    let mut v = got.unwrap_or_default();
    v.resize(len, 0.0);
    v
}

pub struct PassOut {
    pub argmax: Vec<usize>,
    pub kv: BlockKv,
    /// final RMS-normed hidden state per row (input of the tied LM head)
    pub hidden: Vec<f32>,
}

impl Engine {
    pub fn load(path: &Path) -> io::Result<(Self, GgufFileIndex)> {
        let idx = scan_gguf(path)?;
        let u = |k: &str| -> io::Result<usize> {
            idx.metadata(&format!("qwen3.{k}"))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .ok_or_else(|| invalid(format!("missing qwen3.{k}")))
        };
        let f = |k: &str| -> io::Result<f32> {
            idx.metadata(&format!("qwen3.{k}")).and_then(|v| v.as_f32()).ok_or_else(|| invalid(format!("missing qwen3.{k}")))
        };
        let n_layer = u("block_count")?;
        let mut embd = QMat::load(path, &idx, "token_embd.weight")?;
        embd.interleave();
        if idx.tensor("output.weight").is_some() {
            return Err(invalid("untied output.weight not supported"));
        }
        let layers = (0..n_layer)
            .into_par_iter()
            .map(|l| -> io::Result<FLayer> {
                let p = |s: &str| format!("blk.{l}.{s}.weight");
                let mut fl = FLayer {
                    attn_norm: load_vec(path, &idx, &p("attn_norm"))?,
                    q_norm: load_vec(path, &idx, &p("attn_q_norm"))?,
                    k_norm: load_vec(path, &idx, &p("attn_k_norm"))?,
                    ffn_norm: load_vec(path, &idx, &p("ffn_norm"))?,
                    qkv: QMat::concat(vec![
                        QMat::load(path, &idx, &p("attn_q"))?,
                        QMat::load(path, &idx, &p("attn_k"))?,
                        QMat::load(path, &idx, &p("attn_v"))?,
                    ]),
                    wo: QMat::load(path, &idx, &p("attn_output"))?,
                    gu: QMat::concat(vec![QMat::load(path, &idx, &p("ffn_gate"))?, QMat::load(path, &idx, &p("ffn_up"))?]),
                    wd: QMat::load(path, &idx, &p("ffn_down"))?,
                };
                for m in [&mut fl.qkv, &mut fl.wo, &mut fl.gu, &mut fl.wd] {
                    m.interleave();
                    m.drop_rows();
                }
                Ok(fl)
            })
            .collect::<io::Result<Vec<_>>>()?;
        let hd = u("attention.key_length")?;
        let theta = f("rope.freq_base")?;
        let half = hd / 2;
        let mut cos = vec![0.0; MAX_POS * half];
        let mut sin = vec![0.0; MAX_POS * half];
        for p in 0..MAX_POS {
            for i in 0..half {
                let freq = theta.powf(-(2.0 * i as f32) / hd as f32);
                let (s, c) = (p as f32 * freq).sin_cos();
                cos[p * half + i] = c;
                sin[p * half + i] = s;
            }
        }
        let e = Engine {
            n_layer,
            d: u("embedding_length")?,
            nh: u("attention.head_count")?,
            nkv: u("attention.head_count_kv")?,
            hd,
            ffn: u("feed_forward_length")?,
            vocab: embd.rows,
            eps: f("attention.layer_norm_rms_epsilon")?,
            embd,
            out_norm: load_vec(path, &idx, "output_norm.weight")?,
            layers,
            cos,
            sin,
        };
        Ok((e, idx))
    }

    pub fn bytes(&self) -> usize {
        self.embd.bytes()
            + self.layers.iter().map(|l| l.qkv.bytes() + l.wo.bytes() + l.gu.bytes() + l.wd.bytes()).sum::<usize>()
    }

    pub fn new_cache(&self) -> Cache {
        Cache { k: vec![Vec::new(); self.n_layer], v: vec![Vec::new(); self.n_layer], len: 0 }
    }

    fn rope(&self, s: &mut [f32], pos: usize) {
        let half = self.hd / 2;
        let (c, sn) = (&self.cos[pos * half..(pos + 1) * half], &self.sin[pos * half..(pos + 1) * half]);
        for i in 0..half {
            let (a, b) = (s[i], s[i + half]);
            s[i] = a * c[i] - b * sn[i];
            s[i + half] = a * sn[i] + b * c[i];
        }
    }

    /// Forward a tree of rows.  `parents[i]` < i is the in-block parent of
    /// row i, or NONE if row i follows the cache directly.
    pub fn forward_tree(&self, tokens: &[usize], parents: &[usize], cache: &Cache) -> PassOut {
        let t = tokens.len();
        let (d, nh, nkv, hd) = (self.d, self.nh, self.nkv, self.hd);
        let (qd, kvd) = (nh * hd, nkv * hd);
        let group = nh / nkv;
        let scale = 1.0 / (hd as f32).sqrt();
        let past = cache.len;
        assert!(hd % 32 == 0 && hd <= 128, "attention kernel needs hd % 32 == 0, hd <= 128");
        let mut tp = Instant::now();

        // tree structure: depth -> position, ancestor chains (in position order)
        let mut depth = vec![0usize; t];
        let mut anc: Vec<Vec<usize>> = Vec::with_capacity(t);
        for i in 0..t {
            let p = parents[i];
            let mut a = if p == NONE {
                Vec::new()
            } else {
                assert!(p < i, "parent must precede child");
                depth[i] = depth[p] + 1;
                anc[p].clone()
            };
            a.push(i);
            anc.push(a);
        }
        let pos: Vec<usize> = depth.iter().map(|&dp| past + dp).collect();

        // per-pass buffers are recycled: fresh multi-100KB allocations get
        // decommitted by the OS heap after each pass and page-fault back in.
        let Scratch { mut qa, mut y, mut x, mut att, mut act, mut q } = SCRATCH.lock().unwrap().take().unwrap_or_default();
        x.resize(t * d, 0.0);
        for (i, &tok) in tokens.iter().enumerate() {
            self.embd.row_f32(tok, &mut x[i * d..(i + 1) * d]);
        }

        att.resize(t * qd, 0.0);
        act.resize(t * self.ffn, 0.0);
        let mut bk = Vec::with_capacity(self.n_layer);
        let mut bv = Vec::with_capacity(self.n_layer);
        lap(0, &mut tp);

        let pl = pool();
        let eps = self.eps;
        for (l, lay) in self.layers.iter().enumerate() {
            lap(5, &mut tp);
            qa.quantize(&x, t, d, Some((&lay.attn_norm, eps)));
            lap(1, &mut tp);
            qmatmul(&lay.qkv, &qa, &mut y); // [t, qd + 2 kvd]
            lap(2, &mut tp);
            let w = qd + 2 * kvd;
            q.resize(t * qd, 0.0);
            let mut k = take_buf(t * kvd);
            let mut v = take_buf(t * kvd);
            {
                let (qp, kp, vp) = (SendPtr(q.as_mut_ptr()), SendPtr(k.as_mut_ptr()), SendPtr(v.as_mut_ptr()));
                let y = &y;
                let pos = &pos;
                let one = |i: usize| unsafe {
                    let (qp, kp, vp) = (qp, kp, vp);
                    let q = std::slice::from_raw_parts_mut(qp.0.add(i * qd), qd);
                    let k = std::slice::from_raw_parts_mut(kp.0.add(i * kvd), kvd);
                    let v = std::slice::from_raw_parts_mut(vp.0.add(i * kvd), kvd);
                    let row = &y[i * w..(i + 1) * w];
                    q.copy_from_slice(&row[..qd]);
                    k.copy_from_slice(&row[qd..qd + kvd]);
                    v.copy_from_slice(&row[qd + kvd..]);
                    let mut tmp = [0.0f32; 256];
                    let tmp = &mut tmp[..hd];
                    for s in q.chunks_exact_mut(hd) {
                        tmp.copy_from_slice(s);
                        rmsnorm(tmp, &lay.q_norm, eps, s);
                        self.rope(s, pos[i]);
                    }
                    for s in k.chunks_exact_mut(hd) {
                        tmp.copy_from_slice(s);
                        rmsnorm(tmp, &lay.k_norm, eps, s);
                        self.rope(s, pos[i]);
                    }
                };
                if t >= 4 {
                    pl.par_for(t, 1, |r| r.for_each(one));
                } else {
                    (0..t).for_each(one);
                }
            }
            lap(3, &mut tp);
            let (pk, pv) = (&cache.k[l], &cache.v[l]);
            {
                let ap = SendPtr(att.as_mut_ptr());
                let (q, k, v, anc) = (&q, &k, &v, &anc);
                pl.par_for(t * nh, 1, |r| {
                    let ap = ap;
                    let mut sc = Vec::new();
                    for ix in r {
                        let o = unsafe { std::slice::from_raw_parts_mut(ap.0.add(ix * hd), hd) };
                        let (i, hh) = (ix / nh, ix % nh);
                        let kh = hh / group;
                        let qh = &q[i * qd + hh * hd..i * qd + (hh + 1) * hd];
                        unsafe { attend(qh, pk, pv, past, k, v, &anc[i], kvd, kh * hd, scale, &mut sc, o) };
                    }
                });
            }
            lap(4, &mut tp);
            qa.quantize(&att, t, qd, None);
            lap(1, &mut tp);
            qmatmul(&lay.wo, &qa, &mut y);
            lap(2, &mut tp);
            for (a, b) in x.iter_mut().zip(&y) {
                *a += b;
            }
            lap(5, &mut tp);
            qa.quantize(&x, t, d, Some((&lay.ffn_norm, eps)));
            lap(1, &mut tp);
            qmatmul(&lay.gu, &qa, &mut y); // [t, 2 ffn]
            lap(2, &mut tp);
            let ffn = self.ffn;
            {
                let ap = SendPtr(act.as_mut_ptr());
                let y = &y;
                let one = |i: usize| unsafe {
                    let ap = ap;
                    let row = &y[i * 2 * ffn..(i + 1) * 2 * ffn];
                    silu_mul(&row[..ffn], &row[ffn..], std::slice::from_raw_parts_mut(ap.0.add(i * ffn), ffn));
                };
                if t >= 4 {
                    pl.par_for(t, 1, |r| r.for_each(one));
                } else {
                    (0..t).for_each(one);
                }
            }
            lap(5, &mut tp);
            qa.quantize(&act, t, ffn, None);
            lap(1, &mut tp);
            qmatmul(&lay.wd, &qa, &mut y);
            lap(2, &mut tp);
            for (a, b) in x.iter_mut().zip(&y) {
                *a += b;
            }
            bk.push(k);
            bv.push(v);
        }
        lap(5, &mut tp);
        qa.quantize(&x, t, d, Some((&self.out_norm, eps)));
        let argmax = qmatmul_argmax(&self.embd, &qa);
        let mut hidden = vec![0.0f32; t * d];
        for i in 0..t {
            rmsnorm(&x[i * d..(i + 1) * d], &self.out_norm, eps, &mut hidden[i * d..(i + 1) * d]);
        }
        lap(6, &mut tp);
        *SCRATCH.lock().unwrap() = Some(Scratch { qa, y, x, att, act, q });
        PassOut { argmax, kv: BlockKv { k: bk, v: bv }, hidden }
    }

    /// Append the K/V of block rows `rows` (in this order) to the cache.
    pub fn commit(&self, cache: &mut Cache, kv: &BlockKv, rows: &[usize]) {
        let kvd = self.nkv * self.hd;
        for l in 0..self.n_layer {
            for &r in rows {
                cache.k[l].extend_from_slice(&kv.k[l][r * kvd..(r + 1) * kvd]);
                cache.v[l].extend_from_slice(&kv.v[l][r * kvd..(r + 1) * kvd]);
            }
        }
        cache.len += rows.len();
    }
}

// ---------------------------------------------------------------------------
// Decode loops
// ---------------------------------------------------------------------------

#[derive(Default, Clone, Copy)]
pub struct Stats {
    pub tokens: usize,
    pub passes: usize,
    pub rows: usize,
    pub t_fwd: f64,
    pub t_draft: f64,
}

/// Greedy decode with a drafted tree of up to `k` nodes per pass (k = 0 is
/// plain one-token decode).  Prefill is not timed.
#[allow(clippy::too_many_arguments)]
pub fn decode(eng: &Engine, prompt: &[usize], n_new: usize, stop: &[usize], k: usize, mem: &Memory, rd: Option<&RidgeDraft>, st: &mut Stats) -> Vec<usize> {
    let d = eng.d;
    let mut cache = eng.new_cache();
    let chain: Vec<usize> = (0..prompt.len()).map(|i| if i == 0 { NONE } else { i - 1 }).collect();
    let po = eng.forward_tree(prompt, &chain, &cache);
    let all: Vec<usize> = (0..prompt.len()).collect();
    eng.commit(&mut cache, &po.kv, &all);
    let mut pending = po.argmax[prompt.len() - 1];
    let mut h_ver: Vec<f32> = po.hidden[(prompt.len() - 1) * d..prompt.len() * d].to_vec();

    let mut hist: Vec<usize> = prompt.to_vec();
    let mut ctx = Memory::empty();
    for t in 1..hist.len() {
        ctx.insert(&hist, t);
    }
    let mut out = Vec::new();
    // returns true when generation is over
    let emit = |tok: usize, out: &mut Vec<usize>, hist: &mut Vec<usize>, ctx: &mut Memory| -> bool {
        out.push(tok);
        hist.push(tok);
        ctx.insert(hist, hist.len() - 1);
        stop.contains(&tok) || out.len() >= n_new
    };
    'outer: loop {
        if emit(pending, &mut out, &mut hist, &mut ctx) {
            break;
        }
        let t0 = Instant::now();
        let nodes = match (k, rd) {
            (0, _) => Vec::new(),
            (_, Some(rd)) => build_tree_hybrid(eng, &mut hist, k, mem, &ctx, rd, &h_ver),
            (_, None) => build_tree(&mut hist, k, mem, &ctx, Src::Both),
        };
        let mut toks = vec![pending];
        let mut pars = vec![NONE];
        for &(p, tk) in &nodes {
            toks.push(tk);
            pars.push(if p == usize::MAX { 0 } else { p + 1 });
        }
        let t1 = Instant::now();
        let po = eng.forward_tree(&toks, &pars, &cache);
        st.t_draft += (t1 - t0).as_secs_f64();
        st.t_fwd += t1.elapsed().as_secs_f64();
        st.passes += 1;
        st.rows += toks.len();
        // walk: accept the child whose token is the model's own argmax
        let mut path = vec![0usize];
        let mut cur = 0;
        while let Some(c) = (1..toks.len()).find(|&c| pars[c] == cur && toks[c] == po.argmax[cur]) {
            path.push(c);
            cur = c;
        }
        eng.commit(&mut cache, &po.kv, &path);
        for &c in &path[1..] {
            if emit(toks[c], &mut out, &mut hist, &mut ctx) {
                break 'outer;
            }
        }
        pending = po.argmax[cur];
        h_ver.copy_from_slice(&po.hidden[cur * d..(cur + 1) * d]);
    }
    st.tokens += out.len();
    out
}

pub fn run(model: &Path, corpus: &Path, ks: &[usize]) -> io::Result<()> {
    if !is_x86_feature_detected!("avx512vnni") {
        return Err(invalid("needs AVX-512 VNNI"));
    }
    let t0 = Instant::now();
    let (eng, idx) = Engine::load(model)?;
    let tok = Gpt2BpeTokenizer::from_gguf(&idx)?;
    let stop = tok.stop_token_ids();
    println!(
        "E8 engine: {} | weights read per pass {:.1} MB | threads {} | loaded in {:.1}s",
        model.display(),
        eng.bytes() as f64 / 1e6,
        rayon::current_num_threads(),
        t0.elapsed().as_secs_f64()
    );

    // ---- kernel bandwidth vs call overhead ----
    {
        let mut qa = QAct::default();
        let mut y = Vec::new();
        for (name, w) in [("head 152k x 1024", &eng.embd), ("ffn_down 1024 x 3072", &eng.layers[0].wd)] {
            print!("  qmatmul {name}:");
            for t in [1usize, 4, 8] {
                let x: Vec<f32> = (0..t * w.cols).map(|i| ((i * 7919) % 255) as f32 / 255.0 - 0.5).collect();
                qa.quantize(&x, t, w.cols, None);
                qmatmul(w, &qa, &mut y);
                let reps = if w.rows > 100_000 { 20 } else { 2000 };
                let t0 = Instant::now();
                for _ in 0..reps {
                    qmatmul(w, &qa, &mut y);
                }
                let s = t0.elapsed().as_secs_f64() / reps as f64;
                print!("  T={t}: {:.1} us {:.1} GB/s", s * 1e6, w.bytes() as f64 / s / 1e9);
            }
            println!();
        }
        // full sweep: every weight matrix once, cold (633 MB >> L3), nothing else
        let d = eng.d;
        let mk = |t: usize, cols: usize| -> Vec<f32> { (0..t * cols).map(|i| ((i * 7919) % 255) as f32 / 255.0 - 0.5).collect() };
        for t in [1usize, 8] {
            let (mut a1, mut a2, mut a3) = (QAct::default(), QAct::default(), QAct::default());
            a1.quantize(&mk(t, d), t, d, None);
            a2.quantize(&mk(t, eng.nh * eng.hd), t, eng.nh * eng.hd, None);
            a3.quantize(&mk(t, eng.ffn), t, eng.ffn, None);
            let sweep = |y: &mut Vec<f32>| {
                for l in &eng.layers {
                    qmatmul(&l.qkv, &a1, y);
                    qmatmul(&l.wo, &a2, y);
                    qmatmul(&l.gu, &a1, y);
                    qmatmul(&l.wd, &a3, y);
                }
                qmatmul(&eng.embd, &a1, y);
            };
            sweep(&mut y);
            let reps = 20;
            let t0 = Instant::now();
            for _ in 0..reps {
                sweep(&mut y);
            }
            let s = t0.elapsed().as_secs_f64() / reps as f64;
            println!("  matmul-only sweep T={t}: {:.2} ms  {:.1} GB/s", s * 1e3, eng.bytes() as f64 / s / 1e9);
        }
    }

    // ---- kernel checks: a row's result must not depend on how many rows
    // share the pass (that is what makes tree verify lossless), and it must
    // match an f64 dot of the dequantized operands ----
    {
        let w = &eng.embd; // keeps its row-major copy, so we can dequantize
        let cols = w.cols;
        let rows = 203; // not a multiple of 16: exercises the group tail
        let x: Vec<f32> = (0..17 * cols).map(|i| (((i * 2654435761usize) >> 7) % 2001) as f32 / 1000.0 - 1.0).collect();
        let mut qa = QAct::default();
        let mut one = vec![0.0f32; 17 * rows];
        for ti in 0..17 {
            qa.quantize(&x[ti * cols..(ti + 1) * cols], 1, cols, None);
            groups_dot(w, &qa, 0..rows.div_ceil(16), |_, r, v| if r < rows { one[ti * rows + r] = v });
        }
        let (mut bad, mut n, mut rel) = (0usize, 0usize, 0f64);
        let mut wr = vec![0.0f32; cols];
        for t in 1..=17usize {
            qa.quantize(&x[..t * cols], t, cols, None);
            groups_dot(w, &qa, 0..rows.div_ceil(16), |ti, r, v| {
                if r < rows {
                    bad += (v.to_bits() != one[ti * rows + r].to_bits()) as usize;
                    n += 1;
                }
            });
        }
        qa.quantize(&x[..17 * cols], 17, cols, None);
        let q8: Vec<i8> = qa.q.clone();
        for r in 0..rows {
            w.row_f32(r, &mut wr);
            for ti in 0..17 {
                let s = qa.block_scales(ti);
                let exact: f64 = (0..cols).map(|c| wr[c] as f64 * q8[ti * cols + c] as f64 * s[c / 32] as f64).sum();
                let norm: f64 = (0..cols).map(|c| (wr[c] as f64 * q8[ti * cols + c] as f64 * s[c / 32] as f64).abs()).sum();
                rel = rel.max((one[ti * rows + r] as f64 - exact).abs() / norm.max(1e-30));
            }
        }
        println!("  kernel: batched vs 1-row pass {bad} / {n} differ (bitwise); max |err| / sum|terms| vs f64 = {rel:.1e}");
    }

    // ---- pass cost t(rows) on this engine ----
    {
        let p: Vec<usize> = tok.encode(&render_qwen_chat_prompt("Explain how a refrigerator works."))?;
        let mut cache = eng.new_cache();
        let chain: Vec<usize> = (0..p.len()).map(|i| if i == 0 { NONE } else { i - 1 }).collect();
        let po = eng.forward_tree(&p, &chain, &cache);
        eng.commit(&mut cache, &po.kv, &(0..p.len()).collect::<Vec<_>>());
        let mut prof_lines: Vec<String> = Vec::new();
        print!("  pass time t(rows), ms:");
        for rows in [1usize, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32] {
            let toks = vec![p[p.len() - 1]; rows];
            let pars: Vec<usize> = (0..rows).map(|i| if i == 0 { NONE } else { 0 }).collect();
            let _ = eng.forward_tree(&toks, &pars, &cache); // warm
            for p in &PROF { p.store(0, Relaxed); }
            let reps = 12;
            let t = Instant::now();
            for _ in 0..reps {
                let _ = eng.forward_tree(&toks, &pars, &cache);
            }
            print!("  {rows}:{:.2}", t.elapsed().as_secs_f64() * 1e3 / reps as f64);
            if matches!(rows, 1 | 8 | 12 | 16 | 32) {
                let br: Vec<String> = (0..7).map(|i| format!("{} {:.2}", PROF_NAMES[i], PROF[i].load(Relaxed) as f64 / 1e6 / reps as f64)).collect();
                prof_lines.push(format!("    split t={rows} (ms): {}", br.join(" | ")));
            }
        }
        println!();
        for s in &prof_lines { println!("{s}"); }
        if std::env::var("E8_TIMING_ONLY").is_ok() {
            return Ok(());
        }
    }

    // ---- drafter memory: corpus minus held-out prompts ----
    let all = parse_seqs(&std::fs::read_to_string(corpus)?);
    let train: Vec<&Seq> = all.iter().enumerate().filter(|(i, _)| i % 10 != 0).map(|(_, s)| s).collect();
    // E8_MEMFRAC: build the n-gram memory from an evenly spread fraction of
    // the train seqs (scaling test; the map/ridge still sees all of train).
    let frac: f64 = std::env::var("E8_MEMFRAC").ok().and_then(|s| s.parse().ok()).unwrap_or(1.0);
    let nm = ((train.len() as f64 * frac).round() as usize).min(train.len());
    let msub: Vec<&Seq> = (0..nm).map(|i| train[(i as f64 * train.len() as f64 / nm as f64) as usize]).collect();
    let mem = if nm == 0 { Memory::empty() } else { Memory::build(&msub) };
    let gen_tok: usize = msub.iter().map(|s| s.toks.len() - s.gen_start).sum();
    println!("  drafter memory: {} of {} seqs (frac {frac}), {gen_tok} gen tok, {:.1} MB", nm, train.len(), mem.bytes() as f64 / 1e6);
    let ridge_path = std::env::var("E10_RIDGE").unwrap_or("target/research-cache/e11_map_06b.bin".into());
    let nsub: usize = std::env::var("E10_SUB").ok().and_then(|s| s.parse().ok()).unwrap_or(4096);
    let rd = match RidgeDraft::load(Path::new(&ridge_path), &eng, &train, nsub) {
        Ok(r) => {
            println!(
                "  ridge drafter: {} | {} sub-vocab tokens | {:.1} MB int8 | alpha {} tau {} top{}",
                ridge_path,
                r.nsub(),
                r.bytes() as f64 / 1e6,
                r.alpha,
                r.tau,
                r.topn
            );
            Some(r)
        }
        Err(e) => {
            println!("  ridge drafter: not loaded ({e}); bucket only");
            None
        }
    };
    let only_hybrid = std::env::var("E10_ONLY").is_ok();

    let n_new: usize = std::env::var("E8_NEW").ok().and_then(|s| s.parse().ok()).unwrap_or(256);
    let n_p: usize = std::env::var("E8_PROMPTS").ok().and_then(|s| s.parse().ok()).unwrap_or(12);
    let ps = prompts();
    let held: Vec<String> = ps.iter().enumerate().filter(|(i, _)| i % 10 == 0).map(|(_, p)| p.clone()).take(n_p).collect();
    let ood: Vec<String> = crate::e7_server::OOD_PROMPTS.iter().map(|s| s.to_string()).take(n_p).collect();

    for (name, set) in [("held-out", &held), ("ood", &ood)] {
        let enc: Vec<Vec<usize>> = set.iter().map(|p| tok.encode(&render_qwen_chat_prompt(p))).collect::<io::Result<_>>()?;
        println!("\n  eval = {name}: {} prompts x up to {n_new} new tokens", enc.len());
        println!("   {:>6} {:>4} {:>9} {:>7} {:>9} {:>9} {:>9} {:>8} {:>10}", "draft", "K", "tok/s", "E", "rows/pass", "ms/pass", "draft ms", "speedup", "identical");
        let mut base_out: Vec<Vec<usize>> = Vec::new();
        let mut base_tps = 0.0;
        let mut runs: Vec<(usize, Option<&RidgeDraft>)> = Vec::new();
        for &k in ks {
            if k == 0 || rd.is_none() || !only_hybrid {
                runs.push((k, None));
            }
            if k > 0 && rd.is_some() {
                runs.push((k, rd.as_ref()));
            }
        }
        for (k, rdo) in runs {
            let mut st = Stats::default();
            let mut outs = Vec::new();
            for p in &enc {
                outs.push(decode(&eng, p, n_new, &stop, k, &mem, rdo, &mut st));
            }
            let tps = st.tokens as f64 / (st.t_fwd + st.t_draft);
            if k == 0 {
                base_out = outs.clone();
                base_tps = tps;
            }
            let same = if base_out.is_empty() { 0 } else { outs.iter().zip(&base_out).filter(|(a, b)| a == b).count() };
            println!(
                "   {:>6} {:>4} {:>9.1} {:>7.2} {:>9.1} {:>9.2} {:>9.3} {:>8.2} {:>7}/{}",
                if k == 0 { "-" } else if rdo.is_some() { "hybrid" } else { "bucket" },
                k,
                tps,
                st.tokens as f64 / st.passes.max(1) as f64,
                st.rows as f64 / st.passes.max(1) as f64,
                st.t_fwd * 1e3 / st.passes.max(1) as f64,
                st.t_draft * 1e3 / st.passes.max(1) as f64,
                if base_tps > 0.0 { tps / base_tps } else { 0.0 },
                same,
                outs.len()
            );
        }
        if name == "held-out" {
            // sanity: the engine's greedy text vs the GPU-generated corpus text
            let mut agree = 0;
            let mut tot = 0;
            for (i, o) in base_out.iter().enumerate() {
                let s = &all[i * 10];
                let g = &s.toks[s.gen_start..];
                agree += o.iter().zip(g).take_while(|(a, b)| a == b).count();
                tot += o.len().min(g.len());
            }
            println!("   (engine greedy vs GPU corpus: {agree}/{tot} tokens agree before first divergence)");
        }
    }
    Ok(())
}
