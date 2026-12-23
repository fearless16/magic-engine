//! E10: hybrid tree drafter = hash buckets (E7) + closed-form next-hidden
//! map (E9), mixed per node.
//!
//! Every tree node n carries a guessed final hidden state ĥ_n:
//!   root (the pending token y, whose parent row was verified):
//!       ĥ_root = R(h_verified, e(y))
//!   child with token t under node m:
//!       ĥ_n    = R(ĥ_m, e(t))
//! R is the ridge map of E9 or the CE-trained map of E11 (int8, 2d -> d),
//! optionally with a SwiGLU residual that models the h × e(t) interaction
//! a linear map cannot (E17).  The node's child distribution
//! is the mixture
//!   p(c) = a * softmax(E_sub ĥ_n / tau)(c) + (1 - a) * bucket(c)
//! (ridge alone when the buckets have nothing).  E_sub is the tied head
//! restricted to the most frequent generated tokens, small enough to stay
//! in L3 during drafting.  The verify pass is unchanged, so the output is
//! still bit-identical to greedy.

use std::collections::BinaryHeap;
use std::io;
use std::path::Path;

use crate::e7_amortize::{Memory, Seq, Src, draft};
use crate::e8_engine::{Engine, QAct, QMat, qmatmul};
use crate::model::f16_to_f32;

fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let man = b & 0x7f_ffff;
    if exp >= 31 {
        return sign | 0x7bff;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        return sign | ((man | 0x80_0000) >> (14 - exp)) as u16;
    }
    let mut h = ((exp as u32) << 10) | (man >> 13);
    if man & 0x1000 != 0 {
        h += 1;
    }
    sign | h as u16
}

/// Row-major f32 [rows, cols] -> Q8_0 QMat (u8 = q + 128, f16 block scale).
fn quantize_mat(x: &[f32], rows: usize, cols: usize) -> QMat {
    assert!(cols % 256 == 0);
    let nb = cols / 32;
    let mut qs = vec![0u8; rows * cols];
    let mut d = vec![0u16; rows * nb];
    for r in 0..rows {
        for b in 0..nb {
            let blk = &x[r * cols + b * 32..r * cols + b * 32 + 32];
            let amax = blk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let h = f32_to_f16(amax / 127.0);
            let s = f16_to_f32(h);
            d[r * nb + b] = h;
            for j in 0..32 {
                let q = if s > 0.0 { (blk[j] / s).round().clamp(-127.0, 127.0) as i16 } else { 0 };
                qs[r * cols + b * 32 + j] = (q + 128) as u8;
            }
        }
    }
    QMat { rows, cols, nb, qs, d, il: Vec::new(), ils: Vec::new() }
}

pub struct RidgeDraft {
    d: usize,
    f: usize,
    mu_z: Vec<f32>,
    inv_sd: Vec<f32>,
    mu_h: Vec<f32>,
    /// W^T, [d, f], applied to the standardized z; for an E11N map the
    /// SwiGLU gate and up rows are stacked below it: [d + 2H, f]
    w: QMat,
    /// SwiGLU width H and down projection W_d [d, H] (E11N maps only)
    hdim: usize,
    wd: Option<QMat>,
    /// head rows of the frequent tokens, [nsub, d]
    sub: QMat,
    sub_ids: Vec<usize>,
    /// per sub-token logit bias (zero for the plain ridge file)
    bias: Vec<f32>,
    pub alpha: f32,
    pub tau: f32,
    pub topn: usize,
}

impl RidgeDraft {
    /// Load the ridge file written by `e9` (E9_SAVE) and build the frequent
    /// vocabulary head from the generated part of `train`.
    pub fn load(path: &Path, eng: &Engine, train: &[&Seq], nsub: usize) -> io::Result<Self> {
        let raw = std::fs::read(path)?;
        if raw.starts_with(b"E11M") || raw.starts_with(b"E11N") {
            return Self::load_e11(&raw, eng);
        }
        let f = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
        let d = u64::from_le_bytes(raw[8..16].try_into().unwrap()) as usize;
        if d != eng.d || f != 2 * d || raw.len() != 16 + 4 * (2 * f + d + f * d) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "ridge file does not match the model"));
        }
        let fl: Vec<f32> = raw[16..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let mu_z = fl[0..f].to_vec();
        let inv_sd: Vec<f32> = fl[f..2 * f].iter().map(|&s| 1.0 / s).collect();
        let mu_h = fl[2 * f..2 * f + d].to_vec();
        let w = &fl[2 * f + d..];
        // transpose W [f, d] -> [d, f]
        let mut wt = vec![0.0f32; d * f];
        for i in 0..f {
            for c in 0..d {
                wt[c * f + i] = w[i * d + c];
            }
        }
        let wq = quantize_mat(&wt, d, f);

        let mut cnt = vec![0u32; eng.vocab];
        for s in train {
            for &t in &s.toks[s.gen_start..] {
                cnt[t] += 1;
            }
        }
        let mut ids: Vec<usize> = (0..eng.vocab).filter(|&t| cnt[t] > 0).collect();
        ids.sort_by(|&a, &b| cnt[b].cmp(&cnt[a]).then(a.cmp(&b)));
        ids.truncate(nsub);
        let bias = vec![0.0; ids.len()];
        Ok(Self::assemble(eng, d, f, mu_z, inv_sd, mu_h, wq, 0, None, ids, bias))
    }

    /// E11 file (written by `e11`, E11_SAVE), Wᵀ stored already transposed:
    ///   "E11M", f, d, s (u64), mu_z[f], sd_z[f], mu_h[d], wt[d*f], bias[s] (f32), ids[s] (u32)
    ///   "E11N", f, d, s, H (u64), mu_z, sd_z, mu_h, wt, wg[H*f], wu[H*f], wd[d*H], bias, ids
    fn load_e11(raw: &[u8], eng: &Engine) -> io::Result<Self> {
        let u = |o: usize| u64::from_le_bytes(raw[o..o + 8].try_into().unwrap()) as usize;
        let swiglu = raw.starts_with(b"E11N");
        let (f, d, s) = (u(4), u(12), u(20));
        let (hh, off) = if swiglu { (u(28), 36) } else { (0, 28) };
        let nf = 2 * f + d + d * f + hh * (2 * f + d) + s;
        if d != eng.d || f != 2 * d || hh % 256 != 0 || raw.len() != off + 4 * nf + 4 * s {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "E11 map file does not match the model"));
        }
        let fl: Vec<f32> = raw[off..off + 4 * nf].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let ids: Vec<usize> = raw[off + 4 * nf..].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()) as usize).collect();
        let mu_z = fl[0..f].to_vec();
        let inv_sd: Vec<f32> = fl[f..2 * f].iter().map(|&v| 1.0 / v).collect();
        let mu_h = fl[2 * f..2 * f + d].to_vec();
        // [wt; wg; wu] are contiguous rows of f columns: one stacked matmul
        let o = 2 * f + d;
        let wq = quantize_mat(&fl[o..o + (d + 2 * hh) * f], d + 2 * hh, f);
        let o = o + (d + 2 * hh) * f;
        let wd = (hh > 0).then(|| quantize_mat(&fl[o..o + d * hh], d, hh));
        let bias = fl[o + d * hh..].to_vec();
        Ok(Self::assemble(eng, d, f, mu_z, inv_sd, mu_h, wq, hh, wd, ids, bias))
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble(eng: &Engine, d: usize, f: usize, mu_z: Vec<f32>, inv_sd: Vec<f32>, mu_h: Vec<f32>, w: QMat, hdim: usize, wd: Option<QMat>, ids: Vec<usize>, bias: Vec<f32>) -> Self {
        let e = &eng.embd;
        let mut sub = QMat { rows: ids.len(), cols: e.cols, nb: e.nb, qs: Vec::with_capacity(ids.len() * e.cols), d: Vec::with_capacity(ids.len() * e.nb), il: Vec::new(), ils: Vec::new() };
        for &t in &ids {
            sub.qs.extend_from_slice(&e.qs[t * e.cols..(t + 1) * e.cols]);
            sub.d.extend_from_slice(&e.d[t * e.nb..(t + 1) * e.nb]);
        }
        sub.interleave();
        sub.drop_rows();
        let mut w = w;
        w.interleave();
        w.drop_rows();
        let wd = wd.map(|mut m| {
            m.interleave();
            m.drop_rows();
            m
        });
        let env = |k: &str, dflt: f32| std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(dflt);
        RidgeDraft {
            d,
            f,
            mu_z,
            inv_sd,
            mu_h,
            w,
            hdim,
            wd,
            sub,
            sub_ids: ids,
            bias,
            alpha: env("E10_ALPHA", 0.5),
            tau: env("E10_TAU", 1.0),
            topn: env("E10_TOPN", 4.0) as usize,
        }
    }

    pub fn bytes(&self) -> usize {
        self.w.bytes() + self.sub.bytes() + self.wd.as_ref().map_or(0, |m| m.bytes())
    }

    pub fn nsub(&self) -> usize {
        self.sub_ids.len()
    }

    /// For n nodes at once: ĥ_i = R(hp_i, e(tok_i)) into `h_out[i*d..]`, and
    /// the top-n (token, prob) of softmax(E_sub ĥ_i / tau) per node.  One
    /// batched matmul per stage instead of n tiny ones; the kernel is
    /// row-independent, so each node's result equals its 1-row result.
    fn steps(&self, eng: &Engine, hps: &[&[f32]], toks: &[usize], h_out: &mut [f32], sc: &mut Scratch) -> Vec<Vec<(usize, f32)>> {
        let (d, f, n) = (self.d, self.f, toks.len());
        sc.z.resize(n * f, 0.0);
        for (i, (&hp, &tok)) in hps.iter().zip(toks).enumerate() {
            let z = &mut sc.z[i * f..(i + 1) * f];
            z[..d].copy_from_slice(hp);
            eng.embd.row_f32(tok, &mut z[d..]);
            for j in 0..f {
                z[j] = (z[j] - self.mu_z[j]) * self.inv_sd[j];
            }
        }
        sc.qa.quantize(&sc.z, n, f, None);
        // one stacked matmul gives [Wᵀz ; W_g z ; W_u z] per row
        qmatmul(&self.w, &sc.qa, &mut sc.y);
        let (hh, r) = (self.hdim, self.w.rows);
        for i in 0..n {
            for c in 0..d {
                h_out[i * d + c] = self.mu_h[c] + sc.y[i * r + c];
            }
        }
        if let Some(wd) = &self.wd {
            // ĥ += W_d (silu(W_g z) ⊙ W_u z)
            sc.g.resize(n * hh, 0.0);
            for i in 0..n {
                let (a, u) = sc.y[i * r + d..(i + 1) * r].split_at(hh);
                for j in 0..hh {
                    sc.g[i * hh + j] = a[j] / (1.0 + (-a[j]).exp()) * u[j];
                }
            }
            sc.qa.quantize(&sc.g, n, hh, None);
            qmatmul(wd, &sc.qa, &mut sc.y);
            h_out[..n * d].iter_mut().zip(&sc.y).for_each(|(h, v)| *h += v);
        }
        sc.qa.quantize(&h_out[..n * d], n, d, None);
        qmatmul(&self.sub, &sc.qa, &mut sc.y);
        let ns = self.sub_ids.len();
        let topn = self.topn.max(1);
        let inv_t = 1.0 / self.tau;
        (0..n)
            .map(|i| {
                let y = &mut sc.y[i * ns..(i + 1) * ns];
                y.iter_mut().zip(&self.bias).for_each(|(v, b)| *v += b);
                let mut best: Vec<(f32, usize)> = Vec::with_capacity(topn + 1);
                for (j, &v) in y.iter().enumerate() {
                    if best.len() < topn || v > best[best.len() - 1].0 {
                        let k = best.partition_point(|b| b.0 >= v);
                        best.insert(k, (v, j));
                        best.truncate(topn);
                    }
                }
                let mx = best[0].0;
                let cut = mx - 20.0 * self.tau;
                let s: f32 = y.iter().filter(|&&v| v > cut).map(|&v| ((v - mx) * inv_t).exp()).sum();
                best.iter().map(|&(v, j)| (self.sub_ids[j], ((v - mx) * inv_t).exp() / s)).collect()
            })
            .collect()
    }
}

#[derive(Default)]
struct Scratch {
    z: Vec<f32>,
    qa: QAct,
    y: Vec<f32>,
    g: Vec<f32>,
}

fn mix(pr: &[(usize, f32)], pb: &[(usize, f32)], a: f32) -> Vec<(usize, f32)> {
    if pb.is_empty() {
        return pr.to_vec();
    }
    let mut out: Vec<(usize, f32)> = pb.iter().map(|&(t, p)| (t, (1.0 - a) * p)).collect();
    for &(t, p) in pr {
        match out.iter_mut().find(|e| e.0 == t) {
            Some(e) => e.1 += a * p,
            None => out.push((t, a * p)),
        }
    }
    out
}

#[derive(PartialEq, PartialOrd)]
struct Cand(f32, usize, usize); // (path prob, parent node, token)
impl Eq for Cand {}
impl Ord for Cand {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.partial_cmp(o).unwrap_or(std::cmp::Ordering::Equal)
    }
}

/// Best-first tree of up to `k` nodes after `hist` (which ends with the
/// pending token), as (parent node or usize::MAX, token).  `h_ver` is the
/// verified final hidden of the row that produced the pending token.
#[allow(clippy::too_many_arguments)]
pub fn build_tree_hybrid(
    eng: &Engine,
    hist: &mut Vec<usize>,
    k: usize,
    mem: &Memory,
    ctx: &Memory,
    rd: &RidgeDraft,
    h_ver: &[f32],
) -> Vec<(usize, usize)> {
    const ROOT: usize = usize::MAX;
    let d = rd.d;
    let base = hist.len();
    let pending = hist[base - 1];
    let mut sc = Scratch::default();
    let mut nodes: Vec<(usize, usize)> = Vec::with_capacity(k);
    // hh[0..d] = root guess, hh[(i+1)*d..] = node i guess
    let mut hh = vec![0.0f32; (k + 1) * d];
    let mut heap = BinaryHeap::new();
    let pr = rd.steps(eng, &[h_ver], &[pending], &mut hh[..d], &mut sc).pop().unwrap();
    let pb = draft(hist, mem, ctx, Src::Both);
    for (t, p) in mix(&pr, &pb, rd.alpha) {
        heap.push(Cand(p, ROOT, t));
    }
    // Waves of B>1 nodes per batched step were tried (E16): E drops and the
    // draft time saved is ~0.3 ms of a 12.4 ms pass, so plain best-first.
    while let Some(Cand(p, par, tok)) = heap.pop() {
        if nodes.iter().any(|&(pp, tt)| pp == par && tt == tok) {
            continue; // same token offered twice under one parent
        }
        nodes.push((par, tok));
        let me = nodes.len() - 1;
        if nodes.len() == k {
            break;
        }
        // parent guess sits at slot ph <= me, our own at me+1
        let ph = if par == ROOT { 0 } else { par + 1 };
        let (done, rest) = hh.split_at_mut((me + 1) * d);
        let pr = rd.steps(eng, &[&done[ph * d..(ph + 1) * d]], &[tok], &mut rest[..d], &mut sc).pop().unwrap();
        let mut path = vec![tok];
        let mut cur = par;
        while cur != ROOT {
            path.push(nodes[cur].1);
            cur = nodes[cur].0;
        }
        hist.truncate(base);
        hist.extend(path.iter().rev());
        let pb = draft(hist, mem, ctx, Src::Both);
        for (t, q) in mix(&pr, &pb, rd.alpha) {
            heap.push(Cand(p * q, me, t));
        }
    }
    hist.truncate(base);
    nodes
}
