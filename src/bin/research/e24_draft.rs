//! E24: a generic trained drafter for any model, fed only by what a verify pass
//! already produces: the final hidden state h_{t-1} (llama.cpp `result_norm`)
//! and the last accepted token x_t.  Nothing model-specific: the target's own
//! token embedding and LM head (frozen, sub-vocabulary rows) are the only parts
//! of the model it touches.
//!
//!   z = standardize([h_{t-1} ; e(x_t)])
//!   ĥ_t = mu + Wᵀ z  (+ W_d (silu(W_g z) ⊙ W_u z) if E24_HID > 0)
//!   logits = H_sub ĥ_t + b,  CE against the target argmax g_t
//!
//! Chain drafting feeds (ĥ_t, d_1) back in.  Depth >= 2 is trained on the map's
//! own ĥ (stop-grad), as a chain sees it at decode time.
//!
//! `research e24 <eval label> <train label,...>`  (labels of e23 caches)
//! needs target/research-cache/q4_embd.f16 and q4_head.f16 ([vocab x d] f16).
//! Env: E24_SUB (16384), E24_EPOCHS (4), E24_LR (1e-3), E24_BATCH (512),
//!      E24_DEPTH (3), E24_HID (0), E24_LR_MLP (1e-4), E24_KMAX (15), E24_SAVE,
//!      E24_WD (0), E24_FEAT (0; 1 = also feed e23 .feat mid-layer features at depth 1),
//!      E24_CTX (0; 1 = context features [h_in of the previous step ; h_in two steps back ;
//!      e(previous input token)] at EVERY depth), E24_LOAD (a saved map: skips init,
//!      E24_EPOCHS=0 = evaluate only), E24_TAU ("1"; comma list, best-first tree temperatures).
//! tok/s = E·62.7 / (pass_gb(N) + drafter bf16 weight reads per pass).

use crate::e11_ce::{gemm_nt, transpose, Adam};
use crate::e23_alpha::{self, f32_of, pass_gb, Drafter, Seq};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::io::{self, Write};
use std::time::Instant;

const NONE: usize = usize::MAX;

fn env(k: &str, d: f64) -> f64 {
    std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d)
}

fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    if e == 0 {
        if m == 0 { return f32::from_bits(s); }
        let mut e2 = 127 - 15 + 1;
        let mut m2 = m;
        while m2 & 0x400 == 0 { m2 <<= 1; e2 -= 1; }
        return f32::from_bits(s | (e2 << 23) | ((m2 & 0x3ff) << 13));
    }
    if e == 31 { return f32::from_bits(s | 0x7f80_0000 | (m << 13)); }
    f32::from_bits(s | ((e + 127 - 15) << 23) | (m << 13))
}

struct Table { d: usize, raw: Vec<u16> }
impl Table {
    fn load(path: &str, d: usize) -> io::Result<Self> {
        let b = std::fs::read(path)?;
        let raw = b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        Ok(Table { d, raw })
    }
    fn row(&self, t: usize, out: &mut [f32]) {
        for (o, &v) in out.iter_mut().zip(&self.raw[t * self.d..(t + 1) * self.d]) { *o = f16_to_f32(v); }
    }
}

#[derive(Clone)]
struct Map {
    d: usize, f: usize, s: usize, hdim: usize, ctx: bool,
    mu_z: Vec<f32>, inv_sd: Vec<f32>,
    wt: Vec<f32>, mu_h: Vec<f32>, bias: Vec<f32>,
    wg: Vec<f32>, wu: Vec<f32>, wd: Vec<f32>, wdt: Vec<f32>,
}

struct Head { e: Vec<f32>, et: Vec<f32>, ids: Vec<usize>, of: Vec<usize> }

#[derive(Default)]
struct Buf { z: Vec<f32>, h: Vec<f32>, lg: Vec<f32>, dh: Vec<f32>, t1: Vec<f32>, t2: Vec<f32>, t3: Vec<f32>, a: Vec<f32>, u: Vec<f32>, gm: Vec<f32>, dg: Vec<f32> }

struct Grad { wt: Vec<f32>, mu_h: Vec<f32>, bias: Vec<f32>, wg: Vec<f32>, wu: Vec<f32>, wd: Vec<f32> }

#[inline]
fn sigm(a: f32) -> f32 { 1.0 / (1.0 + (-a).exp()) }

/// z = standardize([h ; e(x) ; feats]).  feats (mid-layer block inputs, E24_FEAT) exist
/// only at depth 1; at depth >= 2 their standardized slots are 0 (= the train mean).
fn build_z(emb: &Table, mp: &Map, hs: &[f32], toks: &[usize], fs: Option<&[f32]>, z: &mut Vec<f32>) {
    let (d, f) = (mp.d, mp.f);
    let fx = f - 2 * d;
    z.resize(toks.len() * f, 0.0);
    z.par_chunks_mut(f).enumerate().for_each(|(r, zr)| {
        zr[..d].copy_from_slice(&hs[r * d..(r + 1) * d]);
        emb.row(toks[r], &mut zr[d..2 * d]);
        let n = match fs {
            Some(fs) => { zr[2 * d..].copy_from_slice(&fs[r * fx..(r + 1) * fx]); f }
            None => { zr[2 * d..].iter_mut().for_each(|x| *x = 0.0); 2 * d }
        };
        for i in 0..n { zr[i] = (zr[i] - mp.mu_z[i]) * mp.inv_sd[i]; }
    });
}

/// Feature rows (bf16 -> f32) at positions (si, p); empty when no features.
fn gather_f(fe: &[Vec<u16>], fx: usize, at: &[(usize, usize)], m4: usize) -> Vec<f32> {
    if fx == 0 { return Vec::new(); }
    let mut o = vec![0f32; m4 * fx];
    o.par_chunks_mut(fx).zip(at.par_iter()).for_each(|(r, &(si, p))| {
        for (x, &v) in r.iter_mut().zip(&fe[si][p * fx..(p + 1) * fx]) { *x = f32_of(v); }
    });
    o
}

/// Context feature rows [hp1 ; hp2 ; e(yp)] for the first yp.len() of m4 rows (E24_CTX).
fn ctx_rows(emb: &Table, d: usize, hp1: &[f32], hp2: &[f32], yp: &[usize], m4: usize) -> Vec<f32> {
    let mut o = vec![0f32; m4 * 3 * d];
    let m = yp.len();
    o.par_chunks_mut(3 * d).take(m).enumerate().for_each(|(r, row)| {
        row[..d].copy_from_slice(&hp1[r * d..(r + 1) * d]);
        row[d..2 * d].copy_from_slice(&hp2[r * d..(r + 1) * d]);
        emb.row(yp[r], &mut row[2 * d..]);
    });
    o
}

/// bf16 hidden row i of a sequence as f32.
fn hrow(s: &Seq, i: usize, d: usize, o: &mut [f32]) {
    for (k, x) in o.iter_mut().enumerate() { *x = f32_of(s.h[i * d + k]); }
}

/// Context of the root draft step at start t: (h_{t-2}, h_{t-3}, x_{t-1}), clamped at 0.
fn root_ctx(seqs: &[Seq], starts: &[(usize, usize)], d: usize) -> (Vec<f32>, Vec<f32>, Vec<usize>) {
    let n = starts.len();
    let mut hp1 = vec![0f32; n * d];
    let mut hp2 = vec![0f32; n * d];
    hp1.par_chunks_mut(d).zip(hp2.par_chunks_mut(d)).zip(starts.par_iter()).for_each(|((a, b), &(si, t))| {
        hrow(&seqs[si], t.saturating_sub(2), d, a);
        hrow(&seqs[si], t.saturating_sub(3), d, b);
    });
    let yp = starts.iter().map(|&(si, t)| seqs[si].toks[t - 1] as usize).collect();
    (hp1, hp2, yp)
}

fn forward(mp: &Map, hd: &Head, m: usize, b: &mut Buf) {
    let (d, f, s, hh) = (mp.d, mp.f, mp.s, mp.hdim);
    b.h.resize(m * d, 0.0);
    gemm_nt(&b.z, &mp.wt, &mut b.h, m, d, f, false);
    if hh > 0 {
        b.a.resize(m * hh, 0.0);
        b.u.resize(m * hh, 0.0);
        b.gm.resize(m * hh, 0.0);
        gemm_nt(&b.z, &mp.wg, &mut b.a, m, hh, f, false);
        gemm_nt(&b.z, &mp.wu, &mut b.u, m, hh, f, false);
        b.gm.par_iter_mut().zip(b.a.par_iter()).zip(b.u.par_iter()).for_each(|((g, &a), &u)| *g = a * sigm(a) * u);
        gemm_nt(&b.gm, &mp.wd, &mut b.h, m, d, hh, true);
    }
    b.h.par_chunks_mut(d).for_each(|r| r.iter_mut().zip(&mp.mu_h).for_each(|(x, m)| *x += m));
    b.lg.resize(m * s, 0.0);
    gemm_nt(&b.h, &hd.e, &mut b.lg, m, s, d, false);
    b.lg.par_chunks_mut(s).for_each(|r| r.iter_mut().zip(&mp.bias).for_each(|(x, m)| *x += m));
}

fn fwd_bwd(mp: &Map, hd: &Head, lab: &[usize], b: &mut Buf, g: &mut Grad) -> (f64, usize, usize) {
    let (d, f, s) = (mp.d, mp.f, mp.s);
    let m = lab.len();
    forward(mp, hd, m, b);
    let nv = lab.iter().filter(|&&l| l != NONE).count();
    if nv == 0 { return (0.0, 0, 0); }
    let sc = 1.0 / nv as f32;
    let stats: Vec<(f64, usize)> = b.lg.par_chunks_mut(s).zip(lab.par_iter()).map(|(r, &l)| {
        if l == NONE { r.iter_mut().for_each(|x| *x = 0.0); return (0.0, 0); }
        let (mut mx, mut am) = (f32::NEG_INFINITY, 0);
        for (j, &x) in r.iter().enumerate() { if x > mx { mx = x; am = j; } }
        let mut sum = 0.0f32;
        for x in r.iter_mut() { *x = (*x - mx).exp(); sum += *x; }
        let inv = 1.0 / sum;
        let lp = (r[l] * inv).max(1e-30).ln();
        for x in r.iter_mut() { *x *= inv * sc; }
        r[l] -= sc;
        (-lp as f64, (am == l) as usize)
    }).collect();
    for r in b.lg.chunks(s) { g.bias.iter_mut().zip(r).for_each(|(a, x)| *a += x); }
    b.dh.resize(m * d, 0.0);
    gemm_nt(&b.lg, &hd.et, &mut b.dh, m, d, s, false);
    for r in b.dh.chunks(d) { g.mu_h.iter_mut().zip(r).for_each(|(a, x)| *a += x); }
    let mut t1 = std::mem::take(&mut b.t1);
    let mut t2 = std::mem::take(&mut b.t2);
    let mut t3 = std::mem::take(&mut b.t3);
    transpose(&b.dh, m, d, &mut t1);
    transpose(&b.z, m, f, &mut t2);
    gemm_nt(&t1, &t2, &mut g.wt, d, f, m, true);
    let hh = mp.hdim;
    if hh > 0 {
        transpose(&b.gm, m, hh, &mut t3);
        gemm_nt(&t1, &t3, &mut g.wd, d, hh, m, true);
        b.dg.resize(m * hh, 0.0);
        gemm_nt(&b.dh, &mp.wdt, &mut b.dg, m, hh, d, false);
        b.a.par_iter_mut().zip(b.u.par_iter_mut()).zip(b.dg.par_iter()).for_each(|((a, u), &g)| {
            let sg = sigm(*a);
            let da = g * *u * sg * (1.0 + *a * (1.0 - sg));
            *u = g * *a * sg;
            *a = da;
        });
        transpose(&b.a, m, hh, &mut t3);
        gemm_nt(&t3, &t2, &mut g.wg, hh, f, m, true);
        transpose(&b.u, m, hh, &mut t3);
        gemm_nt(&t3, &t2, &mut g.wu, hh, f, m, true);
    }
    b.t1 = t1; b.t2 = t2; b.t3 = t3;
    (stats.iter().map(|x| x.0).sum(), stats.iter().map(|x| x.1).sum(), nv)
}

/// Chains of length kmax drafted from every start t (input h[t-1], x[t]) of every
/// sequence, batched depth by depth.  Returns drafts[si][t] (empty where t < 1).
fn draft_all(emb: &Table, mp: &Map, hd: &Head, seqs: &[Seq], fe: &[Vec<u16>], kmax: usize) -> Vec<Vec<Vec<i32>>> {
    let d = mp.d;
    let fx = if mp.ctx { 0 } else { mp.f - 2 * d };
    let mut starts: Vec<(usize, usize)> = Vec::new();
    for (si, s) in seqs.iter().enumerate() {
        for t in s.rs.max(1) - 1..s.toks.len() { if t >= 1 { starts.push((si, t)); } }
    }
    let n = starts.len();
    let mut out: Vec<Vec<Vec<i32>>> = seqs.iter().map(|s| vec![Vec::new(); s.toks.len()]).collect();
    let mut hcur = vec![0f32; n * d];
    hcur.par_chunks_mut(d).zip(starts.par_iter()).for_each(|(o, &(si, t))| {
        for (i, x) in o.iter_mut().enumerate() { *x = f32_of(seqs[si].h[(t - 1) * d + i]); }
    });
    let mut ycur: Vec<usize> = starts.iter().map(|&(si, t)| seqs[si].toks[t] as usize).collect();
    let (mut hp1, mut hp2, mut yp) = if mp.ctx { root_ctx(seqs, &starts, d) } else { (Vec::new(), Vec::new(), Vec::new()) };
    let mut b = Buf::default();
    let bs = 1024;
    for k in 0..kmax {
        let mut hn = vec![0f32; n * d];
        let mut yn = vec![0usize; n];
        for c0 in (0..n).step_by(bs) {
            let m = (n - c0).min(bs);
            let m4 = m.div_ceil(4) * 4;
            let mut hs = hcur[c0 * d..(c0 + m) * d].to_vec();
            let mut ys = ycur[c0..c0 + m].to_vec();
            hs.resize(m4 * d, 0.0);
            ys.resize(m4, 0);
            let at: Vec<(usize, usize)> = starts[c0..c0 + m].iter().map(|&(si, t)| (si, t - 1)).collect();
            let fs = if mp.ctx { Some(ctx_rows(emb, d, &hp1[c0 * d..(c0 + m) * d], &hp2[c0 * d..(c0 + m) * d], &yp[c0..c0 + m], m4)) }
                else if k == 0 && fx > 0 { Some(gather_f(fe, fx, &at, m4)) } else { None };
            build_z(emb, mp, &hs, &ys, fs.as_deref(), &mut b.z);
            forward(mp, hd, m4, &mut b);
            hn[c0 * d..(c0 + m) * d].copy_from_slice(&b.h[..m * d]);
            let am: Vec<usize> = b.lg[..m * mp.s].par_chunks(mp.s).map(|r| {
                let (mut mx, mut a) = (f32::NEG_INFINITY, 0);
                for (j, &x) in r.iter().enumerate() { if x > mx { mx = x; a = j; } }
                hd.ids[a]
            }).collect();
            yn[c0..c0 + m].copy_from_slice(&am);
        }
        for (i, &(si, t)) in starts.iter().enumerate() { out[si][t].push(yn[i] as i32); }
        if mp.ctx { hp2 = std::mem::take(&mut hp1); hp1 = std::mem::take(&mut hcur); yp = std::mem::take(&mut ycur); }
        hcur = hn;
        ycur = yn;
    }
    out
}

/// Teacher-forced drafter chains: from every start t, feed the TRUE greedy
/// tokens (y_0 = x_t, y_j = g[t+j-1]) and record the drafter's rank of the true
/// next token g[t+j] at each depth (255 = not in sub-vocab / off-path).  Along
/// the true path a tree node's drafter context is exactly this, so these ranks
/// score any static tree exactly.
fn ranks_tf(emb: &Table, mp: &Map, hd: &Head, seqs: &[Seq], fe: &[Vec<u16>], kmax: usize) -> Vec<Vec<Vec<u8>>> {
    let d = mp.d;
    let fx = if mp.ctx { 0 } else { mp.f - 2 * d };
    let mut starts: Vec<(usize, usize)> = Vec::new();
    for (si, s) in seqs.iter().enumerate() {
        for t in s.rs.max(1) - 1..s.toks.len() { if t >= 1 { starts.push((si, t)); } }
    }
    let n = starts.len();
    let mut out: Vec<Vec<Vec<u8>>> = seqs.iter().map(|s| vec![Vec::new(); s.toks.len()]).collect();
    let mut alive = vec![true; n];
    let mut hcur = vec![0f32; n * d];
    hcur.par_chunks_mut(d).zip(starts.par_iter()).for_each(|(o, &(si, t))| {
        for (i, x) in o.iter_mut().enumerate() { *x = f32_of(seqs[si].h[(t - 1) * d + i]); }
    });
    let (mut hp1, mut hp2, mut yp) = if mp.ctx { root_ctx(seqs, &starts, d) } else { (Vec::new(), Vec::new(), Vec::new()) };
    let mut b = Buf::default();
    let bs = 1024;
    for j in 0..kmax {
        let ys: Vec<usize> = starts.iter().map(|&(si, t)| {
            let s = &seqs[si];
            if j == 0 { s.toks[t] as usize } else { s.g[(t + j - 1).min(s.toks.len() - 1)] as usize }
        }).collect();
        let mut hn = vec![0f32; n * d];
        let mut rk = vec![255u8; n];
        for c0 in (0..n).step_by(bs) {
            let m = (n - c0).min(bs);
            let m4 = m.div_ceil(4) * 4;
            let mut hs = hcur[c0 * d..(c0 + m) * d].to_vec();
            let mut yb = ys[c0..c0 + m].to_vec();
            hs.resize(m4 * d, 0.0);
            yb.resize(m4, 0);
            let at: Vec<(usize, usize)> = starts[c0..c0 + m].iter().map(|&(si, t)| (si, t - 1)).collect();
            let fs = if mp.ctx { Some(ctx_rows(emb, d, &hp1[c0 * d..(c0 + m) * d], &hp2[c0 * d..(c0 + m) * d], &yp[c0..c0 + m], m4)) }
                else if j == 0 && fx > 0 { Some(gather_f(fe, fx, &at, m4)) } else { None };
            build_z(emb, mp, &hs, &yb, fs.as_deref(), &mut b.z);
            forward(mp, hd, m4, &mut b);
            hn[c0 * d..(c0 + m) * d].copy_from_slice(&b.h[..m * d]);
            let r: Vec<u8> = b.lg[..m * mp.s].par_chunks(mp.s).enumerate().map(|(i, row)| {
                let (si, t) = starts[c0 + i];
                let s = &seqs[si];
                // draft j is for position t+1+j; the target emits g[t+j]
                if t + 1 + j >= s.toks.len() || s.toks[t + 1 + j] != s.g[t + j] { return 255; }
                let l = hd.of[s.g[t + j] as usize];
                if l == NONE { return 255; }
                let v = row[l];
                row.iter().filter(|&&x| x > v).count().min(254) as u8
            }).collect();
            rk[c0..c0 + m].copy_from_slice(&r);
        }
        for i in 0..n {
            if !alive[i] { continue; }
            let (si, t) = starts[i];
            if rk[i] == 255 { alive[i] = false; }
            out[si][t].push(rk[i]);
        }
        if mp.ctx { hp2 = std::mem::take(&mut hp1); hp1 = std::mem::take(&mut hcur); yp = ys; }
        hcur = hn;
    }
    out
}

/// Optimal static tree with `nodes` draft nodes for the rank-paths of the given
/// sequences: the most frequent rank-prefixes (counts are monotone along a
/// prefix, so the greedy pick is prefix-closed and optimal on the fit set).
fn fit_tree(rk: &[Vec<Vec<u8>>], fit: &[usize], nodes: usize) -> HashSet<Vec<u8>> {
    let mut cnt: HashMap<Vec<u8>, usize> = HashMap::new();
    for &si in fit {
        for r in &rk[si] {
            for j in 1..=r.len() {
                if r[j - 1] == 255 { break; }
                *cnt.entry(r[..j].to_vec()).or_insert(0) += 1;
            }
        }
    }
    let mut v: Vec<(Vec<u8>, usize)> = cnt.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.len().cmp(&b.0.len())).then(a.0.cmp(&b.0)));
    let mut t: HashSet<Vec<u8>> = HashSet::new();
    for (p, _) in v {
        if t.len() >= nodes { break; }
        if p.len() == 1 || t.contains(&p[..p.len() - 1]) { t.insert(p); }
    }
    t
}

/// GB one decode pass spends running the drafter for `steps` sequential steps
/// (bf16 weights; the rows of one tree level share a single read of the weights).
/// Step 0 reads all f input columns; later steps only [ĥ ; e] (feature slots are 0),
/// except with context features, which every step uses.
fn draft_gb(mp: &Map, steps: usize) -> f64 {
    if steps == 0 { return 0.0; }
    let (d, f, s, hh) = (mp.d as f64, mp.f as f64, mp.s as f64, mp.hdim as f64);
    let step = |fin: f64| 2.0 * (d * fin + s * d + hh * (2.0 * fin + d) + s + d);
    let later = if mp.ctx { f } else { 2.0 * d };
    (step(f) + (steps - 1) as f64 * step(later)) / 1e9
}

/// Decode-stepping simulation with a static tree (like e23 simulate).
fn tree_sim(seqs: &[Seq], rk: &[Vec<Vec<u8>>], sis: &[usize], tree: &HashSet<Vec<u8>>) -> (usize, usize) {
    let (mut passes, mut produced) = (0, 0);
    for &si in sis {
        let s = &seqs[si];
        let tn = s.toks.len();
        let mut t = s.rs.max(1) - 1;
        while t + 1 < tn {
            // rk[si][t] is empty where no draft exists (t = 0): the pass then drafts nothing
            let r = &rk[si][t];
            let mut a = 0;
            while a < r.len() && t + 1 + a < tn && r[a] != 255 && tree.contains(&r[..=a]) { a += 1; }
            passes += 1;
            let adv = (a + 1).min(tn - 1 - t);
            produced += adv;
            t += adv;
        }
    }
    (passes, produced)
}

/// One best-first tree per start: rank of each true-path prefix in the ranked top-k node
/// list (255 = not in the tree / off-path), and dp[i] = max depth of ranked[..=i].
#[derive(Default, Clone)]
struct BfOut { idx: Vec<u8>, dp: Vec<u8> }

#[derive(Clone, Copy)]
struct EN { lp: f32, par: u32, tok: u32, dep: u8, hin: u32, hp1: u32, hp2: u32, yp: u32, hout: u32 }

/// Top k of log-softmax(row / tau): (sub-vocab column, log-prob).
fn topk_lp(row: &[f32], k: usize, tau: f32) -> Vec<(u32, f32)> {
    let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let lse = mx / tau + row.iter().map(|&x| ((x - mx) / tau).exp()).sum::<f32>().ln();
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    for (j, &x) in row.iter().enumerate() {
        if top.len() == k && x <= top[k - 1].1 { continue; }
        let pos = top.iter().position(|e| x > e.1).unwrap_or(top.len());
        top.insert(pos, (j as u32, x));
        top.truncate(k);
    }
    top.into_iter().map(|(j, x)| (j, x / tau - lse)).collect()
}

/// Best-first dynamic tree (as in the 0.6B e8/e10 engine): from every start t keep the
/// k drafted nodes with the highest path log-prob under the drafter (softmax at tau).
/// Path log-prob falls along a path, so the top-k set is prefix-closed; selected nodes
/// are expanded in batched rounds until every selected node's children are known,
/// which makes the set exact.  The first n-1 of the ranked list = the best tree of n-1 nodes.
fn best_first(emb: &Table, mp: &Map, hd: &Head, seqs: &[Seq], fe: &[Vec<u16>], k: usize, tau: f32) -> Vec<Vec<BfOut>> {
    const NX: u32 = u32::MAX;
    let d = mp.d;
    let fx = if mp.ctx { 0 } else { mp.f - 2 * d };
    let mut starts: Vec<(usize, usize)> = Vec::new();
    for (si, s) in seqs.iter().enumerate() {
        for t in s.rs.max(1) - 1..s.toks.len() { if t >= 1 { starts.push((si, t)); } }
    }
    let mut out: Vec<Vec<BfOut>> = seqs.iter().map(|s| vec![BfOut::default(); s.toks.len()]).collect();
    let mut b = Buf::default();
    let rank = |nodes: &[EN]| -> Vec<usize> {
        let mut v: Vec<usize> = (1..nodes.len()).collect();
        v.sort_by(|&a, &c| nodes[c].lp.partial_cmp(&nodes[a].lp).unwrap().then(nodes[a].dep.cmp(&nodes[c].dep)).then(a.cmp(&c)));
        v.truncate(k);
        v
    };
    for chunk in starts.chunks(512) {
        let cn = chunk.len();
        // pool rows: per start h_{t-1}, h_{t-2}, h_{t-3}, then every expansion's ĥ
        let mut pool = vec![0f32; cn * 3 * d];
        pool.par_chunks_mut(3 * d).zip(chunk.par_iter()).for_each(|(r, &(si, t))| {
            hrow(&seqs[si], t - 1, d, &mut r[..d]);
            hrow(&seqs[si], t.saturating_sub(2), d, &mut r[d..2 * d]);
            hrow(&seqs[si], t.saturating_sub(3), d, &mut r[2 * d..]);
        });
        let mut nodes: Vec<Vec<EN>> = chunk.iter().enumerate().map(|(c, &(si, t))| {
            let c = c as u32;
            vec![EN { lp: 0.0, par: NX, tok: seqs[si].toks[t] as u32, dep: 0, hin: 3 * c, hp1: 3 * c + 1, hp2: 3 * c + 2,
                yp: seqs[si].toks[t - 1] as u32, hout: NX }]
        }).collect();
        let mut todo: Vec<(usize, usize)> = (0..cn).map(|c| (c, 0)).collect();
        let mut round = 0;
        while !todo.is_empty() {
            for bt in todo.chunks(1024) {
                let m = bt.len();
                let m4 = m.div_ceil(4) * 4;
                let mut hs = vec![0f32; m4 * d];
                hs.par_chunks_mut(d).zip(bt.par_iter()).for_each(|(o, &(c, v))| {
                    let r = nodes[c][v].hin as usize;
                    o.copy_from_slice(&pool[r * d..(r + 1) * d]);
                });
                let mut ys: Vec<usize> = bt.iter().map(|&(c, v)| nodes[c][v].tok as usize).collect();
                ys.resize(m4, 0);
                let fs = if mp.ctx {
                    let mut h1 = vec![0f32; m * d];
                    let mut h2 = vec![0f32; m * d];
                    h1.par_chunks_mut(d).zip(h2.par_chunks_mut(d)).zip(bt.par_iter()).for_each(|((a, z), &(c, v))| {
                        let (r1, r2) = (nodes[c][v].hp1 as usize, nodes[c][v].hp2 as usize);
                        a.copy_from_slice(&pool[r1 * d..(r1 + 1) * d]);
                        z.copy_from_slice(&pool[r2 * d..(r2 + 1) * d]);
                    });
                    let yp: Vec<usize> = bt.iter().map(|&(c, v)| nodes[c][v].yp as usize).collect();
                    Some(ctx_rows(emb, d, &h1, &h2, &yp, m4))
                } else if round == 0 && fx > 0 {
                    let at: Vec<(usize, usize)> = bt.iter().map(|&(c, _)| (chunk[c].0, chunk[c].1 - 1)).collect();
                    Some(gather_f(fe, fx, &at, m4))
                } else { None };
                build_z(emb, mp, &hs, &ys, fs.as_deref(), &mut b.z);
                forward(mp, hd, m4, &mut b);
                let kids: Vec<Vec<(u32, f32)>> = b.lg[..m * mp.s].par_chunks(mp.s).map(|r| topk_lp(r, k, tau)).collect();
                let base = (pool.len() / d) as u32;
                pool.extend_from_slice(&b.h[..m * d]);
                for (i, &(c, v)) in bt.iter().enumerate() {
                    let p = nodes[c][v];
                    let hout = base + i as u32;
                    nodes[c][v].hout = hout;
                    if p.dep as usize >= k { continue; }
                    for &(j, l) in &kids[i] {
                        nodes[c].push(EN { lp: p.lp + l, par: v as u32, tok: hd.ids[j as usize] as u32, dep: p.dep + 1,
                            hin: hout, hp1: p.hin, hp2: p.hp1, yp: p.tok, hout: NX });
                    }
                }
            }
            round += 1;
            todo = nodes.par_iter().enumerate().flat_map_iter(|(c, ns)| {
                rank(ns).into_iter().filter(|&v| ns[v].hout == NX && (ns[v].dep as usize) < k).map(move |v| (c, v)).collect::<Vec<_>>()
            }).collect();
        }
        let res: Vec<BfOut> = nodes.par_iter().zip(chunk.par_iter()).map(|(ns, &(si, t))| {
            let s = &seqs[si];
            let rk = rank(ns);
            let mut pos = vec![u8::MAX; ns.len()];
            for (r, &v) in rk.iter().enumerate() { pos[v] = r as u8; }
            let mut dp = Vec::with_capacity(rk.len());
            let mut mx = 0u8;
            for &v in &rk { mx = mx.max(ns[v].dep); dp.push(mx); }
            let mut idx = Vec::new();
            let mut cur = 0usize;
            for j in 0..k {
                // draft j is for position t+1+j; the target emits g[t+j]
                if t + 1 + j >= s.toks.len() || s.toks[t + 1 + j] != s.g[t + j] { idx.push(255); break; }
                let want = s.g[t + j] as u32;
                match rk.iter().find(|&&v| ns[v].par as usize == cur && ns[v].tok == want) {
                    Some(&v) => { idx.push(pos[v]); cur = v; }
                    None => { idx.push(255); break; }
                }
            }
            BfOut { idx, dp }
        }).collect();
        for (o, &(si, t)) in res.into_iter().zip(chunk) { out[si][t] = o; }
    }
    out
}

/// Decode-stepping simulation with the best-first tree of n-1 nodes; the drafter runs one
/// batched step per tree level.  Returns (passes, produced, GB read).
fn bf_sim(seqs: &[Seq], bf: &[Vec<BfOut>], mp: &Map, n: usize) -> (usize, usize, f64) {
    let (mut passes, mut produced, mut gb) = (0, 0, 0.0f64);
    for (si, s) in seqs.iter().enumerate() {
        let tn = s.toks.len();
        let mut t = s.rs.max(1) - 1;
        while t + 1 < tn {
            let o = &bf[si][t];
            let a = o.idx.iter().take_while(|&&r| (r as usize) < n - 1).count();
            let levels = if n >= 2 { o.dp.get(n - 2).copied().unwrap_or(0) as usize } else { 0 };
            passes += 1;
            gb += pass_gb(n) + draft_gb(mp, levels);
            let adv = (a + 1).min(tn - 1 - t);
            produced += adv;
            t += adv;
        }
    }
    (passes, produced, gb)
}

struct Pre { name: String, d: Vec<Vec<Vec<i32>>> }
impl Drafter for Pre {
    fn name(&self) -> String { self.name.clone() }
    fn draft(&self, si: usize, _x: &[i32], t: usize, k: usize) -> Vec<i32> {
        let c = &self.d[si][t];
        c[..k.min(c.len())].to_vec()
    }
}

/// Exact per-depth chain acceptance on the eval set: P(d_k ok | d_1..d_{k-1} ok).
fn chain_profile(seqs: &[Seq], dr: &Pre, kmax: usize) -> Vec<f64> {
    let mut ok = vec![0usize; kmax];
    let mut tot = vec![0usize; kmax];
    for (si, s) in seqs.iter().enumerate() {
        // same starts as simulate: the first pass at rs-1 (end of prompt), then any
        // response position the greedy text reaches
        for t in s.rs.max(2) - 1..s.toks.len().saturating_sub(1) {
            if t >= s.rs && s.toks[t] != s.g[t - 1] { continue; }
            let c = &dr.d[si][t];
            for k in 0..kmax.min(c.len()) {
                if t + 1 + k >= s.toks.len() || s.toks[t + 1 + k] != s.g[t + k] { break; }
                tot[k] += 1;
                if c[k] == s.g[t + k] { ok[k] += 1; } else { break; }
            }
        }
    }
    (0..kmax).map(|k| ok[k] as f64 / tot[k].max(1) as f64).collect()
}

/// Read a map saved by E24_SAVE ("E24N", or "E24C" = context features): (map, sub-vocab ids, layers).
fn load_map(path: &str) -> io::Result<(Map, Vec<usize>, Vec<usize>)> {
    let b = std::fs::read(path)?;
    let ctx = match &b[..4] { b"E24N" => false, b"E24C" => true, _ => return Err(io::Error::other(format!("{path}: not an E24 map"))) };
    let mut o = 4;
    let mut u = || { let v = u64::from_le_bytes(b[o..o + 8].try_into().unwrap()) as usize; o += 8; v };
    let (f, d, s, hdim, nf) = (u(), u(), u(), u(), u());
    let layers: Vec<usize> = (0..nf).map(|_| u()).collect();
    let mut fl = |n: usize| -> Vec<f32> {
        let v = b[o..o + 4 * n].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        o += 4 * n;
        v
    };
    let (mu_z, inv_sd, mu_h, wt) = (fl(f), fl(f), fl(d), fl(d * f));
    let (wg, wu, wd, bias) = (fl(hdim * f), fl(hdim * f), fl(d * hdim), fl(s));
    let ids: Vec<usize> = b[o..o + 4 * s].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()) as usize).collect();
    assert_eq!(o + 4 * s, b.len(), "{path}: trailing bytes");
    let mut wdt = Vec::new();
    transpose(&wd, d, hdim, &mut wdt);
    Ok((Map { d, f, s, hdim, ctx, mu_z, inv_sd, wt, mu_h, bias, wg, wu, wd, wdt }, ids, layers))
}

pub fn run(eval_label: &str, train_labels: &str) -> io::Result<()> {
    let t0 = Instant::now();
    let (d, ev) = e23_alpha::load(eval_label)?;
    let use_feat = env("E24_FEAT", 0.0) > 0.0;
    let loaded = match std::env::var("E24_LOAD") { Ok(p) => Some(load_map(&p)?), Err(_) => None };
    let loaded_any = loaded.is_some();
    let use_ctx = match &loaded { Some(l) => l.0.ctx, None => env("E24_CTX", 0.0) > 0.0 };
    assert!(!(use_ctx && use_feat), "E24_CTX and E24_FEAT are exclusive");
    let mut layers: Vec<usize> = Vec::new();
    let mut load_fe = |label: &str, n: usize| -> io::Result<Vec<Vec<u16>>> {
        if !use_feat { return Ok(vec![Vec::new(); n]); }
        let (ls, fe) = e23_alpha::load_feats(label)?;
        if layers.is_empty() { layers = ls.clone(); }
        assert_eq!(ls, layers, "feature layers differ across caches");
        assert_eq!(fe.len(), n);
        Ok(fe)
    };
    let fev = load_fe(eval_label, ev.len())?;
    let mut tr: Vec<Seq> = Vec::new();
    let mut ftr: Vec<Vec<u16>> = Vec::new();
    for l in train_labels.split(',').filter(|s| !s.is_empty()) {
        let (d2, s) = e23_alpha::load(l)?;
        assert_eq!(d2, d);
        ftr.extend(load_fe(l, s.len())?);
        tr.extend(s);
    }
    let lfx = layers.len() * d;
    for (x, fe) in tr.iter().zip(&ftr).chain(ev.iter().zip(&fev)) { if lfx > 0 { assert_eq!(fe.len(), x.toks.len() * lfx); } }
    let fx = if use_ctx { 3 * d } else { lfx };
    let f = 2 * d + fx;
    if lfx > 0 { println!("  mid-layer features at depth 1: block inputs of layers {layers:?}"); }
    if use_ctx { println!("  context features at every depth: [h_in prev step ; h_in 2 steps back ; e(prev input token)]"); }
    if let Some((m, _, ls)) = &loaded {
        assert_eq!((m.d, m.f), (d, f), "loaded map does not fit these inputs");
        assert_eq!(ls, &layers, "loaded map feature layers differ");
        println!("  loaded map {} (f {} s {} H {} ctx {})", std::env::var("E24_LOAD").unwrap(), m.f, m.s, m.hdim, m.ctx);
    }
    let nsub = env("E24_SUB", 16384.0) as usize;
    let epochs = env("E24_EPOCHS", 4.0) as usize;
    let lr0 = env("E24_LR", 1e-3) as f32;
    let bs = (env("E24_BATCH", 512.0) as usize / 16).max(1) * 16;
    let depths = env("E24_DEPTH", 3.0) as usize;
    let kmax = env("E24_KMAX", 15.0) as usize;
    let hdim = (env("E24_HID", 0.0) as usize).div_ceil(256) * 256;
    let emb = Table::load("target/research-cache/q4_embd.f16", d)?;
    let head_all = Table::load("target/research-cache/q4_head.f16", d)?;
    let vocab = emb.raw.len() / d;
    println!("E24 drafter | eval {eval_label} ({} seqs) | train {train_labels} ({} seqs) | d {d} vocab {vocab} sub {nsub} H {hdim} | epochs {epochs} lr {lr0} batch {bs} depths {depths}",
        ev.len(), tr.len());

    // self-check: frozen head reproduces the CPU argmax from result_norm
    {
        let s = &ev[0];
        let mut agree = 0;
        let np = 64.min(s.toks.len());
        let mut row = vec![0f32; d];
        for t in 0..np {
            let h: Vec<f32> = (0..d).map(|i| f32_of(s.h[t * d + i])).collect();
            let best = (0..vocab).into_par_iter().map(|v| {
                let mut r = vec![0f32; d];
                head_all.row(v, &mut r);
                (r.iter().zip(&h).map(|(a, b)| a * b).sum::<f32>(), v)
            }).reduce(|| (f32::NEG_INFINITY, 0), |a, b| if a.0 >= b.0 { a } else { b });
            if best.1 as i32 == s.g[t] { agree += 1; }
            let _ = &mut row;
        }
        println!("  head self-check: argmax(H·h_bf16) == CPU argmax on {agree}/{np} positions");
    }

    // sub-vocabulary: most frequent target argmax labels in train
    let mut ids: Vec<usize> = match &loaded {
        Some((_, ids, _)) => ids.clone(),
        None => {
            let mut cnt = vec![0u32; vocab];
            for s in &tr { for t in s.rs.max(1) - 1..s.toks.len() { cnt[s.g[t] as usize] += 1; } }
            let mut ids: Vec<usize> = (0..vocab).filter(|&t| cnt[t] > 0).collect();
            ids.sort_by(|&a, &b| cnt[b].cmp(&cnt[a]).then(a.cmp(&b)));
            ids.truncate(nsub);
            ids
        }
    };
    let s = ids.len() / 16 * 16;
    assert!(s >= 16, "sub-vocab has {} labels: need at least 16 distinct train labels", ids.len());
    ids.truncate(s);
    let mut of = vec![NONE; vocab];
    for (j, &t) in ids.iter().enumerate() { of[t] = j; }
    let mut e = vec![0f32; s * d];
    e.par_chunks_mut(d).zip(ids.par_iter()).for_each(|(r, &t)| head_all.row(t, r));
    drop(head_all);
    let mut et = Vec::new();
    transpose(&e, s, d, &mut et);
    let hd = Head { e, et, ids, of };
    let cov = |ss: &[Seq]| {
        let (mut a, mut b) = (0usize, 0usize);
        for x in ss { for t in x.rs.max(1) - 1..x.toks.len() { b += 1; if hd.of[x.g[t] as usize] != NONE { a += 1; } } }
        a as f64 / b as f64
    };
    println!("  sub-vocab {s}: label coverage train {:.4} eval {:.4}", cov(&tr), cov(&ev));

    // samples: (seq, p) with input [h_p ; x_{p+1}], label g[p+1]; on-path only
    let mut samp: Vec<(u32, u32)> = Vec::new();
    for (si, x) in tr.iter().enumerate() {
        for p in x.rs.saturating_sub(1)..x.toks.len().saturating_sub(2) {
            if x.toks[p + 1] == x.g[p] { samp.push((si as u32, p as u32)); }
        }
    }
    let mut mp = if let Some((m, _, _)) = loaded { m } else {
    // standardization from a sample of train inputs
    let mut mu_z = vec![0f64; f];
    let mut m2 = vec![0f64; f];
    let ns = samp.len().min(50_000);
    let stride = (samp.len() / ns).max(1);
    let mut zr = vec![0f32; f];
    let mut cntz = 0usize;
    for &(si, p) in samp.iter().step_by(stride) {
        let x = &tr[si as usize];
        let p = p as usize;
        for i in 0..d { zr[i] = f32_of(x.h[p * d + i]); }
        emb.row(x.toks[p + 1] as usize, &mut zr[d..2 * d]);
        if use_ctx {
            hrow(x, p.saturating_sub(1), d, &mut zr[2 * d..3 * d]);
            hrow(x, p.saturating_sub(2), d, &mut zr[3 * d..4 * d]);
            emb.row(x.toks[p] as usize, &mut zr[4 * d..5 * d]);
        } else {
            for i in 0..fx { zr[2 * d + i] = f32_of(ftr[si as usize][p * fx + i]); }
        }
        for i in 0..f { mu_z[i] += zr[i] as f64; m2[i] += (zr[i] as f64).powi(2); }
        cntz += 1;
    }
    let mu_zf: Vec<f32> = mu_z.iter().map(|v| (v / cntz as f64) as f32).collect();
    let inv_sd: Vec<f32> = (0..f).map(|i| { let m = mu_z[i] / cntz as f64; let v = (m2[i] / cntz as f64 - m * m).max(1e-12); (1.0 / v.sqrt()) as f32 }).collect();
    // init: Wᵀ = 0 on e, identity-like on h (ĥ starts as h_{t-1} itself), mu_h = 0
    let mut wt = vec![0f32; d * f];
    for i in 0..d { wt[i * f + i] = 1.0 / inv_sd[i]; }
    let mut mu_h = vec![0f32; d];
    for i in 0..d { mu_h[i] = mu_zf[i]; }
    let mut rng = 0x2545f4914f6cdd1du64;
    let mut gauss = || {
        let mut uni = || { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; ((rng >> 11) as f64 + 0.5) / (1u64 << 53) as f64 };
        let (u1, u2) = (uni(), uni());
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    };
    let sc = 1.0 / (f as f32).sqrt();
    let wg: Vec<f32> = (0..hdim * f).map(|_| gauss() * sc).collect();
    let wu: Vec<f32> = (0..hdim * f).map(|_| gauss() * sc).collect();
    Map { d, f, s, hdim, ctx: use_ctx, mu_z: mu_zf, inv_sd, wt, mu_h, bias: vec![0.0; s], wg, wu, wd: vec![0.0; d * hdim], wdt: vec![0.0; hdim * d] }
    };
    let hdim = mp.hdim;
    println!("  {} train samples | setup {:.0}s", samp.len(), t0.elapsed().as_secs_f64());

    let taus: Vec<f32> = std::env::var("E24_TAU").unwrap_or("1".into()).split(',').filter_map(|x| x.trim().parse().ok()).collect();
    let evaluate = |mp: &Map, tag: &str| {
        let te = Instant::now();
        let dr = Pre { name: format!("e24 {tag}"), d: draft_all(&emb, mp, &hd, &ev, &fev, kmax) };
        let prof = chain_profile(&ev, &dr, kmax);
        print!("  {tag:<10} chain acc by depth:");
        for (k, a) in prof.iter().enumerate().take(8) { print!(" d{} {:.3}", k + 1, a); }
        println!("  ({:.1}s)", te.elapsed().as_secs_f64());
        // tok/s from the bytes model, with the drafter's own weight reads added per pass
        let mut best = (0.0f64, 0usize, 0.0f64, 0.0f64);
        let mut line = String::new();
        for &n in &[2usize, 3, 4, 5, 6, 8, 10, 12, 16] {
            if n - 1 > kmax { break; }
            let sm = e23_alpha::simulate(&ev, &dr, n);
            let e = sm.produced as f64 / sm.passes as f64;
            let tps = e * 62.7 / (pass_gb(n) + draft_gb(mp, n - 1));
            line += &format!(" N={n}: E {e:.2} {tps:.1}t/s |");
            if tps > best.0 { best = (tps, n, e, e * 62.7 / pass_gb(n)); }
        }
        println!("             {line}");
        println!("             best N={} E {:.3} -> {:.1} tok/s incl. drafter bf16 reads ({:.1} without)", best.1, best.2, best.0, best.3);
        // static tree, fitted on one half of the eval seqs and scored on the other
        let rk = ranks_tf(&emb, mp, &hd, &ev, &fev, kmax);
        let even: Vec<usize> = (0..ev.len()).step_by(2).collect();
        let odd: Vec<usize> = (1..ev.len()).step_by(2).collect();
        let mut tbest = (0.0f64, 0usize, 0.0f64, 0.0f64, 0usize);
        let mut line = String::new();
        for &n in &[4usize, 6, 8, 10, 12, 16] {
            let (mut p, mut q, mut gb, mut dep) = (0, 0, 0.0f64, 0usize);
            for (fit, test) in [(&even, &odd), (&odd, &even)] {
                let tree = fit_tree(&rk, fit, n - 1);
                // the drafter runs one batched step per tree level
                let levels = tree.iter().map(|x| x.len()).max().unwrap_or(0);
                let (a, b) = tree_sim(&ev, &rk, test, &tree);
                p += a; q += b;
                gb += a as f64 * (pass_gb(n) + draft_gb(mp, levels));
                dep = dep.max(levels);
            }
            let e = q as f64 / p as f64;
            let tps = q as f64 * 62.7 / gb;
            line += &format!(" N={n}: E {e:.2} {tps:.1}t/s |");
            if tps > tbest.0 { tbest = (tps, n, e, e * 62.7 / pass_gb(n), dep); }
        }
        println!("    tree    {line}");
        println!("             tree best N={} E {:.3} depth {} -> {:.1} tok/s incl. drafter ({:.1} without; split-half fitted static tree)", tbest.1, tbest.2, tbest.4, tbest.0, tbest.3);
        // best-first dynamic tree (no fitting: scored on all eval seqs)
        for &tau in &taus {
            let tb = Instant::now();
            let bf = best_first(&emb, mp, &hd, &ev, &fev, 15.min(kmax), tau);
            let mut bbest = (0.0f64, 0usize, 0.0f64, 0.0f64);
            let mut line = String::new();
            for &n in &[2usize, 3, 4, 5, 6, 8, 10, 12, 16] {
                if n - 1 > 15.min(kmax) { break; }
                let (p, q, gb) = bf_sim(&ev, &bf, mp, n);
                let e = q as f64 / p as f64;
                let tps = q as f64 * 62.7 / gb;
                line += &format!(" N={n}: E {e:.2} {tps:.1}t/s |");
                if tps > bbest.0 { bbest = (tps, n, e, e * 62.7 / pass_gb(n)); }
            }
            println!("    bf t{tau:<4}{line}");
            println!("             best-first best N={} E {:.3} -> {:.1} tok/s incl. drafter ({:.1} without) ({:.1}s)", bbest.1, bbest.2, bbest.0, bbest.3, tb.elapsed().as_secs_f64());
        }
        io::stdout().flush().ok();
    };
    evaluate(&mp, if loaded_any { "loaded" } else { "init" });

    let zero = |hh: usize| Grad { wt: vec![0.0; d * f], mu_h: vec![0.0; d], bias: vec![0.0; s], wg: vec![0.0; hh * f], wu: vec![0.0; hh * f], wd: vec![0.0; d * hh] };
    let mut g = zero(hdim);
    let mut b = Buf::default();
    let (mut aw, mut am_, mut ab) = (Adam::new(d * f), Adam::new(d), Adam::new(s));
    let (mut ag, mut au, mut ad) = (Adam::new(hdim * f), Adam::new(hdim * f), Adam::new(d * hdim));
    let lr_mlp = env("E24_LR_MLP", 1e-4) as f32;
    let wdecay = env("E24_WD", 0.0) as f32;
    if wdecay > 0.0 { println!("  decoupled weight decay {wdecay}"); }
    let nb = samp.len() / bs;
    let total = (epochs * nb) as f32;
    let mut step = 0i32;
    let mut rng2 = 0x9e3779b97f4a7c15u64;
    for ep in 1..=epochs {
        let tep = Instant::now();
        for i in (1..samp.len()).rev() {
            rng2 ^= rng2 << 13; rng2 ^= rng2 >> 7; rng2 ^= rng2 << 17;
            samp.swap(i, (rng2 % (i as u64 + 1)) as usize);
        }
        let mut st = vec![(0.0f64, 0usize, 0usize); depths];
        for bi in 0..nb {
            let chunk = &samp[bi * bs..(bi + 1) * bs];
            for v in [&mut g.wt, &mut g.wg, &mut g.wu, &mut g.wd, &mut g.mu_h, &mut g.bias] { v.par_iter_mut().for_each(|x| *x = 0.0); }
            let mut hs = vec![0f32; bs * d];
            let mut ys = vec![0usize; bs];
            let mut lab = vec![NONE; bs];
            hs.par_chunks_mut(d).zip(chunk.par_iter()).for_each(|(o, &(si, p))| {
                let x = &tr[si as usize];
                for (i, v) in o.iter_mut().enumerate() { *v = f32_of(x.h[p as usize * d + i]); }
            });
            for (r, &(si, p)) in chunk.iter().enumerate() {
                let (x, p) = (&tr[si as usize], p as usize);
                ys[r] = x.toks[p + 1] as usize;
                lab[r] = hd.of[x.g[p + 1] as usize];
            }
            let at: Vec<(usize, usize)> = chunk.iter().map(|&(si, p)| (si as usize, p as usize)).collect();
            // context of the depth-1 input [h_p ; x_{p+1}]: h_{p-1}, h_{p-2}, x_p
            let (mut hp1, mut hp2, mut yp) = (Vec::new(), Vec::new(), Vec::new());
            if use_ctx {
                hp1 = vec![0f32; bs * d];
                hp2 = vec![0f32; bs * d];
                hp1.par_chunks_mut(d).zip(hp2.par_chunks_mut(d)).zip(chunk.par_iter()).for_each(|((a, z), &(si, p))| {
                    let (x, p) = (&tr[si as usize], p as usize);
                    hrow(x, p.saturating_sub(1), d, a);
                    hrow(x, p.saturating_sub(2), d, z);
                });
                yp = chunk.iter().map(|&(si, p)| tr[si as usize].toks[p as usize] as usize).collect();
            }
            let fs = if use_ctx { Some(ctx_rows(&emb, d, &hp1, &hp2, &yp, bs)) }
                else if lfx > 0 { Some(gather_f(&ftr, lfx, &at, bs)) } else { None };
            build_z(&emb, &mp, &hs, &ys, fs.as_deref(), &mut b.z);
            let r = fwd_bwd(&mp, &hd, &lab, &mut b, &mut g);
            st[0] = (st[0].0 + r.0, st[0].1 + r.1, st[0].2 + r.2);
            let (mut hin, mut yin) = (hs, ys);
            for dep in 2..=depths {
                let hs = b.h[..bs * d].to_vec();
                if use_ctx { hp2 = std::mem::replace(&mut hp1, hin); yp = yin; }
                let mut ys = vec![0usize; bs];
                let mut lab = vec![NONE; bs];
                for (r, &(si, p)) in chunk.iter().enumerate() {
                    let (x, p) = (&tr[si as usize], p as usize);
                    let ok = (1..dep).all(|j| p + 1 + j < x.toks.len() && x.toks[p + 1 + j] == x.g[p + j]);
                    ys[r] = x.g[(p + dep - 1).min(x.toks.len() - 1)] as usize;
                    if ok && p + dep < x.toks.len() { lab[r] = hd.of[x.g[p + dep] as usize]; }
                }
                let fs = if use_ctx { Some(ctx_rows(&emb, d, &hp1, &hp2, &yp, bs)) } else { None };
                build_z(&emb, &mp, &hs, &ys, fs.as_deref(), &mut b.z);
                let r = fwd_bwd(&mp, &hd, &lab, &mut b, &mut g);
                st[dep - 1] = (st[dep - 1].0 + r.0, st[dep - 1].1 + r.1, st[dep - 1].2 + r.2);
                hin = hs;
                yin = ys;
            }
            step += 1;
            let lr = lr0 * 0.5 * (1.0 + (std::f32::consts::PI * step as f32 / total).cos());
            if wdecay > 0.0 {
                let k = 1.0 - lr * wdecay;
                for v in [&mut mp.wt, &mut mp.wg, &mut mp.wu, &mut mp.wd] { v.par_iter_mut().for_each(|x| *x *= k); }
            }
            aw.step(&mut mp.wt, &g.wt, lr, step);
            am_.step(&mut mp.mu_h, &g.mu_h, lr, step);
            ab.step(&mut mp.bias, &g.bias, lr * 10.0, step);
            if hdim > 0 {
                let lm = lr * lr_mlp / lr0;
                ag.step(&mut mp.wg, &g.wg, lm, step);
                au.step(&mut mp.wu, &g.wu, lm, step);
                ad.step(&mut mp.wd, &g.wd, lm, step);
                transpose(&mp.wd, d, hdim, &mut mp.wdt);
            }
            if bi % 200 == 199 {
                eprintln!("    ep {ep} batch {}/{nb} d1 loss {:.3} acc {:.3} ({:.0}s)", bi + 1, st[0].0 / st[0].2.max(1) as f64, st[0].1 as f64 / st[0].2.max(1) as f64, tep.elapsed().as_secs_f64());
            }
        }
        let mut tl = String::new();
        for (k, x) in st.iter().enumerate() { if x.2 > 0 { tl += &format!(" d{} loss {:.3} acc {:.3}", k + 1, x.0 / x.2 as f64, x.1 as f64 / x.2 as f64); } }
        println!("  epoch {ep} train:{tl} | {:.0}s", tep.elapsed().as_secs_f64());
        evaluate(&mp, &format!("epoch {ep}"));
    }
    if let Ok(path) = std::env::var("E24_SAVE") {
        // "E24N" ("E24C" with context features): f, d, s, hdim, nf, layers[nf] (u64), then the f32 arrays and sub-vocab ids
        let mut buf: Vec<u8> = if mp.ctx { b"E24C".to_vec() } else { b"E24N".to_vec() };
        for v in [f, d, s, hdim, layers.len()].into_iter().chain(layers.iter().copied()) { buf.extend_from_slice(&(v as u64).to_le_bytes()); }
        for v in mp.mu_z.iter().chain(&mp.inv_sd).chain(&mp.mu_h).chain(&mp.wt).chain(&mp.wg).chain(&mp.wu).chain(&mp.wd).chain(&mp.bias) { buf.extend_from_slice(&v.to_le_bytes()); }
        for &t in &hd.ids { buf.extend_from_slice(&(t as u32).to_le_bytes()); }
        std::fs::write(&path, &buf)?;
        println!("  saved map to {path}");
    }
    Ok(())
}
