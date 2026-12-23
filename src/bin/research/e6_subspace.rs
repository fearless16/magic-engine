//! E6: activation subspace map -- "where do the inputs of each matmul actually live?"
//!
//! First-principles question: y = W h only ever sees h from the distribution the
//! model produces, so W only has to be right on that distribution's support.
//! For every layer and every matmul input site we estimate the second-moment
//! matrix S = E[h h^T] on a calibration set, eigendecompose it, and measure
//! on held-out text:
//!
//!   A. spectrum: how many directions hold 50/90/99/99.9% of the energy,
//!      out-of-sample energy captured by the top-k calib directions, and the
//!      error that dropping the rest causes in the *outputs* W h.
//!   B. function: replace h by its projection onto the top-k subspace inside
//!      the running model and score next-token top1 / KL against the reference.
//!   C. "neuron knows its outputs" in the right geometry: decide g_i = w_i.h < tau
//!      from a k-dim sketch (w_i projected onto the subspace) plus a bound on
//!      the part outside it; skip up/down reads for decided neurons and score
//!      the model.  Bytes are counted honestly (sketch + survivors).

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rayon::prelude::*;

use crate::model::{LAYER_SITES, Linear, Mat, Model, Probe, Site, dot, matmul, silu};
use crate::{Ctx, SEG_CAP, Score, compare, reference};

const NS: usize = 4;

const PROMPTS: [(&str, &str); 12] = [
    ("history", "Summarize the causes of the First World War in a few paragraphs."),
    ("story", "Write a short story about a lighthouse keeper who finds a strange bottle."),
    ("math", "Solve step by step: a train travels 240 km in 3 hours, then 180 km in 2 hours. What is its average speed?"),
    ("hinglish", "Mujhe Hinglish me samjhao ki bijli ka bill kaise kam karein."),
    ("recipe", "Give a simple recipe for vegetable biryani with steps."),
    ("sql", "Write an SQL query to find the top 5 customers by total order value, and explain it."),
    ("biology", "Explain how vaccines train the immune system."),
    ("python", "Write a Python function that merges two sorted lists, with comments."),
    ("econ", "What causes inflation, and how do central banks respond?"),
    ("email", "Write a polite email asking a professor for a deadline extension."),
    ("physics", "Explain Newton's three laws of motion with everyday examples."),
    ("dialog", "Write a short dialogue between two friends planning a trip to the mountains."),
];

// ---------------------------------------------------------------------------
// calibration set (disjoint from the eval segments)
// ---------------------------------------------------------------------------

fn collect_rs(dir: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(rd) = fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                collect_rs(&p, out);
            } else if p.extension().is_some_and(|x| x == "rs") {
                out.push(p);
            }
        }
    }
}

fn calib_set(ctx: &Ctx) -> Vec<Vec<usize>> {
    let mut out: Vec<Vec<usize>> = ctx.corpus.calib.iter().map(|s| s.tokens.clone()).collect();
    let root = &ctx.root;
    for f in ["README.md", "SPECULATIVE_DECODING.md"] {
        if let Ok(t) = fs::read_to_string(root.join(f)) {
            if let Ok(toks) = ctx.tok.encode(&t) {
                // README's first chunk is already calib_readme
                let skip = usize::from(f == "README.md");
                out.extend(toks.chunks(SEG_CAP).skip(skip).filter(|c| c.len() >= 32).map(|c| c.to_vec()));
            }
        }
    }
    let mut files = Vec::new();
    collect_rs(&root.join("src"), &mut files);
    files.sort();
    files.retain(|p| {
        let s = p.to_string_lossy().replace('\\', "/");
        !s.contains("/bin/research/") && !s.ends_with("ops/rope.rs") && !s.ends_with("ops/softmax.rs")
    });
    let mut n_code = 0;
    for p in &files {
        if n_code >= 14 {
            break;
        }
        if let Ok(t) = fs::read_to_string(p) {
            if let Ok(mut toks) = ctx.tok.encode(&t) {
                toks.truncate(SEG_CAP);
                if toks.len() >= 64 {
                    out.push(toks);
                    n_code += 1;
                }
            }
        }
    }
    for (key, prompt) in PROMPTS {
        match crate::generated(&ctx.model, &ctx.tok, root, key, prompt) {
            Ok((mut t, _)) => {
                t.truncate(SEG_CAP);
                out.push(t);
            }
            Err(e) => eprintln!("  generation {key} failed: {e}"),
        }
    }
    out
}

// ---------------------------------------------------------------------------
// probes
// ---------------------------------------------------------------------------

fn transpose(x: &Mat) -> Vec<f32> {
    let (r, c) = (x.rows, x.cols);
    let mut t = vec![0.0f32; r * c];
    t.par_chunks_mut(r).enumerate().for_each(|(j, col)| {
        for i in 0..r {
            col[i] = x.data[i * c + j];
        }
    });
    t
}

/// acc[i, j] += sum_t x[t, i] x[t, j] for j >= i (upper triangle).
fn syrk_upper(x: &Mat, acc: &mut [f64]) {
    let (t, w) = (x.rows, x.cols);
    let xt = transpose(x);
    acc.par_chunks_mut(w).enumerate().for_each(|(i, row)| {
        let a = &xt[i * t..(i + 1) * t];
        for j in i..w {
            row[j] += dot(a, &xt[j * t..(j + 1) * t]) as f64;
        }
    });
}

struct CovProbe {
    acc: Vec<Vec<Vec<f64>>>,
}

impl Probe for CovProbe {
    fn on_input(&mut self, l: usize, s: Site, x: &mut Mat) {
        if s != Site::Head {
            syrk_upper(x, &mut self.acc[l][s.index()]);
        }
    }
}

struct CapProbe {
    rows: Vec<Vec<Vec<f32>>>,
}

impl Probe for CapProbe {
    fn on_input(&mut self, l: usize, s: Site, x: &mut Mat) {
        if s != Site::Head {
            self.rows[l][s.index()].extend_from_slice(&x.data);
        }
    }
}

/// Replace h by its projection onto a top-k subspace.
struct ProjProbe {
    /// [layer][site] -> (U_k [k x w], U_k^T [w x k], k)
    p: Vec<Vec<Option<(Vec<f32>, Vec<f32>, usize)>>>,
}

impl Probe for ProjProbe {
    fn on_input(&mut self, l: usize, s: Site, x: &mut Mat) {
        if s == Site::Head {
            return;
        }
        if let Some((uk, ukt, k)) = &self.p[l][s.index()] {
            let c = matmul(x, uk, *k);
            *x = matmul(&c, ukt, x.cols);
        }
    }
}

struct Sketch {
    k: usize,
    uk: Vec<f32>,  // [k x d]
    wgk: Vec<f32>, // [ffn x k] = W_gate projected onto the subspace
    pn: Vec<f32>,  // |P_perp w_i|
}

#[derive(Clone, Copy)]
enum Rule {
    Oracle,
    Exact,
    Z(f32),
}

impl Rule {
    fn name(self) -> String {
        match self {
            Rule::Oracle => "oracle".into(),
            Rule::Exact => "exact".into(),
            Rule::Z(z) => format!("z={z}"),
        }
    }
}

#[inline]
fn decide(rule: Rule, tau: f32, g: f32, ghat: f32, pn: f32, rn: f32, d: usize, k: usize) -> bool {
    match rule {
        Rule::Oracle => g < tau,
        Rule::Exact => ghat + pn * rn < tau,
        Rule::Z(z) => ghat + z * pn * rn / ((d - k) as f32).sqrt() < tau,
    }
}

/// Per token: sketch gate g_hat = W_k (U_k h), residual norm |h - P h|.
fn sketch_eval(h: &Mat, sk: &Sketch, ffn: usize) -> (Mat, Vec<f32>) {
    let coef = matmul(h, &sk.uk, sk.k);
    let ghat = matmul(&coef, &sk.wgk, ffn);
    let rn = (0..h.rows)
        .map(|t| {
            let hh = dot(h.row(t), h.row(t));
            let cc = dot(coef.row(t), coef.row(t));
            (hh - cc).max(0.0).sqrt()
        })
        .collect();
    (ghat, rn)
}

struct SkipProbe<'a> {
    sk: Option<&'a [Sketch]>,
    rule: Rule,
    tau: f32,
    d: usize,
    ffn: usize,
    h: Option<Mat>,
    mask: Vec<bool>,
    skipped: u64,
    total: u64,
}

impl Probe for SkipProbe<'_> {
    fn on_input(&mut self, _l: usize, s: Site, x: &mut Mat) {
        match s {
            Site::FfnIn => self.h = Some(x.clone()),
            Site::FfnDown => {
                x.data.par_iter_mut().zip(self.mask.par_iter()).for_each(|(a, &m)| {
                    if m {
                        *a = 0.0;
                    }
                });
            }
            _ => {}
        }
    }

    fn on_gate(&mut self, l: usize, g: &Mat) {
        let (ffn, d, tau, rule) = (self.ffn, self.d, self.tau, self.rule);
        self.mask.clear();
        self.mask.resize(g.rows * ffn, false);
        match self.sk {
            None => {
                self.mask.par_iter_mut().zip(g.data.par_iter()).for_each(|(m, &gv)| *m = gv < tau);
            }
            Some(sks) => {
                let sk = &sks[l];
                let h = self.h.as_ref().expect("ffn_in before gate");
                let (ghat, rn) = sketch_eval(h, sk, ffn);
                self.mask.par_chunks_mut(ffn).enumerate().for_each(|(t, mrow)| {
                    for i in 0..ffn {
                        mrow[i] = decide(
                            rule,
                            tau,
                            g.data[t * ffn + i],
                            ghat.data[t * ffn + i],
                            sk.pn[i],
                            rn[t],
                            d,
                            sk.k,
                        );
                    }
                });
            }
        }
        self.skipped += self.mask.iter().filter(|&&m| m).count() as u64;
        self.total += self.mask.len() as u64;
    }
}

fn eval_probe(ctx: &Ctx, probe: &mut dyn Probe) -> Score {
    let mut total = Score::default();
    for (seg, r) in ctx.corpus.eval.iter().zip(&ctx.refs) {
        let t = reference(&ctx.model, seg, probe);
        total.add(compare(r, &t));
    }
    total
}

// ---------------------------------------------------------------------------
// symmetric eigendecomposition (Householder tridiagonalisation + implicit QL)
// ---------------------------------------------------------------------------

fn dotd(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Implicit QL on a tridiagonal matrix (diag d, off-diag e[i] between i and i+1,
/// e[n-1] = 0).  `zt` rows are the eigenvectors (rotated in place from I).
fn tql2(d: &mut [f64], e: &mut [f64], zt: &mut [f64], n: usize) -> usize {
    let mut f = 0.0;
    let mut tst1: f64 = 0.0;
    let eps = f64::EPSILON;
    let mut stalls = 0;
    for l in 0..n {
        tst1 = tst1.max(d[l].abs() + e[l].abs());
        let mut m = l;
        while m < n {
            if e[m].abs() <= eps * tst1 {
                break;
            }
            m += 1;
        }
        if m > l {
            let mut iter = 0;
            loop {
                iter += 1;
                if iter > 80 {
                    stalls += 1;
                    break;
                }
                let mut g = d[l];
                let mut p = (d[l + 1] - g) / (2.0 * e[l]);
                let mut r = p.hypot(1.0);
                if p < 0.0 {
                    r = -r;
                }
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                let dl1 = d[l + 1];
                let mut h = g - d[l];
                for x in d.iter_mut().take(n).skip(l + 2) {
                    *x -= h;
                }
                f += h;
                p = d[m];
                let (mut c, mut c2, mut c3) = (1.0f64, 1.0f64, 1.0f64);
                let el1 = e[l + 1];
                let (mut s, mut s2) = (0.0f64, 0.0f64);
                for i in (l..m).rev() {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c * e[i];
                    h = c * p;
                    r = p.hypot(e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);
                    let (lo, hi) = zt.split_at_mut((i + 1) * n);
                    let zi = &mut lo[i * n..(i + 1) * n];
                    let zi1 = &mut hi[..n];
                    for k in 0..n {
                        let hk = zi1[k];
                        zi1[k] = s * zi[k] + c * hk;
                        zi[k] = c * zi[k] - s * hk;
                    }
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;
                if e[l].abs() <= eps * tst1 {
                    break;
                }
            }
        }
        d[l] += f;
        e[l] = 0.0;
    }
    stalls
}

/// Eigen-decompose the symmetric n x n matrix `a` (full storage, row-major).
/// Returns all eigenvalues (descending) and the top `ktop` eigenvectors as f32 rows.
fn sym_eig_top(mut a: Vec<f64>, n: usize, ktop: usize) -> (Vec<f64>, Vec<f32>, usize) {
    let mut d = vec![0.0f64; n];
    let mut e = vec![0.0f64; n];
    let mut refl: Vec<(usize, Vec<f64>, f64)> = Vec::new();
    for k in 0..n.saturating_sub(2) {
        let off = k + 1;
        let m = n - off;
        d[k] = a[k * n + k];
        let x: Vec<f64> = a[k * n + off..k * n + n].to_vec();
        let xn = dotd(&x, &x).sqrt();
        if xn == 0.0 {
            e[k] = 0.0;
            continue;
        }
        let alpha = if x[0] > 0.0 { -xn } else { xn };
        let mut v = x;
        v[0] -= alpha;
        let vn2 = dotd(&v, &v);
        let beta = 2.0 / vn2;
        e[k] = alpha;
        let p: Vec<f64> = (0..m)
            .into_par_iter()
            .map(|i| beta * dotd(&a[(off + i) * n + off..(off + i + 1) * n], &v))
            .collect();
        let kk = 0.5 * beta * dotd(&p, &v);
        let w: Vec<f64> = p.iter().zip(&v).map(|(pi, vi)| pi - kk * vi).collect();
        a[off * n..].par_chunks_mut(n).enumerate().for_each(|(i, row)| {
            let r = &mut row[off..];
            let (vi, wi) = (v[i], w[i]);
            for j in 0..m {
                r[j] -= vi * w[j] + wi * v[j];
            }
        });
        refl.push((k, v, beta));
    }
    if n >= 2 {
        d[n - 2] = a[(n - 2) * n + n - 2];
        d[n - 1] = a[(n - 1) * n + n - 1];
        e[n - 2] = a[(n - 2) * n + n - 1];
    } else {
        d[0] = a[0];
    }
    e[n - 1] = 0.0;
    drop(a);
    let mut zt = vec![0.0f64; n * n];
    for i in 0..n {
        zt[i * n + i] = 1.0;
    }
    let stalls = tql2(&mut d, &mut e, &mut zt, n);
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&x, &y| d[y].partial_cmp(&d[x]).unwrap_or(std::cmp::Ordering::Equal));
    let lam: Vec<f64> = idx.iter().map(|&i| d[i]).collect();
    let vecs: Vec<Vec<f32>> = idx[..ktop]
        .par_iter()
        .map(|&i| {
            let mut z = zt[i * n..(i + 1) * n].to_vec();
            for (k, v, beta) in refl.iter().rev() {
                let seg = &mut z[k + 1..];
                let t = beta * dotd(v, seg);
                for (a, b) in seg.iter_mut().zip(v) {
                    *a -= t * b;
                }
            }
            z.into_iter().map(|x| x as f32).collect()
        })
        .collect();
    (lam, vecs.concat(), stalls)
}

fn eig_selftest() {
    let n = 300;
    let mut rng = crate::util::Rng::new(7);
    let b: Vec<f64> = (0..n * n).map(|_| rng.f64() - 0.5).collect();
    let mut a = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            // PSD with a decaying spectrum
            a[i * n + j] = (0..n).map(|k| b[i * n + k] * b[j * n + k] / (1.0 + k as f64)).sum();
        }
    }
    let (lam, u, stalls) = sym_eig_top(a.clone(), n, 20);
    let mut worst: f64 = 0.0;
    let mut orth: f64 = 0.0;
    for q in 0..20 {
        let uq = &u[q * n..(q + 1) * n];
        for i in 0..n {
            let av: f64 = (0..n).map(|j| a[i * n + j] * uq[j] as f64).sum();
            worst = worst.max((av - lam[q] * uq[i] as f64).abs() / lam[0]);
        }
        for p in 0..q {
            let up = &u[p * n..(p + 1) * n];
            orth = orth.max(up.iter().zip(uq).map(|(x, y)| (*x as f64) * (*y as f64)).sum::<f64>().abs());
        }
    }
    let tr: f64 = (0..n).map(|i| a[i * n + i]).sum();
    let sl: f64 = lam.iter().sum();
    println!(
        "eig self-test n={n}: max|Au-lu|/l0={worst:.2e} max|<ui,uj>|={orth:.2e} trace-err={:.2e} stalls={stalls}",
        (tr - sl).abs() / tr
    );
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

struct Sub {
    w: usize,
    lam: Vec<f64>,
    u: Vec<f32>, // [w/2 x w]
}

impl Sub {
    fn uk(&self, k: usize) -> &[f32] {
        &self.u[..k * self.w]
    }
    fn ukt(&self, k: usize) -> Vec<f32> {
        let w = self.w;
        let mut t = vec![0.0f32; w * k];
        for j in 0..k {
            for i in 0..w {
                t[i * k + j] = self.u[j * w + i];
            }
        }
        t
    }
    fn k_for(&self, frac: f64) -> usize {
        let tot: f64 = self.lam.iter().map(|x| x.max(0.0)).sum();
        let mut c = 0.0;
        for (i, l) in self.lam.iter().enumerate() {
            c += l.max(0.0);
            if c >= frac * tot {
                return i + 1;
            }
        }
        self.w
    }
    fn pr(&self) -> f64 {
        let s: f64 = self.lam.iter().map(|x| x.max(0.0)).sum();
        let s2: f64 = self.lam.iter().map(|x| x.max(0.0).powi(2)).sum();
        s * s / s2
    }
}

fn consumers(m: &Model, l: usize, s: Site) -> Vec<&Linear> {
    let lay = &m.layers[l];
    match s {
        Site::AttnIn => vec![&lay.wq, &lay.wk, &lay.wv],
        Site::AttnOut => vec![&lay.wo],
        Site::FfnIn => vec![&lay.wg, &lay.wu],
        Site::FfnDown => vec![&lay.wd],
        Site::Head => vec![],
    }
}

fn sumsq(m: &Mat) -> f64 {
    m.data.par_iter().map(|&x| (x as f64) * (x as f64)).sum()
}

fn first_cols(m: &Mat, k: usize) -> Mat {
    let mut o = Mat::zeros(m.rows, k);
    for t in 0..m.rows {
        o.row_mut(t).copy_from_slice(&m.row(t)[..k]);
    }
    o
}

// ---------------------------------------------------------------------------

pub fn run(ctx: &Ctx) {
    let m = &ctx.model;
    let cfg = &m.cfg;
    let (d, ffn, nl) = (cfg.d, cfg.ffn, cfg.n_layer);
    println!("## E6 activation subspace map");
    eig_selftest();

    // ---- calibration second moments ----
    let t0 = Instant::now();
    let calib = calib_set(ctx);
    let ncal: usize = calib.iter().map(|s| s.len()).sum();
    eprintln!("  calib set: {} segments, {} tokens ({:.1}s)", calib.len(), ncal, t0.elapsed().as_secs_f64());
    let t0 = Instant::now();
    let mut cov = CovProbe {
        acc: (0..nl)
            .map(|_| LAYER_SITES.iter().map(|s| vec![0.0f64; s.width(cfg) * s.width(cfg)]).collect())
            .collect(),
    };
    for seg in &calib {
        let mut cache = crate::model::KvCache::new(cfg);
        let _ = m.forward(seg, &mut cache, &mut cov);
    }
    eprintln!("  second moments over {ncal} tokens in {:.1}s", t0.elapsed().as_secs_f64());

    // ---- eigendecompositions, all (layer, site) in parallel ----
    let t0 = Instant::now();
    let mut jobs: Vec<(usize, usize, Vec<f64>)> = Vec::new();
    for (l, sites) in cov.acc.into_iter().enumerate() {
        for (s, a) in sites.into_iter().enumerate() {
            jobs.push((l, s, a));
        }
    }
    jobs.sort_by_key(|j| std::cmp::Reverse(j.2.len()));
    let done: Vec<(usize, usize, Sub, usize)> = jobs
        .into_par_iter()
        .map(|(l, s, mut a)| {
            let w = (a.len() as f64).sqrt() as usize;
            for i in 0..w {
                for j in 0..i {
                    a[i * w + j] = a[j * w + i];
                }
            }
            let (lam, u, stalls) = sym_eig_top(a, w, w / 2);
            (l, s, Sub { w, lam, u }, stalls)
        })
        .collect();
    let mut subs: Vec<Vec<Option<Sub>>> = (0..nl).map(|_| (0..NS).map(|_| None).collect()).collect();
    let mut stalls = 0;
    for (l, s, sub, st) in done {
        stalls += st;
        subs[l][s] = Some(sub);
    }
    let subs: Vec<Vec<Sub>> = subs.into_iter().map(|v| v.into_iter().map(|x| x.unwrap()).collect()).collect();
    eprintln!("  {} eigendecompositions in {:.1}s (QL stalls: {stalls})", nl * NS, t0.elapsed().as_secs_f64());

    // ---- held-out capture ----
    let mut cap = CapProbe { rows: (0..nl).map(|_| vec![Vec::new(); NS]).collect() };
    for seg in &ctx.corpus.eval {
        let _ = reference(m, seg, &mut cap);
    }
    let neval: usize = ctx.corpus.eval.iter().map(|s| s.tokens.len()).sum();

    // ================= A. spectrum + out-of-sample energy + output error =================
    let t0 = Instant::now();
    println!();
    println!("### A. spectrum (calib, {ncal} tok) and held-out capture ({neval} tok)");
    println!("k50/k90/k99/k99.9 = directions holding that share of calib energy; PR = participation ratio (sum l)^2/sum l^2");
    println!("E@w/n = held-out energy captured by top w/n calib directions; out@w/n = |W(h-Ph)|^2/|Wh|^2 over the site's consumer matrices");
    let dens = [16usize, 8, 4, 2];
    let rows: Vec<(usize, usize, String)> = (0..nl)
        .flat_map(|l| (0..NS).map(move |s| (l, s)))
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|(l, s)| {
            let site = LAYER_SITES[s];
            let sub = &subs[l][s];
            let w = sub.w;
            let h = Mat { rows: cap.rows[l][s].len() / w, cols: w, data: cap.rows[l][s].clone() };
            let kmax = w / 2;
            let coef = matmul(&h, sub.uk(kmax), kmax);
            let tot = sumsq(&h);
            let mut es = Vec::new();
            for &dn in &dens {
                let k = w / dn;
                let c: f64 = (0..coef.rows)
                    .map(|t| coef.row(t)[..k].iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>())
                    .sum();
                es.push(c / tot);
            }
            let cons = consumers(m, l, site);
            let wh: f64 = cons.iter().map(|lin| sumsq(&matmul(&h, &lin.w, lin.out))).sum();
            let mut outs = Vec::new();
            for &dn in &[8usize, 4] {
                let k = w / dn;
                let rec = matmul(&first_cols(&coef, k), &sub.ukt(k), w);
                let mut r = h.clone();
                r.data.iter_mut().zip(&rec.data).for_each(|(a, b)| *a -= b);
                let wr: f64 = cons.iter().map(|lin| sumsq(&matmul(&r, &lin.w, lin.out))).sum();
                outs.push(wr / wh);
            }
            let line = format!(
                "{:>3} | {:>5} {:>5} {:>5} {:>5} {:>7.1} | {:>6.3} {:>6.3} {:>6.3} {:>6.3} | {:>7.4} {:>7.4}",
                l,
                sub.k_for(0.5),
                sub.k_for(0.9),
                sub.k_for(0.99),
                sub.k_for(0.999),
                sub.pr(),
                es[0],
                es[1],
                es[2],
                es[3],
                outs[0],
                outs[1]
            );
            (s, l, line)
        })
        .collect();
    for s in 0..NS {
        let w = LAYER_SITES[s].width(cfg);
        println!();
        println!("site {} (w={w})", LAYER_SITES[s].name());
        println!(
            "{:>3} | {:>5} {:>5} {:>5} {:>5} {:>7} | {:>6} {:>6} {:>6} {:>6} | {:>7} {:>7}",
            "L", "k50", "k90", "k99", "k99.9", "PR", "E@w/16", "E@w/8", "E@w/4", "E@w/2", "out@w/8", "out@w/4"
        );
        for (ss, _, line) in &rows {
            if *ss == s {
                println!("{line}");
            }
        }
    }
    eprintln!("  [A done in {:.1}s]", t0.elapsed().as_secs_f64());

    // ================= B. projection inside the running model =================
    let t0 = Instant::now();
    println!();
    println!("### B. run the model with h replaced by P_k h (all layers), held-out top1 / KL vs reference");
    println!("bytes = (O*k + k*w)/(O*w): consumer weights stored as W U_k^T plus shared U_k");
    println!("{:<10} {:>6} {:>6} | {:>6} {:>8} | {:>6}", "site", "k/w", "k", "top1", "KL", "bytes");
    let make = |sites: &[usize], den: usize| -> ProjProbe {
        ProjProbe {
            p: (0..nl)
                .map(|l| {
                    (0..NS)
                        .map(|s| {
                            if sites.contains(&s) {
                                let sub = &subs[l][s];
                                let k = sub.w / den;
                                Some((sub.uk(k).to_vec(), sub.ukt(k), k))
                            } else {
                                None
                            }
                        })
                        .collect()
                })
                .collect(),
        }
    };
    for s in 0..NS {
        let site = LAYER_SITES[s];
        let w = site.width(cfg);
        let o: usize = consumers(m, 0, site).iter().map(|x| x.out).sum();
        for den in [32usize, 16, 8, 4, 2] {
            let k = w / den;
            let mut p = make(&[s], den);
            let sc = eval_probe(ctx, &mut p);
            let bytes = (o * k + k * w) as f64 / (o * w) as f64;
            println!("{:<10} {:>6} {:>6} | {:>6.3} {:>8.4} | {:>6.3}", site.name(), format!("1/{den}"), k, sc.top1(), sc.kl(), bytes);
        }
    }
    for den in [4usize, 2] {
        let mut p = make(&[0, 1, 2, 3], den);
        let sc = eval_probe(ctx, &mut p);
        println!("{:<10} {:>6} {:>6} | {:>6.3} {:>8.4} |", "all4", format!("1/{den}"), "-", sc.top1(), sc.kl());
    }
    eprintln!("  [B done in {:.1}s]", t0.elapsed().as_secs_f64());

    // ================= C. gate decisions from a k-dim sketch =================
    let t0 = Instant::now();
    println!();
    println!("### C. decide g_i < tau from sketch g_hat = (W_gate U_k^T)(U_k h) + bound on the part outside the subspace");
    println!("exact: g_hat + |P_perp w_i| |h - P h| < tau (Cauchy-Schwarz, always correct)");
    println!("z: g_hat + z |P_perp w_i| |h - P h| / sqrt(d-k) < tau (residual treated as random direction)");
    let fi = Site::FfnIn.index();
    let ks = [64usize, 128, 256];
    let sketches: Vec<Vec<Sketch>> = ks
        .iter()
        .map(|&k| {
            (0..nl)
                .into_par_iter()
                .map(|l| {
                    let sub = &subs[l][fi];
                    let wg = &m.layers[l].wg;
                    let uk = sub.uk(k).to_vec();
                    let wm = Mat { rows: wg.out, cols: wg.inp, data: wg.w.clone() };
                    let wgk = matmul(&wm, &uk, k);
                    let pn = (0..wg.out)
                        .map(|i| (dot(wm.row(i), wm.row(i)) - dot(wgk.row(i), wgk.row(i))).max(0.0).sqrt())
                        .collect();
                    Sketch { k, uk, wgk: wgk.data, pn }
                })
                .collect()
        })
        .collect();

    // offline statistics on clean held-out activations
    let taus = [-1.0f32, -2.0, -3.0];
    let rules = [Rule::Exact, Rule::Z(3.0), Rule::Z(1.0), Rule::Z(0.0)];
    println!(
        "silu(-1)={:.3} silu(-2)={:.3} silu(-3)={:.3}",
        silu(-1.0),
        silu(-2.0),
        silu(-3.0)
    );
    println!("{:>4} {:>5} {:>7} | {:>7} {:>7} {:>9} {:>7}", "k", "tau", "rule", "oracle", "decided", "precision", "recall");
    // per layer: counts[k][tau][rule] = (oracle, decided, decided&true, total)
    let per_layer: Vec<Vec<Vec<Vec<(u64, u64, u64, u64)>>>> = (0..nl)
        .into_par_iter()
        .map(|l| {
            let h = Mat { rows: cap.rows[l][fi].len() / d, cols: d, data: cap.rows[l][fi].clone() };
            let wg = &m.layers[l].wg;
            let g = matmul(&h, &wg.w, wg.out);
            ks.iter()
                .enumerate()
                .map(|(ki, &k)| {
                    let sk = &sketches[ki][l];
                    let (ghat, rn) = sketch_eval(&h, sk, ffn);
                    taus.iter()
                        .map(|&tau| {
                            rules
                                .iter()
                                .map(|&rule| {
                                    let (mut o, mut dc, mut dt) = (0u64, 0u64, 0u64);
                                    for t in 0..h.rows {
                                        for i in 0..ffn {
                                            let gi = g.data[t * ffn + i];
                                            let tr = gi < tau;
                                            let de = decide(rule, tau, gi, ghat.data[t * ffn + i], sk.pn[i], rn[t], d, k);
                                            o += tr as u64;
                                            dc += de as u64;
                                            dt += (de && tr) as u64;
                                        }
                                    }
                                    (o, dc, dt, (h.rows * ffn) as u64)
                                })
                                .collect()
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    for (ki, &k) in ks.iter().enumerate() {
        for (ti, &tau) in taus.iter().enumerate() {
            for (ri, &rule) in rules.iter().enumerate() {
                let (mut o, mut dc, mut dt, mut tt) = (0u64, 0u64, 0u64, 0u64);
                for pl in &per_layer {
                    let c = pl[ki][ti][ri];
                    o += c.0;
                    dc += c.1;
                    dt += c.2;
                    tt += c.3;
                }
                println!(
                    "{:>4} {:>5.1} {:>7} | {:>7.3} {:>7.3} {:>9.3} {:>7.3}",
                    k,
                    tau,
                    rule.name(),
                    o as f64 / tt as f64,
                    dc as f64 / tt as f64,
                    dt as f64 / dc.max(1) as f64,
                    dt as f64 / o.max(1) as f64
                );
            }
        }
    }
    {
        // per-layer decided fraction, k=128 tau=-2 z=1
        let mut s = String::from("per-layer decided (k=128, tau=-2, z=1):");
        for pl in &per_layer {
            let c = pl[1][1][2];
            s += &format!(" {:.2}", c.1 as f64 / c.3 as f64);
        }
        println!("{s}");
    }

    // functional: skip decided neurons in every layer, score the model
    println!();
    println!("functional: decided neurons contribute 0 (no up/down read); FFN bytes = sketch + survivors' gate/up/down rows, vs dense");
    println!("{:>7} {:>5} {:>7} | {:>7} {:>6} {:>8} | {:>7}", "k", "tau", "rule", "skipped", "top1", "KL", "ffn-B");
    let base_b = (3 * ffn * d) as f64;
    let run_skip = |k_idx: Option<usize>, rule: Rule, tau: f32| {
        let mut p = SkipProbe {
            sk: k_idx.map(|ki| sketches[ki].as_slice()),
            rule,
            tau,
            d,
            ffn,
            h: None,
            mask: Vec::new(),
            skipped: 0,
            total: 0,
        };
        let sc = eval_probe(ctx, &mut p);
        let skip = p.skipped as f64 / p.total.max(1) as f64;
        let (kname, bytes) = match k_idx {
            None => ("-".to_string(), 1.0 - skip),
            Some(ki) => {
                let k = ks[ki];
                (k.to_string(), (ffn * k + k * d + ffn) as f64 / base_b + (1.0 - skip))
            }
        };
        println!(
            "{:>7} {:>5.1} {:>7} | {:>7.3} {:>6.3} {:>8.4} | {:>7.3}",
            kname,
            tau,
            rule.name(),
            skip,
            sc.top1(),
            sc.kl(),
            bytes
        );
    };
    for tau in taus {
        run_skip(None, Rule::Oracle, tau);
    }
    for ki in 0..ks.len() {
        for rule in rules {
            run_skip(Some(ki), rule, -2.0);
        }
    }
    run_skip(Some(1), Rule::Z(1.0), -1.0);
    run_skip(Some(1), Rule::Z(1.0), -3.0);
    eprintln!("  [C done in {:.1}s]", t0.elapsed().as_secs_f64());
}
