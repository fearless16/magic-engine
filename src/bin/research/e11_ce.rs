//! E11: train the drafter map for what we actually want — the next-next
//! token — instead of the next hidden state.
//!
//! E9 fits  ĥ = mu + Wᵀ z  by least squares in hidden space.  The drafter
//! only ever uses ĥ through  argmax_c  E_sub[c]·ĥ,  so most of the MSE goes
//! into directions the head never looks at.  Here the same linear map (same
//! inputs z = standardize([h ; e(y)]), same fixed tied head E_sub) is
//! trained by cross-entropy over the sub-vocabulary, plus a per-token bias:
//!
//!   logits = E_sub (mu + Wᵀ z) + b,     loss = -log softmax(logits)[label]
//!
//! started from the ridge solution.  Depth 2 is trained too: its input is
//! the map's own guess ĥ1 (stop-gradient) with the true next token, which is
//! exactly what a tree child sees at decode time.
//!
//! Everything is f32 on the CPU: a small AVX-512 NT-GEMM, rayon tiles.

use std::arch::x86_64::*;
use std::io;
use std::path::Path;
use std::time::Instant;

use rayon::prelude::*;

use crate::e7_amortize::{Seq, parse_seqs};
use crate::e8_engine::Engine;

const NONE: usize = usize::MAX;

// ---------------------------------------------------------------- GEMM

#[derive(Clone, Copy)]
struct SPtr(*mut f32);
unsafe impl Send for SPtr {}
unsafe impl Sync for SPtr {}

/// 4x4 block of dot products over `kl` (multiple of 16) floats.
#[target_feature(enable = "avx512f,fma")]
unsafe fn k4x4(a: *const f32, lda: usize, b: *const f32, ldb: usize, kl: usize) -> [[f32; 4]; 4] {
    unsafe {
        let mut acc = [[_mm512_setzero_ps(); 4]; 4];
        let mut k = 0;
        while k < kl {
            let b0 = _mm512_loadu_ps(b.add(k));
            let b1 = _mm512_loadu_ps(b.add(ldb + k));
            let b2 = _mm512_loadu_ps(b.add(2 * ldb + k));
            let b3 = _mm512_loadu_ps(b.add(3 * ldb + k));
            for (i, row) in acc.iter_mut().enumerate() {
                let av = _mm512_loadu_ps(a.add(i * lda + k));
                row[0] = _mm512_fmadd_ps(av, b0, row[0]);
                row[1] = _mm512_fmadd_ps(av, b1, row[1]);
                row[2] = _mm512_fmadd_ps(av, b2, row[2]);
                row[3] = _mm512_fmadd_ps(av, b3, row[3]);
            }
            k += 16;
        }
        let mut out = [[0.0f32; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                out[i][j] = _mm512_reduce_add_ps(acc[i][j]);
            }
        }
        out
    }
}

/// C[m x n] (=|+=) A[m x k] · B[n x k]ᵀ, all row-major; m, n % 4 == 0, k % 16 == 0.
pub(crate) fn gemm_nt(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize, acc: bool) {
    assert!(m % 4 == 0 && n % 4 == 0 && k % 16 == 0);
    assert!(a.len() >= m * k && b.len() >= n * k && c.len() >= m * n);
    if !acc {
        c[..m * n].par_iter_mut().for_each(|v| *v = 0.0);
    }
    const MB: usize = 32;
    const NB: usize = 128;
    const KB: usize = 1024;
    let tm = m.div_ceil(MB);
    let tn = n.div_ceil(NB);
    let cp = SPtr(c.as_mut_ptr());
    (0..tm * tn).into_par_iter().for_each(|t| {
        let cp = cp;
        let (bi, bj) = (t / tn, t % tn);
        let (r0, r1) = (bi * MB, ((bi + 1) * MB).min(m));
        let (c0, c1) = (bj * NB, ((bj + 1) * NB).min(n));
        let mut k0 = 0;
        while k0 < k {
            let kl = (k - k0).min(KB);
            let mut i = r0;
            while i < r1 {
                let mut j = c0;
                while j < c1 {
                    let o = unsafe { k4x4(a.as_ptr().add(i * k + k0), k, b.as_ptr().add(j * k + k0), k, kl) };
                    for (ii, row) in o.iter().enumerate() {
                        for (jj, v) in row.iter().enumerate() {
                            // each (i, j) belongs to exactly one tile
                            unsafe { *cp.0.add((i + ii) * n + j + jj) += v };
                        }
                    }
                    j += 4;
                }
                i += 4;
            }
            k0 += kl;
        }
    });
}

pub(crate) fn transpose(x: &[f32], rows: usize, cols: usize, out: &mut Vec<f32>) {
    out.resize(rows * cols, 0.0);
    out.par_chunks_mut(rows).enumerate().for_each(|(c, o)| {
        for r in 0..rows {
            o[r] = x[r * cols + c];
        }
    });
}

// ---------------------------------------------------------------- traces

struct Tr {
    toks: Vec<usize>,
    gen_start: usize,
    am: Vec<usize>,
    /// hidden states as bf16 in RAM (half the memory; the disk cache stays f32)
    hid: Vec<u16>,
}

impl Tr {
    /// Hidden state at position p, widened to f32.
    fn h(&self, p: usize, d: usize) -> impl Iterator<Item = f32> + '_ {
        self.hid[p * d..(p + 1) * d].iter().map(|&b| f32::from_bits((b as u32) << 16))
    }
}

/// f32 -> bf16, round to nearest even.
fn bf16(x: f32) -> u16 {
    let b = x.to_bits();
    (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

fn trace(eng: &Engine, toks: &[usize]) -> (Vec<f32>, Vec<usize>) {
    let d = eng.d;
    let mut cache = eng.new_cache();
    let mut hid = Vec::with_capacity(toks.len() * d);
    let mut am = Vec::with_capacity(toks.len());
    // E11_CHUNK: tokens per forward pass (more rows amortise each weight read)
    for chunk in toks.chunks(std::env::var("E11_CHUNK").ok().and_then(|s| s.parse().ok()).unwrap_or(32usize)) {
        let pars: Vec<usize> = (0..chunk.len()).map(|i| if i == 0 { NONE } else { i - 1 }).collect();
        let po = eng.forward_tree(chunk, &pars, &cache);
        eng.commit(&mut cache, &po.kv, &(0..chunk.len()).collect::<Vec<_>>());
        hid.extend_from_slice(&po.hidden);
        am.extend_from_slice(&po.argmax);
    }
    (hid, am)
}

/// Trace every sequence once; cached on disk (u32 am, f32 hidden).
fn traces(eng: &Engine, seqs: &[&Seq], path: &Path) -> io::Result<Vec<Tr>> {
    let d = eng.d;
    if let Ok(raw) = std::fs::read(path) {
        let mut off = 0usize;
        let mut rd = |n: usize| {
            let s = &raw[off..off + n];
            off += n;
            s
        };
        let n = u64::from_le_bytes(rd(8).try_into().unwrap()) as usize;
        if n == seqs.len() {
            let mut out = Vec::with_capacity(n);
            let mut ok = true;
            for s in seqs {
                let len = u64::from_le_bytes(rd(8).try_into().unwrap()) as usize;
                if len != s.toks.len() {
                    ok = false;
                    break;
                }
                let am: Vec<usize> = rd(4 * len).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()) as usize).collect();
                let hid: Vec<u16> = rd(4 * len * d).chunks_exact(4).map(|c| bf16(f32::from_le_bytes(c.try_into().unwrap()))).collect();
                out.push(Tr { toks: s.toks.clone(), gen_start: s.gen_start, am, hid });
            }
            if ok {
                println!("  traces: loaded {} seqs from {}", n, path.display());
                return Ok(out);
            }
        }
    }
    let t0 = Instant::now();
    let mut out = Vec::with_capacity(seqs.len());
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(&(seqs.len() as u64).to_le_bytes());
    for (i, s) in seqs.iter().enumerate() {
        let (hid, am) = trace(eng, &s.toks);
        buf.extend_from_slice(&(s.toks.len() as u64).to_le_bytes());
        for &a in &am {
            buf.extend_from_slice(&(a as u32).to_le_bytes());
        }
        for &h in &hid {
            buf.extend_from_slice(&h.to_le_bytes());
        }
        let hid: Vec<u16> = hid.iter().map(|&x| bf16(x)).collect();
        out.push(Tr { toks: s.toks.clone(), gen_start: s.gen_start, am, hid });
        if (i + 1) % 50 == 0 {
            println!("    traced {}/{} ({:.0}s)", i + 1, seqs.len(), t0.elapsed().as_secs_f64());
        }
    }
    std::fs::write(path, &buf)?;
    println!("  traces: {} seqs in {:.0}s -> {}", seqs.len(), t0.elapsed().as_secs_f64(), path.display());
    Ok(out)
}

// ---------------------------------------------------------------- model

#[derive(Clone)]
struct Map {
    d: usize,
    f: usize,
    s: usize,
    /// SwiGLU width H (0 = purely linear map)
    hdim: usize,
    mu_z: Vec<f32>,
    inv_sd: Vec<f32>,
    sd_z: Vec<f32>,
    /// Wᵀ [d x f]
    wt: Vec<f32>,
    mu_h: Vec<f32>,
    bias: Vec<f32>,
    /// residual  W_d (silu(W_g z) ⊙ W_u z):  wg, wu [H x f], wd [d x H], wdt = wdᵀ
    wg: Vec<f32>,
    wu: Vec<f32>,
    wd: Vec<f32>,
    wdt: Vec<f32>,
}

#[inline]
fn sigm(a: f32) -> f32 {
    1.0 / (1.0 + (-a).exp())
}

struct Head {
    /// E_sub [s x d] and its transpose [d x s]
    e: Vec<f32>,
    et: Vec<f32>,
    ids: Vec<usize>,
    /// vocab -> sub index or NONE
    of: Vec<usize>,
}

#[derive(Default)]
struct Buf {
    z: Vec<f32>,
    h: Vec<f32>,
    lg: Vec<f32>,
    dh: Vec<f32>,
    t1: Vec<f32>,
    t2: Vec<f32>,
    t3: Vec<f32>,
    /// SwiGLU pre-activations (reused as their grads in backward), product, grad
    a: Vec<f32>,
    u: Vec<f32>,
    gm: Vec<f32>,
    dg: Vec<f32>,
}

/// standardized [h ; e(tok)] rows into `z`
fn build_z(eng: &Engine, mp: &Map, hs: &[f32], toks: &[usize], z: &mut Vec<f32>) {
    let (d, f) = (mp.d, mp.f);
    z.resize(toks.len() * f, 0.0);
    z.par_chunks_mut(f).enumerate().for_each(|(r, zr)| {
        zr[..d].copy_from_slice(&hs[r * d..(r + 1) * d]);
        eng.embd.row_f32(toks[r], &mut zr[d..]);
        for i in 0..f {
            zr[i] = (zr[i] - mp.mu_z[i]) * mp.inv_sd[i];
        }
    });
}

/// ĥ = mu_h + Wᵀ z + W_d (silu(W_g z) ⊙ W_u z)  and logits = E_sub ĥ + b
/// for `m` rows of b.z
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

struct Grad {
    wt: Vec<f32>,
    mu_h: Vec<f32>,
    bias: Vec<f32>,
    wg: Vec<f32>,
    wu: Vec<f32>,
    wd: Vec<f32>,
}

/// forward + CE backward on b.z (labels in sub index or NONE); grads are
/// added with weight 1/(#valid).  Returns (sum loss, #correct, #valid).
fn fwd_bwd(mp: &Map, hd: &Head, lab: &[usize], b: &mut Buf, g: &mut Grad) -> (f64, usize, usize) {
    let (d, f, s) = (mp.d, mp.f, mp.s);
    let m = lab.len();
    forward(mp, hd, m, b);
    let nv = lab.iter().filter(|&&l| l != NONE).count();
    if nv == 0 {
        return (0.0, 0, 0);
    }
    let sc = 1.0 / nv as f32;
    let stats: Vec<(f64, usize)> = b
        .lg
        .par_chunks_mut(s)
        .zip(lab.par_iter())
        .map(|(r, &l)| {
            if l == NONE {
                r.iter_mut().for_each(|x| *x = 0.0);
                return (0.0, 0);
            }
            let mut mx = f32::NEG_INFINITY;
            let mut am = 0;
            for (j, &x) in r.iter().enumerate() {
                if x > mx {
                    mx = x;
                    am = j;
                }
            }
            let mut sum = 0.0f32;
            for x in r.iter_mut() {
                *x = (*x - mx).exp();
                sum += *x;
            }
            let inv = 1.0 / sum;
            let lp = (r[l] * inv).max(1e-30).ln();
            for x in r.iter_mut() {
                *x *= inv * sc;
            }
            r[l] -= sc;
            (-lp as f64, (am == l) as usize)
        })
        .collect();
    // db, dĥ = G E_sub, dmu_h, dWᵀ = dĥᵀ z
    for r in b.lg.chunks(s) {
        g.bias.iter_mut().zip(r).for_each(|(a, x)| *a += x);
    }
    b.dh.resize(m * d, 0.0);
    gemm_nt(&b.lg, &hd.et, &mut b.dh, m, d, s, false);
    for r in b.dh.chunks(d) {
        g.mu_h.iter_mut().zip(r).for_each(|(a, x)| *a += x);
    }
    let mut t1 = std::mem::take(&mut b.t1);
    let mut t2 = std::mem::take(&mut b.t2);
    let mut t3 = std::mem::take(&mut b.t3);
    transpose(&b.dh, m, d, &mut t1);
    transpose(&b.z, m, f, &mut t2);
    gemm_nt(&t1, &t2, &mut g.wt, d, f, m, true);
    let hh = mp.hdim;
    if hh > 0 {
        // dW_d = dĥᵀ gm ;  dgm = dĥ W_d
        transpose(&b.gm, m, hh, &mut t3);
        gemm_nt(&t1, &t3, &mut g.wd, d, hh, m, true);
        b.dg.resize(m * hh, 0.0);
        gemm_nt(&b.dh, &mp.wdt, &mut b.dg, m, hh, d, false);
        // a <- da = dg·u·silu'(a),  u <- du = dg·silu(a)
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
    b.t1 = t1;
    b.t2 = t2;
    b.t3 = t3;
    let loss: f64 = stats.iter().map(|x| x.0).sum();
    let ok: usize = stats.iter().map(|x| x.1).sum();
    (loss, ok, nv)
}

pub(crate) struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
}
impl Adam {
    pub(crate) fn new(n: usize) -> Self {
        Adam { m: vec![0.0; n], v: vec![0.0; n] }
    }
    pub(crate) fn step(&mut self, p: &mut [f32], g: &[f32], lr: f32, t: i32) {
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let c1 = 1.0 - b1.powi(t);
        let c2 = 1.0 - b2.powi(t);
        p.par_chunks_mut(4096)
            .zip(g.par_chunks(4096))
            .zip(self.m.par_chunks_mut(4096))
            .zip(self.v.par_chunks_mut(4096))
            .for_each(|(((p, g), m), v)| {
                for i in 0..p.len() {
                    m[i] = b1 * m[i] + (1.0 - b1) * g[i];
                    v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i];
                    p[i] -= lr * (m[i] / c1) / ((v[i] / c2).sqrt() + eps);
                }
            });
    }
}

// ---------------------------------------------------------------- eval

/// chain top-1 accuracy at depth 1..3 (and depth-1 top-4) over the sub
/// vocabulary, on positions (trace, p) with toks[p+1] == am[p].
fn eval(eng: &Engine, mp: &Map, hd: &Head, tr: &[Tr], pos: &[(usize, usize)]) -> [f64; 4] {
    let (d, s) = (mp.d, mp.s);
    let n = pos.len();
    let lab = |k: usize, i: usize| -> Option<usize> {
        let (ti, p) = pos[i];
        let t = &tr[ti];
        for j in 1..k {
            if t.toks[p + 1 + j] != t.am[p + j] {
                return None;
            }
        }
        Some(t.am[p + k])
    };
    let mut hcur: Vec<f32> = Vec::with_capacity(n * d);
    let mut ycur: Vec<usize> = Vec::with_capacity(n);
    for &(ti, p) in pos {
        hcur.extend(tr[ti].h(p, d));
        ycur.push(tr[ti].toks[p + 1]);
    }
    let mut alive = vec![true; n];
    let mut res = [0.0f64; 4];
    let mut b = Buf::default();
    for depth in 1..=3 {
        let mut hn = vec![0.0f32; n * d];
        let mut tops: Vec<[usize; 4]> = vec![[NONE; 4]; n];
        for c0 in (0..n).step_by(512) {
            let m = (n - c0).min(512);
            let mp4 = m.div_ceil(4) * 4;
            let mut hs = hcur[c0 * d..(c0 + m) * d].to_vec();
            let mut ys = ycur[c0..c0 + m].to_vec();
            hs.resize(mp4 * d, 0.0);
            ys.resize(mp4, 0);
            build_z(eng, mp, &hs, &ys, &mut b.z);
            forward(mp, hd, mp4, &mut b);
            hn[c0 * d..(c0 + m) * d].copy_from_slice(&b.h[..m * d]);
            let t4: Vec<[usize; 4]> = b.lg[..m * s]
                .par_chunks(s)
                .map(|r| {
                    let mut best = [(f32::NEG_INFINITY, 0usize); 4];
                    for (j, &x) in r.iter().enumerate() {
                        if x > best[3].0 {
                            let mut k = 3;
                            while k > 0 && x > best[k - 1].0 {
                                best[k] = best[k - 1];
                                k -= 1;
                            }
                            best[k] = (x, j);
                        }
                    }
                    best.map(|x| hd.ids[x.1])
                })
                .collect();
            tops[c0..c0 + m].copy_from_slice(&t4);
        }
        let (mut ok, mut tot) = (0, 0);
        for i in 0..n {
            let Some(l) = lab(depth, i) else {
                alive[i] = false;
                continue;
            };
            if depth > 1 && !alive[i] {
                continue;
            }
            tot += 1;
            if tops[i][0] == l {
                ok += 1;
            } else {
                alive[i] = false;
            }
        }
        res[depth - 1] = ok as f64 / tot.max(1) as f64;
        if depth == 1 {
            res[3] = (0..n).filter(|&i| lab(1, i).map(|l| tops[i].contains(&l)).unwrap_or(false)).count() as f64 / n as f64;
        }
        ycur = tops.iter().map(|t| t[0]).collect();
        hcur = hn;
    }
    res
}

// ---------------------------------------------------------------- run

pub fn run(model: &Path, corpus: &Path) -> io::Result<()> {
    let env = |k: &str, dflt: f64| std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(dflt);
    let t0 = Instant::now();
    let (eng, _idx) = Engine::load(model)?;
    let d = eng.d;
    let f = 2 * d;
    let all = parse_seqs(&std::fs::read_to_string(corpus)?);
    let train: Vec<&Seq> = all.iter().enumerate().filter(|(i, _)| i % 10 != 0).map(|(_, s)| s).collect();
    let test: Vec<&Seq> = all.iter().enumerate().filter(|(i, _)| i % 10 == 0).map(|(_, s)| s).take(env("E11_TEST", 30.0) as usize).collect();
    let nsub = env("E11_SUB", 4096.0) as usize;
    let epochs = env("E11_EPOCHS", 6.0) as usize;
    let lr0 = env("E11_LR", 3e-4) as f32;
    let bs = (env("E11_BATCH", 512.0) as usize / 16).max(1) * 16;
    let depths = env("E11_DEPTH", 2.0) as usize;
    println!("E11 CE-trained drafter map | train {} seqs | test {} | sub {} | epochs {} lr {} batch {} depths {}", train.len(), test.len(), nsub, epochs, lr0, bs, depths);

    let cache = Path::new("target/research-cache");
    let mut tr_train = traces(&eng, &train, &cache.join("e11_trace_train_06b.bin"))?;
    // E11_EXTRA=<corpus>: self-distillation sequences, training only.  The sub
    // vocabulary below is still taken from `train`, so an E11_INIT map fits.
    // Comma-separated list allowed; each corpus keeps its own trace cache.
    for xp in std::env::var("E11_EXTRA").unwrap_or_default().split(',').filter(|s| !s.is_empty()) {
        let xs = parse_seqs(&std::fs::read_to_string(xp)?);
        let xr: Vec<&Seq> = xs.iter().collect();
        let tp = Path::new(xp).with_extension("trace.bin");
        let n0 = tr_train.len();
        tr_train.extend(traces(&eng, &xr, &tp)?);
        println!("  extra: {} seqs from {} (train now {} seqs)", tr_train.len() - n0, xp, tr_train.len());
    }
    let tr_test = traces(&eng, &test, &cache.join("e11_trace_test_06b.bin"))?;

    // sub vocabulary: most frequent generated tokens of the training set (same rule as E10)
    let mut cnt = vec![0u32; eng.vocab];
    for s in &train {
        for &t in &s.toks[s.gen_start..] {
            cnt[t] += 1;
        }
    }
    let mut ids: Vec<usize> = (0..eng.vocab).filter(|&t| cnt[t] > 0).collect();
    ids.sort_by(|&a, &b| cnt[b].cmp(&cnt[a]).then(a.cmp(&b)));
    ids.truncate(nsub);
    let s = ids.len() / 4 * 4;
    ids.truncate(s);
    let mut of = vec![NONE; eng.vocab];
    for (j, &t) in ids.iter().enumerate() {
        of[t] = j;
    }
    let mut e = vec![0.0f32; s * d];
    e.par_chunks_mut(d).zip(ids.par_iter()).for_each(|(r, &t)| eng.embd.row_f32(t, r));
    let mut et = Vec::new();
    transpose(&e, s, d, &mut et);
    let hd = Head { e, et, ids, of };

    // init: E9 ridge file, or a trained E11M map (then the linear part starts
    // where E11 ended and only the SwiGLU residual is new)
    let rpath = std::env::var("E11_INIT").unwrap_or("target/research-cache/e9_ridge_06b.bin".into());
    let raw = std::fs::read(&rpath)?;
    let (mu_z, sd_z, mu_h, wt, bias) = if raw.starts_with(b"E11M") {
        let u = |o: usize| u64::from_le_bytes(raw[o..o + 8].try_into().unwrap()) as usize;
        let s0 = u(20);
        let nf = 2 * f + d + d * f + s0;
        let fl: Vec<f32> = raw[28..28 + 4 * nf].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let ids0: Vec<usize> = raw[28 + 4 * nf..].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()) as usize).collect();
        if u(4) != f || u(12) != d || ids0 != hd.ids {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "E11_INIT map does not match this model / sub-vocab"));
        }
        (fl[0..f].to_vec(), fl[f..2 * f].to_vec(), fl[2 * f..2 * f + d].to_vec(), fl[2 * f + d..2 * f + d + d * f].to_vec(), fl[2 * f + d + d * f..].to_vec())
    } else {
        let fl: Vec<f32> = raw[16..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut wt = Vec::new();
        transpose(&fl[2 * f + d..2 * f + d + f * d], f, d, &mut wt);
        (fl[0..f].to_vec(), fl[f..2 * f].to_vec(), fl[2 * f..2 * f + d].to_vec(), wt, vec![0.0; s])
    };
    // SwiGLU residual: wg, wu ~ N(0, 1/f) so pre-activations are ~unit on
    // standardized z; wd = 0 so training starts exactly at the linear map.
    let hdim = (env("E11_HID", 0.0) as usize).div_ceil(256) * 256;
    let mut rng = 0x2545f4914f6cdd1du64;
    let mut gauss = || {
        let mut uni = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            ((rng >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let (u1, u2) = (uni(), uni());
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    };
    let sc = 1.0 / (f as f32).sqrt();
    let wg: Vec<f32> = (0..hdim * f).map(|_| gauss() * sc).collect();
    let wu: Vec<f32> = (0..hdim * f).map(|_| gauss() * sc).collect();
    let mut mp = Map { d, f, s, hdim, inv_sd: sd_z.iter().map(|v| 1.0 / v).collect(), mu_z, sd_z, wt, mu_h, bias, wg, wu, wd: vec![0.0; d * hdim], wdt: vec![0.0; hdim * d] };
    println!("  init {} | SwiGLU H {} ({:.1}M extra params)", rpath, hdim, (hdim * (2 * f + d)) as f64 / 1e6);

    // training samples (trace, p): input [h_p ; toks[p+1]], label am[p+1]
    let mut samp: Vec<(u32, u32)> = Vec::new();
    let (mut insub, mut tot) = (0usize, 0usize);
    for (ti, t) in tr_train.iter().enumerate() {
        for p in t.gen_start.saturating_sub(1)..t.toks.len().saturating_sub(2) {
            if t.toks[p + 1] != t.am[p] {
                continue;
            }
            tot += 1;
            if hd.of[t.am[p + 1]] != NONE {
                insub += 1;
            }
            samp.push((ti as u32, p as u32));
        }
    }
    let mut pos: Vec<(usize, usize)> = Vec::new();
    for (ti, t) in tr_test.iter().enumerate() {
        for p in t.gen_start.saturating_sub(1)..t.toks.len().saturating_sub(4) {
            if t.toks[p + 1] == t.am[p] {
                pos.push((ti, p));
            }
        }
    }
    println!(
        "  {} train samples (label in sub-vocab {:.3}), {} test positions | setup {:.0}s",
        samp.len(),
        insub as f64 / tot.max(1) as f64,
        pos.len(),
        t0.elapsed().as_secs_f64()
    );

    let pr = |tag: &str, r: [f64; 4], extra: &str| {
        println!("  {tag:<12} test: d1 {:.3} (top4 {:.3})  d2 chain {:.3}  d3 chain {:.3}  {extra}", r[0], r[3], r[1], r[2]);
    };
    let te = Instant::now();
    let r0 = eval(&eng, &mp, &hd, &tr_test, &pos);
    let score0 = r0[0] + r0[1] * r0[0] + r0[2] * r0[1] * r0[0];
    pr("init", r0, &format!("({:.1}s)", te.elapsed().as_secs_f64()));

    let zero_grad = |d: usize, f: usize, s: usize, hh: usize| Grad { wt: vec![0.0; d * f], mu_h: vec![0.0; d], bias: vec![0.0; s], wg: vec![0.0; hh * f], wu: vec![0.0; hh * f], wd: vec![0.0; d * hh] };
    let mut g = zero_grad(d, f, s, hdim);
    let mut b = Buf::default();

    // E11_GRADCHECK=1: central differences on the largest-gradient entry of
    // every weight block, with a random (nonzero) W_d so all paths are live.
    if hdim > 0 && env("E11_GRADCHECK", 0.0) > 0.0 {
        mp.wd.iter_mut().for_each(|w| *w = gauss() * 0.02);
        transpose(&mp.wd, d, hdim, &mut mp.wdt);
        let m = 64;
        let (mut hs, mut ys, mut lab) = (vec![0.0f32; m * d], vec![0usize; m], vec![NONE; m]);
        for (r, &(ti, p)) in samp[..m].iter().enumerate() {
            let (t, p) = (&tr_train[ti as usize], p as usize);
            for (o, v) in hs[r * d..(r + 1) * d].iter_mut().zip(t.h(p, d)) {
                    *o = v;
                }
            ys[r] = t.toks[p + 1];
            lab[r] = hd.of[t.am[p + 1]];
        }
        let loss = |mp: &Map, b: &mut Buf| {
            build_z(&eng, mp, &hs, &ys, &mut b.z);
            let mut gg = zero_grad(d, f, s, hdim);
            let (l, _, nv) = fwd_bwd(mp, &hd, &lab, b, &mut gg);
            (l / nv as f64, gg)
        };
        let (_, g0) = loss(&mp, &mut b);
        for name in ["wt", "wg", "wu", "wd"] {
            let gv: &Vec<f32> = match name { "wt" => &g0.wt, "wg" => &g0.wg, "wu" => &g0.wu, _ => &g0.wd };
            let (i, &an) = gv.iter().enumerate().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())).unwrap();
            let eps = 1e-2f32;
            let mut num = [0.0f64; 2];
            for (k, sgn) in [1.0f32, -1.0].iter().enumerate() {
                let mut m2 = mp.clone();
                match name { "wt" => m2.wt[i] += sgn * eps, "wg" => m2.wg[i] += sgn * eps, "wu" => m2.wu[i] += sgn * eps, _ => { m2.wd[i] += sgn * eps; transpose(&m2.wd, d, hdim, &mut m2.wdt) } }
                num[k] = loss(&m2, &mut b).0;
            }
            let fd = (num[0] - num[1]) / (2.0 * eps as f64);
            println!("  gradcheck {name}[{i}]: analytic {an:+.6e}  numeric {fd:+.6e}  rel {:.2e}", ((an as f64 - fd) / fd.abs().max(1e-12)).abs());
        }
        mp.wd.iter_mut().for_each(|w| *w = 0.0);
        mp.wdt.iter_mut().for_each(|w| *w = 0.0);
    }

    let (mut aw, mut am_, mut ab) = (Adam::new(d * f), Adam::new(d), Adam::new(s));
    let (mut ag, mut au, mut ad) = (Adam::new(hdim * f), Adam::new(hdim * f), Adam::new(d * hdim));
    let lr_mlp = env("E11_LR_MLP", 1e-3) as f32;
    let nb = samp.len() / bs;
    let total_steps = (epochs * nb) as f32;
    let mut step = 0i32;
    let mut rng = 0x9e3779b97f4a7c15u64;
    let mut best = (score0, mp.clone(), 0usize);
    for ep in 1..=epochs {
        let tep = Instant::now();
        // shuffle
        for i in (1..samp.len()).rev() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            samp.swap(i, (rng % (i as u64 + 1)) as usize);
        }
        let mut st = [(0.0f64, 0usize, 0usize); 3];
        for bi in 0..nb {
            let chunk = &samp[bi * bs..(bi + 1) * bs];
            for v in [&mut g.wt, &mut g.wg, &mut g.wu, &mut g.wd, &mut g.mu_h, &mut g.bias] {
                v.par_iter_mut().for_each(|x| *x = 0.0);
            }
            // depth 1: true hidden h_p, true token toks[p+1]
            let mut hs = vec![0.0f32; bs * d];
            let mut ys = vec![0usize; bs];
            let mut lab = vec![NONE; bs];
            for (r, &(ti, p)) in chunk.iter().enumerate() {
                let (t, p) = (&tr_train[ti as usize], p as usize);
                for (o, v) in hs[r * d..(r + 1) * d].iter_mut().zip(t.h(p, d)) {
                    *o = v;
                }
                ys[r] = t.toks[p + 1];
                lab[r] = hd.of[t.am[p + 1]];
            }
            build_z(&eng, &mp, &hs, &ys, &mut b.z);
            let x = fwd_bwd(&mp, &hd, &lab, &mut b, &mut g);
            st[0] = (st[0].0 + x.0, st[0].1 + x.1, st[0].2 + x.2);
            // deeper: own guess ĥ (stop-grad), true token, label further on
            for dep in 2..=depths {
                let hs = b.h[..bs * d].to_vec();
                let mut ys = vec![0usize; bs];
                let mut lab = vec![NONE; bs];
                for (r, &(ti, p)) in chunk.iter().enumerate() {
                    let (t, p) = (&tr_train[ti as usize], p as usize);
                    let ok = (1..dep).all(|j| p + 1 + j < t.toks.len() && t.toks[p + 1 + j] == t.am[p + j]);
                    ys[r] = t.am[p + dep - 1];
                    if ok && p + dep < t.toks.len() {
                        lab[r] = hd.of[t.am[p + dep]];
                    }
                }
                build_z(&eng, &mp, &hs, &ys, &mut b.z);
                let x = fwd_bwd(&mp, &hd, &lab, &mut b, &mut g);
                let k = (dep - 1).min(2);
                st[k] = (st[k].0 + x.0, st[k].1 + x.1, st[k].2 + x.2);
            }
            step += 1;
            let lr = lr0 * 0.5 * (1.0 + (std::f32::consts::PI * step as f32 / total_steps).cos());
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
        }
        let ttr = tep.elapsed().as_secs_f64();
        let r = eval(&eng, &mp, &hd, &tr_test, &pos);
        let tl = |k: usize| if st[k].2 > 0 { format!("d{} loss {:.3} acc {:.3}", k + 1, st[k].0 / st[k].2 as f64, st[k].1 as f64 / st[k].2 as f64) } else { String::new() };
        pr(&format!("epoch {ep}"), r, &format!("| train {} {} | {:.1}s", tl(0), tl(1), ttr));
        let score = r[0] + r[1] * r[0] + r[2] * r[1] * r[0];
        // E11_KEEP_LAST=1: the 30 test seqs come from the same prompt grid as the
        // original train set, so picking by them favours that grid; keep the
        // final map and let the engine's OOD prompts judge it instead.
        if score > best.0 || (ep == epochs && env("E11_KEEP_LAST", 0.0) > 0.0) {
            best = (score, mp.clone(), ep);
        }
    }
    let mp = best.1;
    println!("  best epoch {} (score d1 + d1*d2 + d1*d2*d3 = {:.3})", best.2, best.0);

    if let Ok(path) = std::env::var("E11_SAVE") {
        // linear:  "E11M", f, d, s (u64), mu_z[f], sd_z[f], mu_h[d], wt[d*f], bias[s] (f32), ids[s] (u32)
        // SwiGLU:  "E11N", f, d, s, H (u64), mu_z, sd_z, mu_h, wt, wg[H*f], wu[H*f], wd[d*H], bias (f32), ids (u32)
        let mut buf: Vec<u8> = if hdim > 0 { b"E11N".to_vec() } else { b"E11M".to_vec() };
        let dims: &[usize] = if hdim > 0 { &[f, d, s, hdim] } else { &[f, d, s] };
        for &v in dims {
            buf.extend_from_slice(&(v as u64).to_le_bytes());
        }
        for v in mp.mu_z.iter().chain(&mp.sd_z).chain(&mp.mu_h).chain(&mp.wt).chain(&mp.wg).chain(&mp.wu).chain(&mp.wd).chain(&mp.bias) {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &t in &hd.ids {
            buf.extend_from_slice(&(t as u32).to_le_bytes());
        }
        std::fs::write(&path, &buf)?;
        println!("  saved map to {path}");
    }
    Ok(())
}
