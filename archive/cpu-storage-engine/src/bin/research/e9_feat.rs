//! E9: does the model's own (free) final hidden state predict the token
//! after next, through one closed-form linear map?
//!
//! The verify pass already produces, for the row at position p, the
//! RMS-normed final hidden h_p and the model's next token y = argmax(E h_p).
//! What the drafter has to guess is the token after y.  The LM head is the
//! tied embedding E, so it is enough to guess h_{p+1}:
//!
//!   h_{p+1}  ~  mu + W^T z,     z = standardize([h_p ; e(y)])
//!
//! W is the ridge solution (Z^T Z + lam I)^{-1} Z^T H: no gradient
//! training, one F x F Cholesky (F = 2d).  Chained: feed the guessed
//! hidden back with the guessed token to go deeper.
//!
//! Compared on held-out sequences against the hash-bucket drafter (E7) at
//! the very same positions: top-1 accuracy at depth 1..3, top-4 recall, and
//! how often the two are right on different positions (complementarity).

use std::arch::x86_64::*;
use std::io;
use std::path::Path;
use std::time::Instant;

use rayon::prelude::*;

use crate::e7_amortize::{Memory, Seq, Src, draft, parse_seqs};
use crate::e8_engine::{Engine, QAct, qmatmul};

const NONE: usize = usize::MAX;

/// Run a sequence through the engine (chunked causal prefill) and return
/// (hidden [len x d], argmax [len]).
fn trace(eng: &Engine, toks: &[usize]) -> (Vec<f32>, Vec<usize>) {
    let d = eng.d;
    let mut cache = eng.new_cache();
    let mut hid = Vec::with_capacity(toks.len() * d);
    let mut am = Vec::with_capacity(toks.len());
    for chunk in toks.chunks(32) {
        let pars: Vec<usize> = (0..chunk.len()).map(|i| if i == 0 { NONE } else { i - 1 }).collect();
        let po = eng.forward_tree(chunk, &pars, &cache);
        eng.commit(&mut cache, &po.kv, &(0..chunk.len()).collect::<Vec<_>>());
        hid.extend_from_slice(&po.hidden);
        am.extend_from_slice(&po.argmax);
    }
    (hid, am)
}

#[target_feature(enable = "avx512f,fma")]
unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    unsafe {
        let mut acc = _mm512_setzero_ps();
        let mut i = 0;
        while i + 16 <= a.len() {
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(a.as_ptr().add(i)), _mm512_loadu_ps(b.as_ptr().add(i)), acc);
            i += 16;
        }
        let mut s = _mm512_reduce_add_ps(acc);
        while i < a.len() {
            s += a[i] * b[i];
            i += 1;
        }
        s
    }
}

struct Ridge {
    f: usize,
    d: usize,
    mu_z: Vec<f32>,
    sd_z: Vec<f32>,
    mu_h: Vec<f32>,
    /// W[i][c], F x d
    w: Vec<f32>,
}

impl Ridge {
    fn predict(&self, z: &[f32], out: &mut [f32]) {
        let mut zs = vec![0.0f32; self.f];
        for i in 0..self.f {
            zs[i] = (z[i] - self.mu_z[i]) / self.sd_z[i];
        }
        out.copy_from_slice(&self.mu_h);
        for i in 0..self.f {
            let a = zs[i];
            let row = &self.w[i * self.d..(i + 1) * self.d];
            for (o, w) in out.iter_mut().zip(row) {
                *o += a * w;
            }
        }
    }
}

/// Normal equations, accumulated once; solved per lambda.
struct Normal {
    f: usize,
    d: usize,
    n: usize,
    mu_z: Vec<f32>,
    sd_z: Vec<f32>,
    mu_h: Vec<f32>,
    g: Vec<f64>, // F x F (upper filled)
    b: Vec<f64>, // F x d
}

fn accumulate(z: &[f32], h: &[f32], f: usize, d: usize) -> Normal {
    let n = z.len() / f;
    let mut mu_z = vec![0.0f64; f];
    let mut sq_z = vec![0.0f64; f];
    let mut mu_h = vec![0.0f64; d];
    for s in 0..n {
        for i in 0..f {
            let v = z[s * f + i] as f64;
            mu_z[i] += v;
            sq_z[i] += v * v;
        }
        for c in 0..d {
            mu_h[c] += h[s * d + c] as f64;
        }
    }
    let mu_z: Vec<f32> = mu_z.iter().map(|v| (v / n as f64) as f32).collect();
    let sd_z: Vec<f32> = sq_z
        .iter()
        .zip(&mu_z)
        .map(|(q, &m)| (((q / n as f64) - (m as f64) * (m as f64)).max(1e-12)).sqrt() as f32)
        .collect();
    let mu_h: Vec<f32> = mu_h.iter().map(|v| (v / n as f64) as f32).collect();

    let mut g = vec![0.0f64; f * f];
    let mut b = vec![0.0f64; f * d];
    const CH: usize = 1024;
    let mut zt = vec![0.0f32; f * CH];
    let mut ht = vec![0.0f32; d * CH];
    let mut s0 = 0;
    while s0 < n {
        let m = (n - s0).min(CH);
        zt.iter_mut().for_each(|v| *v = 0.0);
        ht.iter_mut().for_each(|v| *v = 0.0);
        for s in 0..m {
            for i in 0..f {
                zt[i * CH + s] = (z[(s0 + s) * f + i] - mu_z[i]) / sd_z[i];
            }
            for c in 0..d {
                ht[c * CH + s] = h[(s0 + s) * d + c] - mu_h[c];
            }
        }
        g.par_chunks_mut(f).zip(b.par_chunks_mut(d)).enumerate().for_each(|(i, (gr, br))| {
            let zi = &zt[i * CH..i * CH + m];
            for j in i..f {
                gr[j] += unsafe { dot_f32(zi, &zt[j * CH..j * CH + m]) } as f64;
            }
            for c in 0..d {
                br[c] += unsafe { dot_f32(zi, &ht[c * CH..c * CH + m]) } as f64;
            }
        });
        s0 += m;
    }
    for i in 0..f {
        for j in 0..i {
            g[i * f + j] = g[j * f + i];
        }
    }
    Normal { f, d, n, mu_z, sd_z, mu_h, g, b }
}

fn solve(nm: &Normal, lam: f64) -> Ridge {
    let (f, d) = (nm.f, nm.d);
    // Cholesky G + lam I = L L^T (row-major lower)
    let mut l = vec![0.0f64; f * f];
    for j in 0..f {
        let ljj = {
            let r = &l[j * f..j * f + j];
            let s: f64 = r.iter().map(|v| v * v).sum();
            (nm.g[j * f + j] + lam - s).max(1e-12).sqrt()
        };
        l[j * f + j] = ljj;
        let (head, tail) = l.split_at_mut((j + 1) * f);
        let lj = &head[j * f..j * f + j];
        tail.par_chunks_mut(f).enumerate().for_each(|(ii, ri)| {
            let i = j + 1 + ii;
            let s: f64 = ri[..j].iter().zip(lj).map(|(a, b)| a * b).sum();
            ri[j] = (nm.g[i * f + j] - s) / ljj;
        });
    }
    // solve for all d right-hand sides, split by column blocks
    let mut y = nm.b.clone(); // F x d
    let nblk = 16;
    let bw = d.div_ceil(nblk);
    let cols: Vec<(usize, usize)> = (0..nblk).map(|k| (k * bw, ((k + 1) * bw).min(d))).filter(|(a, b)| a < b).collect();
    let solved: Vec<Vec<f64>> = cols
        .par_iter()
        .map(|&(c0, c1)| {
            let w = c1 - c0;
            let mut m = vec![0.0f64; f * w];
            for i in 0..f {
                m[i * w..(i + 1) * w].copy_from_slice(&y[i * d + c0..i * d + c1]);
            }
            // forward: L u = b
            for i in 0..f {
                let (done, rest) = m.split_at_mut(i * w);
                let ri = &mut rest[..w];
                for k in 0..i {
                    let a = l[i * f + k];
                    if a != 0.0 {
                        for (x, u) in ri.iter_mut().zip(&done[k * w..(k + 1) * w]) {
                            *x -= a * u;
                        }
                    }
                }
                let inv = 1.0 / l[i * f + i];
                ri.iter_mut().for_each(|x| *x *= inv);
            }
            // backward: L^T x = u
            for i in (0..f).rev() {
                let inv = 1.0 / l[i * f + i];
                let ri: Vec<f64> = m[i * w..(i + 1) * w].iter().map(|x| x * inv).collect();
                m[i * w..(i + 1) * w].copy_from_slice(&ri);
                for k in 0..i {
                    let a = l[i * f + k];
                    for (x, u) in m[k * w..(k + 1) * w].iter_mut().zip(&ri) {
                        *x -= a * u;
                    }
                }
            }
            m
        })
        .collect();
    for (&(c0, c1), m) in cols.iter().zip(&solved) {
        let w = c1 - c0;
        for i in 0..f {
            y[i * d + c0..i * d + c1].copy_from_slice(&m[i * w..(i + 1) * w]);
        }
    }
    Ridge { f, d, mu_z: nm.mu_z.clone(), sd_z: nm.sd_z.clone(), mu_h: nm.mu_h.clone(), w: y.iter().map(|&v| v as f32).collect() }
}

/// top-4 token ids of E h for every row of `hs`
fn head_top4(eng: &Engine, hs: &[f32]) -> Vec<[usize; 4]> {
    let d = eng.d;
    let n = hs.len() / d;
    let mut out = Vec::with_capacity(n);
    let mut qa = QAct::default();
    let mut y = Vec::new();
    for c0 in (0..n).step_by(64) {
        let m = (n - c0).min(64);
        qa.quantize(&hs[c0 * d..(c0 + m) * d], m, d, None);
        qmatmul(&eng.embd, &qa, &mut y);
        let v = eng.vocab;
        let tops: Vec<[usize; 4]> = (0..m)
            .into_par_iter()
            .map(|r| {
                let row = &y[r * v..(r + 1) * v];
                let mut best = [(f32::NEG_INFINITY, 0usize); 4];
                for (j, &x) in row.iter().enumerate() {
                    if x > best[3].0 {
                        let mut k = 3;
                        while k > 0 && x > best[k - 1].0 {
                            best[k] = best[k - 1];
                            k -= 1;
                        }
                        best[k] = (x, j);
                    }
                }
                [best[0].1, best[1].1, best[2].1, best[3].1]
            })
            .collect();
        out.extend(tops);
    }
    out
}

pub fn run(model: &Path, corpus: &Path) -> io::Result<()> {
    let t0 = Instant::now();
    let (eng, _idx) = Engine::load(model)?;
    let d = eng.d;
    let f = 2 * d;
    let all = parse_seqs(&std::fs::read_to_string(corpus)?);
    let n_train: usize = std::env::var("E9_TRAIN").ok().and_then(|s| s.parse().ok()).unwrap_or(200);
    let n_test: usize = std::env::var("E9_TEST").ok().and_then(|s| s.parse().ok()).unwrap_or(30);
    let train_all: Vec<&Seq> = all.iter().enumerate().filter(|(i, _)| i % 10 != 0).map(|(_, s)| s).collect();
    let test: Vec<&Seq> = all.iter().enumerate().filter(|(i, _)| i % 10 == 0).map(|(_, s)| s).take(n_test).collect();
    let mem = Memory::build(&train_all);
    println!("E9 hidden-state predictor | model {} | train seqs {} | test seqs {}", model.display(), n_train, test.len());

    let mut erow = vec![0.0f32; d];
    // ---- training samples ----
    let mut z = Vec::new();
    let mut h = Vec::new();
    let mut consistent = (0usize, 0usize);
    for s in train_all.iter().take(n_train) {
        let (hid, am) = trace(&eng, &s.toks);
        let len = s.toks.len();
        for p in s.gen_start.saturating_sub(1)..len.saturating_sub(2) {
            consistent.1 += 1;
            if s.toks[p + 1] != am[p] {
                continue;
            }
            consistent.0 += 1;
            z.extend_from_slice(&hid[p * d..(p + 1) * d]);
            eng.embd.row_f32(s.toks[p + 1], &mut erow);
            z.extend_from_slice(&erow);
            h.extend_from_slice(&hid[(p + 1) * d..(p + 2) * d]);
        }
    }
    let n = z.len() / f;
    println!(
        "  traced train in {:.1}s: {} samples (CPU argmax == corpus token on {:.1}% of positions)",
        t0.elapsed().as_secs_f64(),
        n,
        100.0 * consistent.0 as f64 / consistent.1.max(1) as f64
    );
    let t1 = Instant::now();
    let nm = accumulate(&z, &h, f, d);
    drop(z);
    drop(h);
    println!("  normal equations F={} in {:.1}s", f, t1.elapsed().as_secs_f64());

    // ---- test traces ----
    struct T {
        toks: Vec<usize>,
        gen_start: usize,
        hid: Vec<f32>,
        am: Vec<usize>,
    }
    let tests: Vec<T> = test
        .iter()
        .map(|s| {
            let (hid, am) = trace(&eng, &s.toks);
            T { toks: s.toks.clone(), gen_start: s.gen_start, hid, am }
        })
        .collect();

    // positions: p with toks[p+1] == am[p]; label_k = am[p+k] (needs consistency along the chain)
    let mut pos: Vec<(usize, usize)> = Vec::new(); // (test idx, p)
    for (ti, t) in tests.iter().enumerate() {
        for p in t.gen_start.saturating_sub(1)..t.toks.len().saturating_sub(4) {
            if t.toks[p + 1] == t.am[p] {
                pos.push((ti, p));
            }
        }
    }
    println!("  test positions: {}", pos.len());

    // bucket drafter at the same positions: history = toks[..=p+1]
    let mut bucket_top: Vec<Option<usize>> = Vec::with_capacity(pos.len());
    {
        let mut cur = usize::MAX;
        let mut ctx = Memory::empty();
        let mut upto = 0;
        for &(ti, p) in &pos {
            let t = &tests[ti];
            if ti != cur {
                cur = ti;
                ctx = Memory::empty();
                upto = 1;
            }
            while upto <= p + 1 {
                ctx.insert(&t.toks, upto);
                upto += 1;
            }
            let c = draft(&t.toks[..=p + 1], &mem, &ctx, Src::Both);
            bucket_top.push(c.iter().max_by(|a, b| a.1.partial_cmp(&b.1).unwrap()).map(|x| x.0));
        }
    }
    let lab = |k: usize, i: usize| -> Option<usize> {
        // label at depth k (1 = token after y): am[p+k], valid if chain consistent
        let (ti, p) = pos[i];
        let t = &tests[ti];
        for j in 1..k {
            if t.toks[p + 1 + j] != t.am[p + j] {
                return None;
            }
        }
        Some(t.am[p + k])
    };
    let nb = pos.len();
    let b_acc = (0..nb).filter(|&i| bucket_top[i].is_some() && bucket_top[i] == lab(1, i)).count();
    let b_cov = bucket_top.iter().filter(|x| x.is_some()).count();
    println!(
        "  bucket (E7 both): depth-1 top-1 {:.3}  (proposes on {:.3} of positions)",
        b_acc as f64 / nb as f64,
        b_cov as f64 / nb as f64
    );

    let lams: Vec<f64> = std::env::var("E9_LAMS")
        .ok()
        .map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or(vec![1e-3, 1e-2, 1e-1]);
    for &lr in &lams {
        let t2 = Instant::now();
        let rg = solve(&nm, lr * nm.n as f64);
        if let Ok(path) = std::env::var("E9_SAVE") {
            if lr == lams[0] {
                // f, d (u64) then mu_z[f], sd_z[f], mu_h[d], w[f*d] (f32 LE)
                let mut buf: Vec<u8> = Vec::with_capacity(16 + 4 * (2 * f + d + f * d));
                buf.extend_from_slice(&(f as u64).to_le_bytes());
                buf.extend_from_slice(&(d as u64).to_le_bytes());
                for v in rg.mu_z.iter().chain(&rg.sd_z).chain(&rg.mu_h).chain(&rg.w) {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                std::fs::write(&path, &buf)?;
                println!("  saved ridge (lam={lr}) to {path}");
            }
        }
        // chain up to depth 3
        let mut hcur: Vec<f32> = Vec::with_capacity(nb * d);
        let mut ycur: Vec<usize> = Vec::with_capacity(nb);
        for &(ti, p) in &pos {
            hcur.extend_from_slice(&tests[ti].hid[p * d..(p + 1) * d]);
            ycur.push(tests[ti].toks[p + 1]);
        }
        let mut alive = vec![true; nb];
        let mut line = format!("  ridge lam={lr:<6}:");
        let mut d1: Vec<[usize; 4]> = Vec::new();
        for depth in 1..=3 {
            let mut hn = vec![0.0f32; nb * d];
            hn.par_chunks_mut(d).enumerate().for_each(|(i, o)| {
                let mut zz = vec![0.0f32; f];
                zz[..d].copy_from_slice(&hcur[i * d..(i + 1) * d]);
                eng.embd.row_f32(ycur[i], &mut zz[d..]);
                rg.predict(&zz, o);
            });
            let tops = head_top4(&eng, &hn);
            let mut ok = 0;
            let mut tot = 0;
            for i in 0..nb {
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
            // depth-k "chain alive" accuracy among positions with a valid label
            line += &format!("  d{depth} chain {:.3}", ok as f64 / tot.max(1) as f64);
            if depth == 1 {
                let r4 = (0..nb).filter(|&i| lab(1, i).map(|l| tops[i].contains(&l)).unwrap_or(false)).count();
                line += &format!(" (top4 {:.3})", r4 as f64 / nb as f64);
                d1 = tops.clone();
            }
            ycur = tops.iter().map(|t| t[0]).collect();
            hcur = hn;
        }
        // complementarity with the bucket at depth 1
        let (mut both, mut only_r, mut only_b) = (0, 0, 0);
        for i in 0..nb {
            let l = lab(1, i);
            let r = Some(d1[i][0]) == l;
            let b = bucket_top[i].is_some() && bucket_top[i] == l;
            match (r, b) {
                (true, true) => both += 1,
                (true, false) => only_r += 1,
                (false, true) => only_b += 1,
                _ => {}
            }
        }
        println!("{line}");
        println!(
            "      depth-1: both right {:.3} | ridge only {:.3} | bucket only {:.3} | oracle {:.3}   ({:.1}s)",
            both as f64 / nb as f64,
            only_r as f64 / nb as f64,
            only_b as f64 / nb as f64,
            (both + only_r + only_b) as f64 / nb as f64,
            t2.elapsed().as_secs_f64()
        );
    }
    Ok(())
}
