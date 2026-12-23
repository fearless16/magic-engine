//! E12: a lossless certificate for the LM-head argmax that does not read
//! every row.
//!
//! The head is 152k rows x 1024 (155 MB of the 633 MB a pass reads, ~25%
//! of t(1)).  Greedy decoding only needs argmax_r <W_r, h>.  Rotate into an
//! orthonormal basis V ordered by the energy of h (eigenvectors of E[h hᵀ]):
//!
//!   <W_r, h> = Σ_i A_ri z_i,   A = W V,  z = Vᵀ h
//!
//! Split at k: the head part is computed, the tail is bounded by
//! Cauchy-Schwarz, and the int8 kernel's own deviation from the real dot
//! is bounded by the activation rounding (|x - dx q| <= dx/2 per element):
//!
//!   kernel_r <= Σ_{i<k} A_ri z_i + |A_r,>=k| |z_>=k| + Σ_b (dx_b/2) Σ_{i in b}|W_ri| + fp
//!
//! Every row whose bound is below the best exact logit can never be the
//! argmax, so it is never read.  This experiment measures, on real hidden
//! states of the model: how many rows survive at each k (and so how many
//! bytes a progressive two-stage head would read), and whether the bound
//! is ever violated (it must not be).
//!
//! Notes on rigor: A is computed here with an f32 GEMM and V comes from an
//! f64 eigensolver cast to f32, so the identity above holds to ~1e-6
//! relative; the margins below include a term for that, and violations are
//! counted against the exact kernel output.  A production build would form
//! A in f64 offline and store the exact storage error per row.

use std::io;
use std::path::Path;
use std::time::Instant;

use rayon::prelude::*;

use crate::e11_ce::gemm_nt;
use crate::e8_engine::{Engine, QAct, qmatmul};

const STAGES: [usize; 6] = [16, 32, 64, 128, 256, 512];

fn read_trace(path: &Path, d: usize) -> io::Result<Vec<(Vec<u32>, Vec<f32>)>> {
    let raw = std::fs::read(path)?;
    let mut off = 0usize;
    let mut rd = |n: usize| {
        let s = &raw[off..off + n];
        off += n;
        s
    };
    let n = u64::from_le_bytes(rd(8).try_into().unwrap()) as usize;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let len = u64::from_le_bytes(rd(8).try_into().unwrap()) as usize;
        let am: Vec<u32> = rd(4 * len).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let hid: Vec<f32> = rd(4 * len * d).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        out.push((am, hid));
    }
    Ok(out)
}

// ------------------------------------------------- symmetric eigensolver
// Householder tridiagonalization + implicit QL (the classic tred2 / tql2
// pair).  `v` is row-major n x n; on return column j of `v` is the
// eigenvector of eigenvalue d[j].

fn tred2(v: &mut [Vec<f64>], d: &mut [f64], e: &mut [f64]) {
    let n = d.len();
    for j in 0..n {
        d[j] = v[n - 1][j];
    }
    for i in (1..n).rev() {
        let mut scale = 0.0;
        let mut h = 0.0;
        for k in 0..i {
            scale += d[k].abs();
        }
        if scale == 0.0 {
            e[i] = d[i - 1];
            for j in 0..i {
                d[j] = v[i - 1][j];
                v[i][j] = 0.0;
                v[j][i] = 0.0;
            }
        } else {
            for k in 0..i {
                d[k] /= scale;
                h += d[k] * d[k];
            }
            let mut f = d[i - 1];
            let mut g = h.sqrt();
            if f > 0.0 {
                g = -g;
            }
            e[i] = scale * g;
            h -= f * g;
            d[i - 1] = f - g;
            for j in 0..i {
                e[j] = 0.0;
            }
            for j in 0..i {
                f = d[j];
                v[j][i] = f;
                g = e[j] + v[j][j] * f;
                for k in j + 1..i {
                    g += v[k][j] * d[k];
                    e[k] += v[k][j] * f;
                }
                e[j] = g;
            }
            f = 0.0;
            for j in 0..i {
                e[j] /= h;
                f += e[j] * d[j];
            }
            let hh = f / (h + h);
            for j in 0..i {
                e[j] -= hh * d[j];
            }
            for j in 0..i {
                f = d[j];
                g = e[j];
                for k in j..i {
                    v[k][j] -= f * e[k] + g * d[k];
                }
                d[j] = v[i - 1][j];
                v[i][j] = 0.0;
            }
        }
        d[i] = h;
    }
    for i in 0..n - 1 {
        v[n - 1][i] = v[i][i];
        v[i][i] = 1.0;
        let h = d[i + 1];
        if h != 0.0 {
            for k in 0..=i {
                d[k] = v[k][i + 1] / h;
            }
            for j in 0..=i {
                let mut g = 0.0;
                for k in 0..=i {
                    g += v[k][i + 1] * v[k][j];
                }
                for k in 0..=i {
                    v[k][j] -= g * d[k];
                }
            }
        }
        for k in 0..=i {
            v[k][i + 1] = 0.0;
        }
    }
    for j in 0..n {
        d[j] = v[n - 1][j];
        v[n - 1][j] = 0.0;
    }
    v[n - 1][n - 1] = 1.0;
    e[0] = 0.0;
}

/// `vt` is the transpose of tred2's `v` (row j = column j), so the Givens
/// rotations below touch two contiguous rows.
fn tql2(vt: &mut [Vec<f64>], d: &mut [f64], e: &mut [f64]) {
    let n = d.len();
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;
    let mut f = 0.0;
    let mut tst1 = 0.0f64;
    let eps = 2f64.powi(-52);
    for l in 0..n {
        tst1 = tst1.max(d[l].abs() + e[l].abs());
        let mut m = l;
        while m < n - 1 && e[m].abs() > eps * tst1 {
            m += 1;
        }
        if m > l {
            loop {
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
                for x in d.iter_mut().skip(l + 2) {
                    *x -= h;
                }
                f += h;
                p = d[m];
                let mut c = 1.0;
                let mut c2 = c;
                let mut c3 = c;
                let el1 = e[l + 1];
                let mut s = 0.0;
                let mut s2 = 0.0;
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
                    let (lo, hi) = vt.split_at_mut(i + 1);
                    let (a, b) = (&mut lo[i], &mut hi[0]);
                    for k in 0..n {
                        let hk = b[k];
                        b[k] = s * a[k] + c * hk;
                        a[k] = c * a[k] - s * hk;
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
}

/// Eigen-decomposition of a symmetric n x n matrix: (eigenvalues
/// descending, eigenvectors as rows in the same order).
fn eig_sym(c: &[f64], n: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let mut v: Vec<Vec<f64>> = (0..n).map(|i| c[i * n..(i + 1) * n].to_vec()).collect();
    let mut d = vec![0.0; n];
    let mut e = vec![0.0; n];
    tred2(&mut v, &mut d, &mut e);
    let mut vt: Vec<Vec<f64>> = (0..n).map(|j| (0..n).map(|k| v[k][j]).collect()).collect();
    tql2(&mut vt, &mut d, &mut e);
    let mut ord: Vec<usize> = (0..n).collect();
    ord.sort_by(|&a, &b| d[b].partial_cmp(&d[a]).unwrap());
    (ord.iter().map(|&i| d[i]).collect(), ord.iter().map(|&i| vt[i].clone()).collect())
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * p).round() as usize]
}

pub fn run(model: &Path, train: &Path, test: &Path) -> io::Result<()> {
    let t_all = Instant::now();
    let (eng, _) = Engine::load(model)?;
    let d = eng.d;
    let rows = eng.vocab;
    assert_eq!(eng.embd.rows, rows);
    let nb = d / 32;
    println!("E12 lossless head certificate: head {rows} x {d} ({:.1} MB int8)", eng.embd.bytes() as f64 / 1e6);

    // ---- energy basis of h from training hidden states ----
    let tr = read_trace(train, d)?;
    let all_tr: usize = tr.iter().map(|(a, _)| a.len()).sum();
    let ntr = 48_000usize.min(all_tr) / 16 * 16;
    let stride = (all_tr / ntr).max(1);
    let mut ht = vec![0.0f32; d * ntr]; // [d, ntr]
    {
        let mut c = 0usize;
        let mut j = 0usize;
        'o: for (_, hid) in &tr {
            for h in hid.chunks_exact(d) {
                if c % stride == 0 {
                    for (i, &x) in h.iter().enumerate() {
                        ht[i * ntr + j] = x;
                    }
                    j += 1;
                    if j == ntr {
                        break 'o;
                    }
                }
                c += 1;
            }
        }
    }
    drop(tr);
    let t0 = Instant::now();
    let mut cm = vec![0.0f32; d * d];
    gemm_nt(&ht, &ht, &mut cm, d, d, ntr, false);
    drop(ht);
    let c64: Vec<f64> = cm.iter().map(|&x| x as f64 / ntr as f64).collect();
    let (lam, vecs) = eig_sym(&c64, d);
    let tot: f64 = lam.iter().sum();
    // check: |C v - lambda v| for the top vector, and orthonormality
    let res0 = {
        let v = &vecs[0];
        (0..d).map(|i| ((0..d).map(|k| c64[i * d + k] * v[k]).sum::<f64>() - lam[0] * v[i]).powi(2)).sum::<f64>().sqrt()
    };
    let vt: Vec<f32> = vecs.iter().flat_map(|v| v.iter().map(|&x| x as f32)).collect(); // row i = eigvec i
    let orth = {
        let mut g = vec![0.0f32; d * d];
        gemm_nt(&vt, &vt, &mut g, d, d, d, false);
        let mut s = 0.0f64;
        for i in 0..d {
            for j in 0..d {
                let t = g[i * d + j] as f64 - if i == j { 1.0 } else { 0.0 };
                s += t * t;
            }
        }
        s.sqrt()
    };
    print!("  basis from {ntr} train states in {:.1}s | top eig residual {res0:.2e} | |VVᵀ-I|_F {orth:.2e} | energy:", t0.elapsed().as_secs_f64());
    for &k in &STAGES {
        print!(" k{k} {:.3}", lam[..k].iter().sum::<f64>() / tot);
    }
    println!();

    // ---- rotated head A = W V, tail norms, per-block |W| sums ----
    let t0 = Instant::now();
    let mut w = vec![0.0f32; rows * d];
    w.par_chunks_mut(d).enumerate().for_each(|(r, o)| eng.embd.row_f32(r, o));
    let mut a = vec![0.0f32; rows * d];
    gemm_nt(&w, &vt, &mut a, rows, d, d, false);
    let ns = STAGES.len();
    let mut tn = vec![0.0f32; rows * ns]; // |A_r,>=k|
    let mut wn = vec![0.0f32; rows]; // |W_r|
    let mut wmax = vec![0.0f32; rows]; // max |W_ri| = 127 * max_b dw_b (Q8_0)
    let mut mb = vec![0.0f32; rows * nb]; // Σ_{i in b} |W_ri|
    tn.par_chunks_mut(ns).zip(wn.par_iter_mut()).zip(wmax.par_iter_mut()).zip(mb.par_chunks_mut(nb)).enumerate().for_each(|(r, (((t, wnr), wmr), m))| {
        let ar = &a[r * d..(r + 1) * d];
        let mut suf = vec![0.0f64; d + 1];
        for i in (0..d).rev() {
            suf[i] = suf[i + 1] + (ar[i] as f64).powi(2);
        }
        for (s, &k) in STAGES.iter().enumerate() {
            t[s] = suf[k].sqrt() as f32;
        }
        let wr = &w[r * d..(r + 1) * d];
        *wnr = wr.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt() as f32;
        *wmr = wr.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        for b in 0..nb {
            m[b] = wr[b * 32..(b + 1) * 32].iter().map(|x| x.abs()).sum();
        }
    });
    drop(w);
    println!("  rotated head + row stats in {:.1}s", t0.elapsed().as_secs_f64());

    // ---- evaluate on held-out hidden states ----
    let te = read_trace(test, d)?;
    let all_te: usize = te.iter().map(|(a, _)| a.len()).sum();
    let npos: usize = std::env::var("E12_POS").ok().and_then(|s| s.parse().ok()).unwrap_or(600);
    let st = (all_te / npos).max(1);
    let hs: Vec<&[f32]> = te.iter().flat_map(|(_, h)| h.chunks_exact(d)).step_by(st).take(npos).collect();
    let mut qa = QAct::default();
    let mut y = Vec::new();
    let kmax = *STAGES.last().unwrap();
    // per stage, per position: survivors (exact) / survivors (coarse eps) / violations
    let mut surv = vec![Vec::<f64>::new(); ns];
    let mut surv_c = vec![Vec::<f64>::new(); ns];
    let mut viol = vec![0usize; ns];
    let mut tail_ratio = vec![Vec::<f64>::new(); ns];
    let (mut gap_med, mut eps_med, mut fp_med, mut ctop) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let t0 = Instant::now();
    for h in &hs {
        qa.quantize(h, 1, d, None);
        qmatmul(&eng.embd, &qa, &mut y);
        let (best_r, best) = y.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b });
        let dx = qa.block_scales(0).to_vec();
        let dxmax = dx.iter().cloned().fold(0.0f32, f32::max);
        // z = V h, tail norms of z
        let z: Vec<f32> = (0..d).map(|i| vt[i * d..(i + 1) * d].iter().zip(h.iter()).map(|(a, b)| a * b).sum()).collect();
        let mut zsuf = vec![0.0f64; d + 1];
        for i in (0..d).rev() {
            zsuf[i] = zsuf[i + 1] + (z[i] as f64).powi(2);
        }
        let zt: Vec<f32> = STAGES.iter().map(|&k| zsuf[k].sqrt() as f32).collect();
        let hn = zsuf[0].sqrt() as f32;
        for s in 0..ns {
            tail_ratio[s].push((zt[s] / hn) as f64);
        }
        // Σ_b dx_b Σ|q_b| <= Σ|h| + 16 dx_b per block (rounding)
        let sb: f32 = (0..nb).map(|b| h[b * 32..(b + 1) * 32].iter().map(|x| x.abs()).sum::<f32>() + 16.0 * dx[b]).sum();
        // per row: (survive exact eps, survive coarse eps, violation) per stage
        let res: Vec<[u32; 18]> = (0..rows)
            .into_par_iter()
            .chunks(2048)
            .map(|rr| {
                let mut c = [0u32; 18];
                for r in rr {
                    let ar = &a[r * d..r * d + kmax];
                    let m = &mb[r * nb..(r + 1) * nb];
                    let eps: f32 = (0..nb).map(|b| 0.5001 * dx[b] * m[b]).sum();
                    let l1: f32 = m.iter().sum();
                    let eps_c = 0.5001 * dxmax * l1;
                    // kernel fp error: gamma * 383 * Σ_b dw_b dx_b Σ|q_x| (unsigned-offset
                    // accumulation + correction), plus basis non-orthogonality and the
                    // f32 GEMM / projection error of A and z.
                    let fp = 4e-6 * 383.0 * (wmax[r] / 127.0) * sb + (2.0 * orth as f32 + 1.2e-4 * (kmax as f32).sqrt()) * wn[r] * hn;
                    let mut acc = 0.0f32;
                    let mut absacc = 0.0f32;
                    let mut i0 = 0;
                    for (s, &k) in STAGES.iter().enumerate() {
                        for i in i0..k {
                            let p = ar[i] * z[i];
                            acc += p;
                            absacc += p.abs();
                        }
                        i0 = k;
                        let base = acc + tn[r * ns + s] * zt[s] + fp + 1e-5 * absacc;
                        let u = base + eps;
                        let uc = base + eps_c;
                        if u >= best {
                            c[s] += 1;
                        }
                        if uc >= best {
                            c[6 + s] += 1;
                        }
                        if u < y[r] {
                            c[12 + s] += 1;
                        }
                    }
                }
                c
            })
            .collect();
        for s in 0..ns {
            surv[s].push(res.iter().map(|c| c[s] as f64).sum());
            surv_c[s].push(res.iter().map(|c| c[6 + s] as f64).sum());
            viol[s] += res.iter().map(|c| c[12 + s] as usize).sum::<usize>();
        }
        // scale diagnostics for this position
        let mut ys: Vec<f64> = y.iter().map(|&v| v as f64).collect();
        let med = pct(&mut ys, 0.5);
        gap_med.push(best as f64 - med);
        let r = best_r;
        eps_med.push((0..nb).map(|b| 0.5001 * dx[b] * mb[r * nb + b]).sum::<f32>() as f64);
        fp_med.push((4e-6 * 383.0 * (wmax[r] / 127.0) * sb + (2.0 * orth as f32 + 1.2e-4 * (kmax as f32).sqrt()) * wn[r] * hn) as f64);
        ctop.push((tn[r * ns + 2] * zt[2]) as f64);
    }
    println!(
        "  {} held-out states in {:.1}s | best-median logit gap p50 {:.2} | quant eps p50 {:.3} | fp margin p50 {:.4} | tail term@k64 (argmax row) p50 {:.2}",
        hs.len(),
        t0.elapsed().as_secs_f64(),
        pct(&mut gap_med, 0.5),
        pct(&mut eps_med, 0.5),
        pct(&mut fp_med, 0.5),
        pct(&mut ctop, 0.5)
    );
    println!("\n  {:>5} {:>9} {:>10} {:>10} {:>10} {:>10} {:>12} {:>10}", "k", "|z_tail|/|z|", "surv p50", "surv p90", "surv p99", "surv max", "coarse p50", "violations");
    let mut sp50 = vec![0.0; ns];
    let mut smean = vec![0.0; ns];
    for s in 0..ns {
        let tr50 = pct(&mut tail_ratio[s], 0.5);
        let (p50, p90, p99, mx) = (pct(&mut surv[s], 0.5), pct(&mut surv[s], 0.9), pct(&mut surv[s], 0.99), pct(&mut surv[s], 1.0));
        sp50[s] = p50;
        smean[s] = surv[s].iter().sum::<f64>() / surv[s].len() as f64;
        let _ = p90;
        println!(
            "  {:>5} {:>12.3} {:>10.0} {:>10.0} {:>10.0} {:>10.0} {:>12.0} {:>10}",
            STAGES[s],
            tr50,
            p50,
            p90,
            p99,
            mx,
            pct(&mut surv_c[s], 0.5),
            viol[s]
        );
    }
    // progressive two-stage head: stage 1 = k1 dims (f16) on all rows, stage 2
    // = dims k1..k2 for stage-1 survivors, exact int8 rows for stage-2 survivors.
    let full = eng.embd.bytes() as f64;
    println!("\n  progressive head bytes (mean survivors), vs full head {:.1} MB:", full / 1e6);
    let row_exact = (d + nb * 2) as f64;
    for s1 in 0..ns {
        for s2 in s1..ns {
            let k1 = STAGES[s1] as f64;
            let k2 = STAGES[s2] as f64;
            let b1 = rows as f64 * (2.0 * k1 + 4.0 * 2.0);
            let b2 = if s2 > s1 { smean[s1] * 2.0 * (k2 - k1) } else { 0.0 };
            let b3 = smean[s2] * row_exact;
            let tot = b1 + b2 + b3;
            if tot < full * 0.35 {
                println!("    k1 {:>3} -> k2 {:>3}: {:>6.2} MB ({:.1}x less)", STAGES[s1], STAGES[s2], tot / 1e6, full / tot);
            }
        }
    }
    println!("  total {:.1}s", t_all.elapsed().as_secs_f64());
    Ok(())
}
