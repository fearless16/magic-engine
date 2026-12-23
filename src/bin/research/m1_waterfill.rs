//! M1: water-filling bit allocation from the measured activation distribution.
//!
//! Question: if each g-column block of a weight matrix gets its own number of
//! bit-planes for the current token, chosen from that token's input x, how
//! many bits per weight does it take to match the output error of uniform
//! b-bit truncation?
//!
//! The error of output row r is sum_j x_j e_rj.  With errors uncorrelated
//! across columns, its energy over all rows is
//!     D = sum_j x_j^2 V_j(b_j),   V_j(b) = sum_r (w_rj - w^_rj(b))^2
//! V_j(b) is exact for the stored Q8_0 weights: keep the top b planes and
//! rebuild at the bucket midpoint; b = 0 skips the column, b = 8 is exact.
//! Rate-distortion: minimize sum_k b_k subject to sum_k D_k(b_k) <= D_target,
//! solved exactly per block by the Lagrangian min_b D_k(b) + mu*b (bisection
//! on mu).  The target is D_target = sum_k D_k(b_u): uniform b_u bits.
//!
//! Formula check: where no clamp binds, the saving over uniform is
//! 1/2 log2(AM/GM) of the block importances A_k = sum_{j in k} x_j^2 c_j,
//! with c_j = V_j(4) * 4^4 (the column's error scale).
//!
//! Batched pass (N = 8 consecutive tokens share one weight read): each block
//! gets the max of the tokens' bits, which still meets every token's target.

use std::collections::BTreeMap;
use std::sync::Mutex;

use rayon::prelude::*;

use crate::model::{KvCache, LAYER_SITES, Linear, Mat, Probe, Q8_BLOCK, Site};
use crate::Ctx;

const NB: usize = 9; // b = 0..=8
const TARGETS: [usize; 6] = [2, 3, 4, 5, 6, 7];
const GRANS: [usize; 2] = [32, 16];
const WIN: usize = 8;
const NT: usize = TARGETS.len();
const NG: usize = GRANS.len();

/// V[j * NB + b]: squared weight error of column j with b planes, summed over
/// every row of every matrix that reads this input.
fn col_err(mats: &[&Linear]) -> Vec<f64> {
    let cols = mats[0].inp;
    let nb = cols / Q8_BLOCK;
    let mut v = vec![0.0f64; cols * NB];
    for m in mats {
        assert_eq!(m.inp, cols);
        let q = m.q8.as_ref().unwrap_or_else(|| panic!("{}: no Q8 payload", m.name));
        let part = (0..m.out)
            .into_par_iter()
            .fold(
                || vec![0.0f64; cols * NB],
                |mut acc, r| {
                    for j in 0..cols {
                        let qv = q.qs[r * cols + j] as i32;
                        let sc = q.scales[r * nb + j / Q8_BLOCK] as f64;
                        for b in 0..NB {
                            let qb = match b {
                                0 => 0,
                                8 => qv,
                                _ => {
                                    let sh = 8 - b;
                                    ((qv >> sh) << sh) + (1 << (sh - 1))
                                }
                            };
                            let e = sc * (qv - qb) as f64;
                            acc[j * NB + b] += e * e;
                        }
                    }
                    acc
                },
            )
            .reduce(
                || vec![0.0f64; cols * NB],
                |mut a, b| {
                    a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
                    a
                },
            );
        v.iter_mut().zip(part).for_each(|(x, y)| *x += y);
    }
    v
}

/// D_k(b) for one token, blocks of g columns.
fn block_d(x: &[f32], v: &[f64], g: usize) -> Vec<[f64; NB]> {
    x.chunks(g)
        .enumerate()
        .map(|(k, xs)| {
            let mut d = [0.0; NB];
            for (i, &xv) in xs.iter().enumerate() {
                let j = k * g + i;
                let x2 = (xv as f64) * (xv as f64);
                for b in 0..NB {
                    d[b] += x2 * v[j * NB + b];
                }
            }
            d
        })
        .collect()
}

/// Fewest total bits with sum_k D_k(b_k) <= target (Lagrangian, exact per block).
fn allocate(d: &[[f64; NB]], target: f64) -> Vec<u8> {
    let pick = |mu: f64, out: &mut Vec<u8>| -> f64 {
        out.clear();
        let mut tot = 0.0;
        for dk in d {
            let (mut bb, mut best) = (8usize, dk[8] + mu * 8.0);
            for b in (0..8).rev() {
                let c = dk[b] + mu * b as f64;
                if c < best {
                    best = c;
                    bb = b;
                }
            }
            out.push(bb as u8);
            tot += dk[bb];
        }
        tot
    };
    let mut bits = Vec::with_capacity(d.len());
    let hi0 = d.iter().map(|dk| dk[0]).fold(0.0f64, f64::max) * 2.0 + 1e-300;
    // mu = hi0 gives all zeros; if even that meets the target, we are done.
    if pick(hi0, &mut bits) <= target {
        return bits;
    }
    let (mut lo, mut hi) = (hi0 * 1e-30, hi0);
    if pick(lo, &mut bits) > target {
        // target below what even (almost) full precision gives: full bits.
        return vec![8; d.len()];
    }
    for _ in 0..60 {
        let mid = (lo * hi).sqrt();
        if pick(mid, &mut bits) <= target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    pick(lo, &mut bits);
    bits
}

/// 1/2 log2(AM/GM) of positive values (zeros dropped from both).
fn half_log_am_gm(a: impl Iterator<Item = f64>) -> f64 {
    let (mut s, mut ls, mut n) = (0.0, 0.0, 0usize);
    for v in a {
        if v > 0.0 {
            s += v;
            ls += v.ln();
            n += 1;
        }
    }
    if n == 0 {
        return 0.0;
    }
    let am = s / n as f64;
    let gm = (ls / n as f64).exp();
    0.5 * (am / gm).log2()
}

#[derive(Default, Clone)]
struct Acc {
    rows: usize,
    wins: usize,
    /// sum over rows of mean block bits, [gran][target]
    bits1: [[f64; NT]; NG],
    /// sum over windows of mean block bits (max over the window's rows)
    bitsn: [[f64; NT]; NG],
    /// sum over rows of the formula prediction 1/2 log2(AM/GM)
    pred_col: f64,
    pred_blk: [f64; NG],
    /// same for the raw activation x^2 alone (no weight factor)
    pred_x: f64,
}

struct WfProbe<'a> {
    /// (layer, site index) -> V
    v: &'a BTreeMap<(usize, usize), Vec<f64>>,
    acc: Mutex<BTreeMap<(usize, usize), Acc>>,
}

impl Probe for WfProbe<'_> {
    fn on_input(&mut self, layer: usize, site: Site, x: &mut Mat) {
        let Some(v) = self.v.get(&(layer, site.index())) else { return };
        let cols = x.cols;
        // per row: bits[gran][target] -> Vec<u8> per block, plus predictions
        struct RowOut {
            bits: Vec<Vec<Vec<u8>>>,
            pred_col: f64,
            pred_blk: [f64; NG],
            pred_x: f64,
        }
        let rows: Vec<RowOut> = (0..x.rows)
            .into_par_iter()
            .map(|r| {
                let xr = x.row(r);
                let c = |j: usize| v[j * NB + 4] * 256.0;
                let pred_col = half_log_am_gm((0..cols).map(|j| (xr[j] as f64).powi(2) * c(j)));
                let pred_x = half_log_am_gm(xr.iter().map(|&t| (t as f64).powi(2)));
                let mut pred_blk = [0.0; NG];
                let mut bits = Vec::with_capacity(NG);
                for (gi, &g) in GRANS.iter().enumerate() {
                    let d = block_d(xr, v, g);
                    pred_blk[gi] = half_log_am_gm(
                        (0..cols / g).map(|k| (k * g..(k + 1) * g).map(|j| (xr[j] as f64).powi(2) * c(j)).sum::<f64>()),
                    );
                    let per_t: Vec<Vec<u8>> = TARGETS
                        .iter()
                        .map(|&bu| {
                            let target: f64 = d.iter().map(|dk| dk[bu]).sum();
                            allocate(&d, target)
                        })
                        .collect();
                    bits.push(per_t);
                }
                RowOut { bits, pred_col, pred_blk, pred_x }
            })
            .collect();
        let mut map = self.acc.lock().unwrap();
        let a = map.entry((layer, site.index())).or_default();
        let mean = |b: &[u8]| b.iter().map(|&x| x as f64).sum::<f64>() / b.len() as f64;
        for ro in &rows {
            a.rows += 1;
            a.pred_col += ro.pred_col;
            a.pred_x += ro.pred_x;
            for gi in 0..NG {
                a.pred_blk[gi] += ro.pred_blk[gi];
                for ti in 0..NT {
                    a.bits1[gi][ti] += mean(&ro.bits[gi][ti]);
                }
            }
        }
        for w in rows.chunks_exact(WIN) {
            a.wins += 1;
            for gi in 0..NG {
                for ti in 0..NT {
                    let nblk = w[0].bits[gi][ti].len();
                    let mx: Vec<u8> = (0..nblk).map(|k| w.iter().map(|ro| ro.bits[gi][ti][k]).max().unwrap()).collect();
                    a.bitsn[gi][ti] += mean(&mx);
                }
            }
        }
    }
}

fn site_mats<'a>(ctx: &'a Ctx, layer: usize, site: Site) -> Vec<&'a Linear> {
    let m = &ctx.model;
    if site == Site::Head {
        return vec![&m.embd];
    }
    let l = &m.layers[layer];
    match site {
        Site::AttnIn => vec![&l.wq, &l.wk, &l.wv],
        Site::AttnOut => vec![&l.wo],
        Site::FfnIn => vec![&l.wg, &l.wu],
        Site::FfnDown => vec![&l.wd],
        Site::Head => unreachable!(),
    }
}

pub fn run(ctx: &Ctx) {
    let m = &ctx.model;
    let nl = m.cfg.n_layer;
    println!("## M1 water-filling: bits per weight from the activation distribution (Q8_0, 8 planes)");
    println!("target = output-error energy of uniform b_u-plane truncation; allocation per token per g-column block");
    let t0 = std::time::Instant::now();
    let mut keys: Vec<(usize, Site)> = (0..nl).flat_map(|l| LAYER_SITES.iter().map(move |&s| (l, s))).collect();
    keys.push((nl, Site::Head));
    let mut v = BTreeMap::new();
    let mut bytes = BTreeMap::new();
    for &(l, s) in &keys {
        let mats = site_mats(ctx, l, s);
        bytes.insert((l, s.index()), mats.iter().map(|x| (x.out * x.inp) as f64).sum::<f64>());
        v.insert((l, s.index()), col_err(&mats));
    }
    eprintln!("[m1] column error tables in {:.1}s", t0.elapsed().as_secs_f64());

    let mut probe = WfProbe { v: &v, acc: Mutex::new(BTreeMap::new()) };
    let mut ntok = 0;
    for seg in &ctx.corpus.eval {
        let mut cache = KvCache::new(&m.cfg);
        let _ = m.forward(&seg.tokens, &mut cache, &mut probe);
        ntok += seg.tokens.len();
        eprintln!("[m1] {} ({} tok) done at {:.1}s", seg.name, seg.tokens.len(), t0.elapsed().as_secs_f64());
    }
    let acc = probe.acc.into_inner().unwrap();
    println!("tokens: {ntok} over {} eval segments; batched window N={WIN}", ctx.corpus.eval.len());

    // ---- per site type, averaged over layers (row-weighted) ----
    let mut sites: Vec<Site> = LAYER_SITES.to_vec();
    sites.push(Site::Head);
    println!();
    println!("### per site (mean over layers). pred = 1/2 log2(AM/GM): x2 = activation alone, col = x^2*c_j, blk32/blk16 = per block");
    println!("bits needed to match uniform b_u (N=1 g32 | N=1 g16 | N=8 g32):");
    for &s in &sites {
        let mut tot = Acc::default();
        for ((_, si), a) in acc.iter().filter(|((_, si), _)| *si == s.index()) {
            let _ = si;
            tot.rows += a.rows;
            tot.wins += a.wins;
            tot.pred_col += a.pred_col;
            tot.pred_x += a.pred_x;
            for gi in 0..NG {
                tot.pred_blk[gi] += a.pred_blk[gi];
                for ti in 0..NT {
                    tot.bits1[gi][ti] += a.bits1[gi][ti];
                    tot.bitsn[gi][ti] += a.bitsn[gi][ti];
                }
            }
        }
        let r = tot.rows.max(1) as f64;
        let w = tot.wins.max(1) as f64;
        println!(
            "{:<9} pred x2 {:.2}  col {:.2}  blk32 {:.2}  blk16 {:.2}",
            s.name(),
            tot.pred_x / r,
            tot.pred_col / r,
            tot.pred_blk[0] / r,
            tot.pred_blk[1] / r
        );
        let mut line = String::from("          ");
        for (ti, &bu) in TARGETS.iter().enumerate() {
            line.push_str(&format!(
                " b{bu}: {:.2}|{:.2}|{:.2}",
                tot.bits1[0][ti] / r,
                tot.bits1[1][ti] / r,
                tot.bitsn[0][ti] / w
            ));
        }
        println!("{line}");
    }

    // ---- whole model: bytes fraction r = sum(bytes*bits) / (sum(bytes)*8) ----
    println!();
    println!("### whole model: weight-read fraction r vs uniform b_u/8 (layers only | with head)");
    for (ti, &bu) in TARGETS.iter().enumerate() {
        let mut row = format!("b_u={bu} uniform r={:.3}:", bu as f64 / 8.0);
        for (label, gi, batched) in [("N1 g32", 0, false), ("N1 g16", 1, false), ("N8 g32", 0, true)] {
            let (mut num_l, mut den_l, mut num_h, mut den_h) = (0.0, 0.0, 0.0, 0.0);
            for (&(l, si), a) in &acc {
                let b = if batched { a.bitsn[gi][ti] / a.wins.max(1) as f64 } else { a.bits1[gi][ti] / a.rows.max(1) as f64 };
                let by = bytes[&(l, si)];
                num_h += by * b;
                den_h += by * 8.0;
                if l < nl {
                    num_l += by * b;
                    den_l += by * 8.0;
                }
            }
            row.push_str(&format!("  {label} {:.3} | {:.3}", num_l / den_l, num_h / den_h));
        }
        println!("{row}");
    }

    // ---- per layer at b_u = 4, g32, N=1 ----
    let ti4 = TARGETS.iter().position(|&b| b == 4).unwrap();
    println!();
    println!("### per layer: bits to match uniform 4 (g32, N=1) and pred blk32, sites attn_in/attn_out/ffn_in/ffn_down");
    for l in 0..nl {
        let mut row = format!("L{l:02}");
        for s in LAYER_SITES {
            if let Some(a) = acc.get(&(l, s.index())) {
                let r = a.rows.max(1) as f64;
                row.push_str(&format!("  {:<8} {:.2} ({:.2})", s.name(), a.bits1[0][ti4] / r, a.pred_blk[0] / r));
            }
        }
        println!("{row}");
    }
    eprintln!("[m1] total {:.1}s", t0.elapsed().as_secs_f64());
}
