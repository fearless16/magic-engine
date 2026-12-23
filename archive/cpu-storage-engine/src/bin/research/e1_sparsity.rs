//! E1: activation sparsity and the union of active sets over k tokens.
//!
//! Question: if each token only needs the top (1-s) fraction of input
//! channels at a matmul site, how many distinct channels does a window of k
//! consecutive tokens need?  If the union stays close to (1-s) instead of
//! the independent-chance value 1 - s^k, then multi-token decoding
//! (speculation / Jacobi / MTP) keeps the sparsity bandwidth win.

use std::collections::HashMap;

use rayon::prelude::*;

use crate::model::{LAYER_SITES, Mat, Probe, Site};
use crate::util::abs_quantile;
use crate::{Ctx, NoProbe, reference};

const SPARS: [f64; 3] = [0.5, 0.7, 0.9];
const WINDOWS: [usize; 5] = [1, 2, 4, 8, 16];

/// Per (layer, site, s): bitset rows (one Vec<u64> per token).
struct MaskProbe {
    masks: HashMap<(usize, usize, usize), Vec<Vec<u64>>>,
}

impl Probe for MaskProbe {
    fn on_input(&mut self, layer: usize, site: Site, x: &mut Mat) {
        if site == Site::Head {
            return;
        }
        let w = x.cols;
        let words = w.div_ceil(64);
        let per_row: Vec<Vec<Vec<u64>>> = (0..x.rows)
            .into_par_iter()
            .map(|r| {
                let row = x.row(r);
                SPARS
                    .iter()
                    .map(|&s| {
                        let thr = abs_quantile(row, s);
                        let mut bits = vec![0u64; words];
                        for (i, v) in row.iter().enumerate() {
                            if v.abs() >= thr {
                                bits[i / 64] |= 1 << (i % 64);
                            }
                        }
                        bits
                    })
                    .collect()
            })
            .collect();
        for (si, _) in SPARS.iter().enumerate() {
            let e = self.masks.entry((layer, site.index(), si)).or_default();
            for r in &per_row {
                e.push(r[si].clone());
            }
        }
    }
}

/// Zero all but the top (1-s) |x| per row at the given sites (TEAL-style).
pub struct SparsifyProbe {
    pub s: f64,
    pub sites: Vec<Site>,
}

impl Probe for SparsifyProbe {
    fn on_input(&mut self, _layer: usize, site: Site, x: &mut Mat) {
        if !self.sites.contains(&site) {
            return;
        }
        let s = self.s;
        x.data.par_chunks_mut(x.cols).for_each(|row| {
            let thr = abs_quantile(row, s);
            for v in row.iter_mut() {
                if v.abs() < thr {
                    *v = 0.0;
                }
            }
        });
    }
}

fn popcount(b: &[u64]) -> u32 {
    b.iter().map(|w| w.count_ones()).sum()
}

pub fn run(ctx: &Ctx) {
    let m = &ctx.model;
    let cfg = &m.cfg;
    println!("## E1 activation sparsity: union of top-(1-s) active sets over k-token windows");

    // Collect masks per segment separately (windows must not span segments).
    let seg_masks: Vec<HashMap<(usize, usize, usize), Vec<Vec<u64>>>> = ctx
        .corpus
        .eval
        .iter()
        .map(|seg| {
            let mut p = MaskProbe { masks: HashMap::new() };
            let _ = reference(m, seg, &mut p);
            p.masks
        })
        .collect();

    // union[(site, si, ki)] averaged over layers; also per-layer for detail.
    println!("union fraction of channels needed by a k-token window (mean over layers; indep = 1-s^k)");
    print!("{:<9} {:>4} ", "site", "s");
    for k in WINDOWS {
        print!("{:>8}", format!("k={k}"));
    }
    println!("   | indep k=4  k=16");
    let mut detail: Vec<(usize, Site, f64, Vec<f64>)> = Vec::new();
    for site in LAYER_SITES {
        let width = site.width(cfg) as f64;
        for (si, &s) in SPARS.iter().enumerate() {
            let per_layer: Vec<Vec<f64>> = (0..cfg.n_layer)
                .into_par_iter()
                .map(|l| {
                    WINDOWS
                        .iter()
                        .map(|&k| {
                            let mut acc = 0.0;
                            let mut n = 0usize;
                            for sm in &seg_masks {
                                let rows = &sm[&(l, site.index(), si)];
                                // skip row 0 (attention-sink token)
                                let mut st = 1;
                                while st + k <= rows.len() {
                                    let mut u = rows[st].clone();
                                    for r in &rows[st + 1..st + k] {
                                        for (a, b) in u.iter_mut().zip(r) {
                                            *a |= b;
                                        }
                                    }
                                    acc += popcount(&u) as f64 / width;
                                    n += 1;
                                    st += k;
                                }
                            }
                            acc / n.max(1) as f64
                        })
                        .collect()
                })
                .collect();
            let mean: Vec<f64> = (0..WINDOWS.len())
                .map(|ki| per_layer.iter().map(|v| v[ki]).sum::<f64>() / cfg.n_layer as f64)
                .collect();
            print!("{:<9} {:>4.1} ", site.name(), s);
            for v in &mean {
                print!("{:>8.3}", v);
            }
            println!("   | {:>9.3} {:>5.3}", 1.0 - s.powi(4), 1.0 - s.powi(16));
            if (s - 0.7).abs() < 1e-9 {
                for l in [0, 1, cfg.n_layer / 4, cfg.n_layer / 2, 3 * cfg.n_layer / 4, cfg.n_layer - 1] {
                    detail.push((l, site, s, per_layer[l].clone()));
                }
            }
        }
    }
    println!("per-layer detail at s=0.7 (union for k=1,2,4,8,16):");
    for (l, site, _, v) in &detail {
        let vs: Vec<String> = v.iter().map(|x| format!("{x:.3}")).collect();
        println!("  L{:<2} {:<9} {}", l, site.name(), vs.join(" "));
    }

    // Hot-neuron concentration: how many channels cover 80% / 90% of keep events.
    println!("hot-channel concentration (fraction of channels holding X% of all 'kept' events; uniform = X):");
    for site in LAYER_SITES {
        for (si, &s) in SPARS.iter().enumerate() {
            let w = site.width(cfg);
            let res: Vec<(f64, f64)> = (0..cfg.n_layer)
                .into_par_iter()
                .map(|l| {
                    let mut cnt = vec![0u64; w];
                    for sm in &seg_masks {
                        for row in &sm[&(l, site.index(), si)] {
                            for (i, c) in cnt.iter_mut().enumerate() {
                                if row[i / 64] >> (i % 64) & 1 == 1 {
                                    *c += 1;
                                }
                            }
                        }
                    }
                    cnt.sort_unstable_by(|a, b| b.cmp(a));
                    let total: u64 = cnt.iter().sum();
                    let mut cum = 0u64;
                    let (mut f80, mut f90) = (1.0, 1.0);
                    let mut got80 = false;
                    for (i, c) in cnt.iter().enumerate() {
                        cum += c;
                        if !got80 && cum as f64 >= 0.8 * total as f64 {
                            f80 = (i + 1) as f64 / w as f64;
                            got80 = true;
                        }
                        if cum as f64 >= 0.9 * total as f64 {
                            f90 = (i + 1) as f64 / w as f64;
                            break;
                        }
                    }
                    (f80 / (1.0 - s), f90 / (1.0 - s))
                })
                .collect();
            let a80 = res.iter().map(|r| r.0).sum::<f64>() / res.len() as f64;
            let a90 = res.iter().map(|r| r.1).sum::<f64>() / res.len() as f64;
            println!(
                "  {:<9} s={:.1}: 80% of events in {:.3}x(1-s) channels, 90% in {:.3}x(1-s)  (uniform: 0.80x / 0.90x)",
                site.name(),
                s,
                a80,
                a90
            );
        }
    }
    drop(seg_masks);

    // Quality cost of input sparsification.
    println!("quality under TEAL-style magnitude sparsification (vs dense reference):");
    let base = crate::eval_with(ctx, m, || NoProbe);
    println!("  dense                 top1={:.4} KL={:.5}", base.top1(), base.kl());
    for (label, sites) in [
        ("ffn_down only", vec![Site::FfnDown]),
        ("all 4 sites", LAYER_SITES.to_vec()),
    ] {
        for s in [0.3, 0.5, 0.7, 0.9] {
            let sc = crate::eval_with(ctx, m, || SparsifyProbe { s, sites: sites.clone() });
            println!("  {:<14} s={:.1}   top1={:.4} KL={:.5}", label, s, sc.top1(), sc.kl());
        }
    }
}
