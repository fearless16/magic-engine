//! E5: "I am neuron A, I can only produce outputs in [lo, hi]" -- certified
//! output ranges for FFN gate neurons via clustering.
//!
//! Group the rows of W_gate into C clusters (centroid c, radius r).  For any
//! input h, every neuron i in a cluster satisfies
//!     g_i = w_i . h  <=  c . h + r * |h|          (Cauchy-Schwarz, exact)
//! so if that bound is below tau, the whole cluster's silu(g) is certified
//! tiny without reading its weights.  We also test a probabilistic bound
//! c . h + z * r * |h| / sqrt(d) (random-direction residual), and compare
//! both with the oracle fraction of neurons that actually have g < tau.

use rayon::prelude::*;

use crate::model::{Mat, Probe, Site, dot, matmul};
use crate::util::kmeans;
use crate::{Ctx, reference};

struct FfnInCapture {
    rows: Vec<Vec<f32>>, // per layer, row-major
}

impl Probe for FfnInCapture {
    fn on_input(&mut self, layer: usize, site: Site, x: &mut Mat) {
        if site == Site::FfnIn {
            self.rows[layer].extend_from_slice(&x.data);
        }
    }
}

pub fn run(ctx: &Ctx) {
    let m = &ctx.model;
    let cfg = &m.cfg;
    let d = cfg.d;
    println!("## E5 certified neuron output ranges (cluster bounds on W_gate)");
    let mut cap = FfnInCapture { rows: vec![Vec::new(); cfg.n_layer] };
    for seg in &ctx.corpus.eval {
        let _ = reference(m, seg, &mut cap);
    }
    let taus = [-1.0f32, -2.0, -3.0];
    let cs = [16usize, 64, 256, 1024];
    let z = 4.0f32;
    let layers: Vec<usize> = vec![0, 3, 7, 13, 20, cfg.n_layer - 1];
    println!("silu(-1)={:.3} silu(-2)={:.3} silu(-3)={:.3}", -1.0 / (1.0 + 1f32.exp()), -2.0 / (1.0 + 2f32.exp()), -3.0 / (1.0 + 3f32.exp()));
    println!("{:>4} {:>5} {:>5} | {:>8} {:>10} {:>10} {:>10}", "L", "C", "tau", "oracle", "exact-cert", "prob-cert", "prob-prec");

    // all layers in parallel; print in order afterwards
    let out: Vec<Vec<String>> = layers
        .par_iter()
        .map(|&l| {
            let lay = &m.layers[l];
            let wg = &lay.wg;
            let h = &cap.rows[l];
            let n = h.len() / d;
            let hm = Mat { rows: n, cols: d, data: h.clone() };
            let g = matmul(&hm, &wg.w, wg.out); // [n, ffn]
            let hn: Vec<f32> = (0..n).map(|t| dot(hm.row(t), hm.row(t)).sqrt()).collect();
            let mut lines = Vec::new();
            for &c in &cs {
                let cent = kmeans(&wg.w, d, c, 8, 1234 + l as u64, true);
                let assign: Vec<usize> =
                    (0..wg.out).into_par_iter().map(|i| crate::util::nearest(&cent, d, wg.row(i))).collect();
                let mut rad = vec![0.0f32; c];
                for (i, &a) in assign.iter().enumerate() {
                    let r = crate::util::dist2(wg.row(i), &cent[a * d..(a + 1) * d]).sqrt();
                    rad[a] = rad[a].max(r);
                }
                let ch = matmul(&hm, &cent, c); // [n, c]
                for &tau in &taus {
                    let (mut orc, mut ex, mut pr, mut pr_ok) = (0usize, 0usize, 0usize, 0usize);
                    for t in 0..n {
                        for i in 0..wg.out {
                            let a = assign[i];
                            let gi = g.data[t * wg.out + i];
                            let base = ch.data[t * c + a];
                            if gi < tau {
                                orc += 1;
                            }
                            if base + rad[a] * hn[t] < tau {
                                ex += 1;
                            }
                            if base + z * rad[a] * hn[t] / (d as f32).sqrt() < tau {
                                pr += 1;
                                if gi < tau {
                                    pr_ok += 1;
                                }
                            }
                        }
                    }
                    let tot = (n * wg.out) as f64;
                    lines.push(format!(
                        "{:>4} {:>5} {:>5.1} | {:>8.3} {:>10.4} {:>10.4} {:>10.4}",
                        l,
                        c,
                        tau,
                        orc as f64 / tot,
                        ex as f64 / tot,
                        pr as f64 / tot,
                        pr_ok as f64 / pr.max(1) as f64
                    ));
                }
            }
            lines
        })
        .collect();
    for ls in out {
        for s in ls {
            println!("{s}");
        }
    }
    println!("(oracle = fraction of (token,neuron) with g<tau; cert = fraction proven without reading w_i; prec = fraction of prob-certified that are truly < tau)");
}

trait RowAccess {
    fn row(&self, i: usize) -> &[f32];
}
impl RowAccess for crate::model::Linear {
    fn row(&self, i: usize) -> &[f32] {
        &self.w[i * self.inp..(i + 1) * self.inp]
    }
}
