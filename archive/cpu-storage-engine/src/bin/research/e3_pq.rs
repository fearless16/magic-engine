//! E3: activation product quantization ("multiplication becomes lookup").
//!
//! If every matmul input x can be replaced by a code -- per v-dim subspace
//! one of K centroids, after a random Hadamard rotation and per-token RMS
//! scaling -- then W x = s * sum_j T_j[code_j] with T_j = (W R^T)_j C
//! precomputed offline.  Per token we read out*(in/v) table entries instead
//! of out*in weights (v x fewer reads, no multiplies), at a storage cost of
//! K/v entries per weight.  The question is purely empirical: how few bits
//! per activation dimension does the model tolerate?

use std::collections::HashMap;

use rayon::prelude::*;

use crate::model::{LAYER_SITES, Mat, Probe, Site};
use crate::util::{Rng, Rotation, kmeans, nearest};
use crate::{Ctx, NoProbe, reference};

struct Capture {
    data: HashMap<(usize, Site), Vec<f32>>,
}

impl Probe for Capture {
    fn on_input(&mut self, layer: usize, site: Site, x: &mut Mat) {
        self.data.entry((layer, site)).or_default().extend_from_slice(&x.data);
    }
}

struct Book {
    v: usize,
    cent: Vec<f32>,
    rot: Rotation,
}

fn rot_seed(layer: usize, site: Site) -> u64 {
    (layer as u64) * 1000 + site.index() as u64 + 77
}

fn normalize_rotate(row: &mut [f32], rot: &Rotation) -> f32 {
    let rms = (row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32).sqrt().max(1e-12);
    for v in row.iter_mut() {
        *v /= rms;
    }
    rot.forward(row);
    rms
}

fn train(cap: &[f32], width: usize, rot: &Rotation, v: usize, k: usize, seed: u64) -> Vec<f32> {
    let rows = cap.len() / width;
    // Rotated, normalised calibration rows split into v-dim sub-vectors;
    // one codebook shared by all subspaces of this (layer, site).
    let mut rng = Rng::new(seed);
    let max_pts = 32768usize;
    let total = rows * (width / v);
    let prob = max_pts as f64 / total as f64;
    let mut pts = Vec::with_capacity((max_pts + 1024) * v);
    let mut buf = vec![0.0f32; width];
    for r in 0..rows {
        buf.copy_from_slice(&cap[r * width..(r + 1) * width]);
        normalize_rotate(&mut buf, rot);
        for sv in buf.chunks_exact(v) {
            if prob >= 1.0 || rng.f64() < prob {
                pts.extend_from_slice(sv);
            }
        }
    }
    kmeans(&pts, v, k, 12, seed, false)
}

struct PqProbe<'a> {
    books: &'a HashMap<(usize, Site), Book>,
    sites: Vec<Site>,
}

impl Probe for PqProbe<'_> {
    fn on_input(&mut self, layer: usize, site: Site, x: &mut Mat) {
        if !self.sites.contains(&site) {
            return;
        }
        let Some(book) = self.books.get(&(layer, site)) else { return };
        x.data.par_chunks_mut(x.cols).for_each(|row| {
            let rms = normalize_rotate(row, &book.rot);
            for sv in row.chunks_exact_mut(book.v) {
                let j = nearest(&book.cent, book.v, sv);
                sv.copy_from_slice(&book.cent[j * book.v..(j + 1) * book.v]);
            }
            book.rot.inverse(row);
            for v in row.iter_mut() {
                *v *= rms;
            }
        });
    }
}

pub fn run(ctx: &Ctx) {
    let m = &ctx.model;
    let cfg = &m.cfg;
    println!("## E3 activation product quantization: W x -> sum of table lookups");
    let mut cap = Capture { data: HashMap::new() };
    for seg in &ctx.corpus.calib {
        let _ = reference(m, seg, &mut cap);
    }
    let cap = cap.data;
    let mut keys: Vec<(usize, Site)> = cap.keys().cloned().filter(|(_, s)| *s != Site::Head).collect();
    keys.sort_by_key(|(l, s)| (*l, s.index()));
    let calib_rows: usize = ctx.corpus.calib.iter().map(|s| s.tokens.len()).sum();
    eprintln!("  captured {} (layer,site) streams, {} calibration rows", keys.len(), calib_rows);

    let base = crate::eval_with(ctx, m, || NoProbe);
    println!("dense reference: top1={:.4} KL={:.5}", base.top1(), base.kl());
    println!(
        "{:<8} {:>8} {:>10} {:>12} {:>9} | {:>8} {:>9}",
        "(v,K)", "bits/dim", "read b/w", "store x int8", "mult-free", "top1", "KL"
    );
    let configs: [(usize, usize); 7] = [(1, 16), (2, 16), (2, 256), (4, 256), (4, 16), (8, 256), (8, 16)];
    let mut results = Vec::new();
    for (v, k) in configs {
        let t0 = std::time::Instant::now();
        let books: HashMap<(usize, Site), Book> = keys
            .par_iter()
            .map(|&(l, site)| {
                let width = site.width(cfg);
                let rot = Rotation::new(width, rot_seed(l, site));
                let cent = train(&cap[&(l, site)], width, &rot, v, k, rot_seed(l, site) * 31 + v as u64);
                ((l, site), Book { v, cent, rot })
            })
            .collect();
        let train_s = t0.elapsed().as_secs_f64();
        let all = crate::eval_with(ctx, m, || PqProbe { books: &books, sites: LAYER_SITES.to_vec() });
        let bits = (k as f64).log2() / v as f64;
        // reading one int8 table entry per (output, subspace) -> 8/v bits per weight
        let read = 8.0 / v as f64;
        let store = k as f64 / v as f64;
        println!(
            "({},{:<3}) {:>8.3} {:>10.2} {:>12.1} {:>8}x | {:>8.4} {:>9.5}   (train {:.1}s)",
            v,
            k,
            bits,
            read,
            store,
            v,
            all.top1(),
            all.kl(),
            train_s
        );
        results.push(((v, k), all.top1(), all.kl()));
        // Per-site ablation for the configs that matter for the bandwidth story.
        if (v, k) == (4, 16) || (v, k) == (8, 256) {
            for site in LAYER_SITES {
                let s = crate::eval_with(ctx, m, || PqProbe { books: &books, sites: vec![site] });
                println!("      only {:<9} top1={:.4} KL={:.5}", site.name(), s.top1(), s.kl());
            }
        }
    }
    println!("note: the LM head (tied embedding) is left dense here; tables add their own int8 rounding (not simulated).");
}
