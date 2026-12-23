//! E4: how much of the residual stream is a function of the last n tokens?
//!
//! If the state after layer L depends (almost) only on the local n-gram, the
//! first L layers of a decode step can be replaced by a precomputed lookup
//! keyed on that n-gram (an Engram-style table) and the remaining layers run
//! normally against the real KV cache.  We measure
//!   (a) cosine(residual_L with n-token window + sink, residual_L with full context)
//!   (b) splice: window residual at layer L -> layers L..end with the full
//!       KV cache -> logits, vs the dense reference (top-1, KL)
//!   (c) window-only model: does n tokens of context alone give the same top-1?

use std::collections::HashMap;

use crate::model::{Kv, KvCache, Mat, Probe, RowMeta};
use crate::util::{cosine, kl_top1};
use crate::{Ctx, NoProbe};

const NS: [usize; 6] = [1, 2, 4, 8, 16, 32];
const SPLICE_L: [usize; 6] = [1, 2, 4, 7, 10, 14];
const SPLICE_N: [usize; 4] = [2, 4, 8, 16];
const PER_SEG: usize = 16;

/// Records residual rows (selected row indices) entering each layer.
struct ResidCapture {
    rows: Vec<usize>,
    /// layer -> [row_sel][d]
    out: HashMap<usize, Vec<Vec<f32>>>,
}

impl Probe for ResidCapture {
    fn on_residual(&mut self, layer: usize, x: &Mat) {
        let v = self.rows.iter().map(|&r| x.row(r).to_vec()).collect();
        self.out.insert(layer, v);
    }
}

pub fn run(ctx: &Ctx) {
    let m = &ctx.model;
    let cfg = &m.cfg;
    let nl = cfg.n_layer;
    println!("## E4 n-gram determinism of the residual stream (Engram-style layer skipping)");

    let show_layers: Vec<usize> = vec![1, 2, 4, 7, 10, 14, 20, nl - 1, nl];
    // cos[(n, layer)] sums
    let mut cos_sum: HashMap<(usize, usize), f64> = HashMap::new();
    let mut win_top1: HashMap<usize, (usize, f64)> = HashMap::new();
    let mut splice: HashMap<(usize, usize), (usize, f64)> = HashMap::new();
    let mut count = 0usize;

    for (seg, r) in ctx.corpus.eval.iter().zip(&ctx.refs) {
        let len = seg.tokens.len();
        if len < 48 {
            continue;
        }
        let pos: Vec<usize> = (0..PER_SEG).map(|i| 40 + i * (len - 41) / PER_SEG).collect();

        // Full-context run: residuals at sampled positions + KV cache.
        let mut cache = KvCache::new(cfg);
        let mut full = ResidCapture { rows: pos.clone(), out: HashMap::new() };
        {
            let meta: Vec<RowMeta> = (0..len).map(|i| RowMeta { pos: i, seq: 0, past_len: 0 }).collect();
            let x = m.embed(&seg.tokens);
            let _ = m.run_layers(x, 0, nl, &meta, Kv::Append(&mut cache), &mut full);
        }

        // Windowed runs, all batched: one seq id per (n, position).
        let mut toks = Vec::new();
        let mut meta = Vec::new();
        let mut last_row: HashMap<(usize, usize), usize> = HashMap::new();
        let mut seq = 0u32;
        for &n in &NS {
            for (pi, &t) in pos.iter().enumerate() {
                let start = (t + 1).saturating_sub(n);
                if start > 0 {
                    toks.push(seg.tokens[0]);
                    meta.push(RowMeta { pos: 0, seq, past_len: 0 });
                }
                for i in start..=t {
                    toks.push(seg.tokens[i]);
                    meta.push(RowMeta { pos: i, seq, past_len: 0 });
                }
                last_row.insert((n, pi), toks.len() - 1);
                seq += 1;
            }
        }
        let mut sel: Vec<((usize, usize), usize)> = last_row.iter().map(|(k, v)| (*k, *v)).collect();
        sel.sort();
        let mut wcap = ResidCapture { rows: sel.iter().map(|s| s.1).collect(), out: HashMap::new() };
        let x = m.embed(&toks);
        let _ = m.run_layers(x, 0, nl, &meta, Kv::None, &mut wcap);
        let sel_index: HashMap<(usize, usize), usize> = sel.iter().enumerate().map(|(i, s)| (s.0, i)).collect();

        // (a) cosine
        for &n in &NS {
            for pi in 0..pos.len() {
                let si = sel_index[&(n, pi)];
                for l in 1..=nl {
                    let c = cosine(&wcap.out[&l][si], &full.out[&l][pi]);
                    *cos_sum.entry((n, l)).or_default() += c;
                }
            }
        }
        // (c) window-only next token
        for &n in &NS {
            let mut fin = Mat::zeros(pos.len(), cfg.d);
            for pi in 0..pos.len() {
                fin.row_mut(pi).copy_from_slice(&wcap.out[&nl][sel_index[&(n, pi)]]);
            }
            let logits = m.head(&fin, &mut NoProbe);
            let e = win_top1.entry(n).or_default();
            for (pi, &t) in pos.iter().enumerate() {
                let (hit, kl) = kl_top1(&r.logp[t], r.top1[t], logits.row(pi));
                e.0 += hit as usize;
                e.1 += kl;
            }
        }
        // (b) splice: window residual at L, then layers L.. with the full cache
        for &l in &SPLICE_L {
            let mut rows = Vec::new();
            let mut smeta = Vec::new();
            let mut keys = Vec::new();
            for &n in &SPLICE_N {
                for (pi, &t) in pos.iter().enumerate() {
                    rows.push(wcap.out[&l][sel_index[&(n, pi)]].clone());
                    smeta.push(RowMeta { pos: t, seq: keys.len() as u32, past_len: t });
                    keys.push((n, t));
                }
            }
            let mut x = Mat::zeros(rows.len(), cfg.d);
            for (i, rw) in rows.iter().enumerate() {
                x.row_mut(i).copy_from_slice(rw);
            }
            let y = m.run_layers(x, l, nl, &smeta, Kv::ReadOnly(&cache), &mut NoProbe);
            let logits = m.head(&y, &mut NoProbe);
            for (i, &(n, t)) in keys.iter().enumerate() {
                let (hit, kl) = kl_top1(&r.logp[t], r.top1[t], logits.row(i));
                let e = splice.entry((l, n)).or_default();
                e.0 += hit as usize;
                e.1 += kl;
            }
        }
        count += pos.len();
    }

    let c = count as f64;
    println!("(a) cosine(window residual, full-context residual) entering layer L, {count} positions");
    print!("{:>6}", "n\\L");
    for l in &show_layers {
        print!("{:>8}", l);
    }
    println!();
    for &n in &NS {
        print!("{:>6}", n);
        for l in &show_layers {
            print!("{:>8.4}", cos_sum[&(n, *l)] / c);
        }
        println!();
    }
    println!("(c) model sees only last n tokens (+sink): next-token top1 agreement / KL vs full context");
    for &n in &NS {
        let (h, kl) = win_top1[&n];
        println!("  n={:<3} top1={:.4} KL={:.4}", n, h as f64 / c, kl / c);
    }
    println!("(b) splice: layers 0..L from n-gram window, L..end with full KV cache (top1 / KL)");
    print!("{:>6}", "L\\n");
    for n in SPLICE_N {
        print!("{:>18}", format!("n={n}"));
    }
    println!();
    for &l in &SPLICE_L {
        print!("{:>6}", l);
        for &n in &SPLICE_N {
            let (h, kl) = splice[&(l, n)];
            print!("{:>18}", format!("{:.3} / {:.4}", h as f64 / c, kl / c));
        }
        println!();
    }
}
