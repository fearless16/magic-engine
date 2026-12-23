//! E2: bit-plane self-speculation.
//!
//! The Q8_0 int8 weights already contain a lower-precision model: their top
//! b bit-planes.  A draft that reads only those planes needs no extra
//! storage and no training.  We measure how often its greedy token agrees
//! with the full model, and simulate speculative decoding on the model's own
//! greedy continuations (teacher forcing on the target's greedy chain makes
//! the acceptance simulation exact).

use rayon::prelude::*;

use crate::model::{Model, NoProbe, Q8_BLOCK};
use crate::{Ctx, compare, reference};

#[derive(Clone, Copy)]
pub(crate) enum Mode {
    /// Keep the top b planes, reconstruct at bucket midpoint (subset of stored bits).
    Plane,
    /// Round-to-nearest onto the same grid (needs its own storage).
    Rtn,
}

pub(crate) fn draft(m: &Model, b: u32, mode: Mode) -> Model {
    let mut d = m.clone();
    let sh = 8 - b;
    let step = (1i32 << sh) as f32;
    d.linears_mut().into_par_iter().for_each(|lin| {
        let Some(q) = lin.q8.take() else { return };
        lin.w.par_chunks_mut(Q8_BLOCK).enumerate().for_each(|(bi, blk)| {
            let sc = q.scales[bi];
            for (j, w) in blk.iter_mut().enumerate() {
                let qv = q.qs[bi * Q8_BLOCK + j] as i32;
                let q2 = match mode {
                    Mode::Plane => (((qv >> sh) << sh) + (1 << (sh - 1))) as f32,
                    Mode::Rtn => ((qv as f32 / step).round() * step).clamp(-128.0, 127.0),
                };
                *w = sc * q2;
            }
        });
    });
    d
}

pub fn run(ctx: &Ctx) {
    let m = &ctx.model;
    println!("## E2 bit-plane self-speculation (draft = top-b planes of the stored int8 weights)");
    println!("cost model: draft pass reads (b+0.5)/8.5 of target bytes; verify of k+1 tokens ~ 1 target pass");
    for b in [3u32, 4, 5, 6] {
        for mode in [Mode::Plane, Mode::Rtn] {
            let dm = draft(m, b, mode);
            let mut all = crate::Score::default();
            let mut matches: Vec<Vec<bool>> = Vec::new();
            for (seg, r) in ctx.corpus.eval.iter().zip(&ctx.refs) {
                let t = reference(&dm, seg, &mut NoProbe);
                all.add(compare(r, &t));
                if seg.gen_start > 0 {
                    // position i predicts token i+1; generated tokens start at gen_start.
                    let v: Vec<bool> =
                        (seg.gen_start - 1..seg.tokens.len() - 1).map(|i| t.top1[i] == r.top1[i]).collect();
                    matches.push(v);
                }
            }
            drop(dm);
            let gen_acc = {
                let n: usize = matches.iter().map(|v| v.len()).sum();
                let h: usize = matches.iter().map(|v| v.iter().filter(|x| **x).count()).sum();
                h as f64 / n.max(1) as f64
            };
            let r = (b as f64 + 0.5) / 8.5;
            let mut best = (0usize, 0.0f64, 0.0f64);
            let mut row = String::new();
            for k in 1..=8usize {
                let (mut toks, mut cycles) = (0usize, 0usize);
                for v in &matches {
                    let mut i = 0;
                    while i < v.len() {
                        let mut a = 0;
                        while a < k && i + a < v.len() && v[i + a] {
                            a += 1;
                        }
                        let produced = (a + 1).min(v.len() - i);
                        toks += produced;
                        cycles += 1;
                        i += produced;
                    }
                }
                let e = toks as f64 / cycles.max(1) as f64;
                let speed = e / (k as f64 * r + 1.0);
                row.push_str(&format!(" k{k}:{e:.2}/{speed:.2}x"));
                if speed > best.1 {
                    best = (k, speed, e);
                }
            }
            println!(
                "b={} {:<5} all-text top1={:.4} KL={:.4} | greedy-chain accept={:.3} | best k={} tok/cycle={:.2} speedup={:.2}x",
                b,
                match mode {
                    Mode::Plane => "plane",
                    Mode::Rtn => "rtn",
                },
                all.top1(),
                all.kl(),
                gen_acc,
                best.0,
                best.2,
                best.1
            );
            println!("     tok/cycle/speedup by k:{row}");
        }
    }
}
