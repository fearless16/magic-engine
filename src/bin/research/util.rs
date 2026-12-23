//! Shared numeric helpers: RNG, Hadamard rotation, k-means, metrics.

use rayon::prelude::*;

use crate::model::{argmax, log_softmax};

/// SplitMix64.
#[derive(Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

/// In-place unnormalised fast Walsh-Hadamard transform (len = power of 2).
pub fn fwht(x: &mut [f32]) {
    let n = x.len();
    debug_assert!(n.is_power_of_two());
    let mut h = 1;
    while h < n {
        for i in (0..n).step_by(2 * h) {
            for j in i..i + h {
                let a = x[j];
                let b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
        h *= 2;
    }
}

/// Orthonormal randomized block-Hadamard rotation R = H_blk * D.
#[derive(Clone)]
pub struct Rotation {
    pub block: usize,
    pub signs: Vec<f32>,
}

impl Rotation {
    pub fn new(width: usize, seed: u64) -> Self {
        let mut block = 1;
        while block * 2 <= 1024 && width % (block * 2) == 0 {
            block *= 2;
        }
        let mut rng = Rng::new(seed);
        let signs = (0..width).map(|_| if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 }).collect();
        Self { block, signs }
    }
    pub fn forward(&self, x: &mut [f32]) {
        for (v, s) in x.iter_mut().zip(&self.signs) {
            *v *= s;
        }
        let sc = 1.0 / (self.block as f32).sqrt();
        for b in x.chunks_exact_mut(self.block) {
            fwht(b);
            for v in b.iter_mut() {
                *v *= sc;
            }
        }
    }
    pub fn inverse(&self, x: &mut [f32]) {
        let sc = 1.0 / (self.block as f32).sqrt();
        for b in x.chunks_exact_mut(self.block) {
            fwht(b);
            for v in b.iter_mut() {
                *v *= sc;
            }
        }
        for (v, s) in x.iter_mut().zip(&self.signs) {
            *v *= s;
        }
    }
}

#[inline]
pub fn dist2(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0;
    for (x, y) in a.iter().zip(b) {
        let d = x - y;
        s += d * d;
    }
    s
}

#[inline]
pub fn nearest(cent: &[f32], dim: usize, x: &[f32]) -> usize {
    let mut best = 0;
    let mut bd = f32::INFINITY;
    for (j, c) in cent.chunks_exact(dim).enumerate() {
        let d = dist2(c, x);
        if d < bd {
            bd = d;
            best = j;
        }
    }
    best
}

/// k-means with k-means++ seeding (on a subsample) and Lloyd iterations.
/// `pts` is row-major [n, dim]. Returns centroids [k, dim].
pub fn kmeans(pts: &[f32], dim: usize, k: usize, iters: usize, seed: u64, parallel: bool) -> Vec<f32> {
    let n = pts.len() / dim;
    let k = k.min(n);
    let mut rng = Rng::new(seed);
    let p = |i: usize| &pts[i * dim..(i + 1) * dim];

    // k-means++ seeding on up to 8192 points.
    let sub: Vec<usize> = if n <= 8192 { (0..n).collect() } else { (0..8192).map(|_| rng.below(n)).collect() };
    let mut cent = Vec::with_capacity(k * dim);
    cent.extend_from_slice(p(sub[rng.below(sub.len())]));
    let mut d2: Vec<f32> = sub.iter().map(|&i| dist2(p(i), &cent[0..dim])).collect();
    for _ in 1..k {
        let total: f64 = d2.iter().map(|&v| v as f64).sum();
        let pick = if total <= 0.0 {
            rng.below(sub.len())
        } else {
            let mut r = rng.f64() * total;
            let mut idx = sub.len() - 1;
            for (i, &v) in d2.iter().enumerate() {
                r -= v as f64;
                if r <= 0.0 {
                    idx = i;
                    break;
                }
            }
            idx
        };
        let c0 = cent.len();
        cent.extend_from_slice(p(sub[pick]));
        let newc = cent[c0..c0 + dim].to_vec();
        let upd = |(i, v): (usize, &mut f32)| {
            let d = dist2(p(sub[i]), &newc);
            if d < *v {
                *v = d;
            }
        };
        if parallel {
            d2.par_iter_mut().enumerate().for_each(upd);
        } else {
            d2.iter_mut().enumerate().for_each(upd);
        }
    }

    for _ in 0..iters {
        let assign: Vec<usize> = if parallel {
            (0..n).into_par_iter().map(|i| nearest(&cent, dim, p(i))).collect()
        } else {
            (0..n).map(|i| nearest(&cent, dim, p(i))).collect()
        };
        let mut sum = vec![0.0_f64; k * dim];
        let mut cnt = vec![0usize; k];
        for (i, &a) in assign.iter().enumerate() {
            cnt[a] += 1;
            for (s, v) in sum[a * dim..(a + 1) * dim].iter_mut().zip(p(i)) {
                *s += *v as f64;
            }
        }
        for j in 0..k {
            if cnt[j] == 0 {
                let r = rng.below(n);
                cent[j * dim..(j + 1) * dim].copy_from_slice(p(r));
            } else {
                for t in 0..dim {
                    cent[j * dim + t] = (sum[j * dim + t] / cnt[j] as f64) as f32;
                }
            }
        }
    }
    cent
}

/// (top-1 agrees, KL(ref || test)) for one position.
pub fn kl_top1(ref_logp: &[f32], ref_top: usize, test_logits: &[f32]) -> (bool, f64) {
    let lp = log_softmax(test_logits);
    let kl: f64 = ref_logp
        .iter()
        .zip(&lp)
        .map(|(a, b)| (*a as f64).exp() * (*a as f64 - *b as f64))
        .sum();
    (argmax(test_logits) == ref_top, kl.max(0.0))
}

pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (x, y) in a.iter().zip(b) {
        ab += (*x as f64) * (*y as f64);
        aa += (*x as f64) * (*x as f64);
        bb += (*y as f64) * (*y as f64);
    }
    ab / (aa.sqrt() * bb.sqrt()).max(1e-30)
}

/// Value such that a fraction `s` of |x| lies strictly below it.
pub fn abs_quantile(x: &[f32], s: f64) -> f32 {
    let mut a: Vec<f32> = x.iter().map(|v| v.abs()).collect();
    let k = ((a.len() as f64 * s) as usize).min(a.len() - 1);
    let (_, v, _) = a.select_nth_unstable_by(k, |p, q| p.total_cmp(q));
    *v
}
