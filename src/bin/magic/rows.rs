//! The words every part of the engine shares: a pass checks a tree of rows,
//! and a row's next token is drawn in a way that is known before.

use std::io;
use std::time::Instant;

/// Rows one pass takes at most; fixed in the shaders.
pub const MAX_ROWS: usize = 64;
/// Parent of a row that follows the committed text directly.
pub const ROOT: usize = usize::MAX;

/// Parents of `n` rows that follow each other.
pub fn chain(n: usize) -> Vec<usize> {
    (0..n).map(|i| if i == 0 { ROOT } else { i - 1 }).collect()
}

#[derive(Clone, Copy, Default)]
pub struct Sampling {
    /// 0 picks the most likely token.
    pub temperature: f32,
    pub seed: u32,
    /// Draw only from the `top_k` likeliest tokens, from those that make up
    /// `top_p` together, and from those with `min_p` of the best one's chance.
    /// 0 = no limit.  With any limit it is never more than 64 tokens.
    pub top_k: u32,
    pub top_p: f32,
    pub min_p: f32,
}

impl Sampling {
    /// Less than this is as good as nothing, and logits divided by much less
    /// are too large to be numbers.
    const COLD: f32 = 1e-6;

    /// Is there chance in it, or is it always the likeliest token?
    pub fn draws(&self) -> bool {
        self.temperature > Self::COLD
    }

    /// What logits are multiplied by before the draw; 0 if there is none.
    pub fn sharpness(&self) -> f32 {
        if self.draws() { 1.0 / self.temperature } else { 0.0 }
    }

    pub fn limited(&self) -> bool {
        self.draws() && (self.top_k > 0 || self.top_p > 0.0 && self.top_p < 1.0 || self.min_p > 0.0)
    }

    /// The noise that the exact model adds to token `r` at `pos`, as in
    /// noise.glsl.  It is known before the model runs, so a guesser can use it.
    pub fn noise(&self, pos: usize, r: u32) -> f32 {
        let mut h = self.seed.wrapping_mul(0x9E37_79B1) ^ (pos as u32).wrapping_mul(0x85EB_CA77) ^ r.wrapping_mul(0xC2B2_AE3D);
        h = (h ^ h >> 15).wrapping_mul(0x2C1B_3C6D);
        h = (h ^ h >> 12).wrapping_mul(0x297A_2D39);
        h ^= h >> 15;
        let u = ((h >> 9) as f32 + 0.5) / 8_388_608.0;
        -(-u.ln()).ln()
    }
}

/// A seed for when nobody asks for a certain one.
pub fn seed() -> u32 {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos() as u64;
    (now ^ now >> 32) as u32
}

/// Median time of `n` runs in ms; the first `skip` do not count.
pub fn median_ms(skip: usize, n: usize, mut run: impl FnMut() -> io::Result<()>) -> io::Result<f64> {
    let mut v = Vec::with_capacity(n);
    for i in 0..skip + n {
        let t = Instant::now();
        run()?;
        if i >= skip {
            v.push(t.elapsed().as_secs_f64() * 1e3);
        }
    }
    v.sort_by(f64::total_cmp);
    Ok(v[n / 2])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 1 / temperature is infinite below 3e-39, and logits times that are no
    /// numbers any more: every token would look equally good.
    #[test]
    fn a_temperature_next_to_nothing_is_none() {
        for temperature in [0.0, 1e-45, 1e-40, 1e-37, 1e-8] {
            let sm = Sampling { temperature, top_k: 20, ..Default::default() };
            assert!(!sm.draws() && !sm.limited() && sm.sharpness() == 0.0, "{temperature}");
        }
        for temperature in [0.01, 0.7, 10.0] {
            let sm = Sampling { temperature, top_k: 20, ..Default::default() };
            assert!(sm.draws() && sm.limited() && sm.sharpness() == 1.0 / temperature, "{temperature}");
        }
    }
}
