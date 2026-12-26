//! The words every part of the engine shares: a pass checks a tree of rows,
//! and a row's next token is drawn in a way that is known before.

use std::io;
use std::time::Instant;

/// Rows one pass takes at most; fixed in the shaders.
pub const MAX_ROWS: usize = 64;
/// Rows of a pass that only reads a chain which stays: whole blocks of
/// `MAX_ROWS`.  The matrices take them all at once; what looks at the text goes
/// block by block, as if they were passes that follow each other.
pub const WIDE_ROWS: usize = 8 * MAX_ROWS;
/// Parent of a row that follows the committed text directly.
pub const ROOT: usize = usize::MAX;

/// Tokens that a pass lists after every row; fixed in choose.comp.
pub const LISTED: usize = 16;

/// A token that may follow a row, with its logit as it is before the
/// temperature.  A vocabulary with fewer of them fills up with `NOBODY`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Said {
    pub logit: f32,
    pub token: u32,
}

/// No token has this number.
pub const NOBODY: u32 = u32::MAX;

/// Parents of `n` rows that follow each other.
pub fn chain(n: usize) -> Vec<usize> {
    (0..n).map(|i| if i == 0 { ROOT } else { i - 1 }).collect()
}

/// One step of a `walk`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Visit {
    pub row: usize,
    /// What it goes on from, if not from what is carried already.
    pub from: Option<Start>,
    /// Nothing follows it, so what is carried stays as it was before it.
    pub ends: bool,
    /// Place where what is known after it has to be kept for later visits.
    pub keep: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Start {
    Text,
    Place(usize),
}

/// Places that a `walk` over `MAX_ROWS` rows needs at most.  One takes a row
/// with two that go on, 5 rows, and every further one more than doubles that:
/// 11, 23, 47.
pub const PLACES: usize = MAX_ROWS.ilog2() as usize - 2;

/// An order to visit a tree of rows in, for something that is carried from row
/// to row: each row once, after its parent.  Rows that nothing follows come
/// right after their parent and leave alone what is carried; most guesses are
/// such.  The largest branch comes last, when what its parent left is no longer
/// needed by another.
pub fn walk(parents: &[usize]) -> Vec<Visit> {
    let mut kids = vec![Vec::new(); parents.len() + 1];
    let mut size = vec![1usize; parents.len()];
    for (i, &p) in parents.iter().enumerate().rev() {
        kids[if p == ROOT { parents.len() } else { p }].push(i);
        if p != ROOT {
            size[p] += size[i];
        }
    }
    kids.iter_mut().for_each(|k| k.sort_by_key(|&i| size[i]));
    let mut out = Vec::with_capacity(parents.len());
    // still to visit, next one last, each with the first free place
    let mut open: Vec<(usize, Option<Start>, usize)> = Vec::new();
    let branch = |of: usize, left: Start, free: usize, open: &mut Vec<_>| {
        let held = matches!(left, Start::Place(_)) as usize;
        let ends = kids[of].iter().filter(|&&i| size[i] == 1).count();
        for (n, &i) in kids[of].iter().enumerate().rev() {
            let last = n + 1 == kids[of].len();
            open.push((i, (n > ends).then_some(left), if last { free } else { free + held }));
        }
    };
    branch(parents.len(), Start::Text, 0, &mut open);
    while let Some((row, from, free)) = open.pop() {
        let go_on = kids[row].iter().filter(|&&i| size[i] > 1).count();
        out.push(Visit { row, from, ends: size[row] == 1, keep: (go_on > 1).then_some(free) });
        branch(row, Start::Place(free), free, &mut open);
    }
    out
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

    /// Carries the path itself from row to row, as the kernel carries a state.
    #[test]
    fn a_walk_brings_every_row_its_own_path() {
        let mut rng = 7u32;
        let mut next = |n: usize| {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (rng >> 8) as usize % n
        };
        let mut trees = vec![vec![], vec![ROOT], chain(MAX_ROWS), vec![ROOT; MAX_ROWS], (0..MAX_ROWS).map(|i| if i == 0 { ROOT } else { (i - 1) / 2 }).collect()];
        for n in 2..=MAX_ROWS {
            for near in [2, 5, n] {
                trees.push((0..n).map(|i| if i == 0 || next(9) == 0 { ROOT } else { i - 1 - next(i.min(near)) }).collect());
            }
        }
        let mut most = 0;
        for parents in &trees {
            let (mut now, mut places) = (Vec::new(), vec![None; PLACES]);
            let mut seen = vec![false; parents.len()];
            for v in walk(parents) {
                match v.from {
                    None => {}
                    Some(Start::Text) => now.clear(),
                    Some(Start::Place(k)) => now = Option::clone(&places[k]).expect("something is kept there"),
                }
                let before = now.clone();
                now.push(v.row);
                let mut path = vec![v.row];
                while parents[path[path.len() - 1]] != ROOT {
                    path.push(parents[path[path.len() - 1]]);
                }
                path.reverse();
                assert_eq!(now, path, "row {} of {parents:?}", v.row);
                assert!(!std::mem::replace(&mut seen[v.row], true), "row {} twice", v.row);
                if let Some(k) = v.keep {
                    most = most.max(k + 1);
                    places[k] = Some(now.clone());
                }
                assert_eq!(v.ends, !parents.contains(&v.row), "row {} of {parents:?}", v.row);
                if v.ends {
                    now = before;
                }
            }
            assert!(seen.iter().all(|&s| s), "a row is missing of {parents:?}");
        }
        // 63 rows in halves after one need all of them
        assert_eq!(most, PLACES);
    }

    /// 1 / temperature is infinite below 3e-39, and logits times that are no
    /// numbers any more: every token would look equally good.
    #[test]
    fn a_temperature_next_to_nothing_is_none() {
        for temperature in [0.0, 1e-45, 1e-40, 1e-37, 1e-8] {
            let sm = Sampling { temperature, top_k: 20, ..Default::default() };
            assert!(!sm.draws() && sm.sharpness() == 0.0, "{temperature}");
        }
        for temperature in [0.01, 0.7, 10.0] {
            let sm = Sampling { temperature, top_k: 20, ..Default::default() };
            assert!(sm.draws() && sm.sharpness() == 1.0 / temperature, "{temperature}");
        }
    }
}
