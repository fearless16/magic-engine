//! Guesses of a drafter that says all positions at once: some candidates for
//! each, and how well every pair of neighbours goes together.

use super::{BELIEF, Guesser, softmax};
use crate::rows::Sampling;

/// Candidates per position; fixed in topk.comp.
pub const TOP: usize = 16;
/// Scale of the scores when nothing is drawn; `magic guess` measures it.
const SHARP: f32 = 0.8;

/// The candidates of one position after the pending token.
#[derive(Clone)]
pub struct Step {
    pub ids: [u32; TOP],
    /// score[p][c]: candidate c after candidate p of the step before; the
    /// first step only has row 0.
    pub score: [[f32; TOP]; TOP],
}

pub struct Lattice {
    pub steps: Vec<Step>,
    /// Scale of the scores.
    pub sharp: f32,
}

impl Lattice {
    /// `pos`: the position whose next token the first step guesses.  The noise
    /// of the exact model is known before, as in `chances`.
    pub fn new(mut steps: Vec<Step>, pos: usize, sm: Sampling) -> Lattice {
        if !sm.draws() {
            return Lattice { steps, sharp: SHARP };
        }
        for (i, s) in steps.iter_mut().enumerate() {
            let dice = s.ids.map(|t| sm.noise(pos + i, t));
            for row in s.score.iter_mut() {
                row.iter_mut().zip(dice).for_each(|(v, d)| *v = *v / sm.temperature + d);
            }
        }
        Lattice { steps, sharp: BELIEF }
    }
}

/// Candidate c of step s is called `s * TOP + c`.
impl Guesser for Lattice {
    fn after(&self, at: Option<usize>, p: f32, _: &[u32]) -> Vec<(usize, u32, f32)> {
        let (step, cand) = at.map_or((0, 0), |n| (n / TOP + 1, n % TOP));
        let Some(s) = self.steps.get(step) else { return Vec::new() };
        let q = softmax(s.score[cand].map(|v| v * self.sharp));
        (0..TOP).map(|c| (step * TOP + c, s.ids[c], p * q[c])).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::super::grow;
    use super::*;
    use crate::rows::ROOT;

    #[test]
    fn a_lattice_knows_the_draw_too() {
        let sm = Sampling { temperature: 0.7, seed: 11, ..Default::default() };
        let ids: [u32; TOP] = std::array::from_fn(|c| 40 + c as u32);
        let l = Lattice::new(vec![Step { ids, score: [[0.5; TOP]; TOP] }; 2], 9, sm);
        // equal scores: the dice alone decide, at each place anew
        let best = |pos| (0..TOP).max_by(|&a, &b| sm.noise(pos, ids[a]).total_cmp(&sm.noise(pos, ids[b]))).unwrap();
        assert_eq!(grow(&[&l], &[1], 1).nodes, vec![(ROOT, ids[best(9)])]);
        assert!((l.steps[1].score[3][best(10)] - 0.5 / 0.7 - sm.noise(10, ids[best(10)])).abs() < 1e-6);
    }
}
