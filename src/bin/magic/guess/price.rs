//! What a pass costs, and how many guesses are worth checking.

/// Measured on this machine when a model is loaded, so no number here is
/// chosen by hand.
pub struct Price {
    /// Measured (rows, ms) of a pass, by rows.
    cost: Vec<(usize, f64)>,
    /// Measured ms of guessing, per pass.
    draft: f64,
    /// Rows that cost the same as one.
    batch: usize,
}

impl Price {
    pub fn new(cost: Vec<(usize, f64)>, draft: f64, batch: usize) -> Price {
        assert!(!cost.is_empty() && batch > 0, "a price needs a measurement");
        Price { cost, draft, batch }
    }

    /// Time of a pass with `rows` rows and the guessing before it, in ms;
    /// between the measured points on a line.
    pub fn ms(&self, rows: usize) -> f64 {
        let at = self.cost.partition_point(|c| c.0 < rows).min(self.cost.len() - 1);
        let (b, tb) = self.cost[at];
        let pass = match at.checked_sub(1).map(|i| self.cost[i]) {
            Some((a, ta)) => ta + (tb - ta) * (rows as f64 - a as f64) / (b - a) as f64,
            None => tb,
        };
        pass + self.draft
    }

    /// The measured points: (rows, ms) of a pass without the guessing.
    pub fn curve(&self) -> &[(usize, f64)] {
        &self.cost
    }

    /// ms of guessing alone.
    pub fn draft_ms(&self) -> f64 {
        self.draft
    }

    /// How many of the guesses are worth checking: as many as give the most
    /// tokens per ms.  `p`: how likely each one is to be reached, most likely
    /// first.
    pub fn worth(&self, p: &[f32]) -> usize {
        let (mut best, mut most, mut tokens) = (0, 1.0 / self.ms(1), 1.0);
        for (i, &q) in p.iter().enumerate() {
            let (guesses, rows) = (i + 1, i + 2);
            tokens += q as f64;
            // the matrix cores take whole batches: only those, or all there is
            if (rows % self.batch == 0 || guesses == p.len()) && tokens / self.ms(rows) > most {
                (best, most) = (guesses, tokens / self.ms(rows));
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn price(batch: usize) -> Price {
        Price::new(vec![(1, 10.0), (16, 10.0), (32, 14.0), (64, 26.0)], 2.0, batch)
    }

    #[test]
    fn time_lies_on_the_measured_line() {
        let p = price(1);
        assert_eq!([1, 8, 16, 24, 64].map(|r| p.ms(r)), [12.0, 12.0, 12.0, 14.0, 28.0]);
    }

    #[test]
    fn only_whole_batches_or_everything_is_checked() {
        let p = price(16);
        assert_eq!(p.worth(&[0.01; 63]), 15);
        assert_eq!(p.worth(&[0.2; 20]), 20);
        assert_eq!((p.worth(&[]), p.worth(&[0.5; 3])), (0, 3));
    }

    /// Unlikely guesses are checked where they are free, and only there.
    #[test]
    fn a_guess_has_to_earn_its_time() {
        assert_eq!(price(1).worth(&[0.001; 63]), 15);
        let steep = Price::new(vec![(1, 10.0), (64, 640.0)], 0.0, 1);
        assert_eq!(steep.worth(&[0.9; 63]), 0);
    }
}
