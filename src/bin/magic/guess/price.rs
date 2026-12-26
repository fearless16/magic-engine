//! What a pass costs, and how many guesses are worth checking.

/// Measured on this machine when a model is loaded, so no number here is
/// chosen by hand.
#[derive(Clone)]
pub struct Price {
    /// Measured (rows, ms) of a pass, by rows.
    cost: Vec<(usize, f64)>,
    /// Measured ms of guessing, per pass.
    draft: f64,
    /// Rows that cost the same as one.
    batch: usize,
    /// ms that every row takes on top, as `seen` found out.
    more: f64,
}

/// How much one pass changes what is believed about the next.
const LEARN: f64 = 0.05;

/// Rows of a pass with an ordinary number of guesses.
const FEW: usize = 16;

impl Price {
    pub fn new(cost: Vec<(usize, f64)>, draft: f64, batch: usize) -> Price {
        assert!(!cost.is_empty() && batch > 0, "a price needs a measurement");
        Price { cost, draft, batch, more: 0.0 }
    }

    /// Time of a pass with `rows` rows and the guessing before it, in ms;
    /// between the measured points on a line.
    pub fn ms(&self, rows: usize) -> f64 {
        self.pass(rows) + self.more * rows as f64 + self.draft
    }

    /// A pass of real text took this long.  Tell it only if the time depends
    /// on the text: else what was measured at the start is better.
    pub fn seen(&mut self, rows: usize, ms: f64) {
        let more = ((ms - self.pass(rows)) / rows as f64).max(0.0);
        self.more += LEARN * (more - self.more);
    }

    /// A pass alone, as measured at the start.
    fn pass(&self, rows: usize) -> f64 {
        let at = self.cost.partition_point(|c| c.0 < rows).min(self.cost.len() - 1);
        let (b, tb) = self.cost[at];
        match at.checked_sub(1).map(|i| self.cost[i]) {
            Some((a, ta)) => ta + (tb - ta) * (rows as f64 - a as f64) / (b - a) as f64,
            None => tb,
        }
    }

    /// What one more row costs, as a part of a pass with one row.
    pub fn dearer(&self) -> f64 {
        let (one, many) = (self.pass(1), self.pass(FEW));
        (many - one).max(0.0) / (one * (FEW - 1) as f64)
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

    /// 10 ms for one row, 40 for 16: 30 more for 15 rows, so 2 of 10 each.
    #[test]
    fn a_row_is_dear_only_where_it_costs_time() {
        let steep = Price::new(vec![(1, 10.0), (16, 40.0), (64, 100.0)], 5.0, 1);
        assert!((steep.dearer() - 0.2).abs() < 1e-9 && price(16).dearer() == 0.0);
    }

    #[test]
    fn only_whole_batches_or_everything_is_checked() {
        let p = price(16);
        assert_eq!(p.worth(&[0.01; 63]), 15);
        assert_eq!(p.worth(&[0.2; 20]), 20);
        assert_eq!((p.worth(&[]), p.worth(&[0.5; 3])), (0, 3));
    }

    #[test]
    fn slow_passes_make_guesses_dearer() {
        let mut p = price(1);
        // 31 guesses: 2.55 tokens in 16 ms; 40: 3 in 19.5; 15: 1.75 in 12
        assert_eq!(p.worth(&[0.05; 40]), 31);
        // every row takes 1 ms more than at the start: 16 rows 26 ms instead of 10
        (0..200).for_each(|_| p.seen(16, 26.0));
        assert!((p.ms(16) - 28.0).abs() < 0.01 && (p.ms(1) - 13.0).abs() < 0.01, "{} {}", p.ms(16), p.ms(1));
        // now 1 token in 13 ms beats 1.75 in 28 and 2.55 in 48
        assert_eq!(p.worth(&[0.05; 40]), 0);
        // a pass that was faster never makes rows cheaper than measured
        (0..400).for_each(|_| p.seen(16, 1.0));
        assert!((p.ms(16) - 12.0).abs() < 0.01);
        assert_eq!(p.worth(&[0.05; 40]), 31);
    }

    /// Unlikely guesses are checked where they are free, and only there.
    #[test]
    fn a_guess_has_to_earn_its_time() {
        assert_eq!(price(1).worth(&[0.001; 63]), 15);
        let steep = Price::new(vec![(1, 10.0), (64, 640.0)], 0.0, 1);
        assert_eq!(steep.worth(&[0.9; 63]), 0);
    }
}
