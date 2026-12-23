//! Where a token stands.  The GPU looks up by place in the text how far the
//! values of a query or key turn; a picture bends the way from places to
//! positions, so the table follows the pictures.

use std::io;

use crate::gpu::{Buf, Gpu, Place};
use crate::vision::Album;
use crate::weights::invalid;

/// Pairs of a head that turn, the first ones; the others stand still.
const TURNING: usize = 32;

pub struct Turns {
    /// cos and sin by place and pair
    table: Buf,
    pairs: usize,
    /// How fast a pair turns, and by which of time, row and column.
    speeds: Vec<(f64, usize)>,
    slots: usize,
    /// Places from here on are not written yet, or wrong.
    good: usize,
}

/// Which of time, row and column turns each pair: one after the other, for as
/// long as each has pairs left.
fn axes(sections: &[usize]) -> Option<Vec<usize>> {
    let &[time, row, column, ..] = sections else { return None };
    if time + row + column != TURNING {
        return None;
    }
    Some((0..TURNING).map(|i| if i % 3 > 0 && i / 3 < [0, row, column][i % 3] { i % 3 } else { 0 }).collect())
}

impl Turns {
    pub fn new(gpu: &Gpu, slots: usize, pairs: usize, theta: f64, sections: &[usize]) -> io::Result<Turns> {
        let axes = axes(sections).filter(|_| pairs >= TURNING).ok_or_else(|| invalid("the sections of the rotation make no sense"))?;
        let speeds = axes.into_iter().enumerate().map(|(i, axis)| (theta.powf(-(i as f64) / TURNING as f64), axis)).collect();
        let table = gpu.buffer((slots * pairs * 8) as u64, Place::VramMapped)?;
        Ok(Turns { table, pairs, speeds, slots, good: 0 })
    }

    pub fn addr(&self) -> u64 {
        self.table.addr
    }

    /// The pictures from this place on have changed.
    pub fn wrong_from(&mut self, place: usize) {
        self.good = self.good.min(place);
    }

    /// Makes the table right for all places before `end`.
    pub fn reach(&mut self, album: &Album, end: usize) {
        let end = end.min(self.slots);
        if end <= self.good {
            return;
        }
        let rows = &mut self.table.slice::<[f32; 2]>()[self.good * self.pairs..end * self.pairs];
        for (row, place) in rows.chunks_exact_mut(self.pairs).zip(self.good..) {
            let at = album.position(place);
            row.fill([1.0, 0.0]);
            for (to, &(speed, axis)) in row.iter_mut().zip(&self.speeds) {
                let (sin, cos) = (at[axis] as f64 * speed).sin_cos();
                *to = [cos as f32, sin as f32];
            }
        }
        self.good = end;
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::vision::View;

    #[test]
    fn the_three_directions_share_the_pairs() {
        let a = axes(&[11, 11, 10, 0]).expect("32 pairs");
        let count = |x: usize| a.iter().filter(|&&a| a == x).count();
        assert_eq!([count(0), count(1), count(2)], [11, 11, 10]);
        assert_eq!((&a[..6], &a[28..]), (&[0, 1, 2, 0, 1, 2][..], &[1, 2, 0, 1][..]));
        assert!(axes(&[11, 11, 11]).is_none() && axes(&[32]).is_none());
        // many pairs of one direction stay at the end
        let b = axes(&[24, 4, 4]).expect("32 pairs");
        assert!(b[12..].iter().all(|&x| x == 0));
    }

    #[test]
    fn the_table_follows_the_pictures() {
        let gpu = Gpu::open().expect("a GPU");
        let mut t = Turns::new(&gpu, 100, 40, 10000.0, &[11, 11, 10]).expect("a table");
        let right = |t: &Turns, album: &Album, end: usize| {
            let table = t.table.slice::<[f32; 2]>();
            (0..end).all(|place| {
                let p = album.position(place);
                (0..40).all(|i| {
                    let a = if i < 32 { p[t.speeds[i].1] as f64 * 10000f64.powf(-(i as f64) / 32.0) } else { 0.0 };
                    let [c, s] = table[place * 40 + i];
                    (c - a.cos() as f32).abs() < 1e-6 && (s - a.sin() as f32).abs() < 1e-6
                })
            })
        };
        let mut album = Album::default();
        t.reach(&album, 50);
        assert!(right(&t, &album, 50));
        album.put(20, Arc::new(View { key: 1, rows: 3, cols: 5, vectors: vec![0.0; 15] }));
        assert!(!right(&t, &album, 50));
        t.wrong_from(20);
        t.reach(&album, 30);
        t.reach(&album, 200);
        assert!(right(&t, &album, 100));
        let gone = album.truncate(20).expect("a picture");
        t.wrong_from(gone);
        t.reach(&album, 64);
        assert!(right(&t, &album, 64));
    }
}
