//! Which rows a pass has, where each one keeps its keys and values, and what
//! it may look at.

use std::collections::VecDeque;
use std::io;

use super::vk::{Buf, Gpu, Place};
use crate::rows::{MAX_ROWS, ROOT, Sampling};

// Word offsets inside the `Pass` buffer of common.glsl.
const POS: usize = 8;
const SLOT: usize = POS + MAX_ROWS;
const NANC: usize = SLOT + MAX_ROWS;
const ANC: usize = NANC + MAX_ROWS;
const PAST: usize = ANC + MAX_ROWS * MAX_ROWS;

/// The buffer every kernel reads the changing part of a pass from.
pub struct Pass {
    buf: Buf,
}

impl Pass {
    /// Bytes for a cache of that many slots.
    pub fn new(gpu: &Gpu, kv_slots: usize) -> io::Result<Pass> {
        Ok(Pass { buf: gpu.buffer(((PAST + kv_slots) * 4) as u64, Place::VramMapped)? })
    }

    pub fn addr(&self) -> u64 {
        self.buf.addr
    }

    /// A tree of rows after `past` positions: the parent of each and the slot
    /// it writes to.  `scale` and `cap` belong to the logits of the model.
    pub fn write(&self, past: usize, sm: Sampling, (scale, cap): (f32, f32), rows: &[(usize, u32)]) {
        let ps = self.buf.slice::<u32>();
        ps[1] = sm.sharpness().to_bits();
        ps[2] = sm.seed;
        ps[3] = scale.to_bits();
        ps[4] = cap.to_bits();
        ps[5] = sm.top_k;
        ps[6] = if sm.top_p < 1.0 { sm.top_p } else { 0.0 }.to_bits();
        ps[7] = sm.min_p.to_bits();
        self.after(past);
        let mut seen: Vec<Vec<u32>> = Vec::with_capacity(rows.len());
        for (i, &(parent, slot)) in rows.iter().enumerate() {
            let mut a = if parent == ROOT {
                Vec::new()
            } else {
                assert!(parent < i, "a parent comes before its children");
                seen[parent].clone()
            };
            a.push(slot);
            self.row(i, past + a.len() - 1, slot, &a);
            seen.push(a);
        }
    }

    /// The rows follow `past` positions.
    pub fn after(&self, past: usize) {
        self.buf.slice::<u32>()[0] = past as u32;
    }

    /// One row on its own terms: it writes to `slot` and sees the text and the
    /// slots `sees`.
    pub fn row(&self, i: usize, pos: usize, slot: u32, sees: &[u32]) {
        let ps = self.buf.slice::<u32>();
        ps[POS + i] = pos as u32;
        ps[SLOT + i] = slot;
        ps[NANC + i] = sees.len() as u32;
        ps[ANC + i * MAX_ROWS..][..sees.len()].copy_from_slice(sees);
    }

    /// The slots it has for the first `n` positions of the text.
    #[cfg(test)]
    pub fn kept(&self, n: usize) -> &[u32] {
        &self.buf.slice::<u32>()[PAST..][..n]
    }

    /// The text from position `at` on lies in these slots.
    pub fn keep(&self, at: usize, slots: &[u32]) {
        self.buf.slice::<u32>()[PAST + at..][..slots.len()].copy_from_slice(slots);
    }
}

/// Which cache slot holds which position, for layers that look equally far back.
#[derive(Clone)]
pub struct Slots {
    used: Vec<u32>,
    /// the next ones to use at the end
    free: VecDeque<u32>,
    /// Positions before this one gave their slot back.
    from: usize,
    /// Positions that keep a slot, and how many of them a row looks at.
    keep: usize,
    window: usize,
}

impl Slots {
    /// For layers that look at the whole text.
    pub fn whole(slots: usize) -> Slots {
        Slots::new(slots, usize::MAX, usize::MAX)
    }

    /// For layers that look at `window` positions; `keep` of them stay, so
    /// that the text can be cut without reading it again.
    pub fn new(slots: usize, keep: usize, window: usize) -> Slots {
        Slots { used: Vec::new(), free: (0..slots as u32).rev().collect(), from: 0, keep, window }
    }

    /// Slots in all.
    pub fn count(&self) -> usize {
        self.free.len() + self.used.len() - self.from
    }

    /// The rows of a cache, from its start, that hold all kept positions.
    pub fn rows_used(&self) -> usize {
        self.used[self.from..].iter().max().map_or(0, |&s| s as usize + 1)
    }

    /// Writes where the whole text lies into `pass`, which may hold another.
    pub fn restore(&self, pass: &Pass) {
        pass.keep(0, &self.used);
    }

    /// Positions a row looks at; 0 if no layer uses these slots.
    pub fn window(&self) -> usize {
        self.window
    }

    /// The slot row `i` of a pass writes to; `commit` keeps some of them.
    pub fn of(&self, i: usize) -> u32 {
        self.free[self.free.len() - 1 - i]
    }

    /// The slot of position `i` of the text.
    pub fn at(&self, i: usize) -> u32 {
        self.used[i]
    }

    /// Parents and slots of rows, as `Pass::write` wants them.
    pub fn rows(&self, parents: &[usize]) -> Vec<(usize, u32)> {
        parents.iter().enumerate().map(|(i, &p)| (p, self.of(i))).collect()
    }

    /// Keeps the slots of these rows and returns them.
    pub fn commit(&mut self, rows: &[usize]) -> Vec<u32> {
        let keep: Vec<u32> = rows.iter().map(|&r| self.of(r)).collect();
        // they are among the last ones
        let mut at = self.free.len();
        let mut left = keep.len();
        while left > 0 {
            at -= 1;
            if keep.contains(&self.free[at]) {
                self.free.remove(at);
                left -= 1;
            }
        }
        self.used.extend(&keep);
        while self.used.len() - self.from > self.keep {
            self.free.push_front(self.used[self.from]);
            self.from += 1;
        }
        keep
    }

    /// Can the text be cut to `n` positions with all the next row looks at
    /// still there?
    pub fn reaches(&self, n: usize) -> bool {
        n == 0 || self.from == 0 || n >= self.from + self.window
    }

    /// Goes back to `n` positions.  False if the next row would look at
    /// positions that are gone; then nothing is left.
    pub fn truncate(&mut self, n: usize) -> bool {
        let ok = self.reaches(n);
        let n = if ok { n } else { 0 };
        while self.used.len() > n {
            let s = self.used.pop().expect("not empty");
            if self.used.len() >= self.from {
                self.free.push_back(s);
            }
        }
        self.from = self.from.min(n);
        ok
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Slots come back when a layer with a window no longer needs them, and
    /// going back works as far as the kept positions allow.
    #[test]
    fn slots_are_reused_and_taken_back() {
        let mut s = Slots::new(20, 12, 4);
        for i in 0..50 {
            let next: Vec<u32> = (0..8).map(|r| s.of(r)).collect();
            assert!(next.iter().all(|n| !s.used[s.from..].contains(n)), "a slot in use is handed out");
            // rows 0, 2 and 3 stay
            assert_eq!(s.commit(&[0, 2, 3]), [next[0], next[2], next[3]]);
            assert_eq!(s.used.len(), 3 * (i + 1));
            assert_eq!(s.used.len() - s.from + s.free.len(), 20);
        }
        let old = s.used.clone();
        assert!(s.truncate(145));
        assert_eq!(s.used, old[..145]);
        assert_eq!(s.used.len() - s.from + s.free.len(), 20);
        // the next row could look at positions that are gone
        assert!(!s.truncate(140));
        assert_eq!((s.used.len(), s.from, s.free.len()), (0, 0, 20));
        assert_eq!(s.free.iter().collect::<std::collections::HashSet<_>>().len(), 20);
    }
}
