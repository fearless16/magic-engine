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
    /// words for every block of rows: each has a `Pass` of its own
    each: usize,
}

impl Pass {
    /// For a cache of that many slots, and passes of `MAX_ROWS` rows.
    pub fn new(gpu: &Gpu, kv_slots: usize) -> io::Result<Pass> {
        Pass::wide(gpu, kv_slots, MAX_ROWS)
    }

    /// The same for chains of up to `rows` rows.
    pub fn wide(gpu: &Gpu, kv_slots: usize, rows: usize) -> io::Result<Pass> {
        let each = PAST + kv_slots;
        Ok(Pass { buf: gpu.buffer((rows.div_ceil(MAX_ROWS) * each * 4) as u64, Place::VramMapped)?, each })
    }

    /// Bytes from the `Pass` of one block of rows to that of the next.
    pub fn next(&self) -> u64 {
        self.each as u64 * 4
    }

    fn blocks(&self) -> impl Iterator<Item = &mut [u32]> {
        self.buf.slice::<u32>().chunks_exact_mut(self.each)
    }

    /// A chain that stays, after `past` positions and in these slots.  Every
    /// block sees those before it as text.
    pub fn chain(&self, past: usize, slots: &[u32]) {
        self.keep(past, slots);
        for (b, (ps, slots)) in self.blocks().zip(slots.chunks(MAX_ROWS)).enumerate() {
            let past = past + b * MAX_ROWS;
            ps[0] = past as u32;
            for (i, &slot) in slots.iter().enumerate() {
                Self::put(ps, i, past + i, slot, &slots[..=i]);
            }
        }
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
        Self::put(self.buf.slice::<u32>(), i, pos, slot, sees);
    }

    fn put(ps: &mut [u32], i: usize, pos: usize, slot: u32, sees: &[u32]) {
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
        self.blocks().for_each(|ps| ps[PAST + at..][..slots.len()].copy_from_slice(slots));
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

    /// What has to be written down to have these slots again: the positions
    /// that gave their slot back, and the slot of every position.
    pub fn used(&self) -> (usize, &[u32]) {
        (self.from, &self.used)
    }

    /// Slots like these holding a text that was written down.  None if that
    /// does not go together, as what comes from a file may not.
    pub fn again(&self, from: usize, used: Vec<u32>) -> Option<Slots> {
        let count = self.count();
        let mut taken = vec![false; count];
        for &s in used.get(from..)? {
            if std::mem::replace(taken.get_mut(s as usize)?, true) {
                return None;
            }
        }
        // the lowest at the end, where the next ones are taken
        let free: VecDeque<u32> = (0..count as u32).rev().filter(|&s| !taken[s as usize]).collect();
        // every slot that no kept position needs is there for new rows
        (free.len() >= MAX_ROWS.max(count.saturating_sub(self.keep))).then_some(Slots { used, free, from, keep: self.keep, window: self.window })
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
        Slots::reach(self.from, self.window, n)
    }

    /// The same for slots that are only written down, where `from` positions
    /// gave theirs back.
    pub fn reach(from: usize, window: usize, n: usize) -> bool {
        n == 0 || from == 0 || n >= from.saturating_add(window)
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

    /// A cache behind the slots, against plain texts: every row finds what it
    /// looks at, through guesses, cuts, and copies that are taken up again.
    #[test]
    fn every_row_finds_its_text_after_any_order_of_events() {
        // (positions that stay, window)
        for (keep, window) in [(usize::MAX, usize::MAX), (400, 100), (164, 100), (100, 100)] {
            let ctx = 1500;
            let count = keep.min(ctx) + MAX_ROWS;
            // what a cell holds: the text up to its token, as one number
            let hash = |h: u64, t: u64| (h ^ t).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(23);
            let mut s = Slots::new(count, keep, window);
            let (mut cache, mut table, mut text) = (vec![0u64; count], vec![0u32; ctx + MAX_ROWS], Vec::<u64>::new());
            type Copied = (Slots, Vec<u64>, Vec<u64>);
            let mut copies: Vec<Copied> = Vec::new();
            let mut state = 3u64;
            let mut draw = |n: usize| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (state >> 33) as usize % n
            };
            let (mut gone, mut resumed) = (0, 0);
            for turn in 0..30_000 {
                match draw(40) {
                    0 => {
                        let n = if draw(4) == 0 { draw(text.len() + 1) } else { text.len().saturating_sub(draw(300)) };
                        let left = if s.reaches(n) { n } else { 0 };
                        gone += usize::from(left < n);
                        assert_eq!(s.truncate(n), left == n);
                        text.truncate(left);
                    }
                    1 => {
                        copies.truncate(3);
                        copies.insert(0, (s.clone(), cache[..s.rows_used()].to_vec(), text.clone()));
                    }
                    2 if !copies.is_empty() => {
                        resumed += 1;
                        let c = &copies[draw(copies.len())];
                        cache[..c.1.len()].copy_from_slice(&c.1);
                        (s, text) = (c.0.clone(), c.2.clone());
                        (0..text.len()).for_each(|i| table[i] = s.at(i));
                    }
                    _ => {
                        let t = (1 + draw(MAX_ROWS)).min(ctx - text.len());
                        let parents: Vec<usize> = (0..t).map(|i| if i == 0 || draw(9) == 0 { ROOT } else { i - 1 - draw(i.min(3)) }).collect();
                        let rows = s.rows(&parents);
                        let mut paths: Vec<Vec<(u64, u32)>> = Vec::new();
                        for &(p, slot) in &rows {
                            let mut path = if p == ROOT { Vec::new() } else { paths[p].clone() };
                            let before = path.last().map_or(text.last().copied().unwrap_or(1), |l: &(u64, u32)| l.0);
                            path.push((hash(before, draw(1000) as u64), slot));
                            cache[slot as usize] = path[path.len() - 1].0;
                            paths.push(path);
                        }
                        for path in &paths {
                            let seen = text.len() + path.len();
                            for i in seen.saturating_sub(window)..seen {
                                let (want, slot) = if i < text.len() { (text[i], table[i]) } else { path[i - text.len()] };
                                assert_eq!(cache[slot as usize], want, "window {window}, turn {turn}: position {i} of {seen}");
                            }
                        }
                        if t > 0 {
                            let mut keep = vec![draw(t)];
                            while parents[keep[keep.len() - 1]] != ROOT {
                                keep.push(parents[keep[keep.len() - 1]]);
                            }
                            keep.reverse();
                            let at = text.len();
                            let slots = s.commit(&keep);
                            table[at..][..slots.len()].copy_from_slice(&slots);
                            text.extend(paths[keep[keep.len() - 1]].iter().map(|p| p.0));
                        }
                    }
                }
                assert_eq!(s.count(), count);
            }
            println!("window {window}: {gone} cuts went too far back, {resumed} copies taken up");
            assert!(resumed > 100 && (window == usize::MAX || gone > 20));
        }
    }

    #[test]
    fn slots_written_down_come_back() {
        let count = 3 * MAX_ROWS;
        let mut s = Slots::new(count, 12, 4);
        for _ in 0..5 {
            s.commit(&[0, 2, 3]);
        }
        assert!(s.truncate(14));
        // 15 were committed, so 3 gave their slot back; one more was cut
        let (from, used) = s.used();
        assert_eq!((from, used.len()), (3, 14));
        let used = used.to_vec();
        let mut t = Slots::new(count, 12, 4).again(from, used.clone()).expect("as written");
        assert_eq!(t.used(), (3, &used[..]));
        assert_eq!((t.count(), t.window(), t.rows_used()), (count, 4, s.rows_used()));
        // only free slots are handed out
        for i in 0..count - 11 {
            assert!(!used[3..].contains(&t.of(i)), "row {i}");
        }
        // cuts go as far back as before: 3 gone and a window of 4
        for n in [14, 7] {
            assert!(t.truncate(n));
        }
        assert!(!t.truncate(6));
        assert_eq!(t.count(), count);
    }

    #[test]
    fn the_lowest_free_slots_are_next() {
        let empty = Slots::new(MAX_ROWS + 6, 12, 4);
        // the first two gave their slot back: 9 is free again
        let t = empty.again(2, vec![9, 9, 0, 2, 5]).expect("fits");
        assert_eq!([t.of(0), t.of(1), t.of(2), t.of(3), t.of(4)], [1, 3, 4, 6, 7]);
        let t = empty.again(0, Vec::new()).expect("empty");
        assert_eq!((t.of(0), t.of(1), t.count()), (0, 1, MAX_ROWS + 6));
    }

    #[test]
    fn slots_that_do_not_go_together_are_refused() {
        let count = MAX_ROWS + 6;
        let s = Slots::new(count, 100, 4);
        let last = count as u32 - 1;
        assert!(s.again(0, vec![last]).is_some());
        assert!(s.again(0, vec![last + 1]).is_none());
        assert!(s.again(0, vec![u32::MAX]).is_none());
        assert!(s.again(0, vec![3, 3]).is_none());
        assert!(s.again(1, vec![3, 3]).is_some());
        assert!(s.again(2, vec![3, 4]).is_some());
        assert!(s.again(3, vec![3, 4]).is_none());
        // 6 in use leave just enough free
        assert!(s.again(0, (0..6).collect()).is_some());
        assert!(s.again(0, (0..7).collect()).is_none());
    }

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
