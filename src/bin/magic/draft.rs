//! Training-free guesses: "after these last few tokens, what came next
//! before?", learned from the running text and from earlier answers.

use std::collections::{BinaryHeap, HashMap};

use crate::flash::{Step, TOP};
use crate::gpu::ROOT;

const LONGEST: usize = 6;
/// Entries kept before the memory starts over (about 300 MB).
const LIMIT: usize = 3_000_000;

#[derive(Default)]
pub struct Memory {
    next: HashMap<u64, Vec<(u32, u32)>>,
}

fn key(h: &[u32]) -> u64 {
    h.iter().fold(h.len() as u64 ^ 0xcbf2_9ce4_8422_2325, |k, &t| (k ^ t as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29))
}

/// What a drafter says about the tokens after the pending one.
pub enum Guess {
    /// Candidates per position with a score for every pair of neighbours.
    Lattice(Vec<Step>),
    /// Guesses as `tree` returns them.
    Tree(Vec<(usize, u32)>, Vec<f32>),
}

struct Node {
    p: f32,
    parent: usize,
    token: u32,
    depth: usize,
    /// which candidate of the drafter this is
    cand: usize,
}
impl PartialEq for Node {
    fn eq(&self, o: &Self) -> bool {
        self.p == o.p
    }
}
impl Eq for Node {}
impl PartialOrd for Node {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Node {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.p.total_cmp(&o.p)
    }
}

impl Memory {
    /// Learn that the last token of `h` followed the ones before it.
    pub fn learn(&mut self, h: &[u32]) {
        if self.next.len() > LIMIT {
            self.next.clear();
        }
        let Some((&tok, before)) = h.split_last() else { return };
        for n in 1..=LONGEST.min(before.len()) {
            let b = self.next.entry(key(&before[before.len() - n..])).or_default();
            // most recent first: the newest continuation wins ties
            let c = match b.iter().position(|e| e.0 == tok) {
                Some(i) => b.remove(i).1 + 1,
                None => 1,
            };
            b.insert(0, (tok, c));
            b.truncate(8);
        }
    }

    fn after(&self, h: &[u32]) -> Vec<(u32, f32)> {
        for n in (1..=LONGEST.min(h.len())).rev() {
            if let Some(b) = self.next.get(&key(&h[h.len() - n..])) {
                let total: u32 = b.iter().map(|e| e.1).sum();
                // a long match is worth more than a short one
                let trust = n as f32 / (n as f32 + 0.5);
                return b.iter().map(|&(t, c)| (t, trust * c as f32 / (total as f32 + 0.5))).collect();
            }
        }
        Vec::new()
    }
}

/// The `k` most likely guesses after `h` as a tree, most likely first: (index
/// of the parent guess or `ROOT`, token), and how likely each one is to be
/// reached.  They come from a drafter's lattice, and from the memory where the
/// lattice ends; without a drafter it is empty.  Mixing both earlier makes the
/// tree worse.  `sharp` scales the drafter's scores.
pub fn tree(l: &[Step], mem: &Memory, h: &[u32], k: usize, sharp: f32) -> (Vec<(usize, u32)>, Vec<f32>) {
    let mut out: Vec<(usize, u32)> = Vec::with_capacity(k);
    let mut ps = Vec::with_capacity(k);
    let mut heap = BinaryHeap::new();
    let (mut at, mut cand, mut depth, mut p) = (ROOT, 0, 0, 1.0f32);
    loop {
        if let Some(s) = l.get(depth) {
            let row = &s.score[cand];
            let top = row.iter().fold(f32::MIN, |m, &v| m.max(v));
            let e: [f32; TOP] = std::array::from_fn(|c| ((row[c] - top) * sharp).exp());
            let sum: f32 = e.iter().sum();
            heap.extend((0..TOP).map(|c| Node { p: p * e[c] / sum, parent: at, token: s.ids[c], depth: depth + 1, cand: c }));
        } else {
            let mut text = Vec::new();
            let mut n = at;
            while n != ROOT {
                text.push(out[n].1);
                n = out[n].0;
            }
            text.extend(h.iter().rev().take(LONGEST));
            text.reverse();
            heap.extend(mem.after(&text).into_iter().map(|(token, q)| Node { p: p * q, parent: at, token, depth: depth + 1, cand: 0 }));
        }
        if out.len() == k {
            break;
        }
        let Some(n) = heap.pop() else { break };
        out.push((n.parent, n.token));
        ps.push(n.p);
        (at, cand, depth, p) = (out.len() - 1, n.cand, n.depth, n.p);
    }
    (out, ps)
}

/// Lets the memory go on where the tree of a drafter ends: `t` and `p` as
/// `tree` returns them, and so is the result.
pub fn extend(t: &[(usize, u32)], p: &[f32], mem: &Memory, h: &[u32], k: usize) -> (Vec<(usize, u32)>, Vec<f32>) {
    let mut kids: Vec<Vec<usize>> = vec![Vec::new(); t.len() + 1]; // the last one: of the root
    t.iter().enumerate().for_each(|(i, g)| kids[g.0.min(t.len())].push(i));
    let mut out: Vec<(usize, u32)> = Vec::with_capacity(k);
    let mut ps = Vec::with_capacity(k);
    let mut heap = BinaryHeap::new();
    // `cand`: the node of `t` this is, or none
    const NEW: usize = usize::MAX;
    let (mut at, mut cand, mut q) = (ROOT, t.len(), 1.0f32);
    loop {
        match kids.get(cand).filter(|k| !k.is_empty()) {
            Some(k) => heap.extend(k.iter().map(|&i| Node { p: p[i], parent: at, token: t[i].1, depth: 0, cand: i })),
            None => {
                let mut text = Vec::new();
                let mut n = at;
                while n != ROOT {
                    text.push(out[n].1);
                    n = out[n].0;
                }
                text.extend(h.iter().rev().take(LONGEST));
                text.reverse();
                heap.extend(mem.after(&text).into_iter().map(|(token, c)| Node { p: q * c, parent: at, token, depth: 0, cand: NEW }));
            }
        }
        if out.len() == k {
            break;
        }
        let Some(n) = heap.pop() else { break };
        out.push((n.parent, n.token));
        ps.push(n.p);
        (at, cand, q) = (out.len() - 1, n.cand, n.p);
    }
    (out, ps)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_drafter_tree_goes_on_with_the_memory() {
        let mut m = Memory::default();
        let text = [5, 7, 8, 9];
        (1..=4).for_each(|n| m.learn(&text[..n]));
        // 7 was followed by 6 in the drafter's tree, so only 6 and 4 are open
        let (t, p) = extend(&[(ROOT, 7), (ROOT, 4), (0, 8)], &[0.9, 0.1, 0.8], &m, &[5], 5);
        assert_eq!(t, vec![(ROOT, 7), (0, 8), (1, 9), (ROOT, 4)]);
        assert!(p.windows(2).all(|w| w[0] >= w[1]));
    }

    #[test]
    fn repeats_what_it_has_seen() {
        let text: Vec<u32> = (10..30).collect();
        let mut m = Memory::default();
        for n in 1..=text.len() {
            m.learn(&text[..n]);
        }
        let t = tree(&[], &m, &[10, 11, 12], 5, 1.0).0;
        assert_eq!(t, vec![(ROOT, 13), (0, 14), (1, 15), (2, 16), (3, 17)]);
        assert!(tree(&[], &m, &[99], 5, 1.0).0.is_empty());
    }

    #[test]
    fn lattice_guesses_go_on_with_the_memory() {
        // candidate 3 of both steps is nearly certain
        let mut score = [[0f32; TOP]; TOP];
        score.iter_mut().for_each(|r| r[3] = 20.0);
        let l: Vec<Step> = (0..2).map(|s| Step { ids: std::array::from_fn(|c| (100 * (s + 1) + c) as u32), score }).collect();
        let mut m = Memory::default();
        let text = [103, 203, 7, 8];
        (1..=4).for_each(|n| m.learn(&text[..n]));
        let (t, p) = tree(&l, &m, &[1, 2], 4, 1.0);
        assert_eq!(t, vec![(ROOT, 103), (0, 203), (1, 7), (2, 8)]);
        assert!(p.windows(2).all(|w| w[0] >= w[1]));
    }

    #[test]
    fn parents_come_first_and_the_tree_is_bounded() {
        let mut m = Memory::default();
        let text = [1, 2, 3, 1, 2, 4, 1, 2, 5, 1, 2, 3];
        for n in 1..=text.len() {
            m.learn(&text[..n]);
        }
        let t = tree(&[], &m, &[1, 2], 9, 1.0).0;
        assert!(t.len() <= 9 && t.iter().filter(|g| g.0 == ROOT).count() >= 2);
        assert!(t.iter().enumerate().all(|(i, g)| g.0 == ROOT || g.0 < i));
    }
}
