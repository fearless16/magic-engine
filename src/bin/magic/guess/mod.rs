//! Guessing what comes next.  Nothing here knows a model or a GPU: a guesser
//! says what may follow and how likely it is, `grow` makes the best tree of
//! it, and `Price` says how much of that tree is worth checking.

mod choose;
mod lattice;
mod memory;
mod price;

use std::collections::BinaryHeap;

use crate::rows::{ROOT, Sampling};

pub use choose::{Chooser, From};
pub use lattice::{Lattice, Step, TOP};
pub use memory::Memory;
pub use price::Price;

/// How far a drafter is to be believed about a draw, see `chances`.
const BELIEF: f32 = 0.6;
/// Tokens at the end of the text that a guesser gets to see.
const RECENT: usize = memory::LONGEST;

/// Something that can say what may follow.  It names its own guesses, so that
/// it can be asked what follows one of them.
pub trait Guesser {
    /// What may follow its guess `at`, or the text if None, as (its name for
    /// it, token, how likely it is to be reached when `at` is with `p`).
    /// `text` ends with the guess.  Nothing if it does not know any further.
    fn after(&self, at: Option<usize>, p: f32, text: &[u32]) -> Vec<(usize, u32, f32)>;
}

/// Guesses, most likely first, so every beginning of the lists is a tree too.
#[derive(Clone, Default)]
pub struct Tree {
    /// Index of the guess it follows, or `ROOT`, and the token.
    pub nodes: Vec<(usize, u32)>,
    /// How likely each one is to be reached.
    pub p: Vec<f32>,
}

impl Tree {
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn truncate(&mut self, n: usize) {
        self.nodes.truncate(n);
        self.p.truncate(n);
    }

    fn push(&mut self, parent: usize, token: u32, p: f32) -> usize {
        self.nodes.push((parent, token));
        self.p.push(p);
        self.len() - 1
    }

    /// The guesses in any order, parents before children, put into this one.
    pub fn sorted(all: &[(usize, u32, f32)], most: usize) -> Tree {
        // a guess is never more likely than its parent and comes after it, so
        // a stable sort keeps parents in front
        let mut order: Vec<usize> = (0..all.len()).collect();
        order.sort_by(|&a, &b| all[b].2.total_cmp(&all[a].2));
        order.truncate(most);
        let mut place = vec![ROOT; all.len()];
        let mut tree = Tree::default();
        for n in order {
            let (parent, token, p) = all[n];
            place[n] = tree.push(if parent == ROOT { ROOT } else { place[parent] }, token, p);
        }
        tree
    }

    /// The guesses that turn out right when the exact model says `next(i)`
    /// after guess `i`, `next(ROOT)` after the text.
    pub fn follow(&self, mut next: impl FnMut(usize) -> Option<u32>) -> Vec<usize> {
        let mut path = Vec::new();
        let mut at = ROOT;
        while let Some(want) = next(at)
            && let Some(i) = self.nodes.iter().position(|&g| g == (at, want))
        {
            path.push(i);
            at = i;
        }
        path
    }
}

impl Guesser for Tree {
    fn after(&self, at: Option<usize>, _: f32, _: &[u32]) -> Vec<(usize, u32, f32)> {
        let parent = at.unwrap_or(ROOT);
        self.nodes.iter().enumerate().filter(|(_, g)| g.0 == parent).map(|(i, g)| (i, g.1, self.p[i])).collect()
    }
}

/// What a drafter says about the tokens after the pending one.
pub enum Draft {
    /// Candidates per position with a score for every pair of neighbours.
    Lattice(Lattice),
    /// A finished tree.
    Tree(Tree),
}

impl Draft {
    /// Who may be token number `depth` after the text, as (its name for it,
    /// token, ln of its chance once the token before is there).
    fn says(&self, from: From, depth: usize) -> Vec<(usize, u32, f32)> {
        let mut kids = match (self, from) {
            (Draft::Lattice(l), _) => l.says(from, depth),
            (Draft::Tree(_), From::Other) => Vec::new(),
            (Draft::Tree(t), From::Text) => t.after(None, 1.0, &[]),
            (Draft::Tree(t), From::Own(n)) => {
                let mut kids = t.after(Some(n), 1.0, &[]);
                kids.iter_mut().for_each(|k| k.2 /= t.p[n].max(f32::MIN_POSITIVE));
                kids
            }
        };
        // a chance too small for a number is still not nothing
        kids.iter_mut().for_each(|k| k.2 = k.2.clamp(f32::MIN_POSITIVE, 1.0).ln());
        kids
    }
}

impl Guesser for Draft {
    fn after(&self, at: Option<usize>, p: f32, text: &[u32]) -> Vec<(usize, u32, f32)> {
        match self {
            Draft::Lattice(l) => l.after(at, p, text),
            Draft::Tree(t) => t.after(at, p, text),
        }
    }
}

struct Node {
    p: f32,
    parent: usize,
    token: u32,
    /// who guessed it, and its name there
    who: usize,
    name: Option<usize>,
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

/// The `k` most likely guesses after `text`.  Where the first guesser knows
/// nothing more, the next one goes on.  Mixing them earlier makes the tree worse.
///
/// A pass that checks the set S of guesses yields 1 + sum of p over S tokens on
/// average, because each guess adds one token exactly when it is reached.  No
/// guess is likelier than its parent, so taking the likeliest one again and
/// again gives the set with the largest sum among all trees of that size.
pub fn grow(guessers: &[&dyn Guesser], text: &[u32], k: usize) -> Tree {
    let mut out = Tree::default();
    let mut heap = BinaryHeap::new();
    let recent = &text[text.len().saturating_sub(RECENT)..];
    let (mut at, mut who, mut name, mut p) = (ROOT, 0, None, 1.0f32);
    while out.len() < k {
        let mut seen = Vec::new();
        let mut n = at;
        while n != ROOT {
            seen.push(out.nodes[n].1);
            n = out.nodes[n].0;
        }
        seen.extend(recent.iter().rev());
        seen.reverse();
        while let Some(g) = guessers.get(who) {
            let kids = g.after(name, p, &seen);
            if !kids.is_empty() {
                heap.extend(kids.into_iter().map(|(name, token, p)| Node { p, parent: at, token, who, name: Some(name) }));
                break;
            }
            (who, name) = (who + 1, None);
        }
        let Some(n) = heap.pop() else { break };
        at = out.push(n.parent, n.token, n.p);
        (who, name, p) = (n.who, n.name, n.p);
    }
    out
}

/// How likely each of a drafter's candidates (logit, token) is to be the next
/// token after `pos`.  The draw of the exact model is no secret: its noise is
/// known before, so only the drafter's logits are uncertain.
pub fn chances<const N: usize>(top: [(f32, u32); N], pos: usize, sm: Sampling) -> [f32; N] {
    let w = match sm.draws() {
        true => top.map(|(v, r)| BELIEF * (v / sm.temperature + sm.noise(pos, r))),
        false => top.map(|t| t.0),
    };
    softmax(w)
}

fn softmax<const N: usize>(w: [f32; N]) -> [f32; N] {
    let most = w.iter().fold(f32::MIN, |a, &b| a.max(b));
    let e = w.map(|w| (w - most).exp());
    let sum: f32 = e.iter().sum();
    e.map(|e| e / sum)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn learned(text: &[u32]) -> Memory {
        let mut m = Memory::default();
        m.learn(text, 0);
        m
    }

    #[test]
    fn a_known_draw_changes_what_is_likely() {
        let top = [(3.0, 7), (2.5, 8), (-9.0, 9)];
        let p = chances(top, 5, Sampling::default());
        assert!(p[0] > p[1] && p[1] > p[2] && (p.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        // over many draws the likeliest guess is as often each token as the
        // model would draw it: 62% and 38%
        let first = (0..4000).filter(|&pos| {
            let p = chances(top, pos, Sampling { temperature: 1.0, seed: 3, ..Default::default() });
            p[0] > p[1]
        });
        let share = first.count() as f32 / 4000.0;
        assert!((share - 0.622).abs() < 0.03, "{share}");
    }

    #[test]
    fn a_drafter_tree_goes_on_with_the_memory() {
        let m = learned(&[5, 7, 8, 9]);
        // 7 was followed by 6 in the drafter's tree, so only 6 and 4 are open
        let t = Tree { nodes: vec![(ROOT, 7), (ROOT, 4), (0, 8)], p: vec![0.9, 0.1, 0.8] };
        let t = grow(&[&t, &m], &[5], 5);
        assert_eq!(t.nodes, vec![(ROOT, 7), (0, 8), (1, 9), (ROOT, 4)]);
        assert!(t.p.windows(2).all(|w| w[0] >= w[1]));
    }

    #[test]
    fn repeats_what_it_has_seen() {
        let m = learned(&(10..30).collect::<Vec<u32>>());
        let t = grow(&[&m], &[10, 11, 12], 5);
        assert_eq!(t.nodes, vec![(ROOT, 13), (0, 14), (1, 15), (2, 16), (3, 17)]);
        assert_eq!(grow(&[&m], &[99], 5).len(), 0);
        assert_eq!(grow(&[], &[10], 5).len(), 0);
    }

    #[test]
    fn lattice_guesses_go_on_with_the_memory() {
        // candidate 3 of both steps is nearly certain
        let mut score = [[0f32; TOP]; TOP];
        score.iter_mut().for_each(|r| r[3] = 20.0);
        let steps = (0..2).map(|s| Step { ids: std::array::from_fn(|c| (100 * (s + 1) + c) as u32), score, plain: [0.0; TOP] }).collect();
        let l = Lattice { steps, sharp: 1.0 };
        let t = grow(&[&l, &learned(&[103, 203, 7, 8])], &[1, 2], 4);
        assert_eq!(t.nodes, vec![(ROOT, 103), (0, 203), (1, 7), (2, 8)]);
        assert!(t.p.windows(2).all(|w| w[0] >= w[1]));
    }

    #[test]
    fn parents_come_first_and_the_tree_is_bounded() {
        let t = grow(&[&learned(&[1, 2, 3, 1, 2, 4, 1, 2, 5, 1, 2, 3])], &[1, 2], 9);
        assert!(t.len() <= 9 && t.nodes.iter().filter(|g| g.0 == ROOT).count() >= 2);
        assert!(t.nodes.iter().enumerate().all(|(i, g)| g.0 == ROOT || g.0 < i));
    }

    /// No tree of the same size holds more: against all of them.
    #[test]
    fn the_likeliest_guesses_are_the_best_tree() {
        let all = [(ROOT, 1, 0.6), (ROOT, 2, 0.3), (0, 3, 0.35), (0, 4, 0.2), (1, 5, 0.29), (2, 6, 0.34), (4, 7, 0.1), (5, 8, 0.05)];
        let whole = Tree::sorted(&all, all.len());
        for k in 1..=all.len() {
            let ours: f32 = grow(&[&whole], &[0], k).p.iter().sum();
            let best = (0u32..1 << all.len())
                .filter(|s| s.count_ones() as usize == k && all.iter().enumerate().all(|(i, g)| s >> i & 1 == 0 || g.0 == ROOT || s >> g.0 & 1 == 1))
                .map(|s| all.iter().enumerate().filter(|(i, _)| s >> i & 1 == 1).map(|(_, g)| g.2).sum::<f32>())
                .fold(0.0, f32::max);
            assert!((ours - best).abs() < 1e-6, "{k} guesses: {ours} against {best}");
        }
    }

    #[test]
    fn the_right_guesses_are_followed_to_the_end() {
        let t = Tree { nodes: vec![(ROOT, 7), (ROOT, 4), (0, 8), (1, 8), (2, 9)], p: vec![0.5; 5] };
        // the exact model: 4 after the text, then 8, then something else
        assert_eq!(t.follow(|i| Some(if i == ROOT { 4 } else if i == 1 { 8 } else { 9 })), vec![1, 3]);
        assert!(t.follow(|_| Some(1)).is_empty() && t.follow(|_| None).is_empty());
    }
}
