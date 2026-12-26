//! Training-free guesses: "after these last few tokens, what came next
//! before?", learned from the running text and from earlier answers.

use std::collections::HashMap;

use super::Guesser;

/// Tokens it looks back, at most.
pub const LONGEST: usize = 6;
/// Entries kept at most (about 300 MB); the older half goes first.
const LIMIT: usize = 3_000_000;

type Seen = HashMap<u64, Vec<(u32, u32)>>;

pub struct Memory {
    /// New and used entries go here; full at half the limit, it becomes `old`.
    young: Seen,
    old: Seen,
    limit: usize,
}

impl Default for Memory {
    fn default() -> Memory {
        Memory { young: Seen::new(), old: Seen::new(), limit: LIMIT }
    }
}

fn key(h: &[u32]) -> u64 {
    h.iter().fold(h.len() as u64 ^ 0xcbf2_9ce4_8422_2325, |k, &t| (k ^ t as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29))
}

impl Memory {
    /// Learns the tokens of `text` from number `from` on, with what is before
    /// each of them.
    pub fn learn(&mut self, text: &[u32], from: usize) {
        for i in from..text.len() {
            if self.young.len() >= self.limit / 2 {
                self.old = std::mem::take(&mut self.young);
            }
            let (tok, before) = (text[i], &text[..i]);
            for n in 1..=LONGEST.min(i) {
                let k = key(&before[i - n..]);
                let b = self.young.entry(k).or_insert_with(|| self.old.remove(&k).unwrap_or_default());
                // most recent first: the newest continuation wins ties
                let c = match b.iter().position(|e| e.0 == tok) {
                    Some(at) => b.remove(at).1 + 1,
                    None => 1,
                };
                b.insert(0, (tok, c));
                b.truncate(8);
            }
        }
    }

    /// How many of the last tokens of `text` it has seen together before, and
    /// what came next then, with its chance.
    pub fn seen(&self, text: &[u32]) -> Option<(usize, impl Iterator<Item = (u32, f32)>)> {
        let (n, b) = (1..=LONGEST.min(text.len())).rev().find_map(|n| {
            let k = key(&text[text.len() - n..]);
            self.young.get(&k).or_else(|| self.old.get(&k)).map(|b| (n, b))
        })?;
        let total: u32 = b.iter().map(|e| e.1).sum();
        // a long match is worth more than a short one
        let trust = n as f32 / (n as f32 + 0.5);
        Some((n, b.iter().map(move |&(t, c)| (t, trust * c as f32 / (total as f32 + 0.5)))))
    }
}

/// It only looks at the text, so its guesses need no names.
impl Guesser for Memory {
    fn after(&self, _: Option<usize>, p: f32, text: &[u32]) -> Vec<(usize, u32, f32)> {
        self.seen(text).map_or(Vec::new(), |(_, kids)| kids.map(|(t, q)| (0, t, p * q)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_full_memory_forgets_the_oldest_and_keeps_what_was_used() {
        let mut m = Memory { limit: 600, ..Memory::default() };
        let knows = |m: &Memory, text: &[u32], next: u32| m.after(None, 1.0, text).iter().any(|g| g.1 == next);
        m.learn(&[1, 2, 3], 0);
        // many times what it holds, in pieces of 10 entries or less
        for i in 0..2000u32 {
            let recent = [10 * i + 100, 10 * i + 101, 10 * i + 102];
            m.learn(&recent, 0);
            assert!(knows(&m, &recent[..2], recent[2]));
            if i >= 20 {
                assert!(knows(&m, &[10 * (i - 20) + 100], 10 * (i - 20) + 101), "learned lately, at {i}");
            }
            if i % 20 == 0 {
                m.learn(&[1, 2], 1);
            }
            assert!(m.young.len() + m.old.len() <= 606);
        }
        assert!(knows(&m, &[1], 2), "in use all along");
        assert!(!knows(&m, &[100], 101), "long unused");
    }
}
