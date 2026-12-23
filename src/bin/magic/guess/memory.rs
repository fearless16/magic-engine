//! Training-free guesses: "after these last few tokens, what came next
//! before?", learned from the running text and from earlier answers.

use std::collections::HashMap;

use super::Guesser;

/// Tokens it looks back, at most.
pub const LONGEST: usize = 6;
/// Entries kept before the memory starts over (about 300 MB).
const LIMIT: usize = 3_000_000;

#[derive(Default)]
pub struct Memory {
    next: HashMap<u64, Vec<(u32, u32)>>,
}

fn key(h: &[u32]) -> u64 {
    h.iter().fold(h.len() as u64 ^ 0xcbf2_9ce4_8422_2325, |k, &t| (k ^ t as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29))
}

impl Memory {
    /// Learns the tokens of `text` from number `from` on, with what is before
    /// each of them.
    pub fn learn(&mut self, text: &[u32], from: usize) {
        for i in from..text.len() {
            if self.next.len() > LIMIT {
                self.next.clear();
            }
            let (tok, before) = (text[i], &text[..i]);
            for n in 1..=LONGEST.min(i) {
                let b = self.next.entry(key(&before[i - n..])).or_default();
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
}

/// It only looks at the text, so its guesses need no names.
impl Guesser for Memory {
    fn after(&self, _: Option<usize>, p: f32, text: &[u32]) -> Vec<(usize, u32, f32)> {
        for n in (1..=LONGEST.min(text.len())).rev() {
            if let Some(b) = self.next.get(&key(&text[text.len() - n..])) {
                let total: u32 = b.iter().map(|e| e.1).sum();
                // a long match is worth more than a short one
                let trust = n as f32 / (n as f32 + 0.5);
                return b.iter().map(|&(t, c)| (0, t, p * (trust * c as f32 / (total as f32 + 0.5)))).collect();
            }
        }
        Vec::new()
    }
}
