//! Chooses among everything that has something to say about the next token:
//! the drafter, the texts seen before, and what the exact model itself said
//! near this place in earlier passes.
//!
//! How much each of them is worth depends on the model, so nothing here is set
//! by hand: every pass tells which token was the right one, and from those the
//! weights are worked out while the engine runs.

use std::collections::{HashMap, VecDeque};

use super::{BELIEF, Draft, Guesser, Memory, memory};
use crate::rows::{LISTED, NOBODY, ROOT, Said, Sampling};

/// The drafter; the texts seen before; the row of the last pass at this place
/// after the same token; the last row after the same two tokens; after the
/// same token; the best any row of the last pass gave a token at this place.
const SOURCES: usize = 6;
const DRAFT: usize = 0;
const COPY: usize = 1;
/// The sources from here on are rows of the exact model.
const ROWS: usize = 2;
/// What is known of a candidate, see `Seen::step`.
const INPUTS: usize = 2 * SOURCES + (SOURCES - ROWS) + 7;
/// Weights differ by how far from the text a guess is.
const GROUPS: usize = 5;
/// Candidates taken from each row, the likeliest after the noise.
const FEW: usize = 8;
/// ln of a chance that is as good as none.
const FLOOR: f32 = -12.0;
/// Keeps the ln of a chance finite where nobody names a token.
const SOME: f32 = 1e-3;
/// Guesses less likely than this are not followed.
const HOPELESS: f32 = 1e-4;
/// Steps whose right token is known, before weights are worked out at all.
const ENOUGH: usize = 400;
/// Steps kept to learn from; the oldest go first.
const STEPS: usize = 8000;
/// Rows kept of an answer; the oldest go first.
const KEPT: usize = 1 << 16;
/// How strongly the weights of a group are held at those of all groups.
const RIDGE: f64 = 10.0;

type Inputs = [f32; INPUTS];
type Weights = [Inputs; GROUPS];

fn group(depth: usize) -> usize {
    match depth {
        0 | 1 => 0,
        2 => 1,
        3 | 4 => 2,
        5..=8 => 3,
        _ => 4,
    }
}

/// What the exact model said after one row.
#[derive(Clone, Copy)]
struct Row {
    token: u32,
    before: u32,
    /// Index in the text of the token it speaks about.
    place: usize,
    /// (token, ln of its chance), likeliest first.
    said: [(u32, f32); LISTED],
}

/// One step of a pass whose right token is known.
struct Step {
    group: usize,
    /// Which of `seen` came true; the last one stands for none of them.
    right: usize,
    seen: Vec<Inputs>,
}

/// What was learned about one way of asking.
#[derive(Default)]
struct Lesson {
    weights: Option<Weights>,
    /// Steps the weights were worked out from.
    from: usize,
    steps: VecDeque<Step>,
    /// Steps since then.
    new: usize,
}

impl Lesson {
    /// Each time it knows twice as much, and later whenever all is new.
    fn due(&self) -> bool {
        self.new >= self.from.clamp(ENOUGH, STEPS)
    }
}

#[derive(Default)]
pub struct Chooser {
    /// Without and with chance in the draw.
    lessons: [Lesson; 2],
    /// Rows of this answer, the oldest gone; `first` is the number of the
    /// first one still there.
    rows: VecDeque<Row>,
    first: usize,
    /// The number of the last row after a token, or after two.
    one: HashMap<u32, usize>,
    two: HashMap<(u32, u32), usize>,
    /// How many of `rows` are of the last pass.
    last: usize,
}

impl Chooser {
    /// A new answer begins.
    pub fn start(&mut self) {
        self.rows.clear();
        self.one.clear();
        self.two.clear();
        (self.first, self.last) = (0, 0);
    }

    /// It knows enough to choose for draws like `sm`.
    pub fn ready(&self, sm: Sampling) -> bool {
        self.lessons[sm.draws() as usize].weights.is_some()
    }

    /// Everything that is known before a pass.  `len`: tokens of the text, the
    /// last of which the model has not read yet.
    pub fn seen<'a>(&'a self, draft: Option<&'a Draft>, mem: &'a Memory, len: usize, sm: Sampling) -> Seen<'a> {
        let last = self.rows.range(self.rows.len() - self.last..);
        let deep = last.clone().map(|r| r.place + 1).max().unwrap_or(len).saturating_sub(len);
        let mut near: Vec<Vec<(u32, f32)>> = vec![Vec::new(); deep];
        for r in last {
            if let Some(n) = r.place.checked_sub(len) {
                near[n].extend(r.said.iter().filter(|s| s.1 > FLOOR));
            }
        }
        for n in &mut near {
            // one entry per token, its best
            n.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(b.1.total_cmp(&a.1)));
            n.dedup_by_key(|s| s.0);
        }
        Seen { c: self, draft, mem, len, sm, near }
    }

    /// The exact model said `fresh` one after the other: remembers what the
    /// guessers knew about each of them.  Ask before `heard` and before `mem`
    /// has learned them.  `text` ends with the token before `fresh`.
    pub fn learn(&mut self, draft: Option<&Draft>, mem: &Memory, text: &[u32], fresh: &[u32], sm: Sampling) {
        let mut path = text[text.len().saturating_sub(memory::LONGEST)..].to_vec();
        let mut steps = Vec::with_capacity(fresh.len());
        let seen = self.seen(draft, mem, text.len(), sm);
        let mut from = From::Text;
        for (i, &t) in fresh.iter().enumerate() {
            let (names, inputs) = seen.step(from, i + 1, &path);
            from = From::Other;
            if !names.is_empty() {
                let right = names.iter().position(|n| n.0 == t);
                if let Some(own) = right.and_then(|k| names[k].1) {
                    from = From::Own(own);
                }
                steps.push(Step { group: group(i + 1), right: right.unwrap_or(names.len()), seen: inputs });
            }
            path.push(t);
        }
        let lesson = &mut self.lessons[sm.draws() as usize];
        lesson.new += steps.len();
        lesson.steps.extend(steps);
        lesson.steps.drain(..lesson.steps.len().saturating_sub(STEPS));
    }

    /// What the exact model said after each row of a pass that went on from
    /// `text`, whose last token is row 0.
    pub fn heard<'a>(&mut self, text: &[u32], tokens: &[u32], parents: &[usize], list: impl Fn(usize) -> &'a [Said], sm: Sampling) {
        let mut depth = vec![0usize; tokens.len()];
        for (i, &p) in parents.iter().enumerate().filter(|p| *p.1 != ROOT) {
            depth[i] = depth[p] + 1;
        }
        // what is said nearest to the text is the last word
        let mut order: Vec<usize> = (0..tokens.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(depth[i]));
        let sharp = if sm.draws() { sm.sharpness() } else { 1.0 };
        self.last = 0;
        for i in order {
            let list = list(i);
            if list.first().is_none_or(|s| s.token == NOBODY) {
                continue; // a model that does not tell
            }
            let mut said = [(NOBODY, f32::MIN); LISTED];
            for (to, s) in said.iter_mut().zip(list.iter().filter(|s| s.token != NOBODY)) {
                *to = (s.token, s.logit * sharp);
            }
            let most = said[0].1;
            let sum: f32 = said.iter().map(|s| (s.1 - most).exp()).sum();
            said.iter_mut().for_each(|s| s.1 -= most + sum.ln());
            let before = if parents[i] == ROOT { text.len().checked_sub(2).map_or(NOBODY, |n| text[n]) } else { tokens[parents[i]] };
            self.keep(Row { token: tokens[i], before, place: text.len() + depth[i], said });
        }
    }

    fn keep(&mut self, row: Row) {
        if self.rows.len() == KEPT
            && let Some(old) = self.rows.pop_front()
        {
            // unless a later row has taken its place
            if self.one.get(&old.token) == Some(&self.first) {
                self.one.remove(&old.token);
            }
            if self.two.get(&(old.before, old.token)) == Some(&self.first) {
                self.two.remove(&(old.before, old.token));
            }
            self.first += 1;
        }
        let number = self.first + self.rows.len();
        self.one.insert(row.token, number);
        self.two.insert((row.before, row.token), number);
        self.rows.push_back(row);
        self.last += 1;
    }

    fn row(&self, number: Option<&usize>) -> Option<&[(u32, f32)]> {
        self.rows.get(number? - self.first).map(|r| &r.said[..])
    }

    /// Works out new weights if enough has been learned since the last time.
    /// Returns whether it did.
    pub fn fit(&mut self) -> bool {
        let mut any = false;
        for l in self.lessons.iter_mut().filter(|l| l.due()) {
            let weights = solve(l.steps.make_contiguous());
            // numbers that broke must not end the guessing
            if weights.as_flattened().iter().all(|w| w.is_finite()) {
                l.weights = Some(weights);
            }
            (l.from, l.new, any) = (l.steps.len(), 0, true);
        }
        any
    }

    /// The weights as bytes, for the next start.
    pub fn saved(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for l in &self.lessons {
            out.extend((if l.weights.is_some() { l.from as u32 } else { 0 }).to_le_bytes());
            out.extend(l.weights.unwrap_or([[0.0; INPUTS]; GROUPS]).as_flattened().iter().flat_map(|w| w.to_le_bytes()));
        }
        out
    }

    /// Takes up what `saved` gave.  False if these are not such bytes; then
    /// nothing has changed.
    pub fn resume(&mut self, bytes: &[u8]) -> bool {
        let words: Vec<[u8; 4]> = bytes.as_chunks().0.to_vec();
        let each = 1 + GROUPS * INPUTS;
        if bytes.len() != 4 * 2 * each || words.chunks(each).any(|l| l[1..].iter().any(|w| !f32::from_le_bytes(*w).is_finite())) {
            return false;
        }
        for (l, w) in self.lessons.iter_mut().zip(words.chunks(each)) {
            let from = u32::from_le_bytes(w[0]) as usize;
            let weights = std::array::from_fn(|g| std::array::from_fn(|i| f32::from_le_bytes(w[1 + g * INPUTS + i])));
            *l = Lesson { weights: (from > 0).then_some(weights), from, ..Default::default() };
        }
        true
    }
}

/// What a guess follows, as the drafter sees it.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum From {
    /// The text.
    Text,
    /// Its own guess of this name.
    Own(usize),
    /// A token that it did not guess there.
    Other,
}

/// What everybody knows before one pass.
pub struct Seen<'a> {
    c: &'a Chooser,
    draft: Option<&'a Draft>,
    mem: &'a Memory,
    len: usize,
    sm: Sampling,
    /// By distance from the text: the best that any row of the last pass gave
    /// a token there, by token.
    near: Vec<Vec<(u32, f32)>>,
}

/// A candidate, and the drafter's name for it if it is one of its own.
type Named = (u32, Option<usize>);

impl Seen<'_> {
    /// Who may be token number `depth` after the text, and what is known about
    /// each; the last inputs stand for none of them.  `path` ends with the
    /// token before it.
    fn step(&self, from: From, depth: usize, path: &[u32]) -> (Vec<Named>, Vec<Inputs>) {
        let noise = |t: u32| if self.sm.draws() { self.sm.noise(self.len + depth - 2, t) } else { 0.0 };
        let [.., before, token] = *path else { return Default::default() };
        let drafted = self.draft.map_or(Vec::new(), |d| d.says(from, depth));
        let (looked, copied) = self.mem.seen(path).map_or((0, Vec::new()), |(n, kids)| (n, kids.collect()));
        let c = self.c;
        let place = self.len + depth - 1;
        let same = c.rows.range(c.rows.len() - c.last..).rev().find(|r| r.place == place && r.token == token);
        let rows: [&[(u32, f32)]; SOURCES - ROWS] = [
            same.map_or(&[], |r| &r.said),
            c.row(c.two.get(&(before, token))).unwrap_or_default(),
            c.row(c.one.get(&token)).unwrap_or_default(),
            self.near.get(depth - 1).map_or(&[], |n| n),
        ];

        // the noise is part of what decides, so it is asked for once per token
        let mut names: Vec<Named> = drafted.iter().map(|d| (d.1, Some(d.0))).collect();
        let mut dice: Vec<f32> = drafted.iter().map(|d| noise(d.1)).collect();
        for &(t, _) in &copied {
            if !names.iter().any(|n| n.0 == t) {
                names.push((t, None));
                dice.push(noise(t));
            }
        }
        for row in rows {
            let mut best = [(f32::MIN, NOBODY, 0.0); FEW];
            for &(t, lp) in row.iter().filter(|s| s.1 > FLOOR) {
                let d = noise(t);
                let v = lp + d;
                if v > best[FEW - 1].0 {
                    let at = best.partition_point(|b| b.0 >= v);
                    best[at..].rotate_right(1);
                    best[at] = (v, t, d);
                }
            }
            for (_, t, d) in best.into_iter().filter(|b| b.1 != NOBODY) {
                if !names.iter().any(|n| n.0 == t) {
                    names.push((t, None));
                    dice.push(d);
                }
            }
        }
        if names.is_empty() {
            return Default::default();
        }

        let n = names.len();
        let mut seen = vec![[0f32; INPUTS]; n + 1];
        let (mut sum, mut top) = (vec![0f32; n], vec![0f32; n]);
        let mut add = |k: usize, p: f32| {
            sum[k] += p;
            top[k] = top[k].max(p);
        };
        for (k, d) in drafted.iter().enumerate() {
            (seen[k][0], seen[k][1]) = (d.2, 1.0);
            add(k, d.2.exp());
        }
        for &(t, p) in &copied {
            if let Some(k) = names.iter().position(|n| n.0 == t) {
                (seen[k][2 * COPY], seen[k][2 * COPY + 1]) = (p.ln(), 1.0);
                add(k, p);
            }
        }
        for (s, row) in rows.into_iter().enumerate() {
            let at = 2 * ROWS + 3 * s;
            let mut all = 0.0;
            // the rows of the last pass together are sorted by token
            let sorted = s + 1 == rows.len();
            for (k, &(t, _)) in names.iter().enumerate() {
                let lp = if sorted { row.binary_search_by_key(&t, |s| s.0).ok().map(|i| row[i].1) } else { row.iter().find(|s| s.0 == t).map(|s| s.1) };
                if let Some(lp) = lp.filter(|&lp| lp > FLOOR) {
                    let w = (BELIEF * (lp + dice[k])).exp();
                    (seen[k][at], seen[k][at + 1], seen[k][at + 2]) = (lp, 1.0, w);
                    all += w;
                }
            }
            for (k, seen) in seen[..n].iter_mut().enumerate().filter(|s| s.1[at + 1] > 0.0) {
                let p = seen[at + 2] / all;
                seen[at + 2] = p.max(f32::MIN_POSITIVE).ln();
                add(k, p);
            }
        }
        let at = 2 * ROWS + 3 * rows.len();
        for (k, seen) in seen[..n].iter_mut().enumerate() {
            let own = seen[2 * DRAFT + 1];
            seen[at] = dice[k];
            seen[at + 1] = dice[k] * (1.0 - own);
            seen[at + 2] = dice[k] * seen[2 * DRAFT];
            seen[at + 3] = (sum[k] + SOME).ln();
            seen[at + 4] = (top[k] + SOME).ln();
            seen[at + 5] = looked as f32 / memory::LONGEST as f32 * seen[2 * COPY + 1];
        }
        seen[n][INPUTS - 1] = 1.0;
        (names, seen)
    }
}

/// A guess is called by its distance from the text and the drafter's name.
impl Guesser for Seen<'_> {
    fn after(&self, at: Option<usize>, p: f32, text: &[u32]) -> Vec<(usize, u32, f32)> {
        const DEEP: usize = 1 << 32;
        let Some(weights) = &self.c.lessons[self.sm.draws() as usize].weights else { return Vec::new() };
        let (depth, from) = match at {
            None => (1, From::Text),
            Some(n) => (n / DEEP + 1, (n % DEEP).checked_sub(1).map_or(From::Other, From::Own)),
        };
        let (names, seen) = self.step(from, depth, text);
        let w = &weights[group(depth)];
        let mut q: Vec<f32> = seen.iter().map(|x| x.iter().zip(w).map(|(x, w)| x * w).sum()).collect();
        let most = q.iter().fold(f32::MIN, |a, &b| a.max(b));
        q.iter_mut().for_each(|q| *q = (*q - most).exp());
        let all: f32 = q.iter().sum();
        let kids = names.iter().zip(&q).map(|(n, q)| (depth * DEEP + n.1.map_or(0, |own| own + 1), n.0, p * (q / all)));
        kids.filter(|k| k.2 > HOPELESS).collect()
    }
}

/// Weights under which the right tokens are likeliest: first one set for all
/// groups, then what each group has beside it.
fn solve(steps: &[Step]) -> Weights {
    // inputs of about the same size, so that one ridge fits all
    let mut size = [0f64; INPUTS];
    for s in steps {
        for x in &s.seen {
            size.iter_mut().zip(x).for_each(|(a, &x)| *a += (x as f64).powi(2) / s.seen.len() as f64);
        }
    }
    let size = size.map(|a| (a / steps.len().max(1) as f64).sqrt() + 1e-3);
    let all: Vec<&Step> = steps.iter().collect();
    let shared = newton(&all, &size, &[0.0; INPUTS], RIDGE * 0.1);
    std::array::from_fn(|g| {
        let own: Vec<&Step> = all.iter().filter(|s| s.group == g).copied().collect();
        let w = newton(&own, &size, &shared, RIDGE);
        std::array::from_fn(|i| (w[i] / size[i]) as f32)
    })
}

type Vector = [f64; INPUTS];

/// Newton's method for the likeliest weights, held at `w0` by `ridge`.
fn newton(steps: &[&Step], size: &Vector, w0: &Vector, ridge: f64) -> Vector {
    let mut w = *w0;
    let (mut loss, mut slope, mut bend) = weigh(steps, size, &w, w0, ridge);
    for _ in 0..12 {
        let step = cholesky(bend, slope);
        let mut share = 1.0;
        let next = loop {
            let to = std::array::from_fn(|i| w[i] - share * step[i]);
            let new = weigh(steps, size, &to, w0, ridge);
            if new.0 <= loss {
                break Some((to, new));
            }
            share /= 2.0;
            if share < 1e-3 {
                break None;
            }
        };
        let Some((to, new)) = next else { break };
        let gain = loss - new.0;
        w = to;
        (loss, slope, bend) = new;
        if gain < 1e-4 * loss {
            break;
        }
    }
    w
}

/// -ln of the chance of everything that came true, its slope and its bend.
fn weigh(steps: &[&Step], size: &Vector, w: &Vector, w0: &Vector, ridge: f64) -> (f64, Vector, [Vector; INPUTS]) {
    use rayon::prelude::*;
    let none = || (0.0, [0.0; INPUTS], [[0.0; INPUTS]; INPUTS]);
    let scaled: Vector = std::array::from_fn(|i| w[i] / size[i]);
    let sums = steps.par_chunks(64).map(|steps| {
        let mut out = none();
        let mut q = Vec::new();
        for s in steps {
            q.clear();
            q.extend(s.seen.iter().map(|x| x.iter().zip(&scaled).map(|(&x, w)| x as f64 * w).sum::<f64>()));
            let most = q.iter().copied().fold(f64::MIN, f64::max);
            let all: f64 = q.iter().map(|q| (q - most).exp()).sum();
            out.0 -= q[s.right] - most - all.ln();
            let mut mean = [0.0; INPUTS];
            for (x, q) in s.seen.iter().zip(&q) {
                let p = (q - most).exp() / all;
                for i in 0..INPUTS {
                    let v = p * x[i] as f64;
                    mean[i] += v;
                    // the other half is the same
                    out.2[i].iter_mut().zip(x).take(i + 1).for_each(|(o, &x)| *o += v * x as f64);
                }
            }
            for i in 0..INPUTS {
                out.1[i] += mean[i] - s.seen[s.right][i] as f64;
                for j in 0..=i {
                    out.2[i][j] -= mean[i] * mean[j];
                }
            }
        }
        out
    });
    // in order, so that the same steps always give the same weights
    let mut out = none();
    for part in sums.collect::<Vec<_>>() {
        out.0 += part.0;
        for i in 0..INPUTS {
            out.1[i] += part.1[i];
            for j in 0..=i {
                out.2[i][j] += part.2[i][j];
            }
        }
    }
    for i in 0..INPUTS {
        out.1[i] /= size[i];
        for j in 0..=i {
            out.2[i][j] /= size[i] * size[j];
        }
        out.0 += ridge / 2.0 * (w[i] - w0[i]).powi(2);
        out.1[i] += ridge * (w[i] - w0[i]);
        out.2[i][i] += ridge;
    }
    out
}

/// x with a x = b, for a matrix that bends upwards everywhere, of which only
/// the lower half is read.
fn cholesky(mut a: [Vector; INPUTS], mut b: Vector) -> Vector {
    for i in 0..INPUTS {
        for j in 0..=i {
            let v = a[i][j] - (0..j).map(|k| a[i][k] * a[j][k]).sum::<f64>();
            a[i][j] = if i == j { v.max(f64::MIN_POSITIVE).sqrt() } else { v / a[j][j] };
        }
        b[i] = (b[i] - (0..i).map(|k| a[i][k] * b[k]).sum::<f64>()) / a[i][i];
    }
    for i in (0..INPUTS).rev() {
        b[i] = (b[i] - (i + 1..INPUTS).map(|k| a[k][i] * b[k]).sum::<f64>()) / a[i][i];
    }
    b
}

#[cfg(test)]
mod tests {
    use super::super::{Lattice, TOP, grow, lattice};
    use super::*;
    use crate::rows::chain;

    fn said(tokens: &[(u32, f32)]) -> Vec<Said> {
        let mut v: Vec<Said> = tokens.iter().map(|&(token, logit)| Said { token, logit }).collect();
        v.resize(LISTED, Said { token: NOBODY, logit: -3.4e38 });
        v
    }

    struct Dice(u32);
    impl Dice {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (self.0 >> 8) as f64 / (1 << 24) as f64
        }
    }

    /// Against differences of the loss itself.
    #[test]
    fn slope_and_bend_are_those_of_the_loss() {
        let mut d = Dice(5);
        let steps: Vec<Step> = (0..90)
            .map(|i| {
                let seen: Vec<Inputs> = (0..2 + i % 7).map(|_| std::array::from_fn(|_| d.next() as f32 * 2.0 - 1.0)).collect();
                Step { group: 0, right: i % seen.len(), seen }
            })
            .collect();
        let steps: Vec<&Step> = steps.iter().collect();
        let size = std::array::from_fn(|i| 0.5 + i as f64 / 10.0);
        let (w, w0) = (std::array::from_fn(|_| d.next() - 0.5), std::array::from_fn(|_| d.next() - 0.5));
        let of = |w: &Vector| weigh(&steps, &size, w, &w0, 3.0);
        let (_, slope, bend) = of(&w);
        for i in 0..INPUTS {
            let moved = |by: f64| {
                let mut w = w;
                w[i] += by;
                of(&w)
            };
            let (up, down) = (moved(1e-4), moved(-1e-4));
            assert!(((up.0 - down.0) / 2e-4 - slope[i]).abs() < 1e-5, "slope {i}: {} {}", (up.0 - down.0) / 2e-4, slope[i]);
            for (j, row) in bend.iter().enumerate().skip(i) {
                assert!(((up.1[j] - down.1[j]) / 2e-4 - row[i]).abs() < 1e-5, "bend {j} {i}");
            }
        }
        // at the best weights nothing slopes any more
        let best = newton(&steps, &size, &w0, 3.0);
        assert!(of(&best).1.iter().all(|s| s.abs() < 0.2) && of(&best).0 < of(&w0).0);
        let x = cholesky(bend, slope);
        for i in 0..INPUTS {
            let row: f64 = (0..INPUTS).map(|j| bend[i.max(j)][i.min(j)] * x[j]).sum();
            assert!((row - slope[i]).abs() < 1e-6, "{i}");
        }
    }

    /// The copies are always wrong here, and the row after the same token is
    /// right four times out of five.
    #[test]
    fn it_finds_out_whom_to_trust() {
        let (mut c, mut mem, mut d, sm) = (Chooser::default(), Memory::default(), Dice(9), Sampling::default());
        mem.learn(&(0..50).flat_map(|t| [t, 900]).collect::<Vec<_>>(), 0);
        let truth = |t: u32| (t * 7 + 1) % 50;
        let far = vec![8; 5000];
        let (mut text, mut asked) = (vec![1, 1, 1], 0);
        while !c.fit() {
            assert!(!c.ready(sm));
            let last = text[text.len() - 1];
            let next = if d.next() < 0.8 { truth(last) } else { 700 };
            c.learn(None, &mem, &text, &[next], sm);
            // a row far away from here, about the token that comes now
            c.heard(&far, &[next], &[ROOT], |_| Box::leak(said(&[(truth(next), 2.0), (800, 1.0), (801, 1.0)]).into_boxed_slice()), sm);
            text.push(if next == 700 { 3 } else { next });
            asked += 1;
        }
        // the first token had no row and no copy after it
        assert!((ENOUGH..=ENOUGH + 2).contains(&asked), "{asked}");
        assert!(c.ready(sm) && !c.ready(Sampling { temperature: 1.0, ..sm }));
        let t = grow(&[&c.seen(None, &mem, 3, sm)], &[1, 1, 8], 5);
        assert_eq!(t.nodes[0], (ROOT, truth(8)));
        assert!((t.p[0] - 0.8).abs() < 0.06, "said to be right with {}", t.p[0]);
        assert!(t.nodes.iter().zip(&t.p).all(|(n, &p)| n.1 != 900 || p < 0.05));
        // what is unknown is not shared out among the known ones
        let first: f32 = t.nodes.iter().zip(&t.p).filter(|n| n.0.0 == ROOT).map(|n| n.1).sum();
        assert!(first < 0.9, "{first}");
    }

    #[test]
    fn every_source_lands_in_its_place() {
        let sm = Sampling { temperature: 0.5, seed: 3, ..Default::default() };
        let mut score = [[0f32; TOP]; TOP];
        score[2][5] = 4.0;
        let steps = vec![lattice::Step { ids: std::array::from_fn(|c| 40 + c as u32), score, plain: [1.0; TOP] }; 2];
        // the text is 10 tokens long, so the model has read 9
        let text = [0, 0, 0, 0, 0, 0, 0, 0, 6, 7];
        let draft = Draft::Lattice(Lattice::new(steps, 9, sm));
        let mut c = Chooser::default();
        let mem = Memory::default();
        // the last pass: row 0 was 6, then came the guesses 7 and, after it, 42
        let lists = [said(&[(7, 9.0)]), said(&[(1, 2.0), (2, 1.0)]), said(&[(45, 3.0), (77, 3.0)])];
        c.heard(&text[..9], &[6, 7, 42], &chain(3), |i| &lists[i], sm);
        let s = c.seen(Some(&draft), &mem, 10, sm);
        // first token after the text: row 1 speaks about it, at the same place,
        // after the same token and after the same two
        let (names, x) = s.step(From::Text, 1, &text[4..]);
        assert_eq!(names.len(), TOP + 2);
        assert_eq!(x.len(), names.len() + 1);
        let one = names.iter().position(|n| *n == (1, None)).expect("row 1 names it");
        // logits 2 and 1 at temperature 0.5 are 2 apart: 1 / (1 + e^-2)
        let lp = 0.880_797f32.ln();
        for at in [4, 7, 10, 13] {
            assert!((x[one][at] - lp).abs() < 1e-5 && x[one][at + 1] == 1.0, "source at {at}: {:?}", x[one]);
        }
        assert_eq!(x[one][..4], [0.0; 4]);
        assert!((x[one][16] - sm.noise(9, 1)).abs() < 1e-6 && x[one][17] == x[one][16] && x[one][18] == 0.0);
        assert_eq!((x[0][1], x[0][5], x[0][17]), (1.0, 0.0, 0.0));
        assert_eq!(names[5], (45, Some(5)));
        assert!(x[names.len()][..INPUTS - 1].iter().all(|v| *v == 0.0) && x[names.len()][INPUTS - 1] == 1.0);
        // second token: after the drafter's 42 its pair counts, after 77 not
        let own = s.step(From::Own(2), 2, &[6, 7, 42]);
        let dice: [f32; TOP] = std::array::from_fn(|c| sm.noise(10, 40 + c as u32));
        let share = |v: &dyn Fn(usize) -> f32| {
            let e: Vec<f32> = (0..TOP).map(|c| (BELIEF * (v(c) / 0.5 + dice[c])).exp()).collect();
            (e[5] / e.iter().sum::<f32>()).ln()
        };
        assert_eq!(own.0[5], (45, Some(TOP + 5)));
        assert!((own.1[5][0] - share(&|c| if c == 5 { 4.0 } else { 0.0 })).abs() < 1e-4);
        // row 2 is after 42, and named 45 and 77 alike
        assert!((own.1[5][4] - 0.5f32.ln()).abs() < 1e-5);
        let other = s.step(From::Other, 2, &[6, 7, 77]);
        assert!((other.1[5][0] - share(&|_| 1.0)).abs() < 1e-4);
        // nothing was said after 77, only at its place
        assert_eq!((other.1[5][5], other.1[5][8], other.1[5][11], other.1[5][14]), (0.0, 0.0, 0.0, 1.0));
        // nobody knows anything about the third
        assert!(s.step(From::Other, 3, &[6, 7, 99]).0.is_empty());
    }

    /// Two rows after the same token: the one nearer to the text counts.
    #[test]
    fn the_row_nearest_to_the_text_has_the_last_word() {
        let (mut c, sm) = (Chooser::default(), Sampling::default());
        let lists = [said(&[(1, 1.0)]), said(&[(2, 1.0)]), said(&[(3, 1.0)])];
        c.heard(&[4, 5], &[5, 5, 5], &chain(3), |i| &lists[i], sm);
        assert_eq!(c.row(c.one.get(&5)).expect("a row")[0].0, 1);
        assert_eq!(c.row(c.two.get(&(5, 5))).expect("a row")[0].0, 2);
        assert_eq!(c.row(c.two.get(&(4, 5))).expect("a row")[0].0, 1);
        c.start();
        assert!(c.one.is_empty() && c.two.is_empty() && c.rows.is_empty());
        assert!(c.seen(None, &Memory::default(), 2, sm).step(From::Text, 1, &[4, 5]).0.is_empty());
    }

    #[test]
    fn a_long_answer_forgets_its_oldest_rows() {
        let (mut c, sm) = (Chooser::default(), Sampling::default());
        let list = said(&[(1, 1.0)]);
        let passes = KEPT as u32 / 64 + 20;
        for i in 0..passes {
            // every token once, but for 7 in the first and in a late pass
            let tokens: Vec<u32> = (0..64).map(|k| if k == 0 && (i == 0 || i + 9 == passes) { 7 } else { 100 + i * 64 + k }).collect();
            c.heard(&[7; 9], &tokens, &chain(64), |_| &list, sm);
        }
        assert_eq!((c.rows.len(), c.last, c.first), (KEPT, 64, 20 * 64));
        assert!(c.one.len() <= KEPT && c.two.len() <= KEPT);
        assert!(c.one.values().chain(c.two.values()).all(|&n| n >= c.first));
        assert!(c.row(c.one.get(&7)).is_some(), "its later row is still there");
        assert!(!c.one.contains_key(&(100 + 64)) && c.one.contains_key(&(100 + 20 * 64)));
    }

    #[test]
    fn what_was_learned_outlives_the_program() {
        let mut c = Chooser::default();
        c.lessons[1] = Lesson { weights: Some(std::array::from_fn(|g| std::array::from_fn(|i| (g * 100 + i) as f32))), from: 1234, ..Default::default() };
        let bytes = c.saved();
        let mut d = Chooser::default();
        assert!(!d.resume(&bytes[1..]) && !d.resume(&[]));
        let mut broken = bytes.clone();
        broken[4..8].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(!d.resume(&broken) && d.lessons.iter().all(|l| l.weights.is_none()));
        assert!(d.resume(&bytes));
        assert_eq!((d.lessons[1].weights, d.lessons[1].from), (c.lessons[1].weights, 1234));
        assert!(d.lessons[0].weights.is_none());
        // it learns on, but not before it knows as much again
        d.lessons[1].new = 1233;
        assert!(!d.lessons[1].due());
        d.lessons[1].new = 1234;
        assert!(d.lessons[1].due());
    }
}
