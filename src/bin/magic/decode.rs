//! The decode loop: guesses are cheap and may be wrong, so the exact model
//! checks a whole tree of them in one pass.  Only tokens the exact model picks
//! itself are kept, so guessing changes the speed and never the text.
//!
//! Nothing here knows what kind of model it is or what a token means.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use crate::guess::{Chooser, Draft, Guesser, Memory, Price, Tree, grow};
use crate::model::{Facts, Model, Saved, Shelf};
use crate::rows::{MAX_ROWS, NOBODY, ROOT, Sampling, chain, median_ms};
use crate::vision::{Eyes, Picture};

/// What the model goes on from.
#[derive(Clone, Default)]
pub struct Prompt {
    pub tokens: Vec<u32>,
    /// Each with the place of its first token, in the order of the text.  The
    /// tokens there only hold the place.
    pub pictures: Vec<(usize, Arc<Picture>)>,
}

impl From<Vec<u32>> for Prompt {
    fn from(tokens: Vec<u32>) -> Prompt {
        Prompt { tokens, pictures: Vec::new() }
    }
}

/// How much of the start of two texts is the same.  Pictures count by place
/// and key: their tokens all look alike.
fn shared(a: &[u32], seen: &[(usize, u128)], b: &[u32], wanted: &[(usize, u128)]) -> usize {
    let words = a.iter().zip(b).take_while(|(a, b)| a == b).count();
    let same = seen.iter().zip(wanted).take_while(|(a, b)| a == b).count();
    // the first picture that only one of them has there
    [seen, wanted].iter().filter_map(|p| p.get(same)).map(|p| p.0).fold(words, usize::min)
}

/// Tokens that are worth a copy of a text: fewer are read again as quickly.
const WORTH: usize = 1024;

/// A text, and the place and key of its pictures.
type Known<'a> = (&'a [u32], &'a [(usize, u128)]);

/// Texts shorter than this are not worth a place on the disk.
const LONG: usize = 2048;

/// Where a text lies that is better to go on from than the present one.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Stored {
    /// A parked copy.
    Copy(usize),
    /// A chat on the disk, and how many of its tokens are wanted.
    Disk(usize, usize),
}

/// Before `prompt` is read: whether to park a copy of the present text, and
/// what to go on from instead of it.  A parked copy stays where it is, so only
/// what no copy gives back can be lost.  `disk`: the best kept chat and what it
/// gives.  `left`: what the model can cut a text to (`Model::left`).
fn choose(present: Known, parked: &[Known], disk: Option<(usize, usize)>, prompt: Known, left: &dyn Fn(Option<usize>, usize) -> usize) -> (bool, Option<Stored>) {
    let same = |a: Known, b: Known| shared(a.0, a.1, b.0, b.1);
    // the last token of a prompt is always read again
    let gives = |copy, text| left(copy, same(text, prompt).min(prompt.0.len().saturating_sub(1)));
    let stays = gives(None, present);
    // the newest of equals
    let best = parked.iter().enumerate().map(|(i, &p)| (i, gives(Some(i), p))).max_by_key(|b| b.1);
    let memory = best.map_or(stays, |b| b.1.max(stays));
    let resume = match disk.filter(|d| d.1 >= memory + WORTH) {
        Some((i, n)) => Some(Stored::Disk(i, n)),
        None => best.filter(|b| b.1 >= stays + WORTH).map(|b| Stored::Copy(b.0)),
    };
    let kept = if resume.is_some() { 0 } else { stays };
    let safe = parked.iter().enumerate().map(|(i, &p)| left(Some(i), same(present, p))).fold(kept, usize::max);
    (present.0.len() - safe >= WORTH, resume)
}

/// Place and key of every picture in the text of `model`.
fn pictures_in(model: &dyn Model) -> Vec<(usize, u128)> {
    model.album().map_or(Vec::new(), |a| a.keys().collect())
}

/// `choose` for the texts that `model` holds and those on the disk.
fn ask(model: &dyn Model, shelf: Option<&Shelf>, prompt: Known) -> (bool, Option<Stored>) {
    let (seen, parked) = (pictures_in(model), model.parked());
    let parked: Vec<Known> = parked.iter().map(|p| (p.0, &p.1[..])).collect();
    // the last token of a prompt is always read again; no kept text has pictures
    let same = |text: &[u32]| shared(text, &[], prompt.0, prompt.1).min(prompt.0.len().saturating_sub(1));
    let disk = shelf.and_then(|s| s.kept.best(same));
    choose((model.text(), &seen), &parked, disk, prompt, &|copy, n| model.left(copy, n))
}

pub struct Decoder {
    pub model: Box<dyn Model>,
    /// Turns pictures into what the model reads, if there is a file for that.
    eyes: Option<Eyes>,
    pub mem: Memory,
    /// Weighs the drafter, `mem` and what the model said before.
    pub chooser: Chooser,
    pub price: Price,
    /// Most guesses per pass; 0 decodes plainly.
    pub guesses: usize,
    /// Tokens that end an answer.
    stop: Vec<u32>,
    /// The chats on the disk, if any are to be kept.
    shelf: Option<Shelf>,
    /// Where the chooser's weights for this model are kept.
    notes: Option<PathBuf>,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Stats {
    pub prompt: usize,
    pub reused: usize,
    pub new: usize,
    pub passes: usize,
    pub prompt_s: f64,
    pub decode_s: f64,
    /// Of `decode_s`: the exact passes.
    pub exact_s: f64,
    /// Of `decode_s`: the drafter and the guess tree.  The rest is sampling
    /// and bookkeeping.
    pub guess_s: f64,
    /// Rows of the passes that came true: the tokens they gave, with those
    /// after the end of an answer.
    pub came: usize,
    /// What the price model expected `came` to be.
    pub want_tokens: f64,
    /// What the price model expected `exact_s` to be.
    pub want_pass_s: f64,
    /// Answers this is the sum of.
    answers: usize,
    /// Stopped by the token or context limit, not by the model.
    pub cut: bool,
}

impl Stats {
    /// Tokens the decode loop made: the first one comes out of the prompt pass.
    fn made(&self) -> f64 {
        self.new.saturating_sub(self.answers) as f64
    }

    /// Several answers together.
    pub fn add(&mut self, o: &Stats) {
        self.prompt += o.prompt;
        self.reused += o.reused;
        self.new += o.new;
        self.passes += o.passes;
        self.prompt_s += o.prompt_s;
        self.decode_s += o.decode_s;
        self.exact_s += o.exact_s;
        self.guess_s += o.guess_s;
        self.came += o.came;
        self.want_tokens += o.want_tokens;
        self.want_pass_s += o.want_pass_s;
        self.answers += o.answers;
        self.cut |= o.cut;
    }

    pub fn speed(&self) -> f64 {
        self.made() / self.decode_s.max(1e-9)
    }

    pub fn per_pass(&self) -> f64 {
        self.made() / self.passes.max(1) as f64
    }

    /// Of `decode_s`: neither an exact pass nor guessing.
    pub fn rest_s(&self) -> f64 {
        self.decode_s - self.exact_s - self.guess_s
    }
}

impl Decoder {
    /// Measures what passes cost on this machine, so load nothing else meanwhile.
    pub fn new(model: Box<dyn Model>, eyes: Option<Eyes>, stop: Vec<u32>) -> io::Result<Decoder> {
        let price = Price::new(vec![(1, 1.0)], 0.0, model.facts().batch);
        let mut d = Decoder { model, eyes, mem: Memory::default(), chooser: Chooser::default(), price, guesses: MAX_ROWS - 1, stop, shelf: None, notes: None };
        d.tune()?;
        d.model.warm()?;
        Ok(d)
    }

    fn tune(&mut self) -> io::Result<()> {
        let mut cost = Vec::new();
        for rows in [1usize, 4, 8, 16, 17, 24, 32, 33, 48, 49, 64] {
            cost.push((rows, self.pass_ms(rows)?));
        }
        let facts = self.model.facts();
        let mut draft = 0.0;
        if facts.drafts {
            // a drafter may need some text to start from
            self.model.feed(&[300, 397], Sampling::default())?;
            draft = median_ms(0, 7, || self.model.draft(1, Sampling::default()).map(|_| ()))?;
            self.model.truncate(0)?;
        }
        self.price = Price::new(cost, draft, facts.batch);
        self.model.priced(self.price.dearer());
        Ok(())
    }

    /// Median time in ms of a pass of `rows` rows after the present text.
    pub fn pass_ms(&mut self, rows: usize) -> io::Result<f64> {
        // different ones: a mixture model then needs many of its experts
        let toks: Vec<u32> = (0..rows as u32).map(|i| 300 + i * 97).collect();
        let parents = chain(rows);
        median_ms(2, 7, || self.model.forward(&toks, &parents, Sampling::default()).map(|_| ()))
    }

    /// Guesses for what follows `text`, whose last token the model has not
    /// seen yet: as many as are worth it, at most `most`.  Also what the
    /// drafter of the model said, if there is one.
    fn guess(&mut self, text: &[u32], most: usize, sm: Sampling) -> io::Result<(Tree, Option<Draft>)> {
        if most == 0 {
            return Ok(Default::default());
        }
        let draft: Option<Draft> = self.model.draft(*text.last().expect("not empty"), sm)?;
        let mut tree = if self.chooser.ready(sm) {
            grow(&[&self.chooser.seen(draft.as_ref(), &self.mem, text.len(), sm)], text, most)
        } else {
            let first = draft.as_ref().map(|d| d as &dyn Guesser);
            let guessers: Vec<&dyn Guesser> = first.into_iter().chain([&self.mem as &dyn Guesser]).collect();
            grow(&guessers, text, most)
        };
        tree.truncate(self.price.worth(&tree.p));
        Ok((tree, draft))
    }

    /// Takes up what the chooser learned about this model in earlier runs, and
    /// from now on writes down in `file` what it learns.  Returns whether
    /// there was something to take up.
    pub fn note_in(&mut self, file: PathBuf) -> bool {
        // bytes that are no weights are as good as none: they are learned anew
        let known = std::fs::read(&file).is_ok_and(|bytes| self.chooser.resume(&bytes));
        self.notes = Some(file);
        known
    }

    /// Works out better weights for the chooser, if there is enough new to
    /// learn from.
    fn ponder(&mut self) {
        if self.chooser.fit() {
            self.note();
        }
    }

    /// Writes down what the chooser knows, if there is a place for it.
    pub fn note(&self) {
        let Some(file) = &self.notes else { return };
        let new = file.with_extension(format!("{}.new", std::process::id()));
        let wrote = file.parent().map_or(Ok(()), std::fs::create_dir_all).and_then(|()| std::fs::write(&new, self.chooser.saved())).and_then(|()| std::fs::rename(&new, file));
        if let Err(e) = wrote {
            crate::log(&format!("what was learned about guessing could not be written to {}: {e}", file.display()));
        }
    }

    /// From now on long chats are kept in `root`, in `most` bytes together, and
    /// those already there are taken up.  `files`: what the model was loaded
    /// from.  Returns how many chats there are and their bytes.
    pub fn keep_in(&mut self, root: &Path, files: &[&Path], most: u64) -> io::Result<(usize, u64)> {
        let shelf = Shelf::open(self.model.gpu(), root, files, self.model.facts().ctx, most)?;
        let there = (shelf.kept.chats.len(), shelf.kept.chats.iter().map(|c| c.bytes).sum());
        self.shelf = Some(shelf);
        Ok(there)
    }

    /// Long chats are kept on the disk.
    pub fn keeps(&self) -> bool {
        self.shelf.is_some()
    }

    /// Writes what the disk does not have yet of the present text, if it is
    /// long enough.  `stop` is asked between the writes; what was written by
    /// then need not be written again.
    pub fn keep(&mut self, stop: &mut dyn FnMut() -> bool) -> io::Result<Saved> {
        match &mut self.shelf {
            Some(shelf) if self.model.text().len() >= LONG => self.model.keep(shelf, stop),
            _ => Ok(Saved::Unfit),
        }
    }

    /// The text becomes the first `n` tokens of kept chat `i`, or as many as it
    /// has left of them.  False if the chat is broken: then it is deleted, and
    /// no text is there.
    fn recall(&mut self, i: usize, n: usize) -> io::Result<bool> {
        let Some(shelf) = &mut self.shelf else { return Ok(false) };
        let read = self.model.recall(shelf, i, n);
        if let Err(e) = &read {
            crate::log(&format!("a kept chat could not be read, so its text is read anew: {e}"));
            self.model.truncate(0)?;
        }
        let noted = if read.is_ok() { shelf.kept.touch(i).map(|_| ()) } else { shelf.kept.forget(i) };
        if let Err(e) = noted {
            crate::log(&format!("the folder of a kept chat could not be changed: {e}"));
        }
        Ok(read.is_ok())
    }

    /// How much of the start of `text` is in the present text or in a parked
    /// one: the memory has learned those.
    fn learned(&self, text: &[u32]) -> usize {
        let same = |known: &[u32]| known.iter().zip(text).take_while(|(a, b)| a == b).count();
        self.model.parked().iter().map(|p| same(p.0)).fold(same(self.model.text()), usize::max)
    }

    /// Where the prompt goes on differently from texts that are there or on the
    /// disk, if they share enough with it.
    fn partings(&self, prompt: Known) -> Vec<usize> {
        let (seen, parked) = (pictures_in(&*self.model), self.model.parked());
        let parked = parked.iter().map(|p| (p.0, &p.1[..]));
        // no kept text has pictures
        let kept = self.shelf.iter().flat_map(|s| s.kept.texts()).map(|t| (t, &[][..]));
        let texts = [(self.model.text(), &seen[..])].into_iter().chain(parked).chain(kept);
        texts.map(|t| (shared(t.0, t.1, prompt.0, prompt.1), t.0.len())).filter(|&(n, len)| (WORTH..len).contains(&n)).map(|p| p.0).collect()
    }

    /// Brings the model to the end of the prompt.  Returns how many tokens it
    /// knew already, and what it says after the last one, or with `all` after
    /// each of the others.  When `go_on` ended it early, the text of the model
    /// ends before the prompt does, and nothing is said about the rest.  `go_on` hears how many tokens of the
    /// prompt are known by then, or None while that is not settled.
    pub fn read(&mut self, prompt: &Prompt, sm: Sampling, all: bool, go_on: &dyn Fn(Option<usize>) -> bool) -> io::Result<(usize, Vec<u32>)> {
        let wanted: Vec<_> = prompt.pictures.iter().map(|(at, p)| (*at, p.key)).collect();
        let to = (&prompt.tokens[..], &wanted[..]);
        let partings = self.partings(to);
        // another text may be kept for this one, and this one aside for later
        let (park, mut from) = ask(&*self.model, self.shelf.as_ref(), to);
        // either takes a while
        if (park || matches!(from, Some(Stored::Disk(..)))) && !go_on(None) {
            return Ok((0, Vec::new()));
        }
        if park {
            // without a copy the text is read again later, the answer is the
            // same, so a failure is not told
            let _ = self.model.park(if let Some(Stored::Copy(i)) = from { Some(i) } else { None });
            // the copies have moved
            from = ask(&*self.model, self.shelf.as_ref(), to).1;
        }
        if let Some(Stored::Disk(i, n)) = from {
            // a broken one is not a reason to try the next: that would delete
            // them all if it was not their fault
            from = if self.recall(i, n)? { None } else { ask(&*self.model, None, to).1 };
        }
        if let Some(Stored::Copy(i)) = from {
            self.model.resume(i)?;
        }
        // keep whatever is already in the cache
        let seen = pictures_in(&*self.model);
        let same = shared(self.model.text(), &seen, &prompt.tokens, &wanted).min(prompt.tokens.len() - 1);
        self.model.truncate(same)?;
        // a model may have to go back further than asked
        let same = self.model.text().len();
        for (at, p) in prompt.pictures.iter().filter(|p| p.0 >= same) {
            // a picture can take seconds
            if !go_on(Some(same)) {
                return Ok((same, Vec::new()));
            }
            let eyes = self.eyes.as_mut().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "this model cannot see pictures"))?;
            let view = eyes.see(self.model.gpu(), p)?;
            self.model.see(*at, Arc::new(view))?;
        }
        // where one chat left the others the next one will too: end a pass
        // there, so that a model which cannot go back anywhere can go back to it
        let last = partings.iter().copied().max().filter(|&n| n >= same + WORTH && n < prompt.tokens.len());
        self.model.hold(partings);
        let mut next = Vec::new();
        for (from, to) in last.map(|n| (same, n)).into_iter().chain([(last.unwrap_or(same), prompt.tokens.len())]) {
            let says = self.model.feed_while(&prompt.tokens[from..to], sm, all, &|known| go_on(Some(known)))?;
            if !all {
                next.clear();
            }
            next.extend(says);
            if self.model.text().len() < to {
                break; // nobody waits any more
            }
        }
        Ok((same, next))
    }

    /// `generate` for a measurement, with at most `guesses` per pass: it knows
    /// nothing of the answers before it, and leaves nothing to those after it
    /// but the text of the model.
    pub fn apart(&mut self, prompt: &Prompt, guesses: usize, max_new: usize, sm: Sampling, emit: impl FnMut(u32, &Stats) -> bool) -> io::Result<Stats> {
        let (most, price, known) = (self.guesses, self.price.clone(), self.chooser.saved());
        // `generate` teaches the memory only what the model has yet to read
        let read = self.learned(&prompt.tokens);
        self.mem = Memory::default();
        self.mem.learn(&prompt.tokens[..read], 0);
        self.chooser.resume(&known);
        self.guesses = guesses;
        let st = self.generate(prompt, max_new, sm, &|_| true, emit);
        (self.guesses, self.price) = (most, price);
        self.chooser.resume(&known);
        st
    }

    /// Generate up to `max_new` tokens.  `emit` sees every token except the
    /// stop token, with the numbers so far, and returns false to end early.
    /// `go_on` is asked while the prompt is read, which can take long; see `read`.
    pub fn generate(&mut self, prompt: &Prompt, max_new: usize, sm: Sampling, go_on: &dyn Fn(Option<usize>) -> bool, mut emit: impl FnMut(u32, &Stats) -> bool) -> io::Result<Stats> {
        let Facts { ctx, fetches, .. } = self.model.facts();
        let bad = |m: String| Err(io::Error::new(io::ErrorKind::InvalidInput, m));
        let mut text = prompt.tokens.clone();
        if text.is_empty() {
            return bad("the prompt is empty".into());
        }
        if text.len() >= ctx {
            return bad(format!("the prompt has {} tokens, the context holds {ctx}", text.len()));
        }
        let mut st = Stats { prompt: text.len(), answers: 1, ..Default::default() };
        if max_new == 0 {
            st.cut = true;
            return Ok(st);
        }
        let t0 = Instant::now();
        // the model may have to read some of that again
        let learned = self.learned(&text);
        let (same, next) = self.read(prompt, sm, false, go_on)?;
        st.reused = same;
        // given up before anything was cut, another text may still be there
        let read = if next.is_empty() { self.learned(&text) } else { text.len() };
        self.mem.learn(&text[..read], learned.min(read));
        // even then another text may hold the whole prompt
        let Some(&first) = next.last() else {
            return Ok(st); // nobody waits for the answer any more
        };
        // numbers that got out of hand: an error with a name, never a token
        let lost = |n: usize| Err(io::Error::other(format!("the model named no token after {n} tokens")));
        if first == NOBODY {
            return lost(text.len());
        }
        self.chooser.start();
        let mut fresh = vec![first];
        st.prompt_s = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        // the rows of the last pass that came true; each but the first holds
        // one of `fresh`
        let mut came: (Vec<u32>, Vec<usize>) = Default::default();
        loop {
            let (mut told, mut over) = (0, false);
            for &t in &fresh {
                st.new += 1;
                text.push(t);
                self.mem.learn(&text, text.len() - 1);
                over = self.stop.contains(&t);
                if over {
                    break;
                }
                told += 1;
                let more = emit(t, &st);
                st.cut = st.new >= max_new || text.len() >= ctx;
                over = st.cut || !more;
                if over {
                    break;
                }
            }
            // what came true after the end is not part of the chat, which may
            // go on differently: a model that cannot go back a few tokens would
            // then read the whole answer again
            let (toks, mut keep) = std::mem::take(&mut came);
            keep.truncate(1 + told);
            if !keep.is_empty() {
                self.model.commit(&toks, &keep);
            }
            if over {
                break;
            }
            let room = (ctx - text.len()).min(max_new - st.new);
            let t = Instant::now();
            let (tree, draft) = self.guess(&text, self.guesses.min(room), sm)?;
            st.guess_s += t.elapsed().as_secs_f64();
            // row 0 is the token the model has not seen yet, the guesses follow
            let row = |guess: usize| if guess == ROOT { 0 } else { guess + 1 };
            let (mut toks, mut parents) = (vec![text[text.len() - 1]], vec![ROOT]);
            toks.extend(tree.nodes.iter().map(|g| g.1));
            parents.extend(tree.nodes.iter().map(|g| row(g.0)));
            // before the price learns from this very pass
            st.want_tokens += 1.0 + tree.p.iter().map(|&p| p as f64).sum::<f64>();
            st.want_pass_s += (self.price.ms(toks.len()) - self.price.draft_ms()) / 1e3;
            let t = Instant::now();
            let mut next = self.model.forward(&toks, &parents, sm)?;
            let took = t.elapsed().as_secs_f64();
            if fetches {
                self.price.seen(toks.len(), took * 1e3);
            }
            st.passes += 1;
            if next[0] == NOBODY && toks.len() > 1 {
                // a guess may have spoiled it: once more without them
                toks.truncate(1);
                parents.truncate(1);
                next = self.model.forward(&toks, &parents, sm)?;
                st.passes += 1;
            }
            st.exact_s += t.elapsed().as_secs_f64();
            st.decode_s = t1.elapsed().as_secs_f64();
            if next[0] == NOBODY {
                return lost(text.len());
            }
            let mut right = tree.follow(|g| next.get(row(g)).copied());
            // a guess whose row says nothing is right all the same, but it is
            // read again as the first row of the next pass
            let heard = right.iter().take_while(|&&g| next.get(row(g)).is_some_and(|&n| n != NOBODY)).count();
            right.truncate(heard);
            let keep: Vec<usize> = [0].into_iter().chain(right.iter().map(|&g| row(g))).collect();
            st.came += keep.len();
            // what the model said after each row that came true
            fresh = keep.iter().map(|&r| next[r]).collect();
            if self.guesses > 0 {
                let t = Instant::now();
                self.chooser.learn(draft.as_ref(), &self.mem, &text, &fresh, sm);
                let model = &self.model;
                self.chooser.heard(&text, &toks, &parents, |row| model.list(row), sm);
                st.guess_s += t.elapsed().as_secs_f64();
            }
            came = (toks, keep);
        }
        st.decode_s = t1.elapsed().as_secs_f64();
        self.ponder();
        Ok(st)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::Mutex;

    use super::*;
    use crate::gpu::{Cmd, Gpu};
    use crate::rows::Said;

    use crate::vision::{Album, View};

    #[test]
    fn a_text_is_known_up_to_the_first_other_word_or_picture() {
        // 9 holds the place of pictures
        let text = [1, 2, 9, 9, 9, 3, 9, 9, 4];
        let pics = [(2, 70), (6, 80)];
        let known = |b: &[u32], wanted: &[(usize, u128)]| shared(&text, &pics, b, wanted);
        assert_eq!(known(&text, &pics), 9);
        assert_eq!(known(&[&text[..], &[5, 5]].concat(), &pics), 9);
        assert_eq!(known(&[1, 2, 9, 9, 9, 3, 5], &pics[..1]), 6);
        // the same tokens, but other pictures
        assert_eq!(known(&text, &[(2, 70), (6, 81)]), 6);
        assert_eq!(known(&text, &[(2, 71), (6, 80)]), 2);
        assert_eq!(known(&text, &[(6, 80)]), 2);
        assert_eq!(known(&text, &[]), 2);
        assert_eq!(shared(&text, &[], &text, &pics), 2);
        // one that comes later does not matter
        assert_eq!(known(&[1, 7], &[]), 1);
        // a picture cut in the middle goes on where it was cut
        assert_eq!(shared(&text[..4], &pics[..1], &text, &pics), 4);
    }

    /// `choose` with nothing on the disk.
    fn choose(present: Known, parked: &[Known], prompt: Known, left: &dyn Fn(Option<usize>, usize) -> usize) -> (bool, Option<usize>) {
        let (park, from) = super::choose(present, parked, None, prompt, left);
        (park, from.map(|f| if let Stored::Copy(i) = f { i } else { panic!("nothing is on the disk") }))
    }

    /// A kept chat has to save a good deal more reading than any text in memory.
    #[test]
    fn a_kept_chat_is_taken_if_it_saves_enough() {
        let (long, other) = (vec![1; 9000], vec![2; 9000]);
        let on = |present: &[u32], parked: &[&[u32]], disk: usize| {
            let parked: Vec<Known> = parked.iter().map(|p| (*p, &[][..])).collect();
            super::choose((present, &[]), &parked, Some((4, disk)), (&long, &[]), &|_, n| n)
        };
        let disk = |n| Some(Stored::Disk(4, n));
        assert_eq!(on(&[], &[], 1024), (false, disk(1024)));
        assert_eq!(on(&[], &[], 1023), (false, None));
        // 5000 tokens are in the present text, which is a start of the kept one
        assert_eq!(on(&long[..5000], &[], 6023), (false, None));
        assert_eq!(on(&long[..5000], &[], 6024), (true, disk(6024)));
        // the same with a parked copy
        assert_eq!(on(&other, &[&long[..5000]], 6023), (true, Some(Stored::Copy(0))));
        assert_eq!(on(&other, &[&long[..5000]], 6024), (true, disk(6024)));
        assert_eq!(on(&other[..100], &[&long[..5000]], 6024), (false, disk(6024)));
    }

    #[test]
    fn a_long_text_is_parked_before_it_is_lost_and_found_again() {
        // `n` tokens of chat `id` after a start that all of them have
        let text = |start: usize, id: u32, n: usize| [vec![7; start], vec![id; n]].concat();
        let on = |present: &[u32], parked: &[&[u32]], prompt: &[u32]| {
            let parked: Vec<Known> = parked.iter().map(|p| (*p, &[][..])).collect();
            choose((present, &[]), &parked, (prompt, &[]), &|_, n| n)
        };
        let (long, longer, other) = (text(2000, 1, 50_000), text(2000, 1, 51_500), text(0, 2, 300));
        // the chat goes on, or starts for the first time
        assert_eq!(on(&long, &[], &longer), (false, None));
        assert_eq!(on(&[], &[], &long), (false, None));
        // a question in between, and back
        assert_eq!(on(&long, &[], &other), (true, None));
        assert_eq!(on(&other, &[&long], &longer), (false, Some(0)));
        // a sub-agent with the same start goes on from there
        let agent = text(2000, 3, 5000);
        assert_eq!(on(&long, &[], &agent), (true, None));
        assert_eq!(on(&agent, &[&long], &longer), (true, Some(0)));
        // one that starts from a parked text it shares only the start with
        assert_eq!(on(&other, &[&long], &agent), (false, Some(0)));
        // the present text is a little longer than its copy: not again
        assert_eq!(on(&text(2000, 1, 51_023), &[&long], &other), (false, None));
        assert_eq!(on(&text(2000, 1, 51_024), &[&long], &other), (true, None));
        // going back a little or a lot in the same chat
        // (the last token of a prompt is always read again)
        assert_eq!(on(&long, &[], &long[..50_978]), (false, None));
        assert_eq!(on(&long, &[], &long[..50_977]), (true, None));
        // the present one is nearly as good, the longest parked one wins, and
        // the newest of equals
        assert_eq!(on(&longer[..52_477], &[&longer], &longer), (false, None));
        // the copy gives all but the last token of the prompt
        assert_eq!(on(&longer[..52_475], &[&longer], &longer), (false, Some(0)));
        assert_eq!(on(&longer[..52_476], &[&longer], &longer), (false, None));
        assert_eq!(on(&other, &[&long, &longer, &agent], &longer), (false, Some(1)));
        assert_eq!(on(&other, &[&long, &long], &longer), (false, Some(1)));
        // short texts are never worth it
        assert_eq!(on(&text(0, 1, 1023), &[], &other), (false, None));
        assert_eq!(on(&text(0, 1, 1024), &[], &other), (true, None));
        // the same tokens with another picture are another text
        let (seen, new) = ([(10, 70u128)], [(10, 71u128)]);
        let any = |_: Option<usize>, n: usize| n;
        assert_eq!(choose((&other, &[]), &[(&long, &seen)], (&longer, &new), &any), (false, None));
        assert_eq!(choose((&other, &[]), &[(&long, &seen)], (&longer, &seen), &any), (false, Some(0)));
        assert_eq!(choose((&long, &seen), &[(&long, &new)], (&other, &[]), &any), (true, None));
    }

    /// A sub-agent took 5,190 tokens of a long chat and went on by itself.
    #[test]
    fn a_copy_holds_only_what_the_model_can_cut_it_back_to() {
        let long = [vec![7; 2000], vec![1; 21_000]].concat();
        let agent = [&long[..5190], &[9; 1010]].concat();
        let longer = [&long[..], &[1; 100]].concat();
        let on = |left: &dyn Fn(Option<usize>, usize) -> usize| choose((&agent, &[]), &[(&long, &[])], (&longer, &[]), left);
        assert_eq!(on(&|_, n| n), (false, Some(0)), "cut anywhere");
        assert_eq!(on(&|_, n| n / 8192 * 8192), (true, Some(0)), "cut to snapshots");
        // one shares more and gives nothing back, the other what it shares
        let prompt = vec![1; 12_000];
        let a = [&prompt[..9000], &[2; 500]].concat();
        let b = [&prompt[..3000], &[3; 500]].concat();
        let got = choose((&[5; 100], &[]), &[(&a, &[]), (&b, &[])], (&prompt, &[]), &|copy, n| if copy == Some(0) { 0 } else { n });
        assert_eq!(got, (false, Some(1)));
    }

    #[derive(Debug, PartialEq, Clone)]
    enum Call {
        Park(Option<usize>),
        Truncate(usize),
        Resume(usize),
        Recall(usize),
        Feed(usize),
    }

    /// What the trait says about texts and their copies, with nothing behind it.
    struct Fake {
        /// a text is cut below its end at multiples of this only
        step: usize,
        text: Vec<u32>,
        album: Album,
        copies: Vec<(Vec<u32>, Album)>,
        /// every call, and every text a copy was made of
        calls: Arc<Mutex<Vec<Call>>>,
        made: Arc<Mutex<HashSet<Vec<u32>>>>,
        full: bool,
        ctx: usize,
        /// drafts trees of right and wrong guesses, drawn from this
        dice: Option<u64>,
        /// the rows of the last pass
        rows: Vec<(u32, usize)>,
        said: Vec<[Said; 2]>,
        /// a pass takes 5 ms and a draft 2
        slow: bool,
        /// some rows of its passes come to nothing, drawn from this; row 0 too,
        /// but never when it is alone
        ill: Option<u64>,
        /// no row comes to anything from this length of the text on
        lost: usize,
        /// for the disk only
        gpu: Option<Gpu>,
        /// taking up a kept chat fails
        broken: bool,
        held: Arc<Mutex<Vec<usize>>>,
    }

    /// What the fake model says after a text: it often repeats itself.
    fn says(text: impl DoubleEndedIterator<Item = u32>) -> u32 {
        let h = text.rev().take(2).fold(7u32, |h, t| (h ^ t).wrapping_mul(0x9E37_79B1).rotate_left(9));
        (h >> 7) % 23
    }

    fn roll(state: &mut u64, n: usize) -> usize {
        *state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (*state >> 33) as usize % n
    }

    impl Default for Fake {
        fn default() -> Fake {
            Fake { step: 64, text: Vec::new(), album: Album::default(), copies: Vec::new(), calls: Default::default(), made: Default::default(), full: false, ctx: 100_000, dice: None, rows: Vec::new(), said: Vec::new(), slow: false, ill: None, lost: usize::MAX, gpu: None, broken: false, held: Default::default() }
        }
    }

    /// What a cut to `n` leaves of `len` tokens: further back than asked, as a
    /// model with a state goes, unless the cut is at the end.
    fn cut(step: usize, len: usize, n: usize) -> usize {
        if n >= len { len } else { n / step * step }
    }

    fn album(keys: &[(usize, u128)]) -> Album {
        let mut a = Album::default();
        for &(at, key) in keys {
            a.put(at, Arc::new(View { key, rows: 1, cols: 1, vectors: Vec::new() }));
        }
        a
    }

    impl Fake {
        fn note(&self, c: Call) {
            self.calls.lock().expect("calls").push(c);
        }
    }

    impl Model for Fake {
        fn facts(&self) -> Facts {
            Facts { ctx: self.ctx, weight_bytes: 0, batch: 1, drafts: self.dice.is_some(), rewinds: false, fetches: true }
        }
        fn gpu(&self) -> &Gpu {
            self.gpu.as_ref().expect("a GPU")
        }
        fn text(&self) -> &[u32] {
            &self.text
        }
        fn forward(&mut self, tokens: &[u32], parents: &[usize], _: Sampling) -> io::Result<Vec<u32>> {
            assert!((1..=MAX_ROWS).contains(&tokens.len()) && self.text.len() + tokens.len() <= self.ctx, "a pass that does not fit");
            self.rows = tokens.iter().copied().zip(parents.iter().copied()).collect();
            if self.slow {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            let next = |i: usize| {
                let mut path = vec![i];
                while self.rows[path[path.len() - 1]].1 != ROOT {
                    path.push(self.rows[path[path.len() - 1]].1);
                }
                let last = self.text[self.text.len().saturating_sub(2)..].iter().copied();
                says(last.chain(path.into_iter().rev().map(|i| self.rows[i].0)).collect::<Vec<_>>().into_iter())
            };
            let mut next: Vec<u32> = (0..tokens.len()).map(next).collect();
            if let Some(dice) = self.ill.as_mut().filter(|_| tokens.len() > 1) {
                next.iter_mut().for_each(|n| if roll(dice, 6) == 0 { *n = NOBODY });
            }
            if self.text.len() >= self.lost {
                next.fill(NOBODY);
            }
            // the right one and its neighbour, which is as wrong as the drafter's
            let two = |&t: &u32| [Said { token: t, logit: 2.0 }, Said { token: t.saturating_add(1), logit: 1.0 }];
            self.said = next.iter().map(two).collect();
            Ok(next)
        }
        fn list(&self, row: usize) -> &[Said] {
            &self.said[row]
        }
        fn commit(&mut self, tokens: &[u32], rows: &[usize]) {
            for (i, &r) in rows.iter().enumerate() {
                assert_eq!(self.rows[r], (tokens[r], if i == 0 { ROOT } else { rows[i - 1] }), "a chain of the last pass");
                self.text.push(tokens[r]);
            }
        }
        fn draft(&mut self, pending: u32, _: Sampling) -> io::Result<Option<Draft>> {
            let Some(dice) = &mut self.dice else { return Ok(None) };
            if self.slow {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            let mut text = [&self.text[self.text.len().saturating_sub(2)..], &[pending]].concat();
            let (mut tree, mut at) = (Tree::default(), ROOT);
            for i in 0..roll(dice, 12) {
                let right = says(text.iter().copied());
                tree.nodes.push((at, right + 1));
                tree.nodes.push((at, right));
                at = tree.nodes.len() - 1;
                tree.p.extend([0.9f32.powi(i as i32 + 1); 2]);
                text.push(right);
            }
            Ok(Some(Draft::Tree(tree)))
        }
        fn stamped(&self, _: usize, _: &mut Vec<&'static str>) -> io::Result<Cmd> {
            unimplemented!()
        }
        fn album(&self) -> Option<&Album> {
            Some(&self.album)
        }
        fn truncate(&mut self, n: usize) -> io::Result<()> {
            self.note(Call::Truncate(n));
            self.text.truncate(cut(self.step, self.text.len(), n));
            self.album.truncate(self.text.len());
            Ok(())
        }
        fn feed_while(&mut self, tokens: &[u32], _: Sampling, all: bool, go_on: &dyn Fn(usize) -> bool) -> io::Result<Vec<u32>> {
            // all pieces before one that is asked about are full
            let fed = tokens.chunks(MAX_ROWS).enumerate().take_while(|(i, _)| go_on(self.text.len() + i * MAX_ROWS)).map(|c| c.1.len()).sum();
            self.note(Call::Feed(fed));
            let from = self.text.len();
            self.text.extend(&tokens[..fed]);
            let first = if all { from } else if fed == tokens.len() { self.text.len() - 1 } else { self.text.len() };
            Ok((first..self.text.len()).map(|i| if self.lost == 0 { NOBODY } else { says(self.text[i.saturating_sub(1)..=i].iter().copied()) }).collect())
        }
        fn hold(&mut self, places: Vec<usize>) {
            *self.held.lock().expect("held") = places;
        }
        fn park(&mut self, keep: Option<usize>) -> io::Result<()> {
            self.note(Call::Park(keep));
            if self.full {
                return Err(io::Error::other("no memory"));
            }
            if let Some(i) = keep {
                let c = self.copies.remove(i);
                self.copies.push(c);
            }
            // the wanted one, now the newest, is neither replaced nor dropped
            let mut old = self.copies.len() - keep.map_or(0, |_| 1);
            for i in (0..old).rev() {
                if self.text.starts_with(&self.copies[i].0) && self.album.keys().take_while(|k| k.0 < self.copies[i].0.len()).eq(self.copies[i].1.keys()) {
                    self.copies.remove(i);
                    old -= 1;
                }
            }
            while self.copies.len() >= 3 && old > 0 {
                self.copies.remove(0);
                old -= 1;
            }
            if self.copies.len() < 3 {
                self.made.lock().expect("made").insert(self.text.clone());
                self.copies.push((self.text.clone(), album(&self.album.keys().collect::<Vec<_>>())));
            }
            Ok(())
        }
        fn parked(&self) -> Vec<(&[u32], Vec<(usize, u128)>)> {
            self.copies.iter().map(|c| (&c.0[..], c.1.keys().collect())).collect()
        }
        fn left(&self, copy: Option<usize>, n: usize) -> usize {
            cut(self.step, copy.map_or(self.text.len(), |i| self.copies[i].0.len()), n)
        }
        fn resume(&mut self, i: usize) -> io::Result<()> {
            self.note(Call::Resume(i));
            let c = self.copies.remove(i);
            self.text = c.0.clone();
            self.album = album(&c.1.keys().collect::<Vec<_>>());
            self.copies.push(c);
            Ok(())
        }
        fn keep(&mut self, shelf: &mut Shelf, stop: &mut dyn FnMut() -> bool) -> io::Result<Saved> {
            shelf.save(self.gpu(), &self.text, &[], &[], stop)
        }
        fn recall(&mut self, shelf: &Shelf, i: usize, n: usize) -> io::Result<()> {
            self.note(Call::Recall(n));
            // half a text, as after a pass that failed
            self.text = shelf.kept.chats[i].head.text[..if self.broken { n / 2 } else { n }].to_vec();
            self.album = Album::default();
            if self.broken { Err(io::Error::other("broken")) } else { Ok(()) }
        }
    }

    fn decoder(fake: Fake) -> Decoder {
        Decoder { model: Box::new(fake), eyes: None, mem: Memory::default(), chooser: Chooser::default(), price: Price::new(vec![(1, 1.0)], 0.0, 1), guesses: 0, stop: Vec::new(), shelf: None, notes: None }
    }

    /// The time of the passes and of guessing is measured apart, and what was
    /// expected of each pass is summed beside what it gave.
    #[test]
    fn a_cycle_is_split_and_compared_with_the_price() {
        let ask = |dice: Option<u64>, guesses: usize, new: usize| {
            let mut d = decoder(Fake { slow: true, dice, ..Default::default() });
            d.price = Price::new(vec![(1, 1.0), (64, 1.0)], 0.0, 1);
            d.guesses = guesses;
            d.generate(&vec![1, 2, 3].into(), new, Sampling::default(), &|_| true, |_, _| true).expect("an answer")
        };
        // one pass of one row: 1 ms, before the price learns from the pass
        let one = ask(None, 0, 2);
        assert!((one.want_pass_s - 0.001).abs() < 1e-9 && one.want_tokens == 1.0, "{one:?}");
        let plain = ask(None, 0, 40);
        let n = plain.passes as f64;
        assert_eq!((plain.new, plain.passes, plain.came), (40, 39, 39));
        assert!(plain.exact_s >= 0.005 * n && plain.guess_s < 0.001 * n, "{plain:?}");
        // this model says it fetches, so the price learns that it is slow
        assert!(plain.want_tokens == n && plain.want_pass_s > 0.001 * n && plain.want_pass_s < plain.exact_s, "{plain:?}");

        let guessed = ask(Some(5), MAX_ROWS - 1, 40);
        let n = guessed.passes as f64;
        // the drafter is certain: more than one token a pass, expected and real
        assert!(guessed.passes < 39 && guessed.came > guessed.passes && guessed.want_tokens > n, "{guessed:?}");
        assert!(guessed.came + 1 >= guessed.new, "{guessed:?}");
        assert!(guessed.exact_s >= 0.005 * n && guessed.guess_s >= 0.002 * n, "{guessed:?}");
        assert!(guessed.rest_s() >= 0.0 && (guessed.exact_s + guessed.guess_s + guessed.rest_s() - guessed.decode_s).abs() < 1e-9, "{guessed:?}");

        let mut both = plain;
        both.add(&guessed);
        assert_eq!(both.came, plain.came + guessed.came);
        for part in [|s: &Stats| s.exact_s, |s: &Stats| s.guess_s, |s: &Stats| s.want_tokens, |s: &Stats| s.want_pass_s] {
            assert!((part(&both) - part(&plain) - part(&guessed)).abs() < 1e-9);
        }
    }

    /// The text is read as far as somebody waits, and answered as without
    /// guesses, whatever was asked, given up or cut off before.
    #[test]
    fn answers_are_the_same_whatever_came_before() {
        use std::cell::Cell;
        for (step, dice) in [(1, None), (64, Some(5)), (2048, Some(6)), (700, None)] {
            let fake = Fake { step, ctx: 4000, dice, ..Default::default() };
            let mut d = Decoder { model: Box::new(fake), eyes: None, mem: Memory::default(), chooser: Chooser::default(), price: Price::new(vec![(1, 1.0), (64, 2.0)], 0.0, 1), guesses: MAX_ROWS - 1, stop: vec![22], shelf: None, notes: None };
            let mut state = 77u64;
            let mut draw = |n: usize| roll(&mut state, n);
            let mut chats: Vec<Vec<u32>> = (0..4).map(|c| (0..1500 + c).map(|i| if i < 1200 { i % 19 } else { (i * c + 1) % 21 }).collect()).collect();
            let (mut given_up, mut full, mut limited, mut stopped, mut fewer) = (0, 0, 0, 0, 0);
            for turn in 0..1500 {
                let c = draw(4);
                match draw(6) {
                    0 => {
                        let cut = chats[c].len() - draw(chats[c].len());
                        chats[c].truncate(cut);
                    }
                    1 => chats[c] = chats[(c + 1) % 4].clone(),
                    2 => {
                        let n = draw(900);
                        chats[c].extend((0..n as u32).map(|i| (i * 7 + turn) % 21));
                    }
                    _ => {}
                }
                if chats[c].len() > 3500 {
                    chats[c].truncate(1000 + draw(2999));
                }
                if draw(20) == 0 {
                    let n = 3990 + draw(10);
                    chats[c].resize(n, 3);
                }
                let prompt = chats[c].clone();
                let max = if draw(3) == 0 { usize::MAX } else { 1 + draw(150) };
                // asked before every piece of the prompt, and by `emit`
                let patience = Cell::new(if draw(4) == 0 { draw(30) } else { usize::MAX });
                let go_on = || patience.replace(patience.get().saturating_sub(1)) > 0;
                let mut got = Vec::new();
                let st = d.generate(&prompt.clone().into(), max, Sampling::default(), &|_| go_on(), |t, st| {
                    got.push(t);
                    assert_eq!(st.new, got.len());
                    go_on()
                }).expect("an answer");
                if patience.get() == 0 {
                    given_up += 1;
                }
                let (mut want, mut ends) = (prompt.clone(), false);
                while want.len() < prompt.len() + got.len() {
                    want.push(says(want.iter().copied()));
                }
                assert!(want[prompt.len()..] == got, "step {step}, turn {turn}: another answer");
                if st.new > got.len() {
                    ends = says(want.iter().copied()) == 22;
                    assert!(ends && st.new == got.len() + 1 && !st.cut, "step {step}, turn {turn}: no stop token");
                    stopped += 1;
                } else if patience.get() > 0 {
                    assert!(st.cut && (got.len() == max || want.len() == 4000), "step {step}, turn {turn}: ended early");
                    if want.len() == 4000 { full += 1 } else { limited += 1 }
                }
                let there = d.model.text();
                // guesses that came true after the end are not part of the chat:
                // it may go on differently, and a model that cannot cut them off
                // would read the whole answer again
                if st.new > 0 {
                    assert!(there.len() <= want.len(), "step {step}, turn {turn}: {} tokens after the end", there.len() - want.len());
                }
                let n = there.len().min(want.len() + ends as usize);
                // given up before the first piece, the text is still another one
                let begun = st.new > 0 || st.reused > 0;
                assert!(there.len() <= 4000 && (!begun || there[..n] == [&want[..], &[22]].concat()[..n]), "step {step}, turn {turn}: another text");
                fewer += usize::from(st.passes > 0 && st.passes + 1 < st.new);
                chats[c] = want;
            }
            assert!(d.chooser.ready(Sampling::default()), "the chooser took part");
            println!("step {step}: {given_up} given up, {full} full, {limited} at the limit, {stopped} stopped, {fewer} with guesses that came true");
            assert!(given_up > 100 && full > 10 && limited > 100 && stopped > 10 && fewer > 100);
        }
    }

    /// The model goes on after its stop token as it likes, the chat does not.
    #[test]
    fn an_answer_is_not_read_again_for_guesses_after_its_end() {
        let (mut again, mut ends) = (Vec::new(), 0);
        for seed in 0..60 {
            let fake = Fake { step: 64, dice: Some(seed), ..Default::default() };
            let mut d = Decoder { price: Price::new(vec![(1, 1.0), (64, 2.0)], 0.0, 1), guesses: MAX_ROWS - 1, stop: vec![22], ..decoder(fake) };
            let mut text: Vec<u32> = (0..300 + seed as u32).map(|i| (i * 7 + seed as u32) % 21).collect();
            let st = d.generate(&text.clone().into(), 500, Sampling::default(), &|_| true, |t, _| {
                text.push(t);
                true
            }).expect("an answer");
            if st.cut {
                continue; // no stop token
            }
            ends += 1;
            // the answer comes back with its stop token, then something new
            let end = text.len();
            text.extend([22, 100, 101, 102]);
            let (known, _) = d.read(&text.into(), Sampling::default(), false, &|_| true).expect("read");
            if known != end {
                again.push((seed, end, known));
            }
        }
        println!("{ends} answers with a stop token");
        assert!(ends > 20, "only {ends} answers ended by themselves");
        assert!(again.is_empty(), "seed, end of the answer, known of it: {again:?}");
    }

    /// A row whose numbers got out of hand names no token.  That is never an
    /// answer: the text stays the same, or there is an error.
    #[test]
    fn a_row_that_names_no_token_is_not_believed() {
        let ask = |ill: Option<u64>, lost: usize| {
            let mut d = Decoder { price: Price::new(vec![(1, 1.0), (64, 2.0)], 0.0, 1), guesses: MAX_ROWS - 1, ..decoder(Fake { dice: Some(5), ill, lost, ..Default::default() }) };
            let mut got = Vec::new();
            let st = d.generate(&chat(0, 1, 500).into(), 300, Sampling::default(), &|_| true, |t, _| {
                got.push(t);
                true
            });
            (got, st.map(|st| st.passes), d.model.text().to_vec())
        };
        let (want, passes, _) = ask(None, usize::MAX);
        let few = passes.expect("an answer");
        let mut more = 0;
        for seed in 0..40 {
            let (got, passes, _) = ask(Some(seed), usize::MAX);
            assert_eq!(got, want, "seed {seed}");
            more += usize::from(passes.expect("an answer") > few);
        }
        assert!(want.len() == 300 && more > 30, "only {more} answers met such a row");
        // it does not get better: what was said until then stands
        let (got, st, text) = ask(None, 600);
        assert!(st.expect_err("an error").to_string().contains("no token"));
        assert!((100..300).contains(&got.len()) && got[..] == want[..got.len()], "{} tokens", got.len());
        assert!(!text.contains(&NOBODY));
        // or already after the prompt
        assert!(ask(None, 0).1.is_err() && ask(None, 0).0.is_empty());
    }

    /// How sure the memory is of what follows the first `n` tokens.
    fn sure(d: &Decoder, text: &[u32], n: usize) -> f32 {
        d.mem.after(None, 1.0, &text[n - 6..n]).iter().find(|g| g.1 == text[n]).map_or(0.0, |g| g.2)
    }

    /// A model that has to go further back than asked reads a part again.
    #[test]
    fn what_is_read_again_is_not_learned_again() {
        let mut d = decoder(Fake { step: 2048, ..Default::default() });
        let text = chat(0, 1, 3000);
        let answer = |d: &mut Decoder, text: &[u32]| d.generate(&text.to_vec().into(), 1, Sampling::default(), &|_| true, |_, _| true).expect("an answer");
        answer(&mut d, &text);
        let once = sure(&d, &text, 2500);
        let other = [&text[..2900], &chat(0, 2, 50)].concat();
        assert_eq!(answer(&mut d, &other).reused, 2048);
        assert_eq!(sure(&d, &text, 2500), once, "learned twice");
        // a copy that is taken up again is known too
        answer(&mut d, &chat(0, 3, 300));
        assert_eq!(answer(&mut d, &other).reused, 2048);
        assert_eq!(sure(&d, &text, 2500), once, "learned twice after a park");
        assert_eq!(sure(&d, &other, 2920), once, "what is new is learned");
    }

    /// The same greedy answer twice: whoever comes second must not know it from
    /// the first, nor pay for the price that plain passes made up.
    #[test]
    fn an_answer_apart_is_like_the_first_of_a_new_program() {
        // no pass of the fake takes that long, so the price stays as it is
        let new = || Decoder { price: Price::new(vec![(1, 10.0), (64, 20.0)], 0.0, 1), guesses: MAX_ROWS - 1, ..decoder(Fake { step: 1, ..Default::default() }) };
        let (text, sm) = (chat(0, 1, 3000), Sampling::default());
        let answer = |d: &mut Decoder| d.generate(&text.clone().into(), 60, sm, &|_| true, |_, _| true).expect("an answer").passes;
        let first = answer(&mut new());
        // the text was read by the model alone, as `magic bench long` does
        let mut d = new();
        d.model.feed(&text, sm).expect("read");
        for guesses in [0, MAX_ROWS - 1, 0, MAX_ROWS - 1] {
            let st = d.apart(&text.clone().into(), guesses, 60, sm, |_, _| true).expect("an answer");
            assert_eq!((st.new, st.passes), (60, if guesses == 0 { 59 } else { first }), "{guesses} guesses");
            assert_eq!(d.guesses, MAX_ROWS - 1);
            d.model.truncate(text.len() - 1).expect("cut");
        }
        // what it is good for
        assert!(answer(&mut d) < first, "an answer that is known takes fewer passes than {first}");

        let mut d = decoder(Fake { slow: true, ..Default::default() });
        d.apart(&text.clone().into(), 0, 30, sm, |_, _| true).expect("an answer");
        assert_eq!(d.price.ms(16), 1.0, "passes of 5 ms where 1 was expected");
        d.generate(&text.clone().into(), 30, sm, &|_| true, |_, _| true).expect("an answer");
        assert!(d.price.ms(16) > 20.0, "else the line above says nothing");
    }

    /// The tasks of `magic bench work`: long texts with the same start in
    /// turns, each of them set aside for the next.
    #[test]
    fn a_question_asked_again_is_answered_as_the_first_time() {
        let mut d = Decoder { price: Price::new(vec![(1, 10.0), (64, 20.0)], 0.0, 1), guesses: MAX_ROWS - 1, ..decoder(Fake::default()) };
        let tasks = [1, 2].map(|id| chat(2000, id, 1500));
        let mut rounds = Vec::new();
        for _ in 0..3 {
            rounds.push(tasks.each_ref().map(|t| {
                let st = d.apart(&t.clone().into(), MAX_ROWS - 1, 60, Sampling::default(), |_, _| true).expect("an answer");
                // learned once, whether it was read now or lay there
                (st.passes, sure(&d, t, 3000), sure(&d, t, 3499))
            }));
        }
        assert!(rounds[0][0].1 > 0.0 && rounds.iter().all(|r| *r == rounds[0]), "{rounds:?}");
        assert!(!d.model.parked().is_empty(), "nothing was set aside");
        let st = d.generate(&tasks[0].clone().into(), 60, Sampling::default(), &|_| true, |_, _| true).expect("an answer");
        assert!(st.passes < rounds[0][0].0, "an answer that is known takes fewer passes");
    }

    #[test]
    fn a_prompt_that_was_given_up_is_learned_as_far_as_it_was_read() {
        use std::cell::Cell;
        let mut d = decoder(Fake::default());
        let text = chat(0, 1, 900);
        let left = Cell::new(5);
        d.generate(&text.clone().into(), 1, Sampling::default(), &|_| left.replace(left.get() - 1) > 0, |_, _| true).expect("given up");
        assert_eq!(d.model.text().len(), 5 * MAX_ROWS);
        d.generate(&text.clone().into(), 1, Sampling::default(), &|_| true, |_, _| true).expect("an answer");
        let all = [10, 200, 319, 320, 321, 800].map(|n| sure(&d, &text, n));
        assert!(all[0] > 0.0 && all.iter().all(|&p| p == all[0]), "{all:?}");
    }

    /// `n` tokens of chat `id`, after `start` tokens that all chats have.
    fn chat(start: usize, id: u32, n: usize) -> Vec<u32> {
        (0..start + n).map(|i| if i < start { 7 } else { id * 100_000 + i as u32 }).collect()
    }

    /// Reads and returns the calls it took.
    fn calls_of(d: &mut Decoder, log: &Mutex<Vec<Call>>, prompt: &Prompt) -> Vec<Call> {
        let (_, next) = d.read(prompt, Sampling::default(), false, &|_| true).expect("read");
        assert_eq!(next.len(), 1);
        assert!(d.model.text() == prompt.tokens, "another text than the prompt");
        std::mem::take(&mut *log.lock().expect("calls"))
    }

    #[test]
    fn a_chat_comes_back_after_a_question_in_between() {
        use Call::*;
        let fake = Fake::default();
        let log = fake.calls.clone();
        let mut d = decoder(fake);
        let (long, question) = (chat(0, 1, 5000), chat(0, 2, 300));
        assert_eq!(calls_of(&mut d, &log, &long.clone().into()), [Truncate(0), Feed(5000)]);
        assert_eq!(calls_of(&mut d, &log, &question.into()), [Park(None), Truncate(0), Feed(300)]);
        let longer = [long, chat(0, 3, 200)].concat();
        assert_eq!(calls_of(&mut d, &log, &longer.into()), [Resume(0), Truncate(5000), Feed(200)]);
    }

    /// Parking moves the wanted copy and drops another, so its place changes.
    #[test]
    fn the_wanted_copy_is_found_again_after_a_park() {
        use Call::*;
        let [a, b, c] = [1, 2, 3].map(|id| chat(0, id, 5000));
        let fake = Fake { text: chat(0, 4, 3000), copies: [&a, &b, &c].map(|t| (t.clone(), Album::default())).into(), ..Default::default() };
        let log = fake.calls.clone();
        let mut d = decoder(fake);
        let prompt = [a, chat(0, 5, 100)].concat();
        assert_eq!(calls_of(&mut d, &log, &prompt.into()), [Park(Some(0)), Resume(1), Truncate(5000), Feed(100)]);
    }

    /// A new process: nothing is in memory but `text`, and the disk is as the
    /// last one left it.
    fn anew(root: &Path, text: &[u32], broken: bool) -> (Decoder, Arc<Mutex<Vec<Call>>>, usize) {
        let fake = Fake { text: text.to_vec(), gpu: Some(Gpu::open().expect("a GPU")), broken, ..Default::default() };
        let log = fake.calls.clone();
        let mut d = decoder(fake);
        let (chats, _) = d.keep_in(root, &[], 1 << 30).expect("a folder");
        (d, log, chats)
    }

    #[test]
    fn a_chat_comes_back_after_a_new_start() {
        use Call::*;
        let root = std::env::temp_dir().join(format!("magic-decode-{}", std::process::id()));
        let (long, short, question) = (chat(0, 1, 5000), chat(0, 2, LONG - 1), chat(0, 3, 300));
        let (mut d, log, chats) = anew(&root, &[], false);
        assert_eq!(chats, 0);
        calls_of(&mut d, &log, &short.into());
        assert_eq!(d.keep(&mut || false).expect("keep"), Saved::Unfit, "too short");
        calls_of(&mut d, &log, &long.clone().into());
        assert!(matches!(d.keep(&mut || false).expect("keep"), Saved::Whole { .. }));
        assert_eq!(d.model.text(), long, "the text stays");
        drop(d);

        let longer = [&long[..], &question].concat();
        let (mut d, log, chats) = anew(&root, &[], false);
        assert_eq!(chats, 1);
        assert_eq!(calls_of(&mut d, &log, &longer.clone().into()), [Recall(5000), Truncate(5000), Feed(300)]);
        // now it is in memory
        assert_eq!(calls_of(&mut d, &log, &[&longer[..], &question].concat().into()), [Truncate(5300), Feed(300)]);
        drop(d);

        // the same prompt again: its last token is always read; and the text
        // that was there is set aside first
        let (mut d, log, _) = anew(&root, &chat(0, 4, 3000), false);
        assert_eq!(calls_of(&mut d, &log, &long.clone().into()), [Park(None), Recall(4999), Truncate(4999), Feed(5000 - 4999)]);
        drop(d);

        // nobody waits: nothing is moved
        let (mut d, log, _) = anew(&root, &[], false);
        d.read(&longer.clone().into(), Sampling::default(), false, &|_| false).expect("read");
        assert!(log.lock().expect("calls").is_empty());
        drop(d);

        // a broken one is read anew, and only once
        let (mut d, log, _) = anew(&root, &[], true);
        assert_eq!(calls_of(&mut d, &log, &longer.clone().into()), [Recall(5000), Truncate(0), Truncate(0), Feed(5300)]);
        drop(d);
        let (d, _, chats) = anew(&root, &[], false);
        assert_eq!(chats, 0, "a broken chat stays");
        drop(d);
        std::fs::remove_dir_all(&root).expect("the folder");
    }

    #[test]
    fn a_park_that_fails_does_not_stop_the_answer() {
        use Call::*;
        let fake = Fake { text: chat(0, 1, 3000), full: true, ..Default::default() };
        let log = fake.calls.clone();
        let mut d = decoder(fake);
        assert_eq!(calls_of(&mut d, &log, &chat(0, 2, 300).into()), [Park(None), Truncate(0), Feed(300)]);
    }

    #[test]
    fn nothing_happens_when_nobody_waits_before_a_park() {
        let fake = Fake { text: chat(0, 1, 3000), ..Default::default() };
        let log = fake.calls.clone();
        let mut d = decoder(fake);
        let (_, next) = d.read(&chat(0, 2, 300).into(), Sampling::default(), false, &|_| false).expect("read");
        assert!(next.is_empty() && log.lock().expect("calls").is_empty() && d.model.text() == chat(0, 1, 3000));
    }

    #[test]
    fn a_copy_with_a_picture_is_found_by_its_key() {
        use Call::*;
        let text = chat(0, 1, 3000);
        let fake = Fake { copies: vec![(text.clone(), album(&[(10, 70)]))], ..Default::default() };
        let log = fake.calls.clone();
        let mut d = decoder(fake);
        let prompt = Prompt { tokens: text, pictures: vec![(10, Picture::blank(70, 1, 1))] };
        assert_eq!(calls_of(&mut d, &log, &prompt), [Resume(0), Truncate(2999), Feed(3000 - 2944)]);
    }

    /// New chats that share 13,200 tokens: the model can go back to multiples of
    /// `step` only, so a pass has to end where they part.
    #[test]
    fn a_new_chat_ends_a_pass_where_it_leaves_the_others() {
        use Call::*;
        // 13,200 - 8192 = 5008; 1024 tokens are worth it, 1023 are not
        for (step, feeds) in [(8192, vec![Feed(5008), Feed(800)]), (12_176, vec![Feed(1024), Feed(800)]), (12_177, vec![Feed(1823)]), (1, vec![Feed(800)])] {
            let fake = Fake { step, ..Default::default() };
            let (log, held) = (fake.calls.clone(), fake.held.clone());
            let mut d = decoder(fake);
            assert_eq!(calls_of(&mut d, &log, &chat(13_200, 1, 2000).into()), [Truncate(0), Feed(15_200)]);
            assert!(held.lock().expect("held").is_empty(), "nothing was known");
            let calls = calls_of(&mut d, &log, &chat(13_200, 2, 800).into());
            assert_eq!(calls, [vec![Park(None), Truncate(13_200)], feeds].concat(), "step {step}");
            assert_eq!(*held.lock().expect("held"), [13_200]);
            // it goes on: its own text is no other chat, the first one still is
            calls_of(&mut d, &log, &chat(13_200, 2, 900).into());
            assert_eq!(*held.lock().expect("held"), [13_200]);
        }
        // given up before the place: what comes behind it is not read
        let mut d = decoder(Fake { step: 8192, ..Default::default() });
        d.read(&chat(13_200, 1, 2000).into(), Sampling::default(), false, &|_| true).expect("read");
        let (_, next) = d.read(&chat(13_200, 2, 800).into(), Sampling::default(), false, &|known| known.is_none_or(|n| n < 10_000)).expect("read");
        assert!(next.is_empty());
        // 8192 + 29 * 64 = 10,048 is the first place past 10,000
        assert!(d.model.text() == &chat(13_200, 2, 800)[..10_048], "{}", d.model.text().len());
    }

    /// A sub-agent starts like the long chat, which can give none of that
    /// start back: both have to be kept.
    #[test]
    fn a_sub_agent_with_the_same_start_is_kept_too() {
        use Call::*;
        let fake = Fake { step: 2048, ..Default::default() };
        let log = fake.calls.clone();
        let mut d = decoder(fake);
        let (long, agent) = (chat(1500, 1, 6000), chat(1500, 2, 600));
        assert_eq!(calls_of(&mut d, &log, &long.clone().into()), [Truncate(0), Feed(7500)]);
        assert_eq!(calls_of(&mut d, &log, &agent.clone().into()), [Park(None), Truncate(1500), Feed(1500), Feed(600)]);
        let longer = chat(1500, 1, 6100);
        assert_eq!(calls_of(&mut d, &log, &longer.into()), [Park(Some(0)), Resume(0), Truncate(7500), Feed(100)]);
        let longer = chat(1500, 2, 700);
        assert_eq!(calls_of(&mut d, &log, &longer.into()), [Resume(0), Truncate(2100), Feed(100)]);
    }

    /// Every read takes up nearly the most that any text there could give,
    /// and loses nothing of the text that was there.
    #[test]
    fn many_chats_in_turn_keep_their_texts() {
        for step in [64, 2048] {
            let fake = Fake { step, ..Default::default() };
            let (log, made) = (fake.calls.clone(), fake.made.clone());
            let mut d = decoder(fake);
            let mut state = 9u64;
            let mut draw = move |n: usize| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (state >> 33) as usize % n
            };
            let equal = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(a, b)| a == b).count();
            // six chats that start alike
            let mut lens = [3000usize; 6];
            let (mut resumed, mut left_behind) = (0, 0);
            for turn in 0..2000 {
                let prompt = if draw(4) == 0 {
                    chat(0, 100 + turn, 100 + draw(300))
                } else {
                    let c = draw(6);
                    lens[c] = match draw(5) {
                        0 => lens[c].saturating_sub(draw(2000)).max(100),
                        _ => (lens[c] + draw(800)).min(8000),
                    };
                    chat(1500, c as u32 + 1, lens[c])
                };
                let old = d.model.text().to_vec();
                let copies = d.model.parked();
                let there = copies.iter().map(|p| p.0).chain([&old[..]]);
                let best = there.map(|t| cut(step, t.len(), equal(t, &prompt).min(prompt.len() - 1))).max().expect("the present one");
                let calls = calls_of(&mut d, &log, &prompt.clone().into());
                resumed += calls.iter().filter(|c| matches!(c, Call::Resume(_))).count();
                let fed: usize = calls.iter().map(|c| if let Call::Feed(n) = c { *n } else { 0 }).sum();
                assert!(prompt.len() - fed + WORTH > best, "step {step}, turn {turn}: reused {} of {best}", prompt.len() - fed);
                let copies = d.model.parked();
                // a present that begins with all of the old text has cut nothing off
                let whole = d.model.text().starts_with(&old);
                left_behind += usize::from(!whole);
                let present = if whole { old.len() } else { cut(step, d.model.text().len(), equal(d.model.text(), &old)) };
                let kept = copies.iter().map(|p| cut(step, p.0.len(), equal(p.0, &old))).fold(present, usize::max);
                assert!(kept + WORTH > old.len(), "step {step}, turn {turn}: {kept} left of {}", old.len());
                let made = made.lock().expect("made");
                assert!(copies.iter().all(|p| made.contains(p.0)), "turn {turn}: a copy changed");
            }
            println!("step {step}: {resumed} times taken up again, {left_behind} times the old text did not go on");
            assert!(resumed > 100 && (step != 2048 || left_behind > 100));
        }
    }
}
