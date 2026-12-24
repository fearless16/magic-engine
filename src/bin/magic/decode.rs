//! The decode loop: guesses are cheap and may be wrong, so the exact model
//! checks a whole tree of them in one pass.  Only tokens the exact model picks
//! itself are kept, so guessing changes the speed and never the text.
//!
//! Nothing here knows what kind of model it is or what a token means.

use std::io;
use std::sync::Arc;
use std::time::Instant;

use crate::guess::{Draft, Guesser, Memory, Price, Tree, grow};
use crate::model::Model;
use crate::rows::{MAX_ROWS, ROOT, Sampling, chain, median_ms};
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

/// Before `prompt` is read: whether to park a copy of the present text, and
/// which parked one to go on from instead of it.  A parked copy stays where it
/// is, so only what no copy gives back can be lost.  `left`: what the model
/// can cut a text to (`Model::left`).
fn choose(present: Known, parked: &[Known], prompt: Known, left: &dyn Fn(Option<usize>, usize) -> usize) -> (bool, Option<usize>) {
    let same = |a: Known, b: Known| shared(a.0, a.1, b.0, b.1);
    // the last token of a prompt is always read again
    let gives = |copy, text| left(copy, same(text, prompt).min(prompt.0.len().saturating_sub(1)));
    let stays = gives(None, present);
    // the newest of equals
    let best = parked.iter().enumerate().map(|(i, &p)| (i, gives(Some(i), p))).max_by_key(|b| b.1);
    let resume = best.filter(|b| b.1 >= stays + WORTH).map(|b| b.0);
    let kept = if resume.is_some() { 0 } else { stays };
    let safe = parked.iter().enumerate().map(|(i, &p)| left(Some(i), same(present, p))).fold(kept, usize::max);
    (present.0.len() - safe >= WORTH, resume)
}

/// Place and key of every picture in the text of `model`.
fn pictures_in(model: &dyn Model) -> Vec<(usize, u128)> {
    model.album().map_or(Vec::new(), |a| a.keys().collect())
}

/// `choose` for the texts `model` holds.
fn ask(model: &dyn Model, prompt: Known) -> (bool, Option<usize>) {
    let (seen, parked) = (pictures_in(model), model.parked());
    let parked: Vec<Known> = parked.iter().map(|p| (p.0, &p.1[..])).collect();
    choose((model.text(), &seen), &parked, prompt, &|copy, n| model.left(copy, n))
}

pub struct Decoder {
    pub model: Box<dyn Model>,
    /// Turns pictures into what the model reads, if there is a file for that.
    eyes: Option<Eyes>,
    pub mem: Memory,
    pub price: Price,
    /// Most guesses per pass; 0 decodes plainly.
    pub guesses: usize,
    /// Tokens that end an answer.
    stop: Vec<u32>,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Stats {
    pub prompt: usize,
    pub reused: usize,
    pub new: usize,
    pub passes: usize,
    pub prompt_s: f64,
    pub decode_s: f64,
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
        self.answers += o.answers;
        self.cut |= o.cut;
    }

    pub fn speed(&self) -> f64 {
        self.made() / self.decode_s.max(1e-9)
    }

    pub fn per_pass(&self) -> f64 {
        self.made() / self.passes.max(1) as f64
    }
}

impl Decoder {
    /// Measures what passes cost on this machine, so load nothing else meanwhile.
    pub fn new(model: Box<dyn Model>, eyes: Option<Eyes>, stop: Vec<u32>) -> io::Result<Decoder> {
        let price = Price::new(vec![(1, 1.0)], 0.0, model.facts().batch);
        let mut d = Decoder { model, eyes, mem: Memory::default(), price, guesses: MAX_ROWS - 1, stop };
        d.tune()?;
        d.model.warm()?;
        Ok(d)
    }

    fn tune(&mut self) -> io::Result<()> {
        let mut cost = Vec::new();
        for rows in [1usize, 4, 8, 16, 24, 32, 48, 64] {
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
    /// seen yet: as many as are worth it, at most `most`.
    fn guess(&mut self, text: &[u32], most: usize, sm: Sampling) -> io::Result<Tree> {
        if most == 0 {
            return Ok(Tree::default());
        }
        let draft: Option<Draft> = self.model.draft(*text.last().expect("not empty"), sm)?;
        let first = draft.as_ref().map(|d| d as &dyn Guesser);
        let guessers: Vec<&dyn Guesser> = first.into_iter().chain([&self.mem as &dyn Guesser]).collect();
        let mut tree = grow(&guessers, text, most);
        tree.truncate(self.price.worth(&tree.p));
        Ok(tree)
    }

    /// Brings the model to the end of the prompt.  Returns how many tokens it
    /// knew already, and what it says after each of the others: not all of them
    /// when `go_on` ended it early.
    pub fn read(&mut self, prompt: &Prompt, sm: Sampling, go_on: &dyn Fn() -> bool) -> io::Result<(usize, Vec<u32>)> {
        let wanted: Vec<_> = prompt.pictures.iter().map(|(at, p)| (*at, p.key)).collect();
        let to = (&prompt.tokens[..], &wanted[..]);
        // another text may be kept for this one, and this one aside for later
        let (park, mut resume) = ask(&*self.model, to);
        if park {
            if !go_on() {
                return Ok((0, Vec::new()));
            }
            // without a copy the text is read again later, the answer is the
            // same, so a failure is not told
            let _ = self.model.park(resume);
            // the copies have moved
            resume = ask(&*self.model, to).1;
        }
        if let Some(i) = resume {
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
            if !go_on() {
                return Ok((same, Vec::new()));
            }
            let eyes = self.eyes.as_mut().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "this model cannot see pictures"))?;
            let view = eyes.see(self.model.gpu(), p)?;
            self.model.see(*at, Arc::new(view))?;
        }
        Ok((same, self.model.feed_while(&prompt.tokens[same..], sm, go_on)?))
    }

    /// Generate up to `max_new` tokens.  `emit` sees every token except the
    /// stop token, with the numbers so far, and returns false to end early.
    /// `go_on` is asked while the prompt is read, which can take long.
    pub fn generate(&mut self, prompt: &Prompt, max_new: usize, sm: Sampling, go_on: &dyn Fn() -> bool, mut emit: impl FnMut(u32, &Stats) -> bool) -> io::Result<Stats> {
        let ctx = self.model.facts().ctx;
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
        let (same, next) = self.read(prompt, sm, go_on)?;
        st.reused = same;
        if same + next.len() < text.len() {
            return Ok(st); // nobody waits for the answer any more
        }
        let mut fresh = vec![*next.last().expect("not empty")];
        self.mem.learn(&text, same);
        st.prompt_s = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        'run: loop {
            for &t in &fresh {
                st.new += 1;
                text.push(t);
                self.mem.learn(&text, text.len() - 1);
                if self.stop.contains(&t) {
                    break 'run;
                }
                let more = emit(t, &st);
                st.cut = st.new >= max_new || text.len() >= ctx;
                if st.cut || !more {
                    break 'run;
                }
            }
            let room = (ctx - text.len()).min(max_new - st.new);
            let tree = self.guess(&text, self.guesses.min(room), sm)?;
            // row 0 is the token the model has not seen yet, the guesses follow
            let row = |guess: usize| if guess == ROOT { 0 } else { guess + 1 };
            let (mut toks, mut parents) = (vec![text[text.len() - 1]], vec![ROOT]);
            toks.extend(tree.nodes.iter().map(|g| g.1));
            parents.extend(tree.nodes.iter().map(|g| row(g.0)));
            let next = self.model.forward(&toks, &parents, sm)?;
            st.passes += 1;
            st.decode_s = t1.elapsed().as_secs_f64();
            let right = tree.follow(|g| Some(next[row(g)]));
            let keep: Vec<usize> = [0].into_iter().chain(right.iter().map(|&g| row(g))).collect();
            self.model.commit(&toks, &keep);
            // what the model said after each row that stays
            fresh = keep.iter().map(|&r| next[r]).collect();
        }
        st.decode_s = t1.elapsed().as_secs_f64();
        Ok(st)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::Mutex;

    use super::*;
    use crate::gpu::{Cmd, Gpu};
    use crate::model::Facts;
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
    }

    impl Default for Fake {
        fn default() -> Fake {
            Fake { step: 64, text: Vec::new(), album: Album::default(), copies: Vec::new(), calls: Default::default(), made: Default::default(), full: false }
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
            unimplemented!()
        }
        fn gpu(&self) -> &Gpu {
            unimplemented!()
        }
        fn text(&self) -> &[u32] {
            &self.text
        }
        fn forward(&mut self, _: &[u32], _: &[usize], _: Sampling) -> io::Result<Vec<u32>> {
            unimplemented!()
        }
        fn commit(&mut self, _: &[u32], _: &[usize]) {
            unimplemented!()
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
        fn feed_while(&mut self, tokens: &[u32], _: Sampling, _: &dyn Fn() -> bool) -> io::Result<Vec<u32>> {
            self.note(Call::Feed(tokens.len()));
            self.text.extend(tokens);
            Ok(vec![0; tokens.len()])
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
    }

    fn decoder(fake: Fake) -> Decoder {
        Decoder { model: Box::new(fake), eyes: None, mem: Memory::default(), price: Price::new(vec![(1, 1.0)], 0.0, 1), guesses: 0, stop: Vec::new() }
    }

    /// `n` tokens of chat `id`, after `start` tokens that all chats have.
    fn chat(start: usize, id: u32, n: usize) -> Vec<u32> {
        (0..start + n).map(|i| if i < start { 7 } else { id * 100_000 + i as u32 }).collect()
    }

    /// Reads and returns the calls it took.
    fn calls_of(d: &mut Decoder, log: &Mutex<Vec<Call>>, prompt: &Prompt) -> Vec<Call> {
        let (same, next) = d.read(prompt, Sampling::default(), &|| true).expect("read");
        assert_eq!(same + next.len(), prompt.tokens.len());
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
        let (_, next) = d.read(&chat(0, 2, 300).into(), Sampling::default(), &|| false).expect("read");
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
        assert_eq!(calls_of(&mut d, &log, &agent.clone().into()), [Park(None), Truncate(1500), Feed(2100)]);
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
