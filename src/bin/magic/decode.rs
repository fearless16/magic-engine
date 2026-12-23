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
    /// knew already, and what it says after each of the others.
    pub fn read(&mut self, prompt: &Prompt, sm: Sampling) -> io::Result<(usize, Vec<u32>)> {
        let seen: Vec<_> = self.model.album().map_or(Vec::new(), |a| a.keys().collect());
        let wanted: Vec<_> = prompt.pictures.iter().map(|(at, p)| (*at, p.key)).collect();
        // keep whatever the last request already put in the cache
        let same = shared(self.model.text(), &seen, &prompt.tokens, &wanted).min(prompt.tokens.len() - 1);
        self.model.truncate(same)?;
        for (at, p) in prompt.pictures.iter().filter(|p| p.0 >= same) {
            let eyes = self.eyes.as_mut().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "this model cannot see pictures"))?;
            let view = eyes.see(self.model.gpu(), p)?;
            self.model.see(*at, Arc::new(view))?;
        }
        Ok((same, self.model.feed(&prompt.tokens[same..], sm)?))
    }

    /// Generate up to `max_new` tokens.  `emit` sees every token except the
    /// stop token, with the numbers so far, and returns false to end early.
    pub fn generate(&mut self, prompt: &Prompt, max_new: usize, sm: Sampling, mut emit: impl FnMut(u32, &Stats) -> bool) -> io::Result<Stats> {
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
        let (same, next) = self.read(prompt, sm)?;
        st.reused = same;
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
    use super::*;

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
}
