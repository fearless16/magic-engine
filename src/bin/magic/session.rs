//! One chat: a decoder, and the words around it that people read and write.

use std::io;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::chat::{Effort, Message, Style};
use crate::decode::{Decoder, Prompt};
use crate::guess::Memory;
use crate::gpu::{Loader, Place};
use crate::json::Value;
use crate::loader::gguf::{GgufFileIndex, scan_gguf};
use crate::mem;
use crate::model;
use crate::rows::Sampling;
use crate::tokenizer::Gpt2BpeTokenizer;
use crate::vision::{Eyes, Lens, Shelf};
use crate::voice::Voice;
use crate::weights::{Source, whole};

/// The model's side of reading and writing text.  Cheap to clone, and it needs
/// no turn on the GPU.
#[derive(Clone)]
pub struct Words {
    pub tok: Arc<Gpt2BpeTokenizer>,
    style: Style,
}

pub struct Session {
    pub dec: Decoder,
    pub words: Words,
    /// Opens pictures, if the model can see any.  Shared, because that work
    /// needs no turn on the GPU either.
    pub shelf: Option<Arc<Shelf>>,
    pub usual: Usual,
}

/// How an answer is made when nobody asks for anything else.
#[derive(Clone, Copy)]
pub struct Usual {
    /// At first what the model's makers advise.
    pub sampling: Sampling,
    /// Most tokens.
    pub max: usize,
    pub effort: Effort,
    /// The server shows the reading of a long prompt as a thought.
    pub progress: bool,
}

/// What the model answers to find out how it is best guessed: all kinds of
/// text.  Copying comes early, because a copy can be trusted much further.
const PRACTICE: [&str; 6] = [
    "Why is the sky blue? Explain it to a curious child.",
    "Give me this back with a timeout of 30 seconds, and nothing else:\n\nimport json\nimport urllib.request\n\ndef fetch(url, tries=3):\n    for i in range(tries):\n        try:\n            with urllib.request.urlopen(url) as answer:\n                return json.load(answer)\n        except OSError as error:\n            print(f\"try {i + 1} of {tries} failed: {error}\")\n    return None\n\ndef names(url):\n    people = fetch(url) or []\n    return sorted(p[\"name\"] for p in people if p.get(\"active\"))\n",
    "Write a Python function that finds the longest word in a file, and explain it.",
    "Give me a recipe for lentil soup with a list of ingredients.",
    "Compare trains and planes for a trip of 800 km.",
    "Write an e-mail to a landlord about a broken heater.",
];
/// Tokens of each of those answers, at most.
const SHORT: usize = 200;
/// Practice ends after this time; the rest is learned from real answers.
const PATIENCE: Duration = Duration::from_secs(12);

/// What the file says about sampling; nothing said is the likeliest token.
fn advice(idx: &GgufFileIndex) -> Sampling {
    let of = |k: &str| idx.metadata(&format!("general.sampling.{k}"));
    let float = |k: &str| of(k).and_then(|v| v.as_f32()).unwrap_or(0.0);
    Sampling { temperature: float("temp"), top_k: of("top_k").and_then(whole).unwrap_or(0) as u32, top_p: float("top_p"), min_p: float("min_p"), seed: 0 }
}

impl Session {
    /// `vision`: the file with the encoder of pictures.
    pub fn load(path: &Path, ctx: usize, held: Option<usize>, drafter: Option<&Path>, vision: Option<&Path>) -> io::Result<Session> {
        let idx = scan_gguf(path)?;
        let tok = Gpt2BpeTokenizer::from_gguf(&idx)?;
        let stop = tok.stop_token_ids().into_iter().map(|t| t as u32).collect();
        let vision = vision.map(|p| Source::open(p, scan_gguf(p)?)).transpose()?;
        let lens = vision.as_ref().map(Lens::open).transpose()?;
        let model = model::load(path, ctx, held, drafter, lens.as_ref().map_or((0, 0), Eyes::bytes))?;
        let eyes = match (&vision, &lens) {
            (Some(file), Some(lens)) => {
                let mut up = Loader::new(model.gpu())?;
                // what is really left after the model decides where the weights go
                let (weights, work) = Eyes::bytes(lens);
                if !mem::fits(model.gpu().vram_free(), weights + work) {
                    up.place = Place::Ram;
                    eprintln!("the weights of the vision file stay in system memory ({:.1} GB)", weights as f64 / 1e9);
                }
                let eyes = Eyes::build(&mut up, lens.clone(), file)?;
                up.done();
                Some(eyes)
            }
            _ => None,
        };
        let dec = Decoder::new(model, eyes, stop)?;
        let style = Style::of(idx.architecture(), idx.metadata("tokenizer.chat_template").and_then(|t| t.as_str()));
        Ok(Session { dec, words: Words { tok: Arc::new(tok), style }, shelf: lens.map(|l| Arc::new(Shelf::new(l))), usual: Usual { sampling: advice(&idx), max: usize::MAX, effort: style.usual_effort(), progress: false } })
    }
}

impl Session {
    /// Answers a few questions of its own to find out how to guess this model.
    pub fn practise(&mut self) -> io::Result<()> {
        // as most clients ask, and as those do that want the likeliest text
        let ways = [self.usual.sampling, Sampling::default()];
        if self.dec.guesses == 0 {
            return Ok(());
        }
        let done = self.answer(ways);
        // none of it belongs to a chat, not even of a failed one
        self.dec.model.truncate(0)?;
        self.dec.mem = Memory::default();
        // a model too slow for this is not asked again at every start: it
        // learns the rest from real answers
        self.dec.note();
        done
    }

    fn answer(&mut self, ways: [Sampling; 2]) -> io::Result<()> {
        let start = Instant::now();
        let waits = || start.elapsed() < PATIENCE;
        for (i, q) in PRACTICE.iter().enumerate() {
            let ask = self.words.chat(&[Message::user(q)], &[], Effort::Off)?;
            for sm in ways {
                if waits() {
                    self.dec.generate(&ask, SHORT, Sampling { seed: i as u32, ..sm }, &|_| waits(), |_, _| waits())?;
                }
            }
        }
        Ok(())
    }
}

impl Words {
    /// For tests: a token per byte, then these control tokens.
    #[cfg(test)]
    pub fn of_bytes(control: &[&str], architecture: &str) -> Words {
        Words { tok: Arc::new(Gpt2BpeTokenizer::of_bytes(control)), style: Style::of(Some(architecture), None) }
    }

    /// The tokens of a text that stands on its own.
    pub fn encode(&self, text: &str) -> io::Result<Vec<u32>> {
        // only adds the token that starts a text, for models that want one
        let mut v = self.tok.encode("")?.iter().map(|&t| t as u32).collect();
        self.encode_more(text, &mut v)?;
        Ok(v)
    }

    /// More text for a prompt that has already started.
    pub fn encode_more(&self, text: &str, out: &mut Vec<u32>) -> io::Result<()> {
        out.extend(self.tok.encode_plain(text)?.into_iter().map(|t| t as u32));
        Ok(())
    }

    /// The efforts the model tells apart.
    pub fn efforts(&self) -> &'static [Effort] {
        self.style.efforts()
    }

    /// The tokens of a conversation, up to where the model answers.
    pub fn chat(&self, msgs: &[Message], tools: &[Value], effort: Effort) -> io::Result<Prompt> {
        self.style.prompt(&self.tok, msgs, tools, effort)
    }

    /// Turns the tokens of an answer into the text people see.
    pub fn voice(&self, chat: bool, think: bool, tools: bool) -> Voice {
        Voice::new(&self.tok, self.style, chat, think, tools)
    }
}
