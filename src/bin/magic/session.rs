//! One chat: a decoder, and the words around it that people read and write.

use std::io;
use std::path::Path;
use std::sync::Arc;

use crate::chat::{Effort, Message, Style};
use crate::decode::{Decoder, Prompt};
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
    pub fn voice(&self, chat: bool, think: bool) -> Voice {
        Voice::new(&self.tok, self.style, chat, think)
    }
}
