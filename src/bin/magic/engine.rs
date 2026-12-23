//! One face for all kinds of models: the rest of the program never needs to
//! know what is inside.

use std::io;
use std::path::Path;

use crate::draft::Guess;
use crate::gpu::{Dense, Sampling};
use crate::loader::gguf::{GgufFileIndex, scan_gguf};
use crate::qwen4::Qwen4;

pub enum Engine {
    Dense(Box<Dense>),
    Qwen4(Box<Qwen4>),
}

macro_rules! each {
    ($s:expr, $e:ident => $do:expr) => {
        match $s {
            Engine::Dense($e) => $do,
            Engine::Qwen4($e) => $do,
        }
    };
}

fn is_qwen4(idx: &GgufFileIndex) -> bool {
    idx.architecture() == Some("qwen4exp")
}

impl Engine {
    /// Can this engine run the model?  Says why not.
    pub fn supports(idx: &GgufFileIndex) -> Result<(), String> {
        if is_qwen4(idx) { Qwen4::supports(idx) } else { Dense::supports(idx) }
    }

    pub fn load(path: &Path, ctx: usize, drafter: Option<&Path>) -> io::Result<Engine> {
        if is_qwen4(&scan_gguf(path)?) {
            return Ok(Engine::Qwen4(Box::new(Qwen4::load(path, ctx)?)));
        }
        Ok(Engine::Dense(Box::new(Dense::load(path, ctx, drafter)?)))
    }

    /// Longest text in tokens.
    pub fn ctx(&self) -> usize {
        each!(self, e => e.ctx)
    }

    pub fn weight_bytes(&self) -> u64 {
        each!(self, e => e.weight_bytes)
    }

    pub fn gpu_name(&self) -> &str {
        each!(self, e => e.gpu_name())
    }

    pub fn vram_used(&self) -> u64 {
        each!(self, e => e.vram_used())
    }

    pub fn has_drafter(&self) -> bool {
        each!(self, e => e.has_drafter())
    }

    /// Runs a tree of rows after the committed text and returns the model's
    /// next token after each row.  `parents[i]` is an earlier row or `ROOT`.
    /// Nothing is committed: call `commit` with the rows to keep, first.
    pub fn forward(&mut self, tokens: &[u32], parents: &[usize], sm: Sampling) -> io::Result<Vec<u32>> {
        each!(self, e => e.forward(tokens, parents, sm))
    }

    /// Runs a plain chain of tokens after the committed text and keeps it.
    /// Returns the model's next token after each one.
    pub fn feed(&mut self, tokens: &[u32], sm: Sampling) -> io::Result<Vec<u32>> {
        each!(self, e => e.feed(tokens, sm))
    }

    /// The drafter's guesses for what follows `pending`, the token after the
    /// committed text.  None without a drafter.
    /// Call once, after the pass times have been measured.
    pub fn warm(&self) -> io::Result<()> {
        match self {
            Engine::Dense(_) => Ok(()),
            Engine::Qwen4(e) => e.warm(),
        }
    }

    pub fn draft(&mut self, pending: u32) -> io::Result<Option<Guess>> {
        each!(self, e => e.draft(pending))
    }

    /// Keep `rows` of the last pass, in this order, as part of the text.
    pub fn commit(&mut self, tokens: &[u32], rows: &[usize]) {
        each!(self, e => e.commit(tokens, rows))
    }

    /// GPU time per kind of step in ms for a `t`-row pass over the inputs of
    /// the last pass: (step, count, ms), slowest first.
    pub fn profile(&self, t: usize) -> io::Result<Vec<(&'static str, usize, f64)>> {
        each!(self, e => e.profile(t))
    }

    /// Rows that cost the same as one.
    pub fn batch(&self) -> usize {
        each!(self, e => e.batch())
    }

    pub fn text(&self) -> &[u32] {
        each!(self, e => e.text())
    }

    /// Forget everything after the first `n` tokens.
    pub fn truncate(&mut self, n: usize) -> io::Result<()> {
        each!(self, e => e.truncate(n))
    }
}
