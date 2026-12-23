//! Qwen4 (`qwen4exp`): four parallel streams of text, 30 layers with a memory
//! of fixed size (gated delta nets), 10 with full attention, 256 experts per
//! layer of which a token uses 8, and a table of what the last 2 and 3 tokens
//! mean that stays in its file.
//!
//! A pass takes a tree of rows like the dense models do.  Layers with a memory
//! read their state once per pass; rows that are kept go into it at the start
//! of the next pass, when it is known which ones those are.
//!
//! `load` reads the file, `steps` records the pass, `ngram` is the table,
//! `turn` says where a token stands and `mtp` is the layer that guesses.

mod load;
mod mtp;
mod ngram;
mod steps;
mod turn;
#[cfg(test)]
mod tests;

use std::io;
use std::sync::Arc;

use rayon::prelude::*;

use super::{Facts, Family, Model, Recorded};
use crate::gpu::{Answers, Buf, Cmd, Gpu, Mat, Pass, Pipes, Place, Slots};
use crate::guess::Draft;
use crate::rows::{MAX_ROWS, ROOT, Sampling, chain};
use crate::vision::{Album, View};
use crate::weights::{Raw, invalid};

use mtp::Guesser;
use ngram::Ngram;
use turn::Turns;

pub const FAMILY: Family = Family { names: &["qwen4exp"], supports: load::supports, sees: true, load: |p| Ok(Box::new(Qwen4::load(p)?)) };

/// Parallel streams; fixed in the shaders.
const S: usize = 4;
/// Middle of the gate that mixes the streams.
const LOW: usize = 256;
/// Room for the middle and one share per stream, in whole groups of 64.
const LOW_STRIDE: usize = 320;
/// Values per delta-net head; fixed in the shaders.
const HEAD: usize = 128;
const EXPERTS: usize = 256;
/// Experts a token uses; fixed in the shaders.
const USED: usize = 8;
/// Tokens back that a layer may look at: three steps of three.
const BACK: usize = 9;
/// Up to this many positions a row attends to all of the text, beyond it to
/// the best blocks of `BLOCK` tokens (index.comp).
const DENSE: usize = 2048;
const BLOCK: usize = 4;
/// Queries per token that choose the blocks, and their size.
const SCOUTS: usize = 4;
const SCOUT: usize = 128;
const SNAPS: usize = 4;
/// Slots for what a row leaves to later ones: this pass, the rows of the last
/// pass, and the history of the text and of every snapshot.
const POOL: usize = 2 * MAX_ROWS + BACK * (SNAPS + 1);

// Word offsets inside the `Past` buffer of past.glsl.
const KEEP: usize = 4;
const OWN: usize = KEEP + MAX_ROWS;
const PARENT: usize = OWN + MAX_ROWS;
const DEPTH: usize = PARENT + MAX_ROWS;
const PATH: usize = DEPTH + MAX_ROWS;
const BACKS: usize = PATH + MAX_ROWS * MAX_ROWS;
const PAST_WORDS: usize = BACKS + MAX_ROWS * BACK;
/// Marks a row of the same pass in `back`.
const ROW: u32 = 0x10000;
const NONE: u32 = u32::MAX;

/// How the streams become the one input of a step.
struct Mix {
    norm: Buf,
    down: Mat,
    up: Mat,
}

enum Body {
    /// Gated delta net.
    Delta { qkvz: Mat, gates: Mat, filter: Buf, norm: Buf, out: Mat, raw: Buf, kv: Buf, state: u64 },
    Full { qkvg: Mat, norms: Buf, out: Mat, k: Buf, v: Buf, index: Option<Index> },
}

/// How a layer with full attention finds the parts of a long text it needs.
struct Index {
    /// queries, then the key
    proj: Buf,
    norms: Buf,
    /// The addresses of the keys of tokens and of blocks.
    keys: Buf,
    _tokens: Buf,
    _blocks: Buf,
}

struct Layer {
    before_body: Mix,
    body: Body,
    before_ffn: Mix,
    router: Buf,
    first: Mat,
    second: Mat,
    shared_first: Mat,
    shared_second: Mat,
}

/// State of all delta nets after the first `at` tokens.
struct Snap {
    at: usize,
    trail: Vec<u32>,
    state: Buf,
}

struct Sizes {
    d: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    ffn: usize,
    nk: usize,
    nv: usize,
    eps: f32,
}

struct Qwen4 {
    gpu: Gpu,
    s: Sizes,
    embd: Raw,
    turns: Turns,
    album: Album,
    layers: Vec<Layer>,
    ngram: Ngram,
    last: Mix,
    head: Mat,
    p: Pipes,
    e: steps::Extra,
    w: steps::Work,
    pass: Pass,
    answers: Answers,
    guesser: Option<Guesser>,
    state: Buf,
    state_cmd: Cmd,
    snaps: Vec<Snap>,
    /// by rows, and whether the draw is limited
    cmds: Recorded<(usize, bool)>,
    text: Vec<u32>,
    slots: Slots,
    /// slots of the last tokens of the text: all that are not in the state
    /// yet and `BACK` before them
    trail: Vec<u32>,
    /// tokens of the text that are in the state
    folded: usize,
    /// slots of the rows of the last pass
    own: Vec<u32>,
    want_snap: bool,
    ctx: usize,
    weight_bytes: u64,
}

impl Qwen4 {
    /// Slots no kept row needs any more.
    fn spare(&self, n: usize) -> Vec<u32> {
        let busy = |s: &u32| self.trail.contains(s) || self.snaps.iter().any(|p| p.trail.contains(s));
        (0..POOL as u32).filter(|s| !busy(s)).take(n).collect()
    }

    /// Copies the state to or from `snap`; None empties it.
    fn restore(&mut self, snap: Option<usize>) -> io::Result<()> {
        let c = &self.state_cmd;
        self.gpu.begin(c)?;
        match snap {
            Some(i) => self.gpu.copy(c, &self.snaps[i].state, 0, &self.state, 0, self.state.size),
            None => self.gpu.zero(c, &self.state),
        }
        self.gpu.end(c)?;
        self.gpu.run(c)?;
        (self.folded, self.trail) = snap.map_or((0, Vec::new()), |i| (self.snaps[i].at, self.snaps[i].trail.clone()));
        Ok(())
    }

    /// Remembers the state, so the text can be cut here later.
    fn snap(&mut self) -> io::Result<()> {
        if self.folded == 0 || self.snaps.iter().any(|s| s.at == self.folded) {
            return Ok(());
        }
        let state = if self.snaps.len() == SNAPS { self.snaps.remove(0).state } else { self.gpu.buffer(self.state.size, Place::Vram)? };
        let c = &self.state_cmd;
        self.gpu.begin(c)?;
        self.gpu.copy(c, &self.state, 0, &state, 0, state.size);
        self.gpu.end(c)?;
        self.gpu.run(c)?;
        self.snaps.push(Snap { at: self.folded, trail: self.trail.clone(), state });
        Ok(())
    }

    /// Writes down which rows of the last pass go into the state, and where
    /// each new row finds the ones before it.  Returns the rows' slots.
    fn hand_on(&self, parents: &[usize], paths: &[Vec<u32>]) -> Vec<u32> {
        let own = self.spare(parents.len());
        assert!(own.len() == parents.len(), "a slot for every row");
        let ps = self.w.past.slice::<u32>();
        let new = &self.trail[self.trail.len() - (self.text.len() - self.folded)..];
        ps[0] = new.len() as u32;
        ps[KEEP..][..new.len()].copy_from_slice(new);
        ps[OWN..][..own.len()].copy_from_slice(&own);
        for (i, (&parent, path)) in parents.iter().zip(paths).enumerate() {
            ps[PARENT + i] = if parent == ROOT { NONE } else { parent as u32 };
            ps[DEPTH + i] = path.len() as u32;
            ps[PATH + i * MAX_ROWS..][..path.len()].copy_from_slice(path);
            let before = path.iter().rev().map(|&r| r | ROW).chain(self.trail.iter().rev().copied()).chain(std::iter::repeat(NONE));
            ps[BACKS + i * BACK..][..BACK].iter_mut().zip(before).for_each(|(to, from)| *to = from);
        }
        own
    }

    /// What stands at `place`: the token, or its part of a picture.
    fn meaning(&self, place: usize, token: u32, out: &mut [f32]) -> io::Result<()> {
        match self.album.vector(place) {
            Some(v) => out.copy_from_slice(v),
            None => self.embd.token(token, out)?,
        }
        Ok(())
    }

    /// Puts what the tokens and the n-grams they end mean into GPU memory.
    fn look_up(&self, tokens: &[u32], paths: &[Vec<u32>]) -> io::Result<()> {
        let (d, table) = (self.s.d, &self.ngram.table);
        let mut grams = Vec::new();
        for (&tok, path) in tokens.iter().zip(paths) {
            let mut words = path.iter().rev().map(|&r| tokens[r as usize]).chain(self.text.iter().rev().copied());
            grams.extend(self.ngram.rows(tok, [words.next(), words.next()]));
        }
        let mut meant = vec![0f32; tokens.len() * d];
        meant.par_chunks_mut(table.cols).zip(&grams).try_for_each(|(to, &row)| table.read(row, to))?;
        self.w.table.slice::<f32>()[..meant.len()].copy_from_slice(&meant);
        let mut row = vec![0f32; d];
        for (i, (to, &tok)) in self.w.x.slice::<f32>().chunks_exact_mut(S * d).zip(tokens).enumerate() {
            self.meaning(self.text.len() + paths[i].len(), tok, &mut row)?;
            to.chunks_exact_mut(d).for_each(|to| to.copy_from_slice(&row));
        }
        Ok(())
    }
}

impl Model for Qwen4 {
    fn facts(&self) -> Facts {
        Facts { ctx: self.ctx, weight_bytes: self.weight_bytes, batch: 1, drafts: self.guesser.is_some(), rewinds: false }
    }

    fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    fn text(&self) -> &[u32] {
        &self.text
    }

    fn forward(&mut self, tokens: &[u32], parents: &[usize], sm: Sampling) -> io::Result<Vec<u32>> {
        let t = tokens.len();
        assert!((1..=MAX_ROWS).contains(&t) && parents.len() == t);
        let past = self.text.len();
        if past + t > self.ctx {
            return Err(io::Error::other("context is full"));
        }
        self.turns.reach(&self.album, past + t);
        if let Some(mut g) = self.guesser.take() {
            let seen = if g.shown || g.due.is_empty() { Ok(0) } else { self.catch_up(&mut g, tokens[0], false) };
            // the pass overwrites what these rows left in the streams
            g.due.clear();
            self.guesser = Some(g);
            seen?;
        }
        self.pass.write(past, sm, (1.0, 0.0), &self.slots.rows(parents));
        // the rows before each one
        let mut paths: Vec<Vec<u32>> = Vec::with_capacity(t);
        for &p in parents {
            paths.push(if p == ROOT { Vec::new() } else { [&paths[p][..], &[p as u32]].concat() });
        }
        let own = self.hand_on(parents, &paths);
        self.look_up(tokens, &paths)?;
        let key = (t, sm.limited());
        if !self.cmds.contains_key(&key) {
            self.cmds.insert(key, self.record(key, None)?);
        }
        self.gpu.run(&self.cmds[&key])?;
        // the state now holds the whole text; running the pass again must not
        // add the last rows twice
        self.w.past.slice::<u32>()[0] = 0;
        self.folded = past;
        self.trail.drain(..self.trail.len().saturating_sub(BACK));
        self.own = own;
        if self.want_snap {
            self.want_snap = false;
            self.snap()?;
        }
        Ok(self.answers.read(t))
    }

    fn commit(&mut self, tokens: &[u32], rows: &[usize]) {
        let at = self.text.len();
        let keep = self.slots.commit(rows);
        self.pass.keep(at, &keep);
        if let Some(g) = &mut self.guesser {
            g.pass.keep(at, &keep);
            g.due = rows.to_vec();
            g.shown = false;
        }
        self.trail.extend(rows.iter().map(|&r| self.own[r]));
        self.text.extend(rows.iter().map(|&r| tokens[r]));
    }

    /// The state cannot go back, so it starts again from the last snapshot
    /// before that.
    fn truncate(&mut self, n: usize) -> io::Result<()> {
        // first of all: a picture may be here whose tokens never came
        if let Some(at) = self.album.truncate(n) {
            self.turns.wrong_from(at);
        }
        if n >= self.text.len() {
            return Ok(());
        }
        let gone = self.text.len() - n;
        if let Some(g) = &mut self.guesser {
            g.due.truncate(g.due.len().saturating_sub(gone));
            g.shown = false;
        }
        let mut again = Vec::new();
        let keep = if n >= self.folded {
            self.trail.truncate(self.trail.len() - gone);
            n
        } else {
            for i in (0..self.snaps.len()).rev().filter(|&i| self.snaps[i].at > n).collect::<Vec<_>>() {
                let s = self.snaps.remove(i);
                self.gpu.free(s.state);
            }
            let best = (0..self.snaps.len()).max_by_key(|&i| self.snaps[i].at);
            self.restore(best)?;
            if let Some(g) = &mut self.guesser {
                g.due.clear();
            }
            again = self.text[self.folded..n].to_vec();
            self.folded
        };
        self.text.truncate(keep);
        self.slots.truncate(keep);
        self.want_snap = false;
        for ch in again.chunks(MAX_ROWS) {
            self.forward(ch, &chain(ch.len()), Sampling::default())?;
            self.commit(ch, &(0..ch.len()).collect::<Vec<_>>());
        }
        Ok(())
    }

    fn album(&self) -> Option<&Album> {
        Some(&self.album)
    }

    fn see(&mut self, at: usize, view: Arc<View>) -> io::Result<()> {
        if at < self.text.len() || view.tokens() == 0 || view.vectors.len() != view.tokens() * self.s.d {
            return Err(invalid("the picture does not fit the model"));
        }
        self.turns.wrong_from(at);
        self.album.put(at, view);
        Ok(())
    }

    fn draft(&mut self, pending: u32, sm: Sampling) -> io::Result<Option<Draft>> {
        let Some(mut g) = self.guesser.take_if(|g| !g.due.is_empty()) else { return Ok(None) };
        self.turns.reach(&self.album, self.text.len() + MAX_ROWS);
        let tree = self.guess(&mut g, pending, sm);
        self.guesser = Some(g);
        Ok(Some(Draft::Tree(tree?)))
    }

    fn remember(&mut self) {
        self.want_snap = true;
    }

    fn warm(&self) -> io::Result<()> {
        self.ngram.table.warm()
    }

    fn stamped(&self, t: usize, stamps: &mut Vec<&'static str>) -> io::Result<Cmd> {
        self.record((t, false), Some(stamps))
    }
}
