//! Qwen4 (`qwen4exp`): four parallel streams of text, 30 layers with a memory
//! of fixed size (gated delta nets), 10 with full attention, 256 experts per
//! layer of which a token uses 8, and a table of what the last 2 and 3 tokens
//! mean that stays in its file.
//!
//! A pass takes a tree of rows like the dense models do.  Layers with a memory
//! read their state once per pass; rows that are kept go into it at the start
//! of the next pass, when it is known which ones those are.
//!
//! `qwen35` is its plain relative: one stream, a dense feed-forward instead of
//! the experts, no table.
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

use super::kept::{Group, Snapped};
use super::park::{self, Parked};
use super::{Copied, Facts, Family, Model, Recorded, Saved, Shelf};
use crate::gpu::{Answers, Buf, Cmd, Far, Gpu, Mat, Pass, Pipes, Place, Slots, Tall};
use crate::guess::Draft;
use crate::mem;
use crate::rows::{MAX_ROWS, PLACES, ROOT, Said, Sampling, Start, WIDE_ROWS, chain, walk};
use crate::vision::{Album, View};
use crate::weights::{Raw, invalid};

use mtp::Guesser;
use ngram::Ngram;
use turn::Turns;

pub const FAMILY: Family = Family { names: &["qwen4exp"], supports: load::supports, sees: true, own_layer: true, load: |p| Ok(Box::new(Qwen4::load(p)?)) };

/// The same without streams and experts; it cannot see yet.
pub const DENSE_FAMILY: Family = Family { names: &["qwen35"], supports: load::supports, sees: false, own_layer: true, load: |p| Ok(Box::new(Qwen4::load(p)?)) };

/// Parallel streams; fixed in the shaders.
const S: usize = 4;
/// Values per delta-net head; fixed in the shaders.
const HEAD: usize = 128;
/// Experts per layer, and how many a token uses, that the buffers of the
/// shaders have room for.
const EXPERTS: usize = 512;
const USED: usize = 16;
/// Tokens back that a layer may look at: three steps of three.
const BACK: usize = 9;
/// Up to this many positions a row attends to all of the text, beyond it to
/// the best blocks of `BLOCK` tokens (index.comp).
const DENSE: usize = 2048;
const BLOCK: usize = 4;
/// Queries per token that choose the blocks, and their size.
const SCOUTS: usize = 4;
const SCOUT: usize = 128;
/// States kept to go back to.
const SNAPS: usize = 8;
/// Slots for what a row leaves to later ones: this pass, the rows of the last
/// pass, and the history of the text.
const POOL: usize = 2 * MAX_ROWS + BACK;

// Word offsets inside the `Past` buffer of past.glsl.
const STAY: usize = 1;
const KEEP: usize = 4;
const OWN: usize = KEEP + MAX_ROWS;
const ORDER: usize = OWN + MAX_ROWS;
const FROM: usize = ORDER + MAX_ROWS;
const SAVE: usize = FROM + MAX_ROWS;
const BACKS: usize = SAVE + MAX_ROWS;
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

/// The small matrix of a delta net's two rates.
enum Gates {
    Packed(Mat),
    /// f32 as in the file
    Loose(Buf),
}

enum Body {
    /// Gated delta net.
    Delta { qkvz: Tall, gates: Gates, filter: Buf, norm: Buf, out: Mat, raw: Buf, kv: Buf, state: u64 },
    Full { qkvg: Tall, norms: Buf, out: Mat, k: Buf, v: Buf, index: Option<Index> },
}

/// How a layer with full attention finds the parts of a long text it needs.
struct Index {
    /// queries, then the key
    proj: Buf,
    norms: Buf,
    /// The addresses of the keys of tokens and of blocks.
    keys: Buf,
    tokens: Buf,
    blocks: Buf,
}

/// What stands before a body or a feed-forward and makes its input.
enum Before {
    /// the mix of the parallel streams
    Mix(Box<Mix>),
    /// one stream: the last result is added if there is one, then
    /// rmsnorm times this
    Norm(Buf),
}

/// The feed-forward of a layer.
enum Net {
    Experts(Box<Experts>),
    /// gate and up in one matrix, then down
    Dense { pair: Mat, down: Mat },
}

struct Experts {
    router: Buf,
    first: Mat,
    second: Mat,
    shared_first: Tall,
    shared_second: Mat,
    /// some of the experts; `first` and `second` have all others then, in
    /// system memory
    held: Option<Held>,
}

/// How many experts of a layer the GPU holds, and for how many of these there is
/// a copy in system memory, next to all others.
#[derive(Clone, Copy)]
struct Room {
    slots: usize,
    copies: usize,
}

/// The experts of a layer that were used last, on the GPU (held.glsl).
struct Held {
    room: Room,
    /// what held.glsl describes
    book: Buf,
    first: Buf,
    second: Buf,
}

struct Layer {
    before_body: Before,
    body: Body,
    before_ffn: Before,
    net: Net,
}

/// What a pass goes on from after the first `at` tokens, in system memory: the
/// state, then room for `BACK` rows of every history, of which `rows` are
/// used.  It points at no slot.
struct Snap {
    at: usize,
    rows: usize,
    buf: Buf,
}

/// Frees the buffer of a snapshot if nothing else holds it.
fn release(gpu: &Gpu, snap: Arc<Snap>) {
    if let Some(s) = Arc::into_inner(snap) {
        gpu.free(s.buf);
    }
}

/// What a parked text goes on with besides the caches.
struct Aside {
    slots: Slots,
    snaps: Vec<Arc<Snap>>,
    pictures: Album,
}

/// Bytes a parked text holds, its snapshots of `snap` bytes counted in full
/// though some are shared.
fn held(p: &Parked<Aside>, snap: u64) -> u64 {
    p.bytes() + p.rest.snaps.len() as u64 * snap + p.rest.pictures.bytes()
}

/// What `truncate(n)` leaves of `len` tokens, the first `folded` of them in the
/// state: a cut below that goes back to a snapshot, or to nothing.
fn cut_to(len: usize, folded: usize, snaps: impl Iterator<Item = usize>, n: usize) -> usize {
    match n >= folded {
        true => n.min(len),
        false => snaps.filter(|&at| at <= n).max().unwrap_or(0),
    }
}

/// Tokens that are read again in no time.
const FEW: usize = 1024;

/// Is a copy of `len` tokens, a start of a text with these snapshots, worth
/// next to nothing beside a copy of that text?  Not if the longer one can no
/// longer go back to about there.
fn replaces(folded: usize, snaps: impl Iterator<Item = usize>, len: usize) -> bool {
    cut_to(folded, folded, snaps, len) + FEW >= len
}

/// Where these snapshots are.
fn places(snaps: &[Arc<Snap>]) -> impl Iterator<Item = usize> {
    snaps.iter().map(|s| s.at)
}

/// Which of the snapshots at these places, oldest first and at least three, is
/// missed least: never one of the two newest, else the one whose hole is
/// smallest compared with its distance from the newest.  `FEW` is added to that
/// distance: a cut that near costs a second of reading either way, and without
/// it the places crowd at the end and none is left far back.  What a cut to one
/// of the places `held` goes back to stays, unless that is all of them.
fn dispensable(ats: &[usize], held: &[usize]) -> usize {
    let end = ats[ats.len() - 1];
    let cost = |i: usize| (ats[i + 1] - i.checked_sub(1).map_or(0, |b| ats[b])) as f64 / (end - ats[i] + FEW) as f64;
    let stays = |i: usize| held.iter().any(|&n| ats[i] <= n && n < ats[i + 1]);
    (0..ats.len() - 2).min_by(|&a, &b| stays(a).cmp(&stays(b)).then(cost(a).total_cmp(&cost(b)))).expect("three or more")
}

struct Sizes {
    /// `S`, or 1 for `qwen35`, which also has a dense feed-forward
    streams: usize,
    d: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    ffn: usize,
    nk: usize,
    nv: usize,
    /// middle of the gate that mixes the streams
    low: usize,
    /// experts per layer, and how many of them a token uses
    experts: usize,
    used: usize,
    eps: f32,
}

impl Sizes {
    /// Room for the middle and one share per stream, in whole groups of 64.
    fn low_stride(&self) -> usize {
        (self.low + S).next_multiple_of(64)
    }

    /// Room for the scores of the experts and the gate of the shared one.
    fn scores(&self) -> usize {
        (self.experts + 1).next_multiple_of(64)
    }

    /// Rows that the experts of a pass over a crowd take at most: in batches of
    /// 16, of which one per expert may not be full.
    fn crowd(&self) -> usize {
        WIDE_ROWS * self.used + 16 * self.experts
    }

    /// Columns of the matrix after a feed-forward: whole blocks of 256, zeros
    /// behind the real ones.
    fn wide(&self) -> usize {
        self.ffn.next_multiple_of(256)
    }
}

/// What the tokens of a pass and the n-grams they end mean.
struct Meant {
    grams: Vec<f32>,
    words: Vec<f32>,
}

/// The same for a chain that will probably be read next, looked up while the
/// GPU was busy: right only after `before` (latest first) at place `at`.
struct Ahead {
    at: usize,
    before: [Option<u32>; 2],
    tokens: Vec<u32>,
    meant: Meant,
}

struct Qwen4 {
    gpu: Gpu,
    s: Sizes,
    embd: Raw,
    turns: Turns,
    album: Album,
    layers: Vec<Layer>,
    ngram: Option<Ngram>,
    last: Before,
    head: Mat,
    p: Pipes,
    e: steps::Extra,
    w: steps::Work,
    pass: Pass,
    answers: Answers,
    guesser: Option<Guesser>,
    state: Buf,
    state_cmd: Cmd,
    /// shared with the parked texts
    snaps: Vec<Arc<Snap>>,
    /// other texts, the newest last
    parked: Vec<Parked<Aside>>,
    /// by rows, whether somebody asks what the model says, and as `long` of
    /// `layer`
    cmds: Recorded<(usize, bool, usize)>,
    /// one stream: the older part of a long text runs on the matrix cores
    long: Option<Far>,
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
    /// where other chats leave this text
    held: Vec<usize>,
    /// tokens that will probably follow the next pass
    next: Vec<u32>,
    ahead: Option<Ahead>,
    ctx: usize,
    weight_bytes: u64,
}

impl Qwen4 {
    /// Before a pass of `t` rows after `past` positions: tells the matrix cores
    /// how much of the text they have to read, and says in how many stretches.
    fn reach_far(&self, past: usize, t: usize) -> usize {
        self.long.as_ref().map_or(0, |far| far.prepare(past, 0, t, (self.s.nh, self.s.nkv, self.s.hd)))
    }

    /// Every buffer that keeps something per slot of the `POOL`.
    fn history(&self) -> impl Iterator<Item = &Buf> {
        let deltas = self.layers.iter().filter_map(|l| match &l.body {
            Body::Delta { raw, kv, .. } => Some([raw, kv]),
            _ => None,
        });
        deltas.flatten().chain(self.ngram.iter().map(|n| &n.slots))
    }

    /// Bytes of a snapshot: the state, then `BACK` rows of every history.
    fn snap_bytes(&self) -> u64 {
        self.state.size + self.history().map(|b| b.size / POOL as u64 * BACK as u64).sum::<u64>()
    }

    /// Records the copy of the state and of the history in `slots` into `snap`
    /// (`save`), or back out of it.
    fn exchange(&self, c: &Cmd, snap: &Buf, slots: &[u32], save: bool) {
        let copy = |own: &Buf, at: u64, far: u64, size: u64| {
            if save {
                self.gpu.copy(c, own, at, snap, far, size);
            } else {
                self.gpu.copy(c, snap, far, own, at, size);
            }
        };
        copy(&self.state, 0, 0, self.state.size);
        let mut far = self.state.size;
        for rows in self.history() {
            let row = rows.size / POOL as u64;
            for (i, &slot) in slots.iter().enumerate() {
                copy(rows, slot as u64 * row, far + i as u64 * row, row);
            }
            far += BACK as u64 * row;
        }
    }

    /// Goes back to snapshot `snap`; None empties the state.
    fn restore(&mut self, snap: Option<usize>) -> io::Result<()> {
        // the history comes back in the first slots
        let trail: Vec<u32> = (0..snap.map_or(0, |i| self.snaps[i].rows) as u32).collect();
        let c = &self.state_cmd;
        self.gpu.begin(c)?;
        match snap {
            Some(i) => self.exchange(c, &self.snaps[i].buf, &trail, false),
            None => self.gpu.zero(c, &self.state),
        }
        self.gpu.end(c)?;
        self.gpu.run(c)?;
        (self.folded, self.trail) = (snap.map_or(0, |i| self.snaps[i].at), trail);
        Ok(())
    }

    /// Remembers the state, so the text can be cut here later.
    fn snap(&mut self) -> io::Result<()> {
        if self.folded == 0 || self.snaps.iter().any(|s| s.at == self.folded) {
            return Ok(());
        }
        // the buffer of the one that goes, unless a parked text still has it
        let old = self.surplus(&self.snaps).map(|i| self.snaps.remove(i));
        let snap = self.present(old.and_then(Arc::into_inner).map(|s| s.buf))?;
        self.snaps.push(Arc::new(snap));
        Ok(())
    }

    /// Which of `snaps` has to go before one of the present state joins them.
    fn surplus(&self, snaps: &[Arc<Snap>]) -> Option<usize> {
        (snaps.len() == SNAPS).then(|| dispensable(&places(snaps).chain([self.folded]).collect::<Vec<_>>(), &self.held))
    }

    /// A snapshot of the present state, in `buf` if there is one to use again.
    fn present(&self, buf: Option<Buf>) -> io::Result<Snap> {
        let buf = match buf {
            Some(b) => b,
            None => self.gpu.buffer(self.snap_bytes(), Place::Ram)?,
        };
        // rows after `folded` are not in the state yet
        let trail = &self.trail[..self.trail.len() - (self.text.len() - self.folded)];
        let c = &self.state_cmd;
        let copied = self.gpu.begin(c).and_then(|()| {
            self.exchange(c, &buf, trail, true);
            self.gpu.end(c)?;
            self.gpu.run(c)
        });
        match copied {
            Ok(()) => Ok(Snap { at: self.folded, rows: trail.len(), buf }),
            Err(e) => {
                self.gpu.free(buf);
                Err(e)
            }
        }
    }

    /// Everything that is kept per slot of the text, the guesser's too.
    fn caches(&self) -> Vec<&Buf> {
        let layers = self.layers.iter().chain(self.guesser.as_ref().map(|g| &g.layer));
        let full = layers.filter_map(|l| match &l.body {
            Body::Full { k, v, index, .. } => Some([Some(k), Some(v), index.as_ref().map(|i| &i.tokens), index.as_ref().map(|i| &i.blocks)]),
            _ => None,
        });
        full.flatten().flatten().collect()
    }

    /// Every cache with the bytes of it that a text in `slots` uses.
    fn in_use(&self, slots: &Slots) -> Vec<(&Buf, u64)> {
        self.caches().into_iter().map(|b| (b, b.size / slots.count() as u64 * slots.rows_used() as u64)).collect()
    }

    /// `park` in a system memory of (free, total).  The copy ends where the
    /// state does; the rest is read again.
    fn park_in(&mut self, keep: Option<usize>, memory: (u64, u64)) -> io::Result<()> {
        if self.folded == 0 {
            park::newest(&mut self.parked, keep);
            return Ok(());
        }
        let mut slots = self.slots.clone();
        slots.truncate(self.folded);
        let mut pictures = self.album.clone();
        pictures.truncate(self.folded);
        let snap = self.snap_bytes();
        // the present text takes new snapshots while the copy holds these
        let need = self.in_use(&slots).iter().map(|c| c.1).sum::<u64>() + SNAPS as u64 * snap + pictures.bytes();
        let (now, album) = (&self.text[..self.folded], &self.album);
        let replaces = |old: &Parked<Aside>| now.starts_with(&old.text) && replaces(self.folded, places(&self.snaps), old.text.len()) && album.keys().take_while(|k| k.0 < old.text.len()).eq(old.rest.pictures.keys());
        let Some(gone) = park::room(&mut self.parked, keep, memory, need, replaces, |p| held(p, snap)) else { return Ok(()) };
        for old in gone {
            old.free(&self.gpu).snaps.into_iter().for_each(|s| release(&self.gpu, s));
        }
        let from = self.in_use(&slots);
        let text = self.text[..self.folded].to_vec();
        let snaps = self.snaps_to_end()?;
        let end = snaps.last().cloned();
        let aside = Aside { slots: slots.clone(), snaps, pictures };
        let saved = Parked::save(&self.gpu, &self.state_cmd, text, aside, &from);
        // frees it if the copy failed and nothing else has it
        end.into_iter().for_each(|s| release(&self.gpu, s));
        self.parked.push(saved?);
        Ok(())
    }

    /// The snapshots for a copy of the text, which goes on from one at the end
    /// of the state: taken if there is none, and then the one that is missed
    /// least makes room for it.  The present text keeps all of its own: it may
    /// be cut back to any of them next.  The caller releases the last one.
    fn snaps_to_end(&self) -> io::Result<Vec<Arc<Snap>>> {
        let mut snaps = self.snaps.clone();
        if places(&snaps).all(|at| at != self.folded) {
            let end = Arc::new(self.present(None)?);
            if let Some(i) = self.surplus(&snaps) {
                snaps.remove(i);
            }
            snaps.push(end);
        }
        Ok(snaps)
    }

    /// The snapshots of kept chat `i` up to `left`, in system memory.
    fn recalled(&self, shelf: &Shelf, i: usize, left: usize) -> io::Result<Vec<Arc<Snap>>> {
        let mut snaps: Vec<Arc<Snap>> = Vec::new();
        let mut read = || -> io::Result<()> {
            for (k, s) in shelf.kept.chats[i].head.snaps.iter().enumerate().filter(|s| s.1.at <= left) {
                if s.rows > BACK || snaps.len() == SNAPS {
                    return Err(invalid("a snapshot of the kept chat does not fit the model"));
                }
                let buf = self.gpu.buffer(self.snap_bytes(), Place::Ram)?;
                if let Err(e) = shelf.load_snap(&self.gpu, i, k, &buf) {
                    self.gpu.free(buf);
                    return Err(e);
                }
                snaps.push(Arc::new(Snap { at: s.at, rows: s.rows, buf }));
            }
            Ok(())
        };
        match read() {
            Ok(()) => Ok(snaps),
            Err(e) => {
                snaps.into_iter().for_each(|s| release(&self.gpu, s));
                Err(e)
            }
        }
    }

    /// The rows of `text` are in the caches, in `slots`: the text goes on from
    /// the newest of `snaps`.  Should that fail, none of it is taken.
    fn go_on_from(&mut self, text: Vec<u32>, slots: Slots, snaps: Vec<Arc<Snap>>) -> io::Result<()> {
        for old in std::mem::replace(&mut self.snaps, snaps) {
            release(&self.gpu, old);
        }
        let newest = (0..self.snaps.len()).max_by_key(|&i| self.snaps[i].at);
        if let Err(e) = self.restore(newest) {
            // they belong to a text that is not there
            self.snaps.drain(..).for_each(|s| release(&self.gpu, s));
            return Err(e);
        }
        (self.text, self.slots) = (text, slots);
        self.slots.restore(&self.pass);
        if let Some(g) = &mut self.guesser {
            self.slots.restore(&g.pass);
            g.due.clear();
            g.shown = false;
        }
        self.want_snap = false;
        Ok(())
    }

    /// Writes down which rows of the last pass go into the state, and where
    /// each new row finds the ones before it.  Returns the rows' slots.
    /// `stay`: the state takes the new rows too.  Then there may be several
    /// blocks of them, each as a pass after the one before it.
    fn hand_on(&self, parents: &[usize], paths: &[Vec<u32>], stay: bool) -> Vec<u32> {
        assert!(stay || parents.len() <= MAX_ROWS, "only a chain that stays goes on over blocks");
        let mut trail = self.trail.clone();
        let mut new = self.text.len() - self.folded;
        let mut all = Vec::with_capacity(parents.len());
        for (b, (ps, paths)) in self.w.past.slice::<u32>().chunks_exact_mut(PAST_WORDS).zip(paths.chunks(MAX_ROWS)).enumerate() {
            let own = spare(&trail, paths.len());
            assert!(own.len() == paths.len(), "a slot for every row");
            let first = b * MAX_ROWS;
            let kept = &trail[trail.len() - new..];
            ps[0] = kept.len() as u32;
            ps[STAY] = stay as u32;
            ps[KEEP..][..kept.len()].copy_from_slice(kept);
            ps[OWN..][..own.len()].copy_from_slice(&own);
            if b == 0 {
                visits(ps, &parents[..own.len()]);
            } else {
                visits(ps, &chain(own.len()));
            }
            for (i, path) in paths.iter().enumerate() {
                // of a longer chain, the rows of this block
                let here = &path[first.min(path.len())..];
                let before = here.iter().rev().map(|&r| (r - first as u32) | ROW).chain(trail.iter().rev().copied()).chain(std::iter::repeat(NONE));
                ps[BACKS + i * BACK..][..BACK].iter_mut().zip(before).for_each(|(to, from)| *to = from);
            }
            all.extend(&own);
            if stay {
                trail.extend(own);
                trail.drain(..trail.len().saturating_sub(BACK));
                new = 0;
            }
        }
        all
    }

    /// What stands at `place`: the token, or its part of a picture.
    fn meaning(&self, place: usize, token: u32, out: &mut [f32]) -> io::Result<()> {
        match self.album.vector(place) {
            Some(v) => out.copy_from_slice(v),
            None => self.embd.token(token, out)?,
        }
        Ok(())
    }

    /// What `tokens` mean at place `at` on, after the tokens `before` it, latest
    /// first; `paths`: the rows before each one.
    fn meant(&self, at: usize, before: [Option<u32>; 2], tokens: &[u32], paths: &[Vec<u32>]) -> io::Result<Meant> {
        let d = self.s.d;
        let mut grams = Vec::new();
        if let Some(n) = &self.ngram {
            let mut rows = Vec::new();
            for (&tok, path) in tokens.iter().zip(paths) {
                let mut words = path.iter().rev().map(|&r| Some(tokens[r as usize])).chain(before);
                rows.extend(n.rows(tok, [words.next().flatten(), words.next().flatten()]));
            }
            grams = vec![0f32; tokens.len() * d];
            grams.par_chunks_mut(n.table.cols).zip(&rows).try_for_each(|(to, &row)| n.table.read(row, to))?;
        }
        let mut words = vec![0f32; tokens.len() * d];
        for (i, (to, &tok)) in words.chunks_exact_mut(d).zip(tokens).enumerate() {
            self.meaning(at + paths[i].len(), tok, to)?;
        }
        Ok(Meant { grams, words })
    }

    /// Puts what the tokens and the n-grams they end mean into GPU memory.
    fn look_up(&mut self, tokens: &[u32], paths: &[Vec<u32>]) -> io::Result<()> {
        let (at, before) = (self.text.len(), last_two(&self.text));
        let chain = paths.iter().enumerate().all(|(i, p)| p.len() == i);
        let meant = match self.ahead.take().filter(|a| chain && a.at == at && a.before == before && a.tokens == tokens) {
            Some(a) => a.meant,
            None => self.meant(at, before, tokens, paths)?,
        };
        self.w.table.slice::<f32>()[..meant.grams.len()].copy_from_slice(&meant.grams);
        let (d, streams) = (self.s.d, self.s.streams);
        for (to, row) in self.w.x.slice::<f32>().chunks_exact_mut(streams * d).zip(meant.words.chunks_exact(d)) {
            to.chunks_exact_mut(d).for_each(|to| to.copy_from_slice(row));
        }
        Ok(())
    }

    /// Runs a tree of rows after the text.  `sm`: how to draw what the model
    /// says after each; None: nobody asks.  `stay`: the rows are a chain that
    /// becomes text, so the state takes them too; the caller says so in `folded`.
    fn pass_over(&mut self, tokens: &[u32], parents: &[usize], sm: Option<Sampling>, stay: bool) -> io::Result<()> {
        let t = tokens.len();
        let train = t > MAX_ROWS;
        assert!((1..=WIDE_ROWS).contains(&t) && parents.len() == t && (stay && sm.is_none() || !train));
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
        if train {
            self.pass.chain(past, &(0..t).map(|i| self.slots.of(i)).collect::<Vec<_>>());
        } else {
            self.pass.write(past, sm.unwrap_or_default(), (1.0, 0.0), &self.slots.rows(parents));
        }
        // the rows before each one
        let mut paths: Vec<Vec<u32>> = Vec::with_capacity(t);
        for &p in parents {
            paths.push(if p == ROOT { Vec::new() } else { [&paths[p][..], &[p as u32]].concat() });
        }
        let own = self.hand_on(parents, &paths, stay);
        self.look_up(tokens, &paths)?;
        let key = (t, sm.is_some(), self.reach_far(past, t));
        if !self.cmds.contains_key(&key) {
            self.cmds.insert(key, self.record(key, None)?);
        }
        let done = self.gpu.submit(&self.cmds[&key]).and_then(|()| {
            self.ahead = self.look_ahead(tokens);
            self.gpu.wait(&self.cmds[&key])
        });
        self.next.clear();
        if let Err(e) = done {
            // rows of the text may be in the state by now, or not: nobody
            // goes on from it
            self.folded = past;
            let _ = self.truncate(0);
            if past == 0 {
                // without a text there was nothing to cut
                let _ = self.restore(None);
            }
            return Err(e);
        }
        // the state now holds the whole text; running the pass again must not
        // add the last rows twice
        self.w.past.slice::<u32>().chunks_exact_mut(PAST_WORDS).for_each(|ps| ps[..KEEP].fill(0));
        self.folded = past;
        self.forget_old();
        self.own = own;
        if self.want_snap {
            self.want_snap = false;
            // without it more is read again some day, the answer is the same
            let _ = self.snap();
        }
        Ok(())
    }

    /// Only the last `BACK` rows in the state are still looked at.
    fn forget_old(&mut self) {
        let new = self.text.len() - self.folded;
        self.trail.drain(..self.trail.len().saturating_sub(BACK + new));
    }

    /// Looks up the chain that will probably follow the pass over `tokens`.
    fn look_ahead(&self, tokens: &[u32]) -> Option<Ahead> {
        if self.next.is_empty() {
            return None;
        }
        let (at, before) = (self.text.len() + tokens.len(), last_two(&[&self.text[self.text.len().saturating_sub(2)..], tokens].concat()));
        let paths: Vec<Vec<u32>> = (0..self.next.len() as u32).map(|i| (0..i).collect()).collect();
        // should it fail, the pass itself looks again and says why
        let meant = self.meant(at, before, &self.next, &paths).ok()?;
        Some(Ahead { at, before, tokens: self.next.clone(), meant })
    }
}

/// `n` slots for what rows leave to later ones, none of those in `trail`.
fn spare(trail: &[u32], n: usize) -> Vec<u32> {
    (0..POOL as u32).filter(|s| !trail.contains(s)).take(n).collect()
}

/// Writes into a `Past` in which order a delta net visits the rows.
fn visits(ps: &mut [u32], parents: &[usize]) {
    for (i, v) in walk(parents).into_iter().enumerate() {
        ps[ORDER + i] = v.row as u32;
        ps[FROM + i] = match v.from {
            None => NONE,
            Some(Start::Text) => PLACES as u32,
            Some(Start::Place(k)) => k as u32,
        };
        ps[SAVE + i] = if v.ends { PLACES as u32 } else { v.keep.map_or(NONE, |k| k as u32) };
    }
}

/// The last two tokens of a text, latest first.
fn last_two(text: &[u32]) -> [Option<u32>; 2] {
    let mut back = text.iter().rev().copied();
    [back.next(), back.next()]
}

impl Model for Qwen4 {
    fn facts(&self) -> Facts {
        Facts { ctx: self.ctx, weight_bytes: self.weight_bytes, batch: 1, drafts: self.guesser.is_some(), rewinds: false, fetches: self.layers.iter().any(|l| matches!(&l.net, Net::Experts(e) if e.held.is_some())) }
    }

    fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    fn text(&self) -> &[u32] {
        &self.text
    }

    fn forward(&mut self, tokens: &[u32], parents: &[usize], sm: Sampling) -> io::Result<Vec<u32>> {
        self.pass_over(tokens, parents, Some(sm), false)?;
        Ok(self.answers.read(tokens.len()))
    }

    fn list(&self, row: usize) -> &[Said] {
        self.answers.list(row)
    }

    fn widest(&self) -> usize {
        // see `swallow`: such rows do not go into the state yet
        if self.want_snap && self.folded < self.text.len() { MAX_ROWS } else { WIDE_ROWS }
    }

    fn swallow(&mut self, tokens: &[u32]) -> io::Result<()> {
        if self.want_snap && self.folded == self.text.len() {
            self.want_snap = false;
            // without it more is read again some day, the answer is the same
            let _ = self.snap();
        }
        // a snapshot that is still wanted stands before these rows, while the
        // state lacks the ones of the last pass: they have to wait
        let stay = !self.want_snap;
        self.pass_over(tokens, &chain(tokens.len()), None, stay)?;
        self.commit(tokens, &(0..tokens.len()).collect::<Vec<_>>());
        if stay {
            self.folded = self.text.len();
            self.forget_old();
        }
        Ok(())
    }

    fn expect(&mut self, tokens: &[u32]) {
        self.next = tokens.to_vec();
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
    fn truncate(&mut self, mut n: usize) -> io::Result<()> {
        self.ahead = None;
        if n < self.text.len() {
            let gone = self.text.len() - n;
            if let Some(g) = &mut self.guesser {
                g.due.truncate(g.due.len().saturating_sub(gone));
                g.shown = false;
            }
            if n >= self.folded {
                self.trail.truncate(self.trail.len() - gone);
            } else {
                for i in (0..self.snaps.len()).rev().filter(|&i| self.snaps[i].at > n).collect::<Vec<_>>() {
                    release(&self.gpu, self.snaps.remove(i));
                }
                let best = (0..self.snaps.len()).max_by_key(|&i| self.snaps[i].at);
                self.restore(best)?;
                if let Some(g) = &mut self.guesser {
                    g.due.clear();
                }
                n = self.folded;
            }
            self.text.truncate(n);
            self.slots.truncate(n);
            self.want_snap = false;
        }
        // pictures after what is left go, also ones whose tokens never came
        if let Some(at) = self.album.truncate(n) {
            self.turns.wrong_from(at);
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
        self.ahead = None;
        self.turns.wrong_from(at);
        self.album.put(at, view);
        Ok(())
    }

    fn park(&mut self, keep: Option<usize>) -> io::Result<()> {
        self.park_in(keep, mem::system(self.gpu.ram_free()))
    }

    fn parked(&self) -> Vec<Copied<'_>> {
        self.parked.iter().map(|p| (&p.text[..], p.rest.pictures.keys().collect())).collect()
    }

    fn left(&self, copy: Option<usize>, n: usize) -> usize {
        match copy.map(|i| &self.parked[i]) {
            None => cut_to(self.text.len(), self.folded, places(&self.snaps), n),
            // all of a copy is in its state
            Some(p) => cut_to(p.text.len(), p.text.len(), places(&p.rest.snaps), n),
        }
    }

    fn resume(&mut self, i: usize) -> io::Result<()> {
        // should a copy fail, no text is left, rather than a broken one
        self.truncate(0)?;
        let p = &self.parked[i];
        p.load(&self.gpu, &self.state_cmd, &self.caches())?;
        let (text, slots, pictures) = (p.text.clone(), p.rest.slots.clone(), p.rest.pictures.clone());
        let snaps = p.rest.snaps.clone();
        self.go_on_from(text, slots, snaps)?;
        self.album = pictures;
        // `truncate` has seen to the pictures of the text that went
        if let Some((at, _)) = self.album.keys().next() {
            self.turns.wrong_from(at);
        }
        let p = self.parked.remove(i);
        self.parked.push(p);
        Ok(())
    }

    fn keep(&mut self, shelf: &mut Shelf, stop: &mut dyn FnMut() -> bool) -> io::Result<Saved> {
        // what a picture is called is different in every run
        if self.folded == 0 || self.album.keys().any(|k| k.0 < self.folded) {
            return Ok(Saved::Unfit);
        }
        let mut slots = self.slots.clone();
        slots.truncate(self.folded);
        let snaps = self.snaps_to_end()?;
        let end = snaps.last().cloned();
        let snapped: Vec<Snapped> = snaps.iter().map(|s| Snapped { at: s.at, rows: s.rows, buf: &s.buf }).collect();
        let group = [Group { slots: &slots, caches: self.caches() }];
        let saved = shelf.save(&self.gpu, &self.text[..self.folded], &group, &snapped, stop);
        drop(snapped);
        drop(snaps);
        end.into_iter().for_each(|s| release(&self.gpu, s));
        saved
    }

    fn recall(&mut self, shelf: &Shelf, i: usize, n: usize) -> io::Result<()> {
        // should anything fail, no text is left, rather than a broken one
        self.truncate(0)?;
        let none = || invalid("the kept chat has nothing to go on from");
        let head = &shelf.kept.chats.get(i).ok_or_else(none)?.head;
        let left = head.left(n);
        let places = head.slots.first().filter(|_| left > 0).ok_or_else(none)?;
        let mut slots = self.slots.again(places.from, places.used.clone()).ok_or_else(none)?;
        shelf.load(&self.gpu, i, left, &[Group { slots: &slots, caches: self.caches() }])?;
        if !slots.truncate(left) {
            return Err(none());
        }
        let snaps = self.recalled(shelf, i, left)?;
        self.go_on_from(head.text[..left].to_vec(), slots, snaps)
    }

    fn priced(&mut self, dearer: f64) {
        if let Some(g) = &mut self.guesser {
            g.follow = mtp::least(dearer);
        }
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

    fn hold(&mut self, places: Vec<usize>) {
        self.held = places;
    }

    fn warm(&self) -> io::Result<()> {
        self.ngram.as_ref().map_or(Ok(()), |n| n.table.warm())
    }

    fn moved(&self) -> Option<[u64; 3]> {
        let books = self.layers.iter().filter_map(|l| match &l.net {
            Net::Experts(e) => e.held.as_ref().map(|h| &h.book),
            Net::Dense { .. } => None,
        });
        books.map(|b| std::array::from_fn(|i| std::mem::take(&mut b.slice::<u32>()[5 + i]) as u64)).reduce(|a: [u64; 3], b| std::array::from_fn(|i| a[i] + b[i]))
    }

    fn stamped(&self, t: usize, stamps: &mut Vec<&'static str>) -> io::Result<Cmd> {
        self.record((t, t <= MAX_ROWS, self.reach_far(self.text.len(), t)), Some(stamps))
    }
}
