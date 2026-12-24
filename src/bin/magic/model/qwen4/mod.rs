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

use super::park::{self, Parked};
use super::{Copied, Facts, Family, Model, Recorded};
use crate::gpu::{Answers, Buf, Cmd, Far, Gpu, Mat, Pass, Pipes, Place, Slots, Tall};
use crate::guess::Draft;
use crate::mem;
use crate::rows::{MAX_ROWS, ROOT, Sampling};
use crate::vision::{Album, View};
use crate::weights::{Raw, invalid};

use mtp::Guesser;
use ngram::Ngram;
use turn::Turns;

pub const FAMILY: Family = Family { names: &["qwen4exp"], supports: load::supports, sees: true, load: |p| Ok(Box::new(Qwen4::load(p)?)) };

/// The same without streams and experts; it cannot see yet.
pub const DENSE_FAMILY: Family = Family { names: &["qwen35"], supports: load::supports, sees: false, load: |p| Ok(Box::new(Qwen4::load(p)?)) };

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
/// States kept to go back to.
const SNAPS: usize = 8;
/// Slots for what a row leaves to later ones: this pass, the rows of the last
/// pass, and the history of the text.
const POOL: usize = 2 * MAX_ROWS + BACK;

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
    Delta { qkvz: Tall, gates: Mat, filter: Buf, norm: Buf, out: Mat, raw: Buf, kv: Buf, state: u64 },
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
    Mix(Mix),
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
    shared_first: Mat,
    shared_second: Mat,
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
fn cut_to(len: usize, folded: usize, snaps: &[Arc<Snap>], n: usize) -> usize {
    match n >= folded {
        true => n.min(len),
        false => snaps.iter().map(|s| s.at).filter(|&at| at <= n).max().unwrap_or(0),
    }
}

/// Which of the snapshots at these places, oldest first and at least three, is
/// missed least: never one of the two newest, else the one whose hole is
/// smallest compared with its distance from the newest.
fn dispensable(ats: &[usize]) -> usize {
    let end = ats[ats.len() - 1];
    let cost = |i: usize| (ats[i + 1] - i.checked_sub(1).map_or(0, |b| ats[b])) as f64 / (end - ats[i]) as f64;
    (0..ats.len() - 2).min_by(|&a, &b| cost(a).total_cmp(&cost(b))).expect("three or more")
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
    eps: f32,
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
    /// by rows, whether the draw is limited and the text long
    cmds: Recorded<(usize, bool, bool)>,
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
    ctx: usize,
    weight_bytes: u64,
}

impl Qwen4 {
    fn is_long(&self, past: usize) -> bool {
        self.long.is_some() && Far::useful(past)
    }

    /// Before a pass of `t` rows after `past` positions: whether the matrix
    /// cores take part, and if so how much they have to do.
    fn reach_far(&self, past: usize, t: usize) -> bool {
        let long = self.is_long(past);
        if let Some(far) = self.long.as_ref().filter(|_| long) {
            far.prepare(past, 0, t, (self.s.nh, self.s.nkv));
        }
        long
    }

    /// Slots no kept row needs any more.
    fn spare(&self, n: usize) -> Vec<u32> {
        (0..POOL as u32).filter(|s| !self.trail.contains(s)).take(n).collect()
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
        let old = (self.snaps.len() == SNAPS).then(|| {
            let ats: Vec<usize> = self.snaps.iter().map(|s| s.at).chain([self.folded]).collect();
            self.snaps.remove(dispensable(&ats))
        });
        let buf = match old.and_then(Arc::into_inner) {
            Some(s) => s.buf,
            None => self.gpu.buffer(self.snap_bytes(), Place::Ram)?,
        };
        // rows after `folded` are not in the state yet
        let trail = &self.trail[..self.trail.len() - (self.text.len() - self.folded)];
        let c = &self.state_cmd;
        self.gpu.begin(c)?;
        self.exchange(c, &buf, trail, true);
        self.gpu.end(c)?;
        self.gpu.run(c)?;
        self.snaps.push(Arc::new(Snap { at: self.folded, rows: trail.len(), buf }));
        Ok(())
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
        self.snap()?;
        let mut slots = self.slots.clone();
        slots.truncate(self.folded);
        let mut pictures = self.album.clone();
        pictures.truncate(self.folded);
        let snap = self.snap_bytes();
        // the present text takes new snapshots while the copy holds these
        let need = self.in_use(&slots).iter().map(|c| c.1).sum::<u64>() + SNAPS as u64 * snap + pictures.bytes();
        let (now, album) = (&self.text[..self.folded], &self.album);
        let replaces = |old: &Parked<Aside>| now.starts_with(&old.text) && album.keys().take_while(|k| k.0 < old.text.len()).eq(old.rest.pictures.keys());
        let Some(gone) = park::room(&mut self.parked, keep, memory, need, replaces, |p| held(p, snap)) else { return Ok(()) };
        for old in gone {
            old.free(&self.gpu).snaps.into_iter().for_each(|s| release(&self.gpu, s));
        }
        let from = self.in_use(&slots);
        let text = self.text[..self.folded].to_vec();
        let aside = Aside { slots: slots.clone(), snaps: self.snaps.clone(), pictures };
        let new = Parked::save(&self.gpu, &self.state_cmd, text, aside, &from)?;
        self.parked.push(new);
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
        let (d, streams) = (self.s.d, self.s.streams);
        if let Some(n) = &self.ngram {
            let mut grams = Vec::new();
            for (&tok, path) in tokens.iter().zip(paths) {
                let mut words = path.iter().rev().map(|&r| tokens[r as usize]).chain(self.text.iter().rev().copied());
                grams.extend(n.rows(tok, [words.next(), words.next()]));
            }
            let mut meant = vec![0f32; tokens.len() * d];
            meant.par_chunks_mut(n.table.cols).zip(&grams).try_for_each(|(to, &row)| n.table.read(row, to))?;
            self.w.table.slice::<f32>()[..meant.len()].copy_from_slice(&meant);
        }
        let mut row = vec![0f32; d];
        for (i, (to, &tok)) in self.w.x.slice::<f32>().chunks_exact_mut(streams * d).zip(tokens).enumerate() {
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
        let key = (t, sm.limited(), self.reach_far(past, t));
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
    fn truncate(&mut self, mut n: usize) -> io::Result<()> {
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
            None => cut_to(self.text.len(), self.folded, &self.snaps, n),
            // all of a copy is in its state
            Some(p) => cut_to(p.text.len(), p.text.len(), &p.rest.snaps, n),
        }
    }

    fn resume(&mut self, i: usize) -> io::Result<()> {
        // should a copy fail, no text is left, rather than a broken one
        self.truncate(0)?;
        let p = &self.parked[i];
        p.load(&self.gpu, &self.state_cmd, &self.caches())?;
        let (text, slots, pictures) = (p.text.clone(), p.rest.slots.clone(), p.rest.pictures.clone());
        for old in std::mem::replace(&mut self.snaps, p.rest.snaps.clone()) {
            release(&self.gpu, old);
        }
        let newest = (0..self.snaps.len()).max_by_key(|&i| self.snaps[i].at);
        self.restore(newest)?;
        (self.text, self.slots, self.album) = (text, slots, pictures);
        self.slots.restore(&self.pass);
        if let Some(g) = &mut self.guesser {
            self.slots.restore(&g.pass);
            g.due.clear();
            g.shown = false;
        }
        self.want_snap = false;
        // `truncate` has seen to the pictures of the text that went
        if let Some((at, _)) = self.album.keys().next() {
            self.turns.wrong_from(at);
        }
        let p = self.parked.remove(i);
        self.parked.push(p);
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
        self.ngram.as_ref().map_or(Ok(()), |n| n.table.warm())
    }

    fn stamped(&self, t: usize, stamps: &mut Vec<&'static str>) -> io::Result<Cmd> {
        self.record((t, false, self.is_long(self.text.len())), Some(stamps))
    }
}
