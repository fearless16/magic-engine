//! The exact models.  The rest of the program sees `Model` only and never
//! needs to know what is inside; a new kind of model is one file here and one
//! line in `FAMILIES`.

mod dense;
mod dflash;
mod kept;
mod park;
mod qwen4;

use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub use kept::{Saved, Shelf, key};

use crate::gpu::{Cmd, Gpu, Steps, profile};
use crate::guess::Draft;
use crate::loader::gguf::{GgufFileIndex, scan_gguf};
use crate::rows::{MAX_ROWS, Said, Sampling, chain};
use crate::vision::{Album, View};
use crate::weights::{Source, invalid};

/// Tokens between the places a long text can be cut back to.
const EVERY: usize = 8192;

/// The text of a parked copy, and the place and key of its pictures.
type Copied<'a> = (&'a [u32], Vec<(usize, u128)>);

/// What the rest of the program may know about a loaded model.
#[derive(Clone, Copy)]
pub struct Facts {
    /// Longest text in tokens.
    pub ctx: usize,
    /// Bytes of weights one pass reads.
    pub weight_bytes: u64,
    /// Rows that cost the same as one.
    pub batch: usize,
    /// It has a guesser of its own.
    pub drafts: bool,
    /// Cutting the text anywhere costs next to nothing.
    pub rewinds: bool,
    /// Weights come from system memory as the text needs them, so the time of
    /// a pass depends on the text.
    pub fetches: bool,
}

/// A text and the exact model that continues it.
///
/// `forward` tries a tree of rows and keeps nothing; `commit` says which of
/// them become text.  What a row answers never depends on the other rows of its
/// pass.  That is all a decoder needs to guess without changing the text.
pub trait Model: Send {
    fn facts(&self) -> Facts;

    fn gpu(&self) -> &Gpu;

    /// The committed text.
    fn text(&self) -> &[u32];

    /// Runs a tree of rows after the committed text and returns the model's
    /// next token after each row.  `parents[i]` is an earlier row or `ROOT`.
    fn forward(&mut self, tokens: &[u32], parents: &[usize], sm: Sampling) -> io::Result<Vec<u32>>;

    /// The likeliest tokens after row `row` of the last `forward`, best first.
    fn list(&self, _row: usize) -> &[Said] {
        &[]
    }

    /// Rows that `swallow` takes at most, now.
    fn widest(&self) -> usize {
        MAX_ROWS
    }

    /// Reads a chain that stays: `forward` and `commit` when nobody asks what
    /// the model says after these rows.  `MAX_ROWS` or fewer, or whole blocks
    /// of them up to `widest`.
    fn swallow(&mut self, tokens: &[u32]) -> io::Result<()> {
        self.forward(tokens, &chain(tokens.len()), Sampling::default())?;
        self.commit(tokens, &(0..tokens.len()).collect::<Vec<_>>());
        Ok(())
    }

    /// These tokens will probably be read right after the next pass, one after
    /// the other.  Only a hint: the model may look them up while the GPU works.
    fn expect(&mut self, _tokens: &[u32]) {}

    /// Keep `rows` of the last pass, in this order, as part of the text.
    fn commit(&mut self, tokens: &[u32], rows: &[usize]);

    /// Forgets everything after the first `n` tokens, and more if the model
    /// cannot stop exactly there; `text()` says what is left.  Runs no pass.
    fn truncate(&mut self, n: usize) -> io::Result<()>;

    /// Records the pass for `t` rows over the inputs of the last one, with a
    /// time stamp after every step.
    fn stamped(&self, t: usize, stamps: &mut Vec<&'static str>) -> io::Result<Cmd>;

    /// What one more row costs, as a part of a pass with one row.  Its guesser
    /// follows only what is worth that.
    fn priced(&mut self, _dearer: f64) {}

    /// Its own guesses for what follows `pending`, the token after the
    /// committed text, when tokens are drawn as `sm` says.
    fn draft(&mut self, _pending: u32, _sm: Sampling) -> io::Result<Option<Draft>> {
        Ok(None)
    }

    /// If the GPU holds only some of the experts: how many the passes since the
    /// last call needed, how many of these were brought in, and how many were
    /// read from system memory in place.
    fn moved(&self) -> Option<[u64; 3]> {
        None
    }

    /// The pictures in the text, if this model can see any.
    fn album(&self) -> Option<&Album> {
        None
    }

    /// The tokens from place `at` on will stand for this picture.  Call it
    /// before they are fed, and in the order of the text.
    fn see(&mut self, _at: usize, _view: Arc<View>) -> io::Result<()> {
        Err(invalid("this model cannot see pictures"))
    }

    /// The text will probably be cut back to where it ends now.
    fn remember(&mut self) {}

    /// Other chats have the text up to these places too, so new ones will
    /// probably start by cutting it there.
    fn hold(&mut self, _places: Vec<usize>) {}

    /// Sets a copy of the text aside in system memory; the text stays.  A
    /// copy of a start of it is replaced if the new one can be cut back to it;
    /// if memory is short, copies that a newer one nearly holds go first, then
    /// the oldest.
    /// Copy `keep` is wanted next: it never goes, and is the newest of the old
    /// ones afterwards.
    fn park(&mut self, _keep: Option<usize>) -> io::Result<()> {
        Ok(())
    }

    /// The text and the picture keys of every copy, oldest first.
    fn parked(&self) -> Vec<Copied<'_>> {
        Vec::new()
    }

    /// How many tokens `truncate(n)` would leave of the present text, or of
    /// copy `copy` once it is resumed.  Runs nothing and changes nothing.
    fn left(&self, copy: Option<usize>, n: usize) -> usize;

    /// The text becomes that of copy `i`, which stays and is now the newest.
    fn resume(&mut self, _i: usize) -> io::Result<()> {
        Ok(())
    }

    /// Writes the text to the disk, where another process finds it; the text
    /// stays.  `stop` is asked between the writes.
    fn keep(&mut self, _shelf: &mut Shelf, _stop: &mut dyn FnMut() -> bool) -> io::Result<Saved> {
        Ok(Saved::Unfit)
    }

    /// The text becomes what kept chat `i` has left of its first `n` tokens.
    fn recall(&mut self, _shelf: &Shelf, _i: usize, _n: usize) -> io::Result<()> {
        Err(invalid("this model keeps no chats"))
    }

    /// Work for the background.  Call once, after the pass times have been measured.
    fn warm(&self) -> io::Result<()> {
        Ok(())
    }

    /// Runs a plain chain of tokens after the committed text and keeps it.
    /// Returns the model's next token after each one.
    fn feed(&mut self, tokens: &[u32], sm: Sampling) -> io::Result<Vec<u32>> {
        self.feed_while(tokens, sm, true, &|_| true)
    }

    /// The same, but asks `go_on` before every pass, with the length of the
    /// text by then, and ends early when it says no.  What was fed until then
    /// is part of the text.  Not `all`: returns only what the model says after
    /// the last of these tokens, or nothing if it did not get there.
    fn feed_while(&mut self, tokens: &[u32], sm: Sampling, all: bool, go_on: &dyn Fn(usize) -> bool) -> io::Result<Vec<u32>> {
        let mut next = Vec::new();
        let mut at = 0;
        while at < tokens.len() && go_on(self.text().len()) {
            // the next request most likely starts with the same prompt, or
            // goes back somewhere inside it
            let past = self.text().len();
            let last = at + MAX_ROWS >= tokens.len();
            if last || crosses(past) {
                self.remember();
            }
            let most = if all { MAX_ROWS } else { self.widest() };
            let ch = &tokens[at..][..piece(past, tokens.len() - at, most)];
            at += ch.len();
            let next_piece = piece(past + ch.len(), tokens.len() - at, if all { MAX_ROWS } else { self.widest().max(ch.len()) });
            self.expect(&tokens[at..][..next_piece]);
            if !all && !last {
                self.swallow(ch)?;
                continue;
            }
            let says = self.forward(ch, &chain(ch.len()), sm)?;
            self.commit(ch, &(0..ch.len()).collect::<Vec<_>>());
            next.extend(&says[if all { 0 } else { ch.len() - 1 }..]);
        }
        self.remember();
        Ok(next)
    }

    /// Where the time of a `t`-row pass over the last inputs goes.  With more
    /// than `MAX_ROWS` rows it is one that only reads.
    fn profile(&self, t: usize) -> io::Result<Steps> {
        let mut names = Vec::new();
        let c = self.stamped(t, &mut names)?;
        profile(self.gpu(), &c, &names)
    }
}

/// Does the pass of `MAX_ROWS` rows after `past` positions go over a place
/// where the text is remembered?
fn crosses(past: usize) -> bool {
    past / EVERY != (past + MAX_ROWS) / EVERY
}

/// How many of `left` tokens the next pass reads if it can take `most`.  The
/// last `MAX_ROWS` or fewer have a pass of their own, whose answer is asked
/// for, and one that ought to be remembered before starts a new pass.
fn piece(past: usize, left: usize, most: usize) -> usize {
    let blocks = (left.saturating_sub(1) / MAX_ROWS).min(most / MAX_ROWS).max(1);
    let until = (1..blocks).find(|b| crosses(past + b * MAX_ROWS)).unwrap_or(blocks);
    left.min(until * MAX_ROWS)
}

/// What `load` gets.
struct Plan {
    path: PathBuf,
    idx: GgufFileIndex,
    /// 0: the usual one, `usize::MAX`: as much as possible
    ctx: usize,
    drafter: Option<PathBuf>,
    /// experts per layer that the GPU holds; None: as many as fit
    held: Option<usize>,
    /// bytes of the encoder of pictures, (weights, work); zeros: there is none
    eyes: (u64, u64),
}

struct Family {
    /// `general.architecture` in the file
    names: &'static [&'static str],
    /// Can the engine run this file?  Says why not.
    supports: fn(&GgufFileIndex) -> Result<(), String>,
    /// It can take pictures.
    sees: bool,
    /// It guesses with a layer of its own, which a newer file may replace, and
    /// not with a drafter.
    own_layer: bool,
    load: fn(Plan) -> io::Result<Box<dyn Model>>,
}

const FAMILIES: [Family; 3] = [dense::FAMILY, qwen4::FAMILY, qwen4::DENSE_FAMILY];

fn family(idx: &GgufFileIndex) -> Result<&'static Family, String> {
    let arch = idx.architecture().unwrap_or("unknown");
    let f = FAMILIES.iter().find(|f| f.names.contains(&arch)).ok_or_else(|| format!("architecture '{arch}' is not supported"))?;
    (f.supports)(idx).map(|_| f)
}

/// Can the engine run the model?  Says why not.
pub fn supports(idx: &GgufFileIndex) -> Result<(), String> {
    family(idx).map(|_| ())
}

/// Can the engine show pictures to the model?
pub fn sees(idx: &GgufFileIndex) -> bool {
    family(idx).is_ok_and(|f| f.sees)
}

/// Does the model guess with a layer of its own, and not with a drafter?
pub fn own_layer(idx: &GgufFileIndex) -> bool {
    family(idx).is_ok_and(|f| f.own_layer)
}

/// `eyes`: what the encoder of pictures will need, see `Plan`.
pub fn load(path: &Path, ctx: usize, held: Option<usize>, drafter: Option<&Path>, eyes: (u64, u64)) -> io::Result<Box<dyn Model>> {
    // the model may come in several files, and any of them may hold what we
    // do not know
    family(&Source::open(path, scan_gguf(path)?)?.idx).map_err(invalid)?;
    let idx = scan_gguf(path)?;
    let f = family(&idx).map_err(invalid)?;
    (f.load)(Plan { path: path.into(), idx, ctx, drafter: drafter.map(Path::to_path_buf), held, eyes })
}

/// A buffer that holds these many recorded passes, by what they are for.
type Recorded<K> = std::collections::HashMap<K, Cmd>;
