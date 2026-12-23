//! The exact models.  The rest of the program sees `Model` only and never
//! needs to know what is inside; a new kind of model is one file here and one
//! line in `FAMILIES`.

mod dense;
mod dflash;
mod qwen4;

use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::gpu::{Cmd, Gpu, Steps, profile};
use crate::guess::Draft;
use crate::loader::gguf::{GgufFileIndex, scan_gguf};
use crate::rows::{MAX_ROWS, Sampling, chain};
use crate::vision::{Album, View};
use crate::weights::invalid;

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

    /// Keep `rows` of the last pass, in this order, as part of the text.
    fn commit(&mut self, tokens: &[u32], rows: &[usize]);

    /// Forget everything after the first `n` tokens.
    fn truncate(&mut self, n: usize) -> io::Result<()>;

    /// Records the pass for `t` rows over the inputs of the last one, with a
    /// time stamp after every step.
    fn stamped(&self, t: usize, stamps: &mut Vec<&'static str>) -> io::Result<Cmd>;

    /// Its own guesses for what follows `pending`, the token after the
    /// committed text, when tokens are drawn as `sm` says.
    fn draft(&mut self, _pending: u32, _sm: Sampling) -> io::Result<Option<Draft>> {
        Ok(None)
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

    /// Work for the background.  Call once, after the pass times have been measured.
    fn warm(&self) -> io::Result<()> {
        Ok(())
    }

    /// Runs a plain chain of tokens after the committed text and keeps it.
    /// Returns the model's next token after each one.
    fn feed(&mut self, tokens: &[u32], sm: Sampling) -> io::Result<Vec<u32>> {
        let mut next = Vec::with_capacity(tokens.len());
        for (i, ch) in tokens.chunks(MAX_ROWS).enumerate() {
            // the next request most likely starts with the same prompt
            if (i + 1) * MAX_ROWS >= tokens.len() {
                self.remember();
            }
            next.extend(self.forward(ch, &chain(ch.len()), sm)?);
            self.commit(ch, &(0..ch.len()).collect::<Vec<_>>());
        }
        self.remember();
        Ok(next)
    }

    /// Where the time of a `t`-row pass over the last inputs goes.
    fn profile(&self, t: usize) -> io::Result<Steps> {
        let mut names = Vec::new();
        let c = self.stamped(t, &mut names)?;
        profile(self.gpu(), &c, &names)
    }
}

/// What `load` gets.
struct Plan {
    path: PathBuf,
    idx: GgufFileIndex,
    /// 0: the usual one, `usize::MAX`: as much as possible
    ctx: usize,
    drafter: Option<PathBuf>,
    /// GPU memory to leave for the encoder of pictures; 0: there is none
    eyes: u64,
}

struct Family {
    /// `general.architecture` in the file
    names: &'static [&'static str],
    /// Can the engine run this file?  Says why not.
    supports: fn(&GgufFileIndex) -> Result<(), String>,
    /// It can take pictures.
    sees: bool,
    load: fn(Plan) -> io::Result<Box<dyn Model>>,
}

const FAMILIES: [Family; 2] = [dense::FAMILY, qwen4::FAMILY];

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

/// `eyes`: bytes of GPU memory that the encoder of pictures will need.
pub fn load(path: &Path, ctx: usize, drafter: Option<&Path>, eyes: u64) -> io::Result<Box<dyn Model>> {
    let idx = scan_gguf(path)?;
    let f = family(&idx).map_err(invalid)?;
    (f.load)(Plan { path: path.into(), idx, ctx, drafter: drafter.map(Path::to_path_buf), eyes })
}

/// A buffer that holds these many recorded passes, by what they are for.
type Recorded<K> = std::collections::HashMap<K, Cmd>;
