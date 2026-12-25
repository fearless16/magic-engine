//! The table of what the last two and three tokens mean together.  It is
//! larger than the rest of the model and stays in its file.

use std::io;

use super::steps::Loose;
use super::{POOL, S, Sizes};
use crate::gpu::{Buf, Loader, Place};
use crate::weights::{Source, Table, interleave_words, invalid};

pub const TABLE: &str = "per_layer_token_embd.weight";

pub struct Ngram {
    /// the layer that reads it
    pub layer: usize,
    pub table: Table,
    /// size and start of each part of the table
    heads: Vec<(u64, u64)>,
    factors: Vec<u64>,
    end: u32,
    /// with how they are stored
    pub key: (Buf, Loose),
    pub value: (Buf, Loose),
    pub weights: Buf,
    pub slots: Buf,
}

impl Ngram {
    pub fn load(up: &mut Loader, src: &Source, s: &Sizes, layers: usize) -> io::Result<Ngram> {
        let &[layer] = src.list("ple.layers")?.as_slice() else { return Err(invalid("expected one layer that reads the n-gram table")) };
        let table = src.table(TABLE)?;
        let (sizes, starts) = (src.list("ple.head_vocab_sizes")?, src.list("ple.head_offsets")?);
        let factors: Vec<u64> = src.list("ple.layer_multipliers")?.into_iter().map(|v| v as u64).collect();
        let fits = sizes.iter().zip(&starts).all(|(&n, &at)| n > 0 && at.checked_add(n).is_some_and(|end| end as u64 <= table.rows));
        if !(1..layers).contains(&layer) || sizes.len() != starts.len() || sizes.len() != 2 * src.int("ple.heads_per_ngram")? || sizes.len() * table.cols != s.d || factors.len() != 3 || !fits {
            return Err(invalid("the sizes of the n-gram table make no sense"));
        }
        let n = |t: &str| format!("blk.{layer}.{t}.weight");
        let (key, value) = (src.loose(&n("ple_key"), S * s.d, s.d)?, src.loose(&n("ple_value"), s.d, s.d)?);
        let mut put = |(data, bf16): (Vec<u8>, bool)| {
            let (word, how) = if bf16 { (2, Loose::Bf16) } else { (4, Loose::F32) };
            up.put(&interleave_words(&data, s.d * word)).map(|b| (b, how))
        };
        let (key, value) = (put(key)?, put(value)?);
        let mut weights = Vec::new();
        for t in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
            weights.extend(src.vector(&n(t), S * s.d)?);
        }
        weights.extend(src.vector(&n("ple_conv1d"), S * s.d * 4)?);
        Ok(Ngram {
            layer,
            table,
            heads: sizes.into_iter().zip(starts).map(|(n, at)| (n as u64, at as u64)).collect(),
            factors,
            end: src.int("ple.eos_token_id")? as u32,
            key,
            value,
            weights: up.floats(&weights)?,
            slots: up.gpu.buffer((POOL * S * s.d * 4) as u64, Place::Vram)?,
        })
    }

    /// Rows of the table for a token and the two before it, latest first.
    pub fn rows(&self, now: u32, before: [Option<u32>; 2]) -> impl Iterator<Item = u64> {
        // the end of a text hides everything before it, but not from itself
        let first = before[0].filter(|&t| t != self.end);
        let second = before[1].filter(|&t| first.is_some() && t != self.end);
        let parts = [now, first.unwrap_or(self.end), second.unwrap_or(self.end)];
        let mut mixed = (now as u64).wrapping_mul(self.factors[0]);
        let per = self.heads.len() / 2;
        let mut keys = [0u64; 2];
        for (k, key) in keys.iter_mut().enumerate() {
            mixed ^= (parts[k + 1] as u64).wrapping_mul(self.factors[k + 1]);
            *key = mixed;
        }
        self.heads.iter().enumerate().map(move |(h, &(size, at))| keys[h / per] % size + at)
    }
}
