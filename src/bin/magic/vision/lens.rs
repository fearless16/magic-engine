//! What a vision file says about itself, and how a picture gets ready for it.

use std::io;

use super::Picture;
use crate::image::{Filter, Image, resize};
use crate::weights::{Source, f32_to_f16, invalid};

/// What the file does not say, by the name of its projector.
pub struct Rule {
    projector: &'static str,
    /// Tokens of a picture, at least and at most.
    tokens: (usize, usize),
    filter: Filter,
}

pub const RULES: [Rule; 1] = [
    // Qwen3.8, Qwen4.  The model takes up to 4096 tokens; 2116 is a square of
    // 1472 pixels, what fits on a screen.
    Rule { projector: "qwen3vl_merger", tokens: (8, 2116), filter: Filter::Cubic },
];

/// Sizes of an encoder.  Read without its weights, so that a picture can be
/// cut to size before the GPU has anything to do with it.
#[derive(Clone)]
pub struct Lens {
    /// Pixels along a patch, patches along a token.
    pub patch: usize,
    pub merge: usize,
    /// Values per patch, inside the ffn, and per token at the end.
    pub d: usize,
    pub ffn: usize,
    pub out: usize,
    pub heads: usize,
    pub layers: usize,
    pub eps: f32,
    /// Cells along the table of positions.
    pub side: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub rule: &'static Rule,
}

impl Lens {
    pub fn open(src: &Source) -> io::Result<Lens> {
        let name = src.idx.metadata("clip.projector_type").or_else(|| src.idx.metadata("clip.vision.projector_type")).and_then(|v| v.as_str()).unwrap_or("none");
        let rule = RULES.iter().find(|r| r.projector == name).ok_or_else(|| invalid(format!("vision files of the kind '{name}' are not supported yet")))?;
        let int = |k: &str| src.int(&format!("vision.{k}"));
        let three = |k: &str| -> io::Result<[f32; 3]> {
            let v = src.idx.metadata(&format!("clip.vision.{k}")).and_then(|v| v.as_array()).unwrap_or_default();
            let v: Vec<f32> = v.iter().filter_map(|v| v.as_f32()).collect();
            v.try_into().map_err(|_| invalid(format!("clip.vision.{k} is not three numbers")))
        };
        let patch = int("patch_size")?;
        let l = Lens {
            patch,
            merge: int("spatial_merge_size")?,
            d: int("embedding_length")?,
            ffn: int("feed_forward_length")?,
            out: int("projection_dim")?,
            heads: int("attention.head_count")?,
            layers: int("block_count")?,
            eps: src.float("vision.attention.layer_norm_epsilon")?,
            side: int("image_size")? / patch.max(1),
            mean: three("image_mean")?,
            std: three("image_std")?,
            rule,
        };
        l.check()?;
        Ok(l)
    }

    /// The kernels trust these numbers.
    fn check(&self) -> io::Result<()> {
        let within = |v: usize, most: usize| (1..=most).contains(&v);
        let fine = within(self.patch, 64) && within(self.merge, 4) && within(self.d, 8192) && within(self.ffn, 65536) && within(self.out, 65536);
        let fine = fine && within(self.heads, 256) && within(self.layers, 256) && within(self.side, 1024) && self.d.is_multiple_of(self.heads);
        if !fine || !(self.d / self.heads).is_multiple_of(4) || self.std.iter().any(|&s| s <= 0.0) {
            return Err(invalid("the vision file has impossible sizes"));
        }
        Ok(())
    }

    /// Pixels along a token.
    fn cell(&self) -> usize {
        self.patch * self.merge
    }

    /// Patches of the largest picture.
    pub fn most(&self) -> usize {
        self.rule.tokens.1 * self.merge * self.merge
    }

    /// Rows and columns of tokens for a picture of `w` x `h` pixels: as close
    /// to its size and shape as whole tokens and the limits allow.
    pub fn grid(&self, w: usize, h: usize) -> (usize, usize) {
        let (least, most) = self.rule.tokens;
        let (h, w) = (h as f64 / self.cell() as f64, w as f64 / self.cell() as f64);
        let near = |v: f64| v.round_ties_even() as usize;
        let (mut r, mut c) = (near(h), near(w));
        if r * c > most {
            let by = (h * w / most as f64).sqrt();
            (r, c) = ((h / by) as usize, (w / by) as usize);
        } else if r * c < least {
            let by = (least as f64 / (h * w)).sqrt();
            (r, c) = ((h * by).ceil() as usize, (w * by).ceil() as usize);
        }
        // a very thin picture still has one row, and must not get longer than the limit
        let (r, c) = (r.max(1), c.max(1));
        (r.min((most / c).max(1)), c.min((most / r).max(1)))
    }

    pub fn picture(&self, key: u128, image: Image) -> Picture {
        let (rows, cols) = self.grid(image.w, image.h);
        let (w, h) = (cols * self.cell(), rows * self.cell());
        Picture { key, rows, cols, image: if (image.w, image.h) == (w, h) { image } else { resize(&image, w, h, self.rule.filter) } }
    }

    /// The colours of 16 patches as f16, one tile after the other.
    pub(super) fn pixels(&self, p: &Picture, places: &[(usize, usize)], out: &mut [u16]) {
        let (n, img) = (self.patch, &p.image);
        let number: Vec<u16> = (0..3 * 256).map(|i| f32_to_f16(((i % 256) as f32 / 255.0 - self.mean[i / 256]) / self.std[i / 256])).collect();
        out.fill(0);
        for (t, &(r, c)) in places.iter().enumerate() {
            for y in 0..n {
                let line = &img.rgb[((r * n + y) * img.w + c * n) * 3..][..n * 3];
                for (i, &v) in line.iter().enumerate() {
                    // the file wants red first, then green, then blue
                    let at = i % 3 * n * n + y * n + i / 3;
                    out[at / 16 * 256 + t * 16 + at % 16] = number[i % 3 * 256 + v as usize];
                }
            }
        }
    }

    /// Where row `r` of `n` lies between two rows of the table, whose first
    /// and last row belong to the edges of the picture.
    fn between(&self, r: usize, n: usize) -> (usize, usize, f32) {
        let last = self.side - 1;
        let at = if n > 1 { r as f32 * last as f32 / (n - 1) as f32 } else { 0.0 };
        let low = (at as usize).min(last);
        (low, (low + 1).min(last), at - low as f32)
    }

    /// Four rows of the table of positions and how much of each a patch gets.
    pub(super) fn tap(&self, (r, c): (usize, usize), (rows, cols): (usize, usize)) -> ([u32; 4], [f32; 4]) {
        let (r0, r1, fr) = self.between(r, rows);
        let (c0, c1, fc) = self.between(c, cols);
        let at = |r: usize, c: usize| (r * self.side + c) as u32;
        ([at(r0, c0), at(r0, c1), at(r1, c0), at(r1, c1)], [(1.0 - fr) * (1.0 - fc), (1.0 - fr) * fc, fr * (1.0 - fc), fr * fc])
    }

    /// Pairs of values a head turns, and the angle of pair `i` for a patch in
    /// this row and column: the first half goes by rows, the second by columns.
    pub(super) fn pairs(&self) -> usize {
        self.d / self.heads / 2
    }

    pub(super) fn angle(&self, i: usize, (r, c): (usize, usize)) -> f32 {
        let half = self.pairs() / 2;
        let at = if i < half { r } else { c };
        at as f32 * 10000f32.powf(-((i % half) as f32) / half as f32)
    }
}

/// Row and column of every patch, in the order the encoder reads them: the
/// patches of a token follow each other.
pub fn order(rows: usize, cols: usize, merge: usize) -> impl Iterator<Item = (usize, usize)> {
    let blocks = (0..rows / merge).flat_map(move |r| (0..cols / merge).map(move |c| (r, c)));
    blocks.flat_map(move |(r, c)| (0..merge * merge).map(move |i| (r * merge + i / merge, c * merge + i % merge)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwen() -> Lens {
        Lens { patch: 16, merge: 2, d: 1152, ffn: 4304, out: 2048, heads: 16, layers: 27, eps: 1e-6, side: 48, mean: [0.5; 3], std: [0.5; 3], rule: &RULES[0] }
    }

    /// The sizes that Qwen's own code gives for these pictures.
    #[test]
    fn grids_are_those_the_model_learned() {
        for ((w, h), want) in [((448, 336), (10, 14)), ((1024, 768), (24, 32)), ((2048, 1536), (39, 53)), ((32, 32), (3, 3)), ((400, 80), (2, 12)), ((1472, 1472), (46, 46))] {
            assert_eq!(qwen().grid(w, h), want, "{w} x {h}");
        }
    }

    #[test]
    fn no_shape_breaks_the_limits() {
        let l = qwen();
        for w in [1, 2, 31, 47, 48, 500, 4000, 65535] {
            for h in [1, 3, 33, 640, 9999, 65535] {
                let (r, c) = l.grid(w, h);
                assert!(r >= 1 && c >= 1 && r * c <= 2116, "{w} x {h}: {r} x {c}");
            }
        }
    }
}
