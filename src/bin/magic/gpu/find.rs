//! Finds the largest products of a row with a very tall matrix, such as the
//! output matrix, without reading all of it: a copy with one bit per weight says
//! which rows of it stay in the race, and only those are multiplied exactly.
//! Now and then it misses one, so this is for guessing.

use std::io;

use rayon::prelude::*;

use super::mat::{Loader, Mat};
use super::tape::Tape;
use super::vk::{Buf, Gpu, Pipe, Place};
use crate::weights::{LANES, Raw};

/// Rows of the matrix that are multiplied exactly, per row of the input.
const KEEP: usize = 48;
/// Best ones each group of 64 rows hands on (signs.comp).
const EACH: usize = 2;

pub struct Finder {
    signs: Buf,
    scale: Buf,
    /// the input in 4 bits, one bit plane after the other
    planes: Buf,
    best: Buf,
    id: Buf,
    few: Buf,
    found: Buf,
    to_planes: Pipe,
    /// by rows of the input
    search: Vec<Pipe>,
    top: Pipe,
    exact: Pipe,
    rows: usize,
    cols: usize,
    groups: usize,
}

impl Finder {
    /// Rows a matrix needs for enough of them to stay in the race.
    pub const LEAST: usize = KEEP / EACH * LANES;

    /// Bytes on the GPU for a matrix of this size, small buffers left out.
    pub fn bytes(rows: usize, cols: usize) -> u64 {
        (rows.next_multiple_of(LANES) * (cols / 8 + 4)) as u64
    }

    /// For inputs of up to `most` rows.  `m` is `raw` on the GPU.
    pub fn new(up: &mut Loader, raw: &Raw, m: &Mat, most: usize) -> io::Result<Finder> {
        assert!(m.wide && raw.cols.is_multiple_of(256) && raw.rows >= Self::LEAST);
        let (gpu, rows, cols): (&Gpu, _, _) = (up.gpu, raw.rows, raw.cols);
        let (words, groups) = (cols / 32, rows.div_ceil(LANES));
        let mut signs = vec![0u32; groups * words * LANES];
        let mut scale = vec![0f32; groups * LANES];
        // Neighbours in the vocabulary are often good together, so every group
        // takes rows from all over it.
        signs.par_chunks_exact_mut(words * LANES).zip(scale.par_chunks_exact_mut(LANES)).enumerate().for_each_init(
            || vec![0f32; cols],
            |v, (g, (signs, scale))| {
                for (lane, scale) in scale.iter_mut().enumerate() {
                    if !raw.read(lane * groups + g, v) {
                        continue;
                    }
                    for (j, v) in v.chunks_exact(32).enumerate() {
                        signs[j * LANES + lane] = v.iter().enumerate().fold(0, |s, (i, &v)| s | ((v > 0.0) as u32) << i);
                    }
                    let (square, size) = v.iter().fold((0.0, 0.0), |(a, b), v| (a + v * v, b + v.abs()));
                    *scale = if size > 0.0 { square / size } else { 0.0 };
                }
            },
        );
        let bytes: Vec<u8> = signs.par_iter().flat_map_iter(|w| w.to_le_bytes()).collect();
        let vram = |n: usize| gpu.buffer((n * 4) as u64, Place::Vram);
        let each = groups * EACH;
        Ok(Finder {
            planes: vram(most * (words + 1) * 4)?,
            best: vram(most * each)?,
            id: vram(most * each)?,
            few: vram(most * KEEP * 2)?,
            found: gpu.buffer((most * KEEP * 8) as u64, Place::Readback)?,
            to_planes: gpu.pipeline(spv!("planes"), 64, &[])?,
            search: (1..=most as u32).map(|t| gpu.pipeline(spv!("signs"), 64, &[t])).collect::<io::Result<_>>()?,
            top: gpu.pipeline(spv!("topk"), 64, &[KEEP as u32, 0, 0, 512])?,
            exact: gpu.pipeline(spv!("rescore"), 32, &[0, 0, 0, 32, m.kind.code()])?,
            signs: up.put(&bytes)?,
            scale: up.floats(&scale)?,
            rows,
            cols,
            groups,
        })
    }

    /// Looks for the best rows of `m` for the `t` rows of `x` from row `first`
    /// on; `x` is f16 as the matrix cores read it.
    pub fn record(&self, r: &mut Tape, m: &Mat, x: &Buf, (first, t): (u32, u32)) {
        let (n, words, groups, each) = (self.cols as u32, (self.cols / 32) as u32, self.groups as u32, (self.groups * EACH) as u32);
        r.go(self.to_planes, [x.addr, self.planes.addr], [n, first], [t, 1, 1]);
        r.mark("find planes");
        let to = [self.signs.addr, self.scale.addr, self.planes.addr, self.best.addr, self.id.addr];
        r.go(self.search[t as usize - 1], to, [words, self.rows as u32, groups], [groups, 1, 1]);
        r.mark("find signs");
        r.go(self.top, [self.best.addr, self.few.addr], [each, each], [t, 1, 1]);
        r.mark("find top");
        r.go(self.exact, [m.buf.addr, x.addr, self.few.addr, self.id.addr, self.found.addr], [n, KEEP as u32, each, first], [KEEP as u32, t, 1]);
        r.mark("find exact");
    }

    /// The best `N` of row `t` of the last search: product and row of the matrix.
    pub fn read<const N: usize>(&self, t: usize) -> [(f32, u32); N] {
        let mut all: [[u32; 2]; KEEP] = self.found.slice::<[u32; 2]>()[t * KEEP..][..KEEP].try_into().expect("its size");
        let value = |v: &[u32; 2]| f32::from_bits(v[0]);
        all.sort_unstable_by(|a, b| value(b).total_cmp(&value(a)).then(a[1].cmp(&b[1])));
        std::array::from_fn(|i| (value(&all[i]), all[i][1]))
    }
}
