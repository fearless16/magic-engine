//! Weights on the GPU, and what puts them there.

use std::io;

use super::vk::{Buf, Cmd, Gpu, Place};
use crate::weights::{Kind, LANES, Raw, f32_to_f16, interleave, interleave_rows, interleave_wide, invalid, wide_bytes};

/// Subgroups a matmul should keep busy to reach full memory speed.
const BUSY: usize = 2400;
/// Weight rows per workgroup of matmul_f16.comp.
const TEAM: usize = 16;
/// Weights of a matrix that gains from large workgroups (measured).
const LARGE: usize = 1 << 26;

/// log2 of the subgroups that share the columns in each of `teams` workgroups:
/// enough to keep the GPU busy, but every one gets `least` blocks and there are
/// no more than `most`.
pub(super) fn waves(teams: usize, blocks: u32, least: u32, most: usize) -> usize {
    (0..most).find(|w| teams << w >= BUSY || blocks >> (w + 1) < least).unwrap_or(most)
}

/// Matrix on the GPU, 64 rows interleaved word by word.
pub struct Mat {
    pub buf: Buf,
    pub(super) scales: u64,
    pub rows: u32,
    pub kind: Kind,
    /// 32-value blocks per row
    pub nb: u32,
    /// of 64 rows; of one matrix, if the buffer holds several
    pub groups: u32,
    /// Bytes of one matrix, if the buffer holds several.
    pub each: u64,
    /// log2 of the subgroups per workgroup; fixed per matrix, so results do
    /// not depend on how many rows a pass has
    pub(super) waves: usize,
    /// Laid out for the matrix cores, which take f16 activations.
    pub wide: bool,
}

impl Mat {
    /// Workgroups that `groups` of 64 weight rows make.
    pub fn teams(&self, groups: u32) -> u32 {
        if self.wide { groups * (LANES / TEAM) as u32 } else { groups }
    }

    /// Large enough for the large workgroups of a pass over many rows.
    pub(super) fn large(&self) -> bool {
        self.rows as usize * self.nb as usize * 32 >= LARGE
    }
}

/// A matrix whose parts have different weight types: matrices with the same
/// columns, one below the other, each with the row it starts at.
pub struct Tall {
    pub parts: Vec<(Mat, usize)>,
}

/// Asks the GPU how it spreads a 16x16 matrix over 32 lanes.  The Vulkan spec
/// leaves that open.  matmul_f16.comp needs lane r + 16h to hold 8 neighbours of
/// row r in the left factor (first answer); far_score.comp also needs it to hold
/// 8 neighbours of column r in the right factor and in the result (second).
fn matrix_cores(gpu: &Gpu) -> io::Result<[bool; 2]> {
    if !gpu.matrix_cores {
        return Ok([false; 2]);
    }
    let b = |n: u64| gpu.buffer(n, Place::VramMapped);
    let (index, wide, seen) = (b(512)?, b(1024)?, b(3072)?);
    wide.slice::<f32>().iter_mut().enumerate().for_each(|(i, v)| *v = i as f32);
    index.slice::<u16>().iter_mut().enumerate().for_each(|(i, v)| *v = f32_to_f16(i as f32));
    let p = gpu.pipeline(spv!("owner"), 32, &[0, 0, 0, 32])?;
    let c = gpu.cmd()?;
    gpu.begin(&c)?;
    gpu.dispatch(&c, p, [index.addr, seen.addr, wide.addr], [], [1, 1, 1]);
    gpu.end(&c)?;
    gpu.run(&c)?;
    let ok = |part: usize| {
        seen.slice::<u32>()[part * 256..][..256].iter().enumerate().all(|(i, &v)| {
            let (r, at) = (i / 8 % 16, i / 128 * 8 + i % 8);
            v as usize == if part == 0 { r * 16 + at } else { at * 16 + r }
        })
    };
    let ok = [ok(0), ok(0) && ok(1) && ok(2)];
    gpu.free(index);
    gpu.free(wide);
    gpu.free(seen);
    Ok(ok)
}

/// Puts data into GPU memory while a model loads.
pub struct Loader<'a> {
    pub gpu: &'a Gpu,
    stage: Buf,
    up: Cmd,
    /// The GPU has matrix cores that work the way matmul_f16.comp needs.
    pub wide: bool,
    /// Also the way far_score.comp and far_sum.comp need.
    pub far: bool,
    /// Where what it uploads goes.
    pub place: Place,
    weights: u64,
}

impl<'a> Loader<'a> {
    pub fn new(gpu: &'a Gpu) -> io::Result<Loader<'a>> {
        let [wide, far] = matrix_cores(gpu)?;
        Ok(Loader { stage: gpu.buffer(64 << 20, Place::Ram)?, up: gpu.cmd()?, wide, far, gpu, place: Place::Vram, weights: 0 })
    }

    pub fn put(&mut self, data: &[u8]) -> io::Result<Buf> {
        let b = self.gpu.buffer(data.len() as u64, self.place)?;
        if self.place == Place::Ram {
            b.slice::<u8>()[..data.len()].copy_from_slice(data);
        } else {
            self.gpu.upload(&self.up, &self.stage, &b, 0, data)?;
        }
        Ok(b)
    }

    pub fn floats(&mut self, v: &[f32]) -> io::Result<Buf> {
        self.put(&v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>())
    }

    pub fn mat(&mut self, parts: &[Raw]) -> io::Result<Mat> {
        let kind = parts[0].kind;
        let rows: usize = parts.iter().map(|p| p.rows).sum();
        let (data, scales) = interleave(parts)?;
        self.weights += data.len() as u64;
        let buf = self.put(&data)?;
        let (nb, groups) = ((parts[0].cols / 32) as u32, rows.div_ceil(LANES) as u32);
        // a subgroup should get at least 4 blocks, and whole units
        let waves = waves(groups as usize, nb, kind.unit().max(4), 4);
        Ok(Mat { scales: buf.addr + scales as u64, buf, rows: rows as u32, kind, nb, groups, each: 0, waves, wide: false })
    }

    /// For the matrix cores if they can take it, else as `mat`.
    pub fn mat_wide(&mut self, parts: &[Raw]) -> io::Result<Mat> {
        let rows: usize = parts.iter().map(|p| p.rows).sum();
        if !self.wide || !rows.is_multiple_of(LANES) || parts.iter().any(|p| p.kind != Kind::Q4K || p.cols != parts[0].cols) {
            return self.mat(parts);
        }
        self.wide_mat(&interleave_wide(&parts.iter().collect::<Vec<_>>()), Kind::Q4K, 1, rows, parts[0].cols)
    }

    /// `count` matrices for the matrix cores in one buffer; `row(r)` is row r
    /// of all of them.  Every matrix but the last needs whole groups of 64.
    pub fn cores<'b>(&mut self, kind: Kind, count: usize, rows: usize, cols: usize, row: impl Fn(usize) -> Option<&'b [u8]> + Sync) -> io::Result<Mat> {
        if !self.wide {
            return Err(invalid("this model needs a GPU with 16x16 matrix cores"));
        }
        if !cols.is_multiple_of(256) || count > 1 && !rows.is_multiple_of(LANES) {
            return Err(invalid(format!("a matrix of {rows} x {cols} does not fit the matrix cores")));
        }
        self.wide_mat(&interleave_rows(kind, count * rows, cols, row), kind, count, rows, cols)
    }

    /// As `cores`, but the first `near` matrices go into a buffer of their own
    /// on the GPU, and the `Mat` holds the others, in system memory, and after
    /// them copies of the first `copies`.
    pub fn cores_apart<'b>(&mut self, kind: Kind, (count, near, copies): (usize, usize, usize), rows: usize, cols: usize, row: impl Fn(usize) -> Option<&'b [u8]> + Sync) -> io::Result<(Mat, Buf)> {
        assert!(copies <= near && near < count && rows.is_multiple_of(LANES));
        self.place = Place::Ram;
        let far = self.cores(kind, count - near + copies, rows, cols, |r| row((near * rows + r) % (count * rows)));
        self.place = Place::Vram;
        let near = self.put(&interleave_rows(kind, near * rows, cols, &row))?;
        self.weights += near.size - (copies * wide_bytes(kind, rows, cols)) as u64;
        Ok((far?, near))
    }

    /// As `cores` for one matrix, but every row says its weight type: a new
    /// part starts where the type changes, and only there.  As with `cores`,
    /// `row` is also asked for rows past the last and gives no bytes there.
    pub fn tall<'b>(&mut self, rows: usize, cols: usize, row: impl Fn(usize) -> (Kind, Option<&'b [u8]>) + Sync) -> io::Result<Tall> {
        if rows == 0 {
            return Err(invalid("a matrix without rows"));
        }
        let mut starts = vec![(row(0).0, 0)];
        for r in 1..rows {
            let (kind, before) = (row(r).0, starts[starts.len() - 1].0);
            if kind == before {
                continue;
            }
            if !r.is_multiple_of(LANES) {
                return Err(invalid(format!("the weight type changes from {before:?} to {kind:?} at row {r}, which is no multiple of {LANES}")));
            }
            starts.push((kind, r));
        }
        let ends = starts.iter().skip(1).map(|s| s.1).chain([rows]);
        let parts = starts.iter().zip(ends).map(|(&(kind, at), end)| Ok((self.cores(kind, 1, end - at, cols, |r| row(at + r).1)?, at)));
        Ok(Tall { parts: parts.collect::<io::Result<_>>()? })
    }

    fn wide_mat(&mut self, data: &[u8], kind: Kind, count: usize, rows: usize, cols: usize) -> io::Result<Mat> {
        self.weights += data.len() as u64;
        let (nb, groups) = ((cols / 32) as u32, rows.div_ceil(LANES));
        // matrices of one buffer run side by side; a subgroup gets at least one
        // block of 256 columns, and 32 KB of shared memory are enough for four
        let waves = waves(count * groups * LANES / TEAM, nb, 8, 2);
        Ok(Mat { scales: 0, buf: self.put(data)?, rows: rows as u32, kind, nb, groups: groups as u32, each: (data.len() / count) as u64, waves, wide: true })
    }

    /// Cosine and sine of every angle a head turns by, for `slots` positions:
    /// `turn(p, i)` for pair `i` at position `p`.
    pub fn rotation(&mut self, slots: usize, pairs: usize, turn: impl Fn(usize, usize) -> (f32, f32)) -> io::Result<Buf> {
        let mut v = Vec::with_capacity(slots * pairs * 2);
        for p in 0..slots {
            for i in 0..pairs {
                let (cos, sin) = turn(p, i);
                v.extend([cos, sin]);
            }
        }
        self.floats(&v)
    }

    /// Bytes of weights one pass reads.
    pub fn done(self) -> u64 {
        self.gpu.free(self.stage);
        self.weights
    }
}
