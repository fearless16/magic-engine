//! The compiled kernels that more than one model uses.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::io;

use super::mat::{Mat, Tall};
use super::vk::{Gpu, Pipe};
use crate::rows::MAX_ROWS;
use crate::weights::{Kind, invalid};

/// Positions whose scores attention holds at a time (attn.comp).
pub const STRETCH: usize = 4096;
/// Values per head that attention takes at most (HALVES in attn.comp).
pub const WIDEST_HEAD: usize = 512;
/// Subgroups that share the work of one attention head.
const ATTN_WAVES: u32 = 8;

// What a matmul does with its result: the modes of matmul.glsl and
// matmul_f16.comp.  The last four are for the matrices of the chosen experts:
// each for all rows of a pass, or for batches of 16 that chose it.
pub const WRITE: u32 = 0;
pub const ADD: u32 = 1;
pub const FIRST: u32 = 3;
pub const SECOND: u32 = 4;
pub const FIRST_OF_CROWD: u32 = 5;
pub const SECOND_OF_CROWD: u32 = 6;

/// How a row becomes the input of a matrix: the modes of quant.comp.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Acts {
    /// x
    Plain,
    /// rmsnorm(x) * gain
    Normed,
    /// silu(x) times the `n` values after it
    Silu,
    /// x * sigmoid(y)
    Gated,
    /// x += rmsnorm(y) * post, then as `Normed`
    Joined,
    /// x += y, then as `Normed`
    Added,
}

/// Lanes for a step over `n` values in blocks of 32.
fn lanes(n: usize) -> u32 {
    (n as u32 / 32).next_power_of_two().clamp(64, 512)
}

/// attn.comp: `seen` positions at most, `picked` by index.comp, `long` if
/// far_sum.comp did the older part.
pub(super) fn attention(gpu: &Gpu, seen: usize, picked: bool, long: bool) -> io::Result<Pipe> {
    gpu.pipeline(spv!("attn"), 64, &[seen as u32, picked as u32, long as u32, 64 * ATTN_WAVES])
}

/// Rows of x and blocks of 16 weight rows in one workgroup of matmul_wide.comp.
/// More of both share more loads, but make fewer workgroups.
pub(super) fn wide_shape(large: bool) -> [u32; 2] {
    if large { [128, 2] } else { [64, 1] }
}

pub struct Pipes {
    /// by whether it runs on the matrix cores, weight type, mode and subgroups
    /// per workgroup: 1, 2, 4 and 8 rows at a time, or 16, 32, 48 and 64
    mul: HashMap<(bool, Kind, u32, usize), [Pipe; 4]>,
    /// the same for passes of more than `MAX_ROWS` rows (matmul_wide.comp), by
    /// weight type, subgroups and whether the matrix is large
    wide: HashMap<(Kind, usize, bool), Pipe>,
    /// Rows of the widest pass; `need` prepares for it.
    pub widest: usize,
    /// by mode, lanes and whether the values go out as f16 for `wide`
    quant: HashMap<(Acts, u32, bool), Pipe>,
    pub(super) split: Pipe,
    pub(super) attn: Pipe,
    /// the same for heads that share their keys, see `share_keys`
    pub(super) shared: Option<Pipe>,
    pub(super) choose: Pipe,
}

impl Pipes {
    /// From now on heads read the keys they share together, on the matrix cores
    /// (attn_cm.comp).  Only for rows that see at most 2048 positions and what
    /// follows the last whole block, without a window; `spread` says that the
    /// GPU spreads matrices over its lanes as the kernel expects.
    pub fn share_keys(&mut self, gpu: &Gpu, (nh, nkv, hd): (usize, usize, usize), picked: bool, spread: bool) -> io::Result<()> {
        if spread && (2..=16).contains(&(nh / nkv)) && nh.is_multiple_of(nkv) && hd.is_multiple_of(64) {
            self.shared = Some(gpu.pipeline(spv!("attn_cm"), 32, &[hd as u32, (nh / nkv) as u32, picked as u32, 256])?);
        }
        Ok(())
    }

    /// `seen`: positions a row looks at, at most; `picked`: chosen by index.comp.
    pub fn new(gpu: &Gpu, seen: usize, picked: bool) -> io::Result<Pipes> {
        Ok(Pipes {
            mul: HashMap::new(),
            wide: HashMap::new(),
            widest: MAX_ROWS,
            quant: HashMap::new(),
            split: gpu.pipeline(spv!("split"), 64, &[])?,
            attn: attention(gpu, seen, picked, false)?,
            shared: None,
            choose: gpu.pipeline(spv!("choose"), 64, &[0, 0, 0, 1024])?,
        })
    }

    /// The pipeline that multiplies `rows` rows, and how often it has to run
    /// for `groups` of 64 weight rows.
    pub fn mul(&self, m: &Mat, mode: u32, rows: u32, groups: u32) -> (Pipe, [u32; 3]) {
        if let (true, Some(&pipe)) = (rows > MAX_ROWS as u32 && mode == WRITE, self.wide.get(&(m.kind, m.waves, m.large()))) {
            let [at_once, teams] = wide_shape(m.large());
            return (pipe, [rows.div_ceil(at_once), m.teams(groups).div_ceil(teams), 1]);
        }
        let (ix, at_once) = if m.wide {
            let blocks = rows.div_ceil(16).min(4);
            (blocks - 1, blocks * 16)
        } else {
            let at_once = rows.min(8).next_power_of_two();
            (at_once.ilog2(), at_once)
        };
        (self.mul[&(m.wide, m.kind, mode, m.waves)][ix as usize], [rows.div_ceil(at_once), m.teams(groups), 1])
    }

    pub fn quant(&self, how: Acts, n: usize, half: bool) -> Pipe {
        self.quant[&(how, lanes(n), half)]
    }

    pub fn need(&mut self, gpu: &Gpu, m: &Mat, mode: u32) -> io::Result<()> {
        if let Entry::Vacant(e) = self.mul.entry((m.wide, m.kind, mode, m.waves)) {
            let (spv, lanes, rows): (&[u8], u32, [u32; 4]) = match m.kind {
                _ if m.wide && mode >= FIRST_OF_CROWD => (spv!("matmul_f16"), 32, [16; 4]),
                _ if m.wide => (spv!("matmul_f16"), 32, [16, 32, 48, 64]),
                Kind::Q8 => (spv!("matmul"), 64, [1, 2, 4, 8]),
                Kind::Q4K => (spv!("matmul_q4k"), 64, [1, 2, 4, 8]),
                k => return Err(invalid(format!("{k:?} weights need a GPU with matrix cores"))),
            };
            let one = |rows: u32| gpu.pipeline(spv, lanes, &[rows, mode, 0, lanes << m.waves, m.kind.code()]);
            let first = one(rows[0])?;
            let or_first = |rows_now: u32| if rows_now == rows[0] { Ok(first) } else { one(rows_now) };
            e.insert([first, or_first(rows[1])?, or_first(rows[2])?, or_first(rows[3])?]);
        }
        let wide = m.wide && mode == WRITE && self.widest > MAX_ROWS;
        if let (true, Entry::Vacant(e)) = (wide, self.wide.entry((m.kind, m.waves, m.large()))) {
            let [rows, teams] = wide_shape(m.large());
            e.insert(gpu.pipeline(spv!("matmul_wide"), 32, &[rows, teams, 1 << m.waves, 32, m.kind.code()])?);
        }
        Ok(())
    }

    pub fn need_tall(&mut self, gpu: &Gpu, m: &Tall, mode: u32) -> io::Result<()> {
        m.parts.iter().try_for_each(|(m, _)| self.need(gpu, m, mode))
    }

    pub fn need_quant(&mut self, gpu: &Gpu, how: Acts, n: usize, half: bool) -> io::Result<()> {
        if let Entry::Vacant(e) = self.quant.entry((how, lanes(n), half)) {
            e.insert(gpu.pipeline(spv!("quant"), 64, &[how as u32, half as u32, 0, lanes(n)])?);
        }
        Ok(())
    }
}
