//! Runs an encoder on the GPU.

use std::collections::HashSet;
use std::io;
use std::mem::size_of;

use rayon::prelude::*;

use super::lens::{Lens, order};
use super::{Picture, View, Weights};
use crate::gpu::{Buf, Cmd, Gpu, Loader, Pipe, Place, spv};
use crate::weights::invalid;

/// Tiles of weight rows, and of patches, that vis_dense.comp takes at a time;
/// tiles of queries for vis_attn.comp.
const RT: usize = 4;
const NT: usize = 4;
const QT: usize = 2;
/// Bytes of rows that stay in the cache of the GPU while all weights go by.
/// Without the limit 8464 patches take 80 ms in all matrices, with it 69.
const CACHE: usize = 2 << 20;
/// Every count of patches is filled up to this.
const FULL: usize = 16 * NT;

/// What vis_dense.comp does with a result.
#[derive(Clone, Copy)]
enum How {
    Half,
    Tanh,
    Erf,
    Write,
    Add,
}

/// Tiles for `n` columns, in whole workgroups.
fn wide(n: usize) -> usize {
    n.div_ceil(16).next_multiple_of(RT)
}

/// Matrix with its bias, padded with zeros to whole tiles.
struct Dense {
    w: Buf,
    bias: Buf,
    /// tiles of columns, and workgroups of rows
    cols: u32,
    groups: u32,
}

/// Gains, then biases.
struct Norm(Buf);

struct Layer {
    norms: [Norm; 2],
    qkv: Dense,
    out: Dense,
    up: Dense,
    down: Dense,
}

/// The buffers between the steps, for that many patches.
struct Work {
    patches: usize,
    pixels: Buf,
    taps: Buf,
    turn: Buf,
    /// the patches, and what goes into the next matrix
    x: Buf,
    h: Buf,
    qkv: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    /// the wide part of the ffn, or of the merger
    up: Buf,
    out: Buf,
}

struct Pipes {
    dense: [Pipe; 5],
    norm: Pipe,
    place: Pipe,
    heads: Pipe,
    attn: Pipe,
}

pub struct Eyes {
    lens: Lens,
    patch: Dense,
    table: Buf,
    layers: Vec<Layer>,
    post: Norm,
    merge: [Dense; 2],
    pipes: Pipes,
    cmd: Cmd,
    work: Option<Work>,
}

/// Reads weights by name and remembers which ones.
struct Reader<'a, 'b, W> {
    up: &'a mut Loader<'b>,
    w: &'a W,
    seen: HashSet<String>,
}

impl<W: Weights> Reader<'_, '_, W> {
    fn floats(&mut self, name: String, n: usize) -> io::Result<Vec<f32>> {
        let v = self.w.floats(&name, n)?;
        self.seen.insert(name);
        Ok(v)
    }

    fn halves(&mut self, name: String, rows: usize, cols: usize) -> io::Result<Vec<u16>> {
        let v = self.w.halves(&name, rows, cols)?;
        self.seen.insert(name);
        Ok(v)
    }

    fn norm(&mut self, name: &str, n: usize) -> io::Result<Norm> {
        let mut v = self.floats(format!("{name}.weight"), n)?;
        v.extend(self.floats(format!("{name}.bias"), n)?);
        Ok(Norm(self.up.floats(&v)?))
    }

    fn dense(&mut self, name: &str, rows: usize, cols: usize) -> io::Result<Dense> {
        let m = self.halves(format!("{name}.weight"), rows, cols)?;
        self.tiles(name, m, rows, cols)
    }

    fn tiles(&mut self, name: &str, m: Vec<u16>, rows: usize, cols: usize) -> io::Result<Dense> {
        let mut bias = self.floats(format!("{name}.bias"), rows)?;
        let (across, down) = (cols.div_ceil(16), rows.next_multiple_of(16 * RT) / 16);
        bias.resize(down * 16, 0.0);
        let mut data = vec![0u8; across * down * 512];
        data.par_chunks_mut(across * 512).zip(m.par_chunks(cols * 16)).for_each(|(to, from)| {
            for (r, row) in from.chunks_exact(cols).enumerate() {
                for (c, v) in row.iter().enumerate() {
                    to[(c / 16 * 256 + r * 16 + c % 16) * 2..][..2].copy_from_slice(&v.to_le_bytes());
                }
            }
        });
        Ok(Dense { w: self.up.put(&data)?, bias: self.up.floats(&bias)?, cols: across as u32, groups: (down / RT) as u32 })
    }
}

impl Eyes {
    /// GPU memory it takes: its weights, which may also lie in system memory,
    /// and its buffers for the largest picture.
    pub fn bytes(l: &Lens) -> (u64, u64) {
        let m = |rows: usize, cols: usize| (rows.next_multiple_of(16 * RT) * cols.next_multiple_of(16) * 2) as u64;
        let long = l.d * l.merge * l.merge;
        let layer = m(3 * l.d, l.d) + m(l.d, l.d) + m(l.ffn, l.d) + m(l.d, l.ffn);
        let work: u64 = Work::sizes(l, l.most()).iter().filter(|s| s.1 != Place::Readback).map(|s| s.0).sum();
        // norms and biases are small change
        (l.layers as u64 * layer + m(long, long) + m(l.out, long) + (l.side * l.side * l.d * 4) as u64 + (32 << 20), work)
    }

    pub fn build(up: &mut Loader, lens: Lens, w: &impl Weights) -> io::Result<Eyes> {
        if !up.far {
            return Err(invalid("pictures need a GPU with 16x16 matrix cores"));
        }
        let gpu = up.gpu;
        let l = &lens;
        let (d, long) = (l.d, l.d * l.merge * l.merge);
        let mut r = Reader { up, w, seen: HashSet::new() };
        // Two pictures in a row make a film; for a still one both are the
        // same, so their two matrices add up to one.
        let colours = 3 * l.patch * l.patch;
        let one = r.w.names().iter().any(|n| n == "v.patch_embd.weight.1");
        let first = r.halves("v.patch_embd.weight".into(), d, colours)?;
        let first = if one { add(&first, &r.halves("v.patch_embd.weight.1".into(), d, colours)?) } else { first };
        let patch = r.tiles("v.patch_embd", first, d, colours)?;
        let table = r.floats("v.position_embd.weight".into(), l.side * l.side * d)?;
        let table = r.up.floats(&table)?;
        let mut layers = Vec::new();
        for i in 0..l.layers {
            let n = |t: &str| format!("v.blk.{i}.{t}");
            layers.push(Layer {
                norms: [r.norm(&n("ln1"), d)?, r.norm(&n("ln2"), d)?],
                qkv: r.dense(&n("attn_qkv"), 3 * d, d)?,
                out: r.dense(&n("attn_out"), d, d)?,
                up: r.dense(&n("ffn_up"), l.ffn, d)?,
                down: r.dense(&n("ffn_down"), d, l.ffn)?,
            });
        }
        let post = r.norm("v.post_ln", d)?;
        let merge = [r.dense("mm.0", long, long)?, r.dense("mm.2", l.out, long)?];
        // a part we do not know means that we would calculate something else
        if let Some(n) = w.names().iter().find(|n| !r.seen.contains(*n)) {
            return Err(invalid(format!("the vision file has {n}, which the engine does not know")));
        }
        let deep = (d / l.heads).div_ceil(16) as u32;
        let dense = |how: How| gpu.pipeline(spv!("vis_dense"), 32, &[RT as u32, NT as u32, how as u32, 32]);
        let pipes = Pipes {
            dense: [dense(How::Half)?, dense(How::Tanh)?, dense(How::Erf)?, dense(How::Write)?, dense(How::Add)?],
            norm: gpu.pipeline(spv!("vis_norm"), 64, &[])?,
            place: gpu.pipeline(spv!("vis_place"), 64, &[])?,
            heads: gpu.pipeline(spv!("vis_heads"), 64, &[0, 0, 0, 256])?,
            attn: gpu.pipeline(spv!("vis_attn"), 32, &[QT as u32, deep, 0, 32])?,
        };
        Ok(Eyes { patch, table, layers, post, merge, pipes, cmd: gpu.cmd()?, work: None, lens })
    }

    /// The vectors of a picture.
    pub fn see(&mut self, gpu: &Gpu, p: &Picture) -> io::Result<View> {
        self.record(gpu, p, None)?;
        gpu.run(&self.cmd)?;
        let (n, out) = (p.rows * p.cols, self.lens.out);
        let from = self.work.as_ref().expect("just used").out.slice::<f32>();
        let mut vectors = vec![0f32; n * out];
        let line = wide(out) * 256;
        vectors.par_chunks_mut(out * 16).zip(from.par_chunks(line)).for_each(|(to, from)| {
            for (r, row) in to.chunks_exact_mut(out).enumerate() {
                for (c, part) in row.chunks_mut(16).enumerate() {
                    part.copy_from_slice(&from[c * 256 + r * 16..][..part.len()]);
                }
            }
        });
        Ok(View { key: p.key, rows: p.rows, cols: p.cols, vectors })
    }

    /// Where the time goes, by step.
    #[cfg(test)]
    pub fn profile(&mut self, gpu: &Gpu, p: &Picture) -> io::Result<crate::gpu::Steps> {
        let mut names = Vec::new();
        self.record(gpu, p, Some(&mut names))?;
        crate::gpu::profile(gpu, &self.cmd, &names)
    }

    fn record(&mut self, gpu: &Gpu, p: &Picture, names: Option<&mut Vec<&'static str>>) -> io::Result<()> {
        let l = &self.lens;
        let n = p.rows * p.cols * l.merge * l.merge;
        if n > l.most() {
            return Err(invalid("the picture is too large"));
        }
        if self.work.as_ref().is_none_or(|w| w.patches < n) {
            if let Some(w) = self.work.take() {
                w.free(gpu);
            }
            self.work = Some(Work::new(gpu, l, n)?);
        }
        let w = self.work.as_ref().expect("made above");
        w.fill(l, p);
        let (t, joined) = (n.next_multiple_of(FULL), (n / (l.merge * l.merge)).next_multiple_of(FULL));
        let mut s = Script { gpu, cmd: &self.cmd, pipes: &self.pipes, names };
        s.begin()?;
        let (d, long, hd) = (l.d, l.d * l.merge * l.merge, l.d / l.heads);
        let (dw, tiles) = (wide(d), t / 16);
        s.dense("patches", &self.patch, How::Write, &w.pixels, (3 * l.patch * l.patch).div_ceil(16), &w.x, dw, t);
        s.go("positions", self.pipes.place, [w.x.addr, self.table.addr, w.taps.addr], [d as u32, dw as u32], [n, 1]);
        for y in &self.layers {
            s.norm(&y.norms[0], l, &w.x, &w.h, None, t);
            s.dense("matrices", &y.qkv, How::Half, &w.h, dw, &w.qkv, wide(3 * d), t);
            s.go("heads", self.pipes.heads, [w.qkv.addr, w.turn.addr, w.q.addr, w.k.addr, w.v.addr], [hd, l.heads, wide(3 * d), tiles].map(|v| v as u32), [tiles, l.heads]);
            s.go("attention", self.pipes.attn, [w.q.addr, w.k.addr, w.v.addr, w.h.addr], [n, tiles, hd, dw].map(|v| v as u32), [tiles / QT, l.heads]);
            s.dense("matrices", &y.out, How::Add, &w.h, dw, &w.x, dw, t);
            s.norm(&y.norms[1], l, &w.x, &w.h, None, t);
            s.dense("matrices", &y.up, How::Tanh, &w.h, dw, &w.up, wide(l.ffn), t);
            s.dense("matrices", &y.down, How::Add, &w.up, wide(l.ffn), &w.x, dw, t);
        }
        s.norm(&self.post, l, &w.x, &w.h, Some(wide(long)), t);
        s.dense("merger", &self.merge[0], How::Erf, &w.h, wide(long), &w.up, wide(long), joined);
        s.dense("merger", &self.merge[1], How::Write, &w.up, wide(long), &w.out, wide(l.out), joined);
        gpu.end(&self.cmd)
    }
}

/// Writes steps down that wait for each other.
struct Script<'a> {
    gpu: &'a Gpu,
    cmd: &'a Cmd,
    pipes: &'a Pipes,
    names: Option<&'a mut Vec<&'static str>>,
}

impl Script<'_> {
    fn begin(&self) -> io::Result<()> {
        self.gpu.begin(self.cmd)?;
        if self.names.is_some() {
            self.gpu.reset_stamps(self.cmd);
            self.gpu.stamp(self.cmd, 0);
        }
        Ok(())
    }

    fn go<const A: usize, const N: usize>(&mut self, name: &'static str, pipe: Pipe, places: [u64; A], nums: [u32; N], [x, y]: [usize; 2]) {
        self.gpu.dispatch(self.cmd, pipe, places, nums, [x as u32, y as u32, 1]);
        self.done(name);
    }

    /// The next step waits for this one.
    fn done(&mut self, name: &'static str) {
        if let Some(v) = &mut self.names {
            v.push(name);
            self.gpu.stamp(self.cmd, v.len() as u32);
        }
        self.gpu.barrier(self.cmd);
    }

    /// `rows` rows of `x`, `xwide` tiles wide, times `m` to `y`.
    #[allow(clippy::too_many_arguments)]
    fn dense(&mut self, name: &'static str, m: &Dense, how: How, x: &Buf, xwide: usize, y: &Buf, ywide: usize, rows: usize) {
        let nums = [m.cols, xwide as u32, ywide as u32];
        let each = if matches!(how, How::Write | How::Add) { 4 } else { 2 };
        // as many rows at a time as the cache of the GPU holds
        let part = (CACHE / (xwide * 32)).max(FULL) / FULL * FULL;
        for from in (0..rows).step_by(part) {
            let y = y.addr + (from * ywide * 16 * each) as u64;
            let places = [m.w.addr, m.bias.addr, x.addr + (from * xwide * 32) as u64, y, y];
            self.gpu.dispatch(self.cmd, self.pipes.dense[how as usize], places, nums, [(rows - from).min(part).div_ceil(FULL) as u32, m.groups, 1]);
        }
        self.done(name);
    }

    /// With `join` the patches of a token become one row of that many tiles.
    fn norm(&mut self, m: &Norm, l: &Lens, x: &Buf, y: &Buf, join: Option<usize>, rows: usize) {
        let (n, by) = (l.d as u32, if join.is_some() { l.merge * l.merge } else { 1 });
        let nums = [n, wide(l.d) as u32, join.unwrap_or(wide(l.d)) as u32, l.eps.to_bits(), by as u32, n, 1];
        self.go("norms", self.pipes.norm, [x.addr, m.0.addr, m.0.addr + n as u64 * 4, y.addr], nums, [rows / 16, 1]);
    }
}

impl Work {
    /// Bytes and place of every buffer, in the order of the fields.
    fn sizes(l: &Lens, patches: usize) -> [(u64, Place); 11] {
        let t = patches.next_multiple_of(FULL);
        let joined = (patches / (l.merge * l.merge)).next_multiple_of(FULL);
        let long = l.d * l.merge * l.merge;
        let tiles = |rows: usize, cols: usize, each: usize| (rows * wide(cols) * 16 * each) as u64;
        let heads = (t * l.heads * (l.d / l.heads).next_multiple_of(16) * 2) as u64;
        let (gpu, cpu) = (Place::Vram, Place::VramMapped);
        [
            ((t * (3 * l.patch * l.patch).next_multiple_of(16) * 2) as u64, cpu),
            ((t * size_of::<([u32; 4], [f32; 4])>()) as u64, cpu),
            ((t * l.pairs() * 8) as u64, cpu),
            (tiles(t, l.d, 4), gpu),
            (tiles(t, l.d, 2).max(tiles(joined, long, 2)), gpu),
            (tiles(t, 3 * l.d, 2), gpu),
            (heads, gpu),
            (heads, gpu),
            (heads, gpu),
            (tiles(t, l.ffn, 2).max(tiles(joined, long, 2)), gpu),
            (tiles(joined, l.out, 4), Place::Readback),
        ]
    }

    fn new(gpu: &Gpu, l: &Lens, patches: usize) -> io::Result<Work> {
        let mut made: Vec<Buf> = Vec::new();
        for (size, place) in Work::sizes(l, patches) {
            match gpu.buffer(size, place) {
                Ok(b) => made.push(b),
                Err(e) => {
                    made.into_iter().for_each(|b| gpu.free(b));
                    return Err(e);
                }
            }
        }
        let Ok([pixels, taps, turn, x, h, qkv, q, k, v, up, out]) = <[Buf; 11]>::try_from(made) else { unreachable!("eleven sizes") };
        Ok(Work { patches, pixels, taps, turn, x, h, qkv, q, k, v, up, out })
    }

    fn free(self, gpu: &Gpu) {
        let Work { patches: _, pixels, taps, turn, x, h, qkv, q, k, v, up, out } = self;
        [pixels, taps, turn, x, h, qkv, q, k, v, up, out].into_iter().for_each(|b| gpu.free(b));
    }

    /// Everything the GPU has to know about this picture.
    fn fill(&self, l: &Lens, p: &Picture) {
        let (rows, cols) = (p.rows * l.merge, p.cols * l.merge);
        let at: Vec<(usize, usize)> = order(rows, cols, l.merge).collect();
        let line = (3 * l.patch * l.patch).div_ceil(16) * 256;
        self.pixels.slice::<u16>().par_chunks_mut(line).zip(at.par_chunks(16)).for_each(|(to, at)| {
            // GPU memory is slow to write in small pieces
            let mut own = vec![0u16; line];
            l.pixels(p, at, &mut own);
            to.copy_from_slice(&own);
        });
        let taps: Vec<_> = at.iter().map(|&a| l.tap(a, (rows, cols))).collect();
        self.taps.slice()[..taps.len()].copy_from_slice(&taps);
        let pairs = l.pairs();
        let turns: Vec<[f32; 2]> = (0..rows.max(cols)).flat_map(|r| (0..pairs).map(move |i| (r, i))).map(|(r, i)| l.angle(i, (r, r))).map(|a| [a.cos(), a.sin()]).collect();
        let mut turn = Vec::with_capacity(at.len() * pairs);
        for &(r, c) in &at {
            // the first half of the pairs goes by rows
            turn.extend_from_slice(&turns[r * pairs..][..pairs / 2]);
            turn.extend_from_slice(&turns[c * pairs + pairs / 2..][..pairs - pairs / 2]);
        }
        self.turn.slice()[..turn.len()].copy_from_slice(&turn);
    }
}

/// Sum of two matrices.
fn add(a: &[u16], b: &[u16]) -> Vec<u16> {
    use crate::weights::{f16_to_f32, f32_to_f16};
    a.iter().zip(b).map(|(&a, &b)| f32_to_f16(f16_to_f32(a) + f16_to_f32(b))).collect()
}
