//! Reads weights from a GGUF file and lays them out for the GPU.  The bits of
//! the file are kept as they are; only their order changes.

use std::fs::File;
use std::io;
use std::os::windows::fs::FileExt;
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use crate::loader::gguf::{GgufFileIndex, GgufTensorInfo, GgufValue, scan_gguf};
use crate::mem;

pub const LANES: usize = 64;

pub fn invalid(m: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, m.into())
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 31) as i32;
    let m = (h & 1023) as f32;
    match e {
        0 => sign * m * 2f32.powi(-24),
        31 => sign * f32::INFINITY,
        _ => sign * (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

pub fn f32_to_f16(v: f32) -> u16 {
    // too large becomes the largest number, not infinity
    let b = v.abs().to_bits();
    let e = (b >> 23) as i32 - 127 + 15;
    let half = match e {
        ..=0 => (v.abs() * 2f32.powi(24)).round() as u16,
        31.. => 0x7bff,
        _ => (((e as u32) << 10) + ((b >> 12) & 0x7ff).div_ceil(2)).min(0x7bff) as u16,
    };
    half | if v < 0.0 { 0x8000 } else { 0 }
}

/// How a matrix is stored: the exact types of the file format.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Kind {
    /// Per 32 values: an f16 scale and 32 int8.
    Q8,
    /// Per 256 values: f16 scale and offset factors, 6-bit scales and offsets
    /// for 8 blocks of 32, then 4-bit values.
    Q4K,
    /// The same with 5-bit values.
    Q5K,
    /// Per 256 values: 16 int8 scales with one f16 factor, 6-bit values.
    Q6K,
    /// Per 256 values: 8 6-bit scales with one f16 factor, 4-bit numbers of
    /// entries in a fixed table.
    Iq4,
}

/// The values IQ4 types stand for.
const TABLE: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

impl Kind {
    pub fn of(ggml_type: u32) -> Option<Kind> {
        match ggml_type {
            8 => Some(Kind::Q8),
            12 => Some(Kind::Q4K),
            13 => Some(Kind::Q5K),
            14 => Some(Kind::Q6K),
            23 => Some(Kind::Iq4),
            _ => None,
        }
    }
    /// By the name `magic probe` takes.
    pub fn named(name: &str) -> Option<Kind> {
        [("q8", Kind::Q8), ("q4k", Kind::Q4K), ("q5k", Kind::Q5K), ("q6k", Kind::Q6K), ("iq4", Kind::Iq4)].into_iter().find(|k| k.0 == name).map(|k| k.1)
    }
    /// The kernels without matrix cores (matmul.glsl) know this type.
    pub fn plain(self) -> bool {
        matches!(self, Kind::Q8 | Kind::Q4K)
    }
    /// Its number in matmul_f16.comp.
    pub fn code(self) -> u32 {
        match self {
            Kind::Q4K => 0,
            Kind::Q5K => 1,
            Kind::Q6K => 2,
            Kind::Iq4 => 3,
            Kind::Q8 => 4,
        }
    }
    /// (values, bytes) of one block.
    fn block(self) -> (usize, usize) {
        match self {
            Kind::Q8 => (32, 34),
            Kind::Q4K => (256, 144),
            Kind::Q5K => (256, 176),
            Kind::Q6K => (256, 210),
            Kind::Iq4 => (256, 136),
        }
    }
    /// 32-value blocks a subgroup cannot split further.
    pub fn unit(self) -> u32 {
        (self.block().0 / 32) as u32
    }

    /// The stored number of all 256 weights of a block (not for Q8).
    fn numbers(self, b: &[u8]) -> [u8; 256] {
        let half = |b: u8, high: bool| if high { b >> 4 } else { b & 15 };
        std::array::from_fn(|i| match self {
            Kind::Q8 => unreachable!("has no blocks of 256"),
            Kind::Q4K => half(b[16 + i / 64 * 32 + i % 32], i % 64 > 31),
            Kind::Q5K => half(b[48 + i / 64 * 32 + i % 32], i % 64 > 31) | (b[16 + i % 32] >> (i / 32) & 1) << 4,
            Kind::Q6K => half(b[i / 128 * 64 + i % 64], i % 128 > 63) | (b[128 + i / 128 * 32 + i % 32] >> (i % 128 / 32 * 2) & 3) << 4,
            Kind::Iq4 => half(b[8 + i / 32 * 16 + i % 16], i % 32 > 15),
        })
    }

    /// Scale and offset of the 16 weights from 16 * k on (not for Q8).
    fn scale(self, b: &[u8], k: usize) -> (f32, f32) {
        let half = |at: usize| f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]));
        match self {
            Kind::Q8 => unreachable!("has no blocks of 256"),
            Kind::Q4K | Kind::Q5K => {
                let (s, k) = (&b[4..16], k / 2);
                let (sc, mn) = if k < 4 {
                    (s[k] & 63, s[4 + k] & 63)
                } else {
                    ((s[4 + k] & 15) | (s[k - 4] >> 6) << 4, (s[4 + k] >> 4) | (s[k] >> 6) << 4)
                };
                (half(0) * sc as f32, half(2) * mn as f32)
            }
            Kind::Q6K => {
                let sc = half(208) * (b[192 + k] as i8) as f32;
                (sc, 32.0 * sc)
            }
            Kind::Iq4 => {
                let k = k / 2;
                let low = b[4 + k / 2] >> (k % 2 * 4) & 15;
                let high = u16::from_le_bytes([b[2], b[3]]) >> (2 * k) & 3;
                (half(0) * ((low as u16 | high << 4) as f32 - 32.0), 0.0)
            }
        }
    }
}

/// A matrix with the bytes of the file.
pub struct Raw {
    pub kind: Kind,
    pub rows: usize,
    pub cols: usize,
    data: Vec<u8>,
}

impl Raw {
    #[cfg(test)]
    pub fn noise(kind: Kind, rows: usize, cols: usize, mut next: impl FnMut() -> u32) -> Raw {
        let (n, b) = kind.block();
        let mut data: Vec<u8> = (0..rows * cols / n * b).map(|_| next() as u8).collect();
        for blk in data.chunks_exact_mut(b) {
            // sane half floats
            let halves: &[usize] = match kind {
                Kind::Q4K | Kind::Q5K => &[1, 3],
                Kind::Q6K => &[209],
                _ => &[1],
            };
            halves.iter().for_each(|&i| blk[i] = 0x14 | blk[i] & 3);
        }
        Raw { kind, rows, cols, data }
    }

    /// Bytes it takes.
    pub fn bytes(&self) -> u64 {
        self.data.len() as u64
    }

    fn stride(&self) -> usize {
        let (n, b) = self.kind.block();
        self.cols / n * b
    }

    pub fn row(&self, r: usize) -> Option<&[u8]> {
        let s = self.stride();
        self.data.get(r * s..(r + 1) * s)
    }

    /// Part `part` of row `r` if every row is cut into pieces of `cols` weights.
    pub fn piece(&self, r: usize, part: usize, cols: usize) -> Option<&[u8]> {
        let (n, b) = self.kind.block();
        let bytes = cols / n * b;
        self.row(r)?.get(part * bytes..(part + 1) * bytes)
    }

    /// Row `r` as numbers; false if there is no such row.
    pub fn read(&self, r: usize, out: &mut [f32]) -> bool {
        let Some(b) = self.row(r) else { return false };
        match self.kind {
            Kind::Q8 => {
                for (o, b) in out.chunks_exact_mut(32).zip(b.chunks_exact(34)) {
                    let sc = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                    for (o, &q) in o.iter_mut().zip(&b[2..]) {
                        *o = sc * (q as i8) as f32;
                    }
                }
            }
            kind => {
                for (o, b) in out.chunks_exact_mut(256).zip(b.chunks_exact(kind.block().1)) {
                    let n = kind.numbers(b);
                    for (k, (o, n)) in o.chunks_exact_mut(16).zip(n.chunks_exact(16)).enumerate() {
                        let (sc, mn) = kind.scale(b, k);
                        for (o, &n) in o.iter_mut().zip(n) {
                            *o = if kind == Kind::Iq4 { sc * TABLE[n as usize] as f32 } else { sc * n as f32 - mn };
                        }
                    }
                }
            }
        }
        true
    }
}

impl Raw {
    /// The embedding of a token, if this is the matrix that holds them.
    pub fn token(&self, tok: u32, out: &mut [f32]) -> io::Result<()> {
        if self.read(tok as usize, out) { Ok(()) } else { Err(invalid("token outside the vocabulary")) }
    }
}

/// All files of a model that comes in several, the first one first.
pub fn parts(path: &Path) -> Vec<PathBuf> {
    let split = || {
        let stem = path.file_stem()?.to_str()?;
        let (head, count) = stem.rsplit_once("-of-")?;
        let head = head.strip_suffix("-00001")?;
        let n: usize = count.parse().ok().filter(|n| (2..=999).contains(n) && count.len() == 5)?;
        Some((1..=n).map(|i| path.with_file_name(format!("{head}-{i:05}-of-{count}.gguf"))).collect())
    };
    split().unwrap_or_else(|| vec![path.to_path_buf()])
}

/// A table that stays in its file: only the rows a pass needs are read, and
/// Windows keeps the used ones in memory that is free anyway.
pub struct Table {
    file: File,
    at: u64,
    pub rows: u64,
    pub cols: usize,
}

impl Table {
    const BLOCK: usize = 18; // f16 scale, 32 4-bit numbers

    pub fn size(&self) -> u64 {
        self.rows * (self.cols / 32 * Self::BLOCK) as u64
    }

    /// Reads the whole table once in the background, so that Windows has it in
    /// memory that is free anyway; it gives it back when a program needs it.
    pub fn warm(&self) -> io::Result<()> {
        let size = self.size();
        let (free, total) = mem::ram();
        if free < size + total / 4 {
            return Ok(()); // it would push out what other programs use
        }
        let file = self.file.try_clone()?;
        let (mut at, end) = (self.at, self.at + size);
        std::thread::spawn(move || {
            let mut b = vec![0u8; 8 << 20];
            while at < end {
                match file.seek_read(&mut b, at) {
                    Ok(n) if n > 0 => at += n as u64,
                    _ => return, // the rows are read again when they are needed
                }
            }
        });
        Ok(())
    }

    pub fn read(&self, row: u64, out: &mut [f32]) -> io::Result<()> {
        let mut b = [0u8; 1024];
        let n = self.cols / 32 * Self::BLOCK;
        if row >= self.rows || out.len() != self.cols {
            return Err(invalid("row outside the table"));
        }
        let mut got = 0;
        while got < n {
            match self.file.seek_read(&mut b[got..n], self.at + row * n as u64 + got as u64)? {
                0 => return Err(invalid("the table ends too early")),
                k => got += k,
            }
        }
        for (o, b) in out.chunks_exact_mut(32).zip(b.chunks_exact(Self::BLOCK)) {
            let sc = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
            for (i, o) in o.iter_mut().enumerate() {
                *o = sc * TABLE[(b[2 + i % 16] >> (i / 16 * 4) & 15) as usize] as f32;
            }
        }
        Ok(())
    }
}

pub struct Source {
    files: Vec<(File, u64, Vec<GgufTensorInfo>)>,
    pub idx: GgufFileIndex,
}

impl Source {
    pub fn open(path: &Path, idx: GgufFileIndex) -> io::Result<Source> {
        let mut files = Vec::new();
        for (i, p) in parts(path).iter().enumerate() {
            let file = File::open(p).map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", p.display())))?;
            let tensors = if i == 0 { idx.tensors.clone() } else { scan_gguf(p)?.tensors };
            files.push((file.metadata()?.len(), file, tensors));
        }
        Ok(Source { files: files.into_iter().map(|(n, f, t)| (f, n, t)).collect(), idx })
    }

    /// Bytes of all files of the model.
    pub fn size(&self) -> u64 {
        self.files.iter().map(|f| f.1).sum()
    }

    fn find(&self, name: &str) -> io::Result<(&File, u64, &GgufTensorInfo)> {
        let hit = self.files.iter().find_map(|(f, n, t)| t.iter().find(|t| t.name == name).map(|t| (f, *n, t)));
        hit.ok_or_else(|| invalid(format!("missing tensor {name}")))
    }

    /// An IQ4_NL table that is used straight from its file.
    pub fn table(&self, name: &str) -> io::Result<Table> {
        let (file, len, t) = self.find(name)?;
        let &[cols, rows] = t.dimensions.as_slice() else { return Err(invalid(format!("{name}: expected a table"))) };
        if t.ggml_type != 20 || !cols.is_multiple_of(32) || !(32..=1792).contains(&cols) {
            return Err(invalid(format!("{name}: expected IQ4_NL rows")));
        }
        let size = rows.checked_mul(cols / 32 * Table::BLOCK as u64);
        if size.and_then(|s| s.checked_add(t.data_offset)).is_none_or(|end| end > len) {
            return Err(invalid(format!("{name}: the file ends too early")));
        }
        Ok(Table { file: file.try_clone()?, at: t.data_offset, rows, cols: cols as usize })
    }

    fn bytes(&self, name: &str) -> io::Result<(Vec<u8>, u32, Vec<usize>)> {
        let (file, len, t) = self.find(name)?;
        let dims: Vec<usize> = t.dimensions.iter().map(|&d| d as usize).collect();
        let n = dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d)).filter(|&n| n > 0 && n < 1 << 40).ok_or_else(|| invalid(format!("{name}: impossible size {dims:?}")))?;
        let size = match t.ggml_type {
            0 => n * 4,
            1 | 30 => n * 2,
            k => {
                let (v, b) = Kind::of(k).ok_or_else(|| invalid(format!("{name}: weight type {k} is not supported yet")))?.block();
                if !dims[0].is_multiple_of(v) {
                    return Err(invalid(format!("{name}: row length {} is not a multiple of {v}", dims[0])));
                }
                n / v * b
            }
        };
        let (ty, at) = (t.ggml_type, t.data_offset);
        if at.checked_add(size as u64).is_none_or(|end| end > len) {
            return Err(invalid(format!("{name}: the file ends too early")));
        }
        let mut data = vec![0u8; size];
        const PART: usize = 4 << 20;
        data.par_chunks_mut(PART).enumerate().try_for_each(|(i, mut part)| {
            let mut at = at + (i * PART) as u64;
            while !part.is_empty() {
                let n = file.seek_read(part, at)?;
                if n == 0 {
                    return Err(invalid(format!("{name}: the file ends too early")));
                }
                at += n as u64;
                part = &mut part[n..];
            }
            Ok(())
        })?;
        Ok((data, ty, dims))
    }

    pub fn matrix(&self, name: &str) -> io::Result<Raw> {
        let (data, ty, dims) = self.bytes(name)?;
        let kind = Kind::of(ty).filter(|_| dims.len() == 2).ok_or_else(|| invalid(format!("{name}: expected a Q8_0 or Q4_K matrix")))?;
        Ok(Raw { kind, rows: dims[1], cols: dims[0], data })
    }

    /// `count` matrices of the same shape, one under the other.
    pub fn stack(&self, name: &str, count: usize, rows: usize, cols: usize) -> io::Result<Raw> {
        let (data, ty, dims) = self.bytes(name)?;
        match Kind::of(ty) {
            Some(kind) if dims == [cols, rows, count] => Ok(Raw { kind, rows: rows * count, cols, data }),
            _ => Err(invalid(format!("{name}: is {dims:?} of type {ty}, but the model needs {count} matrices of {rows} x {cols}"))),
        }
    }

    /// A small matrix of plain numbers, `rows` x `cols`, as stored; true if
    /// it is bf16 and not f32.
    pub fn loose(&self, name: &str, rows: usize, cols: usize) -> io::Result<(Vec<u8>, bool)> {
        let (data, ty, dims) = self.bytes(name)?;
        let n: usize = dims.iter().product();
        if ![0, 30].contains(&ty) || dims[0] != cols || n != rows * cols {
            return Err(invalid(format!("{name}: is {dims:?} of type {ty}, but the model needs {rows} x {cols} plain numbers")));
        }
        Ok((data, ty == 30))
    }

    /// Like `matrix`, but turns bf16 into int8.  That loses precision, so it
    /// is for guessers only and never for the exact model.
    pub fn guesser_matrix(&self, name: &str) -> io::Result<Raw> {
        if self.find(name)?.2.ggml_type != 30 {
            return self.matrix(name);
        }
        let (data, _, dims) = self.bytes(name)?;
        if dims.len() != 2 || !dims[0].is_multiple_of(32) {
            return Err(invalid(format!("{name}: expected a matrix with rows of 32 values")));
        }
        Ok(Raw { kind: Kind::Q8, rows: dims[1], cols: dims[0], data: bf16_to_q8(&data) })
    }

    /// A matrix as f16, whatever its type is.  Exact for f16; scales times
    /// whole numbers are rounded to 11 bits.
    pub fn halves(&self, name: &str, rows: usize, cols: usize) -> io::Result<Vec<u16>> {
        let (data, ty, dims) = self.bytes(name)?;
        if dims.iter().product::<usize>() != rows * cols {
            return Err(invalid(format!("{name}: is {dims:?}, but the model needs {rows} x {cols}")));
        }
        let two = |c: &[u8]| u16::from_le_bytes([c[0], c[1]]);
        Ok(match ty {
            0 => data.par_chunks_exact(4).map(|c| f32_to_f16(f32::from_le_bytes([c[0], c[1], c[2], c[3]]))).collect(),
            1 => data.par_chunks_exact(2).map(two).collect(),
            30 => data.par_chunks_exact(2).map(|c| f32_to_f16(bf16_to_f32(two(c)))).collect(),
            _ => {
                let raw = Raw { kind: Kind::of(ty).expect("`bytes` checked it"), rows, cols, data };
                let mut out = vec![0u16; rows * cols];
                out.par_chunks_mut(cols).enumerate().for_each(|(r, o)| {
                    let mut row = vec![0f32; cols];
                    raw.read(r, &mut row);
                    o.iter_mut().zip(&row).for_each(|(o, v)| *o = f32_to_f16(*v));
                });
                out
            }
        })
    }

    /// `n` numbers.  The shaders trust the sizes, so a file that disagrees
    /// with its own metadata must not get past this point.
    pub fn vector(&self, name: &str, n: usize) -> io::Result<Vec<f32>> {
        let (b, ty, _) = self.bytes(name)?;
        if ty == 1 && b.len() == n * 2 {
            return Ok(b.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect());
        }
        if ty != 0 || b.len() != n * 4 {
            return Err(invalid(format!("{name}: expected {n} f32 values")));
        }
        Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    /// A bf16 table as stored.
    pub fn bf16(&self, name: &str) -> io::Result<Vec<u16>> {
        let (b, ty, _) = self.bytes(name)?;
        if ty != 30 {
            return Err(invalid(format!("{name}: expected bf16")));
        }
        Ok(b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
    }

    fn get(&self, key: &str) -> io::Result<&GgufValue> {
        let arch = self.idx.architecture().unwrap_or("unknown");
        self.idx.metadata(&format!("{arch}.{key}")).ok_or_else(|| invalid(format!("missing {arch}.{key}")))
    }

    pub fn int(&self, key: &str) -> io::Result<usize> {
        whole(self.get(key)?).ok_or_else(|| invalid(format!("{key} is not a whole number")))
    }

    pub fn float(&self, key: &str) -> io::Result<f32> {
        self.get(key)?.as_f32().ok_or_else(|| invalid(format!("{key} is not a number")))
    }

    pub fn list(&self, key: &str) -> io::Result<Vec<usize>> {
        let v = self.get(key)?.as_array().ok_or_else(|| invalid(format!("{key} is not a list")))?;
        v.iter().map(|v| whole(v).ok_or_else(|| invalid(format!("{key} holds something else than whole numbers")))).collect()
    }
}

/// Whole number or yes/no value of the metadata.
pub fn whole(v: &GgufValue) -> Option<usize> {
    match v {
        GgufValue::Int32(n) => usize::try_from(*n).ok(),
        GgufValue::Int64(n) => usize::try_from(*n).ok(),
        GgufValue::Bool(b) => Some(*b as usize),
        v => v.as_u64().map(|v| v as usize),
    }
}

impl Raw {
    /// Itself, if it has this shape.
    pub fn sized(self, name: &str, rows: usize, cols: usize) -> io::Result<Raw> {
        if (self.rows, self.cols) != (rows, cols) {
            return Err(invalid(format!("{name}: is {} x {}, but the model needs {rows} x {cols}", self.rows, self.cols)));
        }
        Ok(self)
    }
}

fn bf16_to_q8(b: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; b.len() / 64 * 34];
    out.par_chunks_mut(34).zip(b.par_chunks(64)).for_each(|(o, b)| {
        let v: Vec<f32> = b.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
        let mx = v.iter().fold(0f32, |m, x| m.max(x.abs()));
        let sc = f32_to_f16(mx / 127.0);
        o[..2].copy_from_slice(&sc.to_le_bytes());
        let inv = if sc > 0 { 1.0 / f16_to_f32(sc) } else { 0.0 };
        for (o, v) in o[2..].iter_mut().zip(v) {
            *o = (v * inv).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    });
    out
}

/// Stacks matrices of the same width and interleaves 64 rows word by word, so
/// the 64 lanes of a subgroup read consecutive memory.  Returns the bytes and
/// where the scales of Q8 start (Q4K keeps its scales in the blocks).
pub fn interleave(parts: &[Raw]) -> io::Result<(Vec<u8>, usize)> {
    let (kind, cols, stride) = (parts[0].kind, parts[0].cols, parts[0].stride());
    if parts.iter().any(|p| p.kind != kind || p.cols != cols) {
        return Err(invalid("matrices of one layer have different weight types"));
    }
    let rows: usize = parts.iter().map(|p| p.rows).sum();
    let row = |mut r: usize| -> &[u8] {
        for p in parts {
            if r < p.rows {
                return p.row(r).expect("inside the matrix");
            }
            r -= p.rows;
        }
        unreachable!()
    };
    let lanes = |g: usize| (0..LANES.min(rows - g * LANES)).map(move |l| (l, g * LANES + l));
    let groups = rows.div_ceil(LANES);
    match kind {
        Kind::Q8 => {
            let nb = cols / 32;
            let (gw, gs) = (nb * 32 * LANES, nb * LANES * 2);
            let mut out = vec![0u8; groups * (gw + gs)];
            let (w, s) = out.split_at_mut(groups * gw);
            w.par_chunks_mut(gw).zip(s.par_chunks_mut(gs)).enumerate().for_each(|(g, (w, s))| {
                for (lane, r) in lanes(g) {
                    for (b, blk) in row(r).chunks_exact(34).enumerate() {
                        let at = (b * LANES + lane) * 2;
                        s[at..at + 2].copy_from_slice(&blk[..2]);
                        for (k, word) in blk[2..].chunks_exact(4).enumerate() {
                            let at = ((b * 8 + k) * LANES + lane) * 4;
                            w[at..at + 4].copy_from_slice(word);
                        }
                    }
                }
            });
            Ok((out, groups * gw))
        }
        Kind::Q4K => {
            let mut out = vec![0u8; groups * LANES * stride];
            out.par_chunks_mut(LANES * stride).enumerate().for_each(|(g, w)| {
                for (lane, r) in lanes(g) {
                    for (b, blk) in row(r).chunks_exact(144).enumerate() {
                        for (k, word) in blk.chunks_exact(4).enumerate() {
                            // the shader wants the 6-bit scales first, then the two factors
                            let k = [3, 0, 1, 2].get(k).copied().unwrap_or(k);
                            let at = ((b * 36 + k) * LANES + lane) * 4;
                            w[at..at + 4].copy_from_slice(word);
                        }
                    }
                }
            });
            Ok((out, 0))
        }
        _ => Err(invalid(format!("{kind:?} weights need a GPU with matrix cores"))),
    }
}

/// Rows of plain numbers for matf.comp: 64 rows, 16 bytes of each at a time,
/// zeros where there are none.
pub fn interleave_words(data: &[u8], row_bytes: usize) -> Vec<u8> {
    let rows = data.len() / row_bytes;
    let group = LANES * row_bytes;
    let mut out = vec![0u8; rows.div_ceil(LANES) * group];
    for (r, row) in data.chunks_exact(row_bytes).enumerate() {
        for (i, w) in row.chunks_exact(16).enumerate() {
            let at = r / LANES * group + (i * LANES + r % LANES) * 16;
            out[at..at + 16].copy_from_slice(w);
        }
    }
    out
}

/// Bytes `interleave_wide` needs for `rows` rows of `cols` weights.
pub fn wide_bytes(kind: Kind, rows: usize, cols: usize) -> usize {
    let (n, b) = kind.block();
    rows.next_multiple_of(LANES) * cols / n * b
}

/// Stacks matrices for matmul_f16.comp, 16 rows by 256 columns at a time: the
/// scales first, then for every 64 columns 16 bytes per lane with the low four
/// bits of the weights, then the bits above.  Lane r + 16h holds 8 neighbouring
/// weights of row r out of every 16.  Same bits as in the file, new order.
pub fn interleave_wide(parts: &[&Raw]) -> Vec<u8> {
    let rows: usize = parts.iter().map(|p| p.rows).sum();
    interleave_rows(parts[0].kind, rows, parts[0].cols, |mut r| {
        for p in parts {
            if r < p.rows {
                return p.row(r);
            }
            r -= p.rows;
        }
        None
    })
}

/// The same for rows in any order: `row(r)` is row r as the file has it.
pub fn interleave_rows<'a>(kind: Kind, rows: usize, cols: usize, row: impl Fn(usize) -> Option<&'a [u8]> + Sync) -> Vec<u8> {
    // bytes of a super-block in the file, and of its share of the scales
    let (block, head) = match kind {
        Kind::Q8 => (272, 256),
        Kind::Q6K => (210, 288),
        Kind::Iq4 => (136, 128),
        _ => (kind.block().1, 256),
    };
    let unit = block * 16;
    let units = cols / 256;
    let mut out = vec![0u8; rows.div_ceil(LANES) * units * 4 * unit];
    let word = |w: &mut [u8], at: usize, v: u32| w[at..at + 4].copy_from_slice(&v.to_le_bytes());
    out.par_chunks_mut(units * 4 * unit).enumerate().for_each(|(g, w)| {
        for i in 0..LANES {
            let Some(data) = row(g * LANES + i) else { continue };
            for (u, blk) in data.chunks_exact(block).enumerate() {
                let w = &mut w[(u * 4 + i / 16) * unit..][..unit];
                let r = i % 16;
                if kind == Kind::Q8 {
                    for (b, blk) in blk.chunks_exact(34).enumerate() {
                        w[r * 16 + b * 2..][..2].copy_from_slice(&blk[..2]);
                        for (n, eight) in blk[2..].chunks_exact(8).enumerate() {
                            // eight weights from column c on: half h of step k of 64 columns q
                            let c = b * 32 + n * 8;
                            let (q, k, half) = (c / 64, c % 64 / 16, c % 16 / 8);
                            w[head + (q * 64 + k / 2 * 32 + half * 16 + r) * 16 + k % 2 * 8..][..8].copy_from_slice(eight);
                        }
                    }
                    continue;
                }
                match kind {
                    // the 6-bit scales first, then the two factors
                    Kind::Q4K | Kind::Q5K => {
                        w[r * 16..][..12].copy_from_slice(&blk[4..16]);
                        w[r * 16 + 12..][..4].copy_from_slice(&blk[..4]);
                    }
                    Kind::Q6K => {
                        w[r * 16..][..16].copy_from_slice(&blk[192..208]);
                        w[256 + r * 2..][..2].copy_from_slice(&blk[208..]);
                    }
                    _ => w[r * 8..][..8].copy_from_slice(&blk[..8]),
                }
                // eight neighbouring weights at once: the shader unpacks two at
                // a time, so even ones go into the low half of a word
                let eight = |at: usize| u64::from_le_bytes(std::array::from_fn(|i| blk[at + i]));
                let pack = |x: u64, bits: u32| -> u32 {
                    let mask = (1u64 << bits) - 1;
                    let four = |x: u64| (0..4).fold(0, |w, i| w | ((x >> (i * 16) & mask) as u32) << (i * bits));
                    four(x) | four(x >> 8) << 16
                };
                for q in 0..4 {
                    for half in 0..2 {
                        let lane = half * 16 + r;
                        let mut more = [0u32; 2];
                        for k in 0..4 {
                            // where the low bits of these weights are, and the bits above
                            let near = k % 2 * 16 + half * 8;
                            let (at, high) = match kind {
                                Kind::Q4K => (16 + q * 32 + near, k > 1),
                                Kind::Q5K => (48 + q * 32 + near, k > 1),
                                Kind::Q6K => (q / 2 * 64 + k * 16 + half * 8, q % 2 == 1),
                                _ => (8 + (q * 2 + k / 2) * 16 + half * 8, k % 2 == 1),
                            };
                            word(w, head + (q * 32 + lane) * 16 + k * 4, pack(eight(at) >> (high as u32 * 4), 4));
                            match kind {
                                Kind::Q5K => more[0] |= pack(eight(16 + near) >> (q * 2 + k / 2), 1) << (k * 4),
                                Kind::Q6K => more[k / 2] |= pack(eight(128 + q / 2 * 32 + near) >> ((q % 2 * 2 + k / 2) * 2), 2) << (k % 2 * 8),
                                _ => {}
                            }
                        }
                        let above = head + 128 * 16;
                        match kind {
                            Kind::Q5K => word(w, above + lane * 16 + q * 4, more[0]),
                            Kind::Q6K => (0..2).for_each(|k| word(w, above + (q / 2 * 32 + lane) * 16 + (q % 2 * 2 + k) * 4, more[k])),
                            _ => {}
                        }
                    }
                }
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_floats_survive_a_round_trip() {
        for h in [0u16, 1, 0x03ff, 0x0400, 0x1234, 0x3c00, 0x3555, 0x7bff, 0x8001, 0xbc00, 0xfbff] {
            assert_eq!(f32_to_f16(f16_to_f32(h)), h);
        }
        // too large is the largest number, also just below the next power of two
        for v in [65519.0, 65520.0, 65535.9, 65536.0, 1e9] {
            assert_eq!((f32_to_f16(v), f32_to_f16(-v)), (0x7bff, 0xfbff), "{v}");
        }
    }

    #[test]
    fn types_that_would_lose_precision_are_not_exact_weights() {
        assert_eq!((Kind::of(8), Kind::of(12), Kind::of(23)), (Some(Kind::Q8), Some(Kind::Q4K), Some(Kind::Iq4)));
        assert!((0..40).filter(|t| ![8, 12, 13, 14, 23].contains(t)).all(|t| Kind::of(t).is_none()));
    }

    #[test]
    fn q4k_block_is_read_like_the_file_format() {
        // d = 1, dmin = 0.5; block 0: scale 2, offset 4; block 5: scale 63, offset 33
        let mut b = vec![0u8; 144];
        b[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        b[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
        b[4] = 2;
        b[8] = 4;
        b[5] = 3 << 6; // high bits of scale 5
        b[9] = 2 << 6; // high bits of offset 5
        b[13] = 15 | 1 << 4;
        b[16] = 7; // value 0 of block 0
        b[16 + 64] = 9 << 4; // value 0 of block 5
        let r = Raw { kind: Kind::Q4K, rows: 1, cols: 256, data: b };
        let mut o = [0f32; 256];
        assert!(r.read(0, &mut o) && !r.read(1, &mut [0f32; 256]));
        assert_eq!((o[0], o[1], o[160], o[161]), (12.0, -2.0, 63.0 * 9.0 - 16.5, -16.5));
    }
}
