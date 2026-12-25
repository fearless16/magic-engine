//! Pictures: from the bytes of a file, or an address that holds them, to plain
//! red, green and blue in the size somebody needs.

mod wic;

use std::io;

use rayon::prelude::*;

use crate::weights::invalid;

/// Rows of red, green and blue, 8 bits each.
pub struct Image {
    pub w: usize,
    pub h: usize,
    pub rgb: Vec<u8>,
}

/// How a new pixel is mixed from the old ones around it.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Filter {
    /// Keys' cubic with a = -0.5
    Cubic,
}

/// Pixels of the largest picture we open, and along one side.  A small file
/// can claim any size.
const MOST: usize = 100_000_000;
const LONGEST: usize = 65_535;

/// Opens a picture file as a person would see it: turned the way the camera
/// was held, and on white where it is clear.
pub fn open(file: &[u8]) -> io::Result<Image> {
    match arrived(file) {
        Some(true) => {}
        Some(false) => return Err(invalid("the picture file ends too early")),
        None => return Err(invalid("the picture is not a PNG, JPEG, WebP, GIF or BMP file")),
    }
    let raw = wic::decode(file, |w, h| {
        if w == 0 || h == 0 || w > LONGEST || h > LONGEST || w * h > MOST {
            return Err(invalid(format!("a picture of {w} x {h} pixels is too large (at most {} million)", MOST / 1_000_000)));
        }
        Ok(())
    })?;
    let mut rgb = vec![0u8; raw.w * raw.h * 3];
    for (to, from) in rgb.chunks_exact_mut(3).zip(raw.bgra.chunks_exact(4)) {
        let a = from[3] as u32;
        for i in 0..3 {
            to[i] = ((from[2 - i] as u32 * a + 255 * (255 - a) + 127) / 255) as u8;
        }
    }
    Ok(turn(Image { w: raw.w, h: raw.h, rgb }, held_in_png(file).unwrap_or(raw.held)))
}

/// How the camera was held, if a PNG says so: Windows does not look there.
fn held_in_png(file: &[u8]) -> Option<u16> {
    let mut at = file.starts_with(b"\x89PNG").then_some(8)?;
    let notes = loop {
        let long = u32::from_be_bytes(file.get(at..at + 4)?.try_into().ok()?) as usize;
        match file.get(at + 4..at + 8)? {
            b"eXIf" => break file.get(at + 8..at + 8 + long)?,
            _ => at += long + 12,
        }
    };
    let little = notes.starts_with(b"II");
    let two = |at: usize| {
        let b = [*notes.get(at)?, *notes.get(at + 1)?];
        Some(if little { u16::from_le_bytes(b) } else { u16::from_be_bytes(b) })
    };
    // the place of a list: how many, then 12 bytes for each, the value in the last four
    let [a, b] = [two(4)? as usize, two(6)? as usize];
    let list = if little { b << 16 | a } else { a << 16 | b };
    (0..two(list)? as usize).map(|i| list + 2 + i * 12).find(|&at| two(at) == Some(0x112)).and_then(|at| two(at + 8))
}

/// Is the file there up to the last byte of the picture?  None: not a kind we
/// open.  The decoder does not say so, it leaves black what is missing.
fn arrived(file: &[u8]) -> Option<bool> {
    let long = |at: usize, big: bool| {
        let b: [u8; 4] = file.get(at..at + 4)?.try_into().ok()?;
        Some(if big { u32::from_be_bytes(b) } else { u32::from_le_bytes(b) } as usize)
    };
    // each `?` in here is a file that ends before the picture does
    let whole = if file.starts_with(b"\x89PNG\r\n\x1a\n") {
        // length, name, data and check sum of every part
        let mut at = 8;
        let mut end = || loop {
            if file.get(at + 4..at + 8)? == b"IEND" {
                return Some(());
            }
            at += long(at, true)? + 12;
        };
        end()
    } else if file.starts_with(b"\xff\xd8\xff") {
        // the parts before the pixels may hold a small picture with an end of its own
        let mut at = 2;
        let mut end = || loop {
            let mark = file.get(at..at + 4)?;
            if mark[0] != 0xff || mark[1] == 0xff {
                at += 1;
                continue;
            }
            if mark[1] == 0xda {
                return file[at..].windows(2).any(|w| w == b"\xff\xd9").then_some(());
            }
            at += 2 + u16::from_be_bytes([mark[2], mark[3]]) as usize;
        };
        end()
    } else if file.starts_with(b"GIF8") {
        let table = |flags: u8| if flags & 0x80 != 0 { 6 << (flags & 7) } else { 0 };
        let end = || {
            let mut at = 13 + table(*file.get(10)?);
            loop {
                let first = *file.get(at)? == b',';
                at += if first { 11 + table(*file.get(at + 9)?) } else { 2 };
                // data comes in pieces, an empty one is the last
                while *file.get(at)? != 0 {
                    at += file[at] as usize + 1;
                }
                at += 1;
                if first {
                    return Some(());
                }
            }
        };
        end()
    } else if file.starts_with(b"BM") {
        // some programs write 0 for the length; the decoder wants all rows
        long(2, false).filter(|&n| n <= file.len()).map(|_| ())
    } else if file.starts_with(b"RIFF") && file.get(8..12) == Some(b"WEBP") {
        long(4, false).filter(|&n| n + 8 <= file.len()).map(|_| ())
    } else {
        return None;
    };
    Some(whole.is_some())
}

/// Undoes how the camera was held, a number from 1 to 8 in the EXIF standard.
fn turn(from: Image, held: u16) -> Image {
    if !(2..=8).contains(&held) {
        return from;
    }
    let (w, h) = if held > 4 { (from.h, from.w) } else { (from.w, from.h) };
    let (right, low) = (from.w - 1, from.h - 1);
    let mut rgb = Vec::with_capacity(from.rgb.len());
    for y in 0..h {
        for x in 0..w {
            let (x, y) = match held {
                2 => (right - x, y),
                3 => (right - x, low - y),
                4 => (x, low - y),
                5 => (y, x),
                6 => (y, low - x),
                7 => (right - y, low - x),
                _ => (right - y, x),
            };
            rgb.extend_from_slice(&from.rgb[(y * from.w + x) * 3..][..3]);
        }
    }
    Image { w, h, rgb }
}

/// Binary digits behind the point of a share.  With 8 bits of colour and two
/// for overshoot this fills an i32.
const DIGITS: u32 = 22;

/// Which old pixels a new one is made of: the first of them, and their shares.
type Mix = Vec<(usize, Vec<i32>)>;

fn mix(from: usize, to: usize, by: Filter) -> Mix {
    let (reach, curve): (f64, fn(f64) -> f64) = match by {
        Filter::Cubic => (2.0, |x| match x.abs() {
            x if x < 1.0 => (1.5 * x - 2.5) * x * x + 1.0,
            x if x < 2.0 => -0.5 * (((x - 5.0) * x + 8.0) * x - 4.0),
            _ => 0.0,
        }),
    };
    let step = from as f64 / to as f64;
    // when shrinking, the curve gets wider so that every old pixel counts
    let wide = step.max(1.0);
    (0..to)
        .map(|x| {
            let middle = (x as f64 + 0.5) * step;
            let first = (middle - reach * wide + 0.5).max(0.0) as usize;
            let end = ((middle + reach * wide + 0.5) as usize).min(from);
            let part: Vec<f64> = (first..end).map(|i| curve((i as f64 - middle + 0.5) / wide)).collect();
            let all: f64 = part.iter().sum();
            (first, part.iter().map(|p| (p / all * f64::from(1 << DIGITS)).round() as i32).collect())
        })
        .collect()
}

fn colour(sum: i32) -> u8 {
    (sum >> DIGITS).clamp(0, 255) as u8
}

/// The arithmetic is that of Pillow, to the last bit: the models saw their
/// pictures through it.
pub fn resize(from: &Image, w: usize, h: usize, by: Filter) -> Image {
    const HALF: i32 = 1 << (DIGITS - 1);
    let across = mix(from.w, w, by);
    let mut flat = vec![0u8; w * from.h * 3];
    flat.par_chunks_exact_mut(w * 3).zip(from.rgb.par_chunks_exact(from.w * 3)).for_each(|(to, line)| {
        for (to, (first, shares)) in to.chunks_exact_mut(3).zip(&across) {
            let mut sum = [HALF; 3];
            for (p, s) in line[first * 3..].chunks_exact(3).zip(shares) {
                for i in 0..3 {
                    sum[i] += p[i] as i32 * s;
                }
            }
            for i in 0..3 {
                to[i] = colour(sum[i]);
            }
        }
    });
    let down = mix(from.h, h, by);
    let mut rgb = vec![0u8; w * h * 3];
    rgb.par_chunks_exact_mut(w * 3).zip(&down).for_each_init(
        || vec![0i32; w * 3],
        |sum, (to, (first, shares))| {
            sum.fill(HALF);
            for (line, s) in flat[first * w * 3..].chunks_exact(w * 3).zip(shares) {
                for (sum, &p) in sum.iter_mut().zip(line) {
                    *sum += p as i32 * s;
                }
            }
            for (to, &sum) in to.iter_mut().zip(sum.iter()) {
                *to = colour(sum);
            }
        },
    );
    Image { w, h, rgb }
}

/// The file inside a `data:` address.  Other addresses are refused: a server
/// that fetches whatever a request names can be sent into the private network.
pub fn from_address(address: &str) -> io::Result<Vec<u8>> {
    let is_data = address.get(..5).is_some_and(|a| a.eq_ignore_ascii_case("data:"));
    let (kind, code) = is_data.then(|| address[5..].split_once(',')).flatten().ok_or_else(|| invalid("a picture has to be sent inside the request, as data:image/png;base64,..."))?;
    let is_base64 = kind.len() >= 7 && kind.get(kind.len() - 7..).is_some_and(|k| k.eq_ignore_ascii_case(";base64"));
    if !is_base64 {
        return Err(invalid("the picture address is not base64"));
    }
    base64(code)
}

/// Both alphabets, with or without the `=` at the end, line breaks allowed.
fn base64(code: &str) -> io::Result<Vec<u8>> {
    let bad = || invalid("the picture is not proper base64");
    let mut out = Vec::with_capacity(code.len() / 4 * 3 + 3);
    let (mut bits, mut n, mut fill) = (0u32, 0usize, 0usize);
    for b in code.bytes() {
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => {
                fill += 1;
                continue;
            }
            b' ' | b'\r' | b'\n' | b'\t' => continue,
            _ => return Err(bad()),
        };
        if fill > 0 {
            return Err(bad());
        }
        bits = bits << 6 | v as u32;
        n += 1;
        if n.is_multiple_of(4) {
            out.extend_from_slice(&bits.to_be_bytes()[1..]);
            bits = 0;
        }
    }
    match (n % 4, fill) {
        (0, 0) => {}
        (2, 0 | 2) => out.push((bits >> 4) as u8),
        (3, 0 | 1) => out.extend_from_slice(&((bits >> 2) as u16).to_be_bytes()),
        _ => return Err(bad()),
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
