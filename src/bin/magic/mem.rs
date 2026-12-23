//! Keeps room for the rest of the system: the engine asks here before it
//! takes memory, and refuses instead of pushing the machine into swapping.

use std::io;

use crate::rows::MAX_ROWS;

/// Context if nobody asks for one.
pub const USUAL: usize = 32768;

#[repr(C)]
struct MemStatus {
    len: u32,
    load: u32,
    total: u64,
    avail: u64,
    rest: [u64; 5],
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GlobalMemoryStatusEx(m: *mut MemStatus) -> i32;
}

/// (free, total) system memory in bytes.
pub fn ram() -> (u64, u64) {
    let mut m = MemStatus { len: size_of::<MemStatus>() as u32, load: 0, total: 0, avail: 0, rest: [0; 5] };
    unsafe { GlobalMemoryStatusEx(&mut m) };
    (m.avail, m.total)
}

/// Memory left alone for the desktop, video and other apps.
fn reserve(total: u64) -> u64 {
    (total / 10).max(2 << 30)
}

/// CPU threads the engine may use: one physical core stays free.
pub fn threads() -> usize {
    let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    (logical / 2).saturating_sub(1).max(1)
}

/// The context to make room for; `vram` is the (free, total) GPU memory.  `wish` 0 is the usual one, `usize::MAX` as
/// much as the model and the GPU take.  The rest of the model needs `need`
/// bytes, every token of context `each`; `longest` is what the model knows.
pub fn context(vram: (u64, u64), need: u64, each: u64, wish: usize, longest: usize) -> io::Result<usize> {
    let (free, total) = vram;
    let room = free.saturating_sub(reserve(total) + need) / each.max(1);
    let fits = (room as usize).saturating_sub(MAX_ROWS) / 256 * 256;
    if fits < 256 {
        check_vram(vram, need + each * (256 + MAX_ROWS) as u64)?;
    }
    match wish {
        0 => Ok(USUAL.min(fits).min(longest)),
        usize::MAX => Ok(fits.min(longest)),
        n if n.min(longest) <= fits => Ok(n.min(longest)),
        n => Err(io::Error::other(format!("a context of {n} tokens does not fit into the GPU memory that is free now; {fits} do (--ctx max takes as many as fit)"))),
    }
}

/// Like `context`, for a model whose layers can keep `cache` of the `each`
/// bytes per token in system memory, layer by layer.  Returns the context and
/// how many of the `layers` have to.  Only a wish that does not fit into the
/// GPU does that, because the GPU reads system memory 20 times slower.
pub fn context_with_ram(vram: (u64, u64), need: u64, each: u64, wish: usize, longest: usize, cache: u64, layers: usize) -> io::Result<(usize, usize)> {
    let known = wish.min(longest);
    if wish != 0 && wish != usize::MAX {
        let (free, total) = vram;
        let room = free.saturating_sub(reserve(total) + need);
        let slots = (known + MAX_ROWS) as u64;
        let over = (slots * each).saturating_sub(room);
        let out = over.div_ceil(slots * cache);
        if over > 0 && out <= layers as u64 {
            check_ram(out * slots * cache)?;
            return Ok((known, out as usize));
        }
    }
    Ok((context(vram, need, each, wish, longest)?, 0))
}

/// The same share stays free as on the GPU.
fn check_ram(need: u64) -> io::Result<()> {
    check(need, ram(), "this context needs", "system memory")
}

fn check_vram(vram: (u64, u64), need: u64) -> io::Result<()> {
    check(need, vram, "needs", "GPU memory")
}

fn check(need: u64, (free, total): (u64, u64), who: &str, what: &str) -> io::Result<()> {
    let keep = reserve(total);
    if need + keep <= free {
        return Ok(());
    }
    let [need, room, keep] = [need, free.saturating_sub(keep), keep].map(|v| v as f64 / 1e9);
    Err(io::Error::other(format!("{who} {need:.1} GB of {what}, but only {room:.1} GB is free after keeping {keep:.1} GB for the system")))
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1 << 30;

    #[test]
    fn the_context_leaves_room_for_the_system() {
        // 30 of 32 GB free, 3.2 stay free, 20 for the model: 6.8 GB for text
        let vram = (30 * GB, 32 * GB);
        let each = 100 << 10;
        let most = context(vram, 20 * GB, each, usize::MAX, 1 << 20).unwrap();
        assert!((most + MAX_ROWS) as u64 * each <= 30 * GB - 32 * GB / 10 - 20 * GB);
        assert!(most > 70_000);
        assert_eq!(context(vram, 20 * GB, each, 0, 1 << 20).unwrap(), USUAL);
        assert_eq!(context(vram, 20 * GB, each, 0, 4096).unwrap(), 4096);
        assert!(context(vram, 20 * GB, each, most + 1000, 1 << 20).is_err());
        assert!(context(vram, 28 * GB, each, 0, 1 << 20).is_err());
    }
}
