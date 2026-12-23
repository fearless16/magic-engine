//! Keeps room for the rest of the system: the engine asks here before it
//! takes memory, and refuses instead of pushing the machine into swapping.

use std::io;

use crate::vk::Gpu;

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

/// GPU memory left alone for the desktop, video and other apps.
pub fn vram_reserve(total: u64) -> u64 {
    (total / 10).max(2 << 30)
}

/// CPU threads the engine may use: one physical core stays free.
pub fn threads() -> usize {
    let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    (logical / 2).saturating_sub(1).max(1)
}

pub fn check_vram(gpu: &Gpu, need: u64) -> io::Result<()> {
    let (free, total) = gpu.vram_free();
    let keep = vram_reserve(total);
    if need + keep > free {
        return Err(io::Error::other(format!(
            "needs {:.1} GB of GPU memory, but only {:.1} GB is free after keeping {:.1} GB for the system",
            need as f64 / 1e9,
            free.saturating_sub(keep) as f64 / 1e9,
            keep as f64 / 1e9
        )));
    }
    Ok(())
}
