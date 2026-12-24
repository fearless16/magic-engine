//! Keeps room for the rest of the system: the engine asks here before it
//! takes memory, and refuses instead of pushing the machine into swapping.

use std::io;

use crate::rows::MAX_ROWS;

/// Context if nobody asks for one.
pub const USUAL: usize = 200_000;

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

/// (free, total) system memory, the free part no more than `driver`, what the
/// driver still lets the GPU use.
pub fn system(driver: u64) -> (u64, u64) {
    let (free, total) = ram();
    (free.min(driver), total)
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

/// Something that may move to system memory when the GPU is too small: `fixed`
/// bytes and `each` per slot of context.  Every pass reads all of a `slow` one,
/// so its place decides the speed.
#[derive(Clone, Copy)]
pub struct Part {
    pub fixed: u64,
    pub each: u64,
    pub slow: bool,
}

/// The context to make room for, and how many of `parts`, from the first on,
/// go to system memory for it.  `vram` and `ram` are (free, total).  What
/// always stays on the GPU takes `need` bytes and `each` per slot of context;
/// the parts come on top.  `wish` 0 is the usual context, which never moves a
/// slow part; `usize::MAX` as much as fits; `longest` is what the model knows.
pub fn context(vram: (u64, u64), ram: (u64, u64), need: u64, each: u64, wish: usize, longest: usize, parts: &[Part]) -> io::Result<(usize, usize)> {
    let movable = if wish == 0 { parts.iter().take_while(|p| !p.slow).count() } else { parts.len() };
    let goal = if wish == 0 { USUAL.min(longest) } else { wish.min(longest) };
    // the longest context with the first `m` parts moved
    let rooms: Vec<usize> = (0..=movable).map(|m| room(vram, ram, need, each, parts, m).min(longest)).collect();
    if let Some(m) = rooms.iter().position(|&r| r >= goal) {
        return Ok((goal, m));
    }
    let rounded = |r: usize| if r == longest { r } else { r / 256 * 256 };
    let fits = rooms.iter().map(|&r| rounded(r)).max().expect("at least one");
    let gb = |v: u64| v as f64 / 1e9;
    let free = format!("{:.1} GB of GPU memory and {:.1} GB of system memory are free after keeping room for the system", gb(vram.0.saturating_sub(reserve(vram.1))), gb(ram.0.saturating_sub(reserve(ram.1))));
    if fits == 0 {
        return Err(io::Error::other(format!("this model does not fit: {free}")));
    }
    if wish != 0 && wish != usize::MAX {
        return Err(io::Error::other(format!("a context of {wish} tokens does not fit: {free}; {fits} tokens do (--ctx max takes as many as fit)")));
    }
    let m = rooms.iter().position(|&r| rounded(r) == fits).expect("one of them");
    Ok((fits, m))
}

/// Longest context that fits with the first `m` parts in system memory.
fn room(vram: (u64, u64), ram: (u64, u64), need: u64, each: u64, parts: &[Part], m: usize) -> usize {
    let (far, near) = parts.split_at(m);
    let sum = |p: &[Part], base: u64, f: fn(&Part) -> u64| p.iter().map(f).fold(base, u64::saturating_add);
    // slots that one memory holds
    let slots = |memory: (u64, u64), fixed: u64, each: u64| {
        let left = memory.0.checked_sub(reserve(memory.1).saturating_add(fixed))?;
        Some(left.checked_div(each).unwrap_or(u64::MAX))
    };
    let gpu = slots(vram, sum(near, need, |p| p.fixed), sum(near, each, |p| p.each));
    let system = if m == 0 { Some(u64::MAX) } else { slots(ram, sum(far, 0, |p| p.fixed), sum(far, 0, |p| p.each)) };
    gpu.zip(system).map_or(0, |(a, b)| a.min(b).saturating_sub(MAX_ROWS as u64).try_into().unwrap_or(usize::MAX))
}

/// Says so when something moved, or the context came out shorter than asked.
pub fn report(wish: usize, ctx: usize, longest: usize, moved: Option<String>) {
    let why = if wish == 0 && ctx < USUAL.min(longest) {
        " (shorter than usual, to fit)"
    } else if wish != usize::MAX && wish > longest {
        " (the model knows no more)"
    } else {
        ""
    };
    if !why.is_empty() || moved.is_some() {
        let moved = moved.map_or(String::new(), |m| format!(", in system memory: {m}"));
        eprintln!("context {ctx} tokens{why}{moved}");
    }
}

/// Bytes of pictures that are kept: clients send all of them again every time,
/// and one that is still here is not opened again.
pub fn pictures() -> usize {
    (ram().1 / 32).max(256 << 20).try_into().unwrap_or(usize::MAX)
}

/// Bytes that the requests being read may hold together, by what is free now.
pub fn requests() -> u64 {
    share(ram())
}

/// Never nothing: on a full machine a short question still has to get through.
fn share((free, total): (u64, u64)) -> u64 {
    (free.saturating_sub(reserve(total)) / 4).max(64 << 20)
}

/// How many of the parked texts, which take `held` bytes, oldest first, have to
/// go so that one of `need` bytes more may stay; None if all are not enough.
/// Together they take half of what would be free without them.
pub fn parked(memory: (u64, u64), held: &[u64], need: u64) -> Option<usize> {
    let sum = |texts: &[u64], base: u64| texts.iter().fold(base, |a, &b| a.saturating_add(b));
    let room = sum(held, memory.0).saturating_sub(reserve(memory.1)) / 2;
    (0..=held.len()).find(|&n| sum(&held[n..], need) <= room)
}

/// Whether `bytes` more fit into a memory of (free, total).
pub fn fits(memory: (u64, u64), bytes: u64) -> bool {
    bytes.saturating_add(reserve(memory.1)) <= memory.0
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1 << 30;
    const KB: u64 = 1 << 10;

    /// 100 GB of which 10 stay free, so `left` bytes can be used.
    fn memory(left: u64) -> (u64, u64) {
        (10 * GB + left, 100 * GB)
    }

    /// Room for exactly `ctx` tokens at `each` bytes.
    fn holds(ctx: usize, each: u64) -> u64 {
        (ctx + MAX_ROWS) as u64 * each
    }

    fn part(each: u64, slow: bool) -> Part {
        Part { fixed: 0, each, slow }
    }

    #[test]
    fn every_wish_and_one_token_around_each_edge() {
        let none = (0, 0);
        let ask = |vram: u64, wish, longest| context(memory(vram), none, GB, KB, wish, longest, &[]);
        let room = |ctx| GB + holds(ctx, KB);
        for (wish, goal) in [(0, USUAL), (5000, 5000), (USUAL, USUAL)] {
            assert_eq!(ask(room(goal), wish, 1 << 20).unwrap(), (goal, 0));
        }
        // one token too little: the default and max get shorter, a number is refused
        assert_eq!(ask(room(USUAL) - 1, 0, 1 << 20).unwrap().0, (USUAL - 1) / 256 * 256);
        assert!(ask(room(5000) - 1, 5000, 1 << 20).is_err());
        assert_eq!(ask(room(5000) - 1, usize::MAX, 1 << 20).unwrap().0, 4864);
        // never more than the model knows, also when that is under 256
        assert_eq!(ask(room(1 << 20), 0, 4096).unwrap().0, 4096);
        assert_eq!(ask(room(1 << 20), 1 << 19, 4096).unwrap().0, 4096);
        assert_eq!(ask(room(1 << 20), usize::MAX, 1 << 20).unwrap().0, 1 << 20);
        assert_eq!(ask(room(100), 0, 100).unwrap().0, 100);
        assert!(ask(room(100) - 1, 0, 100).is_err());
        // not even 256
        assert_eq!(ask(room(256), usize::MAX, 1 << 20).unwrap().0, 256);
        assert!(ask(room(256) - 1, usize::MAX, 1 << 20).is_err());
        assert!(ask(GB - 1, 0, 1 << 20).is_err());
        // nothing overflows
        assert!(context((u64::MAX, u64::MAX), (u64::MAX, u64::MAX), u64::MAX, u64::MAX, usize::MAX, usize::MAX, &[Part { fixed: u64::MAX, each: u64::MAX, slow: false }]).is_err());
        assert_eq!(context((u64::MAX, 0), (u64::MAX, 0), 0, 0, usize::MAX, usize::MAX, &[]).unwrap(), ((usize::MAX - MAX_ROWS) / 256 * 256, 0));
    }

    #[test]
    fn parked_texts_take_half_of_what_would_be_free_without_them() {
        let ask = |left, held: &[u64], need| parked(memory(left), held, need);
        assert_eq!(ask(20 * GB, &[], 10 * GB), Some(0));
        assert_eq!(ask(20 * GB, &[], 10 * GB + 1), None);
        assert_eq!(ask(0, &[], 1), None);
        let even = [4 * GB; 3];
        for (need, gone) in [(0, Some(0)), (1, Some(1)), (4 * GB, Some(1)), (4 * GB + 1, Some(2)), (12 * GB, Some(3)), (12 * GB + 1, None)] {
            assert_eq!(ask(12 * GB, &even, need), gone, "{need}");
        }
        // nothing free at all
        assert_eq!(parked((0, 100 * GB), &even, GB), Some(3));
        assert_eq!(parked((0, 100 * GB), &even, GB + 1), None);
        for (need, gone) in [(GB, 1), (3 * GB, 2), (7 * GB, 2), (8 * GB, 3)] {
            assert_eq!(ask(9 * GB, &[GB, 6 * GB, 2 * GB], need), Some(gone), "{need}");
        }
        // nothing overflows
        let _ = parked((u64::MAX, u64::MAX), &[u64::MAX; 3], u64::MAX);
    }

    #[test]
    fn a_full_machine_still_takes_requests() {
        assert_eq!(share(memory(40 * GB)), 10 * GB);
        for free in [0, 10 * GB, 10 * GB + 1] {
            assert_eq!(share((free, 100 * GB)), 64 << 20, "{free}");
        }
    }

    #[test]
    fn as_few_parts_move_as_reach_the_goal_and_slow_ones_only_on_wish() {
        let parts = [Part { fixed: GB, each: 0, slow: false }, part(KB, false), part(2 * KB, false), part(4 * KB, true)];
        let ask = |vram: u64, ram: u64, wish| context(memory(vram), memory(ram), 0, KB, wish, 1 << 20, &parts);
        // all on the GPU: 1 GB fixed and 8 KB per slot
        let all = |ctx| GB + holds(ctx, 8 * KB);
        assert_eq!(ask(all(USUAL), 0, 0).unwrap(), (USUAL, 0));
        assert_eq!(ask(all(USUAL) - 1, GB, 0).unwrap(), (USUAL, 1));
        assert_eq!(ask(holds(USUAL, 8 * KB) - 1, 4 * GB, 0).unwrap(), (USUAL, 2));
        assert_eq!(ask(holds(USUAL, 5 * KB), 4 * GB, 0).unwrap(), (USUAL, 3));
        // the last part is slow: the default gets shorter instead, a wish moves it
        let tight = holds(USUAL, 5 * KB) - 1;
        assert_eq!(ask(tight, 4 * GB, 0).unwrap(), ((USUAL - 1) / 256 * 256, 3));
        assert_eq!(ask(tight, 4 * GB, USUAL).unwrap(), (USUAL, 4));
        assert_eq!(ask(tight, 4 * GB, usize::MAX).unwrap().1, 4);
        // system memory holds what moved: one token around its edge
        let gpu = holds(USUAL, KB);
        let system = GB + holds(USUAL, 7 * KB);
        assert_eq!(ask(gpu, system, USUAL).unwrap(), (USUAL, 4));
        assert!(ask(gpu, system - 1, USUAL).is_err());
        // no system memory left at all
        assert_eq!(context(memory(all(5000)), (0, 100 * GB), 0, KB, usize::MAX, 1 << 20, &parts).unwrap(), (4864, 0));
    }
}
