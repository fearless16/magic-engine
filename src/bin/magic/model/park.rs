//! Texts set aside in system memory while the model works on another one.

use std::io;

use crate::gpu::{Buf, Cmd, Gpu, Place};
use crate::mem;

/// A text, what the model needs to go on from it, and a copy of its caches.
pub struct Parked<T> {
    pub text: Vec<u32>,
    pub rest: T,
    /// each with the bytes in use
    bufs: Vec<(Buf, u64)>,
}

impl<T> Parked<T> {
    /// Copies the first bytes of every cache, as many as given with it.
    pub fn save(gpu: &Gpu, c: &Cmd, text: Vec<u32>, rest: T, from: &[(&Buf, u64)]) -> io::Result<Parked<T>> {
        let mut parked = Parked { text, rest, bufs: Vec::with_capacity(from.len()) };
        for &(_, used) in from {
            match gpu.buffer(used, Place::Ram) {
                Ok(b) => parked.bufs.push((b, used)),
                Err(e) => {
                    parked.free(gpu);
                    return Err(e);
                }
            }
        }
        match copy(gpu, c, from.iter().zip(&parked.bufs).map(|(&(a, n), (b, _))| (a, b, n))) {
            Ok(()) => Ok(parked),
            Err(e) => {
                parked.free(gpu);
                Err(e)
            }
        }
    }

    /// The way back, into the caches it was saved from, in the same order.
    pub fn load(&self, gpu: &Gpu, c: &Cmd, into: &[&Buf]) -> io::Result<()> {
        assert_eq!(into.len(), self.bufs.len(), "other caches than were saved");
        copy(gpu, c, self.bufs.iter().zip(into).map(|((a, n), &b)| (a, b, *n)))
    }

    /// Bytes of the caches it holds.
    pub fn bytes(&self) -> u64 {
        self.bufs.iter().map(|b| b.1).sum()
    }

    /// Frees the copy; the caller releases what `rest` holds.
    pub fn free(self, gpu: &Gpu) -> T {
        self.bufs.into_iter().for_each(|b| gpu.free(b.0));
        self.rest
    }
}

/// Copy `keep` becomes the newest: it is wanted next.
pub fn newest<T>(list: &mut Vec<Parked<T>>, keep: Option<usize>) {
    if let Some(i) = keep {
        let p = list.remove(i);
        list.push(p);
    }
}

/// Makes room for a new copy of `need` bytes, in a `memory` of (free, total):
/// takes out of the list those it replaces and the oldest that have to go, for
/// the caller to free before the new one is made.  `bytes`: what one holds.
/// None: the new one may not stay, and all are still there.  Copy `keep` never
/// goes.
pub fn room<T>(list: &mut Vec<Parked<T>>, keep: Option<usize>, memory: (u64, u64), need: u64, replaces: impl Fn(&Parked<T>) -> bool, bytes: impl Fn(&Parked<T>) -> u64) -> Option<Vec<Parked<T>>> {
    newest(list, keep);
    let wanted = keep.map(|_| list.len() - 1);
    let replaced: Vec<bool> = list.iter().enumerate().map(|(i, p)| Some(i) != wanted && replaces(p)).collect();
    let (mut free, mut held) = (memory.0, Vec::new());
    for (p, &replaced) in list.iter().zip(&replaced) {
        match replaced {
            true => free = free.saturating_add(bytes(p)),
            false => held.push(bytes(p)),
        }
    }
    let mut oldest = mem::parked((free, memory.1), &held, need)?;
    // the wanted one is the last that would go
    if wanted.is_some() && oldest == held.len() {
        return None;
    }
    let mut gone = Vec::new();
    for (p, replaced) in std::mem::take(list).into_iter().zip(replaced) {
        if replaced {
            gone.push(p);
        } else if oldest > 0 {
            oldest -= 1;
            gone.push(p);
        } else {
            list.push(p);
        }
    }
    Some(gone)
}

/// (from, to, bytes), all in one command.
fn copy<'a>(gpu: &Gpu, c: &Cmd, parts: impl Iterator<Item = (&'a Buf, &'a Buf, u64)>) -> io::Result<()> {
    gpu.begin(c)?;
    // after what passes wrote, and before what the next one reads
    gpu.barrier(c);
    for (from, to, n) in parts.filter(|p| p.2 > 0) {
        gpu.copy(c, from, 0, to, 0, n);
    }
    gpu.barrier(c);
    gpu.end(c)?;
    gpu.run(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1 << 30;

    /// Texts 1, 2, 3 .. of 4 GB each, without buffers.
    fn list(n: u32) -> Vec<Parked<u64>> {
        (1..=n).map(|i| Parked { text: vec![i], rest: 4 * GB, bufs: Vec::new() }).collect()
    }

    fn names(list: &[Parked<u64>]) -> Vec<u32> {
        list.iter().map(|p| p.text[0]).collect()
    }

    /// `room` with `left` bytes free besides the 10 of 100 GB that stay so.
    /// Returns what goes and what stays.
    fn ask(n: u32, keep: Option<usize>, left: u64, need: u64, replaced: u32) -> (Option<Vec<u32>>, Vec<u32>) {
        let mut l = list(n);
        let gone = room(&mut l, keep, (10 * GB + left, 100 * GB), need, |p| p.text[0] == replaced, |p| p.rest);
        (gone.map(|g| names(&g)), names(&l))
    }

    #[test]
    fn replaced_ones_go_and_count_as_free() {
        // 12 GB of room either way; were the 4 of the replaced one not free
        // already, there would be 10 and another text would go
        assert_eq!(ask(3, None, 12 * GB, 4 * GB, 2), (Some(vec![2]), vec![1, 3]));
        assert_eq!(ask(3, None, 12 * GB, 8 * GB, 2), (Some(vec![1, 2]), vec![3]));
    }

    #[test]
    fn the_oldest_go_first_but_never_the_wanted_one() {
        assert_eq!(ask(3, None, 12 * GB, 4 * GB, 0), (Some(vec![1]), vec![2, 3]));
        assert_eq!(ask(3, None, 12 * GB, 8 * GB, 0), (Some(vec![1, 2]), vec![3]));
        assert_eq!(ask(3, Some(0), 12 * GB, 4 * GB, 0), (Some(vec![2]), vec![3, 1]));
        // a wanted one is not replaced either
        assert_eq!(ask(3, Some(0), 12 * GB, 4 * GB, 1), (Some(vec![2]), vec![3, 1]));
    }

    #[test]
    fn what_may_not_stay_changes_nothing() {
        // only the wanted one is there, and it would have to go
        assert_eq!(ask(1, Some(0), 0, GB, 0), (None, vec![1]));
        assert_eq!(ask(2, Some(1), 0, 8 * GB, 1), (None, vec![1, 2]));
        // too large however many go: the replaced one stays too
        assert_eq!(ask(3, None, 12 * GB, 13 * GB, 2), (None, vec![1, 2, 3]));
    }
}
