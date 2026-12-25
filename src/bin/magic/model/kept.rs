//! Chats kept on the SSD, so that a new process does not read them again.  One
//! folder per chat; its `head` says what the folder holds.  A folder is a chat
//! only as long as its head is whole.
//!
//! The rows lie in one file per set of slots, in blocks of 1024 slots; in a
//! block all caches one after the other, so the files only grow and do not
//! depend on the context.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{self, Read};
use std::os::windows::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use rayon::prelude::*;

use crate::gpu::{Buf, Cmd, Gpu, Place, Slots};
use crate::mem;

/// The file of a chat that names all the others.
const HEAD: &str = "head";
/// The first bytes of a head; the last one is the version of the format.
const MARK: &[u8; 8] = b"MAGKEPT\x01";
/// Slots in a block of a row file; no run of rows crosses into the next.
const BLOCK: u64 = 1024;
/// Slots nobody wants that are read along rather than asking the disk twice.
const GAP: u64 = 64;
/// Bytes one thread reads or writes at once.
const PIECE: usize = 4 << 20;
/// System memory through which rows and snapshots go to the files and back.
const STAGE: u64 = 128 << 20;

/// Where the text lies in caches that share their slots.
#[derive(Clone, Debug, PartialEq)]
pub struct Places {
    /// Positions before this one gave their slot back.
    pub from: usize,
    pub window: usize,
    /// Bytes per slot of every cache that uses these slots.
    pub rows: Vec<u64>,
    /// The slot of every position.
    pub used: Vec<u32>,
}

/// A place the text can be cut back to, and the file that holds its state.
#[derive(Clone, Debug, PartialEq)]
pub struct SnapAt {
    pub at: usize,
    pub rows: usize,
    pub file: u32,
}

/// What a kept chat holds.
#[derive(Clone, Debug, PartialEq)]
pub struct Head {
    /// The program and model files that can read it.
    pub key: u64,
    pub text: Vec<u32>,
    pub slots: Vec<Places>,
    pub snaps: Vec<SnapAt>,
}

/// FNV-1a: two inputs that differ in one byte never give the same sum.
fn sum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xCBF2_9CE4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01B3))
}

fn put(out: &mut Vec<u8>, n: u64) {
    out.extend(n.to_le_bytes());
}

fn put_u32s(out: &mut Vec<u8>, values: &[u32]) {
    put(out, values.len() as u64);
    out.extend(values.iter().flat_map(|v| v.to_le_bytes()));
}

/// The bytes of a head that are still to be read.
struct Rest<'a>(&'a [u8]);

impl Rest<'_> {
    fn take<const N: usize>(&mut self) -> Option<[u8; N]> {
        let (first, rest) = self.0.split_first_chunk::<N>()?;
        self.0 = rest;
        Some(*first)
    }

    fn u32(&mut self) -> Option<u32> {
        self.take().map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Option<u64> {
        self.take().map(u64::from_le_bytes)
    }

    fn size(&mut self) -> Option<usize> {
        self.u64()?.try_into().ok()
    }

    /// A list of things that take at least `each` bytes: a count that the rest
    /// cannot hold is refused before anything is made for it.
    fn list<T>(&mut self, each: usize, mut one: impl FnMut(&mut Self) -> Option<T>) -> Option<Vec<T>> {
        let n = self.size()?;
        if n > self.0.len() / each {
            return None;
        }
        (0..n).map(|_| one(self)).collect()
    }
}

impl Head {
    pub fn write(&self) -> Vec<u8> {
        let mut out = MARK.to_vec();
        put(&mut out, self.key);
        put_u32s(&mut out, &self.text);
        put(&mut out, self.slots.len() as u64);
        for s in &self.slots {
            put(&mut out, s.from as u64);
            put(&mut out, s.window as u64);
            put(&mut out, s.rows.len() as u64);
            s.rows.iter().for_each(|&r| put(&mut out, r));
            put_u32s(&mut out, &s.used);
        }
        put(&mut out, self.snaps.len() as u64);
        for s in &self.snaps {
            put(&mut out, s.at as u64);
            put(&mut out, s.rows as u64);
            out.extend(s.file.to_le_bytes());
        }
        let check = sum(&out);
        put(&mut out, check);
        out
    }

    /// None for anything that is not a whole head that goes together.
    pub fn read(bytes: &[u8]) -> Option<Head> {
        let (body, check) = bytes.split_last_chunk::<8>()?;
        if sum(body) != u64::from_le_bytes(*check) {
            return None;
        }
        let mut r = Rest(body.strip_prefix(MARK)?);
        let key = r.u64()?;
        let text = r.list(4, Rest::u32)?;
        let slots = r.list(32, |r| Some(Places { from: r.size()?, window: r.size()?, rows: r.list(8, Rest::u64)?, used: r.list(4, Rest::u32)? }))?;
        let snaps = r.list(20, |r| Some(SnapAt { at: r.size()?, rows: r.size()?, file: r.u32()? }))?;
        let fits = slots.iter().all(|s| s.used.len() == text.len() && s.from <= text.len() && s.rows.iter().all(|r| r % 4 == 0)) && snaps.iter().all(|s| s.at > 0 && s.at <= text.len());
        (r.0.is_empty() && fits).then_some(Head { key, text, slots, snaps })
    }

    /// Tokens that can be taken up again if the first `n` are wanted.
    pub fn left(&self, n: usize) -> usize {
        if !self.snaps.is_empty() {
            return self.snaps.iter().map(|s| s.at).filter(|&at| at <= n).max().unwrap_or(0);
        }
        let n = n.min(self.text.len());
        if self.slots.iter().all(|s| Slots::reach(s.from, s.window, n)) { n } else { 0 }
    }
}

pub struct Chat {
    pub dir: PathBuf,
    pub head: Head,
    /// What the folder takes on the disk.
    pub bytes: u64,
    /// The text of the last save, also of one that did not come to its end.
    text: Vec<u32>,
    /// For every set of slots: what the file holds in a slot, as the tag of the
    /// text up to the position of that row.  A slot not in here is unknown.
    tags: Vec<HashMap<u32, u64>>,
    /// The snapshot files that are written to their end, each with its tag.
    snaps: HashMap<u32, u64>,
}

/// The state at a place of the text, to be kept with the rows.
pub struct Snapped<'a> {
    pub at: usize,
    pub rows: usize,
    pub buf: &'a Buf,
}

/// The caches that share one set of slots.
pub struct Group<'a> {
    pub slots: &'a Slots,
    pub caches: Vec<&'a Buf>,
}

impl Group<'_> {
    /// Bytes per slot of every cache.
    fn rows(&self) -> Vec<u64> {
        self.caches.iter().map(|b| b.size / self.slots.count() as u64).collect()
    }
}

#[derive(Debug, PartialEq)]
pub enum Saved {
    /// The chat is on the disk; so many rows of every set of slots and so many
    /// snapshots were written.
    Whole {
        rows: Vec<usize>,
        snaps: usize,
    },
    Stopped,
    NoRoom,
    /// This text cannot be kept.
    Unfit,
}

/// Neighbouring slots of one set, all in one block.
struct Run {
    group: usize,
    slot: u64,
    n: u64,
    /// The head on the disk names these slots.
    named: bool,
}

/// A row depends on the text up to its position and on nothing else, so this
/// says for every position which row belongs there.  Never 0.
fn chain(text: &[u32]) -> Vec<u64> {
    let next = |before: &mut u64, &t: &u32| {
        let mut hash = DefaultHasher::new();
        (*before, t).hash(&mut hash);
        *before = hash.finish().max(1);
        Some(*before)
    };
    text.iter().scan(0, next).collect()
}

/// What a snapshot holds: the state of the text up to `at`, taken with `rows`.
fn snap_tag(chain: &[u64], at: usize, rows: usize) -> u64 {
    let mut hash = DefaultHasher::new();
    (chain[at - 1], rows).hash(&mut hash);
    hash.finish()
}

fn snap_file(dir: &Path, n: u32) -> PathBuf {
    dir.join(format!("{n}.snap"))
}

/// Deletes the snapshot files the head does not name.
fn prune(dir: &Path, head: &Head) {
    let named: HashSet<PathBuf> = head.snaps.iter().map(|s| snap_file(dir, s.file)).collect();
    let gone = || -> io::Result<()> {
        for e in fs::read_dir(dir)? {
            let path = e?.path();
            if path.extension().is_some_and(|x| x == "snap") && !named.contains(&path) {
                fs::remove_file(path)?;
            }
        }
        Ok(())
    };
    if let Err(x) = gone() {
        crate::log(&format!("old snapshots in {} stay: {x}", dir.display()));
    }
}

/// Where cache `i` of a set, with `rows` bytes per slot, has `slot` in its file.
fn place(rows: &[u64], i: usize, slot: u64) -> u64 {
    let before: u64 = rows[..i].iter().sum();
    slot / BLOCK * BLOCK * rows.iter().sum::<u64>() + BLOCK * before + slot % BLOCK * rows[i]
}

/// Takes off `runs` what the stage holds at once: where each part goes in the
/// stage, the run, the cache and the bytes.
fn batch<'a>(runs: &mut &'a [Run], rows: &[Vec<u64>], stage: u64) -> Vec<(u64, &'a Run, usize, u64)> {
    let (mut parts, mut at) = (Vec::new(), 0);
    while let Some((run, rest)) = runs.split_first() {
        let r = &rows[run.group];
        if at + run.n * r.iter().sum::<u64>() > stage {
            break;
        }
        for (i, &each) in r.iter().enumerate() {
            parts.push((at, run, i, run.n * each));
            at += run.n * each;
        }
        *runs = rest;
    }
    parts
}

/// The stage cut into the pieces that go to or come from the files, each with
/// its file and place there.  Neighbours are one piece.
fn pieces<'a>(mut stage: &'a mut [u8], parts: &[(u64, &Run, usize, u64)], rows: &[Vec<u64>]) -> Vec<(&'a mut [u8], usize, u64)> {
    let mut joined: Vec<(usize, u64, u64)> = Vec::new();
    for &(_, run, i, len) in parts {
        let at = place(&rows[run.group], i, run.slot);
        match joined.last_mut() {
            Some((g, from, n)) if *g == run.group && *from + *n == at => *n += len,
            _ => joined.push((run.group, at, len)),
        }
    }
    let mut out = Vec::new();
    for (group, at, len) in joined {
        let (this, rest) = std::mem::take(&mut stage).split_at_mut(len as usize);
        stage = rest;
        out.extend(this.chunks_mut(PIECE).enumerate().map(|(k, piece)| (piece, group, at + (k * PIECE) as u64)));
    }
    out
}

/// (from, at, to, at, bytes), all in one command.
fn copy(gpu: &Gpu, c: &Cmd, parts: &[(&Buf, u64, &Buf, u64, u64)]) -> io::Result<()> {
    gpu.begin(c)?;
    // after what passes wrote, and before what the next one reads
    gpu.barrier(c);
    for &(from, a, to, b, n) in parts.iter().filter(|p| p.4 > 0) {
        gpu.copy(c, from, a, to, b, n);
    }
    gpu.barrier(c);
    gpu.end(c)?;
    gpu.run(c)
}

fn write_all(file: &File, mut bytes: &[u8], mut at: u64) -> io::Result<()> {
    while !bytes.is_empty() {
        let n = file.seek_write(bytes, at)?;
        if n == 0 {
            return Err(io::ErrorKind::WriteZero.into());
        }
        (bytes, at) = (&bytes[n..], at + n as u64);
    }
    Ok(())
}

fn read_all(file: &File, mut bytes: &mut [u8], mut at: u64) -> io::Result<()> {
    while !bytes.is_empty() {
        let n = file.seek_read(bytes, at)?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "a file of a kept chat is too short"));
        }
        (bytes, at) = (&mut std::mem::take(&mut bytes)[n..], at + n as u64);
    }
    Ok(())
}

fn rows_file(dir: &Path, group: usize) -> PathBuf {
    dir.join(format!("rows{group}"))
}

pub struct Kept {
    pub root: PathBuf,
    pub key: u64,
    /// Bytes all chats together should take at most.
    pub wish: u64,
    /// Oldest use first.
    pub chats: Vec<Chat>,
    /// Held open so that no other process changes the folders under us.
    _lock: File,
}

/// The head may be gone already: a save that writes over its rows takes it.
fn remove_head(dir: &Path) -> io::Result<()> {
    let path = dir.join(HEAD);
    // emptied and synced first: after a power cut a deleted file may be back
    match File::options().write(true).truncate(true).open(&path) {
        Ok(file) => {
            file.sync_all()?;
            drop(file);
            fs::remove_file(path)
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

/// Bytes of the files in a chat's folder.
fn size(dir: &Path) -> io::Result<u64> {
    fs::read_dir(dir)?.try_fold(0, |all, e| Ok(all + e?.metadata()?.len()))
}

impl Kept {
    pub fn open(root: &Path, key: u64, wish: u64) -> io::Result<Kept> {
        fs::create_dir_all(root)?;
        let lock = File::options().write(true).create(true).truncate(false).share_mode(0).open(root.join("lock"))?;
        let mut found = Vec::new();
        for e in fs::read_dir(root)? {
            let e = e?;
            let name = e.file_name();
            // only folders that we could have made are ours to read or delete
            let ours = name.to_str().is_some_and(|n| n.len() == 16 && n.bytes().all(|b| b.is_ascii_hexdigit()));
            if !ours || !e.file_type()?.is_dir() {
                continue;
            }
            let dir = e.path();
            let head = match fs::read(dir.join(HEAD)) {
                Ok(bytes) => Head::read(&bytes),
                Err(x) if x.kind() == io::ErrorKind::NotFound => None,
                // it may be whole and only busy: leave it for the next start
                Err(x) => {
                    crate::log(&format!("kept chat {}: {x}", dir.display()));
                    continue;
                }
            };
            let Some(head) = head else {
                if let Err(x) = fs::remove_dir_all(&dir) {
                    crate::log(&format!("broken kept chat {} stays: {x}", dir.display()));
                }
                continue;
            };
            let used = fs::metadata(dir.join(HEAD))?.modified()?;
            prune(&dir, &head);
            let bytes = size(&dir)?;
            let chain = chain(&head.text);
            let snaps = head.snaps.iter().map(|s| (s.file, snap_tag(&chain, s.at, s.rows))).collect();
            let tags = head.slots.iter().map(|s| s.used.iter().copied().zip(chain.iter().copied()).skip(s.from).collect()).collect();
            let text = head.text.clone();
            found.push((used, Chat { dir, head, bytes, text, tags, snaps }));
        }
        found.sort_by(|a, b| (a.0, &a.1.dir).cmp(&(b.0, &b.1.dir)));
        let chats = found.into_iter().map(|f| f.1).collect();
        Ok(Kept { root: root.to_path_buf(), key, wish, chats, _lock: lock })
    }

    /// The chats this model can take up, and their places in the list.
    fn ours(&self) -> impl Iterator<Item = (usize, &Chat)> {
        self.chats.iter().enumerate().filter(|(_, c)| c.head.key == self.key)
    }

    /// Their texts.
    pub fn texts(&self) -> impl Iterator<Item = &[u32]> {
        self.ours().map(|(_, c)| &c.head.text[..])
    }

    /// The chat that saves the most reading, and how many tokens of it: `same`
    /// says how many tokens a kept text shares with the wanted one.
    pub fn best(&self, same: impl Fn(&[u32]) -> usize) -> Option<(usize, usize)> {
        // of equals the last, which is the newest
        self.ours().map(|(i, c)| (i, c.head.left(same(&c.head.text)))).filter(|&(_, n)| n > 0).max_by_key(|&(_, n)| n)
    }

    /// Deletes the oldest chats until `need` more bytes may be kept, but never
    /// chat `not`; hands back where that one is afterwards.  None if there is
    /// no room, and if it cannot be made at all, nothing is deleted.
    pub fn room(&mut self, need: u64, mut not: Option<usize>, disk: (u64, u64)) -> Option<Option<usize>> {
        let mut held: u64 = self.chats.iter().map(|c| c.bytes).sum();
        // deleting moves bytes from held to free, so this stays as it is
        let may = mem::disk(disk, held, self.wish);
        if need.saturating_add(not.map_or(0, |i| self.chats[i].bytes)) > may {
            return None;
        }
        while need.saturating_add(held) > may {
            let oldest = usize::from(not == Some(0));
            held -= self.chats[oldest].bytes;
            if let Err(x) = self.forget(oldest) {
                crate::log(&format!("a kept chat could not be deleted: {x}"));
                return None;
            }
            not = not.map(|i| i - usize::from(oldest < i));
        }
        Some(not)
    }

    /// Deletes a chat.  The head goes first: what is left after a kill is not
    /// taken for a chat.
    pub fn forget(&mut self, i: usize) -> io::Result<()> {
        remove_head(&self.chats[i].dir)?;
        fs::remove_dir_all(self.chats.remove(i).dir)
    }

    /// The chat in which `text` is saved: one that holds nearly all of its own
    /// text in it, so that little is lost, or a new one.
    fn home(&mut self, text: &[u32], rows: &[Vec<u64>]) -> io::Result<usize> {
        let fits = |c: &Chat| c.head.key == self.key && c.head.slots.iter().map(|s| &s.rows).eq(rows);
        let same = |c: &Chat| c.text.iter().zip(text).take_while(|(a, b)| a == b).count();
        let near = self.chats.iter().enumerate().filter(|(_, c)| fits(c) && same(c) * 8 >= c.text.len() * 7);
        if let Some((i, _)) = near.max_by_key(|(_, c)| same(c)) {
            return Ok(i);
        }
        let mut name = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |t| t.as_nanos() as u64);
        let dir = loop {
            let dir = self.root.join(format!("{name:016x}"));
            match fs::create_dir(&dir) {
                Ok(()) => break dir,
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => name = name.wrapping_add(1),
                Err(e) => return Err(e),
            }
        };
        let slots = rows.iter().map(|r| Places { from: 0, window: 0, rows: r.clone(), used: Vec::new() }).collect();
        let head = Head { key: self.key, text: Vec::new(), slots, snaps: Vec::new() };
        self.chats.push(Chat { dir, head, bytes: 0, text: Vec::new(), tags: vec![HashMap::new(); rows.len()], snaps: HashMap::new() });
        Ok(self.chats.len() - 1)
    }

    /// Writes the snapshots and rows the disk does not have yet, then the head.
    /// `stop` is asked before each batch and each piece of a snapshot; what is
    /// written by then counts the next time.  `stage` is memory the CPU reads fast.
    #[allow(clippy::too_many_arguments)]
    pub fn save(&mut self, gpu: &Gpu, c: &Cmd, stage: &Buf, text: &[u32], groups: &[Group], snaps: &[Snapped], disk: (u64, u64), stop: &mut dyn FnMut() -> bool) -> io::Result<Saved> {
        let rows: Vec<Vec<u64>> = groups.iter().map(Group::rows).collect();
        let widest = rows.iter().map(|r| r.iter().sum::<u64>()).max().unwrap_or(0);
        if rows.iter().flatten().any(|r| r % 4 != 0) || widest > stage.size || groups.iter().any(|g| g.slots.used().1.len() != text.len()) || snaps.iter().any(|s| s.at == 0 || s.at > text.len()) {
            return Err(io::Error::other("these caches and this text cannot be kept"));
        }
        let mut i = self.home(text, &rows)?;
        let chain = chain(text);
        let chat = &self.chats[i];

        let mut runs: Vec<Run> = Vec::new();
        let mut grow = 0;
        let mut written = Vec::new();
        for (group, g) in groups.iter().enumerate() {
            let (from, used) = g.slots.used();
            let old = &chat.head.slots[group];
            let named: HashSet<u32> = old.used[old.from..].iter().copied().collect();
            let mut want: Vec<(bool, u64)> = (from..text.len()).filter(|&p| chat.tags[group].get(&used[p]) != Some(&chain[p])).map(|p| (named.contains(&used[p]), used[p].into())).collect();
            // those the head does not name first: until then it stays good
            want.sort_unstable();
            written.push(want.len());
            // never 0 slots: the stage holds at least one
            let most = stage.size.checked_div(rows[group].iter().sum()).unwrap_or(BLOCK);
            let first = runs.len();
            for (named, slot) in want {
                match runs[first..].last_mut() {
                    Some(r) if r.named == named && r.slot + r.n == slot && slot % BLOCK != 0 && r.n < most => r.n += 1,
                    _ => runs.push(Run { group, slot, n: 1, named }),
                }
            }
            let end = runs[first..].iter().flat_map(|r| rows[group].iter().enumerate().map(|(k, &each)| place(&rows[group], k, r.slot) + r.n * each)).max();
            let len = fs::metadata(rows_file(&chat.dir, group)).map_or(0, |m| m.len());
            grow += end.unwrap_or(0).saturating_sub(len);
        }
        // the file of every snapshot, and those that have to be written
        let mut named = Vec::new();
        let mut new: Vec<(u32, u64, &Buf)> = Vec::new();
        for s in snaps {
            let tag = snap_tag(&chain, s.at, s.rows);
            let there = chat.snaps.iter().map(|(&n, &t)| (n, t)).chain(new.iter().map(|w| (w.0, w.1))).find(|f| f.1 == tag);
            let n = match there {
                Some((n, _)) => n,
                None => {
                    // the head on the disk names only files in `chat.snaps`: they stay as they are
                    let taken = |n: &u32| chat.snaps.contains_key(n) || new.iter().any(|w| w.0 == *n);
                    let n = (0..).find(|n| !taken(n)).expect("fewer snapshots than numbers");
                    new.push((n, tag, s.buf));
                    grow += s.buf.size;
                    n
                }
            };
            named.push(SnapAt { at: s.at, rows: s.rows, file: n });
        }
        let places = groups.iter().zip(&rows).map(|(g, r)| {
            let (from, used) = g.slots.used();
            Places { from, window: g.slots.window(), rows: r.clone(), used: used.to_vec() }
        });
        let head = Head { key: self.key, text: text.to_vec(), slots: places.collect(), snaps: named };
        let bytes = head.write();

        match self.room(grow + bytes.len() as u64, Some(i), disk) {
            Some(at) => i = at.expect("asked for"),
            None => {
                if self.chats[i].bytes == 0 {
                    self.forget(i)?;
                }
                return Ok(Saved::NoRoom);
            }
        }
        let chat = &mut self.chats[i];
        chat.text = text.to_vec();
        for &(n, tag, buf) in &new {
            let file = File::create(snap_file(&chat.dir, n))?;
            let mut at = 0;
            while at < buf.size {
                if stop() {
                    chat.bytes = size(&chat.dir)?;
                    return Ok(Saved::Stopped);
                }
                let len = stage.size.min(buf.size - at);
                copy(gpu, c, &[(buf, at, stage, 0, len)])?;
                write_all(&file, &stage.slice::<u8>()[..len as usize], at)?;
                at += len;
            }
            file.sync_data()?;
            chat.snaps.insert(n, tag);
            chat.bytes = size(&chat.dir)?;
        }
        let open = |group| File::options().write(true).create(true).truncate(false).open(rows_file(&chat.dir, group));
        let mut files: Vec<Option<File>> = groups.iter().map(|_| None).collect();
        // the position of each slot, for its tag
        let at: Vec<HashMap<u64, usize>> = groups.iter().map(|g| (g.slots.used().0..text.len()).map(|p| (g.slots.at(p).into(), p)).collect()).collect();
        let mut left = &runs[..];
        while !left.is_empty() {
            if stop() {
                return Ok(Saved::Stopped);
            }
            let parts = batch(&mut left, &rows, stage.size);
            if parts.iter().any(|p| p.1.named) && !chat.head.text.is_empty() {
                // from here on the head would name rows that are no longer there
                remove_head(&chat.dir)?;
                chat.head.text.clear();
                chat.head.snaps.clear();
                chat.head.slots.iter_mut().for_each(|s| (s.from, s.used) = (0, Vec::new()));
            }
            for &(_, run, ..) in &parts {
                (run.slot..run.slot + run.n).for_each(|s| _ = chat.tags[run.group].remove(&(s as u32)));
                if files[run.group].is_none() {
                    files[run.group] = Some(open(run.group)?);
                }
            }
            let copies: Vec<_> = parts.iter().map(|&(to, run, k, n)| (groups[run.group].caches[k], run.slot * rows[run.group][k], stage, to, n)).collect();
            copy(gpu, c, &copies)?;
            let out = pieces(stage.slice::<u8>(), &parts, &rows);
            out.into_par_iter().try_for_each(|(piece, group, at)| write_all(files[group].as_ref().expect("opened above"), piece, at))?;
            for f in files.iter().flatten() {
                f.sync_data()?;
            }
            for &(_, run, ..) in &parts {
                for s in run.slot..run.slot + run.n {
                    chat.tags[run.group].insert(s as u32, chain[at[run.group][&s]]);
                }
            }
            chat.bytes = size(&chat.dir)?;
        }

        let snaps_written = new.len();
        let new = chat.dir.join("head.new");
        let file = File::create(&new)?;
        write_all(&file, &bytes, 0)?;
        file.sync_all()?;
        drop(file);
        fs::rename(new, chat.dir.join(HEAD))?;
        chat.head = head;
        prune(&chat.dir, &chat.head);
        chat.snaps.retain(|&n, _| chat.head.snaps.iter().any(|s| s.file == n));
        chat.bytes = size(&chat.dir)?;
        let chat = self.chats.remove(i);
        self.chats.push(chat);
        Ok(Saved::Whole { rows: written, snaps: snaps_written })
    }

    /// Brings the rows of chat `i` that a text of `n` of its tokens looks at
    /// back into the caches, each in the slot it had.
    #[allow(clippy::too_many_arguments)]
    pub fn load(&self, i: usize, n: usize, gpu: &Gpu, c: &Cmd, stage: &Buf, into: &[Group]) -> io::Result<()> {
        let chat = &self.chats[i];
        let rows: Vec<Vec<u64>> = into.iter().map(Group::rows).collect();
        if !chat.head.slots.iter().map(|s| &s.rows).eq(&rows) || n > chat.head.text.len() {
            return Err(io::Error::other("the kept chat is of other caches"));
        }
        let mut runs: Vec<Run> = Vec::new();
        for (group, s) in chat.head.slots.iter().enumerate() {
            let mut want: Vec<u64> = s.used[..n].iter().skip(s.from).map(|&s| s.into()).collect();
            want.sort_unstable();
            if want.last().is_some_and(|&s| s >= into[group].slots.count() as u64) {
                return Err(io::Error::other("the kept chat takes more slots than there are"));
            }
            let most = stage.size.checked_div(rows[group].iter().sum()).unwrap_or(BLOCK);
            if most == 0 {
                return Err(io::Error::other("a row does not fit the stage"));
            }
            let first = runs.len();
            for slot in want {
                match runs[first..].last_mut() {
                    Some(r) if slot <= r.slot + r.n + GAP && slot / BLOCK == r.slot / BLOCK && slot - r.slot < most => r.n = (slot - r.slot + 1).max(r.n),
                    _ => runs.push(Run { group, slot, n: 1, named: true }),
                }
            }
        }
        let mut files: Vec<Option<File>> = into.iter().map(|_| None).collect();
        let mut left = &runs[..];
        while !left.is_empty() {
            let parts = batch(&mut left, &rows, stage.size);
            for &(_, run, ..) in &parts {
                if files[run.group].is_none() {
                    files[run.group] = Some(File::open(rows_file(&chat.dir, run.group))?);
                }
            }
            let out = pieces(stage.slice::<u8>(), &parts, &rows);
            out.into_par_iter().try_for_each(|(piece, group, at)| read_all(files[group].as_ref().expect("opened above"), piece, at))?;
            let copies: Vec<_> = parts.iter().map(|&(from, run, k, len)| (stage, from, into[run.group].caches[k], run.slot * rows[run.group][k], len)).collect();
            copy(gpu, c, &copies)?;
        }
        Ok(())
    }

    /// Brings snapshot `k` of the head of chat `i` back.
    pub fn load_snap(&self, i: usize, k: usize, gpu: &Gpu, c: &Cmd, stage: &Buf, into: &Buf) -> io::Result<()> {
        let chat = &self.chats[i];
        let snap = chat.head.snaps.get(k).ok_or_else(|| io::Error::other("the kept chat has no such snapshot"))?;
        let file = File::open(snap_file(&chat.dir, snap.file))?;
        if file.metadata()?.len() != into.size {
            return Err(io::Error::other("a snapshot of the kept chat has another size"));
        }
        let mut at = 0;
        while at < into.size {
            let len = stage.size.min(into.size - at);
            read_all(&file, &mut stage.slice::<u8>()[..len as usize], at)?;
            copy(gpu, c, &[(stage, 0, into, at, len)])?;
            at += len;
        }
        Ok(())
    }

    /// Marks a chat as used now; hands back where it is afterwards.
    pub fn touch(&mut self, i: usize) -> io::Result<usize> {
        File::options().write(true).open(self.chats[i].dir.join(HEAD))?.set_modified(SystemTime::now())?;
        let chat = self.chats.remove(i);
        self.chats.push(chat);
        Ok(self.chats.len() - 1)
    }
}

/// The chats of one model on the disk, and what it takes to move them.
pub struct Shelf {
    pub kept: Kept,
    stage: Buf,
    cmd: Cmd,
}

impl Shelf {
    pub fn open(gpu: &Gpu, root: &Path, files: &[&Path], ctx: usize, wish: u64) -> io::Result<Shelf> {
        let kept = Kept::open(root, key(files, ctx)?, wish)?;
        // the buffer last: a command cannot be given back on its own
        let cmd = gpu.cmd()?;
        Ok(Shelf { kept, stage: gpu.buffer(STAGE, Place::Readback)?, cmd })
    }

    pub fn save(&mut self, gpu: &Gpu, text: &[u32], groups: &[Group], snaps: &[Snapped], stop: &mut dyn FnMut() -> bool) -> io::Result<Saved> {
        let disk = mem::disk_free(&self.kept.root)?;
        self.kept.save(gpu, &self.cmd, &self.stage, text, groups, snaps, disk, stop)
    }

    pub fn load(&self, gpu: &Gpu, i: usize, n: usize, into: &[Group]) -> io::Result<()> {
        self.kept.load(i, n, gpu, &self.cmd, &self.stage, into)
    }

    pub fn load_snap(&self, gpu: &Gpu, i: usize, k: usize, into: &Buf) -> io::Result<()> {
        self.kept.load_snap(i, k, gpu, &self.cmd, &self.stage, into)
    }

    #[cfg(test)]
    pub fn free(self, gpu: &Gpu) {
        gpu.free(self.stage);
    }
}

/// What a kept chat is tied to: this very program, the files of the model as
/// they are now, and the context: a smaller one has no slot for all of a long
/// chat.
pub fn key(files: &[&Path], ctx: usize) -> io::Result<u64> {
    let mut hash = DefaultHasher::new();
    ctx.hash(&mut hash);
    let mut program = File::open(std::env::current_exe()?)?;
    let mut piece = vec![0; 1 << 16];
    loop {
        match program.read(&mut piece)? {
            0 => break,
            n => hash.write(&piece[..n]),
        }
    }
    for &f in files {
        let m = fs::metadata(f)?;
        (f, m.len(), m.modified()?).hash(&mut hash);
    }
    Ok(hash.finish())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use super::*;

    /// A folder of its own, gone at the end.
    struct Folder(PathBuf);

    impl Folder {
        fn new() -> Folder {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let name = format!("magic-kept-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed));
            let dir = std::env::temp_dir().join(name);
            fs::create_dir(&dir).expect("a new folder");
            Folder(dir)
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// A head without snapshots over a text whose slots are all there.
    fn plain(key: u64, text: &[u32]) -> Head {
        let used = (0..text.len() as u32).collect();
        Head { key, text: text.to_vec(), slots: vec![Places { from: 0, window: usize::MAX, rows: vec![100], used }], snaps: Vec::new() }
    }

    fn small() -> Head {
        Head {
            key: 0x1122_3344_5566_7788,
            text: vec![5, 6, u32::MAX],
            slots: vec![Places { from: 0, window: usize::MAX, rows: vec![70_000, 4], used: vec![0, 1, 2] }, Places { from: 1, window: 2, rows: Vec::new(), used: vec![7, 0, 1] }],
            snaps: vec![SnapAt { at: 2, rows: 4, file: 9 }],
        }
    }

    /// A chat of exactly `bytes`, last used `age` seconds after a fixed time.
    fn chat(root: &Path, name: u64, age: u64, head: &Head, bytes: u64) -> PathBuf {
        let dir = root.join(format!("{name:016x}"));
        fs::create_dir(&dir).expect("folder");
        let written = head.write();
        fs::write(dir.join("rows"), vec![0; bytes as usize - written.len()]).expect("rows");
        fs::write(dir.join(HEAD), written).expect("head");
        let time = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000 + age);
        File::options().write(true).open(dir.join(HEAD)).expect("head").set_modified(time).expect("time");
        dir
    }

    /// Three chats of 1000 bytes; made in another order than they were used.
    fn three(root: &Path) -> [PathBuf; 3] {
        let c = chat(root, 1, 30, &plain(1, &[3]), 1000);
        let a = chat(root, 2, 10, &plain(1, &[1]), 1000);
        let b = chat(root, 3, 20, &plain(2, &[2]), 1000);
        [a, b, c]
    }

    fn dirs(k: &Kept) -> Vec<&Path> {
        k.chats.iter().map(|c| c.dir.as_path()).collect()
    }

    /// Bytes per slot of the four caches; the first three share their slots.
    const ROWS: [u64; 4] = [16, 4, 36, 8];

    /// A model that is only its caches: what a row holds follows from the text
    /// up to it, by a rule of the test's own.
    struct Toy {
        text: Vec<u32>,
        slots: [Slots; 2],
        caches: Vec<Buf>,
        /// (at, rows, state) of the snapshots it holds
        snaps: Vec<(usize, usize, Buf)>,
    }

    /// Bytes of a snapshot: three pieces of the stage.
    const SNAP: usize = 10_000;

    /// With snapshots, as in a model that needs them, no set has a window.
    fn empty(snapshots: bool) -> [Slots; 2] {
        [Slots::whole(2500), if snapshots { Slots::whole(2500) } else { Slots::new(700, 300, 200) }]
    }

    /// The state taken with `rows` at a place with this state.
    fn snapshot(state: u64, rows: usize) -> Vec<u8> {
        (0..SNAP as u64).map(|b| ((state ^ ((rows as u64) << 32 | b)).wrapping_mul(0xD6E8_FEB8_6659_FD93) >> 56) as u8).collect()
    }

    fn snapped(snaps: &[(usize, usize, Buf)]) -> Vec<Snapped<'_>> {
        snaps.iter().map(|(at, rows, buf)| Snapped { at: *at, rows: *rows, buf }).collect()
    }

    /// One number for every beginning of the text.
    fn states(text: &[u32]) -> Vec<u64> {
        let next = |h: &mut u64, &t: &u32| {
            *h = (h.rotate_left(17) ^ u64::from(t + 1)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            Some(*h)
        };
        text.iter().scan(7, next).collect()
    }

    /// The row of a position with this state in cache `k`.
    fn row(state: u64, k: usize) -> Vec<u8> {
        (0..ROWS[k]).map(|b| ((state ^ (k as u64 * 1000 + b)).wrapping_mul(0xD6E8_FEB8_6659_FD93) >> 56) as u8).collect()
    }

    fn groups<'a>(slots: &'a [Slots; 2], caches: &'a [Buf]) -> [Group<'a>; 2] {
        [Group { slots: &slots[0], caches: caches[..3].iter().collect() }, Group { slots: &slots[1], caches: caches[3..].iter().collect() }]
    }

    fn buffers(gpu: &Gpu, snapshots: bool) -> Vec<Buf> {
        let count = [2500, 2500, 2500, empty(snapshots)[1].count() as u64];
        ROWS.iter().zip(count).map(|(r, n)| gpu.buffer(r * n, Place::Readback).expect("buffer")).collect()
    }

    fn cell(caches: &[Buf], k: usize, slot: u32) -> &mut [u8] {
        &mut caches[k].slice::<u8>()[slot as usize * ROWS[k] as usize..][..ROWS[k] as usize]
    }

    /// Every row of positions `from..n` is the one the text says.
    fn check(slots: &[Slots; 2], caches: &[Buf], text: &[u32], n: usize) -> usize {
        let states = states(text);
        let mut rows = 0;
        for (k, _) in ROWS.iter().enumerate() {
            let s = &slots[usize::from(k == 3)];
            for (p, &state) in states.iter().enumerate().take(n).skip(s.used().0) {
                assert_eq!(cell(caches, k, s.at(p)), row(state, k), "cache {k}, position {p} of {n}");
                rows += 1;
            }
        }
        rows
    }

    struct Draw(u64);

    impl Draw {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (self.0 >> 33) as usize % n
        }
    }

    impl Toy {
        fn new(gpu: &Gpu, snapshots: bool) -> Toy {
            Toy { text: Vec::new(), slots: empty(snapshots), caches: buffers(gpu, snapshots), snaps: Vec::new() }
        }

        /// Takes a snapshot of the present text; a fifth one puts one out.
        fn take(&mut self, gpu: &Gpu, draw: &mut Draw) {
            let Some(&state) = states(&self.text).last() else { return };
            let rows = 1 + draw.below(3);
            let buf = gpu.buffer(SNAP as u64, Place::Readback).expect("buffer");
            buf.slice::<u8>().copy_from_slice(&snapshot(state, rows));
            self.snaps.push((self.text.len(), rows, buf));
            if self.snaps.len() > 4 {
                gpu.free(self.snaps.remove(draw.below(5)).2);
            }
        }

        /// A pass of 1 to 64 rows, of which some become text.
        fn grow(&mut self, draw: &mut Draw, most: usize, all: bool) {
            let t = 1 + draw.below(64);
            let keep: Vec<usize> = (0..t).filter(|_| all || draw.below(4) != 0).take(most - self.text.len()).collect();
            for (k, _) in ROWS.iter().enumerate() {
                for i in 0..t {
                    cell(&self.caches, k, self.slots[usize::from(k == 3)].of(i)).fill(draw.below(256) as u8);
                }
            }
            let at = self.text.len();
            // few different tokens, so the same one often comes back in a place
            self.text.extend(keep.iter().map(|_| draw.below(3) as u32));
            let states = states(&self.text);
            for (k, _) in ROWS.iter().enumerate() {
                for (j, &i) in keep.iter().enumerate() {
                    let slot = self.slots[usize::from(k == 3)].of(i);
                    cell(&self.caches, k, slot).copy_from_slice(&row(states[at + j], k));
                }
            }
            self.slots.iter_mut().for_each(|s| drop(s.commit(&keep)));
        }

        fn cut(&mut self, draw: &mut Draw) {
            let (from, window) = (self.slots[1].used().0, self.slots[1].window());
            let low = if from == 0 { 0 } else { from + window };
            let len = self.text.len();
            let n = if draw.below(5) == 0 { low + draw.below(len - low + 1) } else { len.saturating_sub(draw.below(len / 16 + 2)).max(low) };
            assert!(self.slots.iter_mut().all(|s| s.truncate(n)));
            self.text.truncate(n);
        }
    }

    fn with_head(root: &Path) -> Vec<PathBuf> {
        let dirs = fs::read_dir(root).expect("root").map(|e| e.expect("entry").path());
        dirs.filter(|d| d.join(HEAD).exists()).collect()
    }

    /// Loads the snapshots of chat `i` up to `n` and holds each against its
    /// text.
    fn snaps_of(kept: &Kept, i: usize, n: usize, gpu: &Gpu, c: &Cmd, stage: &Buf) -> Vec<(usize, usize, Buf)> {
        let head = &kept.chats[i].head;
        let states = states(&head.text);
        let mut loaded = Vec::new();
        for (k, s) in head.snaps.iter().enumerate().filter(|s| s.1.at <= n) {
            let buf = gpu.buffer(SNAP as u64, Place::Readback).expect("buffer");
            buf.slice::<u8>().fill(0);
            kept.load_snap(i, k, gpu, c, stage, &buf).expect("snapshot");
            assert!(buf.slice::<u8>() == snapshot(states[s.at - 1], s.rows), "snapshot at {} with {}", s.at, s.rows);
            loaded.push((s.at, s.rows, buf));
        }
        loaded
    }

    /// What a kill would leave now, opened by a new process: all it offers has
    /// to be right.  Returns the rows and snapshots compared, None if it offers
    /// nothing.
    fn killed(gpu: &Gpu, c: &Cmd, stage: &Buf, root: &Path, other: &[Buf], snapshots: bool) -> Option<(usize, usize)> {
        let copy = Folder::new();
        for e in fs::read_dir(root).expect("root").map(|e| e.expect("entry")).filter(|e| e.path().is_dir()) {
            let to = copy.0.join(e.file_name());
            fs::create_dir(&to).expect("folder");
            for f in fs::read_dir(e.path()).expect("chat").map(|f| f.expect("file")) {
                fs::copy(f.path(), to.join(f.file_name())).expect("copied");
            }
        }
        let k = Kept::open(&copy.0, 1, u64::MAX).expect("open");
        let mut compared = None;
        for (i, chat) in k.chats.iter().enumerate() {
            let n = chat.head.left(chat.head.text.len());
            if n == 0 {
                continue;
            }
            let slots: [Slots; 2] = std::array::from_fn(|g| empty(snapshots)[g].again(chat.head.slots[g].from, chat.head.slots[g].used.clone()).expect("slots"));
            other.iter().for_each(|b| b.slice::<u8>().fill(0));
            k.load(i, n, gpu, c, stage, &groups(&slots, other)).expect("load");
            let (rows, snaps) = compared.get_or_insert((0, 0));
            *rows += check(&slots, other, &chat.head.text, n);
            for (.., buf) in snaps_of(&k, i, n, gpu, c, stage) {
                *snaps += 1;
                gpu.free(buf);
            }
        }
        compared
    }

    /// The snapshot files of all chats, with their sizes.
    fn snap_files(root: &Path) -> HashSet<(PathBuf, u64)> {
        let dirs = fs::read_dir(root).expect("root").map(|e| e.expect("entry").path()).filter(|d| d.is_dir());
        let files = dirs.flat_map(|d| fs::read_dir(d).expect("chat").map(|e| e.expect("file")));
        files.filter(|e| e.path().extension().is_some_and(|x| x == "snap")).map(|e| (e.path(), e.metadata().expect("size").len())).collect()
    }

    #[test]
    fn kept_rows_come_back_after_any_order_of_events() {
        any_order(false);
    }

    #[test]
    fn kept_snapshots_come_back_after_any_order_of_events() {
        any_order(true);
    }

    fn any_order(snapshots: bool) {
        let gpu = Gpu::open().expect("a GPU");
        let c = gpu.cmd().expect("cmd");
        let stage = gpu.buffer(4096, Place::Readback).expect("buffer");
        let mut toy = Toy::new(&gpu, snapshots);
        let other = buffers(&gpu, snapshots);
        let f = Folder::new();
        let plenty = (1 << 50, 1 << 50);
        // room for two or three chats
        let open = || Kept::open(&f.0, 1, 400_000).expect("open");
        let mut kept = open();
        let mut draw = Draw(11);
        let (mut compared, mut offered, mut with, mut without, mut deleted, mut stopped, mut loads) = (0, 0, 0, 0, 0, 0, 0);
        let (mut seen, mut inside, mut found, mut gone) = (0, 0, 0, 0);
        let mut killed_snaps = 0;
        let mut kill = |root: &Path| match killed(&gpu, &c, &stage, root, &other, snapshots) {
            Some((rows, snaps)) => (with, offered, killed_snaps) = (with + 1, offered + rows, killed_snaps + snaps),
            None => without += 1,
        };
        for _ in 0..600 {
            match draw.below(20) {
                0..=8 => {
                    for _ in 0..=draw.below(8) {
                        toy.grow(&mut draw, 2400, false);
                        if snapshots && draw.below(6) == 0 {
                            toy.take(&gpu, &mut draw);
                        }
                    }
                }
                9..=11 => {
                    toy.cut(&mut draw);
                    let (behind, stay): (Vec<_>, Vec<_>) = toy.snaps.drain(..).partition(|s| s.0 > toy.text.len());
                    behind.into_iter().for_each(|s| gpu.free(s.2));
                    toy.snaps = stay;
                    if snapshots && draw.below(2) == 0 {
                        toy.take(&gpu, &mut draw);
                    }
                }
                12..=17 => {
                    let end = if draw.below(2) == 0 { usize::MAX } else { draw.below(6) };
                    let before = with_head(&f.0);
                    let files = snap_files(&f.0);
                    let (mut asked, mut lost) = (0, false);
                    let mut stop = || {
                        // a folder that is still there without the head it had
                        lost |= before.iter().any(|d| d.exists() && !d.join(HEAD).exists());
                        if draw.below(6) == 0 {
                            kill(&f.0);
                        }
                        asked += 1;
                        asked > end
                    };
                    let saved = kept.save(&gpu, &c, &stage, &toy.text, &groups(&toy.slots, &toy.caches), &snapped(&toy.snaps), plenty, &mut stop).expect("save");
                    deleted += usize::from(lost);
                    kill(&f.0);
                    match saved {
                        Saved::Stopped => {
                            stopped += 1;
                            inside += usize::from(snap_files(&f.0).iter().any(|s| s.1 < SNAP as u64 && !files.contains(s)));
                        }
                        Saved::Whole { snaps, .. } => {
                            let distinct: HashSet<(usize, usize)> = toy.snaps.iter().map(|s| (s.0, s.1)).collect();
                            found += distinct.len() - snaps;
                            let chat = kept.chats.last().expect("the saved one");
                            let there: HashSet<PathBuf> = snap_files(&f.0).into_iter().map(|s| s.0).filter(|p| p.starts_with(&chat.dir)).collect();
                            assert_eq!(there, chat.head.snaps.iter().map(|s| chat.dir.join(format!("{}.snap", s.file))).collect());
                            assert_eq!(chat.head.snaps.len(), toy.snaps.len());
                            gone += files.iter().filter(|s| s.0.starts_with(&chat.dir) && !there.contains(&s.0)).count();
                            let again = kept.save(&gpu, &c, &stage, &toy.text, &groups(&toy.slots, &toy.caches), &snapped(&toy.snaps), plenty, &mut || false);
                            assert_eq!(again.expect("save"), Saved::Whole { rows: vec![0, 0], snaps: 0 });
                        }
                        Saved::NoRoom | Saved::Unfit => panic!("no room"),
                    }
                }
                _ => {
                    drop(kept);
                    kept = open();
                    let text = &toy.text;
                    let Some((i, n)) = kept.best(|have| have.iter().zip(text).take_while(|(a, b)| a == b).count()) else { continue };
                    let head = &kept.chats[i].head;
                    let mut slots: [Slots; 2] = std::array::from_fn(|g| empty(snapshots)[g].again(head.slots[g].from, head.slots[g].used.clone()).expect("slots"));
                    toy.caches.iter().for_each(|b| b.slice::<u8>().fill(0));
                    kept.load(i, n, &gpu, &c, &stage, &groups(&slots, &toy.caches)).expect("load");
                    compared += check(&slots, &toy.caches, &head.text, n);
                    assert!(slots.iter_mut().all(|s| s.truncate(n)));
                    toy.text = head.text[..n].to_vec();
                    toy.slots = slots;
                    let loaded = snaps_of(&kept, i, n, &gpu, &c, &stage);
                    seen += loaded.len();
                    std::mem::replace(&mut toy.snaps, loaded).into_iter().for_each(|s| gpu.free(s.2));
                    loads += 1;
                }
            }
        }
        compared += offered;
        println!("{compared} rows compared, {with} copies with a chat, {without} without, {deleted} heads deleted before a write, {stopped} saves stopped, {loads} loads");
        assert!([compared, with, without, deleted, stopped, loads].iter().all(|&n| n > 0));
        if snapshots {
            seen += killed_snaps;
            println!("{seen} snapshots compared, {inside} saves stopped inside one, {found} found on disk, {gone} files deleted after a new head");
            assert!([seen, inside, found, gone].iter().all(|&n| n > 0));
        }
        toy.snaps.into_iter().for_each(|s| gpu.free(s.2));
        toy.caches.into_iter().chain(other).chain([stage]).for_each(|b| gpu.free(b));
    }

    /// 2500 slots with 16, 4 and 36 bytes, 56 together: a block is 57344 bytes,
    /// its caches begin at 0, 16384 and 20480.  Slot 1023 is at 1023 * 16 =
    /// 16368, 16384 + 1023 * 4 = 20476 and 20480 + 1023 * 36 = 57308; slot 1024
    /// begins the second block: 57344, 57344 + 16384 and 57344 + 20480.
    #[test]
    fn rows_lie_in_blocks_of_1024_slots() {
        let gpu = Gpu::open().expect("a GPU");
        let c = gpu.cmd().expect("cmd");
        let stage = gpu.buffer(4096, Place::Readback).expect("buffer");
        let mut toy = Toy::new(&gpu, false);
        let mut draw = Draw(5);
        while toy.text.len() < 1025 {
            toy.grow(&mut draw, 1025, true);
        }
        // with every row kept, the whole slots are handed out in order
        assert_eq!((toy.slots[0].at(1023), toy.slots[0].at(1024)), (1023, 1024));
        let f = Folder::new();
        let mut kept = Kept::open(&f.0, 1, u64::MAX).expect("open");
        let save = |kept: &mut Kept, toy: &Toy, may: (u64, u64)| kept.save(&gpu, &c, &stage, &toy.text, &groups(&toy.slots, &toy.caches), &[], may, &mut || false).expect("save");
        let plenty = (1 << 50, 1 << 50);
        assert_eq!(save(&mut kept, &toy, (0, 0)), Saved::NoRoom);
        assert!(kept.chats.is_empty() && fs::read_dir(&f.0).expect("root").count() == 1);
        // the window keeps 300 of the 1025 positions
        assert_eq!(save(&mut kept, &toy, plenty), Saved::Whole { rows: vec![1025, 300], snaps: 0 });
        assert_eq!(save(&mut kept, &toy, plenty), Saved::Whole { rows: vec![0, 0], snaps: 0 });

        let file = fs::read(kept.chats[0].dir.join("rows0")).expect("rows");
        assert_eq!(file.len(), 77_824 + 36);
        let states = states(&toy.text);
        for (position, at) in [(1023, [16_368, 20_476, 57_308]), (1024, [57_344, 73_728, 77_824])] {
            for (k, at) in at.into_iter().enumerate() {
                assert_eq!(file[at..][..ROWS[k] as usize], row(states[position], k), "position {position}, cache {k}");
            }
        }

        while toy.text.len() < 1030 {
            toy.grow(&mut draw, 1030, true);
        }
        assert_eq!(save(&mut kept, &toy, plenty), Saved::Whole { rows: vec![5, 5], snaps: 0 });
        let other = buffers(&gpu, false);
        kept.load(0, 1030, &gpu, &c, &stage, &groups(&toy.slots, &other)).expect("load");
        check(&toy.slots, &other, &toy.text, 1030);
        // other row sizes
        let [first, mut second] = groups(&toy.slots, &other);
        second.caches[0] = &other[0];
        assert!(kept.load(0, 1030, &gpu, &c, &stage, &[first, second]).is_err());
        let path = kept.chats[0].dir.join("rows0");
        let len = fs::metadata(&path).expect("rows").len();
        File::options().write(true).open(path).expect("rows").set_len(len - 1).expect("cut");
        let cut = kept.load(0, 1030, &gpu, &c, &stage, &groups(&toy.slots, &other));
        assert_eq!(cut.expect_err("short").kind(), io::ErrorKind::UnexpectedEof);
        toy.caches.into_iter().chain(other).chain([stage]).for_each(|b| gpu.free(b));
    }

    #[test]
    fn a_snapshot_that_is_not_whole_is_an_error() {
        let gpu = Gpu::open().expect("a GPU");
        let c = gpu.cmd().expect("cmd");
        let stage = gpu.buffer(4096, Place::Readback).expect("buffer");
        let mut toy = Toy::new(&gpu, true);
        let mut draw = Draw(9);
        toy.grow(&mut draw, 64, true);
        toy.take(&gpu, &mut draw);
        let f = Folder::new();
        let mut kept = Kept::open(&f.0, 1, u64::MAX).expect("open");
        let n = toy.text.len();
        let save = |kept: &mut Kept, at: usize| {
            let snaps = [Snapped { at, rows: 1, buf: &toy.snaps[0].2 }];
            kept.save(&gpu, &c, &stage, &toy.text, &groups(&toy.slots, &toy.caches), &snaps, (1 << 50, 1 << 50), &mut || false)
        };
        assert!(save(&mut kept, 0).is_err());
        assert!(save(&mut kept, n + 1).is_err());
        assert_eq!(save(&mut kept, n).expect("save"), Saved::Whole { rows: vec![n, n], snaps: 1 });
        let dir = kept.chats[0].dir.clone();
        let into = gpu.buffer(SNAP as u64, Place::Readback).expect("buffer");
        assert!(kept.load_snap(0, 0, &gpu, &c, &stage, &into).is_ok());
        assert!(kept.load_snap(0, 1, &gpu, &c, &stage, &into).is_err());
        // what the head does not name is gone after a new start
        fs::write(dir.join("7.snap"), "left over").expect("file");
        drop(kept);
        let kept = Kept::open(&f.0, 1, u64::MAX).expect("open");
        assert!(!dir.join("7.snap").exists() && dir.join("0.snap").exists());
        let file = File::options().write(true).open(dir.join("0.snap")).expect("snapshot");
        for len in [SNAP - 1, SNAP + 1] {
            file.set_len(len as u64).expect("length");
            assert!(kept.load_snap(0, 0, &gpu, &c, &stage, &into).is_err(), "{len}");
        }
        drop(file);
        fs::remove_file(dir.join("0.snap")).expect("removed");
        assert!(kept.load_snap(0, 0, &gpu, &c, &stage, &into).is_err());
        toy.caches.into_iter().chain(toy.snaps.into_iter().map(|s| s.2)).chain([into, stage]).for_each(|b| gpu.free(b));
    }

    #[test]
    fn a_head_comes_back_as_written() {
        let empty = Head { key: 0, text: Vec::new(), slots: Vec::new(), snaps: Vec::new() };
        for head in [empty, plain(3, &[]), small()] {
            assert_eq!(Head::read(&head.write()), Some(head));
        }
    }

    #[test]
    fn a_cut_or_changed_head_is_refused() {
        let good = small().write();
        for n in 0..good.len() {
            assert_eq!(Head::read(&good[..n]), None, "cut to {n}");
        }
        for i in 0..good.len() {
            for flip in [1, 0x80, 0xFF] {
                let mut bad = good.clone();
                bad[i] ^= flip;
                assert_eq!(Head::read(&bad), None, "byte {i} with {flip}");
            }
        }
    }

    /// The sum is right, so only the content can give these away.
    #[test]
    fn a_head_that_does_not_go_together_is_refused() {
        let wrong = |change: fn(&mut Head)| {
            let mut head = small();
            change(&mut head);
            Head::read(&head.write())
        };
        assert!(wrong(|h| h.snaps[0].at = 3).is_some());
        assert!(wrong(|h| h.snaps[0].at = 4).is_none());
        assert!(wrong(|h| h.snaps[0].at = 0).is_none());
        assert!(wrong(|h| h.slots[1].used.truncate(2)).is_none());
        assert!(wrong(|h| h.slots[0].used.push(3)).is_none());
        assert!(wrong(|h| h.slots[1].from = 4).is_none());
        assert!(wrong(|h| h.slots[0].rows[1] = 6).is_none());
        let sealed = |mut body: Vec<u8>| {
            let check = sum(&body);
            put(&mut body, check);
            Head::read(&body)
        };
        let good = small().write();
        let body = good[..good.len() - 8].to_vec();
        assert!(sealed(body.clone()).is_some());
        assert!(sealed([body.clone(), vec![0]].concat()).is_none());
        // the count of the tokens, behind the mark and the key
        for n in [1 << 20, u64::MAX / 4, u64::MAX] {
            let mut bad = body.clone();
            bad[16..24].copy_from_slice(&n.to_le_bytes());
            assert!(sealed(bad).is_none(), "{n}");
        }
        let mut other = body;
        other[7] = 2;
        assert!(sealed(other).is_none());
    }

    #[test]
    fn a_text_is_taken_up_at_the_snapshot_below() {
        let text: Vec<u32> = (0..12).collect();
        let mut head = plain(1, &text);
        head.snaps = vec![SnapAt { at: 10, rows: 0, file: 1 }, SnapAt { at: 5, rows: 0, file: 0 }];
        for (n, left) in [(0, 0), (4, 0), (5, 5), (6, 5), (9, 5), (10, 10), (11, 10), (100, 10)] {
            assert_eq!(head.left(n), left, "{n}");
        }
    }

    #[test]
    fn without_snapshots_all_that_the_window_looks_at_must_be_there() {
        let mut head = plain(1, &(0..10).collect::<Vec<_>>());
        assert_eq!([0, 1, 10, 11].map(|n| head.left(n)), [0, 1, 10, 10]);
        // 3 positions gave their slot back and a row looks at 4
        head.slots.push(Places { from: 3, window: 4, rows: Vec::new(), used: head.slots[0].used.clone() });
        for (n, left) in [(0, 0), (6, 0), (7, 7), (8, 8), (10, 10), (11, 10)] {
            assert_eq!(head.left(n), left, "{n}");
        }
        head.slots[1].window = usize::MAX;
        assert_eq!(head.left(10), 0);
    }

    #[test]
    fn the_longest_of_our_chats_wins_and_the_newest_of_equals() {
        let f = Folder::new();
        let long = chat(&f.0, 1, 10, &plain(1, &[1, 2, 3, 4]), 1000);
        chat(&f.0, 2, 20, &plain(1, &[1, 2]), 1000);
        let new = chat(&f.0, 3, 30, &plain(1, &[1, 2, 8]), 1000);
        chat(&f.0, 4, 40, &plain(2, &[1, 2, 3, 4]), 1000);
        let k = Kept::open(&f.0, 1, 1 << 20).expect("open");
        let same = |want: &'static [u32]| move |have: &[u32]| have.iter().zip(want).take_while(|(a, b)| a == b).count();
        let (i, n) = k.best(same(&[1, 2, 3, 4])).expect("found");
        assert_eq!((&k.chats[i].dir, n), (&long, 4));
        let (i, n) = k.best(same(&[1, 2, 9])).expect("found");
        assert_eq!((&k.chats[i].dir, n), (&new, 2));
        assert_eq!(k.best(same(&[7])), None);
    }

    #[test]
    fn the_oldest_go_first() {
        let f = Folder::new();
        let [a, b, c] = three(&f.0);
        let plenty = (1 << 50, 1 << 50);
        let mut k = Kept::open(&f.0, 1, 3000).expect("open");
        assert_eq!(dirs(&k), [&a, &b, &c]);
        assert!(k.chats.iter().all(|c| c.bytes == 1000));
        assert_eq!(k.room(0, None, plenty), Some(None));
        assert_eq!(k.chats.len(), 3);
        assert_eq!(k.room(1, None, plenty), Some(None));
        assert_eq!(dirs(&k), [&b, &c]);
        assert!(!a.exists() && b.exists());
        assert_eq!(k.room(3000, None, plenty), Some(None));
        assert!(k.chats.is_empty() && !b.exists() && !c.exists());
    }

    #[test]
    fn a_full_disk_counts_like_the_wish() {
        let f = Folder::new();
        let [_, b, c] = three(&f.0);
        let mut k = Kept::open(&f.0, 1, u64::MAX).expect("open");
        // 10 GB of 100 stay free and 1000 bytes of them are missing: 2000 may be kept
        assert_eq!(k.room(0, None, ((10 << 30) - 1000, 100 << 30)), Some(None));
        assert_eq!(dirs(&k), [&b, &c]);
    }

    #[test]
    fn the_wanted_chat_is_never_deleted() {
        let plenty = (1 << 50, 1 << 50);
        let f = Folder::new();
        let [a, b, c] = three(&f.0);
        let mut k = Kept::open(&f.0, 1, 3000).expect("open");
        assert_eq!(k.room(1500, Some(0), plenty), Some(Some(0)));
        assert_eq!(dirs(&k), [&a]);
        assert!(a.join(HEAD).exists() && !b.exists() && !c.exists());
        drop(k);
        let f = Folder::new();
        let [_, b, c] = three(&f.0);
        let mut k = Kept::open(&f.0, 1, 3000).expect("open");
        assert_eq!(k.room(1, Some(2), plenty), Some(Some(1)));
        assert_eq!(dirs(&k), [&b, &c]);
    }

    #[test]
    fn room_that_cannot_be_made_deletes_nothing() {
        let plenty = (1 << 50, 1 << 50);
        let f = Folder::new();
        let all = three(&f.0);
        let mut k = Kept::open(&f.0, 1, 3000).expect("open");
        assert_eq!(k.room(3001, None, plenty), None);
        assert_eq!(k.room(2001, Some(1), plenty), None);
        assert_eq!(k.room(u64::MAX, Some(1), plenty), None);
        assert_eq!(k.chats.len(), 3);
        assert!(all.iter().all(|d| d.join(HEAD).exists()));
    }

    #[test]
    fn a_used_chat_is_the_newest_also_after_a_new_start() {
        let f = Folder::new();
        let [a, b, c] = three(&f.0);
        let mut k = Kept::open(&f.0, 1, 3000).expect("open");
        assert_eq!(k.touch(0).expect("touched"), 2);
        assert_eq!(dirs(&k), [&b, &c, &a]);
        drop(k);
        let mut k = Kept::open(&f.0, 1, 3000).expect("open");
        assert_eq!(dirs(&k), [&b, &c, &a]);
        k.forget(1).expect("deleted");
        assert_eq!(dirs(&k), [&b, &a]);
        assert!(!c.exists());
    }

    #[test]
    fn only_our_own_broken_folders_are_deleted() {
        let f = Folder::new();
        let foreign = ["notes", "0123456789abcde", "0123456789abcdef0", "0123456789abcdeg"].map(|n| f.0.join(n));
        for d in &foreign {
            fs::create_dir(d).expect("folder");
            fs::write(d.join(HEAD), "not a head").expect("file");
        }
        let file = f.0.join("00000000000000ff");
        fs::write(&file, "a file").expect("file");
        let without = f.0.join("00000000000000aa");
        fs::create_dir(&without).expect("folder");
        let broken = chat(&f.0, 0xbb, 10, &small(), 1000);
        fs::write(broken.join(HEAD), &small().write()[1..]).expect("head");
        let other = chat(&f.0, 0xcc, 10, &plain(2, &[1]), 1000);
        let k = Kept::open(&f.0, 1, 1 << 20).expect("open");
        assert!(foreign.iter().all(|d| d.join(HEAD).exists()) && file.exists());
        assert!(!without.exists() && !broken.exists());
        // of another model: it takes room, and is never offered
        assert_eq!((k.root.as_path(), dirs(&k)), (f.0.as_path(), vec![other.as_path()]));
        assert_eq!(k.best(|t| t.len()), None);
    }

    #[test]
    fn one_process_at_a_time() {
        let f = Folder::new();
        let first = Kept::open(&f.0, 1, 0).expect("open");
        assert!(Kept::open(&f.0, 1, 0).is_err());
        drop(first);
        assert!(Kept::open(&f.0, 1, 0).is_ok());
    }

    #[test]
    fn the_key_follows_the_model_files() {
        let f = Folder::new();
        let file = f.0.join("model");
        fs::write(&file, "one").expect("file");
        let first = key(&[&file], 100).expect("key");
        assert_eq!(key(&[&file], 100).expect("key"), first);
        assert_ne!(key(&[], 100).expect("key"), first);
        assert_ne!(key(&[&file], 101).expect("key"), first);
        fs::write(&file, "longer").expect("file");
        assert_ne!(key(&[&file], 100).expect("key"), first);
        assert!(key(&[&f.0.join("missing")], 100).is_err());
    }
}
