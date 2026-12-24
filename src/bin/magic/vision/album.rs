//! Where the pictures of a text are, and the pictures that were opened lately.

use std::hash::{BuildHasher, RandomState};
use std::io;
use std::sync::{Arc, Mutex};

use super::{Lens, Picture, View};
use crate::image;
use crate::mem;

/// The pictures of a text, by the place of their first token.  Tokens, places
/// and keys and values in the cache count one by one; positions do not: a
/// picture is as long as its longer side.
#[derive(Clone, Default)]
pub struct Album(Vec<(usize, Arc<View>)>);

impl Album {
    /// The picture takes the tokens from place `at` on.  Pictures come in the
    /// order of the text.
    pub fn put(&mut self, at: usize, view: Arc<View>) {
        assert!(self.0.last().is_none_or(|(start, v)| start + v.tokens() <= at), "pictures in order");
        self.0.push((at, view));
    }

    /// Forgets the pictures that start after the first `n` tokens.  Returns
    /// the place of the first one that went.
    pub fn truncate(&mut self, n: usize) -> Option<usize> {
        let keep = self.0.partition_point(|(at, _)| *at < n);
        let gone = self.0.get(keep).map(|p| p.0);
        self.0.truncate(keep);
        gone
    }

    /// Bytes of what the model reads of them.
    pub fn bytes(&self) -> u64 {
        self.0.iter().map(|(_, v)| size_of_val(&v.vectors[..]) as u64).sum()
    }

    /// Place and key of every picture.
    pub fn keys(&self) -> impl Iterator<Item = (usize, u128)> {
        self.0.iter().map(|(at, v)| (*at, v.key))
    }

    /// What the model reads at `place` instead of a token.
    pub fn vector(&self, place: usize) -> Option<&[f32]> {
        let (at, v) = &self.0[self.0.partition_point(|(at, _)| *at <= place).checked_sub(1)?];
        let size = v.vectors.len() / v.tokens();
        v.vectors.get((place - at) * size..)?.get(..size)
    }

    /// Time, row and column of `place`.  Text goes on in all three at once.
    pub fn position(&self, place: usize) -> [usize; 3] {
        let mut less = 0;
        for (at, v) in &self.0[..self.0.partition_point(|(at, _)| *at <= place)] {
            let (start, i) = (at - less, place - at);
            if i < v.tokens() {
                return [start, start + i / v.cols, start + i % v.cols];
            }
            less += v.tokens() - v.rows.max(v.cols);
        }
        [place - less; 3]
    }
}

impl Picture {
    /// The memory it takes.
    fn bytes(&self) -> usize {
        size_of::<Picture>() + self.image.rgb.len()
    }
}

/// Opens pictures, and keeps the last ones as the encoder wants them: clients
/// send the whole conversation every time, pictures included.
pub struct Shelf {
    lens: Lens,
    /// Keys must be hard to forge: a wrong match shows one picture as another.
    hash: [RandomState; 2],
    kept: Mutex<Vec<Arc<Picture>>>,
    /// Bytes they may take together.
    room: usize,
    /// Held from the file to the finished picture: a small file can claim
    /// a hundred million pixels, about a gigabyte on the way.
    desk: Mutex<()>,
}

impl Shelf {
    pub fn new(lens: Lens) -> Shelf {
        Shelf { lens, hash: [RandomState::new(), RandomState::new()], kept: Mutex::default(), room: mem::pictures(), desk: Mutex::default() }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<Arc<Picture>>> {
        self.kept.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn open(&self, file: &[u8]) -> io::Result<Arc<Picture>> {
        let [a, b] = &self.hash;
        let key = (a.hash_one(file) as u128) << 64 | b.hash_one(file) as u128;
        self.find(key, |key| Ok(self.lens.picture(key, image::open(file)?)))
    }

    fn find(&self, key: u128, make: impl FnOnce(u128) -> io::Result<Picture>) -> io::Result<Arc<Picture>> {
        if let Some(p) = self.again(key) {
            return Ok(p);
        }
        let _desk = self.desk.lock().unwrap_or_else(|e| e.into_inner());
        // it may have been the one we waited for
        if let Some(p) = self.again(key) {
            return Ok(p);
        }
        let p = Arc::new(make(key)?);
        // one larger than all the room is handed out and not kept
        if p.bytes() <= self.room {
            let mut kept = self.lock();
            let mut taken: usize = kept.iter().map(|p| p.bytes()).sum();
            while taken > self.room - p.bytes() {
                taken -= kept.remove(0).bytes();
            }
            kept.push(p.clone());
        }
        Ok(p)
    }

    /// A picture that is still here; it becomes the last to go.
    fn again(&self, key: u128) -> Option<Arc<Picture>> {
        let mut kept = self.lock();
        let i = kept.iter().position(|p| p.key == key)?;
        let p = kept.remove(i);
        kept.push(p.clone());
        Some(p)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    use std::time::Duration;

    use super::*;

    fn view(key: u128, rows: usize, cols: usize) -> Arc<View> {
        Arc::new(View { key, rows, cols, vectors: (0..rows * cols * 2).map(|i| key as f32 * 100.0 + i as f32).collect() })
    }

    /// Three words, a picture of 2 x 3, two words, one of 4 x 1, words.
    fn album() -> Album {
        let mut a = Album::default();
        a.put(3, view(1, 2, 3));
        a.put(11, view(2, 4, 1));
        a
    }

    #[test]
    fn positions_are_those_of_the_paper() {
        let a = album();
        let want = [
            [0; 3], [1; 3], [2; 3],
            [3, 3, 3], [3, 3, 4], [3, 3, 5], [3, 4, 3], [3, 4, 4], [3, 4, 5],
            [6; 3], [7; 3],
            [8, 8, 8], [8, 9, 8], [8, 10, 8], [8, 11, 8],
            [12; 3], [13; 3],
        ];
        for (place, want) in want.into_iter().enumerate() {
            assert_eq!(a.position(place), want, "place {place}");
        }
        assert_eq!(Album::default().position(77), [77; 3]);
    }

    #[test]
    fn vectors_stand_in_their_place() {
        let a = album();
        for place in [0, 2, 9, 10, 15, 99] {
            assert!(a.vector(place).is_none(), "place {place}");
        }
        assert_eq!(a.vector(3), Some(&[100.0, 101.0][..]));
        assert_eq!(a.vector(8), Some(&[110.0, 111.0][..]));
        assert_eq!(a.vector(14), Some(&[206.0, 207.0][..]));
        assert!(Album::default().vector(0).is_none());
    }

    /// A server gets many files at once, and memory is not without end.
    #[test]
    fn one_picture_is_opened_at_a_time() {
        let shelf = Shelf::new(crate::vision::tests::small());
        let (busy, most, made) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
        let get = |key: u128| {
            shelf.find(key, |key| {
                most.fetch_max(busy.fetch_add(1, SeqCst) + 1, SeqCst);
                std::thread::sleep(Duration::from_millis(5));
                busy.fetch_sub(1, SeqCst);
                made.fetch_add(1, SeqCst);
                if key == 3 {
                    return Err(io::Error::other("damaged"));
                }
                Ok(Picture { key, rows: 1, cols: 1, image: image::Image { w: 0, h: 0, rgb: Vec::new() } })
            })
        };
        std::thread::scope(|s| {
            for i in 0..16 {
                let get = &get;
                s.spawn(move || assert_eq!(get(i % 4).is_ok(), i % 4 != 3));
            }
        });
        assert_eq!(most.into_inner(), 1, "at the same time");
        // three good ones are kept, the damaged one is tried again each time
        assert_eq!(made.into_inner(), 3 + 4);
        assert_eq!(shelf.lock().len(), 3);
    }

    #[test]
    fn pictures_are_kept_by_their_bytes() {
        let mut shelf = Shelf::new(crate::vision::tests::small());
        let made = AtomicUsize::new(0);
        let get = |shelf: &Shelf, key: u128, bytes: usize| {
            let make = |key| {
                made.fetch_add(1, SeqCst);
                Ok(Picture { key, rows: 1, cols: 1, image: image::Image { w: 0, h: 0, rgb: vec![0; bytes] } })
            };
            assert_eq!(shelf.find(key, make).expect("a picture").key, key);
        };
        for i in (0..40).chain(0..40) {
            get(&shelf, i, 100);
        }
        assert_eq!(made.load(SeqCst), 40);
        let one = 100 + size_of::<Picture>();
        shelf.room = 3 * one + 1;
        shelf.lock().clear();
        (0..5).for_each(|i| get(&shelf, i, 100));
        assert_eq!(shelf.lock().iter().map(|p| p.key).collect::<Vec<_>>(), [2, 3, 4]);
        // too large to keep: the others stay
        get(&shelf, 9, 4 * one);
        assert_eq!(shelf.lock().len(), 3);
    }

    #[test]
    fn a_cut_text_keeps_the_pictures_it_still_has() {
        let mut a = album();
        assert_eq!(a.truncate(12), None);
        assert_eq!(a.keys().collect::<Vec<_>>(), [(3, 1), (11, 2)]);
        assert_eq!(a.truncate(11), Some(11));
        assert_eq!(a.keys().collect::<Vec<_>>(), [(3, 1)]);
        assert_eq!(a.truncate(0), Some(3));
        assert_eq!(a.position(20), [20; 3]);
    }
}
