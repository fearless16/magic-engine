//! Pictures for text models: turns one into vectors that stand where token
//! vectors stand.
//!
//! `lens` knows what the vision file says and everything that is done to a
//! picture on the CPU; `steps` runs any such description on the GPU.  A new
//! kind of vision file is a `Rule` in `lens`, not a new encoder.  `album` keeps
//! track of the pictures in a text.

mod album;
mod lens;
mod steps;

pub use album::{Album, Shelf};
pub use lens::Lens;
pub use steps::Eyes;

use std::io;

use crate::image::Image;
use crate::weights::Source;

/// A picture as the encoder wants it.
pub struct Picture {
    /// The same for the same file, and for no other.
    pub key: u128,
    /// Size in tokens.
    pub rows: usize,
    pub cols: usize,
    image: Image,
}

/// What the text model reads instead of tokens, row by row.
pub struct View {
    pub key: u128,
    pub rows: usize,
    pub cols: usize,
    pub vectors: Vec<f32>,
}

impl Picture {
    /// Nothing to see, only its size.
    #[cfg(test)]
    pub fn blank(key: u128, rows: usize, cols: usize) -> std::sync::Arc<Picture> {
        std::sync::Arc::new(Picture { key, rows, cols, image: Image { w: 0, h: 0, rgb: Vec::new() } })
    }

    pub fn tokens(&self) -> usize {
        self.rows * self.cols
    }
}

impl View {
    pub fn tokens(&self) -> usize {
        self.rows * self.cols
    }
}

/// Where the encoder gets its weights.
pub trait Weights {
    /// A matrix in f16.
    fn halves(&self, name: &str, rows: usize, cols: usize) -> io::Result<Vec<u16>>;
    fn floats(&self, name: &str, n: usize) -> io::Result<Vec<f32>>;
    fn names(&self) -> Vec<String>;
}

impl Weights for Source {
    fn halves(&self, name: &str, rows: usize, cols: usize) -> io::Result<Vec<u16>> {
        Source::halves(self, name, rows, cols)
    }

    fn floats(&self, name: &str, n: usize) -> io::Result<Vec<f32>> {
        self.vector(name, n)
    }

    fn names(&self) -> Vec<String> {
        self.idx.tensors.iter().map(|t| t.name.clone()).collect()
    }
}

#[cfg(test)]
mod tests;
