//! Storage hierarchy abstraction.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageTier {
    Disk,
    Ram,
    Vram,
}
