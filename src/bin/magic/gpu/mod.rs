//! Everything a model needs to run on the GPU, without knowing any model:
//! `vk` talks to the driver, `mat` holds weights, `pass` says which row sees
//! what, `pipes` has the compiled kernels and `tape` records them.

/// A compiled shader by name.
macro_rules! spv {
    ($name:literal) => {
        include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/bin/magic/shaders/", $name, ".spv"))
    };
}
pub(crate) use spv;

mod find;
mod mat;
mod pass;
mod pipes;
mod tape;
mod vk;

pub use find::Finder;
pub use mat::{Loader, Mat, Tall};
pub use pass::{Pass, Slots};
pub use pipes::{ADD, Acts, FIRST, FIRST_OF_CROWD, Pipes, SECOND, SECOND_OF_CROWD, STRETCH, WIDEST_HEAD, WRITE};
pub use tape::{Answers, Far, Heads, Input, PICKS, Quant, Steps, Tape, Turn, profile};
pub use vk::{Buf, Cmd, Gpu, Pipe, Place};

#[cfg(test)]
mod tests;
