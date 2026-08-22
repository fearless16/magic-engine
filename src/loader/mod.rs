pub mod gguf;
pub mod model_file;
pub mod model_index;
use std::path::Path;

pub fn inspect(path: &Path) -> std::io::Result<()> {
    let metadata = std::fs::metadata(path)?;

    println!("model file : {}", path.display());

    println!("file size  : {} bytes", metadata.len());

    Ok(())
}
