//! Finds GGUF files, so a model is chosen by typing part of its name.

use std::io;
use std::path::{Path, PathBuf};

use crate::loader::gguf::{GgufFileIndex, scan_gguf};
use crate::model;
use crate::vision::Lens;
use crate::weights::{Source, parts};

pub struct Model {
    pub name: String,
    pub path: PathBuf,
    pub bytes: u64,
}

fn entry(path: PathBuf) -> Option<Model> {
    let name = path.file_stem()?.to_str()?.to_string();
    // later files of a model that comes in several are not models
    if name.rsplit_once("-of-").is_some_and(|(head, n)| n.len() == 5 && !head.ends_with("-00001")) {
        return None;
    }
    let bytes = parts(&path).iter().filter_map(|p| std::fs::metadata(p).ok()).map(|m| m.len()).sum();
    Some(Model { name, path, bytes })
}

fn all(dirs: &[PathBuf]) -> Vec<Model> {
    let mut v: Vec<Model> = Vec::new();
    for d in dirs {
        let Ok(rd) = std::fs::read_dir(d) else { continue };
        for p in rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf"))) {
            if let Some(m) = entry(p)
                && !is_kind(&m.path, DRAFTER)
                && !is_kind(&m.path, VISION)
                && !v.iter().any(|o| o.name == m.name)
            {
                v.push(m);
            }
        }
    }
    v.sort_by(|a, b| a.name.cmp(&b.name));
    v
}

/// Architectures of files that only work together with a model.
const DRAFTER: &str = "dflash";
const VISION: &str = "clip";

/// Looks only at the first bytes of the file: the architecture comes first.
fn is_kind(p: &Path, kind: &str) -> bool {
    let mut b = [0u8; 256];
    let read = std::fs::File::open(p).and_then(|mut f| std::io::Read::read(&mut f, &mut b));
    // a text in a file has its length before it
    let word = [&(kind.len() as u64).to_le_bytes(), kind.as_bytes()].concat();
    read.is_ok_and(|n| b[..n].windows(word.len()).any(|w| w == word))
}

/// A file made for this model, if it lies in the same folder: its metadata
/// names the same model, and `size` is there what the model has inside.
fn made_for(m: &GgufFileIndex, model: &Path, kind: &str, size: impl Fn(&GgufFileIndex) -> Option<u64>) -> Option<(PathBuf, GgufFileIndex)> {
    let name = m.metadata("general.name")?.as_str()?;
    let own = m.metadata(&format!("{}.embedding_length", m.architecture()?))?.as_u64()?;
    let mut files: Vec<PathBuf> = std::fs::read_dir(model.parent()?).ok()?.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf")) && is_kind(p, kind)).collect();
    files.sort();
    files.into_iter().find_map(|p| {
        let f = scan_gguf(&p).ok()?;
        let named = f.metadata("general.name").and_then(|n| n.as_str()).is_some_and(|n| n.starts_with(name));
        (named && size(&f) == Some(own)).then_some((p, f))
    })
}

/// The drafter for this model.
pub fn drafter(model: &Path) -> Option<PathBuf> {
    let size = |f: &GgufFileIndex| f.metadata(&format!("{}.embedding_length", f.architecture()?))?.as_u64();
    made_for(&scan_gguf(model).ok()?, model, DRAFTER, size).map(|f| f.0)
}

/// The encoder of pictures for this model, or why it cannot be used.
pub fn vision(model: &Path) -> Option<(PathBuf, Result<(), String>)> {
    let m = scan_gguf(model).ok()?;
    let (path, f) = made_for(&m, model, VISION, |f| f.metadata("clip.vision.projection_dim")?.as_u64())?;
    let fine = if model::sees(&m) {
        Source::open(&path, f).and_then(|s| Lens::open(&s)).map(|_| ()).map_err(|e| e.to_string())
    } else {
        Err("not supported for this kind of model yet".into())
    };
    Some((path, fine))
}

fn check(m: &Model) -> Result<(), String> {
    let idx = scan_gguf(&m.path).map_err(|e| e.to_string())?;
    model::supports(&idx)
}

fn listed(dirs: &[PathBuf]) -> String {
    dirs.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ")
}

/// By path, by part of the name, or the first model the engine can run.
pub fn find(dirs: &[PathBuf], want: Option<&str>) -> io::Result<Model> {
    let gone = |m: String| io::Error::new(io::ErrorKind::NotFound, m);
    let Some(want) = want else {
        return all(dirs).into_iter().find(|m| check(m).is_ok()).ok_or_else(|| gone(format!("no model this engine can run in {}; see `magic models`", listed(dirs))));
    };
    if want.to_ascii_lowercase().ends_with(".gguf") && Path::new(want).is_file() {
        return entry(want.into()).ok_or_else(|| gone(format!("cannot read {want}")));
    }
    let low = want.to_ascii_lowercase();
    let mut hits: Vec<Model> = all(dirs).into_iter().filter(|m| m.name.to_ascii_lowercase().contains(&low)).collect();
    if let Some(i) = hits.iter().position(|m| m.name.eq_ignore_ascii_case(want)) {
        return Ok(hits.swap_remove(i));
    }
    match hits.len() {
        0 => Err(gone(format!("no model matches '{want}' in {}; see `magic models`", listed(dirs)))),
        1 => Ok(hits.remove(0)),
        _ => Err(gone(format!("'{want}' matches several models: {}", hits.iter().map(|m| m.name.as_str()).collect::<Vec<_>>().join(", ")))),
    }
}

pub fn print(dirs: &[PathBuf]) -> io::Result<()> {
    let v = all(dirs);
    if v.is_empty() {
        println!("No .gguf files in {}", listed(dirs));
    }
    for m in v {
        let state = match check(&m) {
            Ok(()) => "ready".to_string(),
            Err(e) => format!("not yet: {e}"),
        };
        println!("{:<44} {:>6.1} GB  {state}", m.name, m.bytes as f64 / 1e9);
    }
    Ok(())
}
