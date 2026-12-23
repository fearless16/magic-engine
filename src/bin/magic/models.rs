//! Finds GGUF files, so a model is chosen by typing part of its name.

use std::io;
use std::path::{Path, PathBuf};

use crate::engine::Engine;
use crate::loader::gguf::{GgufFileIndex, scan_gguf};
use crate::weights::parts;

pub struct Model {
    pub name: String,
    pub path: PathBuf,
    pub bytes: u64,
}

fn folders() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Some(p) = std::env::var_os("MAGIC_MODELS") {
        v.extend(std::env::split_paths(&p));
    }
    if let Some(h) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")) {
        v.push(Path::new(&h).join("models"));
    }
    v.push("models".into());
    v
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

fn all() -> Vec<Model> {
    let mut v: Vec<Model> = Vec::new();
    for d in folders() {
        let Ok(rd) = std::fs::read_dir(d) else { continue };
        for p in rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf"))) {
            if let Some(m) = entry(p)
                && !m.name.contains("mmproj")
                && !is_drafter(&m.path)
                && !v.iter().any(|o| o.name == m.name)
            {
                v.push(m);
            }
        }
    }
    v.sort_by(|a, b| a.name.cmp(&b.name));
    v
}

/// The drafter made for this model, if it lies in the same folder: a file
/// whose metadata names the same model and the same sizes.
pub fn drafter(model: &Path) -> Option<PathBuf> {
    let m = scan_gguf(model).ok()?;
    let name = m.metadata("general.name")?.as_str()?;
    let size = |i: &GgufFileIndex| i.metadata(&format!("{}.embedding_length", i.architecture()?))?.as_u64();
    let files = std::fs::read_dir(model.parent()?).ok()?;
    files.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf")) && is_drafter(p)).find(|p| {
        scan_gguf(p).is_ok_and(|d| {
            let named = d.metadata("general.name").and_then(|n| n.as_str()).is_some_and(|n| n.starts_with(name));
            named && size(&d) == size(&m) && size(&m).is_some()
        })
    })
}

/// Looks only at the first bytes of the file: the architecture comes first.
fn is_drafter(p: &Path) -> bool {
    let mut b = [0u8; 256];
    let read = std::fs::File::open(p).and_then(|mut f| std::io::Read::read(&mut f, &mut b));
    read.is_ok_and(|n| b[..n].windows(6).any(|w| w == b"dflash"))
}

fn check(m: &Model) -> Result<(), String> {
    let idx = scan_gguf(&m.path).map_err(|e| e.to_string())?;
    Engine::supports(&idx)
}

/// By path, by part of the name, or the first model the engine can run.
pub fn find(want: Option<&str>) -> io::Result<Model> {
    let gone = |m: String| io::Error::new(io::ErrorKind::NotFound, m);
    let Some(want) = want else {
        return all().into_iter().find(|m| check(m).is_ok()).ok_or_else(|| gone("no model found that this engine can run; see `magic models`".into()));
    };
    if want.to_ascii_lowercase().ends_with(".gguf") && Path::new(want).is_file() {
        return entry(want.into()).ok_or_else(|| gone(format!("cannot read {want}")));
    }
    let low = want.to_ascii_lowercase();
    let mut hits: Vec<Model> = all().into_iter().filter(|m| m.name.to_ascii_lowercase().contains(&low)).collect();
    if let Some(i) = hits.iter().position(|m| m.name.eq_ignore_ascii_case(want)) {
        return Ok(hits.swap_remove(i));
    }
    match hits.len() {
        0 => Err(gone(format!("no model matches '{want}'; see `magic models`"))),
        1 => Ok(hits.remove(0)),
        _ => Err(gone(format!("'{want}' matches several models: {}", hits.iter().map(|m| m.name.as_str()).collect::<Vec<_>>().join(", ")))),
    }
}

pub fn print() -> io::Result<()> {
    let v = all();
    if v.is_empty() {
        println!("No .gguf files in {}", folders().iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", "));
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
