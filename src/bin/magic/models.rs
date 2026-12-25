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
    let number = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    let part = name.rsplit_once("-of-").filter(|p| number(p.1)).and_then(|p| p.0.rsplit_once('-')).filter(|p| number(p.1));
    if part.is_some_and(|p| p.1 != "00001") {
        return None;
    }
    let bytes = parts(&path).iter().filter_map(|p| std::fs::metadata(p).ok()).map(|m| m.len()).sum();
    Some(Model { name, path, bytes })
}

fn all(dirs: &[PathBuf]) -> Vec<Model> {
    let mut v: Vec<Model> = Vec::new();
    for d in dirs {
        for p in gguf_files(d) {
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

fn list(d: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(d).into_iter().flatten().flatten().map(|e| e.path()).collect()
}

/// The GGUF files of a folder, then those of the folders in it: a download
/// often makes a folder of its own.
fn gguf_files(d: &Path) -> Vec<PathBuf> {
    let here = list(d);
    let below: Vec<PathBuf> = here.iter().filter(|p| p.is_dir()).flat_map(|d| list(d)).collect();
    here.into_iter().chain(below).filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf"))).collect()
}

/// The folder of the model.
fn home(model: &Path) -> &Path {
    // a bare file name has the parent "", which cannot be listed
    model.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."))
}

/// A file made for this model, if there is one: its metadata
/// names the same model, and `size` is there what the model has inside.  The
/// name may go on; the shortest is the closest.
fn made_for(m: &GgufFileIndex, model: &Path, kind: &str, size: impl Fn(&GgufFileIndex) -> Option<u64>) -> Option<(PathBuf, GgufFileIndex)> {
    let name = m.metadata("general.name")?.as_str()?;
    let own = m.metadata(&format!("{}.embedding_length", m.architecture()?))?.as_u64()?;
    // next to the model, or in a folder next to it
    let mut files: Vec<PathBuf> = gguf_files(home(model)).into_iter().filter(|p| is_kind(p, kind)).collect();
    files.sort();
    let fitting = files.into_iter().filter_map(|p| {
        let f = scan_gguf(&p).ok()?;
        let more = f.metadata("general.name")?.as_str()?.strip_prefix(name)?.len();
        (size(&f) == Some(own)).then_some((more, p, f))
    });
    fitting.min_by_key(|f| f.0).map(|(_, p, f)| (p, f))
}

/// The drafter for this model: a model of its own, or a newer version of the
/// layer that guesses.  No model can use both kinds.
pub fn drafter(model: &Path) -> Option<PathBuf> {
    let size = |f: &GgufFileIndex| f.metadata(&format!("{}.embedding_length", f.architecture()?))?.as_u64();
    let m = scan_gguf(model).ok()?;
    let (path, f) = match model::own_layer(&m) {
        true => made_for(&m, model, m.architecture()?, |f| only_guesses(f).then(|| size(f))?)?,
        false => made_for(&m, model, DRAFTER, size)?,
    };
    match Source::open(&path, f) {
        Ok(_) => Some(path),
        Err(e) => {
            eprintln!("the drafter is not used: {e}");
            None
        }
    }
}

/// Whether a file holds nothing of a model but the layer that guesses.
fn only_guesses(f: &GgufFileIndex) -> bool {
    f.tensors.iter().any(|t| t.name.contains(".nextn.")) && !f.tensors.iter().any(|t| t.name.starts_with("blk.0."))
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
    if only_guesses(&idx) {
        return Err("only the layer that guesses, for the model of the same name".into());
    }
    model::supports(&idx)?;
    // again with all its files, and whether they are there up to the last byte
    let whole = Source::open(&m.path, idx).map_err(|e| e.to_string())?;
    model::supports(&whole.idx)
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
    // names have no ending, but people copy the whole name of a file
    let low = low.strip_suffix(".gguf").unwrap_or(&low);
    let mut hits: Vec<Model> = all(dirs).into_iter().filter(|m| m.name.to_ascii_lowercase().contains(low)).collect();
    if let Some(i) = hits.iter().position(|m| m.name.eq_ignore_ascii_case(low)) {
        return Ok(hits.swap_remove(i));
    }
    if hits.len() > 1 {
        hits.retain(|m| !scan_gguf(&m.path).is_ok_and(|f| only_guesses(&f)));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::gguf::{GgufValue, sample};

    /// A folder with files, for one test.
    struct Folder(PathBuf);

    impl Folder {
        fn new(test: &str) -> Folder {
            let dir = std::env::temp_dir().join(format!("magic-models-{}-{test}", std::process::id()));
            std::fs::create_dir_all(&dir).expect("a folder");
            Folder(dir)
        }

        fn put(&self, name: &str, file: &[u8]) -> PathBuf {
            let path = self.0.join(name);
            std::fs::write(&path, file).expect("a file");
            path
        }

        fn find(&self, want: Option<&str>) -> Result<String, String> {
            find(std::slice::from_ref(&self.0), want).map(|m| m.name).map_err(|e| e.to_string())
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A file of this architecture and name, for a model with 32 values per token.
    fn file(arch: &str, name: &str) -> Vec<u8> {
        let text = |s: &str| GgufValue::String(s.into());
        let size = format!("{arch}.embedding_length");
        let keys = [("general.architecture", text(arch)), ("general.name", text(name)), (&size, GgufValue::Uint32(32)), ("clip.vision.projection_dim", GgufValue::Uint32(32))];
        sample(&keys, &[("blk.0.attn_norm.weight", &[32], 0, &[1; 128])])
    }

    #[test]
    fn only_later_parts_are_left_out() {
        let d = Folder::new("parts");
        for name in ["Best-of-three", "a-00001-of-00002", "a-00002-of-00002", "b-00003-of-00012"] {
            d.put(&format!("{name}.gguf"), &file("qwen3", "x"));
        }
        let names: Vec<String> = all(std::slice::from_ref(&d.0)).into_iter().map(|m| m.name).collect();
        assert_eq!(names, ["Best-of-three", "a-00001-of-00002"]);
    }

    #[test]
    fn a_model_is_found_by_the_name_of_its_file() {
        let d = Folder::new("names");
        d.put("Qwen3-0.6B-Q8_0.gguf", &file("qwen3", "x"));
        d.put("Qwen3-0.6B-Q8_0-new.gguf", &file("qwen3", "x"));
        for want in ["qwen3-0.6b-q8_0", "Qwen3-0.6B-Q8_0.gguf", "qwen3-0.6b-q8_0.GGUF"] {
            assert_eq!(d.find(Some(want)).as_deref(), Ok("Qwen3-0.6B-Q8_0"), "{want}");
        }
        assert_eq!(d.find(Some("0-new.gguf")).as_deref(), Ok("Qwen3-0.6B-Q8_0-new"));
        assert!(d.find(Some("qwen3")).is_err_and(|e| e.contains("several")));
    }

    /// `magic` without a name has to start with a model that is there.
    #[test]
    fn half_a_download_is_not_the_first_model_that_works() {
        let d = Folder::new("first");
        let whole = file("qwen3", "x");
        d.put("a.gguf", &whole[..whole.len() - 1]);
        d.put("b-00001-of-00002.gguf", &whole);
        d.put("c.gguf", &whole);
        assert_eq!(d.find(None).as_deref(), Ok("c"));
    }

    /// Without them the model still works.
    #[test]
    fn half_a_drafter_or_encoder_is_not_used() {
        let d = Folder::new("helpers");
        let model = d.put("m.gguf", &file("qwen3", "x"));
        let flash = file("dflash", "x-assistant");
        let path = d.put("flash.gguf", &flash);
        assert_eq!(drafter(&model), Some(path));
        d.put("flash.gguf", &flash[..flash.len() - 1]);
        assert_eq!(drafter(&model), None);
        let (model, clip) = (d.put("n.gguf", &file("qwen4exp", "y")), file("clip", "y"));
        d.put("eyes.gguf", &clip[..clip.len() - 1]);
        let why = vision(&model).expect("a file").1.expect_err("half of it");
        assert!(why.contains("ends too early"), "{why}");
    }

    /// The other kind would stop the model from loading.
    #[test]
    fn a_model_gets_the_kind_of_drafter_it_can_use() {
        let d = Folder::new("kinds");
        let keys = |arch: &str| [("general.architecture", GgufValue::String(arch.into())), ("general.name", GgufValue::String("x".into()))];
        let layer = |arch: &str| {
            let [a, b] = keys(arch);
            sample(&[a, b, (&format!("{arch}.embedding_length"), GgufValue::Uint32(32))], &[("blk.9.nextn.enorm.weight", &[32], 0, &[1; 128])])
        };
        let flash = d.put("dflash-x.gguf", &file("dflash", "x"));
        for (arch, own) in [("qwen3", false), ("qwen4exp", true)] {
            let model = d.put(&format!("{arch}.gguf"), &file(arch, "x"));
            assert_eq!(drafter(&model), (!own).then(|| flash.clone()), "{arch}");
            let newer = d.put(&format!("mtp-{arch}.gguf"), &layer(arch));
            assert_eq!(drafter(&model), Some(if own { newer } else { flash.clone() }), "{arch}");
        }
    }

    #[test]
    fn the_file_of_the_same_name_comes_first() {
        let d = Folder::new("same");
        let model = d.put("m.gguf", &file("qwen3", "x"));
        d.put("a.gguf", &file("clip", "x-thinking"));
        let own = d.put("b.gguf", &file("clip", "x"));
        assert_eq!(vision(&model).map(|v| v.0), Some(own));
    }

    /// `magic chat model.gguf` in the folder of the model.
    #[test]
    fn a_bare_file_name_has_neighbours() {
        assert!(!list(home(Path::new("model.gguf"))).is_empty());
    }

    /// Downloads put the parts of a large model into a folder of its own.
    #[test]
    fn a_model_in_a_folder_of_its_own_is_found() {
        let d = Folder::new("below");
        std::fs::create_dir_all(d.0.join("big")).expect("a folder");
        for name in ["big/big-00001-of-00002.gguf", "big/big-00002-of-00002.gguf", "small.gguf"] {
            d.put(name, &file("qwen3", "x"));
        }
        assert_eq!(d.find(Some("big")).as_deref(), Ok("big-00001-of-00002"));
        assert_eq!(all(std::slice::from_ref(&d.0)).len(), 2);
    }
}
