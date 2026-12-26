//! magic: a CPU + GPU inference engine in plain Rust.
//!
//!   magic                      start the server with the first model that works
//!   magic models               list models and whether the engine can run them
//!   magic chat [model]         talk in the terminal
//!   magic run <model> <text>   answer once in the terminal
//!   magic serve [model]        OpenAI-compatible server on 127.0.0.1:8111
//!   magic bench [model]        plain against guessed decoding, with a check
//!   magic probe                memory and compute limits of this machine

#[allow(dead_code, unused_imports)]
#[path = "../../tensor/mod.rs"]
mod tensor;
mod loader {
    #[allow(dead_code, unused_imports)]
    #[path = "../../../loader/gguf.rs"]
    pub mod gguf;
}
#[allow(dead_code, unused_imports)]
#[path = "../../tokenizer.rs"]
mod tokenizer;

// From the bottom up: a module only uses those in earlier lines.  The test at
// the end of this file keeps it so.
mod rows;
mod json;
mod mem;
mod weights;
mod gpu;
mod guess;
mod image;
mod vision;
mod model;
mod decode;
mod chat;
mod voice;
mod session;
mod settings;
mod models;
mod server;
mod talk;
mod bench;
mod probe;

use std::io::{self, Write};

use session::Session;
use settings::{Line, Settings};

const HELP: &str = "\
magic - CPU + GPU inference engine

  magic                      start the server with the first model that works
  magic models               list models and whether the engine can run them
  magic chat [model]         talk in the terminal
  magic run <model> <text>   answer once in the terminal
  magic serve [model]        OpenAI-compatible server
  magic bench [model] [name] plain against guessed decoding, with a check;
                             name: only the prompts called so (free, thinking,
                             long, code, picture)
  magic bench <model> work   the speed a coding agent such as opencode sees:
                             long text, much thinking, the usual sampling
  magic bench <model> long <file>
                             reading and writing speed the further the text
                             of this file goes on
  magic check <model> <file> <prompt>
                             compare with greedy text from another engine
  magic check <model> <file.json>
                             the same with a list of token ids
  magic guess <model> <file.json>
                             how good the drafter's guesses are on that text
  magic probe                memory and compute limits of this machine

Options, also as lines `name = value` in a file magic.ini:
";

const FILES: &str = "
Without `--config <file>` it is the magic.ini in this folder, else the one in
your home folder.

An option counts more than the file. <model> is part of a file name, or a path.
Models are looked up in the folders of `models` or MAGIC_MODELS, then in
~/models and ./models.";

fn help() -> String {
    format!("{HELP}{}{FILES}", settings::help())
}

fn bad(m: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, m)
}

/// For whoever watches.  `eprintln!` would panic when the terminal is gone, and
/// the server can outlive it.
fn log(line: &str) {
    let _ = writeln!(io::stderr(), "{line}");
}

fn load(set: &Settings, name: Option<&str>) -> io::Result<(String, Session)> {
    let m = models::find(&set.folders(), name.or(set.model.as_deref()))?;
    eprintln!("loading {} ...", m.name);
    let t = std::time::Instant::now();
    let drafter = models::drafter(&m.path);
    if let Some(d) = &drafter {
        eprintln!("using the drafter {}", d.file_name().unwrap_or_default().to_string_lossy());
    }
    let mut vision = None;
    if let Some((file, fine)) = models::vision(&m.path) {
        let name = file.file_name().unwrap_or_default().to_string_lossy().into_owned();
        match fine {
            Ok(()) => {
                eprintln!("it can see pictures, with {name}");
                vision = Some(file);
            }
            Err(e) => eprintln!("it cannot see pictures, {name}: {e}"),
        }
    }
    let mut s = Session::load(&m.path, set.ctx, set.experts, drafter.as_deref(), vision.as_deref())?;
    eprintln!(
        "ready in {:.1} s on {}: {:.2} GB of GPU memory, up to {} guesses per pass, context {} tokens",
        t.elapsed().as_secs_f64(),
        s.dec.model.gpu().name,
        s.dec.model.gpu().vram_used() as f64 / 1e9,
        s.dec.guesses,
        s.dec.model.facts().ctx
    );
    s.usual.sampling.temperature = set.temp.unwrap_or(s.usual.sampling.temperature);
    s.usual.max = set.max.unwrap_or(s.usual.max);
    s.usual.effort = set.think.unwrap_or(s.usual.effort);
    s.usual.progress = set.progress;
    let files: Vec<&std::path::Path> = [Some(&*m.path), drafter.as_deref()].into_iter().flatten().collect();
    let known = match (set.notes(), model::key(&files, 0)) {
        (Some(root), Ok(key)) => s.dec.note_in(root.join(format!("{key:016x}"))),
        _ => false,
    };
    if !known {
        let t = std::time::Instant::now();
        match s.practise() {
            Ok(()) => eprintln!("answered a few questions of its own in {:.1} s to learn how to guess this model", t.elapsed().as_secs_f64()),
            // it works without, and learns from real answers
            Err(e) => eprintln!("could not learn how to guess this model yet: {e}"),
        }
    }
    if let Some(root) = set.chats() {
        // it works without, only slower after the next start
        match s.dec.keep_in(&root, &files, set.keep) {
            Ok((n, bytes)) => eprintln!("long chats are kept in {}: {n} there, {:.1} GB", root.display(), bytes as f64 / 1e9),
            Err(e) => eprintln!("chats are not kept in {}: {e}", root.display()),
        }
    }
    Ok((m.name, s))
}

fn serve(set: &Settings, name: Option<&str>) -> io::Result<()> {
    // a port that is taken, for example by another `magic`, is told before a
    // second model fills the memory
    drop(server::listen(&set.host, set.port)?);
    server::run(load(set, name)?, &set.host, set.port)
}

/// "1 2 4" as numbers.
fn numbers(w: &[&str]) -> io::Result<Vec<u32>> {
    w.iter().map(|s| s.parse().map_err(|_| bad(format!("{s} is not a number")))).collect()
}

fn real_main() -> io::Result<()> {
    let line = Line::read(std::env::args().skip(1))?;
    let w: Vec<&str> = line.words.iter().map(String::as_str).collect();
    if w == ["help"] {
        println!("{}", help());
        return Ok(());
    }
    let mut set = line.settings()?;
    if !matches!(w.as_slice(), [] | ["serve", ..]) {
        // a server may be using them, and tests should not
        set.keep = 0;
    }
    // a measurement neither depends on earlier use nor changes later use
    set.learn = !matches!(w.as_slice(), ["bench" | "guess" | "check", ..]);
    let set = set;
    rayon::ThreadPoolBuilder::new().num_threads(mem::threads()).build_global().map_err(io::Error::other)?;
    let session = |name: Option<&str>| load(&set, name).map(|(_, s)| s);
    let bench = |name: Option<&str>, only: &str| load(&set, name).and_then(|(model, s)| bench::run(s, &model, only));
    match w.as_slice() {
        [] | ["serve"] => serve(&set, None),
        ["serve", m] => serve(&set, Some(m)),
        ["chat"] => talk::chat(load(&set, None)?),
        ["chat", m] => talk::chat(load(&set, Some(m))?),
        ["run", m, text @ ..] if !text.is_empty() => {
            // short and always the same, unless asked for otherwise
            let mut set = set.clone();
            set.temp.get_or_insert(0.0);
            set.max.get_or_insert(1024);
            talk::once(load(&set, Some(m))?.1, &text.join(" "))
        }
        ["models"] => models::print(&set.folders()),
        ["probe"] => probe::run(),
        ["probe", spv, kind, parts @ ..] => probe::kernel(spv, weights::Kind::named(kind).ok_or_else(|| bad(format!("{kind} is not a weight type")))?, &numbers(parts)?),
        ["bench"] => bench(None, ""),
        ["bench", m] | ["bench", m, "profile"] => bench(Some(m), ""),
        ["bench", m, "work"] => bench::work(&mut session(Some(m))?),
        ["bench", m, "long", file] => bench::long(session(Some(m))?, file),
        ["bench", m, only] => bench(Some(m), only),
        ["guess", m, file] => bench::guess(session(Some(m))?, file),
        ["check", m, file] => bench::check_ids(session(Some(m))?, file),
        ["check", m, file, text @ ..] if !text.is_empty() => bench::check(session(Some(m))?, &text.join(" "), file),
        _ => Err(bad(format!("did not understand that\n\n{}", help()))),
    }
}

fn main() {
    if let Err(e) = real_main() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    /// The modules in the order they are declared above.
    fn layers() -> Vec<&'static str> {
        let own = include_str!("main.rs").lines().take_while(|l| !l.starts_with("#[cfg(test)]"));
        own.filter_map(|l| l.trim_start_matches("pub ").strip_prefix("mod ")?.strip_suffix(';')).collect()
    }

    fn sources(at: &Path, out: &mut Vec<std::path::PathBuf>) {
        for e in std::fs::read_dir(at).expect("folder").map(|e| e.expect("entry").path()) {
            if e.is_dir() {
                sources(&e, out);
            } else if e.extension().is_some_and(|x| x == "rs") {
                out.push(e);
            }
        }
    }

    /// Everything only knows what is below it, so any part can be changed or
    /// tested without the ones above.
    #[test]
    fn modules_only_use_the_ones_below() {
        let layers = layers();
        assert!(layers.len() > 12, "{layers:?}");
        let place = |name: &str| layers.iter().position(|l| *l == name);
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/bin/magic");
        let mut files = Vec::new();
        sources(&root, &mut files);
        let mut wrong = Vec::new();
        for f in files {
            let inside = f.strip_prefix(&root).expect("below the root");
            let first = inside.components().next().expect("a name").as_os_str().to_string_lossy();
            let Some(own) = place(first.trim_end_matches(".rs")) else { continue };
            let text = std::fs::read_to_string(&f).expect("text");
            // an import of several at once would hide from the search below
            assert!(!text.contains(concat!("crate::", "{")), "{}: one `use` per module", inside.display());
            for part in text.split("crate::").skip(1) {
                let used: String = part.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
                if place(&used).is_some_and(|at| at > own) {
                    wrong.push(format!("{} uses {used}", inside.display()));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:?}");
    }
}
