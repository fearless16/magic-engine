//! magic: a CPU + GPU inference engine in plain Rust.
//!
//!   magic                      start the server with the first model that works
//!   magic models               list models and whether the engine can run them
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

mod bench;
mod draft;
mod engine;
mod flash;
mod generate;
mod gpu;
mod json;
mod mem;
mod models;
mod probe;
mod qwen4;
mod server;
mod vk;
mod weights;

use std::io::{self, Write};

use generate::{Message, Session};
use gpu::Sampling;

const HELP: &str = "\
magic - CPU + GPU inference engine

  magic                      start the server with the first model that works
  magic models               list models and whether the engine can run them
  magic run <model> <text>   answer once in the terminal
  magic serve [model]        OpenAI-compatible server
  magic bench [model] [name] plain against guessed decoding, with a check;
                             name: only the prompts called so (free, code)
  magic check <model> <file> <prompt>
                             compare with greedy text from another engine
  magic check <model> <file.json>
                             the same with a list of token ids
  magic guess <model> <file.json>
                             how good the drafter's guesses are on that text
  magic probe                memory and compute limits of this machine

Options:
  --port <n>     server port (8111)
  --host <ip>    server address (127.0.0.1, this machine only)
  --ctx <n>      context length in tokens (4096, at most 6900)
  --temp <x>     temperature for `run` (0 = most likely token)
  --max <n>      most tokens to generate for `run` (1024)
  --no-think     ask the model to skip its thinking part

<model> is part of a file name, or a path. Models are looked up in
MAGIC_MODELS, ~/models and ./models.";

pub struct Args {
    words: Vec<String>,
    port: u16,
    host: String,
    ctx: usize,
    temp: f32,
    max: usize,
    think: bool,
}

fn bad(m: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, m)
}

fn args() -> io::Result<Args> {
    let mut a = Args { words: Vec::new(), port: 8111, host: "127.0.0.1".into(), ctx: 4096, temp: 0.0, max: 1024, think: true };
    let mut it = std::env::args().skip(1);
    while let Some(w) = it.next() {
        let mut val = || it.next().ok_or_else(|| bad(format!("{w} needs a value")));
        fn num<T: std::str::FromStr>(w: &str, v: String) -> io::Result<T> {
            v.parse().map_err(|_| bad(format!("{w}: '{v}' is not a valid number")))
        }
        match w.as_str() {
            "--port" => a.port = num(&w, val()?)?,
            "--host" => a.host = val()?,
            "--ctx" => a.ctx = num::<usize>(&w, val()?)?.max(256),
            "--temp" => a.temp = num(&w, val()?)?,
            "--max" => a.max = num(&w, val()?)?,
            "--no-think" => a.think = false,
            "-h" | "--help" => a.words = vec!["help".into()],
            o if o.starts_with("--") => return Err(bad(format!("unknown option {o}; see `magic help`"))),
            _ => a.words.push(w),
        }
    }
    Ok(a)
}

fn load(name: Option<&str>, ctx: usize) -> io::Result<(String, Session)> {
    let m = models::find(name)?;
    eprintln!("loading {} ...", m.name);
    let t = std::time::Instant::now();
    let drafter = models::drafter(&m.path);
    if let Some(d) = &drafter {
        eprintln!("using the drafter {}", d.file_name().unwrap_or_default().to_string_lossy());
    }
    let s = Session::load(&m.path, ctx, drafter.as_deref())?;
    eprintln!(
        "ready in {:.1} s on {}: {:.2} GB of GPU memory, up to {} guesses per pass, context {} tokens",
        t.elapsed().as_secs_f64(),
        s.eng.gpu_name(),
        s.eng.vram_used() as f64 / 1e9,
        s.guesses,
        s.eng.ctx()
    );
    Ok((m.name, s))
}

/// "2,2 1,4" as numbers.
fn pairs(w: &[&str]) -> Vec<(u32, u32)> {
    w.iter().filter_map(|s| s.split_once(',')).filter_map(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?))).collect()
}

fn real_main() -> io::Result<()> {
    let a = args()?;
    rayon::ThreadPoolBuilder::new().num_threads(mem::threads()).build_global().map_err(io::Error::other)?;
    let w: Vec<&str> = a.words.iter().map(String::as_str).collect();
    match w.as_slice() {
        [] | ["serve"] => server::run(load(None, a.ctx)?, &a.host, a.port),
        ["serve", m] => server::run(load(Some(m), a.ctx)?, &a.host, a.port),
        ["models"] => models::print(),
        ["probe"] => probe::run(),
        ["probe", spv, kind, splits @ ..] if weights::Kind::named(kind).is_some() => probe::kernel(spv, weights::Kind::named(kind).expect("checked"), &pairs(splits)),
        ["probe", spv, splits @ ..] => probe::kernel(spv, weights::Kind::Q4K, &pairs(splits)),
        ["bench"] => bench::run(load(None, a.ctx)?.1, ""),
        ["bench", m] | ["bench", m, "profile"] => bench::run(load(Some(m), a.ctx)?.1, ""),
        ["bench", m, only] => bench::run(load(Some(m), a.ctx)?.1, only),
        ["guess", m, file] => bench::guess(load(Some(m), a.ctx)?.1, file),
        ["check", m, file] => bench::check_ids(load(Some(m), a.ctx)?.1, file),
        ["check", m, file, text @ ..] if !text.is_empty() => bench::check(load(Some(m), a.ctx)?.1, &text.join(" "), file),
        ["run", m, text @ ..] if !text.is_empty() => {
            let (_, mut s) = load(Some(m), a.ctx)?;
            let p = s.chat(&[Message { role: "user", content: &text.join(" ") }], a.think)?;
            let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.subsec_nanos()).unwrap_or(0);
            let tok = s.tok.clone();
            let mut u = s.voice(true, a.think);
            let mut out = io::stdout();
            let st = s.generate(&p, a.max, Sampling { temperature: a.temp, seed }, |t| {
                let _ = write!(out, "{}", u.push(&tok, t));
                out.flush().is_ok()
            })?;
            println!("{}", u.finish());
            eprintln!("\n{} tokens, {:.0} tok/s, {:.2} tokens per GPU pass", st.new, st.speed(), st.per_pass());
            Ok(())
        }
        ["help"] => {
            println!("{HELP}");
            Ok(())
        }
        _ => Err(bad(format!("did not understand that\n\n{HELP}"))),
    }
}

fn main() {
    if let Err(e) = real_main() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
