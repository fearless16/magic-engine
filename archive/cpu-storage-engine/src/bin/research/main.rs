//! magic-engine research harness.
//!
//! Measures the "hidden structure" questions from the magic-engine research
//! notes on a real model, entirely on CPU (rayon-parallel):
//!
//!   sanity  : load, generate text, measure reference throughput
//!   e1      : activation sparsity + union of active sets over k tokens
//!   e2      : bit-plane self-speculation acceptance (draft = MSB planes)
//!   e3      : activation product-quantization ("weights as lookup tables")
//!   e4      : is the residual at layer L a function of only the last n tokens?
//!   e5      : exact Cauchy-Schwarz cluster pruning of FFN gate neurons
//!   e6      : activation subspace map (spectrum, projection, gate sketches)
//!
//! Usage: research <model.gguf> <experiment|all>

#![allow(dead_code)]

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

mod e1_sparsity;
mod e2_bitplane;
mod e3_pq;
mod e4_ngram;
mod e5_cluster;
mod e6_subspace;
mod e7_amortize;
mod e7_server;
mod e8_engine;
mod e9_feat;
mod e10_hybrid;
mod e11_ce;
mod e12_head;
mod e21_margin;
mod m1_waterfill;
mod e22_route;
mod e23_alpha;
mod e24_draft;
mod e31_stream;
mod spin_pool;
mod model;
mod util;

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::Instant;

use model::{KvCache, Mat, Model, NoProbe, Probe, argmax, log_softmax};
use tokenizer::Gpt2BpeTokenizer;

pub const SEG_CAP: usize = 320;

pub struct Segment {
    pub name: String,
    pub tokens: Vec<usize>,
    /// First position produced by the model itself (greedy); 0 for human text.
    pub gen_start: usize,
}

pub struct Corpus {
    pub calib: Vec<Segment>,
    pub eval: Vec<Segment>,
}

/// Reference outputs for one segment.
pub struct Reference {
    pub logp: Vec<Vec<f32>>,
    pub top1: Vec<usize>,
}

pub struct Ctx {
    pub model: Model,
    pub tok: Gpt2BpeTokenizer,
    pub corpus: Corpus,
    pub refs: Vec<Reference>,
    pub root: PathBuf,
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Traces and trained drafters, in the main folder: run this program from there.
pub fn data_dir() -> PathBuf {
    Path::new("target").join("research-cache")
}

fn read_text(root: &Path, rel: &str) -> String {
    fs::read_to_string(root.join(rel)).unwrap_or_else(|_| format!("missing file {rel}"))
}

fn cap(mut v: Vec<usize>) -> Vec<usize> {
    v.truncate(SEG_CAP);
    v
}

fn generated(
    model: &Model,
    tok: &Gpt2BpeTokenizer,
    key: &str,
    prompt: &str,
) -> io::Result<(Vec<usize>, usize)> {
    let dir = data_dir();
    fs::create_dir_all(&dir)?;
    let file = dir.join(format!("gen_{key}.txt"));
    let p = tok.encode(&tokenizer::render_qwen_chat_prompt(prompt))?;
    if let Ok(s) = fs::read_to_string(&file) {
        let v: Vec<usize> = s.split_whitespace().filter_map(|t| t.parse().ok()).collect();
        if v.len() > p.len() && v[..p.len()] == p[..] {
            return Ok((v, p.len()));
        }
    }
    let stop = tok.stop_token_ids();
    let t0 = Instant::now();
    let gen_toks = model.generate(&p, SEG_CAP - p.len(), &stop);
    let dt = t0.elapsed().as_secs_f64();
    eprintln!(
        "  generated {key}: {} tokens in {:.1}s ({:.1} tok/s, f32 reference engine)",
        gen_toks.len(),
        dt,
        gen_toks.len() as f64 / dt
    );
    let plen = p.len();
    let mut all = p;
    all.extend(gen_toks);
    let s: Vec<String> = all.iter().map(|t| t.to_string()).collect();
    fs::write(&file, s.join(" "))?;
    Ok((all, plen))
}

fn build_corpus(model: &Model, tok: &Gpt2BpeTokenizer, root: &Path) -> io::Result<Corpus> {
    let seg = |name: &str, tokens: Vec<usize>| Segment { name: name.into(), tokens: cap(tokens), gen_start: 0 };
    let gseg = |name: &str, (tokens, g): (Vec<usize>, usize)| Segment { name: name.into(), tokens: cap(tokens), gen_start: g };
    let calib = vec![
        seg("calib_readme", tok.encode(&read_text(root, "README.md"))?),
        seg("calib_code", tok.encode(&read_text(root, "src/ops/softmax.rs"))?),
        gseg(
            "calib_gen",
            generated(model, tok, "calib", "Explain how a hash table works and when it is slow.")?,
        ),
    ];
    let eval = vec![
        seg("eval_hinglish", tok.encode(&read_text(root, "arch.md"))?),
        seg("eval_code", tok.encode(&read_text(root, "src/ops/rope.rs"))?),
        gseg(
            "eval_gen_science",
            generated(model, tok, "science", "Why is the sky blue? Answer in a short paragraph.")?,
        ),
        gseg(
            "eval_gen_code",
            generated(model, tok, "code", "Write a Rust function that checks whether a number is prime.")?,
        ),
    ];
    Ok(Corpus { calib, eval })
}

pub fn reference(model: &Model, seg: &Segment, probe: &mut dyn Probe) -> Reference {
    let mut cache = KvCache::new(&model.cfg);
    let logits = model.forward(&seg.tokens, &mut cache, probe);
    rows_to_ref(&logits)
}

pub fn rows_to_ref(logits: &Mat) -> Reference {
    use rayon::prelude::*;
    let logp: Vec<Vec<f32>> = (0..logits.rows).into_par_iter().map(|r| log_softmax(logits.row(r))).collect();
    let top1 = (0..logits.rows).map(|r| argmax(logits.row(r))).collect();
    Reference { logp, top1 }
}

#[derive(Default, Clone, Copy)]
pub struct Score {
    pub n: usize,
    pub top1_match: usize,
    pub kl_sum: f64,
}

impl Score {
    pub fn add(&mut self, o: Score) {
        self.n += o.n;
        self.top1_match += o.top1_match;
        self.kl_sum += o.kl_sum;
    }
    pub fn top1(&self) -> f64 {
        self.top1_match as f64 / self.n.max(1) as f64
    }
    pub fn kl(&self) -> f64 {
        self.kl_sum / self.n.max(1) as f64
    }
}

pub fn compare(r: &Reference, test: &Reference) -> Score {
    let mut s = Score::default();
    for i in 0..r.top1.len() {
        s.n += 1;
        if r.top1[i] == test.top1[i] {
            s.top1_match += 1;
        }
        let kl: f64 = r.logp[i]
            .iter()
            .zip(&test.logp[i])
            .map(|(a, b)| (*a as f64).exp() * (*a as f64 - *b as f64))
            .sum();
        s.kl_sum += kl.max(0.0);
    }
    s
}

/// Run every eval segment through `model` with a probe built by `mk` and
/// score it against the reference.
pub fn eval_with<P: Probe>(ctx: &Ctx, model: &Model, mut mk: impl FnMut() -> P) -> Score {
    let mut total = Score::default();
    for (seg, r) in ctx.corpus.eval.iter().zip(&ctx.refs) {
        let mut p = mk();
        let t = reference(model, seg, &mut p);
        total.add(compare(r, &t));
    }
    total
}

fn sanity(ctx: &Ctx) -> io::Result<()> {
    let m = &ctx.model;
    let c = &m.cfg;
    println!("## sanity");
    println!(
        "config: layers={} d={} heads={}/{} head_dim={} ffn={} vocab={}",
        c.n_layer, c.d, c.n_head, c.n_kv, c.head_dim, c.ffn, c.vocab
    );
    println!("Q8_0 weight bytes: {:.1} MB", m.total_q8_bytes() as f64 / 1e6);
    for seg in &ctx.corpus.eval {
        if seg.name.starts_with("eval_gen") {
            println!("--- {} ({} tokens)", seg.name, seg.tokens.len());
            println!("{}", ctx.tok.decode(&seg.tokens)?);
        }
    }
    let seg = &ctx.corpus.eval[0];
    let t0 = Instant::now();
    let _ = reference(m, seg, &mut NoProbe);
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "prefill {} tokens: {:.2}s ({:.0} tok/s)",
        seg.tokens.len(),
        dt,
        seg.tokens.len() as f64 / dt
    );
    // Self-consistency: next-token accuracy of the reference on human text.
    for (seg, r) in ctx.corpus.eval.iter().zip(&ctx.refs) {
        let n = seg.tokens.len() - 1;
        let hit = (0..n).filter(|&i| r.top1[i] == seg.tokens[i + 1]).count();
        let nll: f64 = (0..n).map(|i| -(r.logp[i][seg.tokens[i + 1]] as f64)).sum::<f64>() / n as f64;
        println!(
            "{:<18} tokens={:>4} next-token top1={:.3} ppl={:.2}",
            seg.name,
            seg.tokens.len(),
            hit as f64 / n as f64,
            nll.exp()
        );
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: research <model.gguf> <sanity|e1..e7|all>");
        eprintln!("       research e7gen <host:port> <out prefix>      (corpus from a llama-server)");
        eprintln!("       research e7distill <host:port> <out.txt> [n] [set] (self-distillation corpus from a llama-server)");
        eprintln!("       research e7file <corpus.txt> [ood.txt]       (E7 on a corpus file, no model)");
        eprintln!("       research e8 <model.gguf> [corpus.txt] [K,K,..]     (real CPU tree decode, wall-clock)");
        eprintln!("       research e9 <model.gguf> [corpus.txt]              (ridge next-hidden drafter vs bucket)");
        eprintln!("       research e11 <model.gguf> [corpus.txt]             (CE-trained drafter map)");
        std::process::exit(2);
    }
    let root = repo_root();
    match args[1].as_str() {
        "e31" => return e31_stream::run(&args[2..]),
        "e22route" => return e22_route::run(&args[2], &args[3], &args[4..]),
        "e23" => return e23_alpha::capture(&args[2], &args[3], &args[4], &args[5]),
        "e23a" => return e23_alpha::analyze(&args[2]),
        "e24" => return e24_draft::run(&args[2], &args[3]),
        "e21srv" => return e21_margin::server(&args[2], args.get(3).map_or("model", |s| s.as_str()), args.get(4).and_then(|s| s.parse().ok()).unwrap_or(16), args.get(5).and_then(|s| s.parse().ok()).unwrap_or(192), args.get(6).and_then(|s| s.parse().ok()).unwrap_or(4)),
        "e21ref" => return e21_margin::dump_ref(&args[2], &args[3], args.get(4).and_then(|s| s.parse().ok()).unwrap_or(16), args.get(5).and_then(|s| s.parse().ok()).unwrap_or(192), args.get(6).and_then(|s| s.parse().ok()).unwrap_or(8), args.get(7).and_then(|s| s.parse().ok()).unwrap_or(4)),
        "e21cmp" => return e21_margin::compare(&args[2], &args[3], args.get(4).map_or("cheap", |s| s.as_str()), args.get(5).and_then(|s| s.parse().ok()).unwrap_or(16), args.get(6).and_then(|s| s.parse().ok()).unwrap_or(4)),
        "e12" => return e12_head::run(Path::new(&args[2]), Path::new(args.get(3).map_or("target/research-cache/e11_trace_train_06b.bin", |s| s.as_str())), Path::new(args.get(4).map_or("target/research-cache/e11_trace_test_06b.bin", |s| s.as_str()))),
        "e11" => return e11_ce::run(Path::new(&args[2]), Path::new(args.get(3).map_or("target/research-cache/e7_06b_corpus.txt", |s| s.as_str()))),
        "e9" => return e9_feat::run(Path::new(&args[2]), Path::new(args.get(3).map_or("target/research-cache/e7_06b_corpus.txt", |s| s.as_str()))),
        "e8" => return e8_engine::run(Path::new(&args[2]), Path::new(args.get(3).map_or("target/research-cache/e7_06b_corpus.txt", |s| s.as_str())), &args.get(4).map_or("0,1,3,7,11,15".to_string(), |s| s.clone()).split(',').filter_map(|s| s.parse().ok()).collect::<Vec<usize>>()),
        "e7prompts" => { let ps = e7_server::distill_prompts(args[2].parse().unwrap()); std::fs::write(&args[3], ps.join("\n").replace("\r", " ") + "\n")?; println!("{} prompts", ps.len()); return Ok(()); }
        "e7distill" => return e7_server::distill(&args[2], Path::new(&args[3]), args.get(4).and_then(|s| s.parse().ok()).unwrap_or(usize::MAX), args.get(5).and_then(|s| s.parse().ok()).unwrap_or(0)),
        "e7gen" => return e7_server::generate(&args[2], &data_dir().join(args.get(3).map_or("e7_27b", |s| s.as_str()))),
        "e7file" => return e7_amortize::run_files(Path::new(&args[2]), args.get(3).map(Path::new), args.get(4).map_or("27B dense Q6_K (this model)", |s| s.as_str()), args.get(5).and_then(|s| s.parse().ok()).unwrap_or(22.9)),
        _ => {}
    }
    let path = PathBuf::from(&args[1]);
    let exp = args[2].as_str();

    let t0 = Instant::now();
    let (model, idx) = Model::load(&path)?;
    let tok = Gpt2BpeTokenizer::from_gguf(&idx)?;
    eprintln!("loaded {} in {:.1}s (threads={})", path.display(), t0.elapsed().as_secs_f64(), rayon::current_num_threads());
    let corpus = build_corpus(&model, &tok, &root)?;
    let t0 = Instant::now();
    let refs: Vec<Reference> = corpus.eval.iter().map(|s| reference(&model, s, &mut NoProbe)).collect();
    eprintln!("reference passes in {:.1}s", t0.elapsed().as_secs_f64());
    let ctx = Ctx { model, tok, corpus, refs, root };

    let run = |name: &str| -> io::Result<()> {
        let t0 = Instant::now();
        match name {
            "sanity" => sanity(&ctx)?,
            "e1" => e1_sparsity::run(&ctx),
            "e2" => e2_bitplane::run(&ctx),
            "e3" => e3_pq::run(&ctx),
            "e4" => e4_ngram::run(&ctx),
            "e5" => e5_cluster::run(&ctx),
            "e6" => e6_subspace::run(&ctx),
            "e7" => e7_amortize::run(&ctx),
            "e21" => e21_margin::run(&ctx),
            "m1" => m1_waterfill::run(&ctx),
            other => {
                eprintln!("unknown experiment {other}");
                std::process::exit(2);
            }
        }
        eprintln!("[{name} done in {:.1}s]", t0.elapsed().as_secs_f64());
        println!();
        Ok(())
    };
    if exp == "all" {
        for e in ["sanity", "e1", "e2", "e3", "e4", "e5", "e6", "e7"] {
            run(e)?;
        }
    } else {
        for e in exp.split(',') {
            run(e)?;
        }
    }
    Ok(())
}
