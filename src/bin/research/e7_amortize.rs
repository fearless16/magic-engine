//! E7: tokens per weight pass -- the other factor of the master equation.
//!
//!   tok/s = E * BW / B
//!
//! E1..E6 attacked B (bytes read per weight pass) through activation structure
//! and found nothing on a dense model.  This attacks E: how many tokens one
//! read of the weights can certify.  The CPU has ~40x more arithmetic than
//! bandwidth, so verifying a tree of K candidate tokens in the same pass is
//! (almost) free for K up to ~16-32; the only question is how often the
//! candidates are right.
//!
//! The drafter reads zero weight bytes.  It is a hash-bucket memory of the
//! model's own behaviour: key = hash(last n tokens), value = what the model
//! emitted next, built offline from text the model generated itself (compute
//! spent once, offline) plus the current context.  Under greedy decoding a
//! pass accepts the longest tree path matching the model's own argmax chain,
//! plus one bonus token, so acceptance is measured exactly against greedy
//! text without running the model in the loop.
//!
//! Reported:
//!   A. bucket determinism: for each n, how often hash(last n) exists in the
//!      memory and how often its top token is the model's next token.
//!   B. E(K) = tokens per weight pass for drafters ctx-only / self-only / both.
//!   C. scaling: E vs size of the self-generated memory (does it keep rising?).
//!   D. what E means in tok/s for the models on disk.

use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::io;
use std::time::Instant;

use rayon::prelude::*;

use crate::model::{KvCache, NoProbe, argmax};
use crate::{Ctx, tokenizer};

pub const NMAX: usize = 12;
const MAX_NEW: usize = 256;
const BATCH: usize = 64;
const KS: [usize; 9] = [0, 1, 2, 4, 8, 16, 32, 64, 128];
const TOP_KEEP: usize = 8;
/// Weight of a count seen in the current context vs the offline memory.
const CTX_W: u32 = 4;

const TOPICS: [&str; 50] = [
    "black holes", "photosynthesis", "the stock market", "machine learning", "the Roman Empire",
    "climate change", "the human heart", "volcanoes", "cryptocurrency", "the French Revolution",
    "electric cars", "coral reefs", "quantum computing", "the printing press", "sleep",
    "honeybees", "the internet", "plate tectonics", "solar panels", "the Mughal Empire",
    "chess", "coffee", "antibiotics", "the moon landing", "rainforests",
    "nuclear power", "democracy", "the immune system", "DNA", "cloud computing",
    "earthquakes", "the Silk Road", "meditation", "airplanes", "recycling",
    "the Renaissance", "smartphones", "dinosaurs", "cricket", "monsoons",
    "linked lists", "compilers", "public speaking", "startups", "the water cycle",
    "operating systems", "bread baking", "the Olympics", "glaciers", "neural networks",
];

const TEMPLATES: [&str; 12] = [
    "Explain {} to a beginner.",
    "Write a short story that involves {}.",
    "List five common misconceptions about {} and correct each one.",
    "Write a Python script related to {}, with comments.",
    "Give a step-by-step guide to getting started with {}.",
    "Write a formal email to a colleague about {}.",
    "Compare {} with a closely related topic.",
    "Mujhe Hinglish me {} ke baare me samjhao.",
    "Write a short poem about {}.",
    "What are the pros and cons of {}?",
    "Summarize the history of {} in a few paragraphs.",
    "Write five quiz questions with answers about {}.",
];

pub struct Seq {
    pub toks: Vec<usize>,
    pub gen_start: usize,
}

/// Corpus file format: one sequence per line, "gen_start tok tok ...".
pub fn parse_seqs(s: &str) -> Vec<Seq> {
    s.lines()
        .filter_map(|l| {
            let mut it = l.split_whitespace().filter_map(|t| t.parse::<usize>().ok());
            let g = it.next()?;
            let toks: Vec<usize> = it.collect();
            (toks.len() > g).then_some(Seq { gen_start: g, toks })
        })
        .collect()
}

pub fn format_seq(s: &Seq) -> String {
    let mut v = vec![s.gen_start.to_string()];
    v.extend(s.toks.iter().map(|t| t.to_string()));
    v.join(" ")
}

// ---------------------------------------------------------------------------
// Self-generated corpus (batched greedy decode: one weight read, many rows)
// ---------------------------------------------------------------------------

pub fn prompts() -> Vec<String> {
    let mut v = Vec::new();
    for t in TOPICS {
        for tpl in TEMPLATES {
            v.push(tpl.replace("{}", t));
        }
    }
    v
}

fn self_corpus(ctx: &Ctx) -> io::Result<Vec<Seq>> {
    let file = ctx.root.join("target").join("research-cache").join("e7_self_corpus.txt");
    let ps = prompts();
    let limit: usize = std::env::var("E7_PROMPTS").ok().and_then(|s| s.parse().ok()).unwrap_or(ps.len());
    if let Ok(s) = fs::read_to_string(&file) {
        let seqs = parse_seqs(&s);
        if seqs.len() >= limit.min(ps.len()) {
            eprintln!("  self corpus: {} seqs from cache", seqs.len());
            return Ok(seqs);
        }
    }
    let m = &ctx.model;
    let stop = ctx.tok.stop_token_ids();
    let encoded: Vec<Vec<usize>> = ps[..limit]
        .iter()
        .map(|p| ctx.tok.encode(&tokenizer::render_qwen_chat_prompt(p)))
        .collect::<io::Result<_>>()?;

    let t0 = Instant::now();
    let mut done: Vec<Option<Seq>> = (0..limit).map(|_| None).collect();
    // Active slots: (prompt id, tokens so far, next token, cache).
    let mut ids: Vec<usize> = Vec::new();
    let mut toks: Vec<Vec<usize>> = Vec::new();
    let mut next: Vec<usize> = Vec::new();
    let mut caches: Vec<KvCache> = Vec::new();
    let mut queue = 0usize;
    let mut steps = 0usize;
    let mut rows = 0usize;
    loop {
        while ids.len() < BATCH && queue < limit {
            let p = &encoded[queue];
            let mut c = KvCache::new(&m.cfg);
            let lg = m.forward(p, &mut c, &mut NoProbe);
            ids.push(queue);
            toks.push(p.clone());
            next.push(argmax(lg.row(lg.rows - 1)));
            caches.push(c);
            queue += 1;
        }
        if ids.is_empty() {
            break;
        }
        // Commit `next`, retire finished slots, then step the rest together.
        let mut i = 0;
        while i < ids.len() {
            toks[i].push(next[i]);
            let produced = toks[i].len() - encoded[ids[i]].len();
            if stop.contains(&next[i]) || produced >= MAX_NEW {
                let id = ids.swap_remove(i);
                let t = toks.swap_remove(i);
                next.swap_remove(i);
                caches.swap_remove(i);
                done[id] = Some(Seq { gen_start: encoded[id].len(), toks: t });
            } else {
                i += 1;
            }
        }
        if ids.is_empty() {
            continue;
        }
        let lg = m.decode_multi(&next, &mut caches);
        next = (0..ids.len()).into_par_iter().map(|r| argmax(lg.row(r))).collect();
        steps += 1;
        rows += ids.len();
        if steps % 64 == 0 {
            let fin = done.iter().filter(|d| d.is_some()).count();
            eprintln!(
                "  gen step {steps}: {fin}/{limit} done, {:.0} tok/s aggregate ({:.1} rows/step)",
                rows as f64 / t0.elapsed().as_secs_f64(),
                rows as f64 / steps as f64
            );
        }
    }
    let seqs: Vec<Seq> = done.into_iter().map(|d| d.unwrap()).collect();
    let n: usize = seqs.iter().map(|s| s.toks.len() - s.gen_start).sum();
    eprintln!(
        "  self corpus: {} seqs, {n} generated tokens in {:.1}s ({:.0} tok/s with batched decode)",
        seqs.len(),
        t0.elapsed().as_secs_f64(),
        n as f64 / t0.elapsed().as_secs_f64()
    );
    let body: Vec<String> = seqs.iter().map(format_seq).collect();
    fs::write(&file, body.join("\n"))?;
    Ok(seqs)
}

// ---------------------------------------------------------------------------
// Hash-bucket memory
// ---------------------------------------------------------------------------

#[inline]
fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

/// Keys of the last 1..=NMAX tokens before `end` (index n-1 = last n tokens).
fn keys(h: &[usize], end: usize, out: &mut [u64; NMAX]) -> usize {
    let mut k = 0x9e3779b97f4a7c15_u64;
    let lim = end.min(NMAX);
    for n in 1..=lim {
        k = mix(k ^ (h[end - n] as u64).wrapping_add(n as u64 * 0x632be59bd9b4e019));
        out[n - 1] = k;
    }
    lim
}

type Bucket = Vec<(u32, u32)>;

pub struct Memory {
    lv: Vec<HashMap<u64, Bucket>>,
}

impl Memory {
    pub fn empty() -> Self {
        Memory { lv: (0..NMAX).map(|_| HashMap::new()).collect() }
    }

    /// Offline memory over what the model generated (positions >= gen_start).
    pub fn build(seqs: &[&Seq]) -> Self {
        let lv = (0..NMAX)
            .into_par_iter()
            .map(|ni| {
                let mut m: HashMap<u64, Bucket> = HashMap::new();
                let mut kk = [0u64; NMAX];
                for s in seqs {
                    for t in s.gen_start.max(1)..s.toks.len() {
                        if keys(&s.toks, t, &mut kk) > ni {
                            add(m.entry(kk[ni]).or_default(), s.toks[t] as u32, 1);
                        }
                    }
                }
                for b in m.values_mut() {
                    b.sort_unstable_by(|a, b| b.1.cmp(&a.1));
                    b.truncate(TOP_KEEP);
                }
                m
            })
            .collect();
        Memory { lv }
    }

    pub fn insert(&mut self, h: &[usize], t: usize) {
        let mut kk = [0u64; NMAX];
        let lim = keys(h, t, &mut kk);
        for ni in 0..lim {
            add(self.lv[ni].entry(kk[ni]).or_default(), h[t] as u32, 1);
        }
    }

    pub fn bytes(&self) -> usize {
        self.lv.iter().map(|m| m.len() * 16 + m.values().map(|b| b.len() * 8).sum::<usize>()).sum()
    }
}

fn add(b: &mut Bucket, tok: u32, c: u32) {
    if let Some(e) = b.iter_mut().find(|e| e.0 == tok) {
        e.1 += c;
    } else {
        b.push((tok, c));
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum Src {
    Ctx,
    SelfMem,
    Both,
}

impl Src {
    fn name(self) -> &'static str {
        match self {
            Src::Ctx => "ctx-only",
            Src::SelfMem => "self-mem",
            Src::Both => "both",
        }
    }
}

/// Next-token distribution from the deepest bucket that exists.
pub fn draft(h: &[usize], mem: &Memory, ctx: &Memory, src: Src) -> Vec<(usize, f32)> {
    let mut kk = [0u64; NMAX];
    let lim = keys(h, h.len(), &mut kk);
    for ni in (0..lim).rev() {
        let mut b: Bucket = Vec::new();
        if src != Src::Ctx {
            if let Some(x) = mem.lv[ni].get(&kk[ni]) {
                b.extend_from_slice(x);
            }
        }
        if src != Src::SelfMem {
            if let Some(x) = ctx.lv[ni].get(&kk[ni]) {
                for &(t, c) in x {
                    add(&mut b, t, c * CTX_W);
                }
            }
        }
        if b.is_empty() {
            continue;
        }
        let tot: u32 = b.iter().map(|e| e.1).sum();
        let den = tot as f32 + 1.0;
        b.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        return b.iter().map(|&(t, c)| (t as usize, c as f32 / den)).collect();
    }
    Vec::new()
}

#[derive(PartialEq, PartialOrd)]
struct Cand(f32, usize, usize); // (path prob, parent node, token)
impl Eq for Cand {}
impl Ord for Cand {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.partial_cmp(o).unwrap_or(std::cmp::Ordering::Equal)
    }
}

/// Best-first token tree of `k` nodes; returns how deep it matches `truth`.
fn tree_accept(h: &mut Vec<usize>, truth: &[usize], k: usize, mem: &Memory, ctx: &Memory, src: Src) -> usize {
    if k == 0 || truth.is_empty() {
        return 0;
    }
    const ROOT: usize = usize::MAX;
    let nodes = build_tree(h, k, mem, ctx, src);
    // walk the truth
    let mut cur = ROOT;
    let mut d = 0;
    while d < truth.len() {
        match nodes.iter().position(|&(par, t)| par == cur && t == truth[d]) {
            Some(i) => {
                cur = i;
                d += 1;
            }
            None => break,
        }
    }
    d
}

/// Best-first token tree of up to `k` nodes after history `h`:
/// (parent node or usize::MAX for a child of the root, token).  Parents
/// always precede their children.
pub fn build_tree(h: &mut Vec<usize>, k: usize, mem: &Memory, ctx: &Memory, src: Src) -> Vec<(usize, usize)> {
    const ROOT: usize = usize::MAX;
    let base = h.len();
    let mut nodes: Vec<(usize, usize)> = Vec::with_capacity(k); // (parent, token)
    let mut heap = BinaryHeap::new();
    for (t, p) in draft(h, mem, ctx, src) {
        heap.push(Cand(p, ROOT, t));
    }
    while nodes.len() < k {
        let Some(Cand(p, par, tok)) = heap.pop() else { break };
        nodes.push((par, tok));
        let me = nodes.len() - 1;
        // history + path to this node
        let mut path = vec![tok];
        let mut cur = par;
        while cur != ROOT {
            path.push(nodes[cur].1);
            cur = nodes[cur].0;
        }
        h.truncate(base);
        h.extend(path.iter().rev());
        for (t, q) in draft(h, mem, ctx, src) {
            heap.push(Cand(p * q, me, t));
        }
    }
    h.truncate(base);
    nodes
}

/// Simulate greedy decoding of `s` with tree budget k: (generated tokens, passes).
fn simulate(s: &Seq, k: usize, mem: &Memory, src: Src) -> (usize, usize) {
    let mut ctx = Memory::empty();
    let mut added = 1;
    let mut pos = s.gen_start;
    let mut passes = 0;
    let mut h: Vec<usize> = Vec::new();
    while pos < s.toks.len() {
        if src != Src::SelfMem {
            while added < pos {
                ctx.insert(&s.toks, added);
                added += 1;
            }
        }
        h.clear();
        h.extend_from_slice(&s.toks[..pos]);
        // tree depth d drafts position pos+d; the pass also yields one bonus token
        let truth = &s.toks[pos..s.toks.len().min(pos + k)];
        let acc = tree_accept(&mut h, truth, k, mem, &ctx, src);
        pos += (acc + 1).min(s.toks.len() - pos);
        passes += 1;
    }
    (s.toks.len() - s.gen_start, passes)
}

fn e_of(seqs: &[&Seq], k: usize, mem: &Memory, src: Src) -> f64 {
    let (t, p) = seqs
        .par_iter()
        .map(|s| simulate(s, k, mem, src))
        .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    t as f64 / p.max(1) as f64
}

// ---------------------------------------------------------------------------

pub fn run(ctx: &Ctx) {
    let all = match self_corpus(ctx) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("e7: self corpus failed: {e}");
            return;
        }
    };
    // Batched decode must reproduce the single-stream greedy chain.
    {
        let s = &all[0];
        let n = 48.min(s.toks.len() - s.gen_start);
        let single = ctx.model.generate(&s.toks[..s.gen_start], n, &[]);
        let same = single.iter().zip(&s.toks[s.gen_start..]).take_while(|(a, b)| a == b).count();
        println!("  decode_multi check: first {same}/{n} greedy tokens identical to single-stream decode");
    }
    // Out-of-distribution: the single-stream greedy generations of other prompts.
    let dir = ctx.root.join("target").join("research-cache");
    let ood_owned: Vec<Seq> = fs::read_dir(&dir)
        .map(|rd| {
            let mut v: Vec<_> = rd.filter_map(|e| e.ok()).map(|e| e.path()).collect();
            v.sort();
            v.into_iter()
                .filter(|p| p.file_name().and_then(|f| f.to_str()).is_some_and(|f| f.starts_with("gen_")))
                .filter_map(|p| {
                    let toks: Vec<usize> = fs::read_to_string(&p)
                        .ok()?
                        .split_whitespace()
                        .filter_map(|t| t.parse().ok())
                        .collect();
                    // generation starts after "<|im_start|>assistant\n" = 151644 77091 198
                    let g = toks.windows(3).position(|w| w == [151644, 77091, 198])? + 3;
                    Some(Seq { toks, gen_start: g })
                })
                .collect()
        })
        .unwrap_or_default();
    analyze(&all, &ood_owned, &[("Qwen3-0.6B Q8_0", 0.64)]);
}

/// Model-free path: corpora produced by any engine for any model (e.g. 27B
/// greedy text generated offline), so E is measured on the real target.
pub fn run_files(corpus: &std::path::Path, ood: Option<&std::path::Path>, label: &str, gb: f64) -> io::Result<()> {
    let all = parse_seqs(&fs::read_to_string(corpus)?);
    let ood_owned = match ood {
        Some(p) => parse_seqs(&fs::read_to_string(p)?),
        None => Vec::new(),
    };
    eprintln!("  corpus {}: {} seqs; ood: {} seqs", corpus.display(), all.len(), ood_owned.len());
    analyze(&all, &ood_owned, &[(label, gb)]);
    Ok(())
}

fn analyze(all: &[Seq], ood_owned: &[Seq], own: &[(&str, f64)]) {
    // Held-out prompts: every 10th.  The memory never sees them.
    let train: Vec<&Seq> = all.iter().enumerate().filter(|(i, _)| i % 10 != 0).map(|(_, s)| s).collect();
    let held: Vec<&Seq> = all.iter().enumerate().filter(|(i, _)| i % 10 == 0).map(|(_, s)| s).collect();
    let ood: Vec<&Seq> = ood_owned.iter().collect();
    let ntok = |v: &[&Seq]| v.iter().map(|s| s.toks.len() - s.gen_start).sum::<usize>();
    println!(
        "E7 tokens per weight pass | memory from {} seqs ({} generated tokens); eval held-out {} seqs ({} tok), ood {} seqs ({} tok)",
        train.len(),
        ntok(&train),
        held.len(),
        ntok(&held),
        ood.len(),
        ntok(&ood)
    );

    let t0 = Instant::now();
    let mem = Memory::build(&train);
    println!("  memory: {:.1} MB, built in {:.1}s", mem.bytes() as f64 / 1e6, t0.elapsed().as_secs_f64());

    // ---- A. bucket determinism ----
    println!("\nA. is the model's next token a lookup of its last n tokens?  (self memory, held-out)");
    println!("   {:>3} {:>9} {:>11} {:>13}", "n", "bucket hit", "top==next", "covered&right");
    let stats: Vec<(usize, usize, usize)> = (0..NMAX)
        .into_par_iter()
        .map(|ni| {
            let (mut pos, mut hit, mut right) = (0, 0, 0);
            let mut kk = [0u64; NMAX];
            for s in &held {
                for t in s.gen_start..s.toks.len() {
                    if keys(&s.toks, t, &mut kk) <= ni {
                        continue;
                    }
                    pos += 1;
                    if let Some(b) = mem.lv[ni].get(&kk[ni]) {
                        hit += 1;
                        if b[0].0 as usize == s.toks[t] {
                            right += 1;
                        }
                    }
                }
            }
            (pos, hit, right)
        })
        .collect();
    for (ni, (p, h, r)) in stats.iter().enumerate() {
        println!(
            "   {:>3} {:>9.3} {:>11.3} {:>13.3}",
            ni + 1,
            *h as f64 / *p as f64,
            *r as f64 / (*h).max(1) as f64,
            *r as f64 / *p as f64
        );
    }

    // ---- B. E(K) ----
    for (name, set) in [("held-out", &held), ("ood", &ood)] {
        println!("\nB. tokens per weight pass E(K), eval = {name}  (K = tree nodes verified per pass; K=0 is plain decode)");
        print!("   {:>9}", "drafter");
        for k in KS {
            print!(" {:>6}", format!("K={k}"));
        }
        println!();
        for src in [Src::Ctx, Src::SelfMem, Src::Both] {
            let es: Vec<f64> = KS.iter().map(|&k| e_of(set, k, &mem, src)).collect();
            print!("   {:>9}", src.name());
            for e in es {
                print!(" {:>6.2}", e);
            }
            println!();
        }
    }

    // ---- C. scaling with memory size ----
    println!("\nC. E vs size of the self-generated memory (drafter = both, eval = held-out)");
    println!("   {:>8} {:>10} {:>9} {:>7} {:>7} {:>7}", "seqs", "gen tok", "mem MB", "K=8", "K=16", "K=64");
    let mut fracs = vec![];
    let mut n = train.len();
    while n >= 16 {
        fracs.push(n);
        n /= 2;
    }
    fracs.reverse();
    let mut pts = Vec::new();
    for n in fracs {
        // spread the subset across topics/templates
        let step = train.len() as f64 / n as f64;
        let sub: Vec<&Seq> = (0..n).map(|i| train[(i as f64 * step) as usize]).collect();
        let m = Memory::build(&sub);
        let e8 = e_of(&held, 8, &m, Src::Both);
        let e16 = e_of(&held, 16, &m, Src::Both);
        let e64 = e_of(&held, 64, &m, Src::Both);
        let gt = ntok(&sub);
        println!("   {:>8} {:>10} {:>9.1} {:>7.2} {:>7.2} {:>7.2}", n, gt, m.bytes() as f64 / 1e6, e8, e16, e64);
        pts.push((gt as f64, e16));
    }
    if pts.len() >= 3 {
        // slope of E(K=16) per doubling of memory, over the last three points
        let l = pts.len();
        let slope = (pts[l - 1].1 - pts[l - 3].1) / (pts[l - 1].0 / pts[l - 3].0).log2();
        println!("   E(K=16) gain per doubling of memory (last points): {:+.3}", slope);
    }

    // ---- D. what it means ----
    let bw = 60.0;
    println!("\nD. tok/s = E * {bw} GB/s / weight bytes (decode is bandwidth-bound; K-node verify rides on spare compute)");
    let e16 = e_of(&held, 16, &mem, Src::Both);
    let e64 = e_of(&held, 64, &mem, Src::Both);
    println!("   {:>34} {:>8} {:>8} {:>10} {:>10} {:>12}", "model", "GB", "E=1", "E(K=16)", "E(K=64)", "E for 50/s");
    let rows: Vec<(&str, f64)> = own
        .iter()
        .copied()
        .chain([
            ("27B dense Q4 (~4.8 bpw)", 16.2),
            ("27B dense 2.5 bpw (codec target)", 8.4),
            ("27B dense 1.6 bpw (codec target)", 5.4),
        ])
        .collect();
    for (name, gb) in rows {
        println!(
            "   {:>34} {:>8.1} {:>8.1} {:>10.1} {:>10.1} {:>12.1}",
            name,
            gb,
            bw / gb,
            e16 * bw / gb,
            e64 * bw / gb,
            50.0 * gb / bw
        );
    }

    // ---- E. real speedup with the measured cost of a K-row pass ----
    // Pass time t(K) for Qwen3-0.6B Q8_0 on this CPU (Ryzen 9700X, 8 threads,
    // llama.cpp CPU kernels, llama-bench ppK): K rows cost K / (ppK t/s).
    // Speedup = E(K) * t(1) / t(K+1)  (the tree's K nodes plus its root row).
    const T_MS: [(usize, f64); 7] =
        [(1, 11.20), (2, 11.68), (4, 11.72), (8, 13.33), (16, 28.14), (32, 48.45), (64, 81.24)];
    let t_of = |rows: usize| -> f64 {
        // linear interpolation between measured points
        let mut prev = T_MS[0];
        for &p in &T_MS {
            if rows <= p.0 {
                if p.0 == prev.0 {
                    return p.1;
                }
                let f = (rows - prev.0) as f64 / (p.0 - prev.0) as f64;
                return prev.1 + f * (p.1 - prev.1);
            }
            prev = p;
        }
        T_MS[T_MS.len() - 1].1 * rows as f64 / 64.0
    };
    println!("\nE. speedup over plain decode = E(K) * t(1) / t(K+1), t measured on this CPU for 0.6B");
    for (name, set) in [("held-out", &held), ("ood", &ood)] {
        print!("   {:>9}", name);
        for k in [1usize, 3, 7, 15, 31] {
            let e = e_of(set, k, &mem, Src::Both);
            print!("  K={k:<2} E={e:.2} x{:.2}", e * t_of(1) / t_of(k + 1));
        }
        println!();
    }
}
