//! E21: margin certificates ("give each token only the precision its margin needs").
//!
//! Lossless greedy needs only the argmax, not the logits.  If a cheap
//! representation (top-b bit planes of the stored int8 weights: a byte subset,
//! so the rest can be read later to complete it exactly) gives logits z' and we
//! know a bound S on the pairwise logit error, then z'_1 - z'_j > S for all j
//! proves the full model picks the same token, and the low planes need not be
//! read for that token.
//!
//! This experiment measures the ORACLE headroom of that idea before any sound
//! bound exists:
//!   * margin distribution of the full model (top1 - top2 logit gap),
//!   * S = span of (logp' - logp) over the vocab = the tightest shift-invariant
//!     pairwise error bound, i.e. what a perfect certificate would know,
//!   * certified fraction if a real bound were c times looser than S,
//!   * how the residual-stream error grows with depth (does a bound explode?).
//! Pessimistic history: the cheap model prefills the whole segment, so its KV
//! cache is cheap too (error also accumulates over time).

use rayon::prelude::*;

use crate::e2_bitplane::{Mode, draft};
use crate::model::{Mat, Probe};
use crate::{Ctx, Segment, reference};

#[derive(Default)]
struct ResCap(Vec<Mat>);
impl Probe for ResCap {
    fn on_residual(&mut self, _layer: usize, x: &Mat) {
        self.0.push(x.clone());
    }
}

fn top2(v: &[f32]) -> (usize, f32) {
    let (mut i1, mut a, mut b) = (0usize, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (i, &x) in v.iter().enumerate() {
        if x > a {
            b = a;
            a = x;
            i1 = i;
        } else if x > b {
            b = x;
        }
    }
    (i1, a - b)
}

fn q(v: &mut [f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f64 * p).round() as usize]
}

/// Positions that count as "the model's own greedy output" (position i predicts i+1).
fn gen_mask(seg: &Segment) -> Vec<bool> {
    let n = seg.tokens.len();
    (0..n).map(|i| seg.gen_start > 0 && i + 1 >= seg.gen_start && i + 1 < n).collect()
}

struct Full {
    logp: Vec<Vec<f32>>,
    top1: Vec<usize>,
    margin: Vec<f32>,
    res: Vec<Mat>,
    is_gen: Vec<bool>,
}

const CS: [f64; 7] = [1.0, 1.5, 2.0, 4.0, 8.0, 32.0, 128.0];

pub fn run(ctx: &Ctx) {
    let m = &ctx.model;
    let segs: Vec<&Segment> = ctx.corpus.calib.iter().chain(ctx.corpus.eval.iter()).collect();
    println!("## E21 margin certificates (oracle headroom), {} segments", segs.len());

    let full: Vec<Full> = segs
        .iter()
        .map(|s| {
            let mut cap = ResCap::default();
            let r = reference(m, s, &mut cap);
            let margin = r.logp.par_iter().map(|row| top2(row).1).collect();
            Full { logp: r.logp, top1: r.top1, margin, res: cap.0, is_gen: gen_mask(s) }
        })
        .collect();

    // ---- margin distribution of the full model ----
    for (name, sel) in [("all", false), ("gen", true)] {
        let mut v: Vec<f64> = full
            .iter()
            .flat_map(|f| f.margin.iter().zip(&f.is_gen).filter(|(_, g)| !sel || **g).map(|(x, _)| *x as f64))
            .collect();
        let n = v.len();
        let frac = |t: f64, v: &[f64]| v.iter().filter(|x| **x > t).count() as f64 / n as f64;
        let fr: Vec<String> = [0.5, 1.0, 2.0, 4.0, 8.0].iter().map(|t| format!(">{t}:{:.3}", frac(*t, &v))).collect();
        println!(
            "full margin [{name}] n={n} q10={:.2} q25={:.2} q50={:.2} q75={:.2} q90={:.2} | {}",
            q(&mut v, 0.10),
            q(&mut v, 0.25),
            q(&mut v, 0.50),
            q(&mut v, 0.75),
            q(&mut v, 0.90),
            fr.join(" ")
        );
    }

    for b in [2u32, 3, 4, 5, 6, 7] {
        let dm = draft(m, b, Mode::Plane);
        let r_bytes = (b as f64 + 0.5) / 8.5;
        // per-position records: (gen, agree, cheap margin, span S, full margin)
        let mut recs: Vec<(bool, bool, f64, f64, f64)> = Vec::new();
        let mut rel: Vec<Vec<f64>> = vec![Vec::new(); m.cfg.n_layer + 1];
        for (s, f) in segs.iter().zip(&full) {
            let mut cap = ResCap::default();
            let t = reference(&dm, s, &mut cap);
            let rows: Vec<(bool, bool, f64, f64, f64)> = (0..t.logp.len())
                .into_par_iter()
                .map(|i| {
                    let (c1, cm) = top2(&t.logp[i]);
                    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
                    for (a, bb) in t.logp[i].iter().zip(&f.logp[i]) {
                        let d = a - bb;
                        lo = lo.min(d);
                        hi = hi.max(d);
                    }
                    (f.is_gen[i], c1 == f.top1[i], cm as f64, (hi - lo) as f64, f.margin[i] as f64)
                })
                .collect();
            recs.extend(rows);
            for (l, (xc, xf)) in cap.0.iter().zip(&f.res).enumerate() {
                for r in 0..xf.rows {
                    let (mut num, mut den) = (0f64, 0f64);
                    for (a, bb) in xc.row(r).iter().zip(xf.row(r)) {
                        num += ((a - bb) as f64).powi(2);
                        den += (*bb as f64).powi(2);
                    }
                    rel[l].push((num / den.max(1e-30)).sqrt());
                }
            }
        }
        drop(dm);
        println!("--- b={b} planes (reads {:.3} of the bytes)", r_bytes);
        for (name, sel) in [("all", false), ("gen", true)] {
            let v: Vec<&(bool, bool, f64, f64, f64)> = recs.iter().filter(|r| !sel || r.0).collect();
            let n = v.len() as f64;
            let agree = v.iter().filter(|r| r.1).count() as f64 / n;
            let mut sp: Vec<f64> = v.iter().map(|r| r.3).collect();
            let mut ratio: Vec<f64> = v.iter().map(|r| r.2 / r.3.max(1e-12)).collect();
            let mut cert = String::new();
            let mut viol = 0usize;
            for c in CS {
                let ok: Vec<&&(bool, bool, f64, f64, f64)> = v.iter().filter(|r| r.2 > c * r.3).collect();
                viol += ok.iter().filter(|r| !r.1).count();
                let f = ok.len() as f64 / n;
                let speed = 1.0 / (r_bytes + (1.0 - f) * (1.0 - r_bytes));
                cert.push_str(&format!(" c{c}:{f:.3}/{speed:.2}x"));
            }
            println!(
                "  [{name}] n={} agree={agree:.4} span q50={:.3} q90={:.3} | margin'/span q10={:.2} q50={:.2} q90={:.2} | certified/speedup:{cert} | violations={viol}",
                v.len(),
                q(&mut sp, 0.5),
                q(&mut sp, 0.9),
                q(&mut ratio, 0.1),
                q(&mut ratio, 0.5),
                q(&mut ratio, 0.9),
            );
        }
        let layers: Vec<String> = (0..rel.len())
            .step_by(4)
            .chain(((rel.len() - 1) % 4 != 0).then_some(rel.len() - 1))
            .map(|l| format!("L{l}:{:.4}", q(&mut rel[l].clone(), 0.5)))
            .collect();
        println!("  residual rel err q50 by layer: {}", layers.join(" "));
    }
}

// ---------------------------------------------------------------------------
// E21 on any model served by llama-server: margin of the model's own greedy
// tokens, read from top-2 pre-sampling logprobs (logprob gap = logit gap).
// ---------------------------------------------------------------------------

/// The values after the first `max` `"logprob":` keys in `json`, in order.
/// A value that does not parse (e.g. -inf/null) stays `None` instead of being
/// skipped, so it can never shift a later token's value into its place.
fn logprobs(json: &str, max: usize) -> Vec<Option<f64>> {
    json.match_indices("\"logprob\":")
        .take(max)
        .map(|(i, k)| {
            let r = json[i + k.len()..].trim_start();
            let e = r.find(|c: char| !(c.is_ascii_digit() || "+-.eE".contains(c))).unwrap_or(r.len());
            r[..e].parse().ok()
        })
        .collect()
}

/// Per-completion data-quality counters.
#[derive(Default, Clone, Copy)]
struct Bad {
    /// top-2 logprob missing or unparsable (token dropped).
    unparsed: usize,
    /// top_logprobs not sorted (top1 < top2).
    unsorted: usize,
    /// chosen token's logprob != top1 logprob (not greedy, margin meaningless).
    not_greedy: usize,
}

/// Margins (top1 - top2 logprob) of one greedy completion.
fn margins_one(addr: &str, prompt: &str, n_predict: usize) -> std::io::Result<(Vec<f64>, Bad)> {
    use crate::e7_server::{json_str, post};
    let text = crate::tokenizer::render_qwen_chat_prompt(prompt);
    let body = format!(
        "{{\"prompt\":{},\"n_predict\":{n_predict},\"temperature\":0,\"top_k\":1,\"seed\":0,\"n_probs\":2,\"post_sampling_probs\":false,\"cache_prompt\":false}}",
        json_str(&text)
    );
    let r = post(addr, "/completion", &body)?;
    let (mut out, mut bad) = (Vec::new(), Bad::default());
    for (i, k) in r.match_indices("\"top_logprobs\":[") {
        let rest = &r[i + k.len()..];
        // the top list holds objects with nested "bytes":[..] arrays; the first two logprobs after the key are top1, top2.
        let lp = logprobs(rest, 2);
        let (Some(Some(l1)), Some(Some(l2))) = (lp.first().copied(), lp.get(1).copied()) else {
            bad.unparsed += 1;
            continue;
        };
        if l1 < l2 {
            bad.unsorted += 1;
        }
        // The chosen token's own logprob is the last "logprob" key before its top list.
        // (match_indices is lazy and take(1) stops at the first key, so this scans only a few bytes.)
        let chosen = r[..i].rfind("\"logprob\":").and_then(|j| logprobs(&r[j..], 1).first().copied().flatten());
        if chosen.is_some_and(|c| (c - l1).abs() > 1e-4) {
            bad.not_greedy += 1;
        }
        out.push((l1 - l2).abs());
    }
    if out.is_empty() {
        return Err(std::io::Error::other(format!("no top_logprobs in response: {}", &r[..r.len().min(300)])));
    }
    Ok((out, bad))
}

/// `research e21srv <host:port> <label> [n_prompts] [n_predict] [in_flight]`
pub fn server(addr: &str, label: &str, n: usize, n_predict: usize, in_flight: usize) -> std::io::Result<()> {
    use std::sync::Mutex;
    let ps: Vec<&str> = crate::e7_server::OOD_PROMPTS.iter().take(n).copied().collect();
    let t0 = std::time::Instant::now();
    let res: Mutex<Vec<(usize, Vec<f64>, Bad)>> = Mutex::new(Vec::new());
    let failed = std::sync::atomic::AtomicUsize::new(0);
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..in_flight.max(1) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= ps.len() {
                    break;
                }
                match margins_one(addr, ps[i], n_predict) {
                    Ok((v, b)) => res.lock().unwrap().push((i, v, b)),
                    Err(e) => {
                        failed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        eprintln!("prompt {i}: {e}");
                    }
                }
            });
        }
    });
    let mut res = res.into_inner().unwrap();
    res.sort_by_key(|r| r.0);
    let mut bad = Bad::default();
    for r in &res {
        bad.unparsed += r.2.unparsed;
        bad.unsorted += r.2.unsorted;
        bad.not_greedy += r.2.not_greedy;
    }
    let seqs: Vec<Vec<f64>> = res.into_iter().map(|r| r.1).collect();
    let mut all: Vec<f64> = seqs.iter().flatten().copied().collect();
    let n_tok = all.len();
    println!(
        "## E21srv [{label}] {} prompts ok, {} failed, {n_tok} greedy tokens in {:.1}s | data checks: unparsed={} unsorted={} not_greedy={}",
        seqs.len(),
        failed.into_inner(),
        t0.elapsed().as_secs_f64(),
        bad.unparsed,
        bad.unsorted,
        bad.not_greedy
    );
    let frac = |t: f64| all.iter().filter(|x| **x > t).count() as f64 / n_tok.max(1) as f64;
    let fr: Vec<String> = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0].iter().map(|t| format!(">{t}:{:.3}", frac(*t))).collect();
    let fr = fr.join(" ");
    println!(
        "margin q10={:.2} q25={:.2} q50={:.2} q75={:.2} q90={:.2} | {fr}",
        q(&mut all, 0.10),
        q(&mut all, 0.25),
        q(&mut all, 0.50),
        q(&mut all, 0.75),
        q(&mut all, 0.90)
    );
    // Runs of consecutive tokens above a margin threshold: how many tokens in a
    // row a certificate of strength t could pass without the full model.
    for t in [0.5, 1.0, 2.0, 4.0] {
        let (mut runs, mut toks, mut longest) = (0usize, 0usize, 0usize);
        for s in &seqs {
            let mut cur = 0usize;
            for &m in s.iter().chain(std::iter::once(&f64::NEG_INFINITY)) {
                if m > t {
                    cur += 1;
                } else if cur > 0 {
                    runs += 1;
                    toks += cur;
                    longest = longest.max(cur);
                    cur = 0;
                }
            }
        }
        // tokens per "low-margin event" = average tokens between tokens that need full precision
        let low = n_tok - toks;
        println!(
            "  t={t}: runs={runs} mean run={:.2} longest={longest} | tokens per low-margin token={:.2}",
            toks as f64 / runs.max(1) as f64,
            n_tok as f64 / low.max(1) as f64
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Error budget on a model our engine cannot run (27B qwen35), via llama-server.
//
// e21ref: greedy runs of the REFERENCE model, top-K (id, logprob) per position,
//         dumped to a file (so the reference server can be stopped before the
//         cheap one is loaded: both do not fit in GPU memory).
// e21cmp: the CHEAP model teacher-forced on the reference tokens.  It generates
//         greedily from the reference prefix; at its first disagreement we
//         resync (prompt = text + reference ids up to the next position), so
//         every measured position has exactly the reference context.
// Run e21cmp against the reference model itself for the noise floor
// (batched prefill vs incremental decode numerics).
// ---------------------------------------------------------------------------

/// One generated position: the chosen token and the top-K (id, logprob) list.
#[derive(Clone, Debug)]
struct Pos {
    id: u32,
    top: Vec<(u32, f64)>,
}

/// Leading number after `s` (whitespace skipped).
fn num<T: std::str::FromStr>(s: &str) -> Option<T> {
    let r = s.trim_start();
    let e = r.find(|c: char| !(c.is_ascii_digit() || "+-.eE".contains(c))).unwrap_or(r.len());
    r[..e].parse().ok()
}

/// All positions of a /completion response made with n_probs = k.
/// Errors (not silent skips) on any malformed entry, so a position can never be misaligned.
fn positions(r: &str, k: usize) -> Result<Vec<Pos>, String> {
    let mut out = Vec::new();
    for (i, key) in r.match_indices("\"top_logprobs\":[") {
        let j = r[..i].rfind("\"id\":").ok_or("no chosen id")?;
        let id: u32 = num(&r[j + 5..]).ok_or("bad chosen id")?;
        let rest = &r[i + key.len()..];
        let ids: Vec<Option<u32>> = rest.match_indices("\"id\":").take(k).map(|(a, kk)| num(&rest[a + kk.len()..])).collect();
        let lps = logprobs(rest, k);
        if ids.len() != k || lps.len() != k {
            return Err(format!("top list shorter than {k}"));
        }
        let mut top = Vec::with_capacity(k);
        for (a, b) in ids.into_iter().zip(lps) {
            top.push((a.ok_or("bad top id")?, b.ok_or("bad top logprob")?));
        }
        if top[0].0 != id {
            return Err(format!("not greedy: chosen {id} top1 {}", top[0].0));
        }
        if top.windows(2).any(|w| w[0].1 < w[1].1) {
            return Err("top list not sorted".into());
        }
        out.push(Pos { id, top });
    }
    Ok(out)
}

fn completion(addr: &str, prompt_json: &str, n_predict: usize, k: usize, cache: bool) -> std::io::Result<Vec<Pos>> {
    let body = format!(
        "{{\"prompt\":{prompt_json},\"n_predict\":{n_predict},\"temperature\":0,\"top_k\":1,\"seed\":0,\"n_probs\":{k},\"post_sampling_probs\":false,\"cache_prompt\":{cache}}}"
    );
    let r = crate::e7_server::post(addr, "/completion", &body)?;
    let p = positions(&r, k).map_err(std::io::Error::other)?;
    if p.is_empty() {
        return Err(std::io::Error::other(format!("no positions in response: {}", &r[..r.len().min(300)])));
    }
    Ok(p)
}

/// Run `f(i)` for i in 0..n on `in_flight` threads; results in index order, failures counted.
fn par_prompts<T: Send>(n: usize, in_flight: usize, f: impl Fn(usize) -> std::io::Result<T> + Sync) -> (Vec<(usize, T)>, usize) {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    let res = std::sync::Mutex::new(Vec::new());
    let (next, failed) = (AtomicUsize::new(0), AtomicUsize::new(0));
    std::thread::scope(|s| {
        for _ in 0..in_flight.max(1) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Relaxed);
                if i >= n {
                    break;
                }
                match f(i) {
                    Ok(v) => res.lock().unwrap().push((i, v)),
                    Err(e) => {
                        failed.fetch_add(1, Relaxed);
                        eprintln!("prompt {i}: {e}");
                    }
                }
            });
        }
    });
    let mut res = res.into_inner().unwrap();
    res.sort_by_key(|r| r.0);
    (res, failed.into_inner())
}

/// `research e21ref <host:port> <out.txt> [n_prompts] [n_predict] [k] [in_flight]`
pub fn dump_ref(addr: &str, out: &str, n: usize, n_predict: usize, k: usize, in_flight: usize) -> std::io::Result<()> {
    use std::fmt::Write as _;
    let ps: Vec<&str> = crate::e7_server::OOD_PROMPTS.iter().take(n).copied().collect();
    let t0 = std::time::Instant::now();
    let (res, failed) = par_prompts(ps.len(), in_flight, |i| {
        let text = crate::tokenizer::render_qwen_chat_prompt(ps[i]);
        completion(addr, &crate::e7_server::json_str(&text), n_predict, k, false)
    });
    let mut s = String::new();
    let mut n_pos = 0;
    for (i, seq) in &res {
        writeln!(s, "P {i} {}", seq.len()).unwrap();
        for p in seq {
            write!(s, "{}", p.id).unwrap();
            for (id, lp) in &p.top {
                write!(s, " {id}:{lp}").unwrap();
            }
            s.push('\n');
            n_pos += 1;
        }
    }
    std::fs::write(out, s)?;
    println!("## E21ref {} prompts ok, {failed} failed, {n_pos} positions, k={k}, {:.1}s -> {out}", res.len(), t0.elapsed().as_secs_f64());
    Ok(())
}

fn read_ref(path: &str) -> std::io::Result<Vec<(usize, Vec<Pos>)>> {
    let bad = |m: &str| std::io::Error::other(format!("{path}: {m}"));
    let mut out: Vec<(usize, Vec<Pos>)> = Vec::new();
    for line in std::fs::read_to_string(path)?.lines() {
        let mut w = line.split_whitespace();
        if line.starts_with("P ") {
            w.next();
            let i = w.next().and_then(|x| x.parse().ok()).ok_or_else(|| bad("P idx"))?;
            out.push((i, Vec::new()));
            continue;
        }
        let id = w.next().and_then(|x| x.parse().ok()).ok_or_else(|| bad("id"))?;
        let top = w
            .map(|t| t.split_once(':').and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?))))
            .collect::<Option<Vec<(u32, f64)>>>()
            .ok_or_else(|| bad("top pair"))?;
        out.last_mut().ok_or_else(|| bad("position before P"))?.1.push(Pos { id, top });
    }
    Ok(out)
}

/// `research e21cmp <host:port> <ref.txt> <label> [chunk] [in_flight]`
pub fn compare(addr: &str, ref_path: &str, label: &str, chunk: usize, in_flight: usize) -> std::io::Result<()> {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    let refs = read_ref(ref_path)?;
    let k = refs.iter().flat_map(|r| r.1.first()).map(|p| p.top.len()).next().unwrap_or(2);
    let ps = crate::e7_server::OOD_PROMPTS;
    let requests = AtomicUsize::new(0);
    let t0 = std::time::Instant::now();
    // per prompt: Vec<(ref pos, cheap pos)> for every reference position
    let (res, failed) = par_prompts(refs.len(), in_flight, |ri| {
        let (pi, ref_seq) = &refs[ri];
        let text = crate::e7_server::json_str(&crate::tokenizer::render_qwen_chat_prompt(ps[*pi]));
        let mut pairs: Vec<(Pos, Pos)> = Vec::with_capacity(ref_seq.len());
        let mut i = 0;
        while i < ref_seq.len() {
            let mut prompt = format!("[{text}");
            for p in &ref_seq[..i] {
                write!(prompt, ",{}", p.id).unwrap();
            }
            prompt.push(']');
            let want = chunk.max(1).min(ref_seq.len() - i);
            requests.fetch_add(1, Relaxed);
            let got = completion(addr, &prompt, want, k, true)?;
            let mut adv = 0;
            for (g, r) in got.into_iter().zip(&ref_seq[i..]) {
                let diverged = g.id != r.id;
                pairs.push((r.clone(), g));
                adv += 1;
                if diverged {
                    break;
                }
            }
            i += adv; // adv >= 1: completion() errors on an empty response
        }
        Ok(pairs)
    });
    use std::fmt::Write as _;
    let pairs: Vec<&(Pos, Pos)> = res.iter().flat_map(|r| &r.1).collect();
    let n_tok = pairs.len();
    let (mut mprime, mut span, mut dmargin, mut dis_m, mut dis_mp) = (vec![], vec![], vec![], vec![], vec![]);
    let mut n_dis = 0;
    for (r, c) in &pairs {
        let mp = c.top[0].1 - c.top[1].1;
        mprime.push(mp);
        // span of (lp' - lp) over the ids in both top-K lists (a LOWER bound on the full-vocab span)
        let (mut lo, mut hi, mut common) = (f64::INFINITY, f64::NEG_INFINITY, 0);
        for (id, lp) in &c.top {
            if let Some((_, lr)) = r.top.iter().find(|t| t.0 == *id) {
                let d = lp - lr;
                lo = lo.min(d);
                hi = hi.max(d);
                common += 1;
            }
        }
        if common >= 2 {
            span.push(hi - lo);
        }
        if c.id == r.id {
            // error on the margin of the same pair (ref top1 vs ref top2), when the cheap list has both
            let r2 = r.top[1].0;
            if let Some((_, l2)) = c.top.iter().find(|t| t.0 == r2) {
                dmargin.push(((c.top[0].1 - l2) - (r.top[0].1 - r.top[1].1)).abs());
            }
        } else {
            n_dis += 1;
            dis_m.push(r.top[0].1 - r.top[1].1);
            dis_mp.push(mp);
        }
    }
    let mut s = String::new();
    writeln!(
        s,
        "## E21cmp [{label}] vs {ref_path}: {} prompts ok, {failed} failed, {n_tok} positions, {} requests, {:.1}s | k={k}",
        res.len(),
        requests.into_inner(),
        t0.elapsed().as_secs_f64()
    )
    .unwrap();
    let qs = |v: &mut Vec<f64>| -> String {
        if v.is_empty() {
            return "n=0".into();
        }
        let mx = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        format!("n={} q50={:.3} q90={:.3} q99={:.3} max={:.3}", v.len(), q(v, 0.5), q(v, 0.9), q(v, 0.99), mx)
    };
    writeln!(s, "agree={:.4} ({n_dis} disagreements)", 1.0 - n_dis as f64 / n_tok.max(1) as f64).unwrap();
    writeln!(s, "span(lp'-lp) over common top-{k} ids (lower bound on true span): {}", qs(&mut span)).unwrap();
    writeln!(s, "|margin' - margin| on the reference top-2 pair (agreeing tokens): {}", qs(&mut dmargin)).unwrap();
    writeln!(s, "reference margin where cheap disagrees: {}", qs(&mut dis_m)).unwrap();
    writeln!(s, "cheap margin where cheap disagrees (tau* = its max): {}", qs(&mut dis_mp)).unwrap();
    let tau_star = dis_mp.iter().copied().fold(0.0, f64::max);
    for t in [0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, tau_star] {
        let cert = mprime.iter().filter(|m| **m > t).count();
        let viol = dis_mp.iter().filter(|m| **m > t).count();
        writeln!(s, "  tau={t:.3}: certified f={:.3} violations={viol}", cert as f64 / n_tok.max(1) as f64).unwrap();
    }
    print!("{s}");
    Ok(())
}
