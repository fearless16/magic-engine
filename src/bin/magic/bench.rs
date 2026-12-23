//! `magic bench`: plain decoding against guessed decoding on the same prompts,
//! token for token.

use std::io;

use crate::draft::{Guess, Memory, extend, tree};
use crate::engine::Engine;
use crate::generate::{Message, Session, Stats};
use crate::gpu::{ROOT, Sampling};
use crate::json;

const NEW: usize = 256;

const CODE: &str = "fn total(items: &[Item]) -> f64 {\n    let mut sum = 0.0;\n    for item in items {\n        if item.price > 0.0 {\n            sum += item.price * item.count as f64;\n        }\n    }\n    sum\n}\n\nfn average(items: &[Item]) -> f64 {\n    if items.is_empty() {\n        return 0.0;\n    }\n    total(items) / items.len() as f64\n}\n\nfn largest(items: &[Item]) -> Option<&Item> {\n    let mut best: Option<&Item> = None;\n    for item in items {\n        if best.map_or(true, |b| item.price > b.price) {\n            best = Some(item);\n        }\n    }\n    best\n}";

fn cases() -> Vec<(&'static str, Vec<String>)> {
    vec![
        (
            "free chat",
            vec![
                "Explain how a refrigerator keeps food cold.".into(),
                "Plan a three-day trip to Jaipur on a student budget.".into(),
                "Why do onions make people cry?".into(),
                "Write a short story about a chai seller who learns to code.".into(),
            ],
        ),
        (
            "code edit",
            vec![
                format!("Rename the variable `items` to `products` everywhere and return the full code:\n\n{CODE}"),
                format!("Add a doc comment to every function and return the full code:\n\n{CODE}"),
            ],
        ),
    ]
}

/// `magic check`: how often this engine picks the same next token as the text
/// in `file`, which another engine wrote greedily for `prompt`.
pub fn check(mut s: Session, prompt: &str, file: &str) -> io::Result<()> {
    let p = s.chat(&[Message { role: "user", content: prompt }], false)?;
    let text = std::fs::read_to_string(file)?;
    let mut ids = p.clone();
    s.encode_more(text.trim_start(), &mut ids)?;
    s.eng.truncate(0)?;
    let picks = s.eng.feed(&ids, Sampling::default())?;
    let n = ids.len() - p.len();
    let same = (p.len()..ids.len()).filter(|&i| picks[i - 1] == ids[i]).count();
    println!("same next token: {same}/{n} ({:.1}%)", 100.0 * same as f64 / n.max(1) as f64);
    Ok(())
}

/// `magic check <model> <file.json>`: the same with exact token ids, for a
/// list of {prompt, prompt_ids, ids} that another engine wrote greedily.
/// Also shows the time per row count and whether the prompt text gives the
/// same tokens.
pub fn check_ids(mut s: Session, file: &str) -> io::Result<()> {
    let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, m);
    let v = json::parse(&std::fs::read(file)?).map_err(|e| bad(e.to_string()))?;
    let (mut same, mut all) = (0, 0);
    for c in v.as_array().ok_or_else(|| bad("expected a list".into()))? {
        let list = |k: &str| -> Vec<u32> { c[k].as_array().map(|a| a.iter().filter_map(|t| t.as_u64()).map(|t| t as u32).collect()).unwrap_or_default() };
        let (p, new) = (list("prompt_ids"), list("ids"));
        let ours: Vec<u32> = s.tok.encode(c["prompt"].as_str().unwrap_or_default())?.iter().map(|&t| t as u32).collect();
        let mut ids = p.clone();
        ids.extend(&new);
        s.eng.truncate(0)?;
        let picks = s.eng.feed(&ids, Sampling::default())?;
        let ok = (p.len()..ids.len()).filter(|&i| picks[i - 1] == ids[i]).count();
        println!("same next token {ok}/{}, prompt tokens {}", new.len(), if ours == p { "equal" } else { "DIFFERENT" });
        if ours != p {
            println!("  ours   {:?}\n  theirs {:?}", &ours[..ours.len().min(40)], &p[..p.len().min(40)]);
        }
        let off: Vec<String> = (p.len()..ids.len()).filter(|&i| picks[i - 1] != ids[i]).map(|i| format!("{}:{}/{}", i - p.len(), picks[i - 1], ids[i])).collect();
        println!("  different (place:ours/theirs) {}", off.join(" "));
        same += ok;
        all += new.len();
    }
    println!("same next token overall: {same}/{all} ({:.1}%)", 100.0 * same as f64 / all.max(1) as f64);
    // the yardstick's own prompts and lengths, so the speeds can be compared
    let (mut n, mut passes, mut time) = (0, 0, 0.0);
    for c in v.as_array().into_iter().flatten() {
        let list = |k: &str| -> Vec<u32> { c[k].as_array().map(|a| a.iter().filter_map(|t| t.as_u64()).map(|t| t as u32).collect()).unwrap_or_default() };
        s.mem = Memory::default();
        s.eng.truncate(0)?;
        let st = s.generate(&list("prompt_ids"), list("ids").len(), Sampling::default(), |_| true)?;
        n += st.new.saturating_sub(1);
        passes += st.passes;
        time += st.decode_s;
    }
    println!("writing on from the same prompts: {:.1} tok/s, {:.2} tokens per pass", n as f64 / time, n as f64 / passes.max(1) as f64);
    s.eng.truncate(0)?;
    for rows in [1usize, 2, 4, 8, 16, 32, 48, 64] {
        println!("  {rows:>2} rows {:>6.2} ms", s.pass_ms(rows)?);
    }
    println!("  drafter {:.2} ms", s.draft_ms);
    for rows in [1, 16, 32, 64] {
        println!("where a {rows}-row pass goes:");
        for (name, n, ms) in s.eng.profile(rows)? {
            println!("  {name:<14} {n:>3} steps {ms:>6.3} ms");
        }
    }
    Ok(())
}

/// `magic guess <model> <file.json>`: asks the drafter once at every position
/// of texts the exact model wrote, then replays decoding with different tree
/// policies.  No exact passes are needed, so a policy costs milliseconds.
pub fn guess(mut s: Session, file: &str) -> io::Result<()> {
    let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, m);
    let v = json::parse(&std::fs::read(file)?).map_err(|e| bad(e.to_string()))?;
    let mut texts = Vec::new();
    for c in v.as_array().ok_or_else(|| bad("expected a list".into()))? {
        let list = |k: &str| -> Vec<u32> { c[k].as_array().map(|a| a.iter().filter_map(|t| t.as_u64()).map(|t| t as u32).collect()).unwrap_or_default() };
        let (p, new) = (list("prompt_ids"), list("ids"));
        let mut ids = p.clone();
        ids.extend(&new);
        s.eng.truncate(0)?;
        s.eng.feed(&ids, Sampling::default())?;
        // lat[i] guesses what follows new[i].  Going back is cheap for a model
        // that only has a cache of past rows; the other one goes forwards.
        let mut lat = Vec::new();
        let none = || bad("this model has no drafter".into());
        if matches!(s.eng, Engine::Qwen4(_)) {
            s.eng.truncate(0)?;
            s.eng.feed(&p, Sampling::default())?;
            for &t in &new {
                lat.push(s.eng.draft(t)?.ok_or_else(none)?);
                s.eng.feed(&[t], Sampling::default())?;
            }
        } else {
            for i in (0..new.len()).rev() {
                s.eng.truncate(p.len() + i)?;
                lat.push(s.eng.draft(new[i])?.ok_or_else(none)?);
            }
            lat.reverse();
        }
        texts.push((p, new, lat));
    }
    println!("the right token is among the drafter's 16 at distance 1..15:");
    let (mut hit, mut first, mut n) = ([0usize; 16], [0usize; 16], [0usize; 16]);
    for (_, new, lat) in &texts {
        for (i, l) in lat.iter().enumerate() {
            let Guess::Lattice(l) = l else { continue };
            for (j, st) in l.iter().enumerate().take_while(|(j, _)| i + j + 1 < new.len()) {
                let at = st.ids.iter().position(|&t| t == new[i + j + 1]);
                n[j] += 1;
                hit[j] += at.is_some() as usize;
                first[j] += (at == Some(0)) as usize;
            }
        }
    }
    for (name, h) in [("top 16", &hit), ("top 1", &first)] {
        println!("  {name:<7}{}", (0..15).map(|j| format!("{:>5.0}%", 100.0 * h[j] as f64 / n[j].max(1) as f64)).collect::<String>());
    }
    // one chain of best guesses, the usual way to use such a drafter
    let (mut passes, mut got, mut right) = (0, 0, 0);
    for (_, new, lat) in &texts {
        let mut at = 0;
        while at + 1 < new.len() {
            let (mut from, mut took) = (0, 1);
            for st in if let Guess::Lattice(l) = &lat[at] { &l[..] } else { &[] } {
                let best = (0..st.ids.len()).max_by(|&a, &b| st.score[from][a].total_cmp(&st.score[from][b])).unwrap_or(0);
                if at + took >= new.len() || st.ids[best] != new[at + took] {
                    break;
                }
                from = best;
                took += 1;
            }
            right += (took > 1) as usize;
            passes += 1;
            got += took.min(new.len() - 1 - at);
            at += took;
        }
    }
    println!("one chain: {:.2} tokens/pass, first guess right {:.0}%", got as f64 / passes as f64, 100.0 * right as f64 / passes as f64);
    println!("{:<22}{:>12}{:>12}{:>12}{:>14}", "policy", "tokens/pass", "rows/pass", "expected", "tok/s (model)");
    let policy = |name: &str, k: usize, sharp: f32| {
        let (mut passes, mut got, mut rows, mut want, mut ms) = (0usize, 0usize, 0usize, 0.0f64, 0.0);
        for (p, new, lat) in &texts {
            let mut mem = Memory::default();
            let mut hist = p.clone();
            (1..=p.len()).for_each(|n| mem.learn(&p[..n]));
            let mut at = 0;
            while at + 1 < new.len() {
                for &t in &new[hist.len() - p.len()..=at] {
                    hist.push(t);
                    mem.learn(&hist);
                }
                let most = if k == 0 { 63 } else { k };
                let (mut tree, q) = match &lat[at] {
                    Guess::Lattice(l) => tree(l, &mem, &hist, most, sharp),
                    Guess::Tree(t, p) => extend(t, p, &mem, &hist, most),
                };
                if k == 0 {
                    tree.truncate(s.worth(&q));
                }
                let (mut node, mut took) = (ROOT, 1);
                while let Some(c) = (at + took < new.len()).then(|| tree.iter().position(|g| g.0 == node && g.1 == new[at + took])).flatten() {
                    node = c;
                    took += 1;
                }
                want += 1.0 + q[..tree.len()].iter().map(|&p| p as f64).sum::<f64>();
                ms += s.ms(tree.len() + 1) + s.draft_ms;
                rows += tree.len() + 1;
                passes += 1;
                got += took.min(new.len() - 1 - at);
                at += took;
            }
        }
        let per = |v: f64| v / passes as f64;
        println!("{name:<22}{:>12.2}{:>12.1}{:>12.2}{:>14.1}", per(got as f64), per(rows as f64), per(want), 1e3 * got as f64 / ms);
    };
    for sharp in [0.6f32, 0.7, 0.8, 0.9, 1.0] {
        policy(&format!("sharp {sharp:.1}"), 0, sharp);
    }
    for k in [15, 31, 47, 63] {
        policy(&format!("{k} guesses"), k, crate::generate::SHARP);
    }
    Ok(())
}

/// `only` picks the prompts whose name contains it.
pub fn run(mut s: Session, only: &str) -> io::Result<()> {
    println!("\npass time by number of rows (weights read per pass: {:.0} MB)", s.eng.weight_bytes() as f64 / 1e6);
    s.eng.truncate(0)?;
    for rows in [1usize, 2, 4, 8, 16, 32, 64] {
        println!("  {rows:>2} rows {:>6.2} ms", s.pass_ms(rows)?);
    }
    for past in [0usize, 1000] {
        s.eng.truncate(0)?;
        s.eng.feed(&vec![1; past], Sampling::default())?;
        s.pass_ms(1)?;
        println!("where a 1-row pass goes with {past} tokens of context:");
        for (name, n, ms) in s.eng.profile(1)? {
            println!("  {name:<12} {n:>3} steps {ms:>6.3} ms");
        }
    }
    if std::env::args().any(|a| a == "profile") {
        return Ok(());
    }
    let k = s.guesses;
    let mut same = 0;
    let mut n = 0;
    println!("\ngreedy, up to {NEW} tokens per prompt, {k} guesses per pass");
    println!("{:<12}{:>12}{:>12}{:>9}{:>18}", "", "plain", "guessed", "gain", "tokens per pass");
    for sampled in [false, true] {
        for (name, prompts) in cases().into_iter().filter(|c| c.0.contains(only)) {
            let mut sum = [Stats::default(); 2];
            for (i, p) in prompts.iter().enumerate() {
                let ids = s.chat(&[Message { role: "user", content: p }], false)?;
                let sm = if sampled { Sampling { temperature: 0.7, seed: 7 + i as u32 } } else { Sampling::default() };
                let mut out = [Vec::new(), Vec::new()];
                for (mode, o) in out.iter_mut().enumerate() {
                    s.guesses = if mode == 0 { 0 } else { k };
                    s.mem = Memory::default(); // nothing carried over between runs
                    s.eng.truncate(0)?;
                    let st = s.generate(&ids, NEW, sm, |t| {
                        o.push(t);
                        true
                    })?;
                    sum[mode].new += st.new - 1;
                    sum[mode].passes += st.passes;
                    sum[mode].decode_s += st.decode_s;
                }
                n += 1;
                if out[0] == out[1] {
                    same += 1;
                } else {
                    let at = out[0].iter().zip(&out[1]).take_while(|(a, b)| a == b).count();
                    println!("  DIFFERENT text at token {at}: {p:.50}");
                }
            }
            let v = |st: &Stats| st.new as f64 / st.decode_s;
            let label = if sampled { format!("{name} T=.7") } else { name.to_string() };
            println!("{label:<16}{:>6.0}t/s{:>8.0}t/s{:>8.2}x{:>14.2}", v(&sum[0]), v(&sum[1]), v(&sum[1]) / v(&sum[0]), sum[1].new as f64 / sum[1].passes as f64);
        }
    }
    println!("\nidentical text with and without guessing: {same}/{n}");
    if same != n {
        return Err(io::Error::other("guessing changed the text"));
    }
    Ok(())
}
