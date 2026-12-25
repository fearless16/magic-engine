//! `magic bench`: plain decoding against guessed decoding on the same prompts,
//! token for token.

use std::io;
use std::time::Instant;

use crate::chat::{Effort, Message};
use crate::decode::{Prompt, Stats};
use crate::guess::{Draft, Guesser, Memory, Price, Tree, grow};
use crate::json;
use crate::rows::{MAX_ROWS, ROOT, Sampling};
use crate::session::Session;

const NEW: usize = 256;
/// The same at every depth of a long text.
const LONG_NEW: usize = 128;

const CODE: &str = "fn total(items: &[Item]) -> f64 {\n    let mut sum = 0.0;\n    for item in items {\n        if item.price > 0.0 {\n            sum += item.price * item.count as f64;\n        }\n    }\n    sum\n}\n\nfn average(items: &[Item]) -> f64 {\n    if items.is_empty() {\n        return 0.0;\n    }\n    total(items) / items.len() as f64\n}\n\nfn largest(items: &[Item]) -> Option<&Item> {\n    let mut best: Option<&Item> = None;\n    for item in items {\n        if best.map_or(true, |b| item.price > b.price) {\n            best = Some(item);\n        }\n    }\n    best\n}";

/// What a coding agent has read by the time it answers: some files of this
/// engine as they were on 2026-12-26.  It stays as it is, so that numbers of
/// different builds can be compared.
const FILES: &str = include_str!("samples/code.txt");
const TASKS: [&str; 3] = [
    "Read these files. Find the two places most likely to be wrong, say what input breaks each, and show the fix.",
    "Read these files. Then add a command that writes the statistics of every answer to a CSV file. Show the changed functions.",
    "Read these files. Explain to a new colleague what happens from the moment a prompt arrives until the last token is written, and what can go wrong on the way.",
];
/// Tokens of an answer of an agent, most of them thoughts.
const WORK_NEW: usize = 3000;
/// Seconds of writing below which the tasks are done again with other draws:
/// the speed of a single answer lies up to a fifth beside the average, because
/// some texts are easier to guess than others.
const WORK_S: f64 = 90.0;

/// The same picture on every machine: a house under a sun, as a BMP file.
fn drawing() -> Vec<u8> {
    let (w, h) = (640i32, 448i32);
    let colour = |x: i32, y: i32| -> [u8; 3] {
        match () {
            _ if (x - 540).pow(2) + (y - 90).pow(2) < 50 * 50 => [255, 210, 0],
            _ if (250..380).contains(&y) && (x - 260).abs() < 120 => {
                if (x - 260).abs() < 25 && y > 300 { [90, 50, 20] } else { [200, 60, 50] }
            }
            _ if (150..=250).contains(&y) && (x - 260).abs() < (y - 150) * 3 / 2 => [70, 70, 80],
            _ if y > 350 => [60, 160, 70],
            _ => [150, 200, 240],
        }
    };
    let mut file = b"BM".to_vec();
    for v in [54 + w * h * 3, 0, 54, 40, w, h, 1 | 24 << 16, 0, w * h * 3, 0, 0, 0, 0] {
        file.extend(v.to_le_bytes());
    }
    // from the bottom up, blue first
    file.extend((0..h).rev().flat_map(|y| (0..w).map(move |x| (x, y))).flat_map(|(x, y)| {
        let [r, g, b] = colour(x, y);
        [b, g, r]
    }));
    file
}

/// Prompts by name; those with a picture only if the model can see it.
fn cases(s: &Session) -> io::Result<Vec<(&'static str, Vec<Message>)>> {
    let free = [
        "Explain how a refrigerator keeps food cold.",
        "Plan a three-day trip to Jaipur on a student budget.",
        "Why do onions make people cry?",
        "Write a short story about a chai seller who learns to code.",
    ];
    let code = ["Rename the variable `items` to `products` everywhere", "Add a doc comment to every function"];
    let mut v = vec![
        ("free chat", free.map(Message::user).to_vec()),
        ("code edit", code.map(|ask| Message::user(&format!("{ask} and return the full code:\n\n{CODE}"))).to_vec()),
    ];
    if let Some(shelf) = &s.shelf {
        let picture = shelf.open(&drawing())?;
        let ask = |text: &str| Message { pictures: vec![(0, picture.clone())], ..Message::user(text) };
        v.push(("picture", ["Describe this picture in detail.", "Write a short story about this picture."].map(ask).to_vec()));
    }
    Ok(v)
}

/// One entry of a yardstick file: a text another engine wrote greedily.
struct Case {
    prompt: String,
    start: Prompt,
    ids: Vec<u32>,
    /// How many tokens the other engine made of the prompt, if the file says so.
    long: Option<usize>,
    /// How sure the other engine was at each place: its best log
    /// probability minus its second best.
    gap: Vec<f64>,
}

impl Case {
    fn whole(&self) -> Prompt {
        Prompt { tokens: [&self.start.tokens[..], &self.ids].concat(), pictures: self.start.pictures.clone() }
    }
}

/// A question about pictures: `prompt` is what the user says, `pictures` a list
/// of [byte of the prompt, path of a file].
fn about_pictures(s: &Session, prompt: &str, list: &[json::Value]) -> io::Result<Prompt> {
    let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
    let shelf = s.shelf.as_ref().ok_or_else(|| bad("this model cannot see pictures"))?;
    let open = |v: &json::Value| -> io::Result<_> {
        let pair = v.as_array().and_then(|v| match v {
            [at, path] => Some((at.as_u64()?, path.as_str()?)),
            _ => None,
        });
        let Some((at, path)) = pair else { return Err(bad("a picture is [place, path]")) };
        if !prompt.is_char_boundary(at as usize) {
            return Err(bad("a picture has no place in the prompt"));
        }
        Ok((at as usize, shelf.open(&std::fs::read(path)?)?))
    };
    let pictures = list.iter().map(open).collect::<io::Result<_>>()?;
    s.words.chat(&[Message { pictures, ..Message::user(prompt) }], &[], Effort::Off)
}

fn read_cases(s: &Session, file: &str) -> io::Result<Vec<Case>> {
    let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, m);
    let v = json::parse(&std::fs::read(file)?).map_err(|e| bad(e.to_string()))?;
    let list = v.as_array().ok_or_else(|| bad("expected a list".into()))?;
    let ids = |v: &json::Value| -> Option<Vec<u32>> { v.as_array()?.iter().map(|t| t.as_u64().map(|t| t as u32)).collect() };
    let case = |c: &json::Value| -> io::Result<Case> {
        let prompt = c["prompt"].as_str().unwrap_or_default().to_string();
        let start = match c["pictures"].as_array() {
            Some(list) => about_pictures(s, &prompt, list)?,
            None => ids(&c["prompt_ids"]).unwrap_or_default().into(),
        };
        let ids = ids(&c["ids"]).unwrap_or_default();
        if start.tokens.is_empty() || ids.is_empty() {
            return Err(bad(format!("{file}: an entry has no prompt_ids or no ids")));
        }
        let long = c["prompt_tokens"].as_u64().map(|n| n as usize);
        if c["pictures"].as_array().is_some() && long.is_none() {
            return Err(bad(format!("{file}: an entry with pictures has no prompt_tokens")));
        }
        let gap = c["gap"].as_array().map(|v| v.iter().filter_map(|g| g.as_f64()).collect()).unwrap_or_default();
        Ok(Case { prompt, start, ids, long, gap })
    };
    list.iter().map(case).collect()
}

/// Writes on from the same prompt without and with guessing.  Adds up both and
/// says whether the texts are the same.
fn both_ways(s: &mut Session, prompt: &Prompt, max: usize, sm: Sampling, sum: &mut [Stats; 2]) -> io::Result<([Vec<u32>; 2], [Stats; 2])> {
    let most = s.dec.guesses;
    let (mut out, mut each) = ([Vec::new(), Vec::new()], [Stats::default(); 2]);
    for mode in 0..2 {
        s.dec.guesses = if mode == 0 { 0 } else { most };
        s.dec.mem = Memory::default(); // nothing carried over between runs
        s.dec.model.truncate(0)?;
        let st = s.dec.generate(prompt, max, sm, &|_| true, |t, _| {
            out[mode].push(t);
            true
        });
        s.dec.guesses = most;
        each[mode] = st?;
        sum[mode].add(&each[mode]);
        if let Some([asked, came, direct]) = s.dec.model.moved() {
            let of = |n: u64| 100.0 * n as f64 / asked.max(1) as f64;
            println!("  {}: {asked} experts needed, {:.1}% brought in, {:.1}% read from system memory", ["plain", "guessed"][mode], of(came), of(direct));
        }
    }
    Ok((out, each))
}

fn steps(s: &Session, rows: usize) -> io::Result<()> {
    for (name, n, ms) in s.dec.model.profile(rows)? {
        println!("  {name:<16} {n:>3} steps {ms:>6.3} ms");
    }
    Ok(())
}

/// `magic check`: how often this engine picks the same next token as the text
/// in `file`, which another engine wrote greedily for `prompt`.
pub fn check(mut s: Session, prompt: &str, file: &str) -> io::Result<()> {
    let p = s.words.chat(&[Message::user(prompt)], &[], Effort::Off)?;
    let text = std::fs::read_to_string(file)?;
    let p = p.tokens;
    let mut ids = p.clone();
    s.words.encode_more(text.trim_start(), &mut ids)?;
    let picks = s.dec.model.feed(&ids, Sampling::default())?;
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
    let cases = read_cases(&s, file)?;
    let (mut same, mut all) = (0, 0);
    for c in &cases {
        let (p, whole) = (&c.start.tokens, c.whole());
        let ids = &whole.tokens;
        // the text of a prompt with pictures is not ours to compare, its length is
        let ours: Vec<u32> = if c.start.pictures.is_empty() { s.words.tok.encode(&c.prompt)?.iter().map(|&t| t as u32).collect() } else { p.clone() };
        let equal = ours == *p && c.long.is_none_or(|n| n == p.len());
        s.dec.model.truncate(0)?;
        let t = Instant::now();
        let (_, picks) = s.dec.read(&whole, Sampling::default(), true, &|_| true)?;
        let read = ids.len() as f64 / t.elapsed().as_secs_f64();
        let off: Vec<String> = (p.len()..ids.len()).filter(|&i| picks[i - 1] != ids[i]).map(|i| {
            let at = i - p.len();
            let gap = c.gap.get(at).map(|g| format!("({g:.2})")).unwrap_or_default();
            format!("{at}:{}/{}{gap}", picks[i - 1], ids[i])
        }).collect();
        let ok = c.ids.len() - off.len();
        println!("same next token {ok}/{}, read {} tokens at {read:.0} tok/s, prompt tokens {}", c.ids.len(), ids.len(), if equal { "equal" } else { "DIFFERENT" });
        if !equal {
            println!("  {} tokens, theirs {:?}", p.len(), c.long);
            println!("  ours   {:?}\n  theirs {:?}", &ours[..ours.len().min(40)], &p[..p.len().min(40)]);
        }
        println!("  different (place:ours/theirs, how sure they were) {}", off.join(" "));
        same += ok;
        all += c.ids.len();
    }
    println!("same next token overall: {same}/{all} ({:.1}%)", 100.0 * same as f64 / all.max(1) as f64);
    // the yardstick's own prompts and lengths, so the speeds can be compared
    let mut sum = [Stats::default(); 2];
    let mut changed = 0;
    for c in &cases {
        let (out, each) = both_ways(&mut s, &c.start, c.ids.len(), Sampling::default(), &mut sum)?;
        for (st, name) in each.iter().zip(["plain", "guessed"]) {
            println!("  {} tokens after {}: {:.1} tok/s {name}", st.new, st.prompt, st.speed());
        }
        changed += (out[0] != out[1]) as usize;
    }
    println!("writing on from the same prompts: {:.1} tok/s, plain {:.1}, {:.2} tokens per pass, texts changed by guessing: {changed}", sum[1].speed(), sum[0].speed(), sum[1].per_pass());
    println!("after {} tokens:", s.dec.model.text().len());
    for rows in [1usize, 2, 4, 8, 16, 32, 48, 64] {
        println!("  {rows:>2} rows {:>6.2} ms", s.dec.pass_ms(rows)?);
    }
    println!("  drafter {:.2} ms", s.dec.price.draft_ms());
    for rows in [1, 16, 32, 64] {
        println!("where a {rows}-row pass goes:");
        steps(&s, rows)?;
    }
    if changed > 0 {
        return Err(io::Error::other("guessing changed the text"));
    }
    Ok(())
}

/// `magic bench <model> work`: what a coding agent such as opencode sees.  Long
/// text before the answer, much thinking, tokens drawn as the server does when
/// the client asks for nothing else.  Only with guesses, the way people use it.
pub fn work(s: &mut Session) -> io::Result<()> {
    let mut sum = Stats::default();
    println!("\n{:<18}{:>9}{:>11}{:>11}{:>16}", "coding agent", "tokens", "read", "written", "tokens per pass");
    // agents read files with a number before each line
    let files: String = FILES.lines().enumerate().map(|(i, l)| format!("{:>5}| {l}\n", i + 1)).collect();
    for i in (0..).take_while(|i| i % TASKS.len() != 0 || i / TASKS.len() < 4) {
        if i > 0 && i % TASKS.len() == 0 && sum.decode_s >= WORK_S {
            break;
        }
        let ask = Message::user(&format!("{files}\n{}", TASKS[i % TASKS.len()]));
        let prompt = s.words.chat(&[ask], &[], Effort::Most)?;
        let st = s.dec.generate(&prompt, WORK_NEW, Sampling { seed: 7 + i as u32, ..s.usual.sampling }, &|_| true, |_, _| true)?;
        let read = match st.prompt - st.reused {
            new if new >= 1000 => format!("{:.0} t/s", new as f64 / st.prompt_s),
            _ => "-".into(),
        };
        println!("{:<18}{:>9}{read:>11}{:>8.0} t/s{:>16.2}", format!("  task {}", i % TASKS.len() + 1), st.prompt, st.speed(), st.per_pass());
        sum.add(&st);
    }
    println!("{:<18}{:>9}{:>11}{:>8.0} t/s{:>16.2}", "  all", "", "", sum.speed(), sum.per_pass());
    Ok(())
}

/// `magic bench <model> long <file>`: how fast a long text is read and, at
/// each depth, written on, and where the time of a pass goes there.
pub fn long(mut s: Session, file: &str) -> io::Result<()> {
    let text = std::fs::read_to_string(file)?;
    let mut ids = Vec::new();
    s.words.encode_more(&text, &mut ids)?;
    ids.truncate(s.dec.model.facts().ctx.saturating_sub(LONG_NEW + MAX_ROWS));
    println!("\n{:>8}{:>12}{:>14}{:>12}{:>12}{:>16}", "tokens", "read", "64 rows", "plain", "guessed", "tokens per pass");
    let mut done = 0;
    let depths = (0..).map(|i| 2000usize << i).take_while(|&n| n < ids.len()).collect::<Vec<_>>();
    for depth in depths.into_iter().chain([ids.len()]) {
        let t = Instant::now();
        s.dec.model.feed(&ids[done..depth], Sampling::default())?;
        let read = (depth - done) as f64 / t.elapsed().as_secs_f64();
        let whole: Prompt = ids[..depth].to_vec().into();
        let most = s.dec.guesses;
        let mut each = [Stats::default(); 2];
        for (mode, st) in each.iter_mut().enumerate() {
            s.dec.guesses = if mode == 0 { 0 } else { most };
            let made = s.dec.generate(&whole, LONG_NEW, Sampling::default(), &|_| true, |_, _| true);
            s.dec.guesses = most;
            *st = made?;
            s.dec.model.truncate(depth - 1)?;
        }
        let left = s.dec.model.text().len();
        s.dec.model.feed(&ids[left..depth], Sampling::default())?;
        let [plain, fast] = each;
        println!("{depth:>8}{read:>8.0} t/s{:>11.1} ms{:>8.0} t/s{:>8.0} t/s{:>16.2}", s.dec.pass_ms(MAX_ROWS)?, plain.speed(), fast.speed(), fast.per_pass());
        done = depth;
    }
    println!("where a {MAX_ROWS}-row pass goes after {done} tokens:");
    steps(&s, MAX_ROWS)?;
    println!("where a 1-row pass goes there:");
    s.dec.pass_ms(1)?;
    steps(&s, 1)
}

/// A text of the exact model, and what the drafter guessed after each token.
struct Replay {
    prompt: Vec<u32>,
    new: Vec<u32>,
    drafts: Vec<Draft>,
}

impl Replay {
    fn record(s: &mut Session, c: Case) -> io::Result<Replay> {
        let (p, new) = (c.start.tokens, c.ids);
        let m = &mut s.dec.model;
        let ask = |m: &mut Box<dyn crate::model::Model>, t: u32| m.draft(t, Sampling::default())?.ok_or_else(|| io::Error::other("this model has no drafter"));
        let mut drafts = Vec::with_capacity(new.len());
        m.truncate(0)?;
        m.feed(&p, Sampling::default())?;
        if m.facts().rewinds {
            // whole batches, then back one by one
            m.feed(&new, Sampling::default())?;
            for (i, &t) in new.iter().enumerate().rev() {
                let back = p.len() + i;
                m.truncate(back)?;
                // the model may have gone back further
                let left = m.text().len();
                if left < back {
                    let all: Vec<u32> = p.iter().chain(&new).copied().collect();
                    m.feed(&all[left..back], Sampling::default())?;
                }
                drafts.push(ask(m, t)?);
            }
            drafts.reverse();
        } else {
            for &t in &new {
                drafts.push(ask(m, t)?);
                m.feed(&[t], Sampling::default())?;
            }
        }
        Ok(Replay { prompt: p, new, drafts })
    }

    /// Decodes again with the trees that `tree` makes of a draft, the memory
    /// and the text; `seen` gets every tree and how many tokens it gave.
    fn run(&self, tree: impl Fn(&Draft, &Memory, &[u32]) -> Tree, mut seen: impl FnMut(&Tree, usize)) {
        let mut mem = Memory::default();
        let mut text = self.prompt.clone();
        mem.learn(&text, 0);
        let mut at = 0;
        while at + 1 < self.new.len() {
            let known = text.len();
            text.extend(&self.new[known - self.prompt.len()..=at]);
            mem.learn(&text, known);
            let t = tree(&self.drafts[at], &mem, &text);
            // the guess at depth n of the right path is token n after this one
            let mut depth = 0;
            t.follow(|_| {
                depth += 1;
                self.new.get(at + depth).copied()
            });
            seen(&t, depth.min(self.new.len() - 1 - at));
            at += depth;
        }
    }
}

/// `magic guess <model> <file.json>`: asks the drafter once at every position
/// of texts the exact model wrote, then replays decoding with different tree
/// policies.  No exact passes are needed, so a policy costs milliseconds.
pub fn guess(mut s: Session, file: &str) -> io::Result<()> {
    let mut texts = read_cases(&s, file)?.into_iter().map(|c| Replay::record(&mut s, c)).collect::<io::Result<Vec<_>>>()?;
    println!("the right token is among the drafter's 16 at distance 1..15:");
    let (mut hit, mut first, mut n) = ([0usize; 15], [0usize; 15], [0usize; 15]);
    for t in &texts {
        for (i, d) in t.drafts.iter().enumerate() {
            let Draft::Lattice(l) = d else { continue };
            for (j, (st, right)) in l.steps.iter().zip(&t.new[i + 1..]).enumerate().take(n.len()) {
                let at = st.ids.iter().position(|t| t == right);
                n[j] += 1;
                hit[j] += at.is_some() as usize;
                first[j] += (at == Some(0)) as usize;
            }
        }
    }
    for (name, h) in [("top 16", &hit), ("top 1", &first)] {
        println!("  {name:<7}{}", h.iter().zip(n).map(|(&h, n)| format!("{:>5.0}%", 100.0 * h as f64 / n.max(1) as f64)).collect::<String>());
    }
    println!("{:<22}{:>12}{:>12}{:>12}{:>14}", "policy", "tokens/pass", "rows/pass", "expected", "tok/s (model)");
    let price = &s.dec.price;
    // one chain of best guesses is the usual way to use such a drafter
    let chain = |d: &Draft, text: &[u32]| {
        let (mut t, mut at, mut p) = (Tree::default(), None, 1.0);
        while let Some(best) = d.after(at, p, text).into_iter().max_by(|a, b| a.2.total_cmp(&b.2)) {
            t.nodes.push((t.len().checked_sub(1).unwrap_or(ROOT), best.1));
            t.p.push(best.2);
            (at, p) = (Some(best.0), best.2);
        }
        t
    };
    report("one chain", price, &texts, |d, _, text| chain(d, text));
    for k in [15, 31, 47, 63] {
        report(&format!("{k} guesses"), price, &texts, |d, mem, text| grow(&[d, mem], text, k));
    }
    let worth = |d: &Draft, mem: &Memory, text: &[u32]| {
        let mut t = grow(&[d, mem], text, 63);
        t.truncate(price.worth(&t.p));
        t
    };
    report("as many as are worth it", price, &texts, worth);
    if n[0] > 0 {
        for sharp in [0.6f32, 0.7, 0.8, 0.9, 1.0] {
            for d in texts.iter_mut().flat_map(|t| &mut t.drafts) {
                if let Draft::Lattice(l) = d {
                    l.sharp = sharp;
                }
            }
            report(&format!("  scores times {sharp:.1}"), price, &texts, worth);
        }
    }
    Ok(())
}

/// One line about a way to make trees, over all texts.
fn report(name: &str, price: &Price, texts: &[Replay], tree: impl Fn(&Draft, &Memory, &[u32]) -> Tree) {
    let (mut passes, mut got, mut rows, mut want, mut ms) = (0usize, 0usize, 0usize, 0.0f64, 0.0);
    for t in texts {
        t.run(&tree, |t, tokens| {
            want += 1.0 + t.p.iter().map(|&p| p as f64).sum::<f64>();
            ms += price.ms(t.len() + 1);
            rows += t.len() + 1;
            passes += 1;
            got += tokens;
        });
    }
    let per = |v: f64| v / passes as f64;
    println!("{name:<24}{:>10.2}{:>12.1}{:>12.2}{:>14.1}", per(got as f64), per(rows as f64), per(want), 1e3 * got as f64 / ms);
}

/// `only` picks the prompts whose name contains it.
pub fn run(mut s: Session, only: &str) -> io::Result<()> {
    println!("\npass time by number of rows (weights read per pass: {:.0} MB)", s.dec.model.facts().weight_bytes as f64 / 1e6);
    // from before the background work began: it would disturb a measurement now
    for (rows, ms) in s.dec.price.curve() {
        println!("  {rows:>2} rows {ms:>6.2} ms");
    }
    for past in [0usize, 1000] {
        s.dec.model.truncate(0)?;
        s.dec.model.feed(&vec![1; past], Sampling::default())?;
        s.dec.pass_ms(1)?;
        println!("where a 1-row pass goes with {past} tokens of context:");
        steps(&s, 1)?;
    }
    if std::env::args().any(|a| a == "profile") {
        return Ok(());
    }
    let (mut same, mut n) = (0, 0);
    println!("\nup to {NEW} tokens per prompt, {} guesses per pass", s.dec.guesses);
    println!("{:<18}{:>9}{:>11}{:>9}{:>16}", "", "plain", "guessed", "gain", "tokens per pass");
    // greedy, plain sampling, and the limits most files ask for
    let limits = Sampling { temperature: 1.0, top_k: 20, top_p: 0.95, ..Default::default() };
    for (tag, way) in [("", Sampling::default()), (" T=.7", Sampling { temperature: 0.7, ..Default::default() }), (" T=1 top", limits)] {
        for (name, prompts) in cases(&s)?.into_iter().filter(|c| c.0.contains(only)) {
            let mut sum = [Stats::default(); 2];
            for (i, p) in prompts.iter().enumerate() {
                let ids = s.words.chat(std::slice::from_ref(p), &[], Effort::Off)?;
                let (out, _) = both_ways(&mut s, &ids, NEW, Sampling { seed: 7 + i as u32, ..way }, &mut sum)?;
                n += 1;
                if out[0] == out[1] {
                    same += 1;
                } else {
                    let at = out[0].iter().zip(&out[1]).take_while(|(a, b)| a == b).count();
                    println!("  DIFFERENT text at token {at}: {:.50}", p.content);
                }
            }
            let [plain, fast] = sum;
            println!("{:<18}{:>6.0}t/s{:>8.0}t/s{:>8.2}x{:>14.2}", format!("{name}{tag}"), plain.speed(), fast.speed(), fast.speed() / plain.speed(), fast.per_pass());
        }
    }
    println!("\nidentical text with and without guessing: {same}/{n}");
    if n == 0 {
        return Err(io::Error::other(format!("no prompt is called '{only}': nothing was compared")));
    }
    if same != n {
        return Err(io::Error::other("guessing changed the text"));
    }
    if only.is_empty() { work(&mut s) } else { Ok(()) }
}
