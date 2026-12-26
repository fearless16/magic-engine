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

/// Times every set of prompts is measured; the pictures twice.
const ROUNDS: usize = 3;
/// Bytes of source code before the question of the long context, about 2000
/// tokens.
const CONTEXT: usize = 8000;
/// Tokens of a plain answer in a round: plain decoding is steady, so the time
/// goes to the guessed side.
const PLAIN: usize = 48;
/// Tokens of the text checks with other ways of drawing.
const CHECK: usize = 64;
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

/// The set whose speed counts for the goal.
const FREE: &str = "free chat";
/// Only there if the model can see.  No name of a set may hold the word that
/// selects another.
const PICTURE: &str = "picture";

/// The yardstick of AGENTS.md: model file, tok/s it has to reach on free chat.
/// Only printed; nothing in the engine reads it.
const GOALS: [(&str, f64); 4] = [
    ("Muse-Glimmer-1.5-30B-UD-Q4_K_XL", 190.0),
    ("Qwen3.8-27B-Q6_K", 133.0),
    ("Qwen4-35B-A3B-UD-Q4_K_M", 599.0),
    ("Qwen3-0.6B-Q8_0", 3044.0),
];

/// The beginning of a prompt, on one line.
fn head(text: &str) -> String {
    text.chars().take(40).map(|c| if c.is_control() { ' ' } else { c }).collect()
}

/// How far free chat is from the goal of this model file, and what would close
/// it.  None for a model without a goal, or if nothing was measured.
fn goal_line(model: &str, speed: &Spread, st: &Stats) -> Option<String> {
    let is = |file: &str| {
        let (model, file) = (model.to_lowercase(), file.to_lowercase());
        model.strip_prefix(&file).is_some_and(|rest| rest.is_empty() || rest.starts_with("-00001-of-"))
    };
    let (_, goal) = GOALS.into_iter().find(|&(file, _)| is(file))?;
    if st.passes == 0 || st.decode_s <= 0.0 || st.per_pass() <= 0.0 {
        return None;
    }
    let ms = 1e3 * st.decode_s / st.passes as f64;
    Some(format!(
        "goal {goal:.0} tok/s, now {speed}, {:.0}%, needs {:.1} tokens per pass at this pass time or {:.1} ms per pass at this acceptance",
        100.0 * speed.median / goal,
        goal * ms / 1e3,
        1e3 * st.per_pass() / goal
    ))
}

/// Prompts that are measured together and reported on their own line.
struct Set {
    name: &'static str,
    prompts: Vec<Message>,
    effort: Effort,
    /// Most tokens of a guessed answer.
    new: usize,
    rounds: usize,
}

/// The sets of text.  Free text and text that copies are never in one set.
fn sets() -> Vec<Set> {
    // every number since 2026-12-23 was measured on these, so the goal stays on them
    let free = [
        "Explain how a refrigerator keeps food cold.",
        "Plan a three-day trip to Jaipur on a student budget.",
        "Why do onions make people cry?",
        "Write a short story about a chai seller who learns to code.",
    ];
    // to work out, to write code, in Hinglish: much thought, easier to guess
    let thinking = [
        "A train leaves at 9:40 and covers 270 km at 60 km/h with two halts of 8 minutes. When does it arrive, and how fast must it go to arrive half an hour earlier?",
        "Write a Rust program that reads a text file and prints its ten most frequent words.",
        "Mujhe ghar par paneer banana sikhao, aur agar paneer sakht ho jaye to kya galti hui hogi?",
    ];
    let code = ["Rename the variable `items` to `products` everywhere", "Add a doc comment to every function"];
    let end = FILES.as_bytes()[..CONTEXT].iter().rposition(|&b| b == b'\n').unwrap_or(0);
    let long = format!("{}\n\nWhat are the weakest points of this design? Answer in your own words, without quoting code.", &FILES[..end]);
    vec![
        Set { name: FREE, prompts: free.map(Message::user).to_vec(), effort: Effort::Off, new: 256, rounds: ROUNDS },
        Set { name: "thinking", prompts: thinking.map(Message::user).to_vec(), effort: Effort::Most, new: 320, rounds: 2 },
        Set { name: "long context", prompts: vec![Message::user(&long)], effort: Effort::Most, new: 192, rounds: ROUNDS },
        Set { name: "code edit", prompts: code.map(|ask| Message::user(&format!("{ask} and return the full code:\n\n{CODE}"))).to_vec(), effort: Effort::Off, new: 192, rounds: ROUNDS },
    ]
}

/// The sets for this model: with pictures if it can see them.
fn cases(s: &Session) -> io::Result<Vec<Set>> {
    let mut v = sets();
    if let Some(shelf) = &s.shelf {
        let picture = shelf.open(&drawing())?;
        let ask = |text: &str| Message { pictures: vec![(0, picture.clone())], ..Message::user(text) };
        let prompts = ["Describe this picture in detail.", "Write a short story about this picture."].map(ask).to_vec();
        v.push(Set { name: PICTURE, prompts, effort: Effort::Off, new: 128, rounds: 2 });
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

/// Middle, lowest and highest speed of several rounds.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Spread {
    median: f64,
    low: f64,
    high: f64,
    rounds: usize,
}

impl Spread {
    fn of(speeds: &[f64]) -> Option<Spread> {
        let mut v = speeds.to_vec();
        v.sort_by(f64::total_cmp);
        let (&low, &high) = (v.first()?, v.last()?);
        let rounds = v.len();
        Some(Spread { median: (v[(rounds - 1) / 2] + v[rounds / 2]) / 2.0, low, high, rounds })
    }

    /// Whether the two lie further apart than the rounds of either do among
    /// themselves.  One round shows no spread, so then nothing can be said.
    fn differs(&self, o: &Spread) -> bool {
        let spread = (self.high - self.low).max(o.high - o.low);
        self.rounds > 1 && o.rounds > 1 && (self.median - o.median).abs() > spread
    }
}

impl std::fmt::Display for Spread {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{:.1} ({:.1} to {:.1})", self.median, self.low, self.high)
    }
}

/// Which side goes first: plain guessed, guessed plain, plain guessed ..., so
/// that neither always has the warmer GPU and the fuller file cache.
fn order(round: usize) -> [usize; 2] {
    if round.is_multiple_of(2) { [0, 1] } else { [1, 0] }
}

/// Whether `short`, an answer of at most `most` tokens, is how `long` starts.
/// None if neither has a token: then nothing was compared.
fn agree(short: &[u32], long: &[u32], most: usize) -> Option<bool> {
    let long = &long[..long.len().min(most)];
    (!short.is_empty() || !long.is_empty()).then(|| short == long)
}

/// The text gate: how many comparisons found the same text.
#[derive(Default)]
struct Gate {
    same: usize,
    n: usize,
}

impl Gate {
    fn count(&mut self, agreed: Option<bool>, what: &str) {
        let Some(same) = agreed else { return };
        self.n += 1;
        self.same += same as usize;
        if !same {
            println!("  DIFFERENT text: {what:.60}");
        }
    }

    /// A gate that compared nothing has failed, like one that found another
    /// text.
    fn verdict(&self) -> io::Result<()> {
        if self.n == 0 {
            return Err(io::Error::other("no text was compared"));
        }
        if self.same != self.n {
            return Err(io::Error::other("guessing changed the text"));
        }
        Ok(())
    }
}

/// Where the time of a cycle went, and what the price model expected of it.
/// `draft_ms` is what guessing took when the model was tuned.
fn cycle(st: &Stats, draft_ms: f64) -> Option<String> {
    if st.passes == 0 {
        return None;
    }
    let per = |v: f64| v / st.passes as f64;
    let ms = |s: f64| 1e3 * per(s);
    Some(format!(
        "a cycle: exact pass {:.1} ms, guessing {:.1} ms (drafter tuned {draft_ms:.1}), rest {:.1} ms; expected {:.2} tokens and got {:.2}, expected a pass of {:.1} ms",
        ms(st.exact_s), ms(st.guess_s), ms(st.rest_s()), per(st.want_tokens), per(st.came as f64), ms(st.want_pass_s)
    ))
}

/// Writes on from the same prompt without and with guessing, at most `max` of
/// [plain, guessed] tokens, in the `order` given.  Adds up both, and what of
/// the experts was moved.
fn both_ways(s: &mut Session, prompt: &Prompt, max: [usize; 2], order: [usize; 2], sm: Sampling, sum: &mut [Stats; 2], moved: &mut [[u64; 3]; 2]) -> io::Result<([Vec<u32>; 2], [Stats; 2])> {
    let most = s.dec.guesses;
    let known = s.dec.chooser.saved();
    let (mut out, mut each) = ([Vec::new(), Vec::new()], [Stats::default(); 2]);
    for mode in order {
        s.dec.guesses = if mode == 0 { 0 } else { most };
        // nothing carried over between runs
        s.dec.mem = Memory::default();
        s.dec.chooser.resume(&known);
        s.dec.model.truncate(0)?;
        let st = s.dec.generate(prompt, max[mode], sm, &|_| true, |t, _| {
            out[mode].push(t);
            true
        });
        s.dec.guesses = most;
        each[mode] = st?;
        sum[mode].add(&each[mode]);
        if let Some(now) = s.dec.model.moved() {
            moved[mode].iter_mut().zip(now).for_each(|(a, b)| *a += b);
        }
    }
    s.dec.chooser.resume(&known);
    Ok((out, each))
}

fn experts(moved: &[[u64; 3]; 2]) {
    for ([asked, came, direct], name) in moved.iter().zip(["plain", "guessed"]) {
        if *asked > 0 {
            let of = |n: &u64| 100.0 * *n as f64 / *asked as f64;
            println!("  {name}: {asked} experts needed, {:.1}% brought in, {:.1}% read from system memory", of(came), of(direct));
        }
    }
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
    let mut gate = Gate::default();
    let mut moved = Default::default();
    for c in &cases {
        let (out, each) = both_ways(&mut s, &c.start, [c.ids.len(); 2], [0, 1], Sampling::default(), &mut sum, &mut moved)?;
        for (st, name) in each.iter().zip(["plain", "guessed"]) {
            println!("  {} tokens after {}: {:.1} tok/s {name}", st.new, st.prompt, st.speed());
        }
        gate.count(agree(&out[0], &out[1], c.ids.len()), &c.prompt);
    }
    experts(&moved);
    println!("writing on from the same prompts: {:.1} tok/s, plain {:.1}, {:.2} tokens per pass, texts changed by guessing: {}", sum[1].speed(), sum[0].speed(), sum[1].per_pass(), gate.n - gate.same);
    println!("after {} tokens:", s.dec.model.text().len());
    for rows in [1usize, 2, 4, 8, 16, 32, 48, 64] {
        println!("  {rows:>2} rows {:>6.2} ms", s.dec.pass_ms(rows)?);
    }
    println!("  drafter {:.2} ms", s.dec.price.draft_ms());
    for rows in [1, 16, 32, 64] {
        println!("where a {rows}-row pass goes:");
        steps(&s, rows)?;
    }
    gate.verdict()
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
        // as a prompt is read: only the last answer counts
        s.dec.model.feed_while(&ids[done..depth], Sampling::default(), false, &|_| true)?;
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
    // what the parts above lose at each end counts here once, as for a prompt
    s.dec.model.truncate(0)?;
    let t = Instant::now();
    s.dec.model.feed_while(&ids, Sampling::default(), false, &|_| true)?;
    println!("{:>8}{:>8.0} t/s in one go", ids.len(), ids.len() as f64 / t.elapsed().as_secs_f64());
    let widest = s.dec.model.widest();
    if widest > MAX_ROWS {
        println!("where a {widest}-row pass goes after {done} tokens:");
        steps(&s, widest)?;
    }
    println!("where a {MAX_ROWS}-row pass goes there:");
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
pub fn run(mut s: Session, model: &str, only: &str) -> io::Result<()> {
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
    let sets: Vec<Set> = cases(&s)?.into_iter().filter(|c| c.name.contains(only)).collect();
    if sets.is_empty() {
        return Err(io::Error::other(format!("no prompt is called '{only}': nothing was compared")));
    }
    let (mut gate, mut last) = (Gate::default(), None);
    println!("\ntok/s as the middle of several rounds (lowest to highest), at most {PLAIN} tokens of a plain answer, {} guesses per pass", s.dec.guesses);
    let usual = s.usual.sampling;
    if let Some((set, first)) = sets.first().and_then(|c| Some((c, c.prompts.first()?))) {
        // greedy, plain sampling, and the limits most files ask for; then one
        // whole answer, since the rounds compare only its start
        let ids = s.words.chat(std::slice::from_ref(first), &[], set.effort)?;
        let limits = Sampling { temperature: 1.0, top_k: 20, top_p: 0.95, ..Default::default() };
        let ways = [(Sampling::default(), CHECK), (Sampling { temperature: 0.7, ..Default::default() }, CHECK), (limits, CHECK), (Sampling { seed: 7, ..usual }, set.new)];
        for (way, max) in ways {
            let (out, _) = both_ways(&mut s, &ids, [max; 2], [0, 1], way, &mut Default::default(), &mut Default::default())?;
            gate.count(agree(&out[0], &out[1], max), &first.content);
        }
    }
    for Set { name, prompts, effort, new, rounds } in sets {
        let (mut speeds, mut total, mut moved) = ([Vec::new(), Vec::new()], [Stats::default(); 2], Default::default());
        let (mut one, mut texts) = (vec![(Vec::new(), Stats::default()); prompts.len()], Vec::new());
        for round in 0..rounds {
            let mut sum = [Stats::default(); 2];
            for (i, p) in prompts.iter().enumerate() {
                let ids = s.words.chat(std::slice::from_ref(p), &[], effort)?;
                let (out, each) = both_ways(&mut s, &ids, [PLAIN, new], order(round), Sampling { seed: 7 + i as u32, ..usual }, &mut sum, &mut moved)?;
                gate.count(agree(&out[0], &out[1], PLAIN), &p.content);
                one[i].0.push(each[1].speed());
                one[i].1.add(&each[1]);
                let [_, guessed] = out;
                if round == 0 {
                    texts.push(guessed);
                } else {
                    gate.count(agree(&texts[i], &guessed, usize::MAX), &p.content);
                }
            }
            for mode in 0..2 {
                speeds[mode].push(sum[mode].speed());
                total[mode].add(&sum[mode]);
            }
        }
        let [Some(plain), Some(fast)] = speeds.map(|v| Spread::of(&v)) else { continue };
        let noise = if plain.differs(&fast) { "" } else { " noise" };
        let how = if effort == Effort::Off { "no thinking" } else { "thinking" };
        println!("{name} ({how}, {} prompts, at most {new} tokens)", prompts.len());
        println!("  plain {plain}   guessed {fast}   {:.2}x{noise}   {:.2} tokens per pass", fast.median / plain.median.max(1e-9), total[1].per_pass());
        for (p, (speeds, st)) in prompts.iter().zip(&one) {
            if let Some(speed) = Spread::of(speeds) {
                println!("  {:>7.1} tok/s guessed, {:>5.2} tokens per pass: {}", speed.median, st.per_pass(), head(&p.content));
            }
        }
        if let Some(line) = cycle(&total[1], s.dec.price.draft_ms()) {
            println!("  {line}");
        }
        experts(&moved);
        if name == FREE {
            last = goal_line(model, &fast, &total[1]);
        }
    }
    println!("\nidentical text with and without guessing: {}/{}", gate.same, gate.n);
    gate.verdict()?;
    if only.is_empty() {
        println!("long answers over long files, as a coding agent asks for them: magic bench <model> work");
    }
    if let Some(line) = last {
        println!("{line}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_text_is_like_real_use_and_fits_the_time() {
        let sets = sets();
        let names: Vec<_> = sets.iter().map(|s| s.name).collect();
        assert_eq!(names, ["free chat", "thinking", "long context", "code edit"]);
        let [free, thinking, long, code] = &sets[..] else { panic!("four sets") };
        let asked: Vec<&str> = free.prompts.iter().map(|p| p.content.as_str()).collect();
        assert_eq!(asked, [
            "Explain how a refrigerator keeps food cold.",
            "Plan a three-day trip to Jaipur on a student budget.",
            "Why do onions make people cry?",
            "Write a short story about a chai seller who learns to code.",
        ]);
        assert!(free.effort == Effort::Off && free.new == 256 && free.rounds == ROUNDS && code.effort == Effort::Off);
        assert!(thinking.effort == Effort::Most && thinking.new == 320 && thinking.rounds == 2 && thinking.prompts.len() == 3);
        assert!(free.prompts.iter().all(|p| !p.content.contains(CODE)) && code.prompts.iter().all(|p| p.content.contains(CODE)));
        let n = long.prompts[0].content.len();
        assert!((CONTEXT - 200..CONTEXT + 200).contains(&n), "{n}");
        // writing alone, at 80 tok/s guessed and 38 plain; reading comes on top
        let s: f64 = sets.iter().map(|s| (s.rounds * s.prompts.len()) as f64 * (s.new as f64 / 80.0 + PLAIN as f64 / 38.0)).sum();
        assert!((100.0..125.0).contains(&s), "{s}");
    }

    #[test]
    fn a_word_selects_one_set() {
        let names: Vec<&str> = sets().iter().map(|s| s.name).chain([PICTURE]).collect();
        for word in ["free", "thinking", "long", "code", "picture"] {
            assert_eq!(names.iter().filter(|n| n.contains(word)).count(), 1, "{word}");
        }
    }

    #[test]
    fn a_prompt_is_cut_by_characters() {
        assert_eq!(head("short"), "short");
        assert_eq!(head(&"é".repeat(50)), "é".repeat(40));
        assert_eq!(head(&"नमस्ते\n".repeat(20)).chars().count(), 40);
        assert!(!head("a\nb").contains('\n'));
    }

    #[test]
    fn a_gate_fails_on_nothing_and_on_another_text() {
        assert!(Gate { same: 0, n: 0 }.verdict().is_err());
        assert!(Gate { same: 2, n: 3 }.verdict().is_err());
        assert!(Gate { same: 3, n: 3 }.verdict().is_ok());
    }

    #[test]
    fn the_goal_line_knows_the_four_models_only() {
        let speed = Spread::of(&[80.4, 82.1, 84.0]).unwrap();
        // 25 passes of 40 ms that brought 3.28 tokens each
        let mut st = Stats::default();
        (st.new, st.passes, st.decode_s) = (82, 25, 1.0);
        let per = st.per_pass();
        let line = goal_line("Muse-Glimmer-1.5-30B-UD-Q4_K_XL", &speed, &st).unwrap();
        assert_eq!(line, format!("goal 190 tok/s, now 82.1 (80.4 to 84.0), 43%, needs 7.6 tokens per pass at this pass time or {:.1} ms per pass at this acceptance", 1e3 * per / 190.0));
        assert!(goal_line("qwen4-35b-a3b-ud-q4_k_m-00001-of-00002", &speed, &st).unwrap().starts_with("goal 599 "));
        for other in ["Qwen3-0.6B-Q4_K_M", "Qwen3.8-27B-Q6_K-finetune", "RVN"] {
            assert!(goal_line(other, &speed, &st).is_none(), "{other}");
        }
        assert!(goal_line("Qwen3-0.6B-Q8_0", &speed, &Stats::default()).is_none());
        st.decode_s = 0.0;
        assert!(goal_line("Qwen3-0.6B-Q8_0", &speed, &st).is_none());
    }

    #[test]
    fn rounds_give_a_middle_and_its_ends() {
        let of = |v: &[f64]| Spread::of(v).map(|s| (s.median, s.low, s.high, s.rounds));
        assert_eq!(of(&[84.0, 80.0, 82.0]), Some((82.0, 80.0, 84.0, 3)));
        assert_eq!(of(&[84.0, 80.0, 82.0, 90.0]), Some((83.0, 80.0, 90.0, 4)));
        assert_eq!(of(&[5.0]), Some((5.0, 5.0, 5.0, 1)));
        assert_eq!(of(&[]), None);
        assert_eq!(Spread::of(&[84.0, 80.4, 82.1]).expect("rounds").to_string(), "82.1 (80.4 to 84.0)");
    }

    #[test]
    fn a_difference_within_the_spread_is_noise() {
        let s = |v: &[f64]| Spread::of(v).expect("rounds");
        let base = s(&[80.0, 82.0, 84.0]);
        assert!(!base.differs(&s(&[84.0, 86.0, 86.0])) && base.differs(&s(&[86.5, 87.0, 87.0])));
        // the wider of the two counts
        assert!(!s(&[99.0, 100.0, 101.0]).differs(&s(&[60.0, 90.0, 120.0])));
        assert!(!s(&[10.0]).differs(&s(&[99.0, 99.0])));
    }

    #[test]
    fn the_sides_take_turns_at_going_first() {
        assert_eq!([0, 1, 2, 3].map(order), [[0, 1], [1, 0], [0, 1], [1, 0]]);
    }

    #[test]
    fn texts_are_compared_as_far_as_the_short_one_may_go() {
        assert_eq!(agree(&[1, 2], &[1, 2, 3], 2), Some(true));
        assert_eq!(agree(&[1, 3], &[1, 2, 3], 2), Some(false));
        // the plain answer ended by itself and the guessed one went on
        assert_eq!(agree(&[1], &[1, 2], 48), Some(false));
        assert_eq!(agree(&[1, 2], &[1], usize::MAX), Some(false));
        assert_eq!(agree(&[], &[1], 48), Some(false));
        assert_eq!(agree(&[], &[], 48), None);
    }

    #[test]
    fn a_cycle_shows_its_parts_and_what_was_expected() {
        let mut st = Stats::default();
        assert_eq!(cycle(&st, 3.0), None);
        (st.passes, st.came, st.want_tokens) = (10, 25, 31.0);
        (st.decode_s, st.exact_s, st.guess_s, st.want_pass_s) = (0.3, 0.2, 0.05, 0.18);
        assert_eq!(cycle(&st, 3.0).expect("passes"), "a cycle: exact pass 20.0 ms, guessing 5.0 ms (drafter tuned 3.0), rest 5.0 ms; expected 3.10 tokens and got 2.50, expected a pass of 18.0 ms");
    }
}
