//! The decode loop: the CPU guesses a tree while the exact model on the GPU
//! checks all of it in one pass.  Only tokens the exact model picks itself are
//! kept, so guessing changes the speed and never the text.

use std::io;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use crate::draft::{Guess, Memory, extend, tree};
use crate::engine::Engine;
use crate::gpu::{MAX_ROWS, ROOT, Sampling, chain};
use crate::loader::gguf::scan_gguf;
use crate::tokenizer::Gpt2BpeTokenizer;

/// Scale of the drafter's scores; `magic guess` measures it.
pub const SHARP: f32 = 0.8;
/// Guesses from memory alone that are less likely than this are not checked.
const FAINT: f32 = 0.02;

pub struct Session {
    pub eng: Engine,
    /// Shared, because it is large and every request needs it.
    pub tok: Arc<Gpt2BpeTokenizer>,
    pub mem: Memory,
    stop: Vec<u32>,
    style: Style,
    /// Most guesses per pass; set by `tune`.
    pub guesses: usize,
    /// Measured (rows, ms) of a pass, by rows.
    cost: Vec<(usize, f64)>,
    /// Measured ms of one drafter pass.
    pub draft_ms: f64,
}

/// How a conversation is written down for the model.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Style {
    ChatMl,
    Qwen4,
    Glimmer,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Stats {
    pub prompt: usize,
    pub reused: usize,
    pub new: usize,
    pub passes: usize,
    pub prompt_s: f64,
    pub decode_s: f64,
    pub draft_s: f64,
    /// Stopped by the token or context limit, not by the model.
    pub cut: bool,
}

impl Stats {
    pub fn speed(&self) -> f64 {
        // the first token comes out of the prompt pass
        self.new.saturating_sub(1) as f64 / self.decode_s.max(1e-9)
    }
    pub fn per_pass(&self) -> f64 {
        self.new.saturating_sub(1) as f64 / self.passes.max(1) as f64
    }
}

pub struct Message<'a> {
    pub role: &'a str,
    pub content: &'a str,
}

impl Session {
    pub fn load(path: &Path, ctx: usize, drafter: Option<&Path>) -> io::Result<Session> {
        let idx = scan_gguf(path)?;
        let style = match idx.architecture() {
            Some("muse-glimmer") => Style::Glimmer,
            Some("qwen4exp") => Style::Qwen4,
            _ => Style::ChatMl,
        };
        let tok = Gpt2BpeTokenizer::from_gguf(&idx)?;
        let stop = tok.stop_token_ids().into_iter().map(|t| t as u32).collect();
        let eng = Engine::load(path, ctx, drafter)?;
        let mut s = Session { eng, tok: Arc::new(tok), mem: Memory::default(), stop, style, guesses: 0, cost: Vec::new(), draft_ms: 0.0 };
        s.tune()?;
        s.eng.warm()?;
        Ok(s)
    }

    /// Median pass time in ms for `rows` rows after a short text.
    pub fn pass_ms(&mut self, rows: usize) -> io::Result<f64> {
        // different ones: a mixture model then needs many of its experts
        let toks: Vec<u32> = (0..rows as u32).map(|i| 300 + i * 97).collect();
        let parents = chain(rows);
        let mut v = Vec::new();
        for i in 0..9 {
            let t = Instant::now();
            self.eng.forward(&toks, &parents, Sampling::default())?;
            if i > 1 {
                v.push(t.elapsed().as_secs_f64() * 1e3);
            }
        }
        v.sort_by(f64::total_cmp);
        Ok(v[v.len() / 2])
    }

    /// Pass time for `rows` rows, between the measured points.
    pub fn ms(&self, rows: usize) -> f64 {
        let at = self.cost.partition_point(|c| c.0 < rows).min(self.cost.len() - 1);
        let (b, tb) = self.cost[at];
        let Some(&(a, ta)) = at.checked_sub(1).map(|i| &self.cost[i]) else { return tb };
        ta + (tb - ta) * (rows as f64 - a as f64) / (b - a) as f64
    }

    /// How many of the guesses, most likely first, are worth checking: more
    /// rows give more tokens but make the pass longer.  The matrix cores take
    /// 16 rows at a time, so only full batches make sense there, or all there is.
    pub fn worth(&self, p: &[f32]) -> usize {
        let mut best = (0, 1.0 / (self.ms(1) + self.draft_ms));
        let mut sum = 1.0;
        for (i, &q) in p.iter().enumerate() {
            sum += q as f64;
            if (i + 2) % self.eng.batch() != 0 && i + 1 != p.len() {
                continue;
            }
            let speed = sum / (self.ms(i + 2) + self.draft_ms);
            if speed > best.1 {
                best = (i + 1, speed);
            }
        }
        best.0
    }

    /// Pick the widest pass that still costs about as much as a single row;
    /// with a drafter every pass gets as many rows as its guesses are worth.
    fn tune(&mut self) -> io::Result<()> {
        if self.eng.has_drafter() {
            for rows in [1usize, 4, 8, 16, 24, 32, 48, 64] {
                let ms = self.pass_ms(rows)?;
                self.cost.push((rows, ms));
            }
            // a drafter may need some text to start from
            self.eng.feed(&[300, 397], Sampling::default())?;
            let mut v = Vec::new();
            for _ in 0..7 {
                let t = Instant::now();
                self.eng.draft(1)?;
                v.push(t.elapsed().as_secs_f64() * 1e3);
            }
            v.sort_by(f64::total_cmp);
            self.draft_ms = v[3];
            self.eng.truncate(0)?;
            self.guesses = MAX_ROWS - 1;
            return Ok(());
        }
        let one = self.pass_ms(1)?;
        for rows in [4usize, 8, 16, 32] {
            if self.pass_ms(rows)? < one * 1.35 {
                self.guesses = rows - 1;
            }
        }
        Ok(())
    }

    /// Text that must not be read as control tokens.
    fn plain(&self, text: &str, out: &mut Vec<u32>) -> io::Result<()> {
        // cutting between '<' and '|' keeps "<|im_end|>" typed by a user harmless
        for (i, part) in text.split("<|").enumerate() {
            let piece = if i == 0 { part.to_string() } else { format!("|{part}") };
            if i > 0 {
                out.extend(self.tok.encode_part("<")?.iter().map(|&t| t as u32));
            }
            out.extend(self.tok.encode_part(&piece)?.iter().map(|&t| t as u32));
        }
        Ok(())
    }

    pub fn encode(&self, text: &str) -> io::Result<Vec<u32>> {
        // only adds the token that starts a text, for models that want one
        let mut v = self.tok.encode("")?.iter().map(|&t| t as u32).collect();
        self.plain(text, &mut v)?;
        Ok(v)
    }

    /// More text for a prompt that has already started.
    pub fn encode_more(&self, text: &str, out: &mut Vec<u32>) -> io::Result<()> {
        self.plain(text, out)
    }

    /// An earlier message as the model should see it: thoughts of earlier
    /// answers are not part of the conversation.
    fn said<'a>(m: &Message<'a>) -> &'a str {
        match m.content.split_once("</think>") {
            Some((a, b)) if m.role == "assistant" && a.trim_start().starts_with("<think>") => b.trim_start(),
            _ => m.content,
        }
    }

    /// An earlier answer as its thoughts and the rest, without the marks.
    fn parts(content: &str) -> (&str, &str) {
        match content.trim_start().strip_prefix("<think>").and_then(|t| t.split_once("</think>")) {
            Some((thought, rest)) => (thought.trim(), rest.trim()),
            None => ("", content.trim()),
        }
    }

    /// Muse Glimmer: every message has a recipient, thoughts go to "self".
    fn chat_glimmer(&self, msgs: &[Message], think: bool) -> io::Result<Vec<u32>> {
        let safe = |s: &str| s.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>");
        let (head, rest) = match msgs.split_first() {
            Some((m, rest)) if matches!(m.role, "system" | "developer") => (Some(safe(m.content)), rest),
            _ => (None, msgs),
        };
        let mut t = String::from("<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\n");
        t += &format!("Current date: {}.\n\n", today());
        if let Some(h) = &head
            && !h.is_empty()
        {
            t += h;
            t += "\n\n";
        }
        if !head.is_some_and(|h| h.to_lowercase().contains("reasoning strength:")) {
            t += if think { "Reasoning strength: 512.\n\n" } else { "Reasoning strength: 8.\n\n" };
        }
        t += "Use the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>";
        for m in rest {
            let to = match m.role {
                "system" | "developer" | "user" => m.role,
                "assistant" => "assistant to=user",
                r => return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("role '{r}' is not supported"))),
            };
            t += &format!("<|start|>{to}<|message|>{}<|eot|>", safe(Self::said(m)));
        }
        t += "<|start|>assistant";
        if !think {
            t += " to=user<|message|>";
        }
        Ok(self.tok.encode(&t)?.iter().map(|&t| t as u32).collect())
    }

    /// Turns the tokens of an answer into the text people see.
    pub fn voice(&self, chat: bool, think: bool) -> Voice {
        let ctl = |s: &str| self.tok.encode_part(s).ok().filter(|v| v.len() == 1).map(|v| v[0] as u32);
        let marks = match (self.style, ctl("<|start|>"), ctl("<|message|>"), ctl("<|eom|>")) {
            (Style::Glimmer, Some(a), Some(b), Some(c)) if chat => Some([a, b, c]),
            _ => None,
        };
        // a thought that the prompt already began
        let begun = if self.style == Style::Qwen4 && chat && think { "<think>" } else { "" };
        Voice { header: marks.is_some() && think, marks, begun, ..Default::default() }
    }

    pub fn chat(&self, msgs: &[Message], think: bool) -> io::Result<Vec<u32>> {
        if self.style == Style::Glimmer {
            return self.chat_glimmer(msgs, think);
        }
        let mut out = Vec::new();
        let ctl = |s: &str, out: &mut Vec<u32>| -> io::Result<()> {
            out.extend(self.tok.encode_part(s)?.iter().map(|&t| t as u32));
            Ok(())
        };
        let qwen4 = self.style == Style::Qwen4;
        if qwen4 {
            ctl(&format!("<|im_start|>system\nReasoning effort is set to {}.<|im_end|>\n", if think { "high" } else { "off" }), &mut out)?;
        }
        for m in msgs {
            let role = match m.role {
                "system" | "developer" => "system",
                "assistant" => "assistant",
                "user" => "user",
                r => return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("role '{r}' is not supported"))),
            };
            ctl(&format!("<|im_start|>{role}\n"), &mut out)?;
            if qwen4 && role == "assistant" {
                // this model wants to see its earlier thoughts again
                let (thought, rest) = Self::parts(m.content);
                ctl("<think>", &mut out)?;
                self.plain(thought, &mut out)?;
                ctl("</think>", &mut out)?;
                self.plain(rest, &mut out)?;
            } else {
                self.plain(Self::said(m), &mut out)?;
            }
            ctl("<|im_end|>\n", &mut out)?;
        }
        ctl("<|im_start|>assistant\n", &mut out)?;
        if qwen4 {
            ctl(if think { "<think>" } else { "<think></think>" }, &mut out)?;
        } else if !think {
            ctl("<think>\n\n</think>\n\n", &mut out)?;
        }
        Ok(out)
    }

    /// Generate up to `max_new` tokens.  `emit` sees every token except the
    /// stop token and returns false to end early.
    pub fn generate(&mut self, prompt: &[u32], max_new: usize, sm: Sampling, mut emit: impl FnMut(u32) -> bool) -> io::Result<Stats> {
        if prompt.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "the prompt is empty"));
        }
        if prompt.len() >= self.eng.ctx() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("the prompt has {} tokens, the context holds {}", prompt.len(), self.eng.ctx())));
        }
        let mut st = Stats { prompt: prompt.len(), ..Default::default() };
        if max_new == 0 {
            st.cut = true;
            return Ok(st);
        }
        let t0 = Instant::now();
        // keep whatever the last request already put in the cache
        let same = self.eng.text().iter().zip(prompt).take_while(|(a, b)| a == b).count().min(prompt.len() - 1);
        self.eng.truncate(same)?;
        st.reused = same;
        let mut pending = *self.eng.feed(&prompt[same..], sm)?.last().expect("not empty");
        for n in same.max(1)..=prompt.len() {
            self.mem.learn(&prompt[..n]);
        }
        st.prompt_s = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let mut hist = prompt.to_vec();
        let mut accepted = vec![pending];
        'run: loop {
            for &t in &accepted {
                st.new += 1;
                hist.push(t);
                self.mem.learn(&hist);
                if self.stop.contains(&t) {
                    break 'run;
                }
                let more = emit(t);
                if st.new >= max_new || hist.len() >= self.eng.ctx() {
                    st.cut = true;
                    break 'run;
                }
                if !more {
                    break 'run;
                }
            }
            let td = Instant::now();
            let room = (self.eng.ctx() - hist.len()).min(max_new - st.new);
            let most = self.guesses.min(room);
            let guesses = if most == 0 {
                Vec::new()
            } else {
                let l = self.eng.draft(pending)?;
                let known = l.is_some();
                let (mut t, p) = match l {
                    Some(Guess::Tree(t, p)) => extend(&t, &p, &self.mem, &hist, most),
                    Some(Guess::Lattice(l)) => tree(&l, &self.mem, &hist, most, SHARP),
                    None => tree(&[], &self.mem, &hist, most, SHARP),
                };
                t.truncate(if known { self.worth(&p) } else { p.partition_point(|&p| p >= FAINT) });
                t
            };
            st.draft_s += td.elapsed().as_secs_f64();
            let mut toks = vec![pending];
            let mut parents = vec![ROOT];
            for (p, t) in guesses {
                toks.push(t);
                parents.push(if p == ROOT { 0 } else { p + 1 });
            }
            let next = self.eng.forward(&toks, &parents, sm)?;
            st.passes += 1;
            // follow the guesses for as long as the exact model agrees
            let mut path = vec![0usize];
            let mut at = 0;
            while let Some(c) = (at + 1..toks.len()).find(|&c| parents[c] == at && toks[c] == next[at]) {
                path.push(c);
                at = c;
            }
            self.eng.commit(&toks, &path);
            accepted.clear();
            accepted.extend(path[1..].iter().map(|&c| toks[c]));
            pending = next[at];
            accepted.push(pending);
        }
        st.decode_s = t1.elapsed().as_secs_f64();
        Ok(st)
    }
}

/// Today as YYYY-MM-DD (UTC).
fn today() -> String {
    let days = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() / 86400).unwrap_or(0) as i64;
    let (y, m, d) = date(days);
    format!("{y:04}-{m:02}-{d:02}")
}

/// Calendar date of a day counted from 1970-01-01.
fn date(days: i64) -> (i64, i64, i64) {
    // years start in March, so the leap day comes last
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + (m <= 2) as i64, m, doy - (153 * mp + 2) / 5 + 1)
}

/// Muse Glimmer addresses every message: " to=self<|message|>...<|eom|>" is a
/// thought, " to=user<|message|>..." the answer.  Shown the way other models
/// write it: <think>...</think>, then the answer.
#[derive(Default)]
pub struct Voice {
    utf: Utf8,
    /// <|start|>, <|message|>, <|eom|>
    marks: Option<[u32; 3]>,
    /// shown before the first token
    begun: &'static str,
    header: bool,
    to: String,
    thinking: bool,
}

impl Voice {
    pub fn push(&mut self, tok: &Gpt2BpeTokenizer, t: u32) -> String {
        let s = self.next(tok, t);
        if self.begun.is_empty() { s } else { std::mem::take(&mut self.begun).to_string() + &s }
    }

    fn next(&mut self, tok: &Gpt2BpeTokenizer, t: u32) -> String {
        match self.marks {
            Some([start, _, _]) if t == start => {
                self.header = true;
                self.to.clear();
                self.utf.finish()
            }
            Some([_, message, _]) if t == message => {
                self.to += &self.utf.finish();
                self.header = false;
                let was = std::mem::replace(&mut self.thinking, self.to.contains("to=self"));
                match (was, self.thinking) {
                    (false, true) => "<think>\n".into(),
                    (true, false) => "\n</think>\n\n".into(),
                    _ => String::new(),
                }
            }
            Some([_, _, end]) if t == end => self.utf.finish(),
            _ => {
                let s = self.utf.push(tok, t);
                if self.header {
                    self.to += &s;
                    return String::new();
                }
                s
            }
        }
    }

    pub fn finish(&mut self) -> String {
        let s = self.utf.finish();
        if self.header { String::new() } else { s }
    }
}

/// Turns tokens into text without ever cutting a character in half.
#[derive(Default)]
pub struct Utf8 {
    held: Vec<u8>,
}

impl Utf8 {
    pub fn push(&mut self, tok: &Gpt2BpeTokenizer, t: u32) -> String {
        self.held.extend(tok.token_bytes(t as usize));
        self.whole()
    }

    /// Everything up to the last whole character; the rest waits.
    fn whole(&mut self) -> String {
        let mut out = String::new();
        loop {
            let (good, bad) = match std::str::from_utf8(&self.held) {
                Ok(_) => (self.held.len(), Some(0)),
                Err(e) => (e.valid_up_to(), e.error_len()),
            };
            out.push_str(&String::from_utf8_lossy(&self.held[..good]));
            self.held.drain(..good);
            match bad {
                Some(n) if n > 0 => {
                    out.push('\u{fffd}');
                    self.held.drain(..n);
                }
                _ => return out,
            }
        }
    }

    pub fn finish(&mut self) -> String {
        String::from_utf8_lossy(&std::mem::take(&mut self.held)).into_owned()
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn earlier_thoughts_are_not_repeated() {
        let said = |role, content| super::Session::said(&super::Message { role, content });
        assert_eq!(said("assistant", "<think>\nhm\n</think>\n\nYes."), "Yes.");
        assert_eq!(said("assistant", "No thoughts."), "No thoughts.");
        assert_eq!(said("user", "<think>a</think> b"), "<think>a</think> b");
        assert_eq!(super::Session::parts("<think>\nhm\n</think>\n\nYes."), ("hm", "Yes."));
        assert_eq!(super::Session::parts("No thoughts."), ("", "No thoughts."));
    }

    #[test]
    fn characters_are_never_cut_in_half() {
        let mut u = super::Utf8::default();
        let mut put = |b: &[u8]| {
            u.held.extend(b);
            u.whole()
        };
        let (a, b) = ("\u{1f600}".as_bytes(), "\u{4f60}".as_bytes());
        // every token ends inside a character, many times in a row
        assert_eq!(put(&a[..2]), "");
        assert_eq!(put(&[&a[2..], &b[..1]].concat()), "\u{1f600}");
        assert_eq!(put(&[&b[1..], &a[..3]].concat()), "\u{4f60}");
        assert_eq!(put(&[&a[3..], b"ok\xff!", &b[..2]].concat()), "\u{1f600}ok\u{fffd}!");
        assert_eq!(u.finish(), "\u{fffd}");
    }

    #[test]
    fn dates_are_right_around_leap_days() {
        assert_eq!(super::date(0), (1970, 1, 1));
        assert_eq!(super::date(19_782), (2024, 2, 29));
        assert_eq!(super::date(19_783), (2024, 3, 1));
        assert_eq!(super::date(20_810), (2026, 12, 23));
    }
}
