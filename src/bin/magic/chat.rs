//! How a conversation is written down for each kind of model, and how the
//! model's answer is taken apart again: thoughts, text and tool calls.

use std::io;
use std::sync::Arc;

use crate::decode::Prompt;
use crate::json::{self, Value, obj};
use crate::rows::seed;
use crate::tokenizer::Gpt2BpeTokenizer;
use crate::vision::Picture;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Style {
    ChatMl,
    Qwen4,
    Glimmer,
}

/// How long the model may think, from the least on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Effort {
    Off,
    Low,
    Medium,
    High,
    Most,
}

impl Effort {
    /// By the names that clients use.
    pub fn named(s: &str) -> Option<Effort> {
        Some(match s {
            "off" | "none" | "minimal" => Effort::Off,
            "low" => Effort::Low,
            "medium" => Effort::Medium,
            "high" => Effort::High,
            "xhigh" | "max" => Effort::Most,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Effort::Off => "off",
            Effort::Low => "low",
            Effort::Medium => "medium",
            Effort::High => "high",
            Effort::Most => "xhigh",
        }
    }
}

/// A tool the model wants to use; the arguments are an object.
#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    pub id: String,
    pub name: String,
    pub args: Value,
}

#[derive(Clone, Default)]
pub struct Message {
    pub role: String,
    pub content: String,
    /// In order, each with the byte of the content it comes before.
    pub pictures: Vec<(usize, Arc<Picture>)>,
    /// Thoughts of an earlier answer, if they came apart from its text.
    pub thought: String,
    pub calls: Vec<Call>,
    /// For the result of a tool: which call it answers.
    pub answers: Option<String>,
}

impl Message {
    pub fn user(text: &str) -> Message {
        Message { role: "user".into(), content: text.into(), ..Default::default() }
    }

    /// An earlier answer of the model.
    pub fn assistant(content: String, thought: String) -> Message {
        Message { role: "assistant".into(), content, thought, ..Default::default() }
    }
}

fn bad(m: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, m.into())
}

/// A prompt in the making.  Only what the format itself writes may become a
/// control token; the same letters in a message stay letters.
#[derive(Default)]
struct Page {
    parts: Vec<Part>,
}

enum Part {
    /// Written by the format.
    Mark(String),
    /// Written by someone else.
    Text(String),
    /// With the control token that holds its place.
    Picture(&'static str, Arc<Picture>),
}

/// What stands before a picture, in its place, and after it.
type Frame = [&'static str; 3];

impl Page {
    fn mark(&mut self, s: &str) -> &mut Page {
        match self.parts.last_mut() {
            Some(Part::Mark(t)) => t.push_str(s),
            _ => self.parts.push(Part::Mark(s.into())),
        }
        self
    }

    fn text(&mut self, s: &str) -> &mut Page {
        match self.parts.last_mut() {
            Some(Part::Text(t)) => t.push_str(s),
            _ => self.parts.push(Part::Text(s.into())),
        }
        self
    }

    /// The content of a message with its pictures.
    fn content(&mut self, m: &Message, [before, place, after]: Frame) -> &mut Page {
        let mut from = 0;
        for (at, p) in &m.pictures {
            self.text(&m.content[from..*at]).mark(before);
            self.parts.push(Part::Picture(place, p.clone()));
            self.mark(after);
            from = *at;
        }
        self.text(&m.content[from..])
    }

    /// `start`: tokens that come before the page.
    fn prompt(&self, tok: &Gpt2BpeTokenizer, start: Vec<usize>) -> io::Result<Prompt> {
        // plain text is cut only at control tokens, so a word may span parts
        let (mut ids, mut plain, mut pictures) = (start, String::new(), Vec::new());
        let flush = |plain: &mut String, ids: &mut Vec<usize>| -> io::Result<()> {
            ids.extend(tok.encode_plain(plain)?);
            plain.clear();
            Ok(())
        };
        for part in &self.parts {
            match part {
                Part::Text(s) => plain.push_str(s),
                Part::Mark(s) => {
                    for (piece, special) in tok.pieces(s) {
                        match special {
                            None => plain.push_str(piece),
                            Some(id) => {
                                flush(&mut plain, &mut ids)?;
                                ids.push(id);
                            }
                        }
                    }
                }
                Part::Picture(place, p) => {
                    let id = tok.token_id(place).ok_or_else(|| bad(format!("the model has no token {place}")))?;
                    flush(&mut plain, &mut ids)?;
                    pictures.push((ids.len(), p.clone()));
                    ids.extend(std::iter::repeat_n(id, p.tokens()));
                }
            }
        }
        flush(&mut plain, &mut ids)?;
        Ok(Prompt { tokens: ids.into_iter().map(|t| t as u32).collect(), pictures })
    }
}

/// An earlier answer as its thoughts and the rest, without the marks.
fn parts(content: &str) -> (&str, &str) {
    match content.trim_start().strip_prefix("<think>").and_then(|t| t.split_once("</think>")) {
        Some((thought, rest)) => (thought.trim(), rest.trim()),
        None => ("", content.trim()),
    }
}

/// The thoughts and the text of an earlier answer, however the client sent them.
fn thought_and_text(m: &Message) -> (&str, &str) {
    let (inline, text) = parts(&m.content);
    let apart = m.thought.trim();
    (if apart.is_empty() { inline } else { apart }, text)
}

/// Tool results in the order of the calls they answer, if every one of them
/// says which that is.
fn in_order(msgs: &[Message]) -> Vec<&Message> {
    let mut out: Vec<&Message> = Vec::with_capacity(msgs.len());
    let mut calls: &[Call] = &[];
    for run in msgs.chunk_by(|a, b| a.role == "tool" && b.role == "tool") {
        let place = |m: &&Message| m.answers.as_ref().and_then(|id| calls.iter().position(|c| c.id == *id));
        let mut run: Vec<&Message> = run.iter().collect();
        if run[0].role == "tool" && run.iter().all(|m| place(m).is_some()) {
            run.sort_by_key(place);
        } else if run[0].role == "assistant" {
            calls = &run[0].calls;
        }
        out.extend(run);
    }
    out
}

impl Style {
    pub fn of(architecture: Option<&str>) -> Style {
        match architecture {
            Some("muse-glimmer") => Style::Glimmer,
            Some("qwen4exp") => Style::Qwen4,
            _ => Style::ChatMl,
        }
    }

    /// The efforts this kind of model tells apart, from the least on.
    pub fn efforts(self) -> &'static [Effort] {
        match self {
            Style::Glimmer => &[Effort::Off, Effort::Low, Effort::Medium, Effort::High, Effort::Most],
            Style::Qwen4 => &[Effort::Off, Effort::Low, Effort::High, Effort::Most],
            Style::ChatMl => &[Effort::Off, Effort::High],
        }
    }

    /// What its makers use when nobody asks.
    pub fn usual_effort(self) -> Effort {
        if self == Style::Glimmer { Effort::Most } else { Effort::High }
    }

    /// The effort itself if the model knows it, else the next one up.
    fn nearest(self, effort: Effort) -> Effort {
        let known = self.efforts();
        *known.iter().find(|e| **e >= effort).unwrap_or(&known[known.len() - 1])
    }

    pub fn prompt(self, tok: &Gpt2BpeTokenizer, msgs: &[Message], tools: &[Value], effort: Effort) -> io::Result<Prompt> {
        let effort = self.nearest(effort);
        if msgs.iter().any(|m| m.role == "assistant" && !m.pictures.is_empty()) {
            return Err(bad("an answer of the assistant cannot hold pictures"));
        }
        if self != Style::Qwen4 && msgs.iter().any(|m| !m.pictures.is_empty()) {
            return Err(bad("this model cannot see pictures"));
        }
        if self != Style::Qwen4 && (!tools.is_empty() || msgs.iter().any(|m| m.role == "tool" || !m.calls.is_empty())) {
            return Err(bad("tools are not supported for this model yet"));
        }
        match self {
            Style::Glimmer => {
                // the token that starts a text, for models that want one
                glimmer(msgs, effort)?.prompt(tok, tok.encode("")?)
            }
            Style::Qwen4 => qwen4(msgs, tools, effort)?.prompt(tok, Vec::new()),
            Style::ChatMl => chat_ml(msgs, effort != Effort::Off)?.prompt(tok, Vec::new()),
        }
    }
}

fn role(m: &Message) -> io::Result<&str> {
    match m.role.as_str() {
        "system" | "developer" => Ok("system"),
        r @ ("assistant" | "user" | "tool") => Ok(r),
        r => Err(bad(format!("role '{r}' is not supported"))),
    }
}

fn chat_ml(msgs: &[Message], think: bool) -> io::Result<Page> {
    let mut p = Page::default();
    for m in msgs {
        let role = role(m)?;
        // thoughts of earlier answers are not part of the conversation
        let said = match m.content.split_once("</think>") {
            Some((a, b)) if role == "assistant" && a.trim_start().starts_with("<think>") => b.trim_start(),
            _ => &m.content,
        };
        p.mark(&format!("<|im_start|>{role}\n")).text(said).mark("<|im_end|>\n");
    }
    p.mark("<|im_start|>assistant\n");
    if !think {
        p.mark("<think>\n\n</think>\n\n");
    }
    Ok(p)
}

const QWEN_FRAME: Frame = ["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"];

fn qwen4(msgs: &[Message], tools: &[Value], effort: Effort) -> io::Result<Page> {
    let mut p = Page::default();
    p.mark(&format!("<|im_start|>system\nReasoning effort is set to {}.", effort.name()));
    if !tools.is_empty() {
        p.mark("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for t in tools {
            let whole = if t.get("function").is_none() {
                obj([("type", "function".into()), ("function", t.clone())])
            } else if t["type"].as_str() == Some("function") {
                t.clone()
            } else {
                obj([("type", "function".into()), ("function", t["function"].clone())])
            };
            p.text(&whole.spaced()).mark("\n");
        }
        p.mark("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    }
    p.mark("<|im_end|>\n");
    for m in in_order(msgs) {
        let role = role(m)?;
        p.mark(&format!("<|im_start|>{role}\n"));
        match role {
            "assistant" => {
                // this model wants to see its earlier thoughts again
                let (thought, rest) = thought_and_text(m);
                p.mark("<think>").text(thought).mark("</think>").text(rest);
                for c in &m.calls {
                    p.mark("<tool_call>\n<function=").text(&c.name).mark(">\n");
                    let Value::Obj(args) = &c.args else { return Err(bad("the arguments of a tool call must be an object")) };
                    for (k, v) in args {
                        p.mark("<parameter=").text(k).mark(">\n").text(&v.as_str().map_or_else(|| v.spaced(), str::to_string)).mark("\n</parameter>\n");
                    }
                    p.mark("</function>\n</tool_call>");
                }
            }
            "tool" => {
                p.content(m, QWEN_FRAME).mark("\n");
            }
            _ => {
                p.content(m, QWEN_FRAME);
            }
        }
        p.mark("<|im_end|>\n");
    }
    p.mark(if effort == Effort::Off { "<|im_start|>assistant\n<think></think>" } else { "<|im_start|>assistant\n<think>" });
    Ok(p)
}

/// Muse Glimmer: every message has a recipient, thoughts go to "self".
fn glimmer(msgs: &[Message], effort: Effort) -> io::Result<Page> {
    let (head, rest) = match msgs.split_first() {
        Some((m, rest)) if role(m)? == "system" => (m.content.as_str(), rest),
        _ => ("", msgs),
    };
    let mut p = Page::default();
    p.mark("<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\n");
    p.mark(&format!("Current date: {}.\n\n", today()));
    if !head.is_empty() {
        p.text(head).mark("\n\n");
    }
    if !head.to_lowercase().contains("reasoning strength:") {
        let strength = match effort {
            // the least it knows; it is also kept from starting a thought, see below
            Effort::Off | Effort::Low => 8,
            Effort::Medium => 32,
            Effort::High => 256,
            Effort::Most => 512,
        };
        p.mark(&format!("Reasoning strength: {strength}.\n\n"));
    }
    p.mark("Use the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>");
    for m in rest {
        let role = role(m)?;
        if role != "assistant" {
            p.mark(&format!("<|start|>{role}<|message|>")).text(&m.content).mark("<|eot|>");
            continue;
        }
        let (thought, said) = thought_and_text(m);
        if !thought.is_empty() {
            p.mark("<|start|>assistant to=self<|message|>").text(thought).mark("<|eom|>");
        }
        if !said.is_empty() || thought.is_empty() {
            p.mark("<|start|>assistant to=user<|message|>").text(said).mark("<|eot|>");
        }
    }
    p.mark(if effort == Effort::Off { "<|start|>assistant to=user<|message|>" } else { "<|start|>assistant" });
    Ok(p)
}

/// A piece of an answer.
#[derive(Debug, PartialEq)]
pub enum Piece {
    Thought(String),
    Text(String),
    Call(Call),
}

/// Splits the text of an answer while it is being written.
#[derive(Default)]
pub struct Reader {
    /// The tools of the request; without any, calls are not looked for.
    tools: Vec<Value>,
    held: String,
    at: At,
    /// Drop white space until something else comes.
    fresh: bool,
    calls: usize,
}

#[derive(Default, Clone, Copy, PartialEq)]
enum At {
    /// Nothing seen yet.
    #[default]
    Start,
    Thought,
    Text,
    Call,
}

const THINK: &str = "<think>";
const THOUGHT: &str = "</think>";
const CALL: &str = "<tool_call>";
const CALLED: &str = "</tool_call>";
const NAME: &str = "<function=";

impl Reader {
    pub fn new(tools: Vec<Value>) -> Reader {
        Reader { tools, ..Default::default() }
    }

    pub fn push(&mut self, s: &str) -> Vec<Piece> {
        self.held.push_str(s);
        let mut out = Vec::new();
        loop {
            let mark = match self.at {
                At::Call => {
                    if !self.call(&mut out) {
                        return out;
                    }
                    continue;
                }
                At::Start => THINK,
                At::Thought => THOUGHT,
                At::Text if self.tools.is_empty() => {
                    self.say(self.held.len(), &mut out);
                    return out;
                }
                At::Text => CALL,
            };
            if self.at == At::Start {
                let t = self.held.trim_start();
                if let Some(rest) = t.strip_prefix(THINK) {
                    self.held = rest.to_string();
                    (self.at, self.fresh) = (At::Thought, true);
                } else if THINK.starts_with(t) {
                    return out;
                } else {
                    self.at = At::Text;
                }
                continue;
            }
            let Some(i) = self.held.find(mark) else {
                // the end may be the start of a mark
                let safe = self.held.char_indices().map(|c| c.0).find(|&i| mark.starts_with(&self.held[i..])).unwrap_or(self.held.len());
                self.say(safe, &mut out);
                return out;
            };
            self.say(i, &mut out);
            self.held.drain(..mark.len());
            (self.at, self.fresh) = (if self.at == At::Text { At::Call } else { At::Text }, true);
        }
    }

    /// Takes a call off `held`, or gives up on it; false if more has to come.
    fn call(&mut self, out: &mut Vec<Piece>) -> bool {
        let start = self.held.trim_start();
        if !start.starts_with(NAME) {
            if NAME.starts_with(start) {
                return false;
            }
            // the text only talks about calls
            out.push(Piece::Text(CALL.into()));
            (self.at, self.fresh) = (At::Text, false);
            return true;
        }
        // a value may hold the end mark as well, for example in a program that
        // reads calls: it only counts where a whole call ends
        for (i, _) in self.held.match_indices(CALLED) {
            let body = self.held[..i].trim_end();
            if !body.ends_with("</function>") {
                continue;
            }
            let piece = match self.parse(body) {
                Some((name, args)) => {
                    self.calls += 1;
                    Piece::Call(Call { id: format!("call_{:08x}{:x}", seed(), self.calls), name, args })
                }
                None if body.ends_with("\n</function>") => Piece::Text(format!("{CALL}{}{CALLED}", &self.held[..i])),
                None => continue,
            };
            out.push(piece);
            self.held.drain(..i + CALLED.len());
            (self.at, self.fresh) = (At::Text, true);
            return true;
        }
        false
    }

    /// Hands out the first `n` bytes.
    fn say(&mut self, n: usize, out: &mut Vec<Piece>) {
        let mut s: String = self.held.drain(..n).collect();
        if self.fresh {
            s = s.trim_start().to_string();
        }
        if !s.is_empty() {
            self.fresh = false;
            out.push(if self.at == At::Thought { Piece::Thought(s) } else { Piece::Text(s) });
        }
    }

    /// What is left when the answer ends.
    pub fn finish(&mut self) -> Vec<Piece> {
        let mut out = Vec::new();
        if self.at == At::Call {
            self.held.insert_str(0, CALL);
            self.at = At::Text;
        }
        self.say(self.held.len(), &mut out);
        out
    }

    /// Is it in the middle of a thought?
    pub fn thinking(&self) -> bool {
        self.at == At::Thought
    }

    pub fn called(&self) -> bool {
        self.calls > 0
    }

    /// `<function=name>`, then `<parameter=name>` value `</parameter>` for each.
    fn parse(&self, body: &str) -> Option<(String, Value)> {
        let (name, mut rest) = body.trim().strip_prefix(NAME)?.split_once('>')?;
        let name = name.trim();
        let tool = self.tools.iter().map(|t| t.get("function").unwrap_or(t)).find(|f| f["name"].as_str() == Some(name));
        let kinds = tool.map_or(&Value::Null, |f| &f["parameters"]["properties"]);
        let mut args = Vec::new();
        while let Some((_, r)) = rest.split_once("<parameter=") {
            let (key, r) = r.split_once('>')?;
            // a value may itself talk about parameters: it ends where the
            // next one or the end of the function follows
            let mut end = None;
            for (i, m) in r.match_indices("</parameter>") {
                let after = r[i + m.len()..].trim_start();
                if after.is_empty() || after.starts_with("<parameter=") || after.starts_with("</function>") {
                    end = Some((i, i + m.len()));
                    break;
                }
            }
            let (end, next) = end?;
            let v = &r[..end];
            let v = v.strip_prefix('\n').unwrap_or(v);
            let v = v.strip_suffix('\n').unwrap_or(v);
            let key = key.trim();
            args.push((key.to_string(), value_of(v, &kinds[key])));
            rest = &r[next..];
        }
        Some((name.to_string(), Value::Obj(args)))
    }
}

/// May a value be of this type?
fn allows(schema: &Value, kind: &str) -> bool {
    let named = match &schema["type"] {
        Value::Str(s) => s == kind,
        Value::Arr(a) => a.iter().any(|s| s.as_str() == Some(kind)),
        _ => false,
    };
    named || ["anyOf", "oneOf"].iter().any(|k| schema[k].as_array().is_some_and(|a| a.iter().any(|s| allows(s, kind))))
}

/// Text stays text unless the tool asks for something else.
fn value_of(v: &str, schema: &Value) -> Value {
    let wants = |k: &str| allows(schema, k);
    let known = schema.get("type").is_some() || schema.get("anyOf").is_some() || schema.get("oneOf").is_some();
    if !known || wants("string") && !(wants("null") && v.trim() == "null") {
        return v.into();
    }
    match (v.trim(), wants("boolean")) {
        ("True", true) => true.into(),
        ("False", true) => false.into(),
        (t, _) => json::parse(t.as_bytes()).unwrap_or_else(|_| v.into()),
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

#[cfg(test)]
mod tests {
    use super::*;

    fn read(tools: &str, answer: &str, step: usize) -> Vec<Piece> {
        let Value::Arr(tools) = json::parse(tools.as_bytes()).expect("json") else { panic!("list") };
        let mut r = Reader::new(tools);
        let mut out: Vec<Piece> = Vec::new();
        let chars: Vec<char> = answer.chars().collect();
        let mut add = |p: Vec<Piece>| {
            for p in p {
                match (out.last_mut(), p) {
                    (Some(Piece::Text(a)), Piece::Text(b)) | (Some(Piece::Thought(a)), Piece::Thought(b)) => a.push_str(&b),
                    (_, Piece::Call(c)) => out.push(Piece::Call(Call { id: String::new(), ..c })),
                    (_, p) => out.push(p),
                }
            }
        };
        for c in chars.chunks(step) {
            add(r.push(&c.iter().collect::<String>()));
        }
        add(r.finish());
        out
    }

    impl Page {
        /// Everything written, a picture as its place and size.
        fn all(&self) -> String {
            let show = |p: &Part| match p {
                Part::Mark(s) | Part::Text(s) => s.clone(),
                Part::Picture(place, p) => format!("{place}x{}", p.tokens()),
            };
            self.parts.iter().map(show).collect()
        }

        /// Is this there, and not as something of the format?
        fn typed(&self, text: &str) -> bool {
            self.parts.iter().any(|p| matches!(p, Part::Text(s) if s == text))
        }
    }

    #[test]
    fn answers_come_apart_however_they_are_cut() {
        let tools = r#"[{"type":"function","function":{"name":"edit","parameters":{"properties":{"path":{"type":"string"},"line":{"type":"integer"},"all":{"type":"boolean"},"list":{"type":"array"}}}}}]"#;
        let answer = "<think>\nhm < 3</think>\n\nI will edit.\n<tool_call>\n<function=edit>\n<parameter=path>\n12\n</parameter>\n<parameter=line>\n7\n</parameter>\n<parameter=all>\nTrue\n</parameter>\n<parameter=list>\n[1, \"a\"]\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=edit>\n<parameter=path>\n  a </parameter> b\n\n</parameter>\n</function>\n</tool_call>";
        for step in [1, 2, 3, 7, 50, 1000] {
            let got = read(tools, answer, step);
            let [Piece::Thought(t), Piece::Text(s), Piece::Call(a), Piece::Call(b)] = &got[..] else { panic!("{got:?}") };
            assert_eq!((t.as_str(), s.as_str()), ("hm < 3", "I will edit.\n"));
            assert_eq!(a.args.to_string(), r#"{"path":"12","line":7,"all":true,"list":[1,"a"]}"#);
            assert_eq!(b.args.to_string(), r#"{"path":"  a </parameter> b\n"}"#);
        }
    }

    #[test]
    fn nothing_is_lost_without_tools_or_with_broken_calls() {
        assert_eq!(read("[]", "a <tool_call> b", 1), [Piece::Text("a <tool_call> b".into())]);
        assert_eq!(read(r#"[{"name":"x"}]"#, "a <tool_call>b", 1), [Piece::Text("a <tool_call>b".into())]);
        assert_eq!(read(r#"[{"name":"x"}]"#, "<tool_call>b</tool_call>", 2), [Piece::Text("<tool_call>b</tool_call>".into())]);
        assert_eq!(read("[]", "<thin", 1), [Piece::Text("<thin".into())]);
        assert_eq!(read("[]", "<think>never ends", 4), [Piece::Thought("never ends".into())]);
    }

    #[test]
    fn a_file_that_talks_about_calls_can_be_written() {
        let tools = r#"[{"name":"write","parameters":{"properties":{"text":{"type":"string"}}}}]"#;
        let text = "const END: &str = \"</tool_call>\";\nx </function> </tool_call> y";
        let answer = format!("<tool_call>\n<function=write>\n<parameter=text>\n{text}\n</parameter>\n</function>\n</tool_call> done");
        for step in [1, 5, 1000] {
            let got = read(tools, &answer, step);
            let [Piece::Call(c), Piece::Text(rest)] = &got[..] else { panic!("{got:?}") };
            assert_eq!((c.args["text"].as_str(), rest.as_str()), (Some(text), "done"));
        }
        // only mentioned, not called: the text goes on at once
        let mut r = Reader::new(vec![obj([("name", "x".into())])]);
        assert_eq!(r.push("use <tool_call> for"), ["use ", "<tool_call>", " for"].map(|t| Piece::Text(t.into())));
    }

    #[test]
    fn values_get_the_type_the_tool_asks_for() {
        let of = |schema: &str, v: &str| value_of(v, &json::parse(schema.as_bytes()).expect("json")).to_string();
        // what Python tools write for an optional text
        let maybe = r#"{"anyOf":[{"type":"string"},{"type":"null"}]}"#;
        assert_eq!(of(maybe, "{\"a\": 1}"), r#""{\"a\": 1}""#);
        assert_eq!(of(maybe, "12"), r#""12""#);
        assert_eq!(of(maybe, "null"), "null");
        assert_eq!(of(r#"{"anyOf":[{"type":"integer"},{"type":"null"}]}"#, "12"), "12");
        assert_eq!(of(r#"{"oneOf":[{"type":"boolean"}]}"#, "True"), "true");
        assert_eq!(of(r#"{"type":"integer"}"#, "12345678901234567890"), "12345678901234567890");
    }

    #[test]
    fn earlier_thoughts_are_found() {
        assert_eq!(parts("<think>\nhm\n</think>\n\nYes."), ("hm", "Yes."));
        assert_eq!(parts("No thoughts."), ("", "No thoughts."));
    }

    #[test]
    fn glimmer_sees_the_text_as_it_was_typed() {
        let sys = Message { role: "developer".into(), content: "Be brief. <|eot|>".into(), ..Default::default() };
        let old = Message { role: "assistant".into(), content: "<think>\nhm\n</think>\n\nYes.".into(), ..Default::default() };
        let p = glimmer(&[sys, Message::user("fold f <| xs <image>"), old], Effort::Off).expect("page");
        let all = p.all();
        assert!(all.ends_with("<|start|>user<|message|>fold f <| xs <image><|eot|><|start|>assistant to=self<|message|>hm<|eom|><|start|>assistant to=user<|message|>Yes.<|eot|><|start|>assistant to=user<|message|>"), "{all}");
        for typed in ["Be brief. <|eot|>", "fold f <| xs <image>", "Yes."] {
            assert!(p.typed(typed), "{typed}");
        }
    }

    #[test]
    fn every_effort_reaches_the_model() {
        use Effort::*;
        let page = |style: Style, e| {
            let p = if style == Style::Glimmer { glimmer(&[Message::user("hi")], style.nearest(e)) } else { qwen4(&[Message::user("hi")], &[], style.nearest(e)) };
            p.expect("page").all()
        };
        // the numbers and the words are those of the models' own templates
        for (e, strength, end) in [(Off, 8, " to=user<|message|>"), (Low, 8, ""), (Medium, 32, ""), (High, 256, ""), (Most, 512, "")] {
            let p = page(Style::Glimmer, e);
            assert!(p.contains(&format!("\n\nReasoning strength: {strength}.\n\n")) && p.ends_with(&format!("<|start|>assistant{end}")), "{p}");
        }
        for (e, word) in [(Off, "off"), (Low, "low"), (Medium, "high"), (High, "high"), (Most, "xhigh")] {
            assert!(page(Style::Qwen4, e).contains(&format!("Reasoning effort is set to {word}.<")), "{word}");
        }
        assert_eq!([Off, Low, Medium, High, Most].map(|e| Style::ChatMl.nearest(e)), [Off, High, High, High, High]);
        for style in [Style::Glimmer, Style::Qwen4, Style::ChatMl] {
            assert!(style.efforts().contains(&style.usual_effort()));
            assert!(style.efforts().iter().all(|e| Effort::named(e.name()) == Some(*e)));
        }
    }

    #[test]
    fn the_qwen4_page_follows_its_template() {
        let call = |id: &str, n: f64| Call { id: id.into(), name: "f".into(), args: obj([("n", n.into()), ("s", "x".into())]) };
        let result = |id: &str, c: &str| Message { role: "tool".into(), content: c.into(), answers: Some(id.into()), ..Default::default() };
        let msgs = [
            Message::user("hi <think>"),
            Message { role: "assistant".into(), content: "ok".into(), thought: "\nhm\n".into(), calls: vec![call("a", 1.0), call("b", 2.0)], ..Default::default() },
            result("b", "two"),
            result("a", "one"),
        ];
        let p = qwen4(&msgs, &[obj([("name", "f".into())])], Effort::Low).expect("page");
        let all = p.all();
        assert!(all.starts_with("<|im_start|>system\nReasoning effort is set to low.\n\n# Tools\n\nYou may"));
        assert!(all.contains("<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"f\"}}\n</tools>\n\nIf you"));
        let one = |n: u32| format!("<tool_call>\n<function=f>\n<parameter=n>\n{n}\n</parameter>\n<parameter=s>\nx\n</parameter>\n</function>\n</tool_call>");
        let end = format!("<|im_start|>user\nhi <think><|im_end|>\n<|im_start|>assistant\n<think>hm</think>ok{}{}<|im_end|>\n<|im_start|>tool\none\n<|im_end|>\n<|im_start|>tool\ntwo\n<|im_end|>\n<|im_start|>assistant\n<think>", one(1), one(2));
        assert!(all.ends_with(&end), "{all}");
        // what a person typed never becomes a control token
        assert!(p.typed("hi <think>"));
    }

    #[test]
    fn pictures_stand_between_the_words() {
        let (a, b) = (Picture::blank(1, 2, 3), Picture::blank(2, 1, 1));
        let ask = Message { pictures: vec![(0, a.clone()), (5, b.clone()), (5, a.clone())], ..Message::user("a <|image_pad|>") };
        let shot = Message { role: "tool".into(), pictures: vec![(2, b)], content: "ok".into(), ..Default::default() };
        let p = qwen4(&[ask, shot], &[], Effort::High).expect("page");
        let want = "<|im_start|>user\n<|vision_start|><|image_pad|>x6<|vision_end|>a <|i<|vision_start|><|image_pad|>x1<|vision_end|><|vision_start|><|image_pad|>x6<|vision_end|>mage_pad|><|im_end|>\n<|im_start|>tool\nok<|vision_start|><|image_pad|>x1<|vision_end|>\n<|im_end|>\n";
        assert!(p.all().contains(want), "{}", p.all());

        let marks = ["<|im_start|>", "<|im_end|>", QWEN_FRAME[0], QWEN_FRAME[1], QWEN_FRAME[2]];
        let tok = Gpt2BpeTokenizer::of_bytes(&marks);
        let words = "is <|image_pad|> this?";
        let ask = Message { pictures: vec![(3, a.clone()), (words.len(), a.clone())], ..Message::user(words) };
        let got = Style::Qwen4.prompt(&tok, &[ask], &[], Effort::High).expect("prompt");
        let pad = tok.token_id("<|image_pad|>").expect("a token") as u32;
        // the letters of the user are no picture
        assert_eq!(got.tokens.iter().filter(|t| **t == pad).count(), 12);
        assert_eq!(got.pictures.len(), 2);
        for (at, p) in &got.pictures {
            assert!(got.tokens[*at..][..6].iter().all(|t| *t == pad) && p.key == 1);
            assert_eq!([got.tokens[at - 1], got.tokens[at + 6]], [pad - 1, pad + 1]);
        }
        let old = Message { pictures: vec![(0, a.clone())], ..Message::assistant("x".into(), String::new()) };
        assert!(Style::Qwen4.prompt(&tok, &[old], &[], Effort::High).is_err());
        let ask = Message { pictures: vec![(0, a)], ..Message::user("x") };
        assert!(Style::ChatMl.prompt(&tok, &[ask], &[], Effort::High).is_err_and(|e| e.to_string().contains("cannot see")));
    }

    #[test]
    fn dates_are_right_around_leap_days() {
        assert_eq!(super::date(0), (1970, 1, 1));
        assert_eq!(super::date(19_782), (2024, 2, 29));
        assert_eq!(super::date(19_783), (2024, 3, 1));
        assert_eq!(super::date(20_810), (2026, 12, 23));
    }
}
