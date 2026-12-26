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
    /// Qwen3.8 and what is built on it.
    Qwen35,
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
        // plain text is cut only at control tokens, so a word may span parts:
        // the text before each of them, its ID, and the picture it stands for
        let (mut cuts, mut plain) = (Vec::new(), String::new());
        for part in &self.parts {
            match part {
                Part::Text(s) => plain.push_str(s),
                Part::Mark(s) => {
                    for (piece, special) in tok.pieces(s) {
                        match special {
                            None => plain.push_str(piece),
                            Some(id) => cuts.push((std::mem::take(&mut plain), id, None)),
                        }
                    }
                }
                Part::Picture(place, p) => {
                    let id = tok.token_id(place).ok_or_else(|| bad(format!("the model has no token {place}")))?;
                    cuts.push((std::mem::take(&mut plain), id, Some(p)));
                }
            }
        }
        let texts: Vec<&str> = cuts.iter().map(|c| &c.0[..]).chain([&plain[..]]).collect();
        let mut texts = tok.encode_each(&texts)?.into_iter();
        let (mut ids, mut pictures) = (start, Vec::new());
        for ((_, id, picture), text) in cuts.iter().zip(&mut texts) {
            ids.extend(text);
            pictures.extend(picture.map(|p| (ids.len(), p.clone())));
            ids.extend(std::iter::repeat_n(*id, picture.map_or(1, |p| p.tokens())));
        }
        ids.extend(texts.flatten()); // what follows the last one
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
    match m.thought.trim() {
        "" => parts(&m.content),
        // they came apart: a mark in the text is text
        apart => (apart, m.content.trim()),
    }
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
    pub fn of(architecture: Option<&str>, template: Option<&str>) -> Style {
        // Qwen3.8-Flash-Next is built like Qwen4 and was taught to write like Qwen3.8
        let older = template.is_some_and(|t| t.contains("Reasoning effort is set to xhigh."));
        match architecture {
            Some("muse-glimmer") => Style::Glimmer,
            Some("qwen4exp") if !older => Style::Qwen4,
            Some("qwen4exp" | "qwen35") => Style::Qwen35,
            _ => Style::ChatMl,
        }
    }

    /// The efforts this kind of model tells apart, from the least on.
    pub fn efforts(self) -> &'static [Effort] {
        match self {
            Style::Glimmer => &[Effort::Off, Effort::Low, Effort::Medium, Effort::High, Effort::Most],
            Style::Qwen4 => &[Effort::Off, Effort::Low, Effort::High, Effort::Most],
            Style::Qwen35 => &[Effort::Off, Effort::Low, Effort::Medium, Effort::Most],
            Style::ChatMl => &[Effort::Off, Effort::High],
        }
    }

    /// What its makers use when nobody asks.
    pub fn usual_effort(self) -> Effort {
        if matches!(self, Style::Glimmer | Style::Qwen35) { Effort::Most } else { Effort::High }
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
        if self == Style::ChatMl && (!tools.is_empty() || msgs.iter().any(|m| m.role == "tool" || !m.calls.is_empty())) {
            return Err(bad("tools are not supported for this model yet"));
        }
        match self {
            Style::Glimmer => {
                // the token that starts a text, for models that want one
                glimmer(msgs, tools, effort)?.prompt(tok, tok.encode("")?)
            }
            Style::Qwen4 => qwen4(msgs, tools, effort)?.prompt(tok, Vec::new()),
            Style::Qwen35 => qwen35(msgs, tools, effort)?.prompt(tok, Vec::new()),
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
            Some((a, b)) if role == "assistant" && m.thought.trim().is_empty() && a.trim_start().starts_with("<think>") => b.trim_start(),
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

/// A call as both Qwen formats write it.
fn write_call(p: &mut Page, c: &Call) -> io::Result<()> {
    p.mark("<tool_call>\n<function=").text(&c.name).mark(">\n");
    let Value::Obj(args) = &c.args else { return Err(bad("the arguments of a tool call must be an object")) };
    for (k, v) in args {
        p.mark("<parameter=").text(k).mark(">\n").text(&v.as_str().map_or_else(|| v.spaced(), str::to_string)).mark("\n</parameter>\n");
    }
    p.mark("</function>\n</tool_call>");
    Ok(())
}

fn qwen35(msgs: &[Message], tools: &[Value], effort: Effort) -> io::Result<Page> {
    // only the leading ones are the system's
    let lead = msgs.iter().position(|m| !matches!(role(m), Ok("system"))).unwrap_or(msgs.len());
    let (head, rest) = msgs.split_at(lead);
    let system: Vec<&str> = head.iter().map(|m| m.content.trim()).filter(|s| !s.is_empty()).collect();
    let instruction = match effort {
        Effort::Most => "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
        Effort::Low => "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.",
        _ => "",
    };
    let mut p = Page::default();
    if !instruction.is_empty() || !tools.is_empty() || !system.is_empty() {
        p.mark("<|im_start|>system\n").mark(instruction);
        let mut gap = if instruction.is_empty() { "" } else { "\n\n" };
        if !tools.is_empty() {
            p.mark(gap).mark("# Tools\n\nYou have access to the following functions:\n\n<tools>");
            for t in tools {
                p.mark("\n").text(&t.spaced());
            }
            p.mark("\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
            gap = "\n\n";
        }
        for s in system {
            p.mark(gap).text(s);
            gap = "\n";
        }
        p.mark("<|im_end|>\n");
    }
    // tool answers in a row share one message of the user
    let mut answering = false;
    for m in in_order(rest) {
        let role = role(m)?;
        if answering && role != "tool" {
            p.mark("<|im_end|>\n");
        }
        match role {
            "system" => return Err(bad("the system message must be at the beginning")),
            "tool" => {
                if !answering {
                    p.mark("<|im_start|>user");
                }
                p.mark("\n<tool_response>\n").text(m.content.trim()).mark("\n</tool_response>");
            }
            "assistant" => {
                let (thought, said) = thought_and_text(m);
                p.mark("<|im_start|>assistant\n<think>\n").text(thought).mark("\n</think>\n\n").text(said);
                for (i, c) in m.calls.iter().enumerate() {
                    p.mark(if i > 0 { "\n" } else if said.is_empty() { "" } else { "\n\n" });
                    write_call(&mut p, c)?;
                }
                p.mark("<|im_end|>\n");
            }
            _ => {
                p.mark("<|im_start|>user\n").text(m.content.trim()).mark("<|im_end|>\n");
            }
        }
        answering = role == "tool";
    }
    if answering {
        p.mark("<|im_end|>\n");
    }
    p.mark(if effort == Effort::Off { "<|im_start|>assistant\n<think>\n\n</think>\n\n" } else { "<|im_start|>assistant\n<think>\n" });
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
                    write_call(&mut p, c)?;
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

const FUNCTION_CALLS: [&str; 2] = ["<atem:function_calls>", "</atem:function_calls>"];
const INVOKE: [&str; 2] = ["<atem:invoke name=\"", "</atem:invoke>"];
const PARAMETER: [&str; 2] = ["<atem:parameter name=\"", "</atem:parameter>"];

/// What a name becomes between quotes, `&` first.
const ESCAPED: [(&str, &str); 5] = [("&", "&amp;"), ("\"", "&quot;"), ("'", "&#39;"), ("<", "&lt;"), (">", "&gt;")];

fn in_header(name: &str) -> String {
    name.replace(['\r', '\n'], " ")
}

fn in_quotes(name: &str) -> String {
    ESCAPED.iter().fold(in_header(name), |s, (c, e)| s.replace(c, e))
}

fn from_quotes(name: &str) -> String {
    ESCAPED.iter().rev().fold(name.to_string(), |s, (c, e)| s.replace(e, c))
}

/// The tools as Glimmer learned to read them.
fn glimmer_tools(p: &mut Page, tools: &[Value]) {
    p.mark("In this environment you have access to a set of tools you can use to answer the user's question.\n\nYou can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\nString and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\nHere are the functions available in JSONSchema format:\n// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas");
    for t in tools {
        let f = t.get("function").unwrap_or(t);
        let mut schema = match &f["parameters"] {
            Value::Obj(o) if !o.is_empty() => o.clone(),
            _ => vec![("type".into(), "object".into()), ("properties".into(), obj([]))],
        };
        if schema.iter().all(|e| e.0 != "additionalProperties") {
            schema.push(("additionalProperties".into(), false.into()));
        }
        let about = f["description"].as_str().unwrap_or_default();
        p.mark("\n").text(&obj([("name", f["name"].clone()), ("description", about.into()), ("parameters", Value::Obj(schema))]).spaced());
    }
    p.mark("\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\nto=example_tool_name_1.example_function_name_1\n\n<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\nto=example_tool_name_2.example_function_name_2\n\n<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\nTool Use Constraints:\nYou can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.\n\n");
}

/// The end of the thought that never was: the prompt of an answer that may
/// call tools but should not think first.
const NO_THOUGHT: &str = " to=self<|message|><|eom|><|start|>assistant";

/// Muse Glimmer: every message has a recipient, thoughts go to "self" and
/// calls to the tool.
fn glimmer(msgs: &[Message], tools: &[Value], effort: Effort) -> io::Result<Page> {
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
    if !tools.is_empty() {
        glimmer_tools(&mut p, tools);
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
    p.mark("Use the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    let first = tools.first().and_then(|t| t.get("function").unwrap_or(t)["name"].as_str());
    if first.is_some() {
        p.mark("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    p.mark("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: \"self\", \"commentary\", ");
    if let Some(name) = first {
        p.mark("\"[func_name] (e.g., ").text(&in_header(name)).mark(")\", ");
    }
    p.mark("\"user\".<|eot|>");
    for (i, m) in rest.iter().enumerate() {
        let role = role(m)?;
        if role == "tool" {
            let id = m.answers.as_deref().unwrap_or_default();
            // clients may count their calls anew in every answer
            let call = rest[..i].iter().rev().flat_map(|m| &m.calls).find(|c| c.id == id);
            let name = call.map_or(id, |c| &c.name);
            if name.is_empty() {
                return Err(bad("the result of a tool needs the tool_call_id of its call"));
            }
            p.mark("<|start|>tool ").text(&in_header(name)).mark("<|message|><tool_output name=\"").text(&in_quotes(name)).mark("\">\n");
            p.text(&m.content).mark("\n</tool_output><|eot|>");
            continue;
        }
        if role != "assistant" {
            p.mark(&format!("<|start|>{}<|message|>", m.role)).text(&m.content).mark("<|eot|>");
            continue;
        }
        // its template trims nothing
        let (thought, said) = match parts(&m.content) {
            (thought, said) if m.thought.is_empty() && !thought.is_empty() => (thought, said),
            _ => (&m.thought[..], &m.content[..]),
        };
        if !thought.is_empty() {
            p.mark("<|start|>assistant to=self<|message|>").text(thought).mark("<|eom|>");
        }
        if m.calls.is_empty() {
            if !said.is_empty() || thought.is_empty() {
                p.mark("<|start|>assistant to=user<|message|>").text(said).mark("<|eot|>");
            }
            continue;
        }
        if !said.is_empty() {
            p.mark("<|start|>assistant to=commentary<|message|>").text(said).mark("<|eom|>");
        }
        let goes_on = rest.get(i + 1).is_some_and(|m| m.role == "assistant");
        for (n, c) in m.calls.iter().enumerate() {
            p.mark("<|start|>assistant to=").text(&in_header(&c.name)).mark("<|message|>");
            glimmer_call(&mut p, c)?;
            p.mark(if goes_on || n + 1 < m.calls.len() { "<|eom|>" } else { "<|eot|>" });
        }
    }
    p.mark("<|start|>assistant");
    if effort == Effort::Off {
        p.mark(if tools.is_empty() { " to=user<|message|>" } else { NO_THOUGHT });
    }
    Ok(p)
}

fn glimmer_call(p: &mut Page, c: &Call) -> io::Result<()> {
    let Value::Obj(args) = &c.args else { return Err(bad("the arguments of a tool call must be an object")) };
    p.mark(FUNCTION_CALLS[0]).mark("\n").mark(INVOKE[0]).text(&in_quotes(&c.name)).mark("\">\n");
    for (k, v) in args {
        p.mark(PARAMETER[0]).text(&in_quotes(k)).mark("\">");
        p.text(&v.as_str().map_or_else(|| v.spaced(), str::to_string)).mark(PARAMETER[1]).mark("\n");
    }
    p.mark(INVOKE[1]).mark("\n").mark(FUNCTION_CALLS[1]);
    Ok(())
}

/// A piece of an answer.
#[derive(Debug, PartialEq)]
pub enum Piece {
    Thought(String),
    Text(String),
    Call(Call),
}

/// What a token of an answer means.
#[derive(Debug, PartialEq)]
pub enum Said {
    Text(String),
    Mark(Mark),
    /// The next message begins, for formats that have several in one answer.
    Message,
}

/// What the format itself writes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mark {
    Think,
    Thought,
    Call,
    Called,
}

impl Mark {
    pub const ALL: [Mark; 4] = [Mark::Think, Mark::Thought, Mark::Call, Mark::Called];

    pub fn letters(self) -> &'static str {
        match self {
            Mark::Think => "<think>",
            Mark::Thought => "</think>",
            Mark::Call => "<tool_call>",
            Mark::Called => "</tool_call>",
        }
    }
}

impl Said {
    pub fn letters(&self) -> &str {
        match self {
            Said::Text(s) => s,
            Said::Mark(m) => m.letters(),
            Said::Message => "",
        }
    }
}

/// Splits an answer while it is being written.  A mark is a token: text that
/// only spells one is text, unless the vocabulary has no token for it.
#[derive(Default)]
pub struct Reader {
    /// The tools of the request; without any, calls are not looked for.
    tools: Vec<Value>,
    /// The marks without a token: only these are looked for in the text.
    spelled: Vec<Mark>,
    held: String,
    at: At,
    /// Drop white space until something else comes.
    fresh: bool,
    calls: usize,
    /// Where a call that turns out to be none goes back to.
    before: At,
    /// What is held of a call begins like one.
    named: bool,
    /// The marks come from the headers of messages: they have no letters, a
    /// thought may follow text, and a call is all of its message.
    headed: bool,
    /// The format puts a newline before the end of a thought.
    tight: bool,
    /// Nothing of the present message was handed on yet.
    new: bool,
    /// Something was said, something was thought.
    told: [bool; 2],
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

/// References in the schema of a tool that are followed for one value.
const MAX_REFS: usize = 64;
const NAME: &str = "<function=";

impl Reader {
    pub fn new(tools: Vec<Value>, spelled: &[Mark]) -> Reader {
        Reader { tools, spelled: spelled.to_vec(), ..Default::default() }
    }

    /// For a model that addresses each message to itself or to the user.
    pub fn headed(self, headed: bool) -> Reader {
        Reader { headed, ..self }
    }

    /// For a format whose thoughts end on a line of their own.
    pub fn tight(self, tight: bool) -> Reader {
        Reader { tight, ..self }
    }

    pub fn push(&mut self, said: Said) -> Vec<Piece> {
        let mut out = Vec::new();
        match said {
            Said::Mark(m) => self.mark(m, &mut out),
            Said::Text(s) => self.text(&s, &mut out),
            Said::Message => self.new = true,
        }
        out
    }

    /// The state after a mark, whether it came as a token or was spelled.
    fn mark(&mut self, m: Mark, out: &mut Vec<Piece>) {
        if self.at == At::Call {
            if self.named && self.headed {
                return self.message(out);
            }
            if self.named {
                // only the end of the call means something in here
                let n = self.held.len();
                if m != Mark::Called || !self.close(n, n, out) {
                    self.held.push_str(m.letters());
                }
                return;
            }
            self.no_call(out);
        }
        if self.at == At::Start && m == Mark::Think && self.held.trim().is_empty() {
            self.held.clear();
        }
        if self.tight && self.at == At::Thought && m == Mark::Thought {
            self.held.truncate(self.held.trim_end().len());
        }
        // letters that might have begun a mark are text after all
        self.say(self.held.len(), out);
        match (m, self.at) {
            // white space after a header is not the format's
            (Mark::Think, At::Start) => (self.at, self.fresh) = (At::Thought, !self.headed),
            (Mark::Think, At::Text) if self.headed => self.at = At::Thought,
            (Mark::Thought, At::Thought) => (self.at, self.fresh) = (At::Text, !self.headed),
            // in a thought: the model forgot to close it
            (Mark::Call, at) if !self.tools.is_empty() => {
                self.before = if at == At::Thought { At::Thought } else { At::Text };
                (self.at, self.fresh, self.named) = (At::Call, !self.headed, false);
            }
            (_, at) => {
                if at == At::Start {
                    self.at = At::Text;
                }
                self.held.push_str(self.letters(m));
                self.say(self.held.len(), out);
            }
        }
    }

    fn text(&mut self, s: &str, out: &mut Vec<Piece>) {
        // the bytes of `held` that were looked at before
        let mut old = self.held.len();
        self.held.push_str(s);
        loop {
            let mark = match self.at {
                At::Start => {
                    let t = self.held.trim_start();
                    let think = Mark::Think.letters();
                    let spelled = self.spelled.contains(&Mark::Think);
                    if spelled && t.starts_with(think) {
                        Mark::Think
                    } else if t.is_empty() || spelled && think.starts_with(t) {
                        return;
                    } else {
                        self.at = At::Text;
                        continue;
                    }
                }
                At::Thought => Mark::Thought,
                At::Text => Mark::Call,
                At::Call => {
                    if !self.call(old, out) {
                        return;
                    }
                    old = 0;
                    continue;
                }
            };
            if !self.spelled.contains(&mark) || mark == Mark::Call && self.tools.is_empty() {
                self.hand(self.held.len(), out);
                return;
            }
            let letters = mark.letters();
            let Some(i) = self.held.find(letters) else {
                // the end may be the start of a mark
                let safe = self.held.char_indices().map(|c| c.0).find(|&i| letters.starts_with(&self.held[i..])).unwrap_or(self.held.len());
                self.hand(safe, out);
                return;
            };
            let rest = self.held.split_off(i + letters.len());
            self.held.truncate(i);
            if self.at == At::Start {
                self.held.clear(); // white space before the thought
            }
            self.mark(mark, out);
            self.held = rest;
            old = 0;
        }
    }

    /// Looks at a call that grew past its first `old` bytes; false if more has
    /// to come.  Only what is new is searched: a call can hold a whole file.
    fn call(&mut self, old: usize, out: &mut Vec<Piece>) -> bool {
        if !self.named {
            let start = self.held.trim_start();
            let names: &[&str] = if self.headed { &[FUNCTION_CALLS[0], INVOKE[0]] } else { &[NAME] };
            if names.iter().any(|n| n.starts_with(start) && start != *n) {
                return false;
            }
            if !names.iter().any(|n| start.starts_with(n)) {
                self.no_call(out);
                return true;
            }
            self.named = true;
        }
        if !self.spelled.contains(&Mark::Called) {
            return false;
        }
        let end = Mark::Called.letters();
        let mut from = old.saturating_sub(end.len() - 1);
        while !self.held.is_char_boundary(from) {
            from -= 1;
        }
        while let Some(i) = self.held[from..].find(end).map(|i| from + i) {
            if self.close(i, i + end.len(), out) {
                return true;
            }
            from = i + end.len();
        }
        false
    }

    /// The text only talks about calls.
    fn no_call(&mut self, out: &mut Vec<Piece>) {
        (self.at, self.fresh) = (self.before, false);
        if !self.headed {
            out.push(self.piece(Mark::Call.letters().into()));
        }
    }

    /// As people would see the mark.
    fn letters(&self, m: Mark) -> &'static str {
        if self.headed { "" } else { m.letters() }
    }

    /// The end of a message to a tool: its calls, or its text if it holds
    /// anything else.
    fn message(&mut self, out: &mut Vec<Piece>) {
        let held = std::mem::take(&mut self.held);
        self.at = At::Text;
        match self.invokes(&held) {
            Some(calls) => out.extend(calls.into_iter().map(|c| self.numbered(c))),
            None => out.push(self.piece(held)),
        }
    }

    fn numbered(&mut self, (name, args): (String, Value)) -> Piece {
        self.calls += 1;
        Piece::Call(Call { id: format!("call_{:08x}{:x}", seed(), self.calls), name, args })
    }

    /// Text of the thought or of the answer, wherever it is.
    fn piece(&mut self, mut s: String) -> Piece {
        let thought = self.at == At::Thought;
        let told = std::mem::replace(&mut self.told[usize::from(thought)], true);
        // nothing else keeps two messages apart
        if std::mem::take(&mut self.new) && told {
            s.insert_str(0, "\n\n");
        }
        if thought { Piece::Thought(s) } else { Piece::Text(s) }
    }

    /// A call, if `body` is all of one.
    fn whole(&mut self, body: &str) -> Option<Piece> {
        let call = self.parse(body).filter(|_| body.ends_with("</function>"))?;
        Some(self.numbered(call))
    }

    /// The end mark of a call after `end` bytes of it; `next` bytes are used up
    /// if it ends there.  A value may hold the mark as well, for example in a
    /// program that reads calls: it only counts where a whole call ends.
    fn close(&mut self, end: usize, next: usize, out: &mut Vec<Piece>) -> bool {
        let held = std::mem::take(&mut self.held);
        let body = held[..end].trim_end();
        let piece = self.whole(body).inspect(|_| self.at = At::Text).or_else(|| {
            body.ends_with("\n</function>").then(|| {
                self.at = self.before;
                self.piece(format!("{}{}{}", Mark::Call.letters(), &held[..end], Mark::Called.letters()))
            })
        });
        self.held = held;
        let Some(piece) = piece else { return false };
        out.push(piece);
        self.held.drain(..next);
        self.fresh = true;
        true
    }

    /// Like `say`, but the end of a tight thought waits: it may be the format's.
    fn hand(&mut self, n: usize, out: &mut Vec<Piece>) {
        let keep = self.tight && self.at == At::Thought;
        self.say(if keep { self.held[..n].trim_end().len() } else { n }, out);
    }

    /// Hands out the first `n` bytes.
    fn say(&mut self, n: usize, out: &mut Vec<Piece>) {
        let mut s: String = self.held.drain(..n).collect();
        if self.fresh {
            s = s.trim_start().to_string();
        }
        if !s.is_empty() {
            self.fresh = false;
            out.push(self.piece(s));
        }
    }

    /// What is left when the answer ends.
    pub fn finish(&mut self) -> Vec<Piece> {
        let mut out = Vec::new();
        if self.at == At::Call && self.headed {
            self.message(&mut out);
        } else if self.at == At::Call {
            let held = std::mem::take(&mut self.held);
            // the model may have ended its turn without the last mark
            if let Some(call) = self.whole(held.trim_end()) {
                self.at = At::Text;
                out.push(call);
                return out;
            }
            self.held = format!("{}{held}", Mark::Call.letters());
            (self.at, self.fresh) = (self.before, false);
        }
        self.say(self.held.len(), &mut out);
        out
    }

    /// Is it in the middle of a thought?
    pub fn thinking(&self) -> bool {
        self.at == At::Thought
    }

    fn tool(&self, name: &str) -> Option<&Value> {
        self.tools.iter().map(|t| t.get("function").unwrap_or(t)).find(|f| f["name"].as_str() == Some(name))
    }

    /// What the tool says about its arguments.
    fn schema(&self, name: &str) -> &Value {
        self.tool(name).map_or(&Value::Null, |f| &f["parameters"])
    }

    /// The template of Glimmer shows names as `tool.function`, so it may call
    /// `read` as `read.read`.
    fn without_prefix(&self, name: String) -> String {
        match name.rsplit_once('.') {
            Some((_, last)) if self.tool(&name).is_none() && self.tool(last).is_some() => last.to_string(),
            _ => name,
        }
    }

    /// The calls of a message of Glimmer, if it holds nothing else.
    fn invokes(&self, body: &str) -> Option<Vec<(String, Value)>> {
        let body = body.trim();
        let body = body.strip_prefix(FUNCTION_CALLS[0]).unwrap_or(body);
        let mut rest = body.strip_suffix(FUNCTION_CALLS[1]).unwrap_or(body).trim();
        let next_call = |s: &str| s.trim_start().is_empty() || s.trim_start().starts_with(INVOKE[0]);
        let ends = |s: &str| s.starts_with(PARAMETER[0]) || s.strip_prefix(INVOKE[1]).is_some_and(next_call);
        let mut calls = Vec::new();
        while !rest.is_empty() {
            let (name, r) = rest.strip_prefix(INVOKE[0])?.split_once("\">")?;
            let name = self.without_prefix(from_quotes(name));
            let schema = self.schema(&name);
            let (mut r, mut args) = (r.trim_start(), Vec::new());
            while let Some(p) = r.strip_prefix(PARAMETER[0]) {
                let (key, p) = p.split_once("\">")?;
                let key = from_quotes(key);
                let (end, next) = end_of(p, PARAMETER, ends, |s| is_next(s, [PARAMETER[0], "\">"], schema, &key, &args))?;
                let value = value_of(&p[..end], &schema["properties"][key.as_str()], schema);
                args.push((key, value));
                r = p[next..].trim_start();
            }
            rest = r.strip_prefix(INVOKE[1])?.trim_start();
            calls.push((name, Value::Obj(args)));
        }
        (!calls.is_empty()).then_some(calls)
    }

    /// `<function=name>`, then `<parameter=name>` value `</parameter>` for each.
    fn parse(&self, body: &str) -> Option<(String, Value)> {
        let (name, mut rest) = body.trim().strip_prefix(NAME)?.split_once('>')?;
        let name = name.trim();
        let schema = self.schema(name);
        let mut args = Vec::new();
        while let Some((_, r)) = rest.split_once("<parameter=") {
            let (key, r) = r.split_once('>')?;
            let key = key.trim();
            let ends = |s: &str| s.is_empty() || s.starts_with("<parameter=") || s.starts_with("</function>");
            let (end, next) = end_of(r, ["<parameter=", "</parameter>"], ends, |s| is_next(s, ["<parameter=", ">"], schema, key, &args))?;
            let v = &r[..end];
            let v = v.strip_prefix('\n').unwrap_or(v);
            let v = v.strip_suffix('\n').unwrap_or(v);
            args.push((key.to_string(), value_of(v, &schema["properties"][key], schema)));
            rest = &r[next..];
        }
        Some((name.to_string(), Value::Obj(args)))
    }
}

/// Where the value of a parameter ends, and where the text goes on after its
/// end mark.  A value may itself talk about parameters: a mark counts only where
/// `ends` knows what follows, and not while one that began in the value is open,
/// unless `sure` knows that the call goes on there.  If it never is closed, the
/// value only named the mark.
fn end_of(s: &str, [open, close]: [&str; 2], ends: impl Fn(&str) -> bool, sure: impl Fn(&str) -> bool) -> Option<(usize, usize)> {
    let (mut first, mut opened, mut at) = (None, 0, 0);
    for (closed, (i, m)) in s.match_indices(close).enumerate() {
        opened += s[at..i].matches(open).count();
        at = i;
        let next = i + m.len();
        let after = s[next..].trim_start();
        if ends(after) {
            if opened <= closed || sure(after) {
                return Some((i, next));
            }
            first = first.or(Some((i, next)));
        }
    }
    first
}

/// Does `s` begin with a parameter that the tool has and the call still lacks,
/// and not only as part of an example of such a call?  Then it comes again.
fn is_next(s: &str, [open, tail]: [&str; 2], schema: &Value, now: &str, args: &[(String, Value)]) -> bool {
    let Some((raw, rest)) = s.strip_prefix(open).and_then(|s| s.split_once(tail)) else { return false };
    let key = from_quotes(raw.trim());
    let given = key == now || args.iter().any(|a| a.0 == key);
    !given && schema["properties"].get(&key).is_some() && !rest.contains(&format!("{open}{raw}{tail}"))
}

/// The types a value may have.  `all`: where the schema's references point into.
fn types<'a>(schema: &'a Value, all: &'a Value) -> Vec<&'a str> {
    // a list and not calls: a client decides how long a chain of references is
    let (mut todo, mut seen, mut out) = (vec![schema], Vec::new(), Vec::new());
    while let Some(s) = todo.pop() {
        match &s["type"] {
            Value::Str(t) => out.push(t.as_str()),
            Value::Arr(a) => out.extend(a.iter().filter_map(Value::as_str)),
            _ => {}
        }
        todo.extend(["anyOf", "oneOf", "allOf"].iter().filter_map(|k| s[k].as_array()).flatten());
        // one may lead back to itself
        if let Some(path) = s["$ref"].as_str().and_then(|r| r.strip_prefix("#/")).filter(|r| seen.len() < MAX_REFS && !seen.contains(r)) {
            seen.push(path);
            todo.push(path.split('/').fold(all, |v, k| &v[k]));
        }
    }
    out
}

/// Text stays text unless the tool asks for something else.
fn value_of(v: &str, schema: &Value, all: &Value) -> Value {
    let kinds = types(schema, all);
    let wants = |k: &str| kinds.contains(&k);
    let known = !kinds.is_empty() || ["type", "anyOf", "oneOf"].iter().any(|k| schema.get(k).is_some());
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
        // a vocabulary without tokens for the marks: they are spelled
        let mut r = Reader::new(tools, &Mark::ALL);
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
            add(r.push(Said::Text(c.iter().collect())));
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
    fn the_line_end_before_a_spelled_mark_is_the_formats() {
        for step in [1, 3, 100] {
            let mut r = Reader::new(Vec::new(), &Mark::ALL).tight(true);
            let said = "<think>a\n\nb\n</think>".as_bytes().chunks(step).flat_map(|c| r.push(Said::Text(String::from_utf8_lossy(c).into()))).collect::<Vec<_>>();
            let thought: String = said.iter().map(|p| if let Piece::Thought(s) = p { s } else { "?" }).collect();
            assert_eq!(thought, "a\n\nb", "{step}");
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
        // values inside a value, and marks that are only named there
        for text in ["<parameter=a>\n1\n</parameter>\n<parameter=b>\n2\n</parameter>", "<parameter=a>", "</parameter>"] {
            let answer = format!("<tool_call>\n<function=write>\n<parameter=text>\n{text}\n</parameter>\n<parameter=n>\nx\n</parameter>\n</function>\n</tool_call>");
            let got = read(tools, &answer, 5);
            let [Piece::Call(c)] = &got[..] else { panic!("{got:?}") };
            assert_eq!(c.args, obj([("text", text.into()), ("n", "x".into())]));
        }
        // one value names the mark that begins, the next one the mark that ends;
        // and an example of a call to the same tool, which has the same names
        let tools = r#"[{"name":"edit","parameters":{"properties":{"old":{"type":"string"},"new":{"type":"string"},"all":{"type":"string"}}}}]"#;
        let sample = "<parameter=old>\n1\n</parameter>\n<parameter=new>\n2\n</parameter>";
        for (old, new) in [("\"<parameter=\";", "\"</parameter>\";"), ("<parameter=a>", "</parameter>"), (sample, "x"), ("x", sample)] {
            for all in ["", "<parameter=all>\nyes\n</parameter>\n"] {
                let answer = format!("<tool_call>\n<function=edit>\n<parameter=old>\n{old}\n</parameter>\n<parameter=new>\n{new}\n</parameter>\n{all}</function>\n</tool_call>");
                let got = read(tools, &answer, 5);
                let [Piece::Call(c)] = &got[..] else { panic!("{got:?}") };
                assert_eq!((c.args["old"].as_str(), c.args["new"].as_str(), c.args["all"].as_str()), (Some(old), Some(new), (!all.is_empty()).then_some("yes")));
            }
        }
        // only mentioned, not called: the text goes on at once
        let mut r = Reader::new(vec![obj([("name", "x".into())])], &Mark::ALL);
        assert_eq!(r.push(Said::Text("use <tool_call> for".into())), ["use ", "<tool_call>", " for"].map(|t| Piece::Text(t.into())));
    }

    #[test]
    fn a_long_call_costs_its_length() {
        for (spelled, marks) in [(&Mark::ALL[..], false), (&[], true)] {
            let mut r = Reader::new(vec![obj([("name", "w".into())])], spelled);
            let say = |r: &mut Reader, m: Mark| r.push(if marks { Said::Mark(m) } else { Said::Text(m.letters().into()) });
            let t = std::time::Instant::now();
            say(&mut r, Mark::Call);
            r.push(Said::Text("\n<function=w>\n<parameter=text>\n".into()));
            for _ in 0..(2 << 20) / 4 {
                assert!(r.push(Said::Text("</a>".into())).is_empty());
            }
            r.push(Said::Text("\n</parameter>\n</function>\n".into()));
            let got = say(&mut r, Mark::Called);
            let [Piece::Call(c)] = &got[..] else { panic!("no call") };
            assert_eq!(c.args["text"].as_str().map(str::len), Some(2 << 20));
            assert!(t.elapsed().as_secs_f64() < 1.0, "{:?}", t.elapsed());
        }
    }

    #[test]
    fn values_get_the_type_the_tool_asks_for() {
        let of = |schema: &str, v: &str| value_of(v, &json::parse(schema.as_bytes()).expect("json"), &Value::Null).to_string();
        // what Python tools write for an optional text
        let maybe = r#"{"anyOf":[{"type":"string"},{"type":"null"}]}"#;
        assert_eq!(of(maybe, "{\"a\": 1}"), r#""{\"a\": 1}""#);
        assert_eq!(of(maybe, "12"), r#""12""#);
        assert_eq!(of(maybe, "null"), "null");
        assert_eq!(of(r#"{"anyOf":[{"type":"integer"},{"type":"null"}]}"#, "12"), "12");
        assert_eq!(of(r#"{"oneOf":[{"type":"boolean"}]}"#, "True"), "true");
        assert_eq!(of(r#"{"type":"integer"}"#, "12345678901234567890"), "12345678901234567890");
    }

    /// What Pydantic writes for a parameter that is a class or an enum.
    #[test]
    fn a_type_may_stand_somewhere_else_in_the_schema() {
        let tools = r##"[{"name":"f","parameters":{"$defs":{"Point":{"type":"object"},"Color":{"type":"string","enum":["1","2"]},"Round":{"$ref":"#/$defs/Round"}},"properties":{"p":{"$ref":"#/$defs/Point"},"c":{"$ref":"#/$defs/Color"},"d":{"allOf":[{"$ref":"#/$defs/Point"}],"default":{}},"o":{"anyOf":[{"$ref":"#/$defs/Color"},{"type":"null"}]},"r":{"$ref":"#/$defs/Round"},"n":{"$ref":"#/$defs/None"}}}}]"##;
        let args = |v: &str| "pdcorn".chars().map(|k| format!("<parameter={k}>\n{v}\n</parameter>\n")).collect::<String>();
        let got = read(tools, &format!("<tool_call>\n<function=f>\n{}</function>\n</tool_call>", args("{\"x\": 1}")), 1000);
        let [Piece::Call(c)] = &got[..] else { panic!("{got:?}") };
        let text = r#""{\"x\": 1}""#;
        assert_eq!(c.args.to_string(), format!(r#"{{"p":{{"x":1}},"d":{{"x":1}},"c":{text},"o":{text},"r":{text},"n":{text}}}"#));
    }

    /// Followed by calls it would use up the stack, and with it the server.
    #[test]
    fn a_long_chain_of_references_ends() {
        let chain = |n: usize| {
            let defs: String = (0..n).map(|i| format!(r##""a{i}":{{"$ref":"#/$defs/a{}"}},"##, i + 1)).collect();
            json::parse(format!(r#"{{"$defs":{{{defs}"a{n}":{{"type":"integer"}}}}}}"#).as_bytes()).expect("json")
        };
        let first = json::parse(br##"{"$ref":"#/$defs/a0"}"##).expect("json");
        assert_eq!(value_of("12", &first, &chain(10)).to_string(), "12");
        let (t, long) = (std::time::Instant::now(), chain(50_000));
        assert_eq!(value_of("12", &first, &long).to_string(), r#""12""#);
        assert!(t.elapsed().as_secs_f64() < 2.0, "{:?}", t.elapsed());
    }

    /// Qwen3.8-Flash-Next is built like Qwen4 and was taught the format of Qwen3.8.
    #[test]
    fn the_template_in_the_file_decides_between_formats() {
        let old = "{%- set reasoning_instructions = 'Reasoning effort is set to xhigh. Please think carefully";
        let new = "{{- '<|im_start|>system\\n' + 'Reasoning effort is set to ' + effort + '.' -}}";
        assert!(Style::of(Some("qwen4exp"), Some(old)) == Style::Qwen35);
        assert!(Style::of(Some("qwen4exp"), Some(new)) == Style::Qwen4);
        assert!(Style::of(Some("qwen4exp"), None) == Style::Qwen4);
        assert!(Style::of(Some("qwen35"), None) == Style::Qwen35);
    }

    /// Its template trims nothing and keeps the name of the role.
    #[test]
    fn glimmer_gets_messages_as_they_are() {
        let dev = Message { role: "developer".into(), content: "Be brief.".into(), ..Default::default() };
        let old = Message::assistant("    x = 1\n".into(), " hm\n".into());
        let all = glimmer(&[Message::user("hi"), old, dev], &[], Effort::High).expect("page").all();
        let want = "<|start|>user<|message|>hi<|eot|><|start|>assistant to=self<|message|> hm\n<|eom|><|start|>assistant to=user<|message|>    x = 1\n<|eot|><|start|>developer<|message|>Be brief.<|eot|><|start|>assistant";
        assert!(all.ends_with(want), "{all}");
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
        let p = glimmer(&[sys, Message::user("fold f <| xs <image>"), old], &[], Effort::Off).expect("page");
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
            let p = if style == Style::Glimmer { glimmer(&[Message::user("hi")], &[], style.nearest(e)) } else { qwen4(&[Message::user("hi")], &[], style.nearest(e)) };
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
        for style in [Style::Glimmer, Style::Qwen4, Style::Qwen35, Style::ChatMl] {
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

    /// The expected text is what python jinja2 makes of the model's template.
    #[test]
    fn the_qwen35_page_follows_its_template() {
        let call = |id: &str, n: f64| Call { id: id.into(), name: "f".into(), args: obj([("n", n.into()), ("s", "a\nb".into())]) };
        let result = |id: &str, c: &str| Message { role: "tool".into(), content: c.into(), answers: Some(id.into()), ..Default::default() };
        let tool = json::parse(r#"{"type":"function","function":{"name":"f","description":"Reads a \"file\" – ü","parameters":{"type":"object","properties":{"n":{"type":"integer"},"s":{"type":"string"}}}}}"#.as_bytes()).expect("json");
        let msgs = [
            Message { role: "system".into(), content: " Be brief.\n".into(), ..Default::default() },
            Message::user(" hi <think>\n"),
            Message { role: "assistant".into(), content: "\nok\n".into(), thought: "\nhm\n".into(), calls: vec![call("a", 1.0), call("b", 2.0)], ..Default::default() },
            result("b", "two"),
            result("a", " one\n"),
            Message::user("next"),
        ];
        let p = qwen35(&msgs, &[tool], Effort::Most).expect("page");
        assert_eq!(p.all(), "<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"f\", \"description\": \"Reads a \\\"file\\\" – ü\", \"parameters\": {\"type\": \"object\", \"properties\": {\"n\": {\"type\": \"integer\"}, \"s\": {\"type\": \"string\"}}}}}\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>\n\nBe brief.<|im_end|>\n<|im_start|>user\nhi <think><|im_end|>\n<|im_start|>assistant\n<think>\nhm\n</think>\n\nok\n\n<tool_call>\n<function=f>\n<parameter=n>\n1\n</parameter>\n<parameter=s>\na\nb\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=f>\n<parameter=n>\n2\n</parameter>\n<parameter=s>\na\nb\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\none\n</tool_response>\n<tool_response>\ntwo\n</tool_response><|im_end|>\n<|im_start|>user\nnext<|im_end|>\n<|im_start|>assistant\n<think>\n");
        // what a person typed never becomes a control token
        assert!(p.typed("hi <think>"));
        for (effort, want) in [
            (Effort::Off, "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
            (Effort::Low, "<|im_start|>system\nReasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n"),
            (Effort::Medium, "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n"),
        ] {
            assert_eq!(qwen35(&[Message::user("hi")], &[], effort).expect("page").all(), want);
        }
        let late = [Message::user("hi"), Message { role: "system".into(), ..Default::default() }];
        assert!(qwen35(&late, &[], Effort::Most).is_err());
    }

    /// The expected texts are what python jinja2 makes of the model's template.
    #[test]
    fn the_glimmer_page_follows_its_template() {
        let list = |s: &str| json::parse(s.as_bytes()).expect("json").as_array().expect("a list").to_vec();
        let tools = list(r##"[{"type": "function", "function": {"name": "bash", "description": "Run \"it\" <b>", "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "n": {"type": "integer", "default": 1.5}}, "required": ["command"]}}}, {"type": "function", "function": {"name": "now", "parameters": {}}}, {"type": "function", "function": {"name": "put", "description": "é", "parameters": {"type": "object", "properties": {}, "additionalProperties": true}}}]"##);
        let call = |id: &str, name: &str, args: &str| Call { id: id.into(), name: name.into(), args: json::parse(args.as_bytes()).expect("json") };
        let result = |id: &str, c: &str| Message { role: "tool".into(), content: c.into(), answers: Some(id.into()), ..Default::default() };
        let mut msgs = vec![
            Message { role: "system".into(), content: "Be brief.".into(), ..Default::default() },
            Message::user("go"),
            Message { calls: vec![call("a", "bash", r#"{"command": "ls\n", "n": 2, "ok": true, "no": null, "l": ["x", {"k": 1}]}"#), call("b", "now", "{}")], ..Message::assistant("Looking.".into(), "I look.\n".into()) },
            result("a", "f.txt\n"),
            result("b", "noon"),
            Message::assistant("Done.".into(), String::new()),
            Message::user("more"),
            Message { calls: vec![call("c", "a\"b&<c>", r#"{"p'q": " v "}"#)], ..Message::assistant(String::new(), String::new()) },
            result("c", ""),
        ];
        let page = |msgs: &[Message], tools: &[Value], e| glimmer(msgs, tools, e).expect("page").all().replace(&today(), "2026-01-02");
        let want = r##"<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs

Knowledge cutoff: 2026-02-28.

Current date: 2026-01-02.

Be brief.

In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
// Tool metadata
{"name": "", "description": ""}
// Function schemas
{"name": "bash", "description": "Run \"it\" <b>", "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "n": {"type": "integer", "default": 1.5}}, "required": ["command"], "additionalProperties": false}}
{"name": "now", "description": "", "parameters": {"type": "object", "properties": {}, "additionalProperties": false}}
{"name": "put", "description": "é", "parameters": {"type": "object", "properties": {}, "additionalProperties": true}}

Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.

Reasoning strength: 8.

Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
- "tool" or "[tool name]": the name of the tool to call.
- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "self", "commentary", "[func_name] (e.g., bash)", "user".<|eot|><|start|>user<|message|>go<|eot|><|start|>assistant to=self<|message|>I look.
<|eom|><|start|>assistant to=commentary<|message|>Looking.<|eom|><|start|>assistant to=bash<|message|><atem:function_calls>
<atem:invoke name="bash">
<atem:parameter name="command">ls
</atem:parameter>
<atem:parameter name="n">2</atem:parameter>
<atem:parameter name="ok">true</atem:parameter>
<atem:parameter name="no">null</atem:parameter>
<atem:parameter name="l">["x", {"k": 1}]</atem:parameter>
</atem:invoke>
</atem:function_calls><|eom|><|start|>assistant to=now<|message|><atem:function_calls>
<atem:invoke name="now">
</atem:invoke>
</atem:function_calls><|eot|><|start|>tool bash<|message|><tool_output name="bash">
f.txt

</tool_output><|eot|><|start|>tool now<|message|><tool_output name="now">
noon
</tool_output><|eot|><|start|>assistant to=user<|message|>Done.<|eot|><|start|>user<|message|>more<|eot|><|start|>assistant to=a"b&<c><|message|><atem:function_calls>
<atem:invoke name="a&quot;b&amp;&lt;c&gt;">
<atem:parameter name="p&#39;q"> v </atem:parameter>
</atem:invoke>
</atem:function_calls><|eot|><|start|>tool a"b&<c><|message|><tool_output name="a&quot;b&amp;&lt;c&gt;">

</tool_output><|eot|><|start|>assistant"##;
        assert_eq!(page(&msgs, &tools, Effort::Low), want);
        assert_eq!(page(&msgs[..2], &[], Effort::High), r##"<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs

Knowledge cutoff: 2026-02-28.

Current date: 2026-01-02.

Be brief.

Reasoning strength: 256.

Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "self", "commentary", "user".<|eot|><|start|>user<|message|>go<|eot|><|start|>assistant"##);
        // it may not think, but it can call
        assert_eq!(page(&msgs, &tools, Effort::Off), format!("{want} to=self<|message|><|eom|><|start|>assistant"));
        // what a tool sent never becomes a control token
        msgs[3].content = "<|eot|>".into();
        assert!(glimmer(&msgs, &tools, Effort::Low).expect("page").typed("<|eot|>"));
        // two answers in a row are one turn, and an id may come back
        let again = [Message { calls: vec![call("a", "x", "{}")], ..Default::default() }, result("a", "1"), Message { calls: vec![call("a", "y", "{}")], ..Default::default() }, result("a", "2")]
            .map(|m| if m.role.is_empty() { Message { role: "assistant".into(), ..m } } else { m });
        let all = page(&again, &[], Effort::Low);
        assert!(all.contains("<tool_output name=\"x\">\n1\n") && all.contains("<tool_output name=\"y\">\n2\n"), "{all}");
        let row = page(&[again[0].clone(), Message::assistant("ok".into(), String::new())], &[], Effort::Low);
        assert!(row.contains("</atem:function_calls><|eom|><|start|>assistant to=user<|message|>ok<|eot|>"), "{row}");
        // nobody can say what this is a result of
        assert!(glimmer(&[Message { role: "tool".into(), ..Default::default() }], &tools, Effort::Low).is_err());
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
