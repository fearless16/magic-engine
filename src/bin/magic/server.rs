//! OpenAI-compatible HTTP server on the standard library.
//!
//!   POST /v1/chat/completions   (stream or not)
//!   POST /v1/completions        (stream or not)
//!   GET  /v1/models             (also /v1/models/<name>)
//!   GET  /health
//!   GET  /metrics              (Prometheus, the names of llama.cpp)

use std::cell::{Cell, RefCell};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::chat::{Call, Effort, Message, Piece, Reader, Said};
use crate::decode::{Prompt, Stats};
use crate::image;
use crate::json::{self, Value, obj};
use crate::log;
use crate::mem;
use crate::model::Saved;
use crate::rows::{Sampling, seed};
use crate::session::{Session, Usual, Words};
use crate::vision::{Picture, Shelf};

const MAX_CONNECTIONS: usize = 64;
/// How often a client is looked at while there is nothing to send.
const TICK: Duration = Duration::from_millis(200);
/// The longest a stream says nothing.  A long prompt or a file inside a tool
/// call takes longer, and clients and proxies give up on a silent connection.
const QUIET: Duration = Duration::from_secs(5);
/// How long a refused client may take to read why.
const LINGER: Duration = Duration::from_secs(2);
/// How long nobody has asked for anything when the chat is written to the disk.
const IDLE: Duration = Duration::from_secs(2);
/// The line above and below a note that a client shows as a thought.  llama-swap
/// draws the same one while it starts us.
const RULE: &str = "\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}";
/// How the text of a note begins: ours, and llama-swap's.
const OURS: &str = "magic is reading the chat:";
const SWAP: &str = "llama-swap loading model:";

struct App {
    model: String,
    session: Mutex<Session>,
    /// The last answer ended in an error of the engine.
    broken: AtomicBool,
    /// Outside the session, so nobody waits for the GPU to turn text into tokens.
    words: Words,
    ctx: usize,
    usual: Usual,
    /// How long a prompt is read before a client is told, if `usual.progress`.
    note_after: Duration,
    /// Opens pictures, if the model can see any.
    shelf: Option<Arc<Shelf>>,
    /// When it was loaded.
    since: u64,
    ids: AtomicU64,
    open: AtomicUsize,
    /// Bytes of the request bodies that are held right now.
    air: AtomicU64,
    meter: Mutex<Meter>,
    /// Turns that have ended, and how many of them the disk knows about.
    turns: AtomicU64,
    kept: AtomicU64,
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// An HTTP status, a word for programs if there is one, a text for people, and
/// the setting that is wrong if it is one.
struct Fail(u16, Option<&'static str>, String, Option<&'static str>);

impl From<io::Error> for Fail {
    fn from(e: io::Error) -> Self {
        Fail(if e.kind() == io::ErrorKind::InvalidInput { 400 } else { 500 }, None, e.to_string(), None)
    }
}

impl Fail {
    fn body(&self) -> Value {
        let kind = if self.0 < 500 { "invalid_request_error" } else { "server_error" };
        obj([("error", obj([("message", self.2.as_str().into()), ("type", kind.into()), ("param", self.3.map_or(Value::Null, Value::from)), ("code", self.1.map_or(Value::Null, Value::from))]))])
    }
}

fn bad(m: impl Into<String>) -> Fail {
    Fail(400, None, m.into(), None)
}

/// The setting `name` of a request cannot be used.
fn wrong(name: &'static str, m: impl Into<String>) -> Fail {
    Fail(400, None, m.into(), Some(name))
}

/// Clients shorten the conversation when they meet this word.
fn too_long(prompt: &str, ctx: usize) -> Fail {
    Fail(400, Some("context_length_exceeded"), format!("the prompt has {prompt} tokens, but the maximum context length is {ctx} tokens"), None)
}

/// A whole answer.  Nothing can be done for a client that does not take it, and
/// a second answer after half of the first would only confuse it.
fn reply(s: &mut TcpStream, code: u16, body: &Value) {
    send(s, code, "application/json", &body.to_string());
}

fn send(s: &mut TcpStream, code: u16, kind: &str, b: &str) {
    let why = match code {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    };
    let _ = s.write_all(format!("HTTP/1.1 {code} {why}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len()).as_bytes());
}

/// Refuses a request that may not have been read to its end.  Closing now would
/// reset the connection, and the client would lose the answer.
fn refuse(s: &mut TcpStream, f: &Fail) {
    reply(s, f.0, &f.body());
    let _ = s.shutdown(Shutdown::Write);
    let (end, mut rest) = (Instant::now() + LINGER, vec![0; 64 << 10]);
    loop {
        let left = end.saturating_duration_since(Instant::now());
        // no time at all would mean without a limit
        if left.is_zero() || s.set_read_timeout(Some(left)).is_err() || !matches!(s.read(&mut rest), Ok(1..)) {
            return;
        }
    }
}

/// The bytes of one request among those of all that are held now.  They are
/// given back when it is dropped.
struct Air<'a> {
    all: &'a AtomicU64,
    /// What all of them may hold together.
    most: u64,
    held: u64,
}

impl<'a> Air<'a> {
    fn new(all: &'a AtomicU64, most: u64) -> Air<'a> {
        Air { all, most, held: 0 }
    }

    /// Would `more` bytes fit if no other request were here?
    fn alone(&self, more: u64) -> Result<(), Fail> {
        if more > self.most - self.held { Err(too_large(self.most)) } else { Ok(()) }
    }

    fn take(&mut self, more: u64) -> Result<(), Fail> {
        self.alone(more)?;
        let fits = |all: u64| all.checked_add(more).filter(|all| *all <= self.most);
        self.all.fetch_update(Relaxed, Relaxed, fits).map_err(|_| Fail(503, None, "other large requests fill the memory; try again".into(), None))?;
        self.held += more;
        Ok(())
    }
}

impl Drop for Air<'_> {
    fn drop(&mut self) {
        self.all.fetch_sub(self.held, Relaxed);
    }
}

struct Request<'a> {
    method: String,
    path: String,
    body: Vec<u8>,
    /// Counts the body until the request is dropped.
    air: Air<'a>,
}

fn too_large(most: u64) -> Fail {
    Fail(413, None, format!("the request is larger than the {} MB there is room for", most >> 20), None)
}

/// Memory for the values of a JSON text, on top of its letters, at most.  Two
/// letters can be a value, and running out of memory would end the server.
fn values(json: &[u8]) -> u64 {
    let (mut n, mut text, mut skip) = (1, false, false);
    for b in json {
        match b {
            _ if skip => skip = false,
            b'\\' if text => skip = true,
            b'"' => text = !text,
            b',' | b'[' | b'{' if !text => n += 1,
            _ => {}
        }
    }
    // a list of one value takes room for four, each with a name in an object
    n * 4 * size_of::<(String, Value)>() as u64
}

/// A line of a request.  Headers may hold bytes that are not UTF-8.
fn line(r: &mut impl BufRead) -> Result<String, Fail> {
    let mut l = Vec::new();
    let n = r.take(64 << 10).read_until(b'\n', &mut l).map_err(|_| bad("unreadable request"))?;
    // what follows would look like a line of its own
    if n == 64 << 10 && !l.ends_with(b"\n") {
        return Err(bad("a line of the request is too long"));
    }
    Ok(String::from_utf8_lossy(&l).trim_end().to_string())
}

/// The next `n` bytes of a request.  The body grows with what has really come,
/// so a length that is only announced takes no memory, from us or from others.
fn receive(r: &mut impl BufRead, mut n: usize, body: &mut Vec<u8>, air: &mut Air) -> Result<(), Fail> {
    while n > 0 {
        let got = r.fill_buf().map_err(|_| bad("request ended early"))?;
        let k = got.len().min(n);
        if k == 0 {
            return Err(bad("request ended early"));
        }
        air.take(k as u64)?;
        body.extend_from_slice(&got[..k]);
        r.consume(k);
        n -= k;
    }
    Ok(())
}

/// A body whose length was not known when it was sent: pieces, each after its
/// size, up to an empty one.
fn chunks(r: &mut impl BufRead, air: &mut Air) -> Result<Vec<u8>, Fail> {
    let early = |_| bad("request ended early");
    let mut body = Vec::new();
    loop {
        let l = line(r)?;
        let size = l.split(';').next().unwrap_or("").trim();
        // from_str_radix would take a sign as well
        let digits = !size.is_empty() && size.bytes().all(|b| b.is_ascii_hexdigit());
        let size = usize::from_str_radix(size, 16).ok().filter(|_| digits).ok_or_else(|| bad("bad size of a chunk"))?;
        air.alone(size as u64)?;
        if size == 0 {
            break;
        }
        receive(r, size, &mut body, air)?;
        let mut end = [0; 2];
        r.read_exact(&mut end).map_err(early)?;
        if end != *b"\r\n" {
            return Err(bad("a chunk is longer than its size"));
        }
    }
    // more headers may follow, up to an empty line
    for _ in 0..100 {
        if line(r)?.is_empty() {
            return Ok(body);
        }
    }
    Err(bad("too many headers"))
}

fn read_request<'a>(s: &mut TcpStream, mut air: Air<'a>) -> Result<Request<'a>, Fail> {
    let mut r = BufReader::with_capacity(64 << 10, s.try_clone()?);
    let first = line(&mut r)?;
    let mut w = first.split_whitespace();
    let (Some(method), Some(path)) = (w.next(), w.next()) else { return Err(bad("not an HTTP request")) };
    let (mut len, mut pieces, mut go_on) = (0usize, false, false);
    for i in 0.. {
        let h = line(&mut r)?;
        if h.is_empty() {
            break;
        }
        if i > 100 {
            return Err(bad("too many headers"));
        }
        if let Some((k, v)) = h.split_once(':') {
            match k.to_ascii_lowercase().as_str() {
                "content-length" => len = v.trim().parse().map_err(|_| bad("bad Content-Length"))?,
                "transfer-encoding" if v.trim().eq_ignore_ascii_case("chunked") => pieces = true,
                "transfer-encoding" => return Err(bad("the only Transfer-Encoding here is chunked")),
                "expect" => go_on = true,
                _ => {}
            }
        }
    }
    air.alone(len as u64)?;
    if go_on {
        s.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
    }
    let body = if pieces {
        chunks(&mut r, &mut air)?
    } else {
        let mut body = Vec::new();
        receive(&mut r, len, &mut body, &mut air)?;
        body
    };
    Ok(Request { method: method.into(), path: path.split('?').next().unwrap_or("").into(), body, air })
}

/// The picture of an `image_url` part.
fn picture(shelf: Option<&Shelf>, part: &Value) -> Result<Arc<Picture>, Fail> {
    let shelf = shelf.ok_or_else(|| bad("this model cannot see pictures"))?;
    let address = &part["image_url"];
    let address = address["url"].as_str().or_else(|| address.as_str()).ok_or_else(|| bad("an image_url part has no url"))?;
    let unread = |e: io::Error| Fail(400, Some("invalid_image"), e.to_string(), None);
    // whatever goes wrong in here is the fault of the picture
    shelf.open(&image::from_address(address).map_err(unread)?).map_err(unread)
}

/// Pictures, each with the byte of the text it comes before.
type Placed = Vec<(usize, Arc<Picture>)>;

/// Message content is a string or a list of texts and pictures.
fn content(v: &Value, open: &mut impl FnMut(&Value) -> Result<Arc<Picture>, Fail>) -> Result<(String, Placed), Fail> {
    let (mut text, mut pictures) = (String::new(), Vec::new());
    match v {
        Value::Str(s) => text.clone_from(s),
        Value::Null => {}
        Value::Arr(parts) => {
            for p in parts {
                if let Some(s) = p["text"].as_str() {
                    text.push_str(s);
                } else if p.get("image_url").is_some() {
                    pictures.push((text.len(), open(p)?));
                } else {
                    return Err(bad(format!("content of the type {} is not supported: send text or image_url", p["type"])));
                }
            }
        }
        _ => return Err(bad("message content must be text or a list of parts")),
    }
    Ok((text, pictures))
}

/// The thoughts of an earlier answer: a text, or a list of texts.
fn thought(m: &Value, name: &'static str) -> Result<Option<String>, Fail> {
    let part = |p: &Value| p.as_str().or_else(|| p["text"].as_str()).map(str::to_string);
    setting(m, name, "text or a list of text parts", |v| match v {
        Value::Arr(a) => a.iter().map(part).collect(),
        v => v.as_str().map(str::to_string),
    })
}

/// What follows the note that `t` begins with, if it begins with one.
fn after_note(t: &str) -> Option<&str> {
    let rule = |l: &str| l.chars().count() >= 3 && l.chars().all(|c| c == '\u{2501}');
    let (first, mut rest) = t.split_once('\n')?;
    if !rule(first) || !(rest.starts_with(SWAP) || rest.starts_with(OURS)) {
        return None;
    }
    while let Some((line, next)) = rest.split_once('\n') {
        if rule(line) {
            // the white space that belongs to the note, and no more
            return Some(next.strip_prefix(" \n").unwrap_or(next));
        }
        rest = next;
    }
    // the answer was broken off while the client waited
    Some("")
}

/// Notes are shown as thoughts, so a client sends them back as thoughts.  The
/// model never said them, and with them its text would not be known again.
fn without_notes(mut thought: String) -> String {
    let mut rest = thought.as_str();
    while let Some(next) = after_note(rest) {
        rest = next;
    }
    let cut = thought.len() - rest.len();
    thought.drain(..cut);
    thought
}

/// One message of the request.
fn message(m: &Value, open: &mut impl FnMut(&Value) -> Result<Arc<Picture>, Fail>) -> Result<Message, Fail> {
    let text = |k: &str| m[k].as_str().map(str::to_string);
    let calls = setting(m, "tool_calls", "a list", Value::as_array)?.unwrap_or_default().iter().map(|c| {
        let f = &c["function"];
        // whatever the model once wrote comes back with every later request, so
        // it is never refused: what is no object is shown to it as it was
        let as_sent = |s: String| obj([("arguments", s.into())]);
        let args = match &f["arguments"] {
            Value::Str(s) if !s.trim().is_empty() => json::parse(s.as_bytes()).ok().filter(|v| matches!(v, Value::Obj(_))).unwrap_or_else(|| as_sent(s.clone())),
            Value::Str(_) | Value::Null => obj([]),
            v @ Value::Obj(_) => v.clone(),
            v => as_sent(v.to_string()),
        };
        let name = f["name"].as_str().ok_or_else(|| bad("a tool call has no name"))?.to_string();
        Ok(Call { id: c["id"].as_str().unwrap_or_default().to_string(), name, args })
    });
    let role = text("role").ok_or_else(|| bad("a message has no role"))?;
    let (content, pictures) = content(&m["content"], open)?;
    let thought = match thought(m, "reasoning_content")? {
        Some(t) => t,
        None => thought(m, "reasoning")?.unwrap_or_default(),
    };
    let thought = without_notes(thought);
    Ok(Message {
        role,
        content,
        pictures,
        thought,
        calls: calls.collect::<Result<_, Fail>>()?,
        answers: text("tool_call_id"),
    })
}

/// What a request says about `name`, if anything.  A value of another kind is
/// refused: without it the answer would look as if it had been used.
fn setting<'a, T>(v: &'a Value, name: &'static str, kind: &str, read: impl FnOnce(&'a Value) -> Option<T>) -> Result<Option<T>, Fail> {
    match &v[name] {
        Value::Null => Ok(None),
        given => read(given).map(Some).ok_or_else(|| wrong(name, format!("{name} must be {kind}"))),
    }
}

fn yes_or_no(v: &Value, name: &'static str) -> Result<Option<bool>, Fail> {
    setting(v, name, "true or false", Value::as_bool)
}

fn whole(v: &Value, name: &'static str) -> Result<Option<f64>, Fail> {
    setting(v, name, "a whole number", |n| n.as_f64().filter(|n| n.fract() == 0.0))
}

/// How long the model may think, in the ways clients ask for it.
fn effort(v: &Value, usual: Effort) -> Result<Effort, Fail> {
    let more = &v["chat_template_kwargs"];
    let asked = [&v["reasoning_effort"], &v["reasoning"]["effort"], &more["reasoning_effort"]].into_iter().find(|e| **e != Value::Null);
    let named = |e: &Value| e.as_str().and_then(Effort::named);
    let asked = asked.map(|e| named(e).ok_or_else(|| Fail(400, Some("unsupported_value"), format!("reasoning_effort cannot be {e}: use none, low, medium, high, xhigh or max"), Some("reasoning_effort")))).transpose()?;
    Ok(match (yes_or_no(more, "enable_thinking")?, asked) {
        (Some(false), _) => Effort::Off,
        (_, Some(e)) => e,
        (Some(true), None) if usual == Effort::Off => Effort::High,
        (_, None) => usual,
    })
}

/// What the engine cannot do, with the values that ask for nothing.
const MISSING: &[(&str, &str)] = &[
    ("n", "1"),
    ("best_of", "1"),
    ("logprobs", "false"),
    ("top_logprobs", "0"),
    ("logit_bias", "{}"),
    ("frequency_penalty", "0"),
    ("presence_penalty", "0"),
    ("repetition_penalty", "1"),
    ("repeat_penalty", "1"),
    ("response_format", r#"{"type":"text"}"#),
    ("functions", "[]"),
    ("echo", "false"),
    ("suffix", r#""""#),
];

/// Such a request fails, because an answer without it would look as if it had worked.
fn possible(v: &Value) -> Result<(), Fail> {
    for (name, nothing) in MISSING {
        let asked = &v[name];
        let none = json::parse(nothing.as_bytes()).expect("written above");
        // 0 and 0.0 are the same number
        if *asked != Value::Null && *asked != none && (asked.as_f64().is_none() || asked.as_f64() != none.as_f64()) {
            return Err(Fail(400, Some("unsupported_parameter"), format!("{name} is not supported yet; leave it out or send {nothing}"), Some(name)));
        }
    }
    Ok(())
}

/// The text of a plain completion; many clients send a list of one.
fn plain(v: &Value) -> Option<&str> {
    match v {
        Value::Arr(a) if a.len() == 1 => a[0].as_str(),
        v => v.as_str(),
    }
}

struct Job {
    chat: bool,
    effort: Effort,
    tools: Vec<Value>,
    prompt: Prompt,
    ask: Ask,
}

/// The settings of a request that need no model.
struct Ask {
    max: usize,
    /// End after the first tool call.
    one_call: bool,
    sm: Sampling,
    stop: Vec<String>,
    stream: bool,
    /// A last event with the token counts.
    usage: bool,
    /// The speed so far with every event.
    live: bool,
}

fn settings(v: &Value, usual: &Usual) -> Result<Ask, Fail> {
    let stop = match &v["stop"] {
        Value::Str(s) => vec![s.clone()],
        _ => {
            let texts = setting(v, "stop", "text or a list of texts", |s| s.as_array()?.iter().map(|s| s.as_str().map(str::to_string)).collect::<Option<Vec<_>>>())?;
            texts.unwrap_or_default()
        }
    };
    let max = match whole(v, "max_completion_tokens")? {
        None => whole(v, "max_tokens")?,
        some => some,
    };
    let number = |k: &'static str, usual: f32, most: f32| match setting(v, k, "a number", Value::as_f64)? {
        Some(n) if (0.0..=most as f64).contains(&n) => Ok(n as f32),
        Some(_) => Err(wrong(k, format!("{k} must be between 0 and {most}"))),
        None => Ok(usual),
    };
    let few = &usual.sampling;
    let top_p = match number("top_p", few.top_p, 1.0)? {
        // for the engine 0 means no limit, for a client only the likeliest token
        0.0 if v["top_p"] != Value::Null => 1e-6,
        p => p,
    };
    let seed = match whole(v, "seed")? {
        // many clients say -1 for any
        None | Some(-1.0) => seed(),
        Some(s) => {
            let s = if s < 0.0 { s as i64 as u64 } else { s as u64 };
            (s ^ s >> 32) as u32
        }
    };
    let more = setting(v, "stream_options", "an object", |o| matches!(o, Value::Obj(_)).then_some(o))?.unwrap_or(&Value::Null);
    Ok(Ask {
        // a negative number is no limit of its own
        max: max.filter(|m| *m >= 0.0).map_or(usual.max, |m| m as usize),
        one_call: yes_or_no(v, "parallel_tool_calls")? == Some(false),
        sm: Sampling {
            temperature: number("temperature", few.temperature, 10.0)?,
            seed,
            top_k: whole(v, "top_k")?.map_or(few.top_k, |k| k.clamp(0.0, 1e6) as u32),
            top_p,
            min_p: number("min_p", few.min_p, 1.0)?,
        },
        stop: stop.into_iter().filter(|s| !s.is_empty()).collect(),
        stream: yes_or_no(v, "stream")?.unwrap_or(false),
        usage: yes_or_no(more, "include_usage")?.unwrap_or(false),
        live: yes_or_no(v, "timings_per_token")?.unwrap_or(false),
    })
}

fn parse(app: &App, chat: bool, body: &[u8]) -> Result<Job, Fail> {
    let v: Value = json::parse(body).map_err(|e| bad(format!("invalid JSON: {e}")))?;
    possible(&v)?;
    let ask = settings(&v, &app.usual)?;
    let effort = effort(&v, app.usual.effort)?;
    let tools = match (&v["tools"], &v["tool_choice"]) {
        (Value::Null, _) => Vec::new(),
        (Value::Arr(_), c) if c.as_str() == Some("none") => Vec::new(),
        (Value::Arr(t), Value::Null) => t.clone(),
        (Value::Arr(t), c) if c.as_str() == Some("auto") => t.clone(),
        (Value::Arr(_), _) => return Err(wrong("tool_choice", "tool_choice can only be auto or none")),
        _ => return Err(wrong("tools", "tools must be a list")),
    };
    if tools.iter().any(|t| t.get("function").unwrap_or(t)["name"].as_str().is_none()) {
        return Err(wrong("tools", "every tool needs a function with a name"));
    }
    // no text can fit whose tokens would have to be longer than this on average;
    // refuse it before it keeps a core busy
    let fits = |bytes: usize| if bytes > app.ctx * 64 { Err(too_long("too many", app.ctx)) } else { Ok(()) };
    let prompt = if chat {
        let msgs = v["messages"].as_array().filter(|m| !m.is_empty()).ok_or_else(|| wrong("messages", "messages is missing or empty"))?;
        // they are JSON inside a text, so `values` has not counted what is in them
        let args = msgs.iter().filter_map(|m| m["tool_calls"].as_array()).flatten().filter_map(|c| c["function"]["arguments"].as_str());
        fits(args.map(str::len).sum())?;
        let mut seen = 0;
        let mut open = |part: &Value| {
            let p = picture(app.shelf.as_deref(), part)?;
            seen += p.tokens();
            // before more of them are opened
            if seen >= app.ctx { Err(too_long(&format!("at least {seen}"), app.ctx)) } else { Ok(p) }
        };
        let list = msgs.iter().map(|m| message(m, &mut open)).collect::<Result<Vec<_>, Fail>>()?;
        let said = |m: &Message| m.content.len() + m.thought.len() + m.calls.iter().map(|c| c.args.to_string().len()).sum::<usize>();
        fits(list.iter().map(said).sum::<usize>() + tools.iter().map(|t| t.to_string().len()).sum::<usize>())?;
        app.words.chat(&list, &tools, effort)?
    } else {
        let p = plain(&v["prompt"]).ok_or_else(|| wrong("prompt", "prompt must be one text"))?;
        fits(p.len())?;
        app.words.encode(p)?.into()
    };
    // checked before a stream starts, so the client still gets a proper error
    if prompt.tokens.is_empty() {
        return Err(bad("the prompt is empty"));
    }
    if prompt.tokens.len() >= app.ctx {
        return Err(too_long(&prompt.tokens.len().to_string(), app.ctx));
    }
    Ok(Job { chat, effort, tools, prompt, ask })
}

/// The engine, when it is this request's turn.
fn turn(app: &App) -> Result<MutexGuard<'_, Session>, Fail> {
    // nobody knows what state it is in, so its text could be wrong
    app.session.lock().map_err(|_| Fail(503, None, "the engine has crashed; start magic again".into(), None))
}

/// Runs `work` so that a mistake in it costs this request and not the server.
fn guarded<T>(work: impl FnOnce() -> Result<T, Fail>) -> Result<T, Fail> {
    catch_unwind(AssertUnwindSafe(work)).unwrap_or_else(|_| Err(Fail(500, None, "internal error".into(), None)))
}

/// Counts a connection for as long as it lives, even if its thread panics.
struct Open<'a>(&'a AtomicUsize);
impl Drop for Open<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Relaxed);
    }
}

/// The numbers of /metrics.  Outside the session, so they can be read while an
/// answer is made.  The lock is only ever held to copy or add them.
#[derive(Clone, Copy, Default)]
struct Meter {
    /// All answers before `now`, added up.
    done: Stats,
    /// The answer being made, or the last one.
    now: Stats,
    running: bool,
    /// Requests that wait for their turn.
    waiting: usize,
}

/// A poisoned lock still holds numbers, and they are wanted most then.
fn lock(meter: &Mutex<Meter>) -> MutexGuard<'_, Meter> {
    meter.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Counts a request that waits for its turn, until it has it or gives up.
struct Queued<'a>(&'a Mutex<Meter>);

impl<'a> Queued<'a> {
    fn new(meter: &'a Mutex<Meter>) -> Self {
        lock(meter).waiting += 1;
        Queued(meter)
    }

    /// Its turn has come.
    fn start(self) -> Running<'a> {
        let mut m = lock(self.0);
        let last = std::mem::take(&mut m.now);
        m.done.add(&last);
        m.running = true;
        Running(self.0)
    }
}

impl Drop for Queued<'_> {
    fn drop(&mut self) {
        lock(self.0).waiting -= 1;
    }
}

/// The answer being made.  What it did stays counted however it ends.
struct Running<'a>(&'a Mutex<Meter>);

impl Running<'_> {
    /// Its numbers so far.  Without a token they say nothing: a prompt that was
    /// given up half way has no time.
    fn see(&self, st: &Stats) {
        if st.new > 0 {
            lock(self.0).now = *st;
        }
    }
}

impl Drop for Running<'_> {
    fn drop(&mut self) {
        lock(self.0).running = false;
    }
}

/// The text of /metrics, in the format of Prometheus and by the names of llama.cpp.
fn metrics(meter: &Mutex<Meter>) -> String {
    let m = *lock(meter);
    let mut all = m.done;
    all.add(&m.now);
    let read = |st: &Stats| (st.prompt - st.reused) as f64;
    [
        ("prompt_tokens_total", "counter", "Prompt tokens read.", read(&all)),
        ("prompt_seconds_total", "counter", "Seconds spent reading prompts.", all.prompt_s),
        ("tokens_predicted_total", "counter", "Tokens written.", all.new as f64),
        ("tokens_predicted_seconds_total", "counter", "Seconds spent writing.", all.decode_s),
        ("prompt_tokens_seconds", "gauge", "Reading speed of this or the last answer, tokens per second.", per(read(&m.now), m.now.prompt_s)),
        ("predicted_tokens_seconds", "gauge", "Writing speed of this or the last answer, tokens per second.", m.now.speed()),
        ("requests_processing", "gauge", "Answers being made.", f64::from(u8::from(m.running))),
        ("requests_deferred", "gauge", "Requests waiting for their turn.", m.waiting as f64),
    ]
    .map(|(name, kind, help, v)| format!("# HELP llamacpp:{name} {help}\n# TYPE llamacpp:{name} {kind}\nllamacpp:{name} {v}\n"))
    .concat()
}

/// Holds back text that might be the start of a stop sequence.  Stop texts are
/// about what is shown as the answer, not about thoughts or tool calls.
struct Stopper<'a> {
    stops: &'a [String],
    held: String,
    hit: bool,
}

impl Stopper<'_> {
    /// Hands on a piece of the answer, up to where a stop text ends it.
    fn pass(&mut self, p: Piece, out: &mut impl FnMut(Piece)) {
        if self.hit {
            return;
        }
        match p {
            Piece::Text(s) => {
                let s = self.push(&s);
                if !s.is_empty() {
                    out(Piece::Text(s));
                }
            }
            p => {
                // the order stays
                self.end(out);
                out(p);
            }
        }
    }

    /// No stop text can begin in what is held.
    fn end(&mut self, out: &mut impl FnMut(Piece)) {
        if !self.held.is_empty() {
            out(Piece::Text(std::mem::take(&mut self.held)));
        }
    }

    fn push(&mut self, s: &str) -> String {
        self.held.push_str(s);
        if let Some(at) = self.stops.iter().filter_map(|x| self.held.find(x.as_str())).min() {
            self.hit = true;
            let out = self.held[..at].to_string();
            self.held.clear();
            return out;
        }
        let keep = self
            .held
            .char_indices()
            .map(|(i, _)| i)
            .find(|&i| self.stops.iter().any(|x| x.starts_with(&self.held[i..])))
            .unwrap_or(self.held.len());
        let rest = self.held.split_off(keep);
        std::mem::replace(&mut self.held, rest)
    }
}

fn usage(st: &Stats, thought: usize) -> Value {
    obj([
        ("prompt_tokens", st.prompt.into()),
        ("completion_tokens", st.new.into()),
        ("total_tokens", (st.prompt + st.new).into()),
        ("prompt_tokens_details", obj([("cached_tokens", st.reused.into())])),
        ("completion_tokens_details", obj([("reasoning_tokens", thought.into())])),
    ])
}

/// `a` for every `b`, and 0 rather than NaN when nothing was done.
fn per(a: f64, b: f64) -> f64 {
    if b > 0.0 { a / b } else { 0.0 }
}

/// The speeds, by the names of llama.cpp, which many clients can show.  Only the
/// last one is ours.
fn timings(st: &Stats) -> Value {
    let read = st.prompt - st.reused;
    let short = |x: f64| Value::from((x * 1000.0).round() / 1000.0);
    obj([
        ("cache_n", st.reused.into()),
        ("prompt_n", read.into()),
        ("prompt_ms", short(st.prompt_s * 1e3)),
        ("prompt_per_token_ms", short(per(st.prompt_s * 1e3, read as f64))),
        ("prompt_per_second", short(per(read as f64, st.prompt_s))),
        ("predicted_n", st.new.into()),
        ("predicted_ms", short(st.decode_s * 1e3)),
        ("predicted_per_token_ms", short(per(1e3, st.speed()))),
        ("predicted_per_second", short(st.speed())),
        ("tokens_per_pass", short(st.per_pass())),
    ])
}

/// Did the client hang up?  Nothing else is expected from it any more, so what
/// still comes is thrown away: the end can only be seen behind it.
fn hung_up(mut sock: &TcpStream) -> bool {
    if sock.set_nonblocking(true).is_err() {
        return true;
    }
    let gone = match sock.read(&mut [0; 4096]) {
        Ok(n) => n == 0,
        Err(e) => e.kind() != io::ErrorKind::WouldBlock,
    };
    sock.set_nonblocking(false).is_err() || gone
}

fn call(c: &Call) -> Vec<(String, Value)> {
    let f = obj([("name", c.name.as_str().into()), ("arguments", c.args.to_string().into())]);
    vec![("id".into(), c.id.as_str().into()), ("type".into(), "function".into()), ("function".into(), f)]
}

/// What a client gets of an answer, piece by piece or as a whole.
#[derive(Default)]
struct Answer {
    thought: String,
    text: String,
    calls: Vec<Value>,
}

impl Answer {
    /// Keeps the piece and returns it as the change it makes to the message.
    fn add(&mut self, p: Piece) -> Value {
        match p {
            Piece::Thought(s) => {
                self.thought.push_str(&s);
                obj([("reasoning_content", s.into())])
            }
            Piece::Text(s) => {
                self.text.push_str(&s);
                obj([("content", s.into())])
            }
            Piece::Call(c) => {
                let mut part = vec![("index".to_string(), self.calls.len().into())];
                part.extend(call(&c));
                self.calls.push(Value::Obj(call(&c)));
                obj([("tool_calls", vec![Value::Obj(part)].into())])
            }
        }
    }

    fn message(self) -> Value {
        let text = if self.text.is_empty() && !self.calls.is_empty() { Value::Null } else { self.text.into() };
        let mut m = vec![("role".to_string(), "assistant".into()), ("content".into(), text), ("refusal".into(), Value::Null)];
        if !self.thought.is_empty() {
            m.push(("reasoning_content".into(), self.thought.into()));
        }
        if !self.calls.is_empty() {
            m.push(("tool_calls".into(), self.calls.into()));
        }
        Value::Obj(m)
    }
}

/// One event of a stream on its way to the client.
enum Event {
    /// A change to the message, why it ended if it did, and the speed.
    Change(Value, Option<&'static str>, Option<Value>),
    /// Anything else, as it is.
    Data(String),
}

/// Looks after the client while the answer is made: sends the events of a
/// stream, breaks a long silence, and returns early when the client is gone.
fn attend(sock: &mut TcpStream, events: &mpsc::Receiver<Event>, stream: bool, text: impl Fn(Event) -> String) -> Result<(), ()> {
    let mut last = Instant::now();
    loop {
        let sent = match events.recv_timeout(TICK) {
            Ok(e) => sock.write_all(format!("data: {}\n\n", text(e)).as_bytes()),
            Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(()),
            Err(mpsc::RecvTimeoutError::Timeout) if hung_up(sock) => return Err(()),
            // a line that clients skip
            Err(mpsc::RecvTimeoutError::Timeout) if stream && last.elapsed() >= QUIET => sock.write_all(b": still working\n\n"),
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
        };
        sent.map_err(|_| ())?;
        last = Instant::now();
    }
}

/// An answer with everything a client may want to know about it.
struct Made {
    full: Answer,
    end: &'static str,
    st: Stats,
    /// Tokens of the thoughts.
    thought: usize,
}

/// Tells a client how far the reading of a long prompt is, as a thought that is
/// no part of the answer.  It is closed when it goes, however the reading ends.
struct Note<'a> {
    tell: &'a dyn Fn(Value, Option<&Stats>),
    /// How long the reading takes before it is shown; None: it is not, or no more.
    after: Option<Duration>,
    since: Instant,
    /// Tokens of the prompt.
    total: usize,
    /// Those that were known when the reading began.
    from: Option<usize>,
    /// The tenths of the rest that have been told, while the note is open.
    told: Option<usize>,
}

impl<'a> Note<'a> {
    fn new(tell: &'a dyn Fn(Value, Option<&Stats>), after: Option<Duration>, total: usize) -> Self {
        Note { tell, after, since: Instant::now(), total, from: None, told: None }
    }

    fn say(&self, text: String) {
        (self.tell)(obj([("reasoning_content", text.into())]), None);
    }

    /// `known` tokens of the prompt are known, and more are being read.
    fn at(&mut self, known: usize) {
        let from = *self.from.get_or_insert(known);
        let Some(after) = self.after else { return };
        if self.told.is_none() {
            if self.since.elapsed() < after {
                return;
            }
            self.say(format!("{RULE}\n{OURS} {} tokens, {from} known already\n\n", self.total));
            self.told = Some(0);
        }
        self.reach(known.saturating_sub(from) * 10 / self.total.saturating_sub(from).max(1));
    }

    fn reach(&mut self, tenth: usize) {
        if self.told.is_some_and(|told| tenth > told) {
            self.told = Some(tenth);
            self.say(format!("{tenth}0% "));
        }
    }

    /// All of the prompt has been read; the answer comes next.
    fn finish(&mut self) {
        self.reach(10);
        self.close();
    }

    fn close(&mut self) {
        self.after = None;
        if self.told.take().is_some() {
            self.say(format!("\n{RULE}\n \n"));
        }
    }
}

impl Drop for Note<'_> {
    fn drop(&mut self) {
        self.close();
    }
}

/// Makes the answer when its turn comes, for as long as `go_on` says so.
/// `tell` gets every change with the numbers so far.  A client that goes before
/// the first token leaves a line for whoever watches in `lost`.
fn make(app: &App, job: &Job, go_on: &dyn Fn() -> bool, tell: &dyn Fn(Value, Option<&Stats>), lost: &mut Option<String>) -> Result<Option<Made>, Fail> {
    let ask = &job.ask;
    let mut voice = app.words.voice(job.chat, job.effort != Effort::Off, !job.tools.is_empty());
    let mut stops = Stopper { stops: &ask.stop, held: String::new(), hit: false };
    let mut reader = voice.reader(job.tools.clone());
    let mut full = Answer::default();
    // thoughts and tool calls are part of a conversation only
    let read = |r: &mut Reader, said: Said| if job.chat { r.push(said) } else { vec![Piece::Text(said.letters().to_string())] };
    let mut thought = 0;
    let (came, known, total) = (Instant::now(), Cell::new(0), job.prompt.tokens.len());
    let given_up = || format!("given up: {} of {total} prompt tokens known after {:.0} s", known.get(), came.elapsed().as_secs_f64());
    let queued = Queued::new(&app.meter);
    let mut s = turn(app)?;
    // it may have waited long
    if !go_on() {
        *lost = Some(given_up());
        return Ok(None);
    }
    // declared after `s`, so after a panic it ends before the next one can start
    let run = queued.start();
    let shown = app.usual.progress && job.chat && ask.stream;
    let note = RefCell::new(Note::new(tell, shown.then_some(app.note_after), total));
    let reading = |now: Option<usize>| {
        known.set(now.unwrap_or(known.get()));
        let more = go_on();
        if let (true, Some(now)) = (more, now) {
            note.borrow_mut().at(now);
        }
        more
    };
    let result = s.dec.generate(&job.prompt, ask.max, ask.sm, &reading, |t, st| {
        // nothing of the answer comes before the note is closed
        note.borrow_mut().finish();
        run.see(st);
        voice.push(&app.words.tok, t, &mut |said| {
            for p in read(&mut reader, said) {
                if !(ask.one_call && !full.calls.is_empty()) {
                    stops.pass(p, &mut |p| tell(full.add(p), Some(st)));
                }
            }
        });
        thought += usize::from(reader.thinking());
        go_on() && !stops.hit && !(ask.one_call && !full.calls.is_empty())
    });
    let own = result.as_ref().is_err_and(|e| e.kind() != io::ErrorKind::InvalidInput);
    app.broken.store(own, Relaxed);
    if own {
        // the next request must not build on what a failed pass left behind
        let _ = s.dec.model.truncate(0);
    }
    if let Ok(st) = &result {
        run.see(st); // the last pass and the stop token came after the callback
    }
    drop(run);
    app.turns.fetch_add(1, Relaxed);
    drop(s); // the next request can start while this one finishes writing
    // an answer can be its stop token alone, which `emit` does not see
    if result.as_ref().is_ok_and(|st| st.new > 0) {
        note.borrow_mut().finish();
    }
    // and one that was broken off is closed here, before the error
    drop(note);
    let st = result?;
    if !go_on() {
        *lost = (st.new == 0).then(given_up);
        return Ok(None);
    }
    let mut tail = Vec::new();
    voice.finish(&mut |said| tail.extend(read(&mut reader, said)));
    tail.extend(reader.finish());
    for p in tail {
        if !(ask.one_call && !full.calls.is_empty()) {
            stops.pass(p, &mut |p| tell(full.add(p), None));
        }
    }
    stops.end(&mut |p| tell(full.add(p), None));
    let end = match st.cut && !stops.hit {
        true => "length",
        false if !full.calls.is_empty() => "tool_calls",
        false => "stop",
    };
    Ok(Some(Made { full, end, st, thought }))
}

/// Returns what to tell whoever watches.  Fails only as long as nothing has
/// been sent.
fn complete(app: &App, job: &Job, sock: &mut TcpStream) -> Result<Option<String>, Fail> {
    let ask = &job.ask;
    let n = app.ids.fetch_add(1, Relaxed);
    let id = format!("{}-{:x}-{n}", if job.chat { "chatcmpl" } else { "cmpl" }, now());
    let created = now();
    let kind = match (job.chat, ask.stream) {
        (true, true) => "chat.completion.chunk",
        (true, false) => "chat.completion",
        _ => "text_completion",
    };
    let wrap = |choices: Vec<Value>| vec![("id".to_string(), Value::from(id.as_str())), ("object".into(), kind.into()), ("created".into(), created.into()), ("model".into(), app.model.as_str().into()), ("choices".into(), choices.into())];
    let choice = |key: &str, val: Value, end: Option<&str>| obj([("index", 0usize.into()), (key, val), ("logprobs", Value::Null), ("finish_reason", end.map_or(Value::Null, Value::from))]);
    // for plain completions a change is more text
    let text = |e: Event| match e {
        Event::Data(s) => s,
        Event::Change(change, end, speed) => {
            let (key, val) = if job.chat { ("delta", change) } else { ("text", change["content"].as_str().unwrap_or_default().into()) };
            let mut p = wrap(vec![choice(key, val, end)]);
            if ask.usage {
                p.push(("usage".into(), Value::Null)); // the counts have an event of their own
            }
            p.extend(speed.map(|t| ("timings".to_string(), t)));
            Value::Obj(p).to_string()
        }
    };
    let gone = AtomicBool::new(false);
    let (send, events) = mpsc::channel();
    // the receiver is gone only when the client is
    let say = move |e: Event| drop(send.send(e));
    if ask.stream {
        // before its turn comes: clients wait only so long for the first byte
        if sock.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n").is_err() {
            return Ok(None);
        }
        say(Event::Change(obj([("role", "assistant".into()), ("content", "".into())]), None, None));
    }
    let mut lost = None;
    let made = std::thread::scope(|sc| {
        // a thread of its own for the client, so a slow one holds up nobody
        let (out, gone) = (&mut *sock, &gone);
        let text = &text;
        sc.spawn(move || gone.store(attend(out, &events, ask.stream, text).is_err(), Relaxed));
        let tell = |change: Value, st: Option<&Stats>| {
            if ask.stream {
                say(Event::Change(change, None, st.filter(|_| ask.live).map(timings)));
            }
        };
        let made = guarded(|| make(app, job, &|| !gone.load(Relaxed), &tell, &mut lost));
        if ask.stream {
            match &made {
                Ok(None) => {}
                Ok(Some(m)) => {
                    say(Event::Change(obj([]), Some(m.end), Some(timings(&m.st))));
                    if ask.usage {
                        let mut u = wrap(vec![]);
                        u.extend([("usage".into(), usage(&m.st, m.thought)), ("timings".into(), timings(&m.st))]);
                        say(Event::Data(Value::Obj(u).to_string()));
                    }
                    say(Event::Data("[DONE]".into()));
                }
                Err(f) => {
                    say(Event::Data(f.body().to_string()));
                    say(Event::Data("[DONE]".into()));
                }
            }
        }
        drop(say); // no more events
        made
    });
    let Made { full, end, st, thought } = match made {
        Ok(Some(m)) => m,
        Ok(None) => return Ok(lost),
        Err(f) if !ask.stream => return Err(f),
        Err(f) => return Ok(Some(format!("error: {}", f.2))),
    };
    if !ask.stream {
        let (key, val) = if job.chat { ("message", full.message()) } else { ("text", full.text.into()) };
        let mut r = wrap(vec![choice(key, val, Some(end))]);
        r.extend([("usage".into(), usage(&st, thought)), ("timings".into(), timings(&st))]);
        reply(sock, 200, &Value::Obj(r));
    }
    Ok(Some(format!("{} prompt ({} reused) + {} new tokens, {:.0} tok/s, {:.2} tokens per pass", st.prompt, st.reused, st.new, st.speed(), st.per_pass())))
}

/// The model as an entry of the list, with what a client may ask of it.
fn card(app: &App) -> Value {
    let efforts = app.words.efforts().iter().map(|e| e.name().into()).collect::<Vec<Value>>();
    let kinds: Vec<Value> = ["text"].into_iter().chain(app.shelf.is_some().then_some("image")).map(Value::from).collect();
    obj([
        ("id", app.model.as_str().into()),
        ("object", "model".into()),
        ("created", app.since.into()),
        ("owned_by", "magic".into()),
        ("context_length", app.ctx.into()),
        ("input_modalities", kinds.into()),
        ("reasoning_efforts", efforts.into()),
        ("default_reasoning_effort", app.usual.effort.name().into()),
    ])
}

/// Can the engine answer?  With the status for programs that only look at that.
fn health(app: &App) -> (u16, Value) {
    let (code, status) = match () {
        () if app.session.is_poisoned() => (503, "crashed"),
        () if app.broken.load(Relaxed) => (503, "the last answer failed"),
        () => (200, "ok"),
    };
    (code, obj([("status", status.into()), ("model", app.model.as_str().into())]))
}

/// Returns what to tell whoever watches.  Fails only as long as nothing has
/// been sent.
fn handle(app: &App, sock: &mut TcpStream) -> Result<Option<String>, Fail> {
    let mut r = read_request(sock, Air::new(&app.air, mem::requests()))?;
    match (r.method.as_str(), r.path.as_str()) {
        ("GET", "/health") => {
            let (code, body) = health(app);
            reply(sock, code, &body);
        }
        ("GET", "/metrics") => send(sock, 200, "text/plain; version=0.0.4", &metrics(&app.meter)),
        ("GET", "/v1/models") => reply(sock, 200, &obj([("object", "list".into()), ("data", vec![card(app)].into())])),
        ("GET", p) if p.strip_prefix("/v1/models/") == Some(&app.model) => reply(sock, 200, &card(app)),
        ("GET", "/") => reply(sock, 200, &obj([("name", "magic".into()), ("model", app.model.as_str().into()), ("endpoints", ["/v1/chat/completions", "/v1/completions", "/v1/models", "/health", "/metrics"].map(Value::from).to_vec().into())])),
        ("POST", p @ ("/v1/chat/completions" | "/v1/completions")) => {
            r.air.take(values(&r.body))?;
            let job = guarded(|| parse(app, p.contains("chat"), &r.body))?;
            drop(r); // it can be large, and the answer can take long
            return complete(app, &job, sock);
        }
        (_, "/health" | "/metrics" | "/v1/models" | "/" | "/v1/chat/completions" | "/v1/completions") => return Err(Fail(405, None, format!("{} is not allowed here", r.method), None)),
        (_, p) => return Err(Fail(404, None, format!("no such endpoint: {p}"), None)),
    }
    Ok(None)
}

/// One connection from its first to its last byte.
fn serve(app: &App, mut sock: TcpStream) {
    let _ = sock.set_nodelay(true);
    let _ = sock.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = sock.set_write_timeout(Some(Duration::from_secs(30)));
    let full = app.open.fetch_add(1, Relaxed) >= MAX_CONNECTIONS;
    let open = Open(&app.open);
    let r = if full { Err(Fail(503, None, "too many open connections".into(), None)) } else { handle(app, &mut sock) };
    drop(open); // what follows costs next to nothing
    let line = r.unwrap_or_else(|f| {
        refuse(&mut sock, &f);
        (f.0 >= 500).then(|| format!("error: {}", f.2))
    });
    // last of all: a terminal can hold up whoever prints, but not the client
    drop(sock);
    if let Some(l) = line {
        log(&l);
    }
}

/// After a connection: keeps the chat on the disk if nobody has asked for
/// anything for `idle`.  A request that comes meanwhile waits for one write at
/// most, and its own connection sees to the rest.
fn keep(app: &App, idle: Duration) {
    let turns = app.turns.load(Relaxed);
    let done = || app.kept.load(Relaxed) == turns;
    if done() {
        return;
    }
    std::thread::sleep(idle);
    let wanted = || lock(&app.meter).waiting > 0;
    if app.turns.load(Relaxed) != turns || wanted() {
        return;
    }
    // taken: an answer is being made, or another connection does this
    let Ok(mut s) = app.session.try_lock() else { return };
    if done() || !s.dec.keeps() {
        return;
    }
    let (t, n) = (Instant::now(), s.dec.model.text().len());
    // a panic in here must not end the server, whose text is still good
    let saved = guarded(|| s.dec.keep(&mut || wanted()).map_err(Fail::from));
    if !matches!(saved, Ok(Saved::Stopped)) {
        app.kept.store(turns, Relaxed);
    }
    drop(s);
    match saved {
        Ok(Saved::Stopped | Saved::Unfit) => {}
        Ok(Saved::NoRoom) => log("no room on the disk to keep this chat"),
        Ok(Saved::Whole { rows, snaps }) => log(&format!("kept on the disk: {n} tokens, {} rows and {snaps} snapshots written in {:.1} s", rows.iter().sum::<usize>(), t.elapsed().as_secs_f64())),
        Err(f) => log(&format!("this chat is not kept on the disk: {}", f.2)),
    }
}

/// Takes the port.  Also returns the address that clients use.
pub fn listen(host: &str, port: u16) -> io::Result<(TcpListener, String)> {
    let l = TcpListener::bind((host, port)).map_err(|e| io::Error::new(e.kind(), format!("cannot listen on {host}:{port}: {e}")))?;
    // the system may have chosen the port, and IPv6 needs brackets
    let at = l.local_addr()?;
    Ok((l, format!("http://{at}/v1")))
}

pub fn run((model, session): (String, Session), host: &str, port: u16) -> io::Result<()> {
    let (l, url) = listen(host, port)?;
    let _ = writeln!(io::stdout(), "\nmagic is running {model}\n\n  OpenAI base URL:  {url}\n  API key:          any text\n");
    let app = App { model, words: session.words.clone(), ctx: session.dec.model.facts().ctx, usual: session.usual, note_after: QUIET, shelf: session.shelf.clone(), since: now(), broken: AtomicBool::new(false), session: Mutex::new(session), ids: AtomicU64::new(1), open: AtomicUsize::new(0), air: AtomicU64::new(0), meter: Mutex::default(), turns: AtomicU64::new(0), kept: AtomicU64::new(0) };
    std::thread::scope(|sc| {
        for sock in l.incoming() {
            let app = &app;
            let started = sock.and_then(|sock| std::thread::Builder::new().spawn_scoped(sc, move || {
                serve(app, sock);
                keep(app, IDLE);
            }));
            if let Err(e) = started {
                log(&format!("a connection failed: {e}"));
                // it may fail again at once, for example without memory
                std::thread::sleep(TICK);
            }
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::Decoder;
    use crate::gpu::{Cmd, Gpu};
    use crate::model::{Facts, Model};
    use crate::settings::Settings;

    fn json(s: &str) -> Value {
        json::parse(s.as_bytes()).expect("json")
    }

    #[test]
    fn every_way_to_ask_for_an_effort_counts() {
        use Effort::*;
        for (body, usual, want) in [
            ("{}", Medium, Medium),
            (r#"{"reasoning_effort":null}"#, Most, Most),
            (r#"{"reasoning_effort":"none"}"#, High, Off),
            (r#"{"reasoning_effort":"minimal"}"#, High, Off),
            (r#"{"reasoning_effort":"medium"}"#, High, Medium),
            (r#"{"reasoning_effort":"xhigh"}"#, High, Most),
            (r#"{"reasoning_effort":"max"}"#, High, Most),
            (r#"{"reasoning":{"effort":"low"}}"#, High, Low),
            (r#"{"chat_template_kwargs":{"reasoning_effort":"low"}}"#, High, Low),
            (r#"{"chat_template_kwargs":{"enable_thinking":false},"reasoning_effort":"high"}"#, High, Off),
            (r#"{"chat_template_kwargs":{"enable_thinking":true}}"#, Off, High),
            (r#"{"chat_template_kwargs":{"enable_thinking":true}}"#, Low, Low),
        ] {
            assert!(effort(&json(body), usual).is_ok_and(|e| e == want), "{body}");
        }
        for body in [r#"{"reasoning_effort":"lots"}"#, r#"{"reasoning_effort":3}"#] {
            assert!(effort(&json(body), High).is_err_and(|f| f.0 == 400 && f.1 == Some("unsupported_value")), "{body}");
        }
    }

    #[test]
    fn what_cannot_be_done_is_refused_and_not_ignored() {
        for fine in ["{}", r#"{"n":1,"logprobs":false,"presence_penalty":0.0,"logit_bias":{},"response_format":{"type":"text"},"suffix":null}"#] {
            assert!(possible(&json(fine)).is_ok(), "{fine}");
        }
        for wrong in [r#"{"n":2}"#, r#"{"logprobs":true}"#, r#"{"logprobs":0}"#, r#"{"frequency_penalty":0.5}"#, r#"{"response_format":{"type":"json_object"}}"#, r#"{"functions":[{}]}"#] {
            assert!(possible(&json(wrong)).is_err_and(|f| f.1 == Some("unsupported_parameter")), "{wrong}");
        }
    }

    #[test]
    fn a_setting_is_used_or_refused() {
        let sampling = Sampling { temperature: 0.8, top_k: 20, top_p: 0.9, min_p: 0.0, seed: 0 };
        let usual = Usual { sampling, max: 77, effort: Effort::High, progress: false };
        let ask = |s: &str| settings(&json(s), &usual);
        let none = ask(r#"{"temperature":null,"stop":null,"stream":null,"stream_options":null,"max_tokens":null}"#).unwrap_or_else(|f| panic!("{}", f.2));
        assert_eq!((none.max, none.sm.temperature, none.sm.top_k, none.sm.top_p, none.stop.len()), (77, 0.8, 20, 0.9, 0));
        assert!(!none.stream && !none.usage && !none.live && !none.one_call);
        let all = ask(r#"{"temperature":0,"top_p":0,"top_k":1000000,"seed":7,"max_tokens":5,"max_completion_tokens":6.0,"stop":["a",""],"stream":true,"stream_options":{"include_usage":true},"parallel_tool_calls":false}"#).unwrap_or_else(|f| panic!("{}", f.2));
        assert_eq!((all.max, all.sm.temperature, all.sm.top_k, all.sm.top_p, all.sm.seed, all.stop), (6, 0.0, 1000000, 1e-6, 7, vec!["a".to_string()]));
        assert!(all.stream && all.usage && all.one_call);
        assert!(ask(r#"{"max_tokens":0}"#).is_ok_and(|a| a.max == 0));
        assert!(ask(r#"{"max_tokens":-1}"#).is_ok_and(|a| a.max == 77));
        let seed = |s: &str| ask(s).unwrap_or_else(|f| panic!("{}", f.2)).sm.seed;
        assert_eq!(seed(r#"{"seed":-5}"#), seed(r#"{"seed":-5}"#));
        for (name, value) in [
            ("temperature", r#""0.5""#), ("temperature", "-1"), ("top_p", "[]"), ("top_p", "2"), ("min_p", "true"), ("top_k", "1.5"), ("seed", r#""x""#),
            ("max_tokens", r#""5""#), ("max_tokens", "1.5"), ("max_completion_tokens", "{}"), ("stop", "[1]"), ("stop", "5"), ("stream", r#""true""#),
            ("stream_options", "5"), ("parallel_tool_calls", r#""no""#), ("timings_per_token", "1"),
        ] {
            assert!(ask(&format!(r#"{{"{name}":{value}}}"#)).is_err_and(|f| f.0 == 400 && f.3 == Some(name)), "{name}: {value}");
        }
        assert!(ask(r#"{"stream_options":{"include_usage":1}}"#).is_err_and(|f| f.3 == Some("include_usage")));
    }

    #[test]
    fn a_body_in_chunks_is_read_to_its_end() {
        let read = |s: &str| {
            let (mut r, all) = (s.as_bytes(), AtomicU64::new(0));
            chunks(&mut r, &mut Air::new(&all, 1 << 20)).map(|b| (String::from_utf8(b).expect("text"), r.len())).map_err(|f| f.0)
        };
        assert_eq!(read("4\r\nWiki\r\n6;x=1\r\npedia \r\nB\r\nin \r\nchunks\r\n0\r\n\r\nnext"), Ok(("Wikipedia in \r\nchunks".into(), 4)));
        assert_eq!(read("0\r\nLater: header\r\n\r\n"), Ok((String::new(), 0)));
        for wrong in ["", "x\r\n", "+4\r\nWiki\r\n0\r\n\r\n", "4\r\nWikipedia\r\n0\r\n\r\n", "4\r\nWi", "4\r\nWiki\r\n", "fffffffffffffffff\r\n"] {
            assert_eq!(read(wrong), Err(400), "{wrong:?}");
        }
        assert_eq!(read("ffffffffffffffff\r\n"), Err(413));
        assert_eq!(read(&format!("1\r\na\r\n{:x}\r\n", 1 << 20)), Err(413));
    }

    #[test]
    fn the_bytes_of_every_request_are_given_back() {
        let all = AtomicU64::new(0);
        // what comes back, and the bytes held while the request lives
        let send = |request: &str, most: u64| {
            let (mut sock, mut client) = line_to_client();
            client.write_all(request.as_bytes()).expect("sent");
            client.shutdown(Shutdown::Write).expect("closed");
            let got = read_request(&mut sock, Air::new(&all, most)).map(|r| (r.body.len(), all.load(Relaxed))).map_err(|f| f.0);
            assert_eq!(all.load(Relaxed), 0, "{request:?}");
            got
        };
        let post = |len: usize, body: &str| format!("POST / HTTP/1.1\r\nContent-Length: {len}\r\n\r\n{body}");
        assert_eq!(send(&post(4, "abcd"), 10), Ok((4, 4)));
        assert_eq!(send(&post(11, "abcdefghijk"), 10), Err(413));
        // announced and never sent: broken, and it took nothing
        assert_eq!(send(&post(9, "abc"), 10), Err(400));
        let chunked = |b: &str| format!("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n{b}");
        assert_eq!(send(&chunked("6\r\nabcdef\r\n6\r\nabcdef\r\n0\r\n\r\n"), 10), Err(413));
        assert_eq!(send(&chunked("6\r\nabc"), 10), Err(400));
        // alone it would fit, but another request is there
        let mut other = Air::new(&all, 10);
        other.take(8).unwrap_or_else(|f| panic!("{}", f.2));
        let mut mine = Air::new(&all, 10);
        assert!(mine.take(4).is_err_and(|f| f.0 == 503) && mine.take(11).is_err_and(|f| f.0 == 413) && mine.take(2).is_ok());
        drop((other, mine));
        assert_eq!(all.load(Relaxed), 0);
    }

    #[test]
    fn tiny_values_count_with_the_memory_they_take() {
        let one = values(b"0");
        // the memory of a value as the parser builds it
        fn taken(v: &Value) -> usize {
            match v {
                Value::Arr(a) => a.capacity() * size_of::<Value>() + a.iter().map(taken).sum::<usize>(),
                Value::Obj(o) => o.capacity() * size_of::<(String, Value)>() + o.iter().map(|e| taken(&e.1)).sum::<usize>(),
                _ => 0,
            }
        }
        for s in ["[0,0,0]".into(), "[[0],[0],[[]]]".into(), r#"{"":{"":0},"a":[{"":0}]}"#.into(), format!("[{}0]", "0,".repeat(70_000)), format!("[{}0]", r#"{"":0},"#.repeat(70_000))] {
            assert!(values(s.as_bytes()) >= taken(&json(&s)) as u64, "{}", &s[..s.len().min(40)]);
        }
        // what a text holds is no value, also after a quote in it
        assert_eq!(values(br#""a,b\",[{,\\""#), one);
        assert_eq!(values(br#"["a\\",1]"#), 3 * one);
    }

    /// Both ends of a connection: the server's and the client's.
    fn line_to_client() -> (TcpStream, TcpStream) {
        let l = TcpListener::bind(("127.0.0.1", 0)).expect("a port");
        let client = TcpStream::connect(l.local_addr().expect("address")).expect("connect");
        (l.accept().expect("accept").0, client)
    }

    #[test]
    fn a_refused_client_can_read_why() {
        let (mut sock, mut client) = line_to_client();
        std::thread::scope(|s| {
            s.spawn(move || refuse(&mut sock, &too_large(64 << 20)));
            client.write_all(&vec![b'x'; 20 << 20]).expect("the server takes what comes");
            let mut got = String::new();
            client.read_to_string(&mut got).expect("no reset");
            assert!(got.starts_with("HTTP/1.1 413 ") && got.contains("invalid_request_error"), "{got}");
        });
    }

    #[test]
    fn a_client_that_hangs_up_is_noticed_while_nothing_is_sent() {
        let (mut sock, mut client) = line_to_client();
        let (send, events) = mpsc::channel();
        let text = |e: Event| if let Event::Data(s) = e { s } else { unreachable!() };
        std::thread::scope(|s| {
            let sock = &mut sock;
            let line = s.spawn(move || attend(sock, &events, true, text));
            send.send(Event::Data("one".into())).expect("listens");
            let mut got = [0; 11];
            client.read_exact(&mut got).expect("the event");
            assert_eq!(&got, b"data: one\n\n");
            assert!(!line.is_finished());
            drop(client);
            assert!(line.join().expect("no panic").is_err());
        });
        // and all events arrive before the end
        let (mut sock, mut client) = line_to_client();
        let (send, events) = mpsc::channel();
        (0..3).for_each(|i| send.send(Event::Data(i.to_string())).expect("listens"));
        drop(send);
        assert!(attend(&mut sock, &events, true, text).is_ok());
        drop(sock);
        let mut got = String::new();
        client.read_to_string(&mut got).expect("text");
        assert_eq!(got, "data: 0\n\ndata: 1\n\ndata: 2\n\n");
    }

    #[test]
    fn a_mistake_costs_one_request() {
        assert!(guarded(|| -> Result<(), Fail> { panic!("on purpose") }).is_err_and(|f| f.0 == 500));
    }

    #[test]
    fn pictures_keep_their_place_in_a_message() {
        let mut opened = Vec::new();
        let mut open = |p: &Value| {
            opened.push(p["image_url"]["url"].as_str().map(str::to_string));
            Ok(Picture::blank(opened.len() as u128, 1, 1))
        };
        let v = json(r#"{"role":"user","content":[{"type":"text","text":"\u00e9a"},{"type":"image_url","image_url":{"url":"x"}},{"type":"text","text":"b"},{"type":"image_url","image_url":"y"}]}"#);
        let m = message(&v, &mut open).unwrap_or_else(|f| panic!("{}", f.2));
        assert_eq!(m.content, "\u{e9}ab");
        assert_eq!(m.pictures.iter().map(|p| (p.0, p.1.key)).collect::<Vec<_>>(), [(3, 1), (4, 2)]);
        assert_eq!(opened, [Some("x".to_string()), None]);
        let sound = json(r#"{"role":"user","content":[{"type":"input_audio","input_audio":{}}]}"#);
        assert!(message(&sound, &mut |_| unreachable!()).is_err_and(|f| f.0 == 400 && f.2.contains("input_audio")));
        assert!(picture(None, &json(r#"{"image_url":"data:,"}"#)).is_err_and(|f| f.0 == 400 && f.2.contains("cannot see")));
    }

    #[test]
    fn what_a_history_holds_never_ends_a_conversation() {
        let read = |s: &str| message(&json(s), &mut |_| unreachable!());
        let call = |args: Value| {
            let f = obj([("name", "w".into()), ("arguments", args)]);
            let m = obj([("role", "assistant".into()), ("tool_calls", vec![obj([("function", f)])].into())]);
            message(&m, &mut |_| unreachable!()).unwrap_or_else(|f| panic!("{}", f.2)).calls[0].args.to_string()
        };
        for broken in [r#""just text""#, r#"{"path": "a"#, "[1, 2]", "not json", "null"] {
            assert_eq!(call(broken.into()), obj([("arguments", broken.into())]).to_string(), "{broken}");
        }
        assert_eq!(call(json("[1]")), r#"{"arguments":"[1]"}"#);
        for (sent, kept) in [(Value::from(r#"{"a":1}"#), r#"{"a":1}"#), (json(r#"{"a":1}"#), r#"{"a":1}"#), (" ".into(), "{}"), (Value::Null, "{}")] {
            assert_eq!(call(sent), kept);
        }
        for (more, want) in [
            (r#""reasoning_content":"a""#, "a"),
            (r#""reasoning":[{"type":"text","text":"a"},"b"]"#, "ab"),
            (r#""reasoning_content":null,"reasoning":"c""#, "c"),
            (r#""reasoning_content":[]"#, ""),
        ] {
            let m = read(&format!(r#"{{"role":"assistant",{more}}}"#)).unwrap_or_else(|f| panic!("{}", f.2));
            assert_eq!(m.thought, want, "{more}");
        }
        for (name, value) in [("reasoning_content", "5"), ("reasoning_content", "{}"), ("reasoning", r#"[{"type":"image_url"}]"#)] {
            assert!(read(&format!(r#"{{"role":"assistant","{name}":{value}}}"#)).is_err_and(|f| f.0 == 400 && f.3 == Some(name)), "{value}");
        }
    }

    #[test]
    fn stop_texts_are_about_the_answer_alone() {
        let stops = vec!["END".to_string()];
        let mut s = Stopper { stops: &stops, held: String::new(), hit: false };
        let mut got = Vec::new();
        let t = |s: &str| Piece::Text(s.into());
        let th = |s: &str| Piece::Thought(s.into());
        for p in [th("the END"), t("a E"), th("x"), t("b EN"), t("D c"), th("y")] {
            s.pass(p, &mut |p| got.push(p));
        }
        s.end(&mut |p| got.push(p));
        assert_eq!(got, [th("the END"), t("a "), t("E"), th("x"), t("b ")]);
    }

    #[test]
    fn speeds_are_numbers_even_when_nothing_was_done() {
        let mut st = Stats::default();
        st.prompt = 5;
        let none = timings(&st);
        assert_eq!((none["prompt_per_second"].as_f64(), none["predicted_per_token_ms"].as_f64()), (Some(0.0), Some(0.0)));
        (st.prompt, st.reused, st.prompt_s) = (30, 10, 0.5);
        let some = timings(&st);
        assert_eq!((some["cache_n"].as_f64(), some["prompt_n"].as_f64(), some["prompt_per_second"].as_f64()), (Some(10.0), Some(20.0), Some(40.0)));
    }

    fn stats(prompt: usize, reused: usize, new: usize, prompt_s: f64, decode_s: f64) -> Stats {
        let mut st = Stats::default();
        (st.prompt, st.reused, st.new, st.prompt_s, st.decode_s) = (prompt, reused, new, prompt_s, decode_s);
        st
    }

    /// The lines of /metrics that hold a value.
    fn values_of(meter: &Mutex<Meter>) -> Vec<String> {
        metrics(meter).lines().filter(|l| !l.starts_with('#')).map(str::to_string).collect()
    }

    fn lines(v: [&str; 8]) -> Vec<String> {
        let names = ["prompt_tokens_total", "prompt_seconds_total", "tokens_predicted_total", "tokens_predicted_seconds_total", "prompt_tokens_seconds", "predicted_tokens_seconds", "requests_processing", "requests_deferred"];
        names.iter().zip(v).map(|(n, v)| format!("llamacpp:{n} {v}")).collect()
    }

    #[test]
    fn metrics_add_the_answer_being_made_to_the_finished_ones() {
        let meter = Mutex::new(Meter::default());
        for st in [stats(30, 10, 50, 0.5, 2.0), stats(100, 90, 10, 0.25, 0.5)] {
            Queued::new(&meter).start().see(&st);
        }
        let run = Queued::new(&meter).start();
        let next = Queued::new(&meter);
        run.see(&stats(200, 80, 20, 1.5, 2.0));
        run.see(&stats(200, 80, 40, 1.5, 4.0));
        assert_eq!(values_of(&meter), lines(["150", "2.25", "100", "6.5", "80", "10", "1", "1"]));
        drop((run, next));
        assert_eq!(values_of(&meter), lines(["150", "2.25", "100", "6.5", "80", "10", "0", "0"]));
        let text = metrics(&meter);
        assert!(text.starts_with("# HELP llamacpp:prompt_tokens_total "), "{text}");
        assert!(text.contains("\n# TYPE llamacpp:prompt_tokens_total counter\nllamacpp:prompt_tokens_total 150\n"), "{text}");
        assert!(text.contains("\n# TYPE llamacpp:requests_deferred gauge\nllamacpp:requests_deferred 0\n"), "{text}");
        assert_eq!((text.matches("# HELP ").count(), text.matches("# TYPE ").count()), (8, 8));
    }

    #[test]
    fn metrics_are_zero_when_nothing_ran() {
        let meter = Mutex::new(Meter::default());
        assert_eq!(values_of(&meter), lines(["0"; 8]));
        // an answer given up while its prompt was read: nothing is known to be done
        Queued::new(&meter).start().see(&stats(500, 20, 0, 0.0, 0.0));
        assert_eq!(values_of(&meter), lines(["0"; 8]));
        let text = metrics(&meter);
        assert!(!text.contains("NaN") && !text.contains("inf"), "{text}");
    }

    #[test]
    fn an_answer_that_ends_early_is_counted_once() {
        let meter = Mutex::new(Meter::default());
        let queued = Queued::new(&meter);
        assert_eq!(values_of(&meter)[6..], lines(["0", "0", "0", "0", "0", "0", "0", "1"])[6..]);
        drop(queued);
        let crashed = catch_unwind(AssertUnwindSafe(|| {
            let _queued = Queued::new(&meter);
            let run = Queued::new(&meter).start();
            run.see(&stats(8, 0, 4, 0.5, 1.0));
            // a crash while the numbers are held must not end /metrics
            let _held = meter.lock().unwrap_or_else(PoisonError::into_inner);
            panic!("on purpose");
        }));
        assert!(crashed.is_err() && meter.is_poisoned());
        assert_eq!(values_of(&meter), lines(["8", "0.5", "4", "1", "16", "4", "0", "0"]));
    }

    #[test]
    fn stop_text_split_over_tokens_is_never_sent() {
        let stops = vec!["END".to_string()];
        let mut s = Stopper { stops: &stops, held: String::new(), hit: false };
        assert_eq!(s.push("hello E"), "hello ");
        assert_eq!(s.push("N"), "");
        assert_eq!(s.push("D more"), "");
        assert!(s.hit);
        let mut s = Stopper { stops: &stops, held: String::new(), hit: false };
        assert_eq!(s.push("E"), "");
        assert_eq!(s.push("asy"), "Easy");
    }

    /// A model that answers every prompt with the tokens it was given.
    struct Fake {
        text: Vec<u32>,
        /// Where the answer begins.
        start: usize,
        answer: Vec<u32>,
        /// Tokens it has read, and how long 64 of them take.
        fed: Arc<AtomicUsize>,
        slow: Duration,
        /// For the disk only, with how often it was written to.
        gpu: Option<Gpu>,
        saves: Arc<AtomicUsize>,
    }

    impl Model for Fake {
        fn facts(&self) -> Facts {
            Facts { ctx: 1 << 20, weight_bytes: 0, batch: 1, drafts: false, rewinds: true, fetches: false }
        }
        fn gpu(&self) -> &Gpu {
            self.gpu.as_ref().expect("a GPU")
        }
        /// Takes until somebody waits, the first time.
        fn keep(&mut self, _: &mut crate::model::Shelf, stop: &mut dyn FnMut() -> bool) -> io::Result<Saved> {
            match self.saves.fetch_add(1, Relaxed) {
                0 => {
                    while !stop() {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    Ok(Saved::Stopped)
                }
                1 => Ok(Saved::Whole { rows: vec![1], snaps: 0 }),
                _ => panic!("a mistake in the model"),
            }
        }
        fn stamped(&self, _: usize, _: &mut Vec<&'static str>) -> io::Result<Cmd> {
            unimplemented!()
        }
        fn text(&self) -> &[u32] {
            &self.text
        }
        fn forward(&mut self, _: &[u32], parents: &[usize], _: Sampling) -> io::Result<Vec<u32>> {
            // the length of the text after each row
            let mut after: Vec<usize> = Vec::new();
            for p in parents {
                after.push(after.get(*p).map_or(self.text.len(), |n| *n) + 1);
            }
            Ok(after.iter().map(|n| n.checked_sub(self.start).and_then(|i| self.answer.get(i)).copied().unwrap_or(END)).collect())
        }
        fn commit(&mut self, tokens: &[u32], rows: &[usize]) {
            self.text.extend(rows.iter().map(|&r| tokens[r]));
        }
        fn truncate(&mut self, n: usize) -> io::Result<()> {
            self.text.truncate(n);
            Ok(())
        }
        fn left(&self, _: Option<usize>, n: usize) -> usize {
            n
        }
        fn feed_while(&mut self, tokens: &[u32], _: Sampling, all: bool, go_on: &dyn Fn(usize) -> bool) -> io::Result<Vec<u32>> {
            let mut next = Vec::new();
            for ch in tokens.chunks(64) {
                if !go_on(self.text.len()) {
                    break;
                }
                std::thread::sleep(self.slow);
                self.fed.fetch_add(ch.len(), Relaxed);
                self.text.extend(ch);
                next.resize(next.len() + ch.len(), self.answer.first().copied().unwrap_or(END));
            }
            self.start = self.text.len();
            if !all {
                next.drain(..if next.len() == tokens.len() { next.len() - 1 } else { next.len() });
            }
            Ok(next)
        }
    }

    const MARKS: [&str; 6] = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_start|>", "<|im_end|>"];
    /// The token of `<|im_end|>`.
    const END: u32 = 256 + 5;

    /// A server around a model that says `answer`, marks included.
    fn app(answer: &str, slow: Duration) -> (App, Arc<AtomicUsize>) {
        let words = Words::of_bytes(&MARKS, "qwen4exp");
        let answer = words.tok.encode_part(answer).expect("tokens").into_iter().map(|t| t as u32).collect();
        let fed = Arc::new(AtomicUsize::new(0));
        let fake = Fake { text: Vec::new(), start: 0, answer, fed: fed.clone(), slow, gpu: None, saves: Default::default() };
        let usual = Usual { sampling: Sampling::default(), max: usize::MAX, effort: Effort::High, progress: false };
        let session = Session { dec: Decoder::new(Box::new(fake), None, vec![END]).expect("decoder"), words: words.clone(), shelf: None, usual };
        let app = App { model: "m".into(), words, ctx: 1 << 20, usual, note_after: QUIET, shelf: None, since: 0, broken: AtomicBool::new(false), session: Mutex::new(session), ids: AtomicU64::new(1), open: AtomicUsize::new(0), air: AtomicU64::new(0), meter: Mutex::default(), turns: AtomicU64::new(0), kept: AtomicU64::new(0) };
        (app, fed)
    }

    /// The chat is written once nobody asks for anything, a request does not
    /// wait for that, and nothing is written twice.
    #[test]
    fn a_chat_is_kept_when_nobody_waits() {
        let root = std::env::temp_dir().join(format!("magic-server-{}", std::process::id()));
        let (app, _) = app("Yes.<|im_end|>", Duration::ZERO);
        let saves = Arc::new(AtomicUsize::new(0));
        {
            let mut s = app.session.lock().expect("session");
            let fake = Fake { text: Vec::new(), start: 0, answer: vec![END], fed: Default::default(), slow: Duration::ZERO, gpu: Some(Gpu::open().expect("a GPU")), saves: saves.clone() };
            s.dec = Decoder::new(Box::new(fake), None, vec![END]).expect("decoder");
            s.dec.keep_in(&root, &[], 1 << 30).expect("a folder");
        }
        let ask = || answer(&app, &post(&format!(r#"{{"messages":[{{"role":"user","content":"{}"}}]}}"#, "a".repeat(3000))));
        let count = || saves.load(Relaxed);
        let soon = Duration::from_millis(50);
        keep(&app, soon);
        assert_eq!(count(), 0, "nothing was said yet");
        ask();
        std::thread::scope(|sc| {
            sc.spawn(|| keep(&app, soon));
            while count() == 0 {
                std::thread::sleep(Duration::from_millis(1));
            }
            // it is being written, for as long as nobody waits
            let t = Instant::now();
            assert!(ask().starts_with("HTTP/1.1 200 "));
            assert!(t.elapsed() < Duration::from_secs(1), "the request waited for the disk");
        });
        // another request within the time: that one's connection will do it
        std::thread::scope(|sc| {
            sc.spawn(|| keep(&app, Duration::from_millis(600)));
            std::thread::sleep(Duration::from_millis(100));
            ask();
        });
        assert_eq!(count(), 1);
        keep(&app, soon);
        assert_eq!(count(), 2, "what was stopped is written later");
        keep(&app, soon);
        assert_eq!(count(), 2, "written twice");
        // a panic costs the copy and not the server
        ask();
        keep(&app, soon);
        assert_eq!(count(), 3);
        assert!(!app.session.is_poisoned() && ask().starts_with("HTTP/1.1 200 "));
        drop(app);
        std::fs::remove_dir_all(&root).expect("the folder");
    }

    const CHAT: &str = "/v1/chat/completions";

    fn post(body: &str) -> Vec<u8> {
        format!("POST {CHAT} HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}", body.len()).into_bytes()
    }

    /// What a client gets for the bytes it sends, until the server closes.
    fn answer(app: &App, request: &[u8]) -> String {
        let (sock, mut client) = line_to_client();
        std::thread::scope(|s| {
            s.spawn(|| serve(app, sock));
            client.write_all(request).expect("sent");
            let mut got = String::new();
            client.read_to_string(&mut got).expect("an answer");
            got
        })
    }

    /// Thoughts, text, calls and why it ended, from an answer or a stream.
    fn heard(got: &str) -> [String; 4] {
        let (head, body) = got.split_once("\r\n\r\n").expect("a head");
        assert!(head.starts_with("HTTP/1.1 200 "), "{got}");
        let mut all: [String; 4] = Default::default();
        let mut take = |m: &Value, why: &Value| {
            all[0] += m["reasoning_content"].as_str().unwrap_or_default();
            all[1] += m["content"].as_str().unwrap_or_default();
            for c in m["tool_calls"].as_array().unwrap_or_default() {
                all[2] += &format!("{}{}", c["function"]["name"].as_str().expect("name"), c["function"]["arguments"].as_str().expect("arguments"));
            }
            all[3] += why.as_str().unwrap_or_default();
        };
        if head.contains("event-stream") {
            assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
            for e in body.split("\n\n").filter_map(|e| e.strip_prefix("data: ")).filter(|e| *e != "[DONE]") {
                let e = json(e);
                let c = &e["choices"].as_array().expect("choices")[0];
                take(&c["delta"], &c["finish_reason"]);
            }
        } else {
            let r = json(body);
            let c = &r["choices"].as_array().expect("choices")[0];
            take(&c["message"], &c["finish_reason"]);
        }
        all
    }

    #[test]
    fn a_stream_says_the_same_as_a_whole_answer() {
        let call = "<tool_call>\n<function=w>\n<parameter=text>\n\u{1f600}\n</parameter>\n</function>\n</tool_call>";
        let args = "w{\"text\":\"\u{1f600}\"}";
        for (says, more, want) in [
            ("h\u{e9} \u{1f600}</think>\u{4f60} END b", "", ["h\u{e9} \u{1f600}", "\u{4f60} END b", "", "stop"]),
            ("END</think>\u{4f60} END b", r#","stop":["ND b","END"]"#, ["END", "\u{4f60} ", "", "stop"]),
            ("x</think>\u{4f60} EN", r#","stop":"END""#, ["x", "\u{4f60} EN", "", "stop"]),
            ("x</think>abcdef", r#","max_tokens":4"#, ["x", "ab", "", "length"]),
            ("x</think>abc", r#","max_tokens":0"#, ["", "", "", "length"]),
            ("x</think>\u{1f600}", r#","max_tokens":4"#, ["x", "\u{fffd}", "", "length"]),
            (&format!("x</think>a{call}"), "", ["x", "a", args, "tool_calls"]),
            (&format!("x</think>{call}{call}"), r#","parallel_tool_calls":false"#, ["x", "", args, "tool_calls"]),
        ] {
            let (app, _) = app(says, Duration::ZERO);
            for stream in ["false", "true"] {
                let body = format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"tools":[{{"name":"w"}}],"stream":{stream}{more}}}"#);
                assert_eq!(heard(&answer(&app, &post(&body))), want, "{says} {more} {stream}");
            }
        }
    }

    /// Clients in Python send the letters of a header as Latin-1.
    #[test]
    fn a_header_may_hold_any_bytes() {
        let (app, _) = app("", Duration::ZERO);
        let got = answer(&app, b"GET /v1/models HTTP/1.1\r\nX-Title: Caf\xe9\r\n\r\n");
        assert!(got.starts_with("HTTP/1.1 200 "), "{got}");
    }

    /// The rest of a long line is no line of its own.
    #[test]
    fn a_long_header_does_not_end_the_others() {
        let all = AtomicU64::new(0);
        let read = |n: usize| {
            let (mut sock, mut client) = line_to_client();
            client.write_all(format!("POST / HTTP/1.1\r\nA: {}\r\nContent-Length: 4\r\n\r\nabcd", "x".repeat(n - 3)).as_bytes()).expect("sent");
            client.shutdown(Shutdown::Write).expect("closed");
            read_request(&mut sock, Air::new(&all, 1 << 20)).map(|r| r.body).map_err(|f| f.0)
        };
        for n in [16 << 10, 20 << 10] {
            assert_eq!(read(n), Ok(b"abcd".to_vec()), "{n}");
        }
        assert_eq!(read(70 << 10), Err(400));
    }

    /// Bytes after the request, for example the line end that some clients
    /// add, must not hide that the client is gone.
    #[test]
    fn a_client_that_sent_too_much_is_missed_too() {
        let (app, fed) = app("x</think>ok", Duration::from_millis(5));
        let (sock, mut client) = line_to_client();
        std::thread::scope(|s| {
            let done = s.spawn(|| serve(&app, sock));
            client.write_all(&post(&format!(r#"{{"messages":[{{"role":"user","content":"{}"}}]}}"#, "a".repeat(64 * 600)))).expect("sent");
            std::thread::sleep(Duration::from_millis(300));
            client.write_all(b"\r\n").expect("sent");
            std::thread::sleep(Duration::from_millis(50));
            drop(client);
            done.join().expect("no panic");
        });
        let fed = fed.load(Relaxed);
        assert!(fed < 64 * 400, "{fed} tokens were read for nobody");
    }

    /// Whoever marks text in the server's window stops all that is printed there.
    #[test]
    fn a_terminal_that_stands_still_holds_up_nobody() {
        let (app, _) = app("x</think>ok", Duration::ZERO);
        // the answer while nothing can be printed, and the connections that count after it
        let ask = || {
            std::thread::scope(|s| {
                let stuck = io::stderr().lock();
                let (sock, mut client) = line_to_client();
                s.spawn(|| serve(&app, sock));
                client.write_all(&post(r#"{"messages":[{"role":"user","content":"hi"}]}"#)).expect("sent");
                client.set_read_timeout(Some(Duration::from_secs(3))).expect("a limit");
                let mut got = String::new();
                let read = client.read_to_string(&mut got).map_err(|e| e.kind());
                std::thread::sleep(Duration::from_millis(200));
                let open = app.open.load(Relaxed);
                drop(stuck);
                (read.map(|_| got[..12].to_string()), open)
            })
        };
        let fine = ask();
        let _ = catch_unwind(AssertUnwindSafe(|| {
            let _held = app.session.lock();
            panic!("on purpose");
        }));
        assert_eq!([fine, ask()], [(Ok("HTTP/1.1 200".into()), 0), (Ok("HTTP/1.1 503".into()), 0)]);
    }

    /// Arguments are JSON inside a text, so `values` has not counted them.
    #[test]
    fn long_arguments_are_refused_before_they_are_read() {
        let (mut app, _) = app("", Duration::ZERO);
        app.ctx = 300;
        let args = format!("[{}0]", "0,".repeat(300 * 32));
        // the second message is wrong, but nobody gets that far
        let body = format!(r#"{{"messages":[{{"role":"assistant","tool_calls":[{{"function":{{"name":"w","arguments":"{args}"}}}}]}},{{}}]}}"#);
        assert_eq!(parse(&app, true, body.as_bytes()).err().map(|f| f.1), Some(Some("context_length_exceeded")));
    }

    #[test]
    fn the_address_that_is_shown_can_be_used() {
        for host in ["127.0.0.1", "::1"] {
            let (_l, url) = listen(host, 0).expect("a port");
            let at = url.trim_start_matches("http://").trim_end_matches("/v1");
            assert!(TcpStream::connect(at).is_ok(), "{url}");
        }
    }

    /// Against the plain way: look at all of the text after every piece.
    #[test]
    fn any_answer_in_any_pieces_is_cut_at_the_first_stop_text() {
        let mut state = 7u64;
        let mut draw = |n: usize| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (state >> 33) as usize % n
        };
        let mut hits = 0;
        for _ in 0..20_000 {
            let mut some = |most: usize| (0..1 + draw(most)).map(|_| ["a", "b", "\u{e9}"][draw(3)]).collect::<String>();
            let stops: Vec<String> = (0..2).map(|_| some(4)).collect();
            let pieces: Vec<String> = (0..6).map(|_| some(3)).collect();
            let whole = pieces.concat();
            let ends: Vec<usize> = (1..=6).map(|n| pieces[..n].concat().len()).collect();
            let mut s = Stopper { stops: &stops, held: String::new(), hit: false };
            let mut got = String::new();
            let mut keep = |p| if let Piece::Text(t) = p { got += &t };
            pieces.into_iter().for_each(|p| s.pass(Piece::Text(p), &mut keep));
            s.end(&mut keep);
            let cut = ends.iter().find_map(|&n| stops.iter().filter_map(|x| whole[..n].find(x.as_str())).min());
            hits += usize::from(cut.is_some());
            assert_eq!((&got[..], s.hit), (&whole[..cut.unwrap_or(whole.len())], cut.is_some()), "{whole} {stops:?}");
        }
        assert!((1000..19_000).contains(&hits), "{hits}");
    }

    #[test]
    fn notes_in_front_of_the_thoughts_are_cut_off() {
        let rule = "\u{2501}".repeat(5);
        let swap = format!("{rule}\nllama-swap loading model: magic-rvn\n\nWarming up ...\nDone! (13.28s)\n{rule}\n \n");
        let ours = format!("{rule}\nmagic is reading the chat: 9 tokens, 0 known already\n\n10% \n{rule}\n \n");
        let drawn = format!("{rule}\nmy table\n{rule}\n \nmore");
        let short = "\u{2501}\u{2501}\nllama-swap loading model: x\n\u{2501}\u{2501}\nhi";
        for (sent, kept) in [
            ("just thoughts\n \n", "just thoughts\n \n"),
            ("", ""),
            (&format!("{swap}I think"), "I think"),
            (&format!("{swap}{ours}\n  I think \n"), "\n  I think \n"),
            (&format!("{swap}{ours}"), ""),
            // no space line after it, and nothing at all after it
            (&format!("{rule}\n{SWAP} x\n{rule}\n  two"), "  two"),
            (&format!("{rule}\n{SWAP} x\n{rule}"), ""),
            // broken off while waiting
            (&format!("{rule}\n{OURS} 9 tokens\n\n10% "), ""),
            (&format!("{swap}{rule}\n{SWAP} y"), ""),
            (&drawn, &drawn),
            (short, short),
            (&format!("first {swap}"), &format!("first {swap}")),
            (&format!("first\n{swap}then"), &format!("first\n{swap}then")),
        ] {
            for name in ["reasoning_content", "reasoning"] {
                let (a, b) = sent.split_at(sent.len().min(3));
                for value in [Value::from(sent), vec![obj([("text", a.into())]), b.into()].into()] {
                    let m = obj([("role", "assistant".into()), (name, value)]);
                    let m = message(&m, &mut |_| unreachable!()).unwrap_or_else(|f| panic!("{}", f.2));
                    assert_eq!(m.thought, kept, "{name} {sent:?}");
                }
            }
        }
    }

    /// The changes of a stream in their order, each with its kind.
    fn changes(got: &str) -> Vec<(String, String)> {
        let events = got.split("\n\n").filter_map(|e| e.strip_prefix("data: ")).filter(|e| *e != "[DONE]");
        let kinds = |e: Value| ["reasoning_content", "content"].into_iter().filter_map(move |k| e["choices"].as_array()?.first()?["delta"][k].as_str().filter(|s| !s.is_empty()).map(|s| (k.to_string(), s.to_string()))).collect::<Vec<_>>();
        events.flat_map(|e| kinds(json(e))).collect()
    }

    #[test]
    fn a_long_reading_is_shown_and_is_no_part_of_the_answer() {
        let long = "a".repeat(64 * 30);
        let ask = |progress: bool, after: Duration, stream: bool| {
            let (mut app, _) = app("x</think>ok", Duration::ZERO);
            (app.usual.progress, app.note_after) = (progress, after);
            let body = format!(r#"{{"messages":[{{"role":"user","content":"{long}"}}],"stream":{stream},"stream_options":{{"include_usage":true}}}}"#);
            let got = answer(&app, &post(&body));
            let tokens = parse(&app, true, body.as_bytes()).unwrap_or_else(|f| panic!("{}", f.2)).prompt.tokens.len();
            (got, tokens)
        };
        let plain = changes(&ask(false, Duration::ZERO, true).0);
        assert!(plain.iter().all(|c| !c.1.contains(RULE)), "{plain:?}");
        // off by default, and a prompt that is read fast enough says nothing
        assert!(!Settings::default().progress);
        assert_eq!(changes(&ask(true, QUIET, true).0), plain);
        assert!(!ask(true, Duration::ZERO, false).0.contains(RULE));

        let (got, total) = ask(true, Duration::ZERO, true);
        let shown = changes(&got);
        let end = shown.iter().position(|c| c.1 == format!("\n{RULE}\n \n")).expect("closed");
        assert_eq!(shown[0].1, format!("{RULE}\n{OURS} {total} tokens, 0 known already\n\n"));
        assert!(shown[..=end].iter().all(|c| c.0 == "reasoning_content"), "{shown:?}");
        let tenths: Vec<&str> = shown[1..end].iter().map(|c| c.1.as_str()).collect();
        assert_eq!(tenths, (1..=10).map(|i| format!("{i}0% ")).collect::<Vec<_>>());
        assert_eq!(shown[end + 1..], plain[..]);
        // the counts are those of the answer alone
        let counted = |got: &str| got.lines().find(|l| l.contains("completion_tokens")).map(|l| json(&l[6..])["usage"].to_string());
        assert_eq!(counted(&got), counted(&ask(false, Duration::ZERO, true).0));

        // sent back as history it is as if there never had been a note
        let (app, _) = app("", Duration::ZERO);
        let prompt = |changes: &[(String, String)]| {
            let of = |kind: &str| changes.iter().filter(|c| c.0 == kind).map(|c| c.1.as_str()).collect::<String>();
            let said = obj([("role", "assistant".into()), ("reasoning_content", of("reasoning_content").into()), ("content", of("content").into())]);
            let user = obj([("role", "user".into()), ("content", "hi".into())]);
            let body = obj([("messages", vec![user.clone(), said, user].into())]).to_string();
            parse(&app, true, body.as_bytes()).unwrap_or_else(|f| panic!("{}", f.2)).prompt.tokens
        };
        assert_eq!(prompt(&shown), prompt(&plain));
    }

    #[test]
    fn a_note_tells_each_tenth_once_and_is_closed_when_it_goes() {
        let said = RefCell::new(Vec::new());
        let tell = |v: Value, _: Option<&Stats>| said.borrow_mut().push(v["reasoning_content"].as_str().expect("a thought").to_string());
        let mut note = Note::new(&tell, Some(Duration::ZERO), 1100);
        // 1000 to read: none, then three tenths at once, the same again, one more
        [100, 150, 450, 460, 500].into_iter().for_each(|known| note.at(known));
        drop(note);
        let start = format!("{RULE}\n{OURS} 1100 tokens, 100 known already\n\n");
        assert_eq!(said.take(), [&start[..], "30% ", "40% ", &format!("\n{RULE}\n \n")]);
        let mut note = Note::new(&tell, None, 1100);
        note.at(0);
        note.finish();
        drop(note);
        assert!(said.take().is_empty());
    }

    #[test]
    fn a_client_that_goes_while_its_prompt_is_read_leaves_a_line() {
        let (app, _) = app("x</think>ok", Duration::from_millis(5));
        let body = format!(r#"{{"messages":[{{"role":"user","content":"{}"}}]}}"#, "a".repeat(64 * 600));
        let job = parse(&app, true, body.as_bytes()).unwrap_or_else(|f| panic!("{}", f.2));
        let (mut sock, client) = line_to_client();
        drop(client);
        let line = complete(&app, &job, &mut sock).unwrap_or_else(|f| panic!("{}", f.2)).expect("a line");
        let total = job.prompt.tokens.len();
        assert!(line.starts_with("given up: ") && line.contains(&format!(" of {total} prompt tokens known after ")), "{line}");
        let known: usize = line.split(' ').nth(2).and_then(|n| n.parse().ok()).expect("a number");
        assert!(known > 0 && known < total, "{line}");
    }
}
