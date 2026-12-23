//! OpenAI-compatible HTTP server on the standard library.
//!
//!   POST /v1/chat/completions   (stream or not)
//!   POST /v1/completions        (stream or not)
//!   GET  /v1/models             (also /v1/models/<name>)
//!   GET  /health

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::chat::{Call, Effort, Message, Piece, Reader};
use crate::decode::{Prompt, Stats};
use crate::image;
use crate::json::{self, Value, obj};
use crate::rows::{Sampling, seed};
use crate::session::{Session, Usual};
use crate::vision::{Picture, Shelf};

/// Enough for a long conversation with pictures.
const MAX_BODY: usize = 64 << 20;
const MAX_CONNECTIONS: usize = 64;

struct App {
    model: String,
    session: Mutex<Session>,
    ctx: usize,
    usual: Usual,
    /// Opens pictures, if the model can see any.
    shelf: Option<Arc<Shelf>>,
    efforts: &'static [Effort],
    /// When it was loaded.
    since: u64,
    ids: AtomicU64,
    open: AtomicUsize,
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// An HTTP status, a word for programs if there is one, and a text for people.
struct Fail(u16, Option<&'static str>, String);

impl From<io::Error> for Fail {
    fn from(e: io::Error) -> Self {
        Fail(if e.kind() == io::ErrorKind::InvalidInput { 400 } else { 500 }, None, e.to_string())
    }
}

impl Fail {
    fn body(&self) -> Value {
        let kind = if self.0 < 500 { "invalid_request_error" } else { "server_error" };
        obj([("error", obj([("message", self.2.as_str().into()), ("type", kind.into()), ("param", Value::Null), ("code", self.1.map_or(Value::Null, Value::from))]))])
    }
}

fn bad(m: impl Into<String>) -> Fail {
    Fail(400, None, m.into())
}

/// Clients shorten the conversation when they meet this word.
fn too_long(prompt: &str, ctx: usize) -> Fail {
    Fail(400, Some("context_length_exceeded"), format!("the prompt has {prompt} tokens, but the maximum context length is {ctx} tokens"))
}

fn reply(s: &mut TcpStream, code: u16, body: &Value) -> io::Result<()> {
    let b = body.to_string();
    let why = match code {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    };
    s.write_all(format!("HTTP/1.1 {code} {why}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len()).as_bytes())?;
    s.flush()
}

struct Request {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn read_request(s: &mut TcpStream) -> Result<Request, Fail> {
    let mut r = BufReader::new(s.try_clone()?);
    let line = |r: &mut BufReader<TcpStream>| -> Result<String, Fail> {
        let mut l = String::new();
        r.by_ref().take(16 << 10).read_line(&mut l).map_err(|_| bad("unreadable request"))?;
        Ok(l.trim_end().to_string())
    };
    let first = line(&mut r)?;
    let mut w = first.split_whitespace();
    let (Some(method), Some(path)) = (w.next(), w.next()) else { return Err(bad("not an HTTP request")) };
    let (mut len, mut go_on) = (0usize, false);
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
                "transfer-encoding" => return Err(bad("chunked requests are not supported; send Content-Length")),
                "expect" => go_on = true,
                _ => {}
            }
        }
    }
    if len > MAX_BODY {
        return Err(Fail(413, None, format!("request is larger than {} MB", MAX_BODY >> 20)));
    }
    if go_on {
        s.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
    }
    let mut body = vec![0; len];
    r.read_exact(&mut body).map_err(|_| bad("request ended early"))?;
    Ok(Request { method: method.into(), path: path.split('?').next().unwrap_or("").into(), body })
}

/// The picture of an `image_url` part.
fn picture(shelf: Option<&Shelf>, part: &Value) -> Result<Arc<Picture>, Fail> {
    let shelf = shelf.ok_or_else(|| bad("this model cannot see pictures"))?;
    let address = &part["image_url"];
    let address = address["url"].as_str().or_else(|| address.as_str()).ok_or_else(|| bad("an image_url part has no url"))?;
    let unread = |e: io::Error| Fail(400, Some("invalid_image"), e.to_string());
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

/// One message of the request.
fn message(m: &Value, open: &mut impl FnMut(&Value) -> Result<Arc<Picture>, Fail>) -> Result<Message, Fail> {
    let text = |k: &str| m[k].as_str().map(str::to_string);
    let calls = m["tool_calls"].as_array().unwrap_or_default().iter().map(|c| {
        let f = &c["function"];
        let args = match &f["arguments"] {
            Value::Str(s) if !s.trim().is_empty() => json::parse(s.as_bytes()).map_err(|e| bad(format!("the arguments of a tool call are not JSON: {e}")))?,
            Value::Str(_) | Value::Null => obj([]),
            v => v.clone(),
        };
        let name = f["name"].as_str().ok_or_else(|| bad("a tool call has no name"))?.to_string();
        Ok(Call { id: c["id"].as_str().unwrap_or_default().to_string(), name, args })
    });
    let role = text("role").ok_or_else(|| bad("a message has no role"))?;
    let (content, pictures) = content(&m["content"], open)?;
    Ok(Message {
        role,
        content,
        pictures,
        thought: text("reasoning_content").or_else(|| text("reasoning")).unwrap_or_default(),
        calls: calls.collect::<Result<_, Fail>>()?,
        answers: text("tool_call_id"),
    })
}

/// How long the model may think, in the ways clients ask for it.
fn effort(v: &Value, usual: Effort) -> Result<Effort, Fail> {
    let more = &v["chat_template_kwargs"];
    let asked = [&v["reasoning_effort"], &v["reasoning"]["effort"], &more["reasoning_effort"]].into_iter().find(|e| **e != Value::Null);
    let named = |e: &Value| e.as_str().and_then(Effort::named);
    let asked = asked.map(|e| named(e).ok_or_else(|| Fail(400, Some("unsupported_value"), format!("reasoning_effort cannot be {e}: use none, low, medium, high, xhigh or max")))).transpose()?;
    Ok(match (more["enable_thinking"].as_bool(), asked) {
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
            return Err(Fail(400, Some("unsupported_parameter"), format!("{name} is not supported yet; leave it out or send {nothing}")));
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
    /// End after the first tool call.
    one_call: bool,
    prompt: Prompt,
    max: usize,
    sm: Sampling,
    stop: Vec<String>,
    stream: bool,
    /// A last event with the token counts.
    usage: bool,
    /// The speed so far with every event.
    live: bool,
}

fn parse(app: &App, chat: bool, body: &[u8]) -> Result<Job, Fail> {
    let v: Value = json::parse(body).map_err(|e| bad(format!("invalid JSON: {e}")))?;
    possible(&v)?;
    let stop = match &v["stop"] {
        Value::Null => vec![],
        Value::Str(s) => vec![s.clone()],
        Value::Arr(a) => a.iter().filter_map(|s| s.as_str().map(str::to_string)).collect(),
        _ => return Err(bad("stop must be text or a list of texts")),
    };
    let max = v.get("max_completion_tokens").filter(|m| **m != Value::Null).or_else(|| v.get("max_tokens")).and_then(Value::as_u64).map_or(app.usual.max, |m| m as usize);
    // what the request does not say
    let usual = app.usual.sampling;
    let number = |k: &str, usual: f32, most: f32| match v[k].as_f64() {
        Some(n) if (0.0..=most as f64).contains(&n) => Ok(n as f32),
        Some(_) => Err(bad(format!("{k} must be between 0 and {most}"))),
        None => Ok(usual),
    };
    let temperature = number("temperature", usual.temperature, 10.0)?;
    // for the engine 0 means no limit, for a client only the likeliest token
    let top_p = match number("top_p", usual.top_p, 1.0)? {
        0.0 if v["top_p"].as_f64().is_some() => 1e-6,
        p => p,
    };
    let min_p = number("min_p", usual.min_p, 1.0)?;
    let top_k = v["top_k"].as_f64().map_or(usual.top_k, |k| k.clamp(0.0, 1e6) as u32);
    let seed = v["seed"].as_u64().map_or_else(seed, |s| (s ^ s >> 32) as u32);
    let effort = effort(&v, app.usual.effort)?;
    let tools = match (&v["tools"], &v["tool_choice"]) {
        (Value::Null, _) => Vec::new(),
        (Value::Arr(_), c) if c.as_str() == Some("none") => Vec::new(),
        (Value::Arr(t), Value::Null) => t.clone(),
        (Value::Arr(t), c) if c.as_str() == Some("auto") => t.clone(),
        (Value::Arr(_), _) => return Err(bad("tool_choice can only be auto or none")),
        _ => return Err(bad("tools must be a list")),
    };
    if tools.iter().any(|t| t.get("function").unwrap_or(t)["name"].as_str().is_none()) {
        return Err(bad("every tool needs a function with a name"));
    }
    // no text can fit whose tokens would have to be longer than this on average;
    // refuse it before it keeps the engine busy
    let fits = |bytes: usize| if bytes > app.ctx * 64 { Err(too_long("too many", app.ctx)) } else { Ok(()) };
    let prompt = if chat {
        let msgs = v["messages"].as_array().filter(|m| !m.is_empty()).ok_or_else(|| bad("messages is missing or empty"))?;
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
        lock(app).chat(&list, &tools, effort)?
    } else {
        let p = plain(&v["prompt"]).ok_or_else(|| bad("prompt must be one text"))?;
        fits(p.len())?;
        lock(app).encode(p)?.into()
    };
    Ok(Job {
        chat,
        effort,
        tools,
        one_call: v["parallel_tool_calls"].as_bool() == Some(false),
        prompt,
        max,
        sm: Sampling { temperature, seed, top_k, top_p, min_p },
        stop: stop.into_iter().filter(|s| !s.is_empty()).collect(),
        stream: v["stream"].as_bool().unwrap_or(false),
        usage: v["stream_options"]["include_usage"].as_bool().unwrap_or(false),
        live: v["timings_per_token"].as_bool().unwrap_or(false),
    })
}

fn lock(app: &App) -> std::sync::MutexGuard<'_, Session> {
    app.session.lock().unwrap_or_else(|e| e.into_inner())
}

/// Counts a connection for as long as it lives, even if its thread panics.
struct Open<'a>(&'a AtomicUsize);
impl Drop for Open<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Relaxed);
    }
}

/// Holds back text that might be the start of a stop sequence.
struct Stopper<'a> {
    stops: &'a [String],
    held: String,
    hit: bool,
}

impl Stopper<'_> {
    fn push(&mut self, s: &str) -> String {
        if self.hit {
            return String::new();
        }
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

/// The speeds, by the names of llama.cpp, which many clients can show.  Only the
/// last one is ours.
fn timings(st: &Stats) -> Value {
    let read = st.prompt - st.reused;
    let per = |a: f64, b: f64| if b > 0.0 { a / b } else { 0.0 };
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

/// Did the client hang up?  Nothing else is expected from it any more.
fn hung_up(sock: &TcpStream) -> bool {
    if sock.set_nonblocking(true).is_err() {
        return true;
    }
    let gone = match sock.peek(&mut [0]) {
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

/// One event of a stream, sent in one piece.
fn event(sock: &mut TcpStream, v: &Value) -> io::Result<()> {
    sock.write_all(format!("data: {v}\n\n").as_bytes())
}

fn complete(app: &App, job: &Job, sock: &mut TcpStream) -> Result<(), Fail> {
    let n = app.ids.fetch_add(1, Relaxed);
    let id = format!("{}-{:x}-{n}", if job.chat { "chatcmpl" } else { "cmpl" }, now());
    let created = now();
    let kind = match (job.chat, job.stream) {
        (true, true) => "chat.completion.chunk",
        (true, false) => "chat.completion",
        _ => "text_completion",
    };
    let wrap = |choices: Vec<Value>| vec![("id".to_string(), Value::from(id.as_str())), ("object".into(), kind.into()), ("created".into(), created.into()), ("model".into(), app.model.as_str().into()), ("choices".into(), choices.into())];
    let choice = |key: &str, val: Value, end: Option<&str>| obj([("index", 0usize.into()), (key, val), ("logprobs", Value::Null), ("finish_reason", end.map_or(Value::Null, Value::from))]);
    // one event: a change to the message, or for plain completions more text
    let piece = |change: Value, end: Option<&str>, speed: Option<Value>| {
        let (key, val) = if job.chat { ("delta", change) } else { ("text", change["content"].as_str().unwrap_or_default().into()) };
        let mut p = wrap(vec![choice(key, val, end)]);
        if job.usage {
            p.push(("usage".into(), Value::Null)); // the counts have an event of their own
        }
        p.extend(speed.map(|t| ("timings".to_string(), t)));
        Value::Obj(p)
    };
    let mut s = lock(app);
    let tok = s.tok.clone();
    // it may have waited long for its turn
    if hung_up(sock) {
        return Ok(());
    }
    // checked before the stream starts, so the client still gets a proper error
    if job.prompt.tokens.len() >= app.ctx {
        return Err(too_long(&job.prompt.tokens.len().to_string(), app.ctx));
    }
    if job.stream {
        write!(sock, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
        event(sock, &piece(obj([("role", "assistant".into()), ("content", "".into())]), None, None))?;
    }
    let mut voice = s.voice(job.chat, job.effort != Effort::Off);
    let mut stops = Stopper { stops: &job.stop, held: String::new(), hit: false };
    let mut reader = Reader::new(job.tools.clone());
    let mut full = Answer::default();
    // thoughts and tool calls are part of a conversation only
    let read = |r: &mut Reader, text: &str| if job.chat { r.push(text) } else { vec![Piece::Text(text.to_string())] };
    let mut thought = 0;
    let gone = AtomicBool::new(false);
    // a thread of its own writes to the client, so a slow one holds up nobody
    let (send, texts) = mpsc::channel::<(Value, Option<Value>)>();
    let result = std::thread::scope(|sc| {
        let out = &mut *sock;
        let (gone, piece) = (&gone, &piece);
        if job.stream {
            sc.spawn(move || {
                for (change, speed) in texts {
                    if event(out, &piece(change, None, speed)).is_err() {
                        gone.store(true, Relaxed);
                        return;
                    }
                }
            });
        } else {
            sc.spawn(move || {
                while let Err(mpsc::RecvTimeoutError::Timeout) = texts.recv_timeout(Duration::from_millis(200)) {
                    if hung_up(out) {
                        gone.store(true, Relaxed);
                        return;
                    }
                }
            });
        }
        let result = s.dec.generate(&job.prompt, job.max, job.sm, |t, st| {
            let text = stops.push(&voice.push(&tok, t));
            if !text.is_empty() {
                for p in read(&mut reader, &text) {
                    let change = full.add(p);
                    if job.stream {
                        let _ = send.send((change, job.live.then(|| timings(st))));
                    }
                }
            }
            thought += usize::from(reader.thinking());
            !gone.load(Relaxed) && !stops.hit && !(job.one_call && reader.called())
        });
        drop(s); // the next request can start while this one finishes writing
        drop(send);
        result
    });
    if gone.load(Relaxed) {
        return Ok(());
    }
    let st = match result {
        Ok(st) => st,
        Err(e) if job.stream => {
            event(sock, &Fail::from(e).body())?;
            sock.write_all(b"data: [DONE]\n\n")?;
            return Ok(());
        }
        Err(e) => return Err(e.into()),
    };
    let mut tail = Vec::new();
    if !stops.hit {
        let mut text = stops.push(&voice.finish());
        text.push_str(&std::mem::take(&mut stops.held));
        tail = if text.is_empty() { Vec::new() } else { read(&mut reader, &text) };
    }
    tail.extend(reader.finish());
    for p in tail {
        let change = full.add(p);
        if job.stream {
            event(sock, &piece(change, None, None))?;
        }
    }
    let end = match st.cut && !stops.hit {
        true => "length",
        false if reader.called() => "tool_calls",
        false => "stop",
    };
    eprintln!("{} prompt ({} reused) + {} new tokens, {:.0} tok/s, {:.2} tokens per pass", st.prompt, st.reused, st.new, st.speed(), st.per_pass());
    if job.stream {
        event(sock, &piece(obj([]), Some(end), Some(timings(&st))))?;
        if job.usage {
            let mut u = wrap(vec![]);
            u.extend([("usage".into(), usage(&st, thought)), ("timings".into(), timings(&st))]);
            event(sock, &Value::Obj(u))?;
        }
        sock.write_all(b"data: [DONE]\n\n")?;
    } else {
        let (key, val) = if job.chat { ("message", full.message()) } else { ("text", full.text.into()) };
        let mut r = wrap(vec![choice(key, val, Some(end))]);
        r.extend([("usage".into(), usage(&st, thought)), ("timings".into(), timings(&st))]);
        reply(sock, 200, &Value::Obj(r))?;
    }
    Ok(())
}

/// The model as an entry of the list, with what a client may ask of it.
fn card(app: &App) -> Value {
    let efforts = app.efforts.iter().map(|e| e.name().into()).collect::<Vec<Value>>();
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

fn handle(app: &App, sock: &mut TcpStream) -> Result<(), Fail> {
    let r = read_request(sock)?;
    match (r.method.as_str(), r.path.as_str()) {
        ("GET", "/health") => reply(sock, 200, &obj([("status", "ok".into()), ("model", app.model.as_str().into())]))?,
        ("GET", "/v1/models") => reply(sock, 200, &obj([("object", "list".into()), ("data", vec![card(app)].into())]))?,
        ("GET", p) if p.strip_prefix("/v1/models/") == Some(&app.model) => reply(sock, 200, &card(app))?,
        ("GET", "/") => reply(sock, 200, &obj([("name", "magic".into()), ("model", app.model.as_str().into()), ("endpoints", ["/v1/chat/completions", "/v1/completions", "/v1/models", "/health"].map(Value::from).to_vec().into())]))?,
        ("POST", p @ ("/v1/chat/completions" | "/v1/completions")) => {
            let job = parse(app, p.contains("chat"), &r.body)?;
            complete(app, &job, sock)?;
        }
        (_, "/health" | "/v1/models" | "/" | "/v1/chat/completions" | "/v1/completions") => return Err(Fail(405, None, format!("{} is not allowed here", r.method))),
        (_, p) => return Err(Fail(404, None, format!("no such endpoint: {p}"))),
    }
    Ok(())
}

pub fn run((model, session): (String, Session), host: &str, port: u16) -> io::Result<()> {
    let l = TcpListener::bind((host, port)).map_err(|e| io::Error::new(e.kind(), format!("cannot listen on {host}:{port}: {e}")))?;
    println!("\nmagic is running {model}\n");
    println!("  OpenAI base URL:  http://{host}:{port}/v1");
    println!("  API key:          any text\n");
    let app = App { model, ctx: session.dec.model.facts().ctx, usual: session.usual, shelf: session.shelf.clone(), efforts: session.efforts(), since: now(), session: Mutex::new(session), ids: AtomicU64::new(1), open: AtomicUsize::new(0) };
    std::thread::scope(|sc| {
        for sock in l.incoming() {
            let Ok(mut sock) = sock else { continue };
            let app = &app;
            sc.spawn(move || {
                let _ = sock.set_nodelay(true);
                let _ = sock.set_read_timeout(Some(Duration::from_secs(30)));
                let _ = sock.set_write_timeout(Some(Duration::from_secs(30)));
                let full = app.open.fetch_add(1, Relaxed) >= MAX_CONNECTIONS;
                let _open = Open(&app.open);
                let r = if full { Err(Fail(503, None, "too many open connections".into())) } else { handle(app, &mut sock) };
                if let Err(f) = r {
                    let _ = reply(&mut sock, f.0, &f.body());
                }
            });
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn speeds_are_numbers_even_when_nothing_was_done() {
        let mut st = Stats::default();
        st.prompt = 5;
        let none = timings(&st);
        assert_eq!((none["prompt_per_second"].as_f64(), none["predicted_per_token_ms"].as_f64()), (Some(0.0), Some(0.0)));
        (st.prompt, st.reused, st.prompt_s) = (30, 10, 0.5);
        let some = timings(&st);
        assert_eq!((some["cache_n"].as_f64(), some["prompt_n"].as_f64(), some["prompt_per_second"].as_f64()), (Some(10.0), Some(20.0), Some(40.0)));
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
}
