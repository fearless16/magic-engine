//! OpenAI-compatible HTTP server on the standard library.
//!
//!   POST /v1/chat/completions   (stream or not)
//!   POST /v1/completions        (stream or not)
//!   GET  /v1/models
//!   GET  /health

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, mpsc};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::generate::{Message, Session, Stats};
use crate::gpu::Sampling;
use crate::json::{self, Value, obj};

const MAX_BODY: usize = 16 << 20;
const MAX_CONNECTIONS: usize = 64;

struct App {
    model: String,
    session: Mutex<Session>,
    ctx: usize,
    ids: AtomicU64,
    open: AtomicUsize,
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

struct Fail(u16, String);
impl From<io::Error> for Fail {
    fn from(e: io::Error) -> Self {
        Fail(if e.kind() == io::ErrorKind::InvalidInput { 400 } else { 500 }, e.to_string())
    }
}
fn bad(m: impl Into<String>) -> Fail {
    Fail(400, m.into())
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
        return Err(Fail(413, "request is larger than 16 MB".into()));
    }
    if go_on {
        s.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
    }
    let mut body = vec![0; len];
    r.read_exact(&mut body).map_err(|_| bad("request ended early"))?;
    Ok(Request { method: method.into(), path: path.split('?').next().unwrap_or("").into(), body })
}

/// Message content is a string or a list of text parts.
fn text_of(v: &Value) -> Result<String, Fail> {
    match v {
        Value::Str(s) => Ok(s.clone()),
        Value::Null => Ok(String::new()),
        Value::Arr(parts) => parts
            .iter()
            .map(|p| p.get("text").and_then(Value::as_str).map(str::to_string).ok_or_else(|| bad("only text content is supported")))
            .collect(),
        _ => Err(bad("message content must be text")),
    }
}

struct Job {
    chat: bool,
    think: bool,
    prompt: Vec<u32>,
    max: usize,
    sm: Sampling,
    stop: Vec<String>,
    stream: bool,
    usage: bool,
}

fn parse(app: &App, chat: bool, body: &[u8]) -> Result<Job, Fail> {
    let v: Value = json::parse(body).map_err(|e| bad(format!("invalid JSON: {e}")))?;
    let stop = match &v["stop"] {
        Value::Null => vec![],
        Value::Str(s) => vec![s.clone()],
        Value::Arr(a) => a.iter().filter_map(|s| s.as_str().map(str::to_string)).collect(),
        _ => return Err(bad("stop must be text or a list of texts")),
    };
    let max = v.get("max_completion_tokens").filter(|m| **m != Value::Null).or_else(|| v.get("max_tokens")).and_then(Value::as_u64).unwrap_or(u32::MAX as u64);
    let temperature = v["temperature"].as_f64().unwrap_or(0.0) as f32;
    if !(0.0..=10.0).contains(&temperature) {
        return Err(bad("temperature must be between 0 and 10"));
    }
    let seed = v["seed"].as_u64().unwrap_or_else(|| SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0));
    let think = v["chat_template_kwargs"]["enable_thinking"].as_bool().unwrap_or(true);
    // no text can fit whose tokens would have to be longer than this on average;
    // refuse it before it keeps the engine busy
    let fits = |bytes: usize| if bytes > app.ctx * 64 { Err(bad(format!("the prompt is too long for a context of {} tokens", app.ctx))) } else { Ok(()) };
    let prompt = if chat {
        let msgs = v["messages"].as_array().filter(|m| !m.is_empty()).ok_or_else(|| bad("messages is missing or empty"))?;
        let parsed = msgs
            .iter()
            .map(|m| Ok((m["role"].as_str().ok_or_else(|| bad("a message has no role"))?, text_of(&m["content"])?)))
            .collect::<Result<Vec<_>, Fail>>()?;
        let list: Vec<Message> = parsed.iter().map(|(role, c)| Message { role, content: c }).collect();
        fits(list.iter().map(|m| m.content.len()).sum())?;
        lock(app).chat(&list, think)?
    } else {
        let p = v["prompt"].as_str().ok_or_else(|| bad("prompt must be text"))?;
        fits(p.len())?;
        lock(app).encode(p)?
    };
    Ok(Job {
        chat,
        think,
        prompt,
        max: max as usize,
        sm: Sampling { temperature, seed: (seed ^ (seed >> 32)) as u32 },
        stop: stop.into_iter().filter(|s| !s.is_empty()).collect(),
        stream: v["stream"].as_bool().unwrap_or(false),
        usage: v["stream_options"]["include_usage"].as_bool().unwrap_or(false),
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

fn usage(st: &Stats) -> Value {
    obj([
        ("prompt_tokens", st.prompt.into()),
        ("completion_tokens", st.new.into()),
        ("total_tokens", (st.prompt + st.new).into()),
        ("prompt_tokens_details", obj([("cached_tokens", st.reused.into())])),
    ])
}

fn timings(st: &Stats) -> Value {
    obj([
        ("tokens_per_second", ((st.speed() * 10.0).round() / 10.0).into()),
        ("tokens_per_gpu_pass", ((st.per_pass() * 100.0).round() / 100.0).into()),
        ("prompt_ms", ((st.prompt_s * 1e4).round() / 10.0).into()),
        ("decode_ms", ((st.decode_s * 1e4).round() / 10.0).into()),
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
    let piece = |text: &str, first: bool, end: Option<&str>| {
        let (key, val) = if !job.chat {
            ("text", text.into())
        } else if first {
            ("delta", obj([("role", "assistant".into()), ("content", text.into())]))
        } else if text.is_empty() {
            ("delta", obj([]))
        } else {
            ("delta", obj([("content", text.into())]))
        };
        wrap(vec![obj([("index", 0usize.into()), (key, val), ("finish_reason", end.map_or(Value::Null, Value::from))])])
    };
    let mut s = lock(app);
    let tok = s.tok.clone();
    // checked before the stream starts, so the client still gets a proper error
    if job.prompt.len() >= s.eng.ctx() {
        return Err(bad(format!("the prompt has {} tokens, the context holds {}", job.prompt.len(), s.eng.ctx())));
    }
    if job.stream {
        write!(sock, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
        event(sock, &Value::Obj(piece("", true, None)))?;
    }
    let mut voice = s.voice(job.chat, job.think);
    let mut stops = Stopper { stops: &job.stop, held: String::new(), hit: false };
    let mut full = String::new();
    let gone = AtomicBool::new(false);
    // a thread of its own writes to the client, so a slow one holds up nobody
    let (send, texts) = mpsc::channel::<String>();
    let result = std::thread::scope(|sc| {
        let out = &mut *sock;
        let (gone, piece) = (&gone, &piece);
        if job.stream {
            sc.spawn(move || {
                for text in texts {
                    if event(out, &Value::Obj(piece(&text, false, None))).is_err() {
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
        let result = s.generate(&job.prompt, job.max, job.sm, |t| {
            let text = stops.push(&voice.push(&tok, t));
            if job.stream && !text.is_empty() {
                let _ = send.send(text);
            } else {
                full.push_str(&text);
            }
            !gone.load(Relaxed) && !stops.hit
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
            event(sock, &obj([("error", obj([("message", e.to_string().into()), ("type", "server_error".into())]))]))?;
            sock.write_all(b"data: [DONE]\n\n")?;
            return Ok(());
        }
        Err(e) => return Err(e.into()),
    };
    if !stops.hit {
        let mut tail = stops.push(&voice.finish());
        tail.push_str(&std::mem::take(&mut stops.held));
        if !job.stream {
            full.push_str(&tail);
        } else if !tail.is_empty() {
            event(sock, &Value::Obj(piece(&tail, false, None)))?;
        }
    }
    let end = if st.cut && !stops.hit { "length" } else { "stop" };
    eprintln!("{} prompt ({} reused) + {} new tokens, {:.0} tok/s, {:.2} tokens per pass", st.prompt, st.reused, st.new, st.speed(), st.per_pass());
    if job.stream {
        let mut last = piece("", false, Some(end));
        last.push(("timings".into(), timings(&st)));
        event(sock, &Value::Obj(last))?;
        if job.usage {
            let mut u = wrap(vec![]);
            u.push(("usage".into(), usage(&st)));
            event(sock, &Value::Obj(u))?;
        }
        sock.write_all(b"data: [DONE]\n\n")?;
    } else {
        let (key, val) = if job.chat { ("message", obj([("role", "assistant".into()), ("content", full.into())])) } else { ("text", full.into()) };
        let mut r = wrap(vec![obj([("index", 0usize.into()), (key, val), ("finish_reason", end.into())])]);
        r.push(("usage".into(), usage(&st)));
        r.push(("timings".into(), timings(&st)));
        reply(sock, 200, &Value::Obj(r))?;
    }
    Ok(())
}

fn handle(app: &App, sock: &mut TcpStream) -> Result<(), Fail> {
    let r = read_request(sock)?;
    match (r.method.as_str(), r.path.as_str()) {
        ("GET", "/health") => reply(sock, 200, &obj([("status", "ok".into()), ("model", app.model.as_str().into())]))?,
        ("GET", "/v1/models") => reply(sock, 200, &obj([("object", "list".into()), ("data", vec![obj([("id", app.model.as_str().into()), ("object", "model".into()), ("created", now().into()), ("owned_by", "magic".into())])].into())]))?,
        ("GET", "/") => reply(sock, 200, &obj([("name", "magic".into()), ("model", app.model.as_str().into()), ("endpoints", ["/v1/chat/completions", "/v1/completions", "/v1/models", "/health"].map(Value::from).to_vec().into())]))?,
        ("POST", p @ ("/v1/chat/completions" | "/v1/completions")) => {
            let job = parse(app, p.contains("chat"), &r.body)?;
            complete(app, &job, sock)?;
        }
        (_, "/health" | "/v1/models" | "/" | "/v1/chat/completions" | "/v1/completions") => return Err(Fail(405, format!("{} is not allowed here", r.method))),
        (_, p) => return Err(Fail(404, format!("no such endpoint: {p}"))),
    }
    Ok(())
}

pub fn run((model, session): (String, Session), host: &str, port: u16) -> io::Result<()> {
    let l = TcpListener::bind((host, port)).map_err(|e| io::Error::new(e.kind(), format!("cannot listen on {host}:{port}: {e}")))?;
    println!("\nmagic is running {model}\n");
    println!("  OpenAI base URL:  http://{host}:{port}/v1");
    println!("  API key:          any text\n");
    let app = App { model, ctx: session.eng.ctx(), session: Mutex::new(session), ids: AtomicU64::new(1), open: AtomicUsize::new(0) };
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
                let r = if full { Err(Fail(503, "too many open connections".into())) } else { handle(app, &mut sock) };
                if let Err(Fail(code, m)) = r {
                    let kind = if code < 500 { "invalid_request_error" } else { "server_error" };
                    let _ = reply(&mut sock, code, &obj([("error", obj([("message", m.into()), ("type", kind.into()), ("code", code.into())]))]));
                }
            });
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
