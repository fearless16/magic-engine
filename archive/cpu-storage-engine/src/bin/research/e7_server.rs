//! Offline corpus generator for E7 on models the f32 harness cannot hold
//! (27B+).  Any engine on any device is fine here: this is the offline,
//! once-per-model step that fills the hash buckets, not the decode path.
//! It talks to a llama-server over plain HTTP (std only, no deps) and keeps
//! N requests in flight so the server batches them into one weight read.
//!
//! Writes two files in the E7 corpus format ("gen_start tok tok ..."):
//!   <out>_corpus.txt : the 600 TOPICS x TEMPLATES prompts (memory + held-out)
//!   <out>_ood.txt    : prompts of different shape and subject (ood eval)

use std::fs;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::e7_amortize::{Seq, format_seq, prompts};
use crate::tokenizer::render_qwen_chat_prompt;

const MAX_NEW: usize = 256;
const IN_FLIGHT: usize = 16;
/// Distill runs target the 0.6B server started with -np 32.
const IN_FLIGHT_DISTILL: usize = 32;

pub const OOD_PROMPTS: [&str; 40] = [
    "Debug this: my Rust program panics with 'index out of bounds' inside a loop over a Vec. What should I check?",
    "Plan a three-day trip to Jaipur on a student budget.",
    "Translate into French: The meeting has been moved to Thursday afternoon.",
    "Write a SQL query that finds the top three customers by total order value.",
    "My sourdough is too dense. What am I doing wrong?",
    "Explain the difference between TCP and UDP using a postal analogy.",
    "Write a limerick about a cat who learns to code.",
    "Give me a weekly workout plan for someone who can only train at home.",
    "What is the derivative of x^3 * sin(x)? Show the steps.",
    "Draft a polite message declining a job offer.",
    "How do I reverse a linked list in C? Include code.",
    "Summarize the plot of a heist movie you invent, in 150 words.",
    "Kal mera interview hai, kuch tips do confidence ke liye.",
    "Explain what a hash collision is and two ways to handle it.",
    "Write a bash one-liner that counts lines in all .rs files recursively.",
    "Describe the taste of mango to someone who has never eaten one.",
    "What are the main causes of inflation?",
    "Write a dialogue between a teacher and a student about fractions.",
    "Create a JSON schema for a blog post with title, author, tags and body.",
    "Why do onions make people cry?",
    "Explain gradient descent with a hiking analogy.",
    "Write a product description for noise-cancelling headphones.",
    "List the steps to change a flat tyre.",
    "Write a haiku sequence about the four seasons.",
    "How does a refrigerator keep food cold?",
    "Write a JavaScript function that debounces another function.",
    "Explain the rules of kabaddi briefly.",
    "What should I consider when adopting a dog?",
    "Rewrite this sentence to be more formal: hey, can u send me the report asap?",
    "Explain big-O notation with three examples.",
    "Write a short motivational speech for a school sports day.",
    "How do vaccines train the immune system?",
    "Design a simple REST API for a todo app; list endpoints and payloads.",
    "Ek chhoti si kahani likho ek chai wale ke baare me.",
    "Explain why the sky turns red at sunset.",
    "What is the difference between a process and a thread?",
    "Write unit tests in Python for a function that adds two numbers.",
    "Give five ideas for a science fair project.",
    "Explain how a bill becomes a law, in simple terms.",
    "Write a recipe for vegetable biryani.",
];

pub(crate) fn json_str(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn dechunk(body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < body.len() {
        let Some(e) = body[i..].windows(2).position(|w| w == b"\r\n") else { break };
        let n = usize::from_str_radix(String::from_utf8_lossy(&body[i..i + e]).trim(), 16).unwrap_or(0);
        if n == 0 {
            break;
        }
        let s = i + e + 2;
        out.extend_from_slice(&body[s..(s + n).min(body.len())]);
        i = s + n + 2;
    }
    out
}

pub(crate) fn post(addr: &str, path: &str, body: &str) -> io::Result<String> {
    let mut s = TcpStream::connect(addr)?;
    // A hung server must not hang the caller forever (long batched generations still fit).
    s.set_read_timeout(Some(std::time::Duration::from_secs(600)))?;
    write!(
        s,
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    let mut buf = Vec::new();
    s.read_to_end(&mut buf)?;
    let split = buf
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| io::Error::other("bad http response"))?;
    let head = String::from_utf8_lossy(&buf[..split]).to_string();
    let raw = &buf[split + 4..];
    let body = if head.to_ascii_lowercase().contains("transfer-encoding: chunked") { dechunk(raw) } else { raw.to_vec() };
    let body = String::from_utf8_lossy(&body).to_string();
    if !head.starts_with("HTTP/1.1 200") {
        return Err(io::Error::other(format!("{path}: {} {}", head.lines().next().unwrap_or(""), &body[..body.len().min(300)])));
    }
    Ok(body)
}

/// The integer array stored under `"key":` in a flat JSON response.
fn int_array(json: &str, key: &str) -> Option<Vec<usize>> {
    let k = format!("\"{key}\"");
    let at = json.find(&k)? + k.len();
    let rest = json[at..].trim_start().strip_prefix(':')?.trim_start().strip_prefix('[')?;
    let end = rest.find(']')?;
    Some(rest[..end].split(',').filter_map(|t| t.trim().parse().ok()).collect())
}

fn one(addr: &str, prompt: &str) -> io::Result<Seq> {
    let text = render_qwen_chat_prompt(prompt);
    let r = post(
        addr,
        "/tokenize",
        &format!("{{\"content\":{},\"add_special\":false,\"parse_special\":true}}", json_str(&text)),
    )?;
    let p = int_array(&r, "tokens").ok_or_else(|| io::Error::other("no tokens from /tokenize"))?;
    let ids: Vec<String> = p.iter().map(|t| t.to_string()).collect();
    let r = post(
        addr,
        "/completion",
        &format!(
            "{{\"prompt\":[{}],\"n_predict\":{MAX_NEW},\"temperature\":0,\"top_k\":1,\"seed\":0,\"return_tokens\":true,\"cache_prompt\":false}}",
            ids.join(",")
        ),
    )?;
    let g = int_array(&r, "tokens").ok_or_else(|| io::Error::other("no tokens from /completion"))?;
    let mut toks = p.clone();
    toks.extend(g);
    Ok(Seq { gen_start: p.len(), toks })
}

fn batch(addr: &str, ps: &[String], file: &Path, in_flight: usize) -> io::Result<()> {
    if let Ok(s) = fs::read_to_string(file) {
        if s.lines().count() >= ps.len() {
            eprintln!("  {} already has {} seqs, skipping", file.display(), ps.len());
            return Ok(());
        }
    }
    let t0 = Instant::now();
    let next = AtomicUsize::new(0);
    let made = AtomicUsize::new(0);
    let ntok = AtomicUsize::new(0);
    let out: Mutex<Vec<Option<Seq>>> = Mutex::new((0..ps.len()).map(|_| None).collect());
    let err: Mutex<Option<io::Error>> = Mutex::new(None);
    std::thread::scope(|sc| {
        for _ in 0..in_flight {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= ps.len() || err.lock().unwrap().is_some() {
                    break;
                }
                match one(addr, &ps[i]) {
                    Ok(s) => {
                        let g = ntok.fetch_add(s.toks.len() - s.gen_start, Ordering::Relaxed) + s.toks.len() - s.gen_start;
                        let m = made.fetch_add(1, Ordering::Relaxed) + 1;
                        out.lock().unwrap()[i] = Some(s);
                        if m % 16 == 0 || m == ps.len() {
                            let dt = t0.elapsed().as_secs_f64();
                            eprintln!("  {m}/{} seqs, {g} tokens, {:.0} tok/s aggregate, {:.0}s", ps.len(), g as f64 / dt, dt);
                        }
                    }
                    Err(e) => {
                        *err.lock().unwrap() = Some(e);
                        break;
                    }
                }
            });
        }
    });
    if let Some(e) = err.into_inner().unwrap() {
        return Err(e);
    }
    let seqs: Vec<Seq> = out.into_inner().unwrap().into_iter().map(|s| s.unwrap()).collect();
    let body: Vec<String> = seqs.iter().map(format_seq).collect();
    fs::write(file, body.join("\n"))?;
    eprintln!("  wrote {} ({} seqs) in {:.0}s", file.display(), seqs.len(), t0.elapsed().as_secs_f64());
    Ok(())
}

pub fn generate(addr: &str, out_prefix: &Path) -> io::Result<()> {
    let ood: Vec<String> = OOD_PROMPTS.iter().map(|s| s.to_string()).collect();
    let stem = out_prefix.display().to_string();
    // ood first: small, and it proves the round trip before the long run
    batch(addr, &ood, Path::new(&format!("{stem}_ood.txt")), IN_FLIGHT)?;
    batch(addr, &prompts(), Path::new(&format!("{stem}_corpus.txt")), IN_FLIGHT)
}

// ---------------------------------------------------------------- distill
//
// Self-distillation data for the drafter map.  The drafter's label is the
// model's own argmax, so training data is not limited by any human corpus:
// it is limited only by how many contexts we let the model write.  These
// prompts are a different grid from TOPICS x TEMPLATES (so the held-out
// prompts stay unseen) and stay away from the subjects of OOD_PROMPTS (so
// the ood score still measures generalisation, not lookup).

const D_TOPICS: [&str; 160] = [
    "tides", "the periodic table", "bacteria", "rainbows", "magnets", "friction", "the speed of light", "batteries",
    "telescopes", "fungi", "the nitrogen cycle", "deserts", "hurricanes", "the ozone layer", "ocean currents", "caves",
    "the Mars rovers", "comets", "the big bang", "gravity", "atoms", "lasers", "sound waves", "thermodynamics",
    "the Indus Valley civilisation", "ancient Egypt", "the Maurya Empire", "the Cold War", "the Industrial Revolution", "Vikings", "the Ottoman Empire", "the Great Wall of China",
    "the partition of India", "the Apollo program", "samurai", "the Aztecs", "the printing of money", "the history of chess", "medieval castles", "the Wright brothers",
    "binary search", "hash maps", "recursion", "sorting algorithms", "graphs and BFS", "dynamic programming", "regular expressions", "git branching",
    "Docker containers", "unit testing", "memory leaks", "garbage collection", "async programming", "SQL indexes", "HTTP cookies", "encryption",
    "public key cryptography", "load balancers", "caching", "microservices", "version numbers", "code reviews", "pointers", "type systems",
    "Rust ownership", "Go goroutines", "C++ templates", "Java interfaces", "Python decorators", "JavaScript promises", "shell scripting", "Linux file permissions",
    "matrices", "probability", "prime numbers", "the Pythagorean theorem", "logarithms", "statistics", "vectors", "integrals",
    "personal budgeting", "compound interest", "taxes", "insurance", "small business accounting", "supply and demand", "freelancing", "negotiating a salary",
    "time management", "learning a new language", "writing a resume", "remote work", "team leadership", "giving feedback", "making friends in a new city", "habits",
    "gardening", "composting", "indoor plants", "birdwatching", "photography", "painting with watercolours", "playing guitar", "origami",
    "running a marathon", "yoga", "swimming", "football tactics", "badminton", "hiking safety", "cycling", "rock climbing",
    "tea", "spices", "fermentation", "street food", "chocolate", "rice", "olive oil", "cheese",
    "electric grids", "wind turbines", "bridges", "skyscrapers", "trains", "submarines", "3D printing", "robots",
    "satellites", "GPS", "the camera sensor", "touchscreens", "Wi-Fi", "Bluetooth", "semiconductors", "data centres",
    "elephants", "octopuses", "wolves", "ants", "penguins", "sharks", "owls", "tigers",
    "libraries", "museums", "festivals of India", "weddings", "board games", "video game design", "film editing", "podcasts",
    "philosophy of mind", "stoicism", "ethics of AI", "free will", "logic puzzles", "language evolution", "dreams", "memory",
];

const D_TEMPLATES: [&str; 30] = [
    "What is {}? Answer briefly.",
    "Teach me {} like I am ten years old.",
    "Write a detailed explanation of {} for a university student.",
    "Give me ten interesting facts about {}.",
    "Write a blog post introduction about {}.",
    "Create a study plan for learning about {} in two weeks.",
    "Write a conversation between two friends discussing {}.",
    "Write a news article about a recent discovery related to {}.",
    "Explain {} using an analogy from everyday life.",
    "What are the most common mistakes people make with {}?",
    "Write a children's story where {} plays a role.",
    "Write a Rust program that has something to do with {}.",
    "Write a JavaScript snippet that demonstrates an idea related to {}.",
    "Write a C program inspired by {}, and explain it.",
    "Make a table comparing three aspects of {}.",
    "Give an outline for a presentation on {}.",
    "Answer as an expert: what is the future of {}?",
    "Write a persuasive paragraph arguing that everyone should learn about {}.",
    "Mujhe {} ke baare me 5 points me batao.",
    "{} kya hota hai? Simple Hindi me samjhao.",
    "Ek dost ko {} ke baare me WhatsApp message likho, Hinglish me.",
    "Write a FAQ with five questions and answers about {}.",
    "Describe a day in the life of someone who works with {}.",
    "Write a riddle about {} and then give the answer.",
    "Explain how {} works, step by step.",
    "What questions would an interviewer ask about {}? Give model answers.",
    "Write a short essay on the importance of {}.",
    "Summarize {} in exactly three sentences, then expand each sentence.",
    "Create a multiple choice quiz on {} with an answer key.",
    "Write a sonnet about {}.",
];

/// A second topic list for the 5x scale-up, disjoint from D_TOPICS, from the
/// held-out TOPICS grid and from the OOD_PROMPTS subjects.
const D_TOPICS2: [&str; 160] = [
    "the water table", "lightning", "auroras", "snowflakes", "fossils", "earth's core", "clouds", "soil erosion",
    "the human eye", "muscles", "the kidneys", "blood types", "hormones", "the gut microbiome", "allergies", "bones",
    "jellyfish", "dolphins", "camels", "bats", "crows", "spiders", "frogs", "whales",
    "the Gupta Empire", "the Vijayanagara Empire", "the Harappan seals", "the Chola navy", "ancient Greece", "the Mongol Empire", "the Inca roads", "the Byzantine Empire",
    "the Black Death", "the invention of paper", "the first computers", "the telegraph", "the steam engine", "the history of maps", "the history of medicine", "the space race",
    "ring buffers", "binary trees", "heaps", "tries", "bloom filters", "union-find", "B-trees", "skip lists",
    "TLS handshakes", "DNS", "IP addresses", "firewalls", "OAuth", "rate limiting", "message queues", "database transactions",
    "Kubernetes", "CI pipelines", "logging", "feature flags", "code refactoring", "technical debt", "API versioning", "open source licences",
    "Rust traits", "Rust lifetimes", "Rust iterators", "Go channels", "Kotlin coroutines", "TypeScript generics", "WebAssembly", "SIMD instructions",
    "cache lines", "branch prediction", "virtual memory", "file systems", "mutexes", "lock-free queues", "floating point numbers", "compiler optimisations",
    "angles and radians", "the Fibonacci sequence", "permutations", "the normal distribution", "Bayes' theorem", "complex numbers", "set theory", "eigenvalues",
    "mutual funds", "credit scores", "home loans", "pricing a product", "marketing on a small budget", "customer service", "inventory management", "running a cafe",
    "bicycle lanes", "city planning", "public transport", "rainwater harvesting", "waste segregation", "air pollution", "clean drinking water", "urban trees",
    "sketching", "calligraphy", "pottery", "knitting", "woodworking", "magic tricks", "stand-up comedy", "theatre acting",
    "table tennis", "hockey", "kho-kho", "carrom", "basketball", "skating", "archery", "wrestling",
    "sugarcane", "lentils", "millets", "honey", "ice cream", "pickles", "bread around the world", "jaggery",
    "electric scooters", "solar cookers", "hydropower dams", "lighthouses", "tunnels", "elevators", "airports", "ports and shipping",
    "smartwatches", "e-readers", "noise in microphones", "QR codes", "barcodes", "drones", "voice assistants", "computer mice",
    "kindness", "curiosity", "procrastination", "motivation", "boredom", "creativity", "gratitude", "patience",
    "folk music", "classical dance", "comic books", "anime", "street art", "architecture styles", "fashion history", "puppetry",
];

/// Style suffixes for the scale-up rounds: same topic, different writing.
const D_SUFFIX: [&str; 4] = [
    " Use a friendly, casual tone and one concrete example.",
    " Write it as a numbered list with a short explanation for each point.",
    " Use a formal, precise tone suitable for a textbook.",
    " Start with a surprising question, and end with a one-line summary.",
];

/// Prompt set `set`: 0 = D_TOPICS x D_TEMPLATES (the first 4800), 1 = the
/// D_TOPICS2 grid, 2..=5 = a grid with style suffix set-2 (grids alternate).
pub fn distill_prompts(set: usize) -> Vec<String> {
    let topics: &[&str] = if set % 2 == 0 { &D_TOPICS } else { &D_TOPICS2 };
    let suf = if set >= 2 { D_SUFFIX[(set - 2) % D_SUFFIX.len()] } else { "" };
    let mut v = Vec::with_capacity(topics.len() * D_TEMPLATES.len());
    for t in topics {
        for tpl in D_TEMPLATES {
            v.push(format!("{}{suf}", tpl.replace("{}", t)));
        }
    }
    v
}

/// `research e7distill <host:port> <out file> [n] [set]`: greedy text for the
/// first n prompts of distill set `set` (default all of set 0), one line each.
pub fn distill(addr: &str, out: &Path, n: usize, set: usize) -> io::Result<()> {
    let ps: Vec<String> = distill_prompts(set).into_iter().take(n).collect();
    eprintln!("e7distill: set {set}, {} prompts -> {}", ps.len(), out.display());
    batch(addr, &ps, out, IN_FLIGHT_DISTILL)
}
