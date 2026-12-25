//! Small JSON reader and writer: what an HTTP API needs and nothing else.

use std::fmt;
use std::ops::Index;

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Num(f64),
    /// A number as it was written, if an f64 would change that.
    Long(String),
    Str(String),
    Arr(Vec<Value>),
    Obj(Vec<(String, Value)>),
}

use Value::*;

impl Value {
    pub fn get(&self, k: &str) -> Option<&Value> {
        match self {
            // the last one wins, as in most JSON readers
            Obj(o) => o.iter().rev().find(|e| e.0 == k).map(|e| &e.1),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Str(s) = self { Some(s) } else { None }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Num(n) => Some(*n),
            Long(s) => s.parse().ok(),
            _ => None,
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        self.as_f64().filter(|n| *n >= 0.0 && n.fract() == 0.0).map(|n| n as u64)
    }
    pub fn as_bool(&self) -> Option<bool> {
        if let Bool(b) = self { Some(*b) } else { None }
    }
    pub fn as_array(&self) -> Option<&[Value]> {
        if let Arr(a) = self { Some(a) } else { None }
    }
}

impl Index<&str> for Value {
    type Output = Value;
    fn index(&self, k: &str) -> &Value {
        self.get(k).unwrap_or(&Null)
    }
}

macro_rules! from {
    ($($t:ty => |$v:ident| $e:expr;)*) => { $(impl From<$t> for Value { fn from($v: $t) -> Value { $e } })* };
}
from! {
    &str => |v| Str(v.to_string());
    String => |v| Str(v);
    bool => |v| Bool(v);
    f64 => |v| Num(v);
    u64 => |v| Num(v as f64);
    usize => |v| Num(v as f64);
    u16 => |v| Num(v as f64);
    Vec<Value> => |v| Arr(v);
}

/// `obj([("a", 1u64.into())])`
pub fn obj<const N: usize>(e: [(&str, Value); N]) -> Value {
    Obj(e.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

fn quote(f: &mut fmt::Formatter, s: &str) -> fmt::Result {
    use fmt::Write;
    f.write_char('"')?;
    for c in s.chars() {
        match c {
            '"' => f.write_str("\\\"")?,
            '\\' => f.write_str("\\\\")?,
            '\n' => f.write_str("\\n")?,
            '\r' => f.write_str("\\r")?,
            '\t' => f.write_str("\\t")?,
            c if (c as u32) < 0x20 => write!(f, "\\u{:04x}", c as u32)?,
            c => f.write_char(c)?,
        }
    }
    f.write_char('"')
}

impl Value {
    /// With a space after every comma and colon, as models are used to it.
    pub fn spaced(&self) -> String {
        let list = |v: Vec<String>| v.join(", ");
        match self {
            Arr(a) => format!("[{}]", list(a.iter().map(Value::spaced).collect())),
            Obj(o) => format!("{{{}}}", list(o.iter().map(|(k, v)| format!("{}: {}", Str(k.clone()), v.spaced())).collect())),
            v => v.to_string(),
        }
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Null => f.write_str("null"),
            Bool(b) => write!(f, "{b}"),
            Num(n) if n.is_finite() => write!(f, "{n}"),
            Num(_) => f.write_str("null"),
            Long(s) => f.write_str(s),
            Str(s) => quote(f, s),
            Arr(a) => {
                f.write_str("[")?;
                for (i, v) in a.iter().enumerate() {
                    write!(f, "{}{v}", if i > 0 { "," } else { "" })?;
                }
                f.write_str("]")
            }
            Obj(o) => {
                f.write_str("{")?;
                for (i, (k, v)) in o.iter().enumerate() {
                    f.write_str(if i > 0 { "," } else { "" })?;
                    quote(f, k)?;
                    write!(f, ":{v}")?;
                }
                f.write_str("}")
            }
        }
    }
}

pub fn parse(s: &[u8]) -> Result<Value, String> {
    let text = std::str::from_utf8(s).map_err(|_| "not UTF-8")?;
    let mut p = Parser { s: text, i: 0 };
    let v = p.value(0)?;
    p.space();
    if p.i < s.len() { Err(p.err("unexpected text after the value")) } else { Ok(v) }
}

/// The number rules of JSON are stricter than those of Rust.
fn is_number(s: &str) -> bool {
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let s = s.strip_prefix('-').unwrap_or(s);
    let (s, exp) = s.split_once(['e', 'E']).map_or((s, None), |(s, e)| (s, Some(e)));
    let (whole, part) = s.split_once('.').map_or((s, None), |(w, p)| (w, Some(p)));
    digits(whole) && (whole == "0" || !whole.starts_with('0')) && part.is_none_or(digits) && exp.is_none_or(|e| digits(e.strip_prefix(['+', '-']).unwrap_or(e)))
}

struct Parser<'a> {
    s: &'a str,
    i: usize,
}

impl Parser<'_> {
    fn err(&self, m: &str) -> String {
        format!("{m} at byte {}", self.i)
    }
    fn peek(&self) -> u8 {
        self.s.as_bytes().get(self.i).copied().unwrap_or(0)
    }
    fn space(&mut self) {
        while matches!(self.peek(), b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }
    fn word(&mut self, w: &str, v: Value) -> Result<Value, String> {
        if self.s[self.i..].starts_with(w) {
            self.i += w.len();
            Ok(v)
        } else {
            Err(self.err("unexpected character"))
        }
    }
    fn value(&mut self, depth: usize) -> Result<Value, String> {
        if depth > 64 {
            return Err(self.err("nested too deeply"));
        }
        self.space();
        match self.peek() {
            b'n' => self.word("null", Null),
            b't' => self.word("true", Bool(true)),
            b'f' => self.word("false", Bool(false)),
            b'"' => Ok(Str(self.string()?)),
            b'[' => {
                let mut a = Vec::new();
                self.list(b']', |p| {
                    a.push(p.value(depth + 1)?);
                    Ok(())
                })?;
                Ok(Arr(a))
            }
            b'{' => {
                let mut o = Vec::new();
                self.list(b'}', |p| {
                    let k = p.string()?;
                    p.space();
                    if p.peek() != b':' {
                        return Err(p.err("expected ':'"));
                    }
                    p.i += 1;
                    o.push((k, p.value(depth + 1)?));
                    Ok(())
                })?;
                Ok(Obj(o))
            }
            b'-' | b'0'..=b'9' => {
                let from = self.i;
                while matches!(self.peek(), b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
                    self.i += 1;
                }
                let s = &self.s[from..self.i];
                let n = s.parse::<f64>().ok().filter(|_| is_number(s)).ok_or_else(|| self.err("bad number"))?;
                Ok(if n.to_string() == s { Num(n) } else { Long(s.to_string()) })
            }
            _ => Err(self.err("unexpected character")),
        }
    }
    /// Comma-separated items after an opening bracket.
    fn list(&mut self, close: u8, mut item: impl FnMut(&mut Self) -> Result<(), String>) -> Result<(), String> {
        self.i += 1;
        self.space();
        if self.peek() == close {
            self.i += 1;
            return Ok(());
        }
        loop {
            self.space();
            item(self)?;
            self.space();
            let c = self.peek();
            if c != b',' && c != close {
                return Err(self.err("expected ',' or a closing bracket"));
            }
            self.i += 1;
            if c == close {
                return Ok(());
            }
        }
    }
    fn hex(&mut self) -> Result<u32, String> {
        let h = self.s.get(self.i..self.i + 4).filter(|h| h.bytes().all(|b| b.is_ascii_hexdigit())).and_then(|h| u32::from_str_radix(h, 16).ok()).ok_or_else(|| self.err("bad \\u escape"))?;
        self.i += 4;
        Ok(h)
    }
    fn string(&mut self) -> Result<String, String> {
        if self.peek() != b'"' {
            return Err(self.err("expected a string"));
        }
        self.i += 1;
        let mut out = String::new();
        loop {
            let from = self.i;
            while !matches!(self.peek(), b'"' | b'\\' | 0..=0x1f) {
                self.i += 1;
            }
            out.push_str(&self.s[from..self.i]);
            match self.peek() {
                b'"' => {
                    self.i += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.i += 2;
                    match self.s.as_bytes().get(self.i - 1) {
                        Some(b'n') => out.push('\n'),
                        Some(b't') => out.push('\t'),
                        Some(b'r') => out.push('\r'),
                        Some(b'b') => out.push('\u{8}'),
                        Some(b'f') => out.push('\u{c}'),
                        Some(&c @ (b'"' | b'\\' | b'/')) => out.push(c as char),
                        Some(b'u') => {
                            let mut c = self.hex()?;
                            if (0xd800..0xdc00).contains(&c) && self.s[self.i..].starts_with("\\u") {
                                let back = self.i;
                                self.i += 2;
                                match self.hex()? {
                                    lo @ 0xdc00..0xe000 => c = 0x10000 + ((c - 0xd800) << 10) + (lo - 0xdc00),
                                    _ => self.i = back, // a character of its own
                                }
                            }
                            out.push(char::from_u32(c).unwrap_or('\u{fffd}'));
                        }
                        _ => {
                            self.i -= 1;
                            return Err(self.err("bad escape"));
                        }
                    }
                }
                _ => return Err(self.err("unfinished string")),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let s = r#"{"a":[1,-2.5,true,null],"b":{"c":"x\"\\\n\u0001 ₹ 😀"}}"#;
        assert_eq!(parse(s.as_bytes()).unwrap().to_string(), s);
        assert_eq!(parse(br#" "\ud83d\ude00\u20b9" "#).unwrap(), Str("😀₹".into()));
    }

    #[test]
    fn numbers_keep_every_digit() {
        for s in ["12345678901234567890", "1.0", "-0.10", "1e5", "0.1234567890123456789", "7", "-3.25"] {
            assert_eq!(parse(s.as_bytes()).unwrap().to_string(), s);
        }
        assert_eq!(parse(b"1.0").unwrap().as_u64(), Some(1));
        for s in ["01", "1.", ".5", "+1", "1e", "--1", "1e+", "\"\\u+123\""] {
            assert!(parse(s.as_bytes()).is_err(), "{s}");
        }
        assert_eq!(parse(br#""\ud83dx\ud83d\u0041""#).unwrap(), Str("\u{fffd}x\u{fffd}A".into()));
    }

    #[test]
    fn bad_input_is_an_error_not_a_crash() {
        for s in ["", "{", "[1,", "\"", "\"\\", "\"\\u12", "\"\\ué", "{\"a\"}", "tru", "1 2", "[1}", "\"\\é\"", "-", "nul\u{e9}"] {
            assert!(parse(s.as_bytes()).is_err(), "{s}");
        }
        assert!(parse("[".repeat(100_000).as_bytes()).is_err());
    }

    /// Any damage gives a value or an error, and a value reads back as itself.
    #[test]
    fn damaged_json_never_crashes() {
        let whole = r#"{"a":[1,-2.5e3,true,null,{"b":"x\"\\\n\u0001 \ud83d\ude00 é"}],"c":"\ud83d","d":1.0}"#.as_bytes();
        let mut state = 5u64;
        let mut draw = |n: usize| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (state >> 33) as usize % n
        };
        let mut good = 0;
        for _ in 0..100_000 {
            let mut s = whole.to_vec();
            for _ in 0..1 + draw(3) {
                let i = draw(s.len());
                match draw(3) {
                    0 => drop(s.remove(i)),
                    1 => s[i] = whole[draw(whole.len())],
                    _ => s.insert(i, whole[draw(whole.len())]),
                }
            }
            if let Ok(v) = parse(&s) {
                good += 1;
                assert_eq!(parse(v.to_string().as_bytes()).as_ref(), Ok(&v));
                assert_eq!(parse(v.spaced().as_bytes()).as_ref(), Ok(&v));
            }
        }
        assert!(good > 1000, "{good}");
    }
}
