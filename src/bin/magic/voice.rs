//! Turns the tokens of an answer into the text people see.

use crate::chat::Style;
use crate::tokenizer::Gpt2BpeTokenizer;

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
    /// For an answer to a chat or to plain text, with or without thoughts.
    pub fn new(tok: &Gpt2BpeTokenizer, style: Style, chat: bool, think: bool) -> Voice {
        let ctl = |s: &str| tok.encode_part(s).ok().filter(|v| v.len() == 1).map(|v| v[0] as u32);
        let marks = match (style, ctl("<|start|>"), ctl("<|message|>"), ctl("<|eom|>")) {
            (Style::Glimmer, Some(a), Some(b), Some(c)) if chat => Some([a, b, c]),
            _ => None,
        };
        // a thought that the prompt already began
        let begun = if style == Style::Qwen4 && chat && think { "<think>" } else { "" };
        Voice { header: marks.is_some() && think, marks, begun, ..Default::default() }
    }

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
struct Utf8 {
    held: Vec<u8>,
}

impl Utf8 {
    fn push(&mut self, tok: &Gpt2BpeTokenizer, t: u32) -> String {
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

    fn finish(&mut self) -> String {
        String::from_utf8_lossy(&std::mem::take(&mut self.held)).into_owned()
    }
}

#[cfg(test)]
mod tests {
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
}
