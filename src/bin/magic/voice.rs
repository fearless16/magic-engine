//! Turns the tokens of an answer into what people see: text, and the marks of
//! the format.

use crate::chat::{Mark, Reader, Said, Style};
use crate::json::Value;
use crate::tokenizer::Gpt2BpeTokenizer;

/// Muse Glimmer addresses every message: " to=self<|message|>...<|eom|>" is a
/// thought, " to=user<|message|>..." the answer.  Its headers give the marks
/// that other models write as tokens.
#[derive(Default)]
pub struct Voice {
    utf: Utf8,
    /// <|start|>, <|message|>, <|eom|>
    heads: Option<[u32; 3]>,
    /// The tokens of the marks, in the order of `Mark::ALL`.
    marks: [Option<u32>; 4],
    /// The marks of a chat that have no token, so they are spelled.
    spelled: Vec<Mark>,
    /// A mark that stands before the first token.
    begun: Option<Mark>,
    header: bool,
    /// The request has tools, so a message may be a call.
    tools: bool,
    calling: bool,
    tight: bool,
    to: String,
    thinking: bool,
}

impl Voice {
    /// For an answer to a chat or to plain text, with or without thoughts and
    /// tools.
    pub fn new(tok: &Gpt2BpeTokenizer, style: Style, chat: bool, think: bool, tools: bool) -> Voice {
        let ctl = |s: &str| tok.encode_part(s).ok().filter(|v| v.len() == 1).map(|v| v[0] as u32);
        let heads = match (style, ctl("<|start|>"), ctl("<|message|>"), ctl("<|eom|>")) {
            (Style::Glimmer, Some(a), Some(b), Some(c)) if chat => Some([a, b, c]),
            _ => None,
        };
        let (mut marks, mut spelled) = ([None; 4], Vec::new());
        // in plain text nothing is a mark
        if chat && heads.is_none() {
            marks = Mark::ALL.map(|m| tok.token_id(m.letters()).map(|t| t as u32));
            spelled = Mark::ALL.into_iter().zip(marks).filter(|m| m.1.is_none()).map(|m| m.0).collect();
        }
        // a thought that the prompt already began
        let begun = (matches!(style, Style::Qwen4 | Style::Qwen35) && chat && think).then_some(Mark::Think);
        // with neither, the prompt has already addressed the answer
        Voice { header: heads.is_some() && (think || tools), tools, tight: style == Style::Qwen35, heads, marks, spelled, begun, ..Default::default() }
    }

    /// The reader for what this voice says.
    pub fn reader(&self, tools: Vec<Value>) -> Reader {
        Reader::new(tools, &self.spelled).headed(self.heads.is_some()).tight(self.tight)
    }

    pub fn push(&mut self, tok: &Gpt2BpeTokenizer, t: u32, out: &mut impl FnMut(Said)) {
        self.begin(out);
        if let Some(i) = self.marks.iter().position(|&m| m == Some(t)) {
            self.flush(out);
            return out(Said::Mark(Mark::ALL[i]));
        }
        match self.heads {
            Some([start, _, _]) if t == start => {
                self.end(out);
                self.header = true;
                self.to.clear();
            }
            Some([_, message, _]) if t == message => {
                self.to += &self.utf.finish();
                self.header = false;
                let to = self.to.split_once("to=").map_or("user", |t| t.1.trim());
                let was = std::mem::replace(&mut self.thinking, to == "self");
                if was != self.thinking {
                    out(Said::Mark(if was { Mark::Thought } else { Mark::Think }));
                }
                self.calling = self.tools && !["self", "commentary", "user"].contains(&to);
                out(Said::Message);
                if self.calling {
                    out(Said::Mark(Mark::Call));
                }
            }
            Some([_, _, end]) if t == end => self.end(out),
            _ => {
                let s = self.utf.push(tok, t);
                self.hear(s, out);
            }
        }
    }

    pub fn finish(&mut self, out: &mut impl FnMut(Said)) {
        self.begin(out);
        self.flush(out);
    }

    fn begin(&mut self, out: &mut impl FnMut(Said)) {
        if let Some(m) = self.begun.take() {
            out(Said::Mark(m));
        }
    }

    /// A message is over.
    fn end(&mut self, out: &mut impl FnMut(Said)) {
        self.flush(out);
        if std::mem::take(&mut self.calling) {
            out(Said::Mark(Mark::Called));
        }
    }

    /// The bytes that still wait for the rest of their character.
    fn flush(&mut self, out: &mut impl FnMut(Said)) {
        let s = self.utf.finish();
        self.hear(s, out);
    }

    /// Text is part of a header or of what was said.
    fn hear(&mut self, s: String, out: &mut impl FnMut(Said)) {
        if self.header {
            self.to += &s;
        } else if !s.is_empty() {
            out(Said::Text(s));
        }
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
    use super::*;
    use crate::chat::{Call, Effort, Message, Piece};
    use crate::json::obj;

    const MARKS: [&str; 6] = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_start|>", "<|im_end|>"];

    /// Tokens of an answer: a mark written by the format is one token, in
    /// `plain` it is only letters.
    fn tokens(tok: &Gpt2BpeTokenizer, parts: &[(bool, &str)]) -> Vec<u32> {
        let of = |&(plain, s): &(bool, &str)| if plain { tok.encode_plain(s) } else { tok.encode_part(s) }.expect("tokens");
        parts.iter().flat_map(of).map(|t| t as u32).collect()
    }

    /// What a client gets of them, neighbours joined.
    fn hear(tok: &Gpt2BpeTokenizer, answer: &[u32], think: bool) -> Vec<Piece> {
        hear_as(Style::Qwen4, tok, answer, think)
    }

    fn hear_as(style: Style, tok: &Gpt2BpeTokenizer, answer: &[u32], think: bool) -> Vec<Piece> {
        let mut voice = Voice::new(tok, style, true, think, true);
        let edit = obj([("properties", obj([("old", obj([])), ("new", obj([]))]))]);
        let mut reader = voice.reader(vec![obj([("name", "w".into())]), obj([("name", "e".into()), ("parameters", edit)])]);
        let mut all = Vec::new();
        for &t in answer {
            voice.push(tok, t, &mut |s| all.extend(reader.push(s)));
        }
        voice.finish(&mut |s| all.extend(reader.push(s)));
        all.extend(reader.finish());
        let mut out: Vec<Piece> = Vec::new();
        for p in all {
            match (out.last_mut(), p) {
                (Some(Piece::Text(a)), Piece::Text(b)) | (Some(Piece::Thought(a)), Piece::Thought(b)) => a.push_str(&b),
                (_, Piece::Call(c)) => out.push(Piece::Call(Call { id: String::new(), ..c })),
                (_, p) => out.push(p),
            }
        }
        out
    }

    fn thought(s: &str) -> Piece {
        Piece::Thought(s.into())
    }

    fn text(s: &str) -> Piece {
        Piece::Text(s.into())
    }

    fn wrote(value: &str) -> Piece {
        Piece::Call(Call { id: String::new(), name: "w".into(), args: obj([("text", value.into())]) })
    }

    const HEAD: &str = "\n<function=w>\n<parameter=text>\n";
    const TAIL: &str = "\n</parameter>\n</function>\n";

    #[test]
    fn only_the_token_is_a_mark() {
        let tok = Gpt2BpeTokenizer::of_bytes(&MARKS);
        let got = hear(&tok, &tokens(&tok, &[(true, "say </think> and <tool_call>"), (false, "</think>"), (true, "<think></think> <tool_call>\n<function=w>")]), true);
        assert_eq!(got, [thought("say </think> and <tool_call>"), text("<think></think> <tool_call>\n<function=w>")]);
        // a value with the marks, spelled and as tokens
        let got = hear(&tok, &tokens(&tok, &[(false, "</think><tool_call>"), (true, HEAD), (true, "a </tool_call> </parameter> b\n</function>\n</tool_call>"), (false, "</think></tool_call>"), (true, TAIL), (false, "</tool_call>")]), true);
        assert_eq!(got, [wrote("a </tool_call> </parameter> b\n</function>\n</tool_call></think></tool_call>")]);
        // a mark out of its place is its letters
        let got = hear(&tok, &tokens(&tok, &[(false, "</think>a<think></think></tool_call>")]), true);
        assert_eq!(got, [text("a<think></think></tool_call>")]);
        // a thought that only names the token of a call goes on, and ends
        let got = hear(&tok, &tokens(&tok, &[(true, "the "), (false, "<tool_call>"), (true, " mark"), (false, "</think>"), (true, "ok")]), true);
        assert_eq!(got, [thought("the <tool_call> mark"), text("ok")]);
        let got = hear(&tok, &tokens(&tok, &[(false, "<tool_call></think>"), (true, "ok")]), true);
        assert_eq!(got, [thought("<tool_call>"), text("ok")]);
    }

    #[test]
    fn a_call_counts_without_the_end_of_the_thought_or_its_last_mark() {
        let tok = Gpt2BpeTokenizer::of_bytes(&MARKS);
        let got = hear(&tok, &tokens(&tok, &[(true, "hm"), (false, "<tool_call>"), (true, HEAD), (true, "x"), (true, TAIL), (false, "</tool_call>")]), true);
        assert_eq!(got, [thought("hm"), wrote("x")]);
        let got = hear(&tok, &tokens(&tok, &[(false, "<tool_call>"), (true, HEAD), (true, "x"), (true, TAIL)]), false);
        assert_eq!(got, [wrote("x")]);
        let got = hear(&tok, &tokens(&tok, &[(false, "<tool_call>"), (true, HEAD), (true, "x")]), false);
        assert_eq!(got, [text(&format!("<tool_call>{HEAD}x"))]);
        // the answer ends at once, and the thought has still begun
        let mut said = Vec::new();
        Voice::new(&tok, Style::Qwen4, true, true, false).finish(&mut |s| said.push(s));
        assert_eq!(said, [Said::Mark(Mark::Think)]);
    }

    #[test]
    fn without_a_token_the_letters_are_the_mark() {
        let tok = Gpt2BpeTokenizer::of_bytes(&[]);
        let answer = format!("<think>\nhm</think>\n\nyes<tool_call>{HEAD}x{TAIL}</tool_call>");
        assert_eq!(hear(&tok, &tokens(&tok, &[(true, &answer)]), false), [thought("hm"), text("yes"), wrote("x")]);
    }

    /// Glimmer may think again after it said something.
    #[test]
    fn every_addressed_thought_is_a_thought() {
        let tok = Gpt2BpeTokenizer::of_bytes(&["<|start|>", "<|message|>", "<|eom|>"]);
        let answer = " to=self<|message|>one<|eom|><|start|>assistant to=user<|message|>A <think><|eom|><|start|>assistant to=self<|message|>two<|eom|><|start|>assistant to=user<|message|>B";
        let mut voice = Voice::new(&tok, Style::Glimmer, true, true, false);
        let mut reader = voice.reader(Vec::new());
        let mut got = Vec::new();
        for t in tok.encode_part(answer).expect("tokens") {
            voice.push(&tok, t as u32, &mut |s| got.extend(reader.push(s)));
        }
        let of = |thoughts: bool| got.iter().filter_map(|p| match p {
            Piece::Thought(s) if thoughts => Some(s.as_str()),
            Piece::Text(s) if !thoughts => Some(s.as_str()),
            _ => None,
        }).collect::<String>();
        assert_eq!((of(true), of(false)), ("one\n\ntwo".into(), "A <think>\n\nB".into()));
    }

    /// Its messages are apart also when nothing else stands between them.
    #[test]
    fn messages_to_the_user_do_not_run_together() {
        let tok = Gpt2BpeTokenizer::of_bytes(&["<|start|>", "<|message|>", "<|eom|>"]);
        let answer = " to=self<|message|>one<|eom|><|start|>assistant to=self<|message|>two<|eom|><|start|>assistant to=commentary<|message|>I look.<|eom|><|start|>assistant to=user<|message|>Here.<|eom|><|start|>assistant to=self<|message|>three<|eom|><|start|>assistant to=user<|message|>Done.";
        let got = hear_as(Style::Glimmer, &tok, &tokens(&tok, &[(false, answer)]), true);
        assert_eq!(got, [thought("one\n\ntwo"), text("I look.\n\nHere."), thought("\n\nthree"), text("\n\nDone.")]);
    }

    /// Glimmer writes no white space of its own around its messages.
    #[test]
    fn white_space_of_glimmer_comes_back() {
        let tok = Gpt2BpeTokenizer::of_bytes(&["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"]);
        let answer = tokens(&tok, &[(false, " to=self<|message|> hm\n<|eom|><|start|>assistant to=user<|message|>    x = 1\n")]);
        let got = hear_as(Style::Glimmer, &tok, &answer, true);
        assert_eq!(got, [thought(" hm\n"), text("    x = 1\n")]);
        let prompt = |msgs: &[Message]| Style::Glimmer.prompt(&tok, msgs, &[], Effort::High).expect("prompt").tokens;
        let want = [prompt(&[Message::user("hi")]), answer].concat();
        assert!(prompt(&[Message::user("hi"), Message::assistant("    x = 1\n".into(), " hm\n".into())]).starts_with(&want));
    }

    /// What a client got and sends back gives the tokens the model wrote.
    #[test]
    fn an_answer_sent_back_is_the_same_tokens() {
        let tok = Gpt2BpeTokenizer::of_bytes(&MARKS);
        // Qwen3.8 puts newlines around its marks, and they are not the thought's
        for (style, end, gap) in [(Style::Qwen4, "", ""), (Style::Qwen35, "\n", "\n\n")] {
            let answer = tokens(&tok, &[(true, "They quote </think>.\nSo."), (true, end), (false, "</think>"), (true, gap), (true, "Yes, <think> it is."), (true, gap), (false, "<tool_call>"), (true, HEAD), (true, "</tool_call>"), (true, TAIL), (false, "</tool_call>")]);
            let mut m = Message::assistant(String::new(), String::new());
            for p in hear_as(style, &tok, &answer, true) {
                match p {
                    Piece::Thought(s) => m.thought += &s,
                    Piece::Text(s) => m.content += &s,
                    Piece::Call(c) => m.calls.push(c),
                }
            }
            assert_eq!(m.thought, "They quote </think>.\nSo.");
            let prompt = |msgs: &[Message]| style.prompt(&tok, msgs, &[], Effort::High).expect("prompt").tokens;
            let mut want = prompt(&[Message::user("hi")]);
            want.extend(&answer);
            let got = prompt(&[Message::user("hi"), m]);
            assert!(got.starts_with(&want), "{:?}\n{:?}", tok.decode(&got.iter().map(|&t| t as usize).collect::<Vec<_>>()), tok.decode(&want.iter().map(|&t| t as usize).collect::<Vec<_>>()));
        }
    }

    /// Glimmer sends every call to its tool, and each is a message.
    #[test]
    fn a_message_to_a_tool_is_a_call() {
        let tok = Gpt2BpeTokenizer::of_bytes(&["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"]);
        let block = |s: &str| format!("<atem:function_calls>\n<atem:invoke name=\"w\">\n<atem:parameter name=\"text\">{s}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>");
        let next = "<|eom|><|start|>assistant";
        let say = |s: &str, think| hear_as(Style::Glimmer, &tok, &tokens(&tok, &[(false, s)]), think);
        let got = say(&format!(" to=self<|message|>hm{next} to=commentary<|message|>I look.{next} to=w<|message|>{}{next} to=w<|message|>{}", block("\na\n"), block("b")), true);
        assert_eq!(got, [thought("hm"), text("I look."), wrote("\na\n"), wrote("b")]);
        // without a thought, and with something said after the call
        let got = say(&format!(" to=w<|message|>{}{next} to=user<|message|>ok", block("a")), false);
        assert_eq!(got, [wrote("a"), text("ok")]);
        // its template shows names as `tool.function`, so it writes `w.w` for `w`;
        // a name that nobody offered stays as it is, and the client says so
        for (name, want) in [("w.w", "w"), ("functions.w", "w"), ("a.b.w", "w"), ("w.x", "w.x"), ("xw", "xw"), ("w.", "w."), ("W.W", "W.W")] {
            let got = say(&format!(" to={name}<|message|>{}", block("a").replace("\"w\"", &format!("\"{name}\""))), false);
            assert_eq!(got, [Piece::Call(Call { id: String::new(), name: want.into(), args: obj([("text", "a".into())]) })], "{name}");
        }
        let mut both = Reader::new(vec![obj([("name", "w".into())]), obj([("name", "my.w".into())])], &[]).headed(true);
        both.push(Said::Mark(Mark::Call));
        both.push(Said::Text(block("a").replace("\"w\"", "\"my.w\"")));
        assert!(matches!(&both.finish()[..], [Piece::Call(c)] if c.name == "my.w"));
        // a file about the format, and control tokens that are only named in it
        let inner = format!("{} and </atem:parameter> </atem:invoke> <tool_call> x", block("z"));
        let got = say(&format!(" to=w<|message|>{}", block(&inner)), false);
        assert_eq!(got, [wrote(&inner)]);
        // two values of a call inside a value, and a start without an end
        let two = "<atem:parameter name=\"a\">1</atem:parameter>\n<atem:parameter name=\"b\">2</atem:parameter>";
        for inner in [two, "<atem:parameter name=\"a\">", "</atem:parameter>"] {
            let got = say(&format!(" to=w<|message|>{}", block(inner)), false);
            assert_eq!(got, [wrote(inner)]);
            let more = block(inner).replace("\n</atem:invoke>", "\n<atem:parameter name=\"n\">x</atem:parameter>\n</atem:invoke>");
            let args = obj([("text", inner.into()), ("n", "x".into())]);
            let got = say(&format!(" to=w<|message|>{more}"), false);
            assert_eq!(got, [Piece::Call(Call { id: String::new(), name: "w".into(), args })], "{inner}");
        }
        // one value names the mark that begins, the next one the mark that ends
        let (old, new) = ("x = '<atem:parameter name=\"a\">'", "x = '</atem:parameter>'");
        let call = block("#").replace("\"w\"", "\"e\"").replace("\"text\"", "\"old\"").replace("#</atem:parameter>", &format!("{old}</atem:parameter>\n<atem:parameter name=\"new\">{new}</atem:parameter>"));
        let args = obj([("old", old.into()), ("new", new.into())]);
        assert_eq!(say(&format!(" to=e<|message|>{call}"), false), [Piece::Call(Call { id: String::new(), name: "e".into(), args })]);
        // two calls in one message, and one without the frame around it
        let body = block("a").replace("</atem:invoke>", "</atem:invoke>\n<atem:invoke name=\"w\">\n</atem:invoke>");
        let got = say(&format!(" to=w<|message|>{body}"), false);
        assert_eq!(got, [wrote("a"), Piece::Call(Call { id: String::new(), name: "w".into(), args: obj([]) })]);
        let bare = block("a").replace("<atem:function_calls>\n", "").replace("\n</atem:function_calls>", "");
        assert_eq!(say(&format!(" to=w<|message|>{bare}"), false), [wrote("a")]);
        // a tool whose name begins like a recipient
        assert_eq!(say(&format!(" to=selfie<|message|>{}", block("a")), true), [wrote("a")]);
        // what is no whole call is text, and all of it, wherever it stops
        let whole = block("a");
        let last = whole.find("</atem:invoke>").expect("an end") + "</atem:invoke>".len();
        for cut in 1..whole.len() {
            let got = say(&format!(" to=w<|message|>{}", &whole[..cut]), false);
            match cut >= last && ["", "\n"].contains(&&whole[last..cut]) {
                true => assert_eq!(got, [wrote("a")], "{cut}"),
                false => assert_eq!(got, [text(&whole[..cut])], "{cut}"),
            }
        }
        for other in ["ls -l", "<atem:invoke>", &format!("{whole} more"), &whole.replace(" name=", " nam=")] {
            assert_eq!(say(&format!(" to=w<|message|>{other}{next} to=user<|message|>ok"), false), [text(&format!("{other}\n\nok"))], "{other}");
            assert_eq!(say(&format!(" to=commentary<|message|>I look.{next} to=w<|message|>{other}"), false), [text(&format!("I look.\n\n{other}"))], "{other}");
        }
        // without tools there is nothing to call
        let mut voice = Voice::new(&tok, Style::Glimmer, true, true, false);
        let (mut reader, mut got) = (voice.reader(Vec::new()), String::new());
        for t in tokens(&tok, &[(false, &format!(" to=w<|message|>{whole}{next}"))]) {
            voice.push(&tok, t, &mut |s| {
                assert_ne!(s, Said::Mark(Mark::Call));
                got.extend(reader.push(s).into_iter().map(|p| if let Piece::Text(s) = p { s } else { "?".into() }));
            });
        }
        assert_eq!(got, whole);
    }

    /// What Glimmer wrote and the client sends back is read from the store.
    #[test]
    fn calls_of_glimmer_sent_back_are_the_same_tokens() {
        let tok = Gpt2BpeTokenizer::of_bytes(&["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"]);
        let call = |s: &str| format!("<atem:function_calls>\n<atem:invoke name=\"w\">\n<atem:parameter name=\"text\">{s}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>");
        let answer = tokens(&tok, &[(false, &format!(" to=self<|message|>hm\n<|eom|><|start|>assistant to=commentary<|message|>I look.\n<|eom|><|start|>assistant to=w<|message|>{}<|eom|><|start|>assistant to=w<|message|>{}", call("\n a\n\n"), call("</b>")))]);
        let mut m = Message::assistant(String::new(), String::new());
        for p in hear_as(Style::Glimmer, &tok, &answer, true) {
            match p {
                Piece::Thought(s) => m.thought += &s,
                Piece::Text(s) => m.content += &s,
                Piece::Call(c) => m.calls.push(c),
            }
        }
        let tools = [obj([("name", "w".into())])];
        let prompt = |msgs: &[Message]| Style::Glimmer.prompt(&tok, msgs, &tools, Effort::High).expect("prompt").tokens;
        let want = [prompt(&[Message::user("hi")]), answer].concat();
        assert!(m.calls.len() == 2 && prompt(&[Message::user("hi"), m]).starts_with(&want));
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
}
