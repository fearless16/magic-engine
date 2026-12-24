//! Talking to the model in the terminal: one question or a conversation.

use std::io::{self, BufRead, IsTerminal, Write};
use std::sync::mpsc::{self, Receiver};
use std::time::Duration;

use crate::chat::{Effort, Message, Piece, Said};
use crate::rows::{Sampling, seed};
use crate::session::Session;

/// Lines that follow each other this closely were pasted, not typed.
const PASTED: Duration = Duration::from_millis(30);

const HELP: &str = "\
Enter sends, and stops an answer that is being written.
  /new   start over
  /help  this text
  /bye   end";

/// Prints the answer to `msgs` while it is made, for as long as `go_on` says so.
fn answer(s: &mut Session, msgs: &[Message], go_on: impl Fn() -> bool) -> io::Result<Message> {
    let usual = s.usual;
    let prompt = s.words.chat(msgs, &[], usual.effort)?;
    let tok = s.words.tok.clone();
    let mut voice = s.words.voice(true, usual.effort != Effort::Off);
    let mut reader = voice.reader(Vec::new());
    let (mut out, mut said, mut thought) = (io::stdout(), String::new(), String::new());
    let mut keep = |pieces: Vec<Piece>| {
        for p in pieces {
            match p {
                Piece::Text(t) => said += &t,
                Piece::Thought(t) => thought += &t,
                Piece::Call(_) => unreachable!("no tools were offered"),
            }
        }
    };
    // a mark stands on a line of its own, also when the model has no line ends there
    let (mut fresh, mut marked) = (true, false);
    let mut show = |s: Said| {
        let (t, mark) = (s.letters(), matches!(s, Said::Mark(_)));
        let gap = if (mark || marked) && !fresh && !t.starts_with('\n') { "\n" } else { "" };
        (fresh, marked) = (t.ends_with('\n'), mark);
        let shown = write!(out, "{gap}{t}").and_then(|()| out.flush()).is_ok();
        keep(reader.push(s));
        shown
    };
    let st = s.dec.generate(&prompt, usual.max, Sampling { seed: seed(), ..usual.sampling }, &go_on, |t, _| {
        let mut shown = true;
        voice.push(&tok, t, &mut |s| shown &= show(s));
        shown && go_on()
    })?;
    voice.finish(&mut |s| {
        show(s);
    });
    show(Said::Text("\n".into()));
    let cut = if st.cut { ", cut off at the limit" } else { "" };
    eprintln!("\n{} tokens, {:.0} tok/s, {:.2} tokens per GPU pass{cut}", st.new, st.speed(), st.per_pass());
    keep(reader.finish());
    Ok(Message::assistant(said.trim_end().into(), thought))
}

pub fn once(mut s: Session, text: &str) -> io::Result<()> {
    answer(&mut s, &[Message::user(text)], || true).map(|_| ())
}

/// What is typed, also while the model answers.
struct Keys {
    lines: Receiver<io::Result<String>>,
    /// A person types.  From a file or a program every line is a message.
    live: bool,
}

impl Keys {
    fn new() -> Keys {
        let (send, lines) = mpsc::channel();
        std::thread::spawn(move || io::stdin().lock().lines().try_for_each(|l| send.send(l)));
        Keys { lines, live: io::stdin().is_terminal() }
    }

    /// The next message; none when the input has ended.
    fn next(&self) -> io::Result<Option<String>> {
        let Ok(first) = self.lines.recv() else { return Ok(None) };
        let mut text = first?;
        while self.live && let Ok(more) = self.lines.recv_timeout(PASTED) {
            text = text + "\n" + &more?;
        }
        Ok(Some(text))
    }

    fn pressed(&self) -> bool {
        self.live && self.lines.try_recv().is_ok()
    }
}

pub fn chat((name, mut s): (String, Session)) -> io::Result<()> {
    let keys = Keys::new();
    eprintln!("\n{name}\n{HELP}");
    let mut msgs = Vec::new();
    loop {
        eprint!("\n> ");
        let Some(text) = keys.next()? else { return Ok(()) };
        match text.trim() {
            "" => {}
            "/bye" => return Ok(()),
            "/new" => msgs.clear(),
            "/help" => eprintln!("{HELP}"),
            _ => {
                msgs.push(Message::user(&text));
                match answer(&mut s, &msgs, || !keys.pressed()) {
                    Ok(m) => msgs.push(m),
                    // for example a conversation that no longer fits
                    Err(e) if e.kind() == io::ErrorKind::InvalidInput => {
                        msgs.pop();
                        eprintln!("error: {e}\n/new starts over");
                    }
                    Err(e) => return Err(e),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(live: bool, lines: &[&str]) -> Keys {
        let (send, rest) = mpsc::channel();
        lines.iter().for_each(|l| send.send(Ok(l.to_string())).unwrap());
        Keys { lines: rest, live }
    }

    #[test]
    fn a_pasted_text_is_one_message_and_a_file_has_one_per_line() {
        let typed = keys(true, &["fn main() {", "", "}"]);
        assert_eq!(typed.next().unwrap().unwrap(), "fn main() {\n\n}");
        assert!(typed.next().unwrap().is_none());
        let file = keys(false, &["one", "two"]);
        assert!(!file.pressed(), "a waiting line must not stop the answer to the one before");
        assert_eq!([file.next().unwrap().unwrap(), file.next().unwrap().unwrap()], ["one", "two"]);
    }

    #[test]
    fn enter_stops_an_answer_and_the_end_of_input_does_not() {
        let k = keys(true, &[""]);
        assert!(k.pressed());
        assert!(!k.pressed());
    }
}
