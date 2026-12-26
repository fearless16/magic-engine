//! What the user may choose.  Every setting is described once, in `ALL`: the
//! command line, the file `magic.ini` and the help text all read that table.

use std::io;
use std::path::{Path, PathBuf};

use crate::chat::Effort;

/// Looked for in the current folder, then in the home folder.
const FILE: &str = "magic.ini";

#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// Used by commands that do not name one.
    pub model: Option<String>,
    /// Folders to look for models in before the usual ones.
    models: Vec<PathBuf>,
    pub host: String,
    pub port: u16,
    /// 0: what suits the model, `usize::MAX`: as much as possible.
    pub ctx: usize,
    /// Experts per layer that the GPU holds; None: as many as fit.
    pub experts: Option<usize>,
    pub temp: Option<f32>,
    pub max: Option<usize>,
    /// None: as much as the model's makers advise.
    pub think: Option<Effort>,
    /// The server shows the reading of a long prompt as a thought.
    pub progress: bool,
    /// Bytes on the disk for the chats of the server; 0: none are kept.
    pub keep: u64,
    /// What was learned about guessing in earlier runs is used, and written
    /// down again.
    pub learn: bool,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings { model: None, models: Vec::new(), host: "127.0.0.1".into(), port: 8111, ctx: 0, experts: None, temp: None, max: None, think: None, progress: false, keep: 30 << 30, learn: true }
    }
}

struct Setting {
    name: &'static str,
    value: &'static str,
    help: &'static str,
    /// Takes a value, or refuses it.
    put: fn(&mut Settings, &str) -> Option<()>,
}

const ALL: &[Setting] = &[
    Setting { name: "model", value: "<name>", help: "model for commands that do not name one", put: |s, v| fill(&mut s.model, Some(v.into())) },
    Setting {
        name: "models",
        value: "<dirs>",
        help: "more folders with models, separated as in PATH",
        put: |s, v| fill(&mut s.models, std::env::split_paths(v).collect()),
    },
    Setting { name: "host", value: "<ip>", help: "server address (127.0.0.1, this machine only)", put: |s, v| fill(&mut s.host, v.into()) },
    Setting { name: "port", value: "<n>", help: "server port (8111)", put: |s, v| fill(&mut s.port, v.parse().ok()?) },
    Setting {
        name: "ctx",
        value: "<n>",
        help: "context in tokens, 256 or more (200000 or what the model knows), or `max` for all that fits",
        put: |s, v| fill(&mut s.ctx, if v == "max" { usize::MAX } else { v.parse().ok().filter(|&n| n >= 256)? }),
    },
    Setting {
        name: "experts",
        value: "<n>",
        help: "experts per layer of a mixture that the GPU holds, 8 or more; the others stay in system memory (as many as fit), or `all`",
        put: |s, v| fill(&mut s.experts, Some(if v == "all" { usize::MAX } else { v.parse().ok().filter(|&n| n >= 8)? })),
    },
    Setting {
        name: "temp",
        value: "<x>",
        help: "temperature, 0 to 10 (`run`: 0, else as the model's makers advise)",
        put: |s, v| fill(&mut s.temp, Some(v.parse().ok().filter(|t| (0.0..=10.0).contains(t))?)),
    },
    Setting { name: "max", value: "<n>", help: "most tokens of an answer (`run`: 1024, else no limit)", put: |s, v| fill(&mut s.max, Some(v.parse().ok()?)) },
    Setting {
        name: "think",
        value: "<how much>",
        help: "no, low, medium, high, xhigh, or yes for the model's usual; --no-think is short for no",
        put: |s, v| fill(&mut s.think, if v == "yes" { None } else { Some(Effort::named(if v == "no" { "off" } else { v })?) }),
    },
    Setting {
        name: "progress",
        value: "<yes|no>",
        help: "show the reading of a long prompt as a thought, for clients that show nothing else (no)",
        put: |s, v| fill(&mut s.progress, match v { "yes" => true, "no" => false, _ => return None }),
    },
    Setting {
        name: "keep",
        value: "<GB>",
        help: "most GB in .magic/chats in your home folder, where the server keeps long chats so that a new start need not read them again (30), or 0 for none",
        put: |s, v| fill(&mut s.keep, v.parse::<u64>().ok().filter(|&n| n <= 1 << 20)? << 30),
    },
];

fn fill<T>(place: &mut T, value: T) -> Option<()> {
    *place = value;
    Some(())
}

fn find(name: &str) -> Option<&'static Setting> {
    ALL.iter().find(|s| s.name == name)
}

impl Setting {
    fn set(&self, s: &mut Settings, value: &str) -> Result<(), String> {
        let done = if value.is_empty() { None } else { (self.put)(s, value) };
        done.ok_or_else(|| format!("'{value}' does not work for {}: {}", self.name, self.help))
    }
}

/// The settings as options, for the help text.
pub fn help() -> String {
    ALL.iter().map(|s| format!("  {:<20} {}\n", format!("--{} {}", s.name, s.value), s.help)).collect()
}

fn bad(m: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, m)
}

fn home() -> Option<PathBuf> {
    std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")).map(PathBuf::from)
}

/// A command line, taken apart.
pub struct Line {
    /// The command and what belongs to it.
    pub words: Vec<String>,
    config: Option<PathBuf>,
    options: Vec<(&'static Setting, String)>,
}

impl Line {
    pub fn read(args: impl IntoIterator<Item = String>) -> io::Result<Line> {
        let mut l = Line { words: Vec::new(), config: None, options: Vec::new() };
        let mut it = args.into_iter();
        while let Some(w) = it.next() {
            let mut value = || it.next().ok_or_else(|| bad(format!("{w} needs a value")));
            match w.strip_prefix("--") {
                _ if w == "-h" || w == "--help" => return Ok(Line { words: vec!["help".into()], config: None, options: Vec::new() }),
                None => l.words.push(w),
                Some("config") => l.config = Some(value()?.into()),
                Some("no-think") => l.options.push((find("think").expect("in the table"), "no".into())),
                Some(name) => {
                    let s = find(name).ok_or_else(|| bad(format!("unknown option {w}; see `magic help`")))?;
                    l.options.push((s, value()?));
                }
            }
        }
        Ok(l)
    }

    /// An option counts more than MAGIC_MODELS, and that more than the file.
    pub fn settings(&self) -> io::Result<Settings> {
        let mut s = Settings::default();
        let usual = || [Some(PathBuf::from(FILE)), home().map(|h| h.join(FILE))].into_iter().flatten().find(|p| p.is_file());
        if let Some(file) = self.config.clone().or_else(usual) {
            let named = |m: String| bad(format!("{}: {m}", file.display()));
            let text = std::fs::read_to_string(&file).map_err(|e| named(e.to_string()))?;
            s.read(&text, file.parent().unwrap_or(Path::new(""))).map_err(named)?;
            eprintln!("settings from {}", file.display());
        }
        if let Some(dirs) = std::env::var_os("MAGIC_MODELS").filter(|d| !d.is_empty()) {
            s.models = std::env::split_paths(&dirs).collect();
        }
        for (setting, value) in &self.options {
            setting.set(&mut s, value).map_err(bad)?;
        }
        Ok(s)
    }
}

impl Settings {
    /// Lines of `name = value`; those that start with # or ; are remarks.
    /// Folders are meant as seen from `dir`, where the file lies.
    fn read(&mut self, text: &str, dir: &Path) -> Result<(), String> {
        let mut seen = Vec::new();
        // Windows editors may start a file with this mark
        for (i, line) in text.trim_start_matches('\u{feff}').lines().map(str::trim).enumerate() {
            if line.is_empty() || line.starts_with(['#', ';']) {
                continue;
            }
            let at = |m: String| format!("line {}: {m}", i + 1);
            let (name, value) = line.split_once('=').map(|(n, v)| (n.trim(), v.trim())).ok_or_else(|| at(format!("'{line}' is not `name = value`")))?;
            let known = || ALL.iter().map(|s| s.name).collect::<Vec<_>>().join(", ");
            let setting = find(name).ok_or_else(|| at(format!("unknown setting '{name}'; there are {}", known())))?;
            if seen.contains(&name) {
                return Err(at(format!("{name} is set twice")));
            }
            seen.push(name);
            setting.set(self, value).map_err(at)?;
        }
        self.models.iter_mut().for_each(|p| *p = dir.join(&*p));
        Ok(())
    }

    /// The folder of the kept chats, if any are to be kept.
    pub fn chats(&self) -> Option<PathBuf> {
        home().filter(|_| self.keep > 0).map(|h| h.join(".magic").join("chats"))
    }

    /// The folder of what was learned about guessing, by model.
    pub fn notes(&self) -> Option<PathBuf> {
        home().filter(|_| self.learn).map(|h| h.join(".magic").join("guessing"))
    }

    /// Where to look for models, in this order.
    pub fn folders(&self) -> Vec<PathBuf> {
        self.models.iter().cloned().chain(home().map(|h| h.join("models"))).chain([PathBuf::from("models")]).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str) -> Result<Settings, String> {
        let mut s = Settings::default();
        s.read(text, Path::new("base")).map(|()| s)
    }

    #[test]
    fn a_file_says_the_same_as_options() {
        let file = read("\u{feff}# mine\r\n\r\nmodel = glimmer\r\nport=9000\r\n ctx = max\r\n; more\r\ntemp = 0.7\r\nmax = 50\r\nthink = no\r\nprogress = yes\r\nkeep = 5\r\nhost = ::1\r\n").unwrap();
        let mut line = Settings::default();
        let words = "chat --model glimmer --port 9000 --ctx max --temp 0.7 --max 50 --no-think --progress yes --keep 5 --host ::1";
        let l = Line::read(words.split(' ').map(String::from)).unwrap();
        l.options.iter().for_each(|(s, v)| s.set(&mut line, v).unwrap());
        assert_eq!(file, line);
        assert_eq!(l.words, ["chat"]);
        assert_eq!((file.port, file.ctx, file.think, file.progress, file.keep), (9000, usize::MAX, Some(Effort::Off), true, 5 << 30));
        assert!(file.chats().is_some_and(|c| c.ends_with(".magic/chats")) && read("keep = 0").unwrap().chats().is_none());
    }

    #[test]
    fn mistakes_are_named_and_never_skipped() {
        for (text, says) in [
            ("port = 80\nprot = 1", "line 2: unknown setting 'prot'"),
            ("port = 70000", "line 1: '70000' does not work for port"),
            ("ctx = 12", "ctx"),
            ("temp = NaN", "temp"),
            ("temp = -1", "temp"),
            ("think = maybe", "think"),
            ("progress = maybe", "progress"),
            ("keep = -1", "keep"),
            ("model =", "model"),
            ("glimmer", "not `name = value`"),
            ("[server]", "not `name = value`"),
            ("port = 1\nport = 2", "line 2: port is set twice"),
        ] {
            let e = read(text).expect_err(text);
            assert!(e.contains(says), "{text:?} says {e:?}");
        }
        for (line, says) in [("--prot 1", "unknown option --prot"), ("--port", "--port needs a value")] {
            let e = Line::read(line.split(' ').map(String::from)).err().expect(line).to_string();
            assert!(e.contains(says), "{line:?} says {e:?}");
        }
    }

    #[test]
    fn folders_are_seen_from_the_file() {
        let list = std::env::join_paths(["near", "far"]).unwrap();
        let s = read(&format!("models = {}", list.to_str().unwrap())).unwrap();
        assert_eq!(s.folders()[..2], [Path::new("base").join("near"), Path::new("base").join("far")]);
        assert_eq!(s.folders().last(), Some(&PathBuf::from("models")));
    }
}
