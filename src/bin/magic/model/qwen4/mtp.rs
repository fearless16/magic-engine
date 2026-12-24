//! The layer the model brings along to guess: from what the streams hold
//! after a token and from the token that follows, it says what comes after
//! that.  Run on its own output again and again, it grows a tree.

use std::io;

use super::load::Parts;
use super::{Before, Layer, Qwen4, Sizes};
use crate::gpu::{Buf, Cmd, Gpu, Input, Mat, Pass, Pipe, Pipes, Place, Tape, WRITE, spv};
use crate::guess::{TOP, Tree, chances};
use crate::model::Recorded;
use crate::rows::{MAX_ROWS, ROOT, Sampling};

/// Token ids the guesser chooses from.  Ids are ordered by how early the
/// tokenizer learned them, so nearly all text uses the first quarter, and the
/// output matrix is the largest one there is.
pub const COMMON: usize = 65536;
/// Rows the guesser takes per step, and steps.
const FAN: usize = 4;
const STEPS: usize = 8;
/// Guesses less likely than this are not followed further: a step has to
/// bring more than the 0.7 ms it takes.
const FOLLOW: f32 = 0.35;

/// Which pass of the guesser.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Kind {
    rows: usize,
    /// it goes on from its own last pass, not from the exact model
    own: bool,
    /// someone wants to know the tokens
    say: bool,
    /// the matrix cores read the older part of the text
    long: bool,
}

pub struct Guesser {
    join: Mat,
    gains: Buf,
    pub layer: Layer,
    /// what makes its text ready for the output matrix
    last: Before,
    input: Pipe,
    top_pipe: Pipe,
    /// embeddings of its rows, and which row of the streams belongs to each
    e: Buf,
    from: Buf,
    h: Buf,
    x: Buf,
    logits: Buf,
    top: Buf,
    pub pass: Pass,
    cmds: Recorded<Kind>,
    /// rows of the last exact pass that became text
    pub due: Vec<usize>,
    /// whether it has been shown those
    pub shown: bool,
}

impl Guesser {
    /// It is layer number `l` of the file.
    pub fn load(from: &mut Parts, gpu: &Gpu, s: &Sizes, l: usize, kv_slots: usize) -> io::Result<Guesser> {
        let n = |t: &str| format!("blk.{l}.{t}.weight");
        let body = from.full(l)?;
        let mut gains = from.src.vector(&n("nextn.enorm"), s.d)?;
        gains.extend(from.src.vector(&n("nextn.hnorm"), s.streams * s.d)?);
        let r = MAX_ROWS;
        let mapped = |n: usize| gpu.buffer((n * 4) as u64, Place::VramMapped);
        let vram = |n: usize| gpu.buffer(n as u64, Place::Vram);
        let last = if s.streams == 1 {
            Before::Norm(from.up.floats(&from.src.vector(&n("nextn.shared_head_norm"), s.d)?)?)
        } else {
            Before::Mix(from.mix(&n("nextn.hc_head_norm"), &n("nextn.hc_head_down"), &n("nextn.hc_head_up"), 0)?)
        };
        Ok(Guesser {
            join: from.one(&n("nextn.eh_proj"), s.d, 2 * s.d)?,
            gains: from.up.floats(&gains)?,
            layer: from.layer(l, body)?,
            last,
            input: gpu.pipeline(spv!("mtp"), 64, &[s.streams as u32, 0, 0, 512])?,
            top_pipe: gpu.pipeline(spv!("topk"), 64, &[TOP as u32, 0, 0, 1024])?,
            e: mapped(r * s.d)?,
            from: mapped(r)?,
            h: vram(r * s.streams * 2 * s.d * 2)?,
            x: vram(r * s.streams * s.d * 4)?,
            logits: vram(r * COMMON * 4)?,
            top: gpu.buffer((r * TOP * 8) as u64, Place::Readback)?,
            pass: Pass::new(gpu, kv_slots)?,
            cmds: Recorded::new(),
            due: Vec::new(),
            shown: true,
        })
    }

    pub fn need(&self, p: &mut Pipes, gpu: &Gpu, d: usize) -> io::Result<()> {
        p.need(gpu, &self.join, WRITE)?;
        self.last.need(p, gpu, d)?;
        self.layer.need(p, gpu, d)
    }

    /// What it said after its row `row`, which is at `pos`.
    fn said(&self, row: usize, pos: usize, sm: Sampling) -> impl Iterator<Item = (u32, f32)> {
        let top = &self.top.slice::<[u32; 2]>()[row * TOP..][..TOP];
        let top: [(f32, u32); TOP] = std::array::from_fn(|i| (f32::from_bits(top[i][0]), top[i][1]));
        top.into_iter().map(|t| t.1).zip(chances(top, pos, sm))
    }
}

impl Qwen4 {
    /// A tree of guesses for what follows `pending`.
    pub fn guess(&self, g: &mut Guesser, pending: u32, sm: Sampling) -> io::Result<Tree> {
        let rows = self.catch_up(g, pending, true)?;
        let past = self.text.len();
        let mut all: Vec<(usize, u32, f32)> = g.said(rows - 1, past, sm).map(|(token, p)| (ROOT, token, p)).collect();
        // its rows of the last step: the guess each one follows, and the slots
        // of the guesses before it
        let mut step: Vec<(usize, Vec<u32>)> = vec![(ROOT, Vec::new())];
        let (mut first, mut used) = (0, 0);
        let mut base = rows - 1;
        for _ in 1..STEPS {
            let mut next: Vec<usize> = (first..all.len()).filter(|&i| all[i].2 >= FOLLOW).collect();
            next.sort_by(|&a, &b| all[b].2.total_cmp(&all[a].2));
            next.truncate(FAN);
            if next.is_empty() || past + used + next.len() > self.ctx {
                break;
            }
            g.pass.after(past);
            let mut now = Vec::with_capacity(next.len());
            for (t, &i) in next.iter().enumerate() {
                let from = step.iter().position(|s| s.0 == all[i].0).expect("its parent was followed");
                let mut path = step[from].1.clone();
                let slot = self.slots.of(used);
                path.push(slot);
                used += 1;
                g.pass.row(t, past + path.len() - 1, slot, &path);
                self.ask(g, t, base + from, (past + path.len(), all[i].1))?;
                now.push((i, path));
            }
            self.run_guess(g, Kind { rows: now.len(), own: true, say: true, long: false }, past)?;
            (first, base) = (all.len(), 0);
            for (t, &(i, ref path)) in now.iter().enumerate() {
                let p = all[i].2;
                all.extend(g.said(t, past + path.len(), sm).map(|(token, q)| (i, token, p * q)));
            }
            step = now;
        }
        Ok(Tree::sorted(&all, MAX_ROWS - 1))
    }

    /// Row `t` of its next pass: `token` at `place`, after row `from` of the
    /// streams.
    fn ask(&self, g: &Guesser, t: usize, from: usize, (place, token): (usize, u32)) -> io::Result<()> {
        g.from.slice::<u32>()[t] = from as u32;
        self.meaning(place, token, &mut g.e.slice::<f32>()[t * self.s.d..][..self.s.d])
    }

    /// Shows the guesser the rows that became text since its last turn; `next`
    /// is the token after the text.  Returns how many there were.
    pub fn catch_up(&self, g: &mut Guesser, next: u32, say: bool) -> io::Result<usize> {
        let t = g.due.len();
        let past = self.text.len() - t;
        let rows: Vec<(usize, u32)> = (0..t).map(|i| (if i == 0 { ROOT } else { i - 1 }, self.slots.at(past + i))).collect();
        g.pass.write(past, Sampling::default(), (1.0, 0.0), &rows);
        for (i, &row) in g.due.iter().enumerate() {
            let place = past + i + 1;
            self.ask(g, i, row, (place, self.text.get(place).copied().unwrap_or(next)))?;
        }
        self.run_guess(g, Kind { rows: t, own: false, say, long: false }, past)?;
        g.shown = true;
        Ok(t)
    }

    /// `past`: committed positions of its pass; `kind.long` follows from it.
    fn run_guess(&self, g: &mut Guesser, mut kind: Kind, past: usize) -> io::Result<()> {
        kind.long = self.reach_far(past, kind.rows);
        if !g.cmds.contains_key(&kind) {
            let c = self.record_guess(g, kind)?;
            g.cmds.insert(kind, c);
        }
        self.gpu.run(&g.cmds[&kind])
    }

    fn record_guess(&self, m: &Guesser, kind: Kind) -> io::Result<Cmd> {
        let (g, w, d) = (&self.gpu, &self.w, self.s.d);
        let c = g.cmd()?;
        let mut r = Tape { g, c: &c, p: &self.p, rope: self.turns.addr(), ps: m.pass.addr(), t: kind.rows as u32, eps: self.s.eps, stamps: None };
        r.begin()?;
        let (from, x) = (if kind.own { &m.x } else { &w.x }, m.x.addr);
        // one stream: the text comes before its norm, which the input makes up
        // for with the gain of that norm
        let pre = match if kind.own { &m.last } else { &self.last } {
            Before::Norm(gain) => gain.addr,
            Before::Mix(_) => 0,
        };
        r.go(m.input, [m.e.addr, from.addr, m.gains.addr, m.from.addr, m.h.addr, pre], [d as u32, self.s.eps.to_bits()], [r.t, 1, 1]);
        r.mark("guess");
        r.mul_part(WRITE, &m.join, 0, Input::half(&m.h), x, d, (r.t * self.s.streams as u32, m.join.groups));
        r.mark("guess");
        self.layer(&mut r, x, &m.layer, false, kind.long);
        if kind.say {
            self.before(&mut r, x, &m.last, true);
            r.mul_part(WRITE, &self.head, 0, Input::half(&w.mixed_h), m.logits.addr, COMMON, (r.t, (COMMON / 64) as u32));
            r.mark("guess");
            r.go(m.top_pipe, [m.logits.addr, m.top.addr], [COMMON as u32, COMMON as u32], [r.t, 1, 1]);
        } else if self.s.streams > 1 {
            // nobody reads on from a single stream
            self.join(&mut r, x);
        }
        g.end(&c)?;
        Ok(c)
    }
}
