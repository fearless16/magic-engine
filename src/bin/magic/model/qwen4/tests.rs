//! The kernels of this model against plain arithmetic.

use rayon::prelude::*;

use super::super::EVERY;
use super::steps::Loose;
use super::*;
use crate::gpu::{Loader, spv};
use crate::weights::{f16_to_f32, f32_to_f16};

/// The blocks index.comp picks for rows of a tree after a long text,
/// against the same rule in plain arithmetic.
#[test]
fn long_texts_are_read_by_the_rule() {
    // the usual long text, the usual context and the longest the model knows
    for ctx in [9004, 200_000, 1 << 20] {
        read_by_the_rule(ctx);
    }
}

fn read_by_the_rule(ctx: usize) {
    let gpu = Gpu::open().expect("a GPU");
    // completes a block, and the next rows fill the context
    let past = ctx - 1;
    let slots = ctx + MAX_ROWS;
    // the rotation is only read around the rows: those places
    let base = past - 3;
    let floats = |n: usize| gpu.buffer(n as u64 * 4, Place::VramMapped).expect("buffer");
    let (y, norms, rope, q) = (floats(3 * 640), floats(256), floats(8 * 256), floats(3 * 512));
    let half = || gpu.buffer((slots * 256) as u64, Place::Ram).expect("buffer");
    let (tokens, blocks, keys, picks) = (half(), half(), floats(4), floats(3 * 513));
    keys.slice::<u64>()[..2].copy_from_slice(&[tokens.addr, blocks.addr]);
    let pass = Pass::new(&gpu, slots).expect("buffer");
    let mut state = 3u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 13) as f32 % 2001.0 / 1000.0 - 1.0
    };
    y.slice::<f32>().iter_mut().for_each(|v| *v = next());
    norms.slice::<f32>().iter_mut().for_each(|v| *v = next() + 1.5);
    // random keys, made where the CPU can read them again quickly
    let random = |seed: u32| {
        let mut v = vec![0u16; slots * 128];
        v.par_chunks_mut(128).enumerate().for_each(|(slot, v)| {
            let mut state = (slot as u32).wrapping_mul(2_654_435_761) ^ seed;
            for v in v {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *v = f32_to_f16((state >> 13) as f32 % 2001.0 / 1000.0 - 1.0);
            }
        });
        v
    };
    let (mut token_keys, mut block_keys) = (random(1), random(2));
    tokens.slice::<u16>()[..slots * 128].copy_from_slice(&token_keys);
    blocks.slice::<u16>()[..slots * 128].copy_from_slice(&block_keys);
    for (i, v) in rope.slice::<f32>().chunks_exact_mut(2).enumerate() {
        let a = (base + i / 128) as f32 * 0.7f32.powi((i % 128) as i32);
        (v[0], v[1]) = (a.cos(), a.sin());
    }
    // the text lies in the cache back to front
    let used: Vec<u32> = (0..past as u32).map(|i| slots as u32 - 1 - i).collect();
    pass.keep(0, &used);
    // position `past` completes a block; the next follows it, and a rival of it
    pass.write(past, Sampling::default(), (1.0, 0.0), &[(ROOT, 5), (0, 9), (0, 2)]);
    let index = spv!("index");
    let c = gpu.cmd().expect("cmd");
    gpu.begin(&c).expect("begin");
    let most = steps::most_blocks(ctx);
    let scores = gpu.buffer(steps::score_bytes(ctx), Place::Vram).expect("buffer");
    for (mode, m, lanes, runs) in [(0, 1, 64, 1), (1, 1, 64, 1), (2, most, 64, most * 4), (3, most, 1024, 1)] {
        let places = [y.addr, norms.addr, rope.addr.wrapping_sub(base as u64 * 1024), keys.addr, q.addr, picks.addr, pass.addr(), scores.addr];
        gpu.dispatch(&c, gpu.pipeline(index, 64, &[mode, m, 0, lanes]).expect("pipeline"), places, [128, 1e-6f32.to_bits()], [3, runs, 1]);
        gpu.barrier(&c);
    }
    gpu.end(&c).expect("end");
    gpu.run(&c).expect("run");

    let (tokens_buf, blocks_buf) = (tokens, blocks);
    // the pass wrote the keys of its rows
    for slot in [5, 9, 2] {
        let at = slot * 128..(slot + 1) * 128;
        token_keys[at.clone()].copy_from_slice(&tokens_buf.slice::<u16>()[at.clone()]);
        block_keys[at.clone()].copy_from_slice(&blocks_buf.slice::<u16>()[at]);
    }
    let (y, norms, rope, tokens, blocks) = (y.slice::<f32>(), norms.slice::<f32>(), rope.slice::<f32>(), &token_keys, &block_keys);
    let turned = |v: &[f32], gain: usize, pos: usize| -> Vec<f32> {
        let size = (v.iter().map(|v| v * v).sum::<f32>() / 128.0 + 1e-6).sqrt();
        let v: Vec<f32> = v.iter().zip(&norms[gain..]).map(|(v, g)| v / size * g).collect();
        let r = |i: usize| (rope[(pos - base) * 256 + i * 2], rope[(pos - base) * 256 + i * 2 + 1]);
        (0..128).map(|i| match i {
            0..32 => v[i] * r(i).0 - v[i + 32] * r(i).1,
            32..64 => v[i - 32] * r(i - 32).1 + v[i] * r(i - 32).0,
            _ => v[i],
        }).collect()
    };
    for (t, (pos, slot)) in [(past, 5usize), (past + 1, 9), (past + 1, 2)].into_iter().enumerate() {
        let kept: Vec<f32> = tokens[slot * 128..][..128].iter().map(|&k| f16_to_f32(k)).collect();
        assert!(kept.iter().zip(&y[t * 640 + 512..]).all(|(a, b)| (a - b).abs() < 1e-3));
        let at = |j: usize| if j < past { used[j] as usize } else { 5 };
        let block = |b: usize| -> Vec<f32> { blocks[at(b * 4 + 3) * 128..][..128].iter().map(|&k| f16_to_f32(k)).collect() };
        if t == 0 {
            let mean: Vec<f32> = (0..128).map(|i| (0..4).map(|j| f16_to_f32(tokens[at(pos - 3 + j) * 128 + i])).sum::<f32>() / 4.0).collect();
            let want = turned(&mean, 128, pos - 3);
            assert!(want.iter().zip(block(pos / 4)).all(|(a, b)| (a - b).abs() < 4e-3), "key of the new block");
        }
        let qs: Vec<Vec<f32>> = (0..4).map(|h| turned(&y[t * 640 + h * 128..][..128], 0, pos)).collect();
        let whole = (pos + 1) / 4;
        let score: Vec<f32> = (0..whole).into_par_iter().map(|b| {
            let k = block(b);
            qs.iter().map(|q| q.iter().zip(&k).map(|(a, b)| a * b).sum::<f32>().max(0.0)).sum()
        }).collect();
        let got = &picks.slice::<u32>()[t * 513..][..513];
        assert_eq!(got[0], 0);
        assert!(got[1..].windows(2).all(|w| w[0] < w[1]) && (got[512] as usize) < whole, "in text order");
        let least = got[1..].iter().map(|&b| score[b as usize]).fold(f32::MAX, f32::min);
        let mut picked = vec![false; whole];
        got[1..].iter().for_each(|&b| picked[b as usize] = true);
        let most = (0..whole).filter(|&b| !picked[b]).map(|b| score[b]).fold(0.0, f32::max);
        assert!(least > most - 0.02, "{ctx} tokens, row {t}: picked {least}, left out {most}");
    }
    [tokens_buf, blocks_buf, scores].into_iter().for_each(|b| gpu.free(b));
}

/// The 125B has no list of its layers, only how often full attention comes.
#[test]
fn layers_without_a_list_follow_the_interval() {
    assert_eq!(load::kinds(9, 4), [1, 1, 1, 0, 1, 1, 1, 0, 1]);
}

/// A chat that grew long has no snapshot left at the start it shares with
/// others: the copy of that start is still needed.
#[test]
fn a_copy_of_a_start_stays_while_the_longer_text_cannot_go_back() {
    let snaps = [94_400usize, 120_000, 150_000];
    let goes = |len: usize| replaces(150_000, snaps.into_iter(), len);
    assert!(!goes(20_000) && !goes(94_399) && !goes(119_000));
    assert!(goes(94_400) && goes(95_000) && goes(120_500) && goes(150_000));
    // as good as nothing to read
    assert!(goes(FEW));
}

#[test]
fn old_snapshots_get_sparse_and_new_ones_stay_close() {
    let mut ats: Vec<usize> = Vec::new();
    for at in (8192..=200_000).step_by(8192) {
        if ats.len() == SNAPS {
            ats.push(at);
            let gone = dispensable(&ats, &[]);
            assert!(gone < ats.len() - 2);
            ats.remove(gone);
            ats.pop();
        }
        ats.push(at);
    }
    let holes: Vec<usize> = ats.iter().zip(&ats[1..]).map(|(a, b)| b - a).collect();
    assert_eq!(ats.len(), SNAPS);
    assert!(ats.iter().any(|&a| a < 100_000), "{ats:?}");
    // the further from the end, the wider
    assert!(holes.windows(2).all(|h| h[0] >= h[1]), "{ats:?}");
}

/// The places of the snapshots as reading and writing make them: `feed_while`
/// asks for one before a pass that crosses `EVERY`, before the last pass and at
/// the end, and the pass that follows takes it where the state ends then.
#[derive(Default)]
struct Places {
    ats: Vec<usize>,
    len: usize,
    want: bool,
    held: Vec<usize>,
}

impl Places {
    fn pass(&mut self, rows: usize) {
        let at = self.len;
        self.len += rows;
        if std::mem::take(&mut self.want) && at > 0 && !self.ats.contains(&at) {
            if self.ats.len() == SNAPS {
                let gone = dispensable(&self.ats.iter().copied().chain([at]).collect::<Vec<_>>(), &self.held);
                self.ats.remove(gone);
            }
            self.ats.push(at);
        }
    }

    fn read(&mut self, n: usize) {
        for from in (0..n).step_by(MAX_ROWS) {
            let rows = MAX_ROWS.min(n - from);
            self.want |= from + rows == n || self.len / EVERY != (self.len + rows) / EVERY;
            self.pass(rows);
        }
        self.want = true;
    }

    fn write(&mut self, n: usize) {
        (0..n).for_each(|_| self.pass(1));
    }
}

/// A long chat is read and some short turns follow.  A cut far back has to
/// find a place: the places must not all crowd at the end.
#[test]
fn a_long_chat_can_be_cut_back_far() {
    let mut state = 7u64;
    let mut length = || {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        20 + (state >> 33) as usize % 381
    };
    for chat in 0..50 {
        let mut p = Places::default();
        p.read(108_160);
        for turn in 0..=10 {
            if turn > 0 {
                p.read(length());
                p.write(length());
            }
            // What is read again beside what was cut off, after the `EVERY`
            // tokens that a step between two places can always cost: after up
            // to 2 short turns less than what was cut off.  Later the oldest
            // places thin out (8 are few for such a chat) and it is up to 1.3
            // times that.
            let most = if turn <= 2 { 0.8 } else { 1.3 };
            for n in 30_000..p.len {
                let left = cut_to(p.len, p.len, p.ats.iter().copied(), n);
                let bound = EVERY as f64 + most * (p.len - n + FEW) as f64;
                assert!((n - left) as f64 <= bound, "chat {chat}, turn {turn}: a cut to {n} of {} leaves {left}, places {:?}", p.len, p.ats);
            }
        }
    }
}

/// A chat of 60 turns still starts the next new one: the place where it left
/// the others stays, and cuts elsewhere find about as much as without it.
#[test]
fn the_place_where_chats_part_stays() {
    // a chat that shares 13,200 tokens was cut back to 8192
    let chat = |held: &[usize]| {
        let mut p = Places { ats: vec![8192], len: 8192, held: held.to_vec(), ..Default::default() };
        p.read(13_200 - 8192);
        p.read(800);
        for _ in 0..60 {
            p.write(300);
            p.read(700);
        }
        p
    };
    let left = |p: &Places, n: usize| cut_to(p.len, p.len, p.ats.iter().copied(), n);
    let (with, without) = (chat(&[13_200]), chat(&[]));
    assert_eq!(with.len, 74_000);
    assert_eq!(left(&with, 13_200), 13_200, "{:?}", with.ats);
    assert_ne!(left(&without, 13_200), 13_200, "the test shows nothing: {:?}", without.ats);
    // one of 8 is taken away from the rest, no more
    let worst = |p: &Places| (13_200..p.len).map(|n| n - left(p, n)).max().expect("cuts");
    println!("read again at most: {} with, {} without", worst(&with), worst(&without));
    assert!(worst(&with) <= 2 * worst(&without), "{:?} against {:?}", with.ats, without.ats);
    // the place itself, one before and one after
    let ats = [1000, 2000, 3000, 4000, 5000];
    let goes = |held: &[usize]| ats[dispensable(&ats, held)];
    let first = goes(&[]);
    assert_ne!(goes(&[first]), first);
    assert_ne!(goes(&[first + 999]), first);
    assert_eq!(goes(&[first + 1000]), first);
    assert_eq!(goes(&[first - 1]), first);
    // all of them: one goes nevertheless
    assert_eq!(goes(&ats), first);
}

/// MAGIC_HELD=<n>: that many experts per layer on the GPU, for the tests with a
/// model.  Run these one per process: GPU memory comes back only when it ends.
fn wished() -> Option<usize> {
    std::env::var("MAGIC_HELD").ok().map(|n| n.parse().expect("a number of experts"))
}

/// Going back to a snapshot and reading again has to say what reading said the
/// first time.  Needs a model: MAGIC_QWEN4=<file> and `--ignored`.
#[test]
#[ignore]
fn a_text_cut_back_to_a_snapshot_reads_the_same() {
    let path = std::env::var("MAGIC_QWEN4").expect("the model file in MAGIC_QWEN4");
    let mut m = crate::model::load(path.as_ref(), 30_000, wished(), None, (0, 0)).expect("a model");
    let text: Vec<u32> = (0..26_000u32).map(|i| 300 + (i / 7 * 97 + i % 7 * 1013) % 40_000).collect();
    let first = m.feed(&text, Sampling::default()).expect("read");
    for n in [20_001, 8_300, 100] {
        m.truncate(n).expect("cut");
        let left = m.text().len();
        assert!(left <= n);
        let again = m.feed(&text[left..n + 500], Sampling::default()).expect("read again");
        let same = again.iter().zip(&first[left..]).filter(|(a, b)| a == b).count();
        println!("cut to {n}: {left} left, {same}/{} the same", again.len());
        assert_eq!(same, again.len());
    }
}

/// `n` tokens in an order of their own for every `k`.
fn words(n: usize, k: usize) -> Vec<u32> {
    (0..n).map(|i| 300 + ((i / 7 * k + i % 7 * 1013) % 40_000) as u32).collect()
}

fn read(m: &mut Qwen4, t: &[u32]) -> Vec<u32> {
    m.feed(t, Sampling::default()).expect("read")
}

/// Cuts the text; every cut leaves what `left` said before it.
fn shorten(m: &mut Qwen4, n: usize) {
    let left = m.left(None, n);
    m.truncate(n).expect("cut");
    assert_eq!(m.text().len(), left, "cut to {n}");
}

/// Two tokens with a wrong guess between them: else every text has the same
/// slots, and wrong tables go unseen.
fn guessed(m: &mut Qwen4, t: &[u32]) -> [u32; 2] {
    let rows = [t[0], 7, t[1]];
    let next = m.forward(&rows, &[ROOT, ROOT, 0], Sampling::default()).expect("a tree");
    m.commit(&rows, &[0, 2]);
    [next[0], next[2]]
}

/// What the guesser drafts, to the bit.
fn drafted(m: &mut Qwen4, pending: u32) -> (Vec<(usize, u32)>, Vec<u32>) {
    let Some(Draft::Tree(t)) = m.draft(pending, Sampling::default()).expect("draft") else { panic!("no draft") };
    assert!(t.len() > 0, "an empty draft");
    (t.nodes, t.p.iter().map(|p| p.to_bits()).collect())
}

/// Reading a prompt asks only for the answer after its last token.  That must
/// leave the same memory, snapshots and guesser as reading with all answers.
/// Needs a model: MAGIC_QWEN4=<file> and `--ignored`.
#[test]
#[ignore]
fn a_prompt_read_without_answers_leaves_the_same() {
    let path = std::path::PathBuf::from(std::env::var("MAGIC_QWEN4").expect("the model file in MAGIC_QWEN4"));
    let idx = crate::loader::gguf::scan_gguf(&path).expect("a model file");
    let m = &mut Qwen4::load(crate::model::Plan { path, idx, ctx: 20_000, drafter: None, held: wished(), eyes: (0, 0) }).expect("a model");
    let (text, more) = (words(9000, 97), words(200, 31));
    let mut run = |all: bool| {
        m.truncate(0).expect("empty");
        // slots out of order, and a row that did not stay
        read(m, &text[..100]);
        guessed(m, &text[100..102]);
        let t = std::time::Instant::now();
        // the second reading finds a snapshot wanted and the last rows of the
        // first one not in the state yet
        m.feed_while(&text[102..8400], Sampling::default(), all, &|_| true).expect("read");
        let says = m.feed_while(&text[8400..], Sampling::default(), all, &|_| true).expect("read");
        println!("all answers {all}: {:.0} tokens/s", (text.len() - 102) as f64 / t.elapsed().as_secs_f64());
        assert_eq!(says.len(), if all { text.len() - 8400 } else { 1 });
        let ends = (says[says.len() - 1], drafted(m, more[0]), read(m, &more), drafted(m, 5));
        let ats: Vec<usize> = m.snaps.iter().map(|s| s.at).collect();
        // back to the snapshot between the two readings
        shorten(m, 8500);
        let left = m.text().len();
        assert_eq!(left, 8400, "{ats:?}");
        let again = read(m, &text[left..]);
        (ends, ats, left, again[again.len() - 400..].to_vec(), drafted(m, more[0]))
    };
    let (with, without) = (run(true), run(false));
    println!("snapshots {:?} and {:?}", with.1, without.1);
    assert!(with.0 == without.0, "another answer or draft at the end");
    assert_eq!(with.1, without.1);
    assert!(with.3 == without.3 && with.4 == without.4, "another answer after going back to {}", without.2);
}

/// The tables of the passes hold the slots of the whole text.  Looked at
/// directly: one wrong entry of the guesser's table changes no bit of a draft.
fn tables_hold_the_slots(m: &Qwen4) {
    let left = m.text().len();
    let slots: Vec<u32> = (0..left).map(|i| m.slots.at(i)).collect();
    assert!(m.pass.kept(left) == slots, "the table of the model");
    assert!(m.guesser.as_ref().is_none_or(|g| g.pass.kept(left) == slots), "the table of the guesser");
}

/// A text kept on the disk says and drafts after a new start what it said
/// before.  Needs a model: MAGIC_QWEN4=<file> and `--ignored`; MAGIC_DEPTH as
/// wanted.
#[test]
#[ignore]
fn a_kept_text_reads_the_same() {
    let path = std::path::PathBuf::from(std::env::var("MAGIC_QWEN4").expect("the model file in MAGIC_QWEN4"));
    let depth: usize = std::env::var("MAGIC_DEPTH").map_or(3000, |d| d.parse().expect("a length"));
    let ctx = depth + 8000;
    // GPU memory comes back only when a process ends, and few models fit twice:
    // each half of the test is a process of its own
    let Ok(root) = std::env::var("MAGIC_KEPT") else {
        let root = std::env::temp_dir().join(format!("magic-kept-model-{}", std::process::id()));
        let me = std::env::current_exe().expect("this program");
        let name = "model::qwen4::tests::a_kept_text_reads_the_same";
        let half = |_: &&str| std::process::Command::new(&me).args(["--ignored", "--exact", "--nocapture", name]).env("MAGIC_KEPT", &root).status().expect("a process").success();
        let done: Vec<&str> = ["keep", "recall"].into_iter().take_while(half).collect();
        let _ = std::fs::remove_dir_all(&root);
        assert_eq!(done, ["keep", "recall"], "the halves that went well");
        return;
    };
    let root = std::path::PathBuf::from(root);
    // what the first half leaves for the second: the answers and the draft
    let note = root.join("want");
    let start = || {
        let idx = crate::loader::gguf::scan_gguf(&path).expect("a model file");
        let m = Qwen4::load(crate::model::Plan { path: path.clone(), idx, ctx, drafter: None, held: wished(), eyes: (0, 0) }).expect("a model");
        let shelf = Shelf::open(&m.gpu, &root, &[&path], ctx, 30 << 30).expect("a shelf");
        (m, shelf)
    };
    // A is full[..depth], A2 the 300 after it, then 200 to go on with
    let (full, b, a2) = (words(depth + 500, 97), words(5000, 131), depth..depth + 300);
    let cut = depth * 2 / 3;
    // the guess that is wrong is right before the end of A
    let build = |m: &mut Qwen4| {
        shorten(m, 0);
        let mut said = read(m, &full[..cut]);
        said.extend(read(m, &full[cut..depth - 4]));
        said.extend(guessed(m, &full[depth - 4..]));
        said.extend(read(m, &full[depth - 2..depth]));
        said
    };
    let keep = |m: &mut Qwen4, shelf: &mut Shelf| {
        let t = std::time::Instant::now();
        let Saved::Whole { rows, snaps } = m.keep(shelf, &mut || false).expect("keep") else { panic!("not kept") };
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let chat = shelf.kept.chats.last().expect("the chat");
        let row: u64 = chat.head.slots[0].rows.iter().sum();
        println!("keep: {} rows and {snaps} snapshots, {:.3} GB in {ms:.0} ms; the folder has {:.3} GB, a snapshot {} bytes", rows[0], (rows[0] as u64 * row + snaps as u64 * m.snap_bytes()) as f64 / 1e9, chat.bytes as f64 / 1e9, m.snap_bytes());
        rows[0]
    };

    let (mut m, mut shelf) = start();
    let first_half = !note.exists();
    let (want, draft) = if first_half {
        let mut want = build(&mut m);
        // at once: the guesser reads what is right before, which a wrong table hits
        let draft = drafted(&mut m, want[depth - 1]);
        want.extend(read(&mut m, &full[a2.start..]));
        (want, draft)
    } else {
        let all: Vec<u32> = std::fs::read(&note).expect("the note").chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().expect("four bytes"))).collect();
        let (want, tree) = all.split_at(full.len());
        // a parent, a token and a probability for each guess
        (want.to_vec(), (tree.chunks_exact(3).map(|n| (if n[0] == ROOT as u32 { ROOT } else { n[0] as usize }, n[1])).collect(), tree.chunks_exact(3).map(|n| n[2]).collect()))
    };
    let mut compared = 0;
    let mut check = |what: &str, got: Vec<u32>, from: usize| {
        let same = got.iter().zip(&want[from..]).filter(|(a, b)| a == b).count();
        println!("{what}: from {from}, {same}/{} the same", got.len());
        assert!(same == got.len() && same > 0, "{what}");
        compared += got.len();
    };

    if first_half {
        build(&mut m);
        let first = m.folded;
        assert_eq!(keep(&mut m, &mut shelf), first);
        assert_eq!(m.text(), &full[..depth], "keeping leaves the present text");
        check("after keep", read(&mut m, &full[a2.clone()]), depth);
        assert_eq!(keep(&mut m, &mut shelf), m.folded - first, "old rows written twice");
        assert_eq!(want.len(), full.len());
        let tree = draft.0.iter().zip(&draft.1).flat_map(|(&(parent, token), &p)| [parent as u32, token, p]);
        let bytes: Vec<u8> = want.iter().copied().chain(tree).flat_map(u32::to_le_bytes).collect();
        std::fs::write(&note, bytes).expect("the note");
        return;
    }

    // another text is there first, with a wrong guess at its start so the
    // slots differ
    let other = |m: &mut Qwen4| {
        shorten(m, 0);
        guessed(m, &b);
        read(m, &b[2..]);
    };
    let same = |have: &[u32]| have.iter().zip(&full).take_while(|(a, b)| a == b).count();
    other(&mut m);
    let (i, n) = shelf.kept.best(same).expect("a kept chat");
    let recall = |m: &mut Qwen4, shelf: &Shelf, n: usize| {
        let t = std::time::Instant::now();
        m.recall(shelf, i, n).map(|()| t.elapsed().as_secs_f64())
    };
    let s = recall(&mut m, &shelf, n).expect("recall");
    let left = m.text().len();
    let row: u64 = shelf.kept.chats[i].head.slots[0].rows.iter().sum();
    let bytes = left as u64 * row + m.snaps.len() as u64 * m.snap_bytes();
    println!("recall: {left} tokens, {:.3} GB in {:.0} ms, {:.2} GB/s", bytes as f64 / 1e9, s * 1e3, bytes as f64 / 1e9 / s);
    assert!(left == shelf.kept.chats[i].head.left(n) && left >= depth - 64 && left <= a2.end && m.text() == &full[..left]);
    tables_hold_the_slots(&m);
    // the guesser drafts from rows read just now, so one at least is left to read
    if left < depth {
        check("recalled", read(&mut m, &full[left..depth]), left);
        assert!(drafted(&mut m, want[depth - 1]) == draft, "the draft differs");
        println!("draft: the same");
        check("recalled, A2", read(&mut m, &full[a2.clone()]), depth);
    } else {
        other(&mut m);
        recall(&mut m, &shelf, depth - 1).expect("recall");
        let left = m.text().len();
        tables_hold_the_slots(&m);
        check("recalled", read(&mut m, &full[left..depth]), left);
        assert!(drafted(&mut m, want[depth - 1]) == draft, "the draft differs");
        println!("draft: the same");
        check("recalled, A2", read(&mut m, &full[a2.clone()]), depth);
    }

    other(&mut m);
    recall(&mut m, &shelf, cut).expect("recall");
    let left = m.text().len();
    println!("recall up to {cut}: {left} left");
    assert!(left > 0 && left <= cut && left == shelf.kept.chats[i].head.left(cut) && m.text() == &full[..left]);
    tables_hold_the_slots(&m);
    check("recalled short", read(&mut m, &full[left..a2.end]), left);

    // a broken snapshot: an error, no text, and the model reads on
    let head = &shelf.kept.chats[i].head;
    let file = shelf.kept.chats[i].dir.join(format!("{}.snap", head.snaps.last().expect("a snapshot").file));
    let whole = std::fs::read(&file).expect("snapshot");
    std::fs::write(&file, &whole[..whole.len() - 1]).expect("cut");
    other(&mut m);
    let used = m.gpu.vram_used();
    // the first one also drops the snapshots of the text that was there
    recall(&mut m, &shelf, n).expect_err("a broken snapshot");
    let free = m.gpu.ram_free();
    // often, so that a leak stands out from what other programs do meanwhile
    for _ in 0..8 {
        let failed = recall(&mut m, &shelf, n).expect_err("a broken snapshot");
        assert!(failed.to_string().contains("another size"), "{failed}");
        assert!(m.text().is_empty() && m.snaps.is_empty() && m.gpu.vram_used() == used);
    }
    let lost = free.saturating_sub(m.gpu.ram_free());
    println!("eight times a snapshot one byte short: the driver has {lost} bytes of system memory less");
    assert!(lost < 4 * m.snap_bytes(), "snapshots of failed recalls stay in memory");
    let mut again = read(&mut m, &full[..cut]);
    again.extend(read(&mut m, &full[cut..depth - 4]));
    again.extend(guessed(&mut m, &full[depth - 4..]));
    check("after a failed recall", again, 0);
    std::fs::write(&file, &whole).expect("restored");
    other(&mut m);
    recall(&mut m, &shelf, n).expect("recall");
    let left = m.text().len();
    check("recalled once more", read(&mut m, &full[left..a2.end]), left);

    // what cannot be kept says so
    shorten(&mut m, 0);
    assert_eq!(m.keep(&mut shelf, &mut || false).expect("keep"), Saved::Unfit);
    let values = (0..16 * m.s.d).map(|i| (i * 37 % 101) as f32 / 500.0 - 0.1).collect();
    m.see(100, Arc::new(View { key: 1, rows: 4, cols: 4, vectors: values })).expect("a picture");
    read(&mut m, &full[..600]);
    assert_eq!(m.keep(&mut shelf, &mut || false).expect("keep"), Saved::Unfit);

    println!("compared {compared} answers");
    assert!(compared > 0);
}

/// A parked text, taken up again, has to say and draft what it said before.
/// Needs a model: MAGIC_QWEN4=<file> and `--ignored`; MAGIC_DEPTH as wanted.
#[test]
#[ignore]
fn a_parked_text_reads_the_same() {
    let path = std::path::PathBuf::from(std::env::var("MAGIC_QWEN4").expect("the model file in MAGIC_QWEN4"));
    let depth: usize = std::env::var("MAGIC_DEPTH").map_or(3000, |d| d.parse().expect("a length"));
    let idx = crate::loader::gguf::scan_gguf(&path).expect("a model file");
    let mut m = Qwen4::load(crate::model::Plan { path, idx, ctx: depth + 8000, drafter: None, held: wished(), eyes: (0, 0) }).expect("a model");
    // A is full[..depth], A2 the 300 after it, then 200 to go on with
    let (full, b, a2) = (words(depth + 500, 97), words(5000, 131), depth..depth + 300);
    let (cut, at) = (depth * 2 / 3, depth / 4);
    let values = (0..16 * m.s.d).map(|i| (i * 37 % 101) as f32 / 500.0 - 0.1).collect();
    let picture = Arc::new(View { key: 1, rows: 4, cols: 4, vectors: values });
    // A with its picture; the tree is right before the place it is parked at
    let build = |m: &mut Qwen4| {
        shorten(m, 0);
        m.see(at, picture.clone()).expect("a picture");
        let mut said = read(m, &full[..cut]);
        said.extend(read(m, &full[cut..depth - 4]));
        said.extend(guessed(m, &full[depth - 4..]));
        said.extend(read(m, &full[depth - 2..depth]));
        said
    };
    let mut want = build(&mut m);
    // at once: the guesser reads what is right before, which a wrong table hits
    let draft = drafted(&mut m, want[depth - 1]);
    want.extend(read(&mut m, &full[a2.start..]));

    let mut compared = 0;
    let mut check = |what: &str, got: Vec<u32>, from: usize| {
        let same = got.iter().zip(&want[from..]).filter(|(a, b)| a == b).count();
        println!("{what}: from {from}, {same}/{} the same", got.len());
        assert_eq!(same, got.len(), "{what}");
        compared += got.len();
    };
    build(&mut m);
    let t = std::time::Instant::now();
    m.park(None).expect("park");
    println!("park: {:.3} GB in {:.0} ms", m.parked[0].bytes() as f64 / 1e9, t.elapsed().as_secs_f64() * 1e3);
    assert_eq!(m.text(), &full[..depth], "parking leaves the present text");
    check("after park", read(&mut m, &full[a2.clone()]), depth);

    // another text takes the model, then the parked one comes back
    let back = |m: &mut Qwen4| {
        shorten(m, 0);
        guessed(m, &b);
        read(m, &b[2..]);
        let t = std::time::Instant::now();
        // the newest: an older copy of the same text may be there too
        m.resume(m.parked.len() - 1).expect("resume");
        println!("resume: {:.3} GB in {:.0} ms", m.parked.last().expect("a copy").bytes() as f64 / 1e9, t.elapsed().as_secs_f64() * 1e3);
        let left = m.text().len();
        assert!(left <= full.len() && m.text() == &full[..left]);
        tables_hold_the_slots(m);
        left
    };
    let left = back(&mut m);
    assert!(left <= depth && depth - left <= 64, "{left} tokens of {depth}");
    check("resumed", read(&mut m, &full[left..depth]), left);
    let again = drafted(&mut m, want[depth - 1]);
    println!("draft: {} guesses, {}", again.0.len(), if again == draft { "the same" } else { "differs" });
    assert!(again == draft, "the draft differs");
    check("resumed, A2", read(&mut m, &full[a2.clone()]), depth);

    back(&mut m);
    shorten(&mut m, cut);
    let left = m.text().len();
    assert!(left > 0 && left <= cut, "back at {left}, not at a snapshot");
    check("resumed and cut", read(&mut m, &full[left..a2.end]), left);

    // the shorter copy stays only if the longer text cannot go back to about
    // its end, which depends on where the snapshots of a long text are
    let old = m.parked[0].text.len();
    let copies = if m.left(None, old) + FEW >= old { 1 } else { 2 };
    m.park(None).expect("park");
    let parked = m.parked();
    println!("parked after the longer text: {}, expected {copies}", parked.len());
    assert_eq!(parked.len(), copies);
    let (newest, pictures) = parked.last().expect("a copy");
    let n = newest.len();
    assert!(n <= a2.end && a2.end - n <= 64 && *newest == &full[..n]);
    assert_eq!(*pictures, [(at, 1)]);

    // enough snapshots that old ones are used again
    for k in 0..10 {
        m.remember();
        read(&mut m, &words(600, 53 + k));
    }
    let left = back(&mut m);
    check("after many snapshots", read(&mut m, &full[left..]), left);
    back(&mut m);
    shorten(&mut m, cut);
    let left = m.text().len();
    assert!(left > 0 && left <= cut, "back at {left}, not at a snapshot");
    check("after many snapshots, cut", read(&mut m, &full[left..a2.end]), left);
    // what `left` says of a copy is what is there after taking it up
    let newest = m.parked.len() - 1;
    let end = m.parked[newest].text.len();
    for n in [end, end - 1, end / 2, 100] {
        shorten(&mut m, 0);
        read(&mut m, &b[..300]);
        let left = m.left(Some(newest), n);
        m.resume(newest).expect("resume");
        shorten(&mut m, n);
        println!("copy of {end} cut to {n}: {left} left");
        assert_eq!(m.text().len(), left, "cut to {n}");
    }
    println!("compared {compared} answers");
    assert!(compared > 0);
}

/// Many texts in turn with room for three: the newest stay and the rest is
/// given back.  Needs a model: MAGIC_QWEN4=<file> and `--ignored`.
#[test]
#[ignore]
fn parked_texts_stay_within_their_room() {
    const GB: u64 = 1 << 30;
    let path = std::path::PathBuf::from(std::env::var("MAGIC_QWEN4").expect("the model file in MAGIC_QWEN4"));
    let idx = crate::loader::gguf::scan_gguf(&path).expect("a model file");
    let mut m = Qwen4::load(crate::model::Plan { path, idx, ctx: 5000, drafter: None, held: wished(), eyes: (0, 0) }).expect("a model");
    let text = |k: usize| (0..3000).map(|i| 300 + ((i / 7 * (97 + k) + i % 7 * 1013) % 40_000) as u32).collect::<Vec<u32>>();
    let sm = Sampling::default();
    let read = |m: &mut Qwen4, k: usize| {
        m.truncate(0).expect("cut");
        m.feed(&text(k), sm).expect("read");
    };
    let (mut room, mut copy, mut early) = (0, 0, 0);
    let snap = m.snap_bytes();
    for k in 1..=30 {
        read(&mut m, k);
        let held: u64 = m.parked.iter().map(|p| held(p, snap)).sum();
        // half of what would be free without the list is the room
        let memory = if k == 1 { (u64::MAX / 2, 100 * GB) } else { (10 * GB + 2 * room - held, 100 * GB) };
        m.park_in(None, memory).expect("park");
        if k == 1 {
            copy = super::held(&m.parked[0], snap);
            // what a park asks for counts every snapshot there may be
            let need = copy + (SNAPS - m.parked[0].rest.snaps.len()) as u64 * snap;
            room = need + copy * 5 / 2;
        }
        let first = k.saturating_sub(2).max(1);
        let parked = m.parked();
        assert_eq!(parked.len(), k - first + 1, "after {k}");
        for (p, k) in parked.iter().zip(first..) {
            assert!(p.0.len() >= 3000 - 64 && p.0 == &text(k)[..p.0.len()], "text {k} is not there");
        }
        if k == 4 {
            early = mem::ram().0;
        }
    }
    let late = mem::ram().0;
    let gb = |b: u64| b as f64 / 1e9;
    println!("free after 4: {:.2} GB, after 30: {:.2} GB, a copy {:.3} GB, of which a snapshot {:.3} GB", gb(early), gb(late), gb(copy), gb(snap));
    assert!(early.saturating_sub(late) < 5 * copy, "memory is not given back");
    let more = text(32)[..200].to_vec();
    read(&mut m, 31);
    let want = m.feed(&more, sm).expect("read");
    read(&mut m, 31);
    let before: Vec<Vec<u32>> = m.parked().iter().map(|p| p.0.to_vec()).collect();
    m.park_in(None, (0, 100 * GB)).expect("park");
    assert!(m.parked().iter().map(|p| p.0).eq(before.iter().map(|p| &p[..])), "no room, yet the list changed");
    assert_eq!(m.feed(&more, sm).expect("read"), want);
    println!("30 switches and no room: ok");
}

/// Small float matrices of every width `sizes` lets through, not only the one
/// of the model at hand.
#[test]
fn loose_matrices_of_any_width_are_read_once() {
    use crate::weights::interleave_words;
    let gpu = Gpu::open().expect("a GPU");
    let e = steps::Extra::new(&gpu, DENSE, &sizes(256)).expect("pipelines");
    const ROWS: usize = 70;
    const T: usize = 5;
    let mut state = 7u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 13) as f32 % 2001.0 / 1000.0 - 1.0
    };
    for cols in [256usize, 1536, 2048, 2304, 2560, 4096] {
        for how in [Loose::F32, Loose::Bf16, Loose::Half] {
            let bf16 = matches!(how, Loose::Bf16);
            // bf16 keeps the upper half of an f32
            let w: Vec<f32> = (0..ROWS * cols).map(|_| next()).map(|v| if bf16 { f32::from_bits(v.to_bits() & 0xffff_0000) } else { v }).collect();
            let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()[if bf16 { 2 } else { 0 }..].to_vec()).collect();
            let mapped = |n: usize| gpu.buffer(n as u64 * 4, Place::VramMapped).expect("buffer");
            let packed = interleave_words(&bytes, bytes.len() / ROWS);
            let (m, x, y) = (mapped(packed.len() / 4), mapped(T.next_multiple_of(4) * cols), mapped(T.next_multiple_of(4) * ROWS));
            m.slice::<u8>()[..packed.len()].copy_from_slice(&packed);
            x.slice::<f32>().iter_mut().for_each(|v| *v = next());
            // the same rows as f16 in tiles of 16 rows by 16 columns
            let half = gpu.buffer((16 * cols * 2) as u64, Place::VramMapped).expect("buffer");
            if matches!(how, Loose::Half) {
                for (i, v) in x.slice::<f32>().iter_mut().enumerate() {
                    let ((t, c), h) = ((i / cols, i % cols), f32_to_f16(*v));
                    half.slice::<u16>()[(t / 16 * (cols / 16) + c / 16) * 256 + t % 16 * 16 + c % 16] = h;
                    *v = f16_to_f32(h);
                }
            }
            let x_in = if matches!(how, Loose::Half) { &half } else { &x };
            let c = gpu.cmd().expect("cmd");
            gpu.begin(&c).expect("begin");
            e.loose(&gpu, &c, how, [&m, x_in, &y], T, (ROWS, cols), ROWS);
            gpu.end(&c).expect("end");
            gpu.run(&c).expect("run");
            for (t, x) in x.slice::<f32>().chunks_exact(cols).take(T).enumerate() {
                for (r, w) in w.chunks_exact(cols).enumerate() {
                    let want: f32 = w.iter().zip(x).map(|(w, x)| w * x).sum();
                    let got = y.slice::<f32>()[t * ROWS + r];
                    assert!((want - got).abs() < 0.01, "{cols} columns, {how:?}, row {r} of {t}: {got} instead of {want}");
                }
            }
            [m, x, y, half].into_iter().for_each(|b| gpu.free(b));
        }
    }
}

/// Whatever a pass asks for, every address leads to the bytes of that expert,
/// and the ones brought in are those a plain list of the last used would miss.
#[test]
fn experts_used_last_are_held() {
    used_last(256, &[(8usize, 8usize), (8, 1), (63, 5), (64, 64), (65, 0), (65, 30), (200, 16), (255, 255), (255, 40)]);
    used_last(512, &[(70, 16), (256, 16), (320, 100), (511, 30)]);
}

/// Sizes of a model with that many experts per layer.
fn sizes(experts: usize) -> Sizes {
    Sizes { streams: S, d: 2560, nh: 24, nkv: 2, hd: 256, ffn: 640, nk: 16, nv: 48, low: 320, experts, used: 10, eps: 1e-6 }
}

fn used_last(count: usize, rooms: &[(usize, usize)]) {
    let gpu = Gpu::open().expect("a GPU");
    let e = steps::Extra::new(&gpu, DENSE, &sizes(count)).expect("pipelines");
    // sizes that end inside a piece, and a first matrix that does too
    const EACH: [usize; 2] = [40_000, 24_016];
    const PLAN: usize = 8 + EXPERTS + EXPERTS * MAX_ROWS + 3136;
    let mut state = 11u32;
    let mut next = |n: usize| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 13) as usize % n
    };
    let data = EACH.map(|n| (0..n * count / 4).map(|i| (i as u32 ^ n as u32).wrapping_mul(2_654_435_761)).collect::<Vec<u32>>());
    let (mut asked, mut missed, mut direct, mut full) = (0, 0, 0, 0);
    let mut written = 0;
    for &(slots, copies) in rooms {
        // the first ones on the GPU, the others not
        let mut up = Loader::new(&gpu).expect("loader");
        let bytes = |i: usize, e: std::ops::Range<usize>| data[i][e.start * EACH[i] / 4..e.end * EACH[i] / 4].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        let near = [0, 1].map(|i| up.put(&bytes(i, 0..slots)).expect("slots"));
        up.place = Place::Ram;
        let cells = [0, 1].map(|i| up.put(&[bytes(i, slots..count), bytes(i, 0..copies)].concat()).expect("cells"));
        up.done();
        let [near1, near2] = near;
        let held = Held::new(&gpu, count, Room { slots, copies }, (near1, near2)).expect("buffers");
        let plan = gpu.buffer((PLAN * 4 + EXPERTS * 16) as u64, Place::VramMapped).expect("buffer");
        // what a plain list would do: expert and time per slot
        let mut list: Vec<(usize, usize)> = (0..slots).map(|e| (e, 0)).collect();
        // which of them have a copy
        let mut copied: Vec<usize> = (0..copies).collect();
        for now in 1..=61 {
            // mostly experts near a place that wanders, sometimes nearly all of them, twice none
            let n = if now == 61 || now == 30 { 0 } else if now % 13 == 0 { 250 } else { 1 + next(40) };
            let mut need: Vec<usize> = (0..n).map(|_| if n == 250 { next(count) } else { (now * 3 + next(60)) % count }).collect();
            need.sort();
            need.dedup();
            let words = plan.slice::<u32>();
            words[2] = need.len() as u32;
            for (z, &x) in need.iter().enumerate() {
                words[8 + z] = x as u32;
            }
            let c = gpu.cmd().expect("cmd");
            gpu.begin(&c).expect("begin");
            e.bring(&gpu, &c, &plan, &held, [&cells[0], &cells[1]], EACH.map(|n| n as u32), || ());
            gpu.end(&c).expect("end");
            gpu.run(&c).expect("run");
            // the same by hand
            for &x in &need {
                if let Some(s) = list.iter_mut().find(|s| s.0 == x) {
                    s.1 = now;
                }
            }
            let (mut came, mut left, mut fresh) = (0, 0, Vec::new());
            for &x in &need {
                if list.iter().any(|s| s.0 == x) {
                    continue;
                }
                let Some(s) = (0..slots).filter(|&s| list[s].1 < now).min_by_key(|&s| (list[s].1, s)) else {
                    left += 1;
                    continue;
                };
                // one without a copy takes the copy of the one used last
                if !copied.contains(&list[s].0) {
                    let last = (0..slots).filter(|&s| copied.contains(&list[s].0)).max_by_key(|&s| (list[s].1, std::cmp::Reverse(s)));
                    let Some(last) = last else {
                        left += 1;
                        continue;
                    };
                    copied.retain(|&e| e != list[last].0);
                    written += 1;
                } else {
                    copied.retain(|&e| e != list[s].0);
                }
                (list[s], came) = ((x, now), came + 1);
                fresh.push(x);
            }
            // what came in left its own copy behind
            copied.append(&mut fresh);
            assert_eq!(copied.len(), copies);
            let book = held.book.slice::<u32>();
            assert_eq!(book[5..8], [need.len() as u32, came, left], "{slots} slots, pass {now}");
            book[5..8].fill(0);
            (asked, missed, direct, full) = (asked + need.len(), missed + came, direct + left, full + (left > 0) as usize);
            // every address leads to the right bytes; at the end every expert
            // is somewhere, and still whole
            let book = held.book.slice::<u32>();
            let looked: Vec<(usize, [(&Buf, u64); 2])> = if now == 61 {
                (0..count).map(|e| {
                    let at = book[8 + 3 * EXPERTS + e] as usize;
                    (e, std::array::from_fn(|i| if at < 0x10000 { ([&held.first, &held.second][i], (at * EACH[i]) as u64) } else { (&cells[i], ((at - 0x10000) * EACH[i]) as u64) }))
                }).chain((0..slots).filter(|s| book[8 + 2 * EXPERTS + s] > 0).map(|s| {
                    // and the copies
                    let cell = book[8 + 2 * EXPERTS + s] as usize - 1;
                    (book[8 + s] as usize, std::array::from_fn(|i| (&cells[i], (cell * EACH[i]) as u64)))
                })).collect()
            } else {
                need.iter().enumerate().map(|(z, &e)| (e, std::array::from_fn(|i| {
                    let at = plan.slice::<u64>()[PLAN / 2 + i * EXPERTS + z];
                    let room = [[&held.first, &cells[0]], [&held.second, &cells[1]]][i].into_iter().find(|b| (b.addr..b.addr + b.size).contains(&at)).expect("an address of ours");
                    (room, at - room.addr)
                }))).collect()
            };
            let look = gpu.buffer((looked.len() * (EACH[0] + EACH[1])) as u64, Place::Readback).expect("buffer");
            gpu.begin(&c).expect("begin");
            if now == 61 {
                assert_eq!(looked.len(), count + copies);
            }
            let mut want = Vec::new();
            for (e, places) in looked {
                for (i, (from, at)) in places.into_iter().enumerate() {
                    gpu.copy(&c, from, at, &look, want.len() as u64 * 4, EACH[i] as u64);
                    want.extend_from_slice(&data[i][e * EACH[i] / 4..][..EACH[i] / 4]);
                }
            }
            gpu.end(&c).expect("end");
            gpu.run(&c).expect("run");
            assert!(look.slice::<u32>()[..want.len()] == want[..], "{slots} slots, pass {now}: wrong bytes");
            gpu.free(look);
        }
        cells.into_iter().for_each(|b| gpu.free(b));
        [held.book, held.first, held.second, plan].into_iter().for_each(|b| gpu.free(b));
    }
    println!("{asked} experts asked for, {missed} brought in, {written} of them for one that had to be written back, {direct} read in place in {full} passes");
    assert!(missed > 500 && written > 100 && asked > (missed + direct) as usize && full > 2);
}

/// The feed-forward of a layer against plain arithmetic: which experts a row
/// gets, their shares, and matrices narrower than whole blocks of 256.
#[test]
fn experts_of_other_sizes_match_plain_arithmetic() {
    use crate::gpu::Tape;
    use crate::weights::{Kind, Raw, interleave_words};
    let gpu = Gpu::open().expect("a GPU");
    if !Loader::new(&gpu).expect("loader").wide {
        assert!(!gpu.matrix_cores, "this GPU has matrix cores, but spreads matrices in an unknown way");
        return;
    }
    let mut state = 23u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state >> 13
    };
    for (count, used, ffn, kind) in [(512usize, 10usize, 640usize, Kind::Q2), (256, 8, 512, Kind::Q4K), (128, 3, 64, Kind::F16)] {
        let d = 512;
        let s = Sizes { d, nh: 2, nkv: 2, ffn, nk: 2, nv: 2, experts: count, used, ..sizes(count) };
        let (e, w) = (steps::Extra::new(&gpu, DENSE, &s).expect("pipelines"), steps::Work::new(&gpu, DENSE, &s).expect("buffers"));
        let mut raw = |rows: usize, cols: usize| Raw::noise(kind, rows, cols, &mut next);
        let (first, second) = (raw(count * 2 * ffn, d), raw(count * d, ffn.next_multiple_of(64)));
        let (shared1, shared2) = (raw(2 * ffn, d), raw(d, ffn.next_multiple_of(64)));
        let router: Vec<f32> = (0..(count + 1) * d).map(|_| (next() % 2001) as f32 / 2000.0 - 0.5).collect();
        let x: Vec<f32> = (0..WIDE_ROWS * d).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();
        // what the shaders get is f16
        let x: Vec<f32> = x.into_iter().map(|v| f16_to_f32(f32_to_f16(v))).collect();
        let grid = |m: &Raw| -> Vec<Vec<f32>> { (0..m.rows).into_par_iter().map(|r| { let mut v = vec![0f32; m.cols]; assert!(m.read(r, &mut v)); v }).collect() };
        let (f1, f2, s1, s2) = (grid(&first), grid(&second), grid(&shared1), grid(&shared2));
        let (second, shared2) = (second.filled(), shared2.filled());
        let mut up = Loader::new(&gpu).expect("loader");
        let layer = Experts {
            router: up.put(&interleave_words(&router.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(), d * 4)).expect("router"),
            first: up.cores(kind, count, 2 * ffn, d, |r| first.row(r)).expect("first"),
            second: up.cores(kind, count, d, second.cols, |r| second.row(r)).expect("second"),
            held: None,
            shared_first: up.tall(2 * ffn, d, |r| (kind, shared1.row(r))).expect("shared"),
            shared_second: up.cores(kind, 1, d, shared2.cols, |r| shared2.row(r)).expect("shared"),
        };
        up.done();
        let mut p = Pipes::new(&gpu, 64, false).expect("pipelines");
        p.need_tall(&gpu, &layer.shared_first, crate::gpu::WRITE).expect("pipeline");
        p.need(&gpu, &layer.shared_second, crate::gpu::WRITE).expect("pipeline");
        p.need(&gpu, &layer.first, crate::gpu::FIRST).expect("pipeline");
        p.need(&gpu, &layer.second, crate::gpu::SECOND).expect("pipeline");
        p.need(&gpu, &layer.first, crate::gpu::FIRST_OF_CROWD).expect("pipeline");
        p.need(&gpu, &layer.second, crate::gpu::SECOND_OF_CROWD).expect("pipeline");
        // what each row got in the narrow pass
        let mut narrow: Vec<u32> = Vec::new();
        p.need_quant(&gpu, crate::gpu::Acts::Silu, ffn, true).expect("pipeline");
        let run = |x: &[f32]| -> Vec<f32> {
            let t = x.len() / d;
            // whole passes: some shaders take several rows at once
            let (mixed, half, out) = (gpu.buffer((WIDE_ROWS * d * 4) as u64, Place::VramMapped).expect("buffer"), gpu.buffer((WIDE_ROWS * d * 2) as u64, Place::VramMapped).expect("buffer"), gpu.buffer((t * d * 4) as u64, Place::Readback).expect("buffer"));
            mixed.slice::<f32>()[..t * d].copy_from_slice(x);
            for (i, v) in x.iter().enumerate() {
                let (r, c) = (i / d, i % d);
                half.slice::<u16>()[(r / 16 * (d / 16) + c / 16) * 256 + r % 16 * 16 + c % 16] = f32_to_f16(*v);
            }
            let c = gpu.cmd().expect("cmd");
            let mut r = Tape { g: &gpu, c: &c, p: &p, rope: 0, ps: 0, t: t as u32, eps: 1e-6, stamps: None };
            r.begin().expect("begin");
            let result = steps::experts(&e, &w, &s, &mut r, &layer, (&mixed, &half));
            gpu.copy(&c, result, 0, &out, 0, (t * d * 4) as u64);
            gpu.end(&c).expect("end");
            gpu.run(&c).expect("run");
            let got = out.slice::<f32>()[..t * d].to_vec();
            [mixed, half, out].into_iter().for_each(|b| gpu.free(b));
            got
        };
        // the numbers of one row got out of hand: that is nobody else's trouble
        for t in [17, MAX_ROWS, MAX_ROWS + 1, 200] {
            let (bad, whole) = (t / 2, run(&x[..t * d]));
            let mut ill = x[..t * d].to_vec();
            ill[bad * d..][..d].fill(f32::NAN);
            let other: Vec<usize> = run(&ill).chunks_exact(d).zip(whole.chunks_exact(d)).enumerate().filter(|(_, (a, b))| a.iter().zip(*b).any(|(a, b)| a.to_bits() != b.to_bits())).map(|r| r.0).collect();
            assert_eq!(other, [bad], "{count} experts, {kind:?}, {t} rows: these changed");
        }
        for t in [1usize, 17, MAX_ROWS, MAX_ROWS + 1, 200, WIDE_ROWS] {
            let got = run(&x[..t * d]);
            // a row gets the same bits, whichever way the pass goes
            let bits: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
            if t <= MAX_ROWS {
                narrow = bits;
            } else {
                assert!(bits[..narrow.len()] == narrow[..], "{count} experts, {kind:?}: the first rows change with {t} rows");
            }
            let (off, size) = (0..t).into_par_iter().map(|t| {
                let x = &x[t * d..][..d];
                let dot = |w: &[f32], x: &[f32]| w.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>();
                let net = |a: &[Vec<f32>], b: &[Vec<f32>]| -> Vec<f64> {
                    let mid: Vec<f32> = (0..ffn).map(|i| { let g = dot(&a[i], x); (g / (1.0 + (-g).exp()) * dot(&a[ffn + i], x)) as f32 }).collect();
                    b.iter().map(|w| dot(w, &mid)).collect()
                };
                let score: Vec<f64> = router.chunks_exact(d).map(|w| dot(w, x)).collect();
                let mut order: Vec<usize> = (0..count).collect();
                order.sort_by(|&a, &b| score[b].total_cmp(&score[a]));
                let all: f64 = order[..used].iter().map(|&e| (score[e] - score[order[0]]).exp()).sum();
                let gate = 1.0 / (1.0 + (-score[count]).exp());
                let mut want: Vec<f64> = net(&s1, &s2).into_iter().map(|v| v * gate).collect();
                for &e in &order[..used] {
                    let share = (score[e] - score[order[0]]).exp() / all;
                    want.iter_mut().zip(net(&f1[e * 2 * ffn..][..2 * ffn], &f2[e * d..][..d])).for_each(|(w, v)| *w += share * v);
                }
                want.iter().zip(&got[t * d..]).fold((0f64, 0f64), |(o, s), (w, g)| (o + (w - *g as f64).powi(2), s + w * w))
            }).reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
            let off = (off / size).sqrt();
            println!("{count} experts, {used} used, {ffn} wide, {kind:?}, {t} rows: off by {off:.2e}");
            assert!(off < 3e-3, "{count} experts, {kind:?}, {t} rows: off by {off}");
        }
    }
}

/// Every row of a tree gets to the last bit what it would get alone after the
/// rows before it: accepted guesses are taken in again as a chain.
#[test]
fn a_delta_net_reads_a_tree_like_its_paths() {
    let gpu = Gpu::open().expect("a GPU");
    let pipe = steps::delta(&gpu).expect("pipeline");
    const NK: usize = 2;
    const NV: usize = 4;
    let floats = |n: usize| gpu.buffer(n as u64 * 4, Place::VramMapped).expect("buffer");
    let width = (NK + NV) * HEAD + 2 * NV;
    let (state, q, kv) = (floats(NV * HEAD * HEAD), floats(MAX_ROWS * NK * HEAD), floats(MAX_ROWS * width));
    let (out, past) = (floats(MAX_ROWS * NV * HEAD), floats(PAST_WORDS));
    let left = floats(PLACES * NV * HEAD * HEAD);
    let mut rng = 11u32;
    let mut next = || {
        rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (rng >> 13) as f32 % 2001.0 / 1000.0 - 1.0
    };
    state.slice::<f32>().iter_mut().for_each(|v| *v = next());
    kv.slice::<f32>().iter_mut().for_each(|v| *v = next() * 0.1);
    for slot in kv.slice::<f32>().chunks_exact_mut(width) {
        slot[width - 2 * NV..].iter_mut().for_each(|v| *v += 0.9);
    }
    let asks: Vec<f32> = (0..MAX_ROWS * NK * HEAD).map(|_| next()).collect();
    // what the last of `rows` gets if they hang together like `parents`, or all of them
    let run = |rows: &[usize], parents: &[usize]| {
        for (to, &r) in q.slice::<f32>().chunks_exact_mut(NK * HEAD).zip(rows) {
            to.copy_from_slice(&asks[r * NK * HEAD..][..NK * HEAD]);
        }
        let ps = past.slice::<u32>();
        ps.fill(0);
        ps[OWN..][..rows.len()].iter_mut().zip(rows).for_each(|(to, &r)| *to = r as u32);
        visits(ps, parents);
        let c = gpu.cmd().expect("cmd");
        gpu.begin(&c).expect("begin");
        gpu.dispatch(&c, pipe, [state.addr, q.addr, kv.addr, out.addr, past.addr, left.addr], [NK as u32, NV as u32, rows.len() as u32], [NV as u32, HEAD as u32 / steps::ROWS_EACH, 1]);
        gpu.end(&c).expect("end");
        gpu.run(&c).expect("run");
        out.slice::<u32>()[..rows.len() * NV * HEAD].to_vec()
    };
    let halves = (0..MAX_ROWS).map(|i| if i == 0 { ROOT } else { (i - 1) / 2 }).collect::<Vec<_>>();
    let mixed = (0..29).map(|i| if i % 7 == 0 { ROOT } else { i - 1 - i % 3 % i }).collect();
    for parents in [halves, mixed, vec![ROOT; 5]] {
        let all: Vec<usize> = (0..parents.len()).collect();
        let tree = run(&all, &parents);
        for r in all {
            let mut path = vec![r];
            while parents[path[path.len() - 1]] != ROOT {
                path.push(parents[path[path.len() - 1]]);
            }
            path.reverse();
            let alone = run(&path, &chain(path.len()));
            assert_eq!(tree[r * NV * HEAD..][..NV * HEAD], alone[(path.len() - 1) * NV * HEAD..], "row {r} of {}", parents.len());
        }
    }
}

/// A chain against the same sums one token at a time in f64, with sizes that no
/// place in the kernel could swap by accident.
#[test]
fn a_delta_net_matches_plain_arithmetic() {
    let gpu = Gpu::open().expect("a GPU");
    let pipe = steps::delta(&gpu).expect("pipeline");
    const NK: usize = 2;
    const NV: usize = 6;
    let floats = |n: usize| gpu.buffer(n as u64 * 4, Place::VramMapped).expect("buffer");
    let width = (NK + NV) * HEAD + 2 * NV;
    let (state, q, kv) = (floats(NV * HEAD * HEAD), floats(MAX_ROWS * NK * HEAD), floats(MAX_ROWS * width));
    let (out, past) = (floats(MAX_ROWS * NV * HEAD), floats(PAST_WORDS));
    let mut rng = 5u32;
    let mut next = || {
        rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (rng >> 13) as f32 % 2001.0 / 1000.0 - 1.0
    };
    for b in [&state, &q, &kv] {
        b.slice::<f32>().iter_mut().for_each(|v| *v = next());
    }
    // keys of about length 1, as the model norms them, and rates between 0 and 1
    for slot in kv.slice::<f32>().chunks_exact_mut(width) {
        slot[..NK * HEAD].iter_mut().for_each(|v| *v *= 0.15);
        slot[width - 2 * NV..].iter_mut().for_each(|v| *v = v.abs());
    }
    let mut want_state: Vec<f64> = state.slice::<f32>().iter().map(|&v| v as f64).collect();
    // two rows of an earlier pass come first, then a chain that stays
    let (kept, rows) = ([60usize, 61], 40usize);
    let ps = past.slice::<u32>();
    ps.fill(0);
    (ps[0], ps[1]) = (kept.len() as u32, 1);
    ps[4..6].copy_from_slice(&kept.map(|s| s as u32));
    ps[OWN..][..rows].iter_mut().enumerate().for_each(|(i, to)| *to = i as u32);
    visits(ps, &chain(rows));
    let c = gpu.cmd().expect("cmd");
    gpu.begin(&c).expect("begin");
    gpu.dispatch(&c, pipe, [state.addr, q.addr, kv.addr, out.addr, past.addr, 0], [NK as u32, NV as u32, rows as u32], [NV as u32, HEAD as u32 / steps::ROWS_EACH, 1]);
    gpu.end(&c).expect("end");
    gpu.run(&c).expect("run");
    let (kv, q) = (kv.slice::<f32>(), q.slice::<f32>());
    let mut off = 0f64;
    let mut seen = 0;
    for (slot, row) in kept.map(|s| (s, None)).into_iter().chain((0..rows).map(|r| (r, Some(r)))) {
        let slot = &kv[slot * width..][..width];
        for h in 0..NV {
            let k = &slot[h % NK * HEAD..][..HEAD];
            let (keep, beta) = (slot[width - 2 * NV + h] as f64, slot[width - NV + h] as f64);
            for i in 0..HEAD {
                let s = &mut want_state[(h * HEAD + i) * HEAD..][..HEAD];
                s.iter_mut().for_each(|v| *v *= keep);
                let d = (slot[(NK + h) * HEAD + i] as f64 - s.iter().zip(k).map(|(a, &b)| a * b as f64).sum::<f64>()) * beta;
                s.iter_mut().zip(k).for_each(|(a, &b)| *a += d * b as f64);
                if let Some(r) = row {
                    let ask = &q[(r * NK + h % NK) * HEAD..][..HEAD];
                    let want = s.iter().zip(ask).map(|(a, &b)| a * b as f64).sum::<f64>() / (HEAD as f64).sqrt();
                    off = off.max((want - out.slice::<f32>()[(r * NV + h) * HEAD + i] as f64).abs());
                    seen += 1;
                }
            }
        }
    }
    let left = state.slice::<f32>().iter().zip(&want_state).map(|(&a, b)| (a as f64 - b).abs()).fold(0.0, f64::max);
    println!("{seen} values, off by at most {off:.1e}, the state after them by {left:.1e}");
    assert!(seen == rows * NV * HEAD && off < 1e-5 && left < 1e-5);
}
