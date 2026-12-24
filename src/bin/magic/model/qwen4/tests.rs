//! The kernels of this model against plain arithmetic.

use rayon::prelude::*;

use super::*;
use crate::gpu::spv;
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
    for (mode, m, lanes) in [(0, 1, 64), (1, 1, 64), (2, ctx.div_ceil(BLOCK).div_ceil(1024) as u32, 1024)] {
        let places = [y.addr, norms.addr, rope.addr.wrapping_sub(base as u64 * 1024), keys.addr, q.addr, picks.addr, pass.addr()];
        gpu.dispatch(&c, gpu.pipeline(index, 64, &[mode, m, 0, lanes]).expect("pipeline"), places, [128, 1e-6f32.to_bits()], [3, 1, 1]);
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
    [tokens_buf, blocks_buf].into_iter().for_each(|b| gpu.free(b));
}

#[test]
fn old_snapshots_get_sparse_and_new_ones_stay_close() {
    let mut ats: Vec<usize> = Vec::new();
    for at in (8192..=200_000).step_by(8192) {
        if ats.len() == SNAPS {
            ats.push(at);
            let gone = dispensable(&ats);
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

/// Going back to a snapshot and reading again has to say what reading said the
/// first time.  Needs a model: MAGIC_QWEN4=<file> and `--ignored`.
#[test]
#[ignore]
fn a_text_cut_back_to_a_snapshot_reads_the_same() {
    let path = std::env::var("MAGIC_QWEN4").expect("the model file in MAGIC_QWEN4");
    let mut m = crate::model::load(path.as_ref(), 30_000, None, (0, 0)).expect("a model");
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

/// A parked text, taken up again, has to say and draft what it said before.
/// Needs a model: MAGIC_QWEN4=<file> and `--ignored`; MAGIC_DEPTH as wanted.
#[test]
#[ignore]
fn a_parked_text_reads_the_same() {
    let path = std::path::PathBuf::from(std::env::var("MAGIC_QWEN4").expect("the model file in MAGIC_QWEN4"));
    let depth: usize = std::env::var("MAGIC_DEPTH").map_or(3000, |d| d.parse().expect("a length"));
    let idx = crate::loader::gguf::scan_gguf(&path).expect("a model file");
    let mut m = Qwen4::load(crate::model::Plan { path, idx, ctx: depth + 8000, drafter: None, eyes: (0, 0) }).expect("a model");
    let text = |n: usize, k: usize| (0..n).map(|i| 300 + ((i / 7 * k + i % 7 * 1013) % 40_000) as u32).collect::<Vec<u32>>();
    // A is full[..depth], A2 the 300 after it, then 200 to go on with
    let (full, b, a2) = (text(depth + 500, 97), text(5000, 131), depth..depth + 300);
    let sm = Sampling::default();
    let (cut, at) = (depth * 2 / 3, depth / 4);
    let values = (0..16 * m.s.d).map(|i| (i * 37 % 101) as f32 / 500.0 - 0.1).collect();
    let picture = Arc::new(View { key: 1, rows: 4, cols: 4, vectors: values });
    let feed = |m: &mut Qwen4, t: &[u32]| m.feed(t, sm).expect("read");
    // every cut leaves what `left` said before it
    let shorten = |m: &mut Qwen4, n: usize| {
        let left = m.left(None, n);
        m.truncate(n).expect("cut");
        assert_eq!(m.text().len(), left, "cut to {n}");
    };
    // two tokens with a wrong guess between them: else every text has the
    // same slots, and wrong tables go unseen
    let guessed = |m: &mut Qwen4, t: &[u32]| {
        let rows = [t[0], 7, t[1]];
        let next = m.forward(&rows, &[ROOT, ROOT, 0], sm).expect("a tree");
        m.commit(&rows, &[0, 2]);
        [next[0], next[2]]
    };
    // A with its picture; the tree is right before the place it is parked at
    let build = |m: &mut Qwen4| {
        shorten(m, 0);
        m.see(at, picture.clone()).expect("a picture");
        let mut said = feed(m, &full[..cut]);
        said.extend(feed(m, &full[cut..depth - 4]));
        said.extend(guessed(m, &full[depth - 4..]));
        said.extend(feed(m, &full[depth - 2..depth]));
        said
    };
    let draft = |m: &mut Qwen4, pending: u32| {
        let Some(Draft::Tree(t)) = m.draft(pending, sm).expect("draft") else { panic!("no draft") };
        assert!(t.len() > 0, "an empty draft");
        (t.nodes, t.p.iter().map(|p| p.to_bits()).collect::<Vec<_>>())
    };
    let mut want = build(&mut m);
    // at once: the guesser reads what is right before, which a wrong table hits
    let drafted = draft(&mut m, want[depth - 1]);
    want.extend(feed(&mut m, &full[a2.start..]));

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
    check("after park", feed(&mut m, &full[a2.clone()]), depth);

    // another text takes the model, then the parked one comes back
    let back = |m: &mut Qwen4| {
        shorten(m, 0);
        guessed(m, &b);
        feed(m, &b[2..]);
        let t = std::time::Instant::now();
        m.resume(0).expect("resume");
        println!("resume: {:.3} GB in {:.0} ms", m.parked[0].bytes() as f64 / 1e9, t.elapsed().as_secs_f64() * 1e3);
        let left = m.text().len();
        assert!(left <= full.len() && m.text() == &full[..left]);
        // looked at directly: one wrong entry of the guesser's table changes
        // no bit of a draft
        let slots: Vec<u32> = (0..left).map(|i| m.slots.at(i)).collect();
        assert!(m.pass.kept(left) == slots, "the table of the model");
        assert!(m.guesser.as_ref().is_none_or(|g| g.pass.kept(left) == slots), "the table of the guesser");
        left
    };
    let left = back(&mut m);
    assert!(left <= depth && depth - left <= 64, "{left} tokens of {depth}");
    check("resumed", feed(&mut m, &full[left..depth]), left);
    let again = draft(&mut m, want[depth - 1]);
    println!("draft: {} guesses, {}", again.0.len(), if again == drafted { "the same" } else { "differs" });
    assert!(again == drafted, "the draft differs");
    check("resumed, A2", feed(&mut m, &full[a2.clone()]), depth);

    back(&mut m);
    shorten(&mut m, cut);
    let left = m.text().len();
    assert!(left > 0 && left <= cut, "back at {left}, not at a snapshot");
    check("resumed and cut", feed(&mut m, &full[left..a2.end]), left);

    m.park(None).expect("park");
    let parked = m.parked();
    println!("parked after the longer text: {}", parked.len());
    assert_eq!(parked.len(), 1);
    let n = parked[0].0.len();
    assert!(n <= a2.end && a2.end - n <= 64 && parked[0].0 == &full[..n]);
    assert_eq!(parked[0].1, [(at, 1)]);

    // enough snapshots that old ones are used again
    for k in 0..10 {
        m.remember();
        feed(&mut m, &text(600, 53 + k));
    }
    let left = back(&mut m);
    check("after many snapshots", feed(&mut m, &full[left..]), left);
    back(&mut m);
    shorten(&mut m, cut);
    let left = m.text().len();
    assert!(left > 0 && left <= cut, "back at {left}, not at a snapshot");
    check("after many snapshots, cut", feed(&mut m, &full[left..a2.end]), left);
    // what `left` says of a copy is what is there after taking it up
    let end = m.parked()[0].0.len();
    for n in [end, end - 1, end / 2, 100] {
        shorten(&mut m, 0);
        feed(&mut m, &b[..300]);
        let left = m.left(Some(0), n);
        m.resume(0).expect("resume");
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
    let mut m = Qwen4::load(crate::model::Plan { path, idx, ctx: 5000, drafter: None, eyes: (0, 0) }).expect("a model");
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
    let e = steps::Extra::new(&gpu, DENSE, false).expect("pipelines");
    const ROWS: usize = 70;
    const T: usize = 5;
    let mut state = 7u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 13) as f32 % 2001.0 / 1000.0 - 1.0
    };
    for cols in [256usize, 1536, 2048, 2304, 2560, 4096] {
        for bf16 in [false, true] {
            // bf16 keeps the upper half of an f32
            let w: Vec<f32> = (0..ROWS * cols).map(|_| next()).map(|v| if bf16 { f32::from_bits(v.to_bits() & 0xffff_0000) } else { v }).collect();
            let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()[if bf16 { 2 } else { 0 }..].to_vec()).collect();
            let mapped = |n: usize| gpu.buffer(n as u64 * 4, Place::VramMapped).expect("buffer");
            let packed = interleave_words(&bytes, bytes.len() / ROWS);
            let (m, x, y) = (mapped(packed.len() / 4), mapped(T.next_multiple_of(4) * cols), mapped(T.next_multiple_of(4) * ROWS));
            m.slice::<u8>()[..packed.len()].copy_from_slice(&packed);
            x.slice::<f32>().iter_mut().for_each(|v| *v = next());
            let c = gpu.cmd().expect("cmd");
            gpu.begin(&c).expect("begin");
            e.loose(&gpu, &c, bf16, [&m, &x, &y], T, (ROWS, cols), ROWS);
            gpu.end(&c).expect("end");
            gpu.run(&c).expect("run");
            for (t, x) in x.slice::<f32>().chunks_exact(cols).take(T).enumerate() {
                for (r, w) in w.chunks_exact(cols).enumerate() {
                    let want: f32 = w.iter().zip(x).map(|(w, x)| w * x).sum();
                    let got = y.slice::<f32>()[t * ROWS + r];
                    assert!((want - got).abs() < 0.01, "{cols} columns, bf16 {bf16}, row {r} of {t}: {got} instead of {want}");
                }
            }
            [m, x, y].into_iter().for_each(|b| gpu.free(b));
        }
    }
}
