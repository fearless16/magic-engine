//! Tests of the shared kernels against plain arithmetic on the CPU.

use super::pass::Pass;
use super::pipes::{Acts, FIRST, Pipes, SECOND, STRETCH, WRITE};
use super::tape::{Far, Heads, Input, Quant, Tape, Turn};
use super::vk::{Buf, Gpu, Place};
use super::Loader;
use crate::rows::{Sampling, chain};
use crate::weights::{Kind, Raw, f16_to_f32, f32_to_f16, interleave_wide, wide_bytes};

/// Values per head attn_cm.comp is written for.
const HD: usize = 128;

/// `n` rows that follow each other, each in the slot `slot` gives it.
fn row_chain(n: usize, slot: impl Fn(usize) -> usize) -> Vec<(usize, u32)> {
    chain(n).into_iter().enumerate().map(|(i, p)| (p, slot(i) as u32)).collect()
}

/// Draws from the likeliest tokens only, against the same rule on the CPU.
#[test]
fn limited_draws_follow_the_rule() {
    let gpu = Gpu::open().expect("a GPU");
    let p = Pipes::new(&gpu, 64, false).expect("pipelines");
    const N: usize = 5000;
    const T: usize = 7;
    let (stride, seed) = (N.next_multiple_of(64), 99u32);
    let b = |n: usize| gpu.buffer(n as u64 * 4, Place::VramMapped).expect("buffer");
    let (logits, out, pass) = (b(T * stride), b(T), Pass::new(&gpu, 64).expect("buffer"));
    let mut state = 5u32;
    // few different values, so there are many ties
    logits.slice::<f32>().iter_mut().for_each(|v| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *v = (state >> 13) as f32 % 97.0 / 6.0;
    });
    let hash = |a: u32, b: u32, c: u32| {
        let mut h = a.wrapping_mul(0x9E37_79B1) ^ b.wrapping_mul(0x85EB_CA77) ^ c.wrapping_mul(0xC2B2_AE3D);
        h = (h ^ h >> 15).wrapping_mul(0x2C1B_3C6D);
        h = (h ^ h >> 12).wrapping_mul(0x297A_2D39);
        h ^ h >> 15
    };
    let mut seen = std::collections::HashSet::new();
    // 0.33, not 0.3: 0.3 of 20 equal values is an exact tie at 6, where f32 and f64 round apart.
    for (top_k, top_p, min_p) in [(1, 0.0, 0.0), (20, 0.95, 0.0), (20, 0.33, 0.0), (64, 0.0, 0.0), (0, 0.01, 0.0), (0, 0.0, 0.6), (40, 0.9, 0.9)] {
        let sm = Sampling { temperature: 0.8, seed, top_k, top_p, min_p };
        assert!(sm.limited());
        pass.write(3, sm, (1.0, 0.0), &row_chain(T, |i| i));
        let c = gpu.cmd().expect("cmd");
        gpu.begin(&c).expect("begin");
        gpu.dispatch(&c, p.choose, [logits.addr, pass.addr(), out.addr], [N as u32, stride as u32], [T as u32, 1, 1]);
        gpu.end(&c).expect("end");
        gpu.run(&c).expect("run");
        for t in 0..T {
            let l = &logits.slice::<f32>()[t * stride..][..N];
            let mut order: Vec<usize> = (0..N).collect();
            order.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
            let best = l[order[0]];
            let chance = |i: usize| ((l[i] - best) as f64).exp();
            let all: f64 = if top_k == 0 { (0..N).map(chance).sum() } else { order[..top_k as usize].iter().map(|&i| chance(i)).sum() };
            order.truncate(if top_k == 0 { 64 } else { top_k as usize });
            let mut mass = 0.0;
            let mut kept = Vec::new();
            for &i in &order {
                if !kept.is_empty() && (chance(i) < min_p as f64 || top_p > 0.0 && mass >= top_p as f64 * all) {
                    break;
                }
                mass += chance(i);
                kept.push(i);
            }
            let noisy = |i: usize| {
                let u = ((hash(seed, 3 + t as u32, i as u32) >> 9) as f64 + 0.5) / 8_388_608.0;
                l[i] as f64 / 0.8 - (-u.ln()).ln()
            };
            let want = kept.iter().copied().max_by(|&a, &b| noisy(a).total_cmp(&noisy(b))).expect("one");
            assert_eq!(out.slice::<u32>()[t] as usize, want, "row {t} of {top_k} {top_p} {min_p}");
            seen.insert(kept.len());
        }
    }
    assert!(seen.len() > 3, "the limits did something: {seen:?}");
}

/// Every matmul and quantize step against plain float arithmetic.
#[test]
fn kernels_match_plain_arithmetic() {
    let gpu = Gpu::open().expect("a GPU");
    let mut up = Loader::new(&gpu).expect("loader");
    let mut seed = 1u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        seed >> 13
    };
    const N: usize = 6656;
    let mut p = Pipes::new(&gpu, 64, false).expect("pipelines");
    let b = |n: usize| gpu.buffer(n as u64 * 4, Place::VramMapped).expect("buffer");
    let rows = 8;
    let (x, y, ints, scales) = (b(rows * 2 * N), b(rows * 2 * N), b(rows * 2 * N), b(rows * 2 * N));
    let to = Input { half: 0, ints: ints.addr, scales: scales.addr };
    let (gain, post) = (b(N), b(N));
    for t in [&x, &y, &gain, &post] {
        t.slice::<f32>().iter_mut().for_each(|v| *v = (next() % 2001) as f32 / 1000.0 - 1.0);
    }
    let (x0, y0) = (x.slice::<f32>().to_vec(), y.slice::<f32>().to_vec());
    let (g0, p0) = (gain.slice::<f32>().to_vec(), post.slice::<f32>().to_vec());
    let rms = |v: &[f32]| (v.iter().map(|v| v * v).sum::<f32>() / v.len() as f32).sqrt();
    let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
    let input = |how: Acts, t: usize| -> Vec<f32> {
        let (x, up, y) = (&x0[t * 2 * N..][..N], &x0[t * 2 * N + N..][..N], &y0[t * 2 * N..][..N]);
        let normed = |v: Vec<f32>| -> Vec<f32> {
            let r = rms(&v);
            v.iter().zip(&g0).map(|(v, g)| v / r * g).collect()
        };
        match how {
            Acts::Plain => x.to_vec(),
            Acts::Normed => normed(x.to_vec()),
            Acts::Silu => x.iter().zip(up).map(|(x, u)| x * sig(*x) * u).collect(),
            Acts::Gated => x.iter().zip(y).map(|(x, y)| x * sig(*y)).collect(),
            Acts::Joined => {
                let r = rms(y);
                normed(x.iter().zip(y).zip(&p0).map(|((x, y), p)| x + y / r * p).collect())
            }
            Acts::Added => normed(x.iter().zip(y).map(|(x, y)| x + y).collect()),
        }
    };
    for kind in [Kind::Q8, Kind::Q4K] {
        let raw = Raw::noise(kind, 200, N, &mut next);
        let mut weights = vec![0f32; 200 * N];
        for (r, o) in weights.chunks_exact_mut(N).enumerate() {
            assert!(raw.read(r, o));
        }
        for waves in [0, 2, 3] {
            let mut m = up.mat(std::slice::from_ref(&raw)).expect("matrix");
            m.waves = waves;
            p.need(&gpu, &m, WRITE).expect("pipeline");
            for (how, t) in [(Acts::Plain, 1), (Acts::Plain, 8), (Acts::Normed, 3), (Acts::Silu, 8), (Acts::Gated, 2), (Acts::Joined, 8), (Acts::Added, 8)] {
                p.need_quant(&gpu, how, N, false).expect("pipeline");
                x.slice::<f32>().copy_from_slice(&x0);
                let c = gpu.cmd().expect("commands");
                let mut r = Tape { g: &gpu, c: &c, p: &p, rope: 0, ps: 0, t: t as u32, eps: 1e-6, stamps: None };
                r.begin().expect("begin");
                r.input(&m, how, Quant { x: x.addr, n: N, stride: 2 * N, gain: gain.addr, y: y.addr, stride2: 2 * N, post: post.addr }, to);
                r.mark("");
                let out = b(rows * 200);
                r.mul(WRITE, &m, to, out.addr, 200);
                gpu.end(&c).expect("end");
                gpu.run(&c).expect("run");
                for i in 0..t {
                    let v = input(how, i);
                    let got = &out.slice::<f32>()[i * 200..][..200];
                    let want: Vec<f32> = weights.chunks_exact(N).map(|w| w.iter().zip(&v).map(|(w, v)| w * v).sum()).collect();
                    let off = rms(&got.iter().zip(&want).map(|(a, b)| a - b).collect::<Vec<_>>()) / rms(&want);
                    assert!(off < 0.02, "{kind:?} waves {waves} {how:?} row {i} of {t}: off by {off}");
                }
                gpu.free(out);
            }
        }
    }
}

/// `Acts::Added`: x holds x + y afterwards, and the sum goes out normed.
#[test]
fn a_result_is_added_and_normed() {
    const N: usize = 5120;
    const ROWS: usize = 64;
    let gpu = Gpu::open().expect("a GPU");
    let mut p = Pipes::new(&gpu, 64, false).expect("pipelines");
    let mut next = noise();
    let mut random = move || (next() % 2001) as f32 / 1000.0 - 1.0;
    let b = |n: usize| gpu.buffer(n as u64 * 4, Place::VramMapped).expect("buffer");
    let (x, y, gain) = (b(ROWS * N), b(ROWS * 2 * N), b(N));
    let (half, ints, scales) = (b(ROWS * N / 2), b(ROWS * N / 4), b(ROWS * N / 16));
    let to = Input { half: half.addr, ints: ints.addr, scales: scales.addr };
    let x0: Vec<f32> = (0..ROWS * N).map(|_| random()).collect();
    // row r of y is 1 + r times as large as row 0, so norming y by mistake is far off
    let y0: Vec<f32> = (0..ROWS * 2 * N).map(|i| random() / 64.0 * (1 + i / (2 * N)) as f32).collect();
    let g0: Vec<f32> = (0..N).map(|_| random()).collect();
    y.slice::<f32>().copy_from_slice(&y0);
    gain.slice::<f32>().copy_from_slice(&g0);
    let mut compared = 0;
    for is_half in [true, false] {
        p.need_quant(&gpu, Acts::Added, N, is_half).expect("pipeline");
        for t in [1, 16, 17, 64] {
            x.slice::<f32>().copy_from_slice(&x0);
            let c = gpu.cmd().expect("commands");
            let r = Tape { g: &gpu, c: &c, p: &p, rope: 0, ps: 0, t: t as u32, eps: 1e-6, stamps: None };
            r.begin().expect("begin");
            r.quant(Acts::Added, is_half, Quant { x: x.addr, n: N, stride: N, gain: gain.addr, y: y.addr, stride2: 2 * N, post: 0 }, to, N);
            gpu.end(&c).expect("end");
            gpu.run(&c).expect("run");
            let after = x.slice::<f32>().to_vec();
            let (words, q, s) = (half.slice::<u32>().to_vec(), ints.slice::<i8>().to_vec(), scales.slice::<f32>().to_vec());
            for row in 0..ROWS {
                let at = row * N..(row + 1) * N;
                if row >= t {
                    let same = after[at.clone()].iter().zip(&x0[at]).all(|(a, b)| a.to_bits() == b.to_bits());
                    assert!(same, "{t} rows, half {is_half}: row {row} of x was touched");
                    continue;
                }
                let sum: Vec<f64> = at.clone().map(|i| x0[i] as f64 + y0[row * 2 * N + i - row * N] as f64).collect();
                for (c, (got, want)) in after[at].iter().zip(&sum).enumerate() {
                    assert!((*got as f64 - want).abs() <= 1e-6, "{t} rows, half {is_half}: x[{row}][{c}] is {got}, not {want}");
                }
                let size = (sum.iter().map(|v| v * v).sum::<f64>() / N as f64 + 1e-6).sqrt();
                let out: Vec<f64> = sum.iter().zip(&g0).map(|(v, g)| v / size * *g as f64).collect();
                for (block, want) in out.chunks_exact(32).enumerate() {
                    let most = want.iter().fold(0f64, |m, v| m.max(v.abs()));
                    for (i, want) in want.iter().enumerate() {
                        let c = block * 32 + i;
                        let (got, may) = if is_half {
                            let word = words[(row / 16 * (N / 16) + c / 16) * 128 + (row % 16) * 8 + (c % 16) / 2];
                            (f16_to_f32((word >> (16 * (c % 2))) as u16) as f64, 2e-3 * want.abs() + 1e-4)
                        } else {
                            let at = row * (N / 32) + block;
                            let d = s[2 * at] as f64;
                            assert!(d <= most / 127.0 * 1.001 + 1e-7, "{t} rows: scale {d} of row {row} block {block} for values up to {most}");
                            (q[at * 32 + i] as f64 * d, 0.51 * d + 1e-5)
                        };
                        assert!((got - want).abs() <= may, "{t} rows, half {is_half}: row {row} column {c} is {got}, not {want}");
                        compared += 1;
                    }
                }
            }
        }
    }
    assert_eq!(compared, (1 + 16 + 17 + 64) * N * 2);
    println!("a result is added and normed: {compared} values compared");
}

/// Attention over a long text against plain float arithmetic, and a row
/// gives the same bits whether what it follows is committed or guessed.
#[test]
fn long_attention_matches_plain_arithmetic() {
    let gpu = Gpu::open().expect("a GPU");
    let up = Loader::new(&gpu).expect("a look at the matrix cores");
    if !up.far {
        assert!(!gpu.matrix_cores, "this GPU has matrix cores, but spreads matrices in an unknown way");
        return;
    }
    const SLOTS: usize = 6400;
    let mut seed = 1u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 13) as f32 / (1 << 19) as f32 * 2.0 - 1.0
    };
    // position i sits in slot 7 * i
    let slot = |i: usize| i * 7 % SLOTS;
    for (nh, nkv, hd) in [(4, 2, HD), (8, 1, HD), (24, 4, 256)] {
        let b = |n: usize| gpu.buffer(n as u64 * 4, Place::VramMapped).expect("buffer");
        let (q, att, pass) = (b(64 * nh * hd), b(64 * nh * hd), Pass::new(&gpu, SLOTS).expect("buffer"));
        let (k, v) = (b(SLOTS * nkv * hd / 2), b(SLOTS * nkv * hd / 2));
        let keys: Vec<f32> = (0..SLOTS * nkv * hd).map(|_| next()).collect();
        let vals: Vec<f32> = (0..SLOTS * nkv * hd).map(|_| next()).collect();
        // queries by position, close to one of the keys so that some weights are large
        let ask: Vec<f32> = (0..SLOTS * nh * hd).map(|i| next() + 2.0 * keys[i % keys.len()]).collect();
        let p = Pipes::new(&gpu, STRETCH, false).expect("pipelines");
        let far = Far::new(&up, (nh, hd), SLOTS, STRETCH).expect("pipelines").expect("matrix cores");
        for (at, window) in [(1090, 0), (1300, 0), (5000, 0), (6143, 0), (5000, 2048), (4159, 2048), (900, 0)] {
            let run = |past: usize, t: usize| -> Vec<f32> {
                // what comes after `at` must not matter, not even if it is no number
                for i in 0..SLOTS {
                    for c in 0..nkv * hd {
                        let (from, to) = (i * nkv * hd + c, slot(i) * nkv * hd + c);
                        k.slice::<u16>()[to] = if i > at { 0x7e00 } else { f32_to_f16(keys[from]) };
                        v.slice::<u16>()[to] = if i > at { 0x7e00 } else { f32_to_f16(vals[from]) };
                    }
                }
                q.slice::<f32>()[..t * nh * hd].copy_from_slice(&ask[past * nh * hd..(past + t) * nh * hd]);
                pass.write(past, Sampling::default(), (1.0, 0.0), &row_chain(t, |i| slot(past + i)));
                pass.keep(0, &(0..past).map(|i| slot(i) as u32).collect::<Vec<_>>());
                far.prepare(past, window, t, (nh, nkv));
                let c = gpu.cmd().expect("commands");
                let r = Tape { g: &gpu, c: &c, p: &p, rope: 0, ps: pass.addr(), t: t as u32, eps: 1e-6, stamps: None };
                let h = Heads { nh, nkv, hd, window: window as u32, turn: Turn::None, qk_norm: 0, q: q.addr, att: att.addr, k: k.addr, v: v.addr, ps: pass.addr() };
                gpu.begin(&c).expect("begin");
                far.attn(&r, h);
                gpu.end(&c).expect("end");
                gpu.run(&c).expect("run");
                att.slice::<f32>()[(at - past) * nh * hd..][..nh * hd].to_vec()
            };
            let alone = run(at, 1);
            for (past, t) in [(at - 10, 11), (at - 10, 64), (at - 63, 64), (at, 64), (at - 30, 40)] {
                let same = run(past, t).iter().zip(&alone).all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "{nh}/{nkv} heads, position {at}, window {window}: other bits as row {} of {t}", at - past);
            }
            let first = if window == 0 { 0 } else { (at + 1).saturating_sub(window) };
            for h in 0..nh {
                let q = &ask[(at * nh + h) * hd..][..hd];
                let of = |i: usize| (i * nkv + h * nkv / nh) * hd;
                let score: Vec<f64> = (first..=at).map(|i| q.iter().zip(&keys[of(i)..]).map(|(a, b)| (a * b) as f64).sum::<f64>() / (hd as f64).sqrt()).collect();
                let top = score.iter().copied().fold(f64::MIN, f64::max);
                let all: f64 = score.iter().map(|s| (s - top).exp()).sum();
                let mut want = vec![0f64; hd];
                for (i, s) in (first..=at).zip(&score) {
                    want.iter_mut().zip(&vals[of(i)..]).for_each(|(w, v)| *w += (s - top).exp() / all * *v as f64);
                }
                let size = want.iter().map(|v| v * v).sum::<f64>().sqrt();
                let off = want.iter().zip(&alone[h * hd..]).map(|(a, b)| (a - *b as f64).powi(2)).sum::<f64>().sqrt() / size;
                assert!(off < 0.005, "{nh}/{nkv} heads of {hd}, position {at}, window {window}, head {h}: off by {off}");
            }
        }
    }
}

/// Time of attn_cm.comp alone; SPV names the files to try, PAST the length.
#[test]
#[ignore = "a stopwatch, not a check"]
fn long_attention_speed() {
    let gpu = Gpu::open().expect("a GPU");
    let past: usize = std::env::var("PAST").ok().and_then(|v| v.parse().ok()).unwrap_or(12000);
    let slots = past + 64;
    let b = |n: usize, p| gpu.buffer(n as u64 * 4, p).expect("buffer");
    for (nh, nkv, name) in [(16, 8, "0.6B"), (16, 2, "Glimmer")] {
        let segs = slots.div_ceil(2048);
        let (q, k, v, parts) = (b(64 * nh * HD, Place::Vram), b(slots * nkv * HD / 2, Place::Vram), b(slots * nkv * HD / 2, Place::Vram), b(64 * nh * segs * (HD + 2), Place::Vram));
        let pass = Pass::new(&gpu, slots).expect("buffer");
        for file in std::env::var("SPV").expect("SPV=a.spv,b.spv").split(',') {
            let pipe = gpu.pipeline(&std::fs::read(file).expect(file), 32, &[0, 0, 0, 512]).expect("pipeline");
            let mut line = format!("{name:<8} {file:<40}");
            for t in [1, 16, 64] {
                pass.write(past, Sampling::default(), (1.0, 0.0), &row_chain(t, |i| past + i));
                pass.keep(0, &(0..past as u32).collect::<Vec<_>>());
                let c = gpu.cmd().expect("commands");
                gpu.begin(&c).expect("begin");
                gpu.zero(&c, &q);
                gpu.zero(&c, &k);
                gpu.zero(&c, &v);
                gpu.barrier(&c);
                gpu.reset_stamps(&c);
                gpu.stamp(&c, 0);
                for i in 0..10 {
                    gpu.dispatch(&c, pipe, [q.addr, k.addr, v.addr, parts.addr, pass.addr()], [nh as u32, nkv as u32, HD as u32, 0, t as u32, segs as u32], Far::runs(past, 0, t, (nh, nkv)));
                    gpu.stamp(&c, i + 1);
                    gpu.barrier(&c);
                }
                gpu.end(&c).expect("end");
                gpu.run(&c).expect("run");
                let ts = gpu.stamps(11).expect("stamps");
                let us = (ts[10] - ts[2]) / 8e3;
                line += &format!("{t:>4} rows {us:>7.1} us {:>5.1} T/s", (past * t * nh * HD * 2) as f64 / us / 1e6);
            }
            println!("{line}");
        }
    }
}

/// What the tests of matmul_f16.comp share: one matrix, and 64 rows for it.
struct Cores {
    gpu: Gpu,
    x: Buf,
    half: Buf,
    y: Buf,
    plan: Buf,
}

impl Cores {
    const N: usize = 1536;
    const R: usize = 128;
    const KINDS: [Kind; 5] = [Kind::Q4K, Kind::Q5K, Kind::Q6K, Kind::Iq4, Kind::Q8];

    /// None if this GPU has no matrix cores.
    fn new() -> Option<Cores> {
        let gpu = Gpu::open().expect("a GPU");
        if !Loader::new(&gpu).expect("loader").wide {
            assert!(!gpu.matrix_cores, "this GPU has matrix cores, but spreads matrices in an unknown way");
            return None;
        }
        let b = |n: usize, place: Place| gpu.buffer(n as u64, place).expect("buffer");
        // expert matrices of 64 rows, and up to 8 answers per row of x
        Some(Cores { x: b(64 * Self::N * 4, Place::VramMapped), half: b(64 * Self::N * 2, Place::Vram), y: b(64 * 8 * Self::R * 4, Place::Readback), plan: b((8 + 256 + 256 * 64) * 4, Place::VramMapped), gpu })
    }

    /// `x` times the matrix `w`: `nt` rows, columns in `parts`, and what the
    /// shader gets as weight rows, workgroups in y and z and rows per expert.
    fn run(&self, w: &Buf, kind: Kind, (nt, mode, parts): (u32, u32, u32), x: impl Fn(usize) -> f32, (rows, z, batch): (usize, u32, u32)) -> &[f32] {
        let (gpu, n) = (&self.gpu, Self::N as u32);
        self.x.slice::<f32>().iter_mut().enumerate().for_each(|(i, v)| *v = x(i));
        self.y.slice::<f32>().fill(f32::NAN);
        let quant = gpu.pipeline(spv!("quant"), 64, &[0, 1, 0, 256]).expect("quant");
        let pipe = gpu.pipeline(spv!("matmul_f16"), 32, &[nt, mode, 0, 32 * parts, kind.code()]).expect("pipeline");
        let c = gpu.cmd().expect("commands");
        gpu.begin(&c).expect("begin");
        gpu.dispatch(&c, quant, [self.x.addr, 0, self.half.addr, 0, 0, 0], [n, n, 0, 0, 1e-6f32.to_bits()], [64, 1, 1]);
        gpu.barrier(&c);
        gpu.dispatch(&c, pipe, [w.addr, self.plan.addr, self.half.addr, 0, self.y.addr, 0, 0], [n / 32, rows as u32, rows as u32, rows as u32 / 64, batch], [1, rows as u32 / 16, z]);
        gpu.end(&c).expect("end");
        gpu.run(&c).expect("run");
        self.y.slice::<f32>()
    }
}

/// The matrix cores against plain float arithmetic; a row has to give the
/// same bits wherever it sits in a pass and however many rows there are.
#[test]
fn matrix_cores_match_plain_arithmetic() {
    const N: usize = Cores::N;
    const R: usize = Cores::R;
    let Some(cores) = Cores::new() else { return };
    let mut up = Loader::new(&cores.gpu).expect("loader");
    let mut next = noise();
    let x0: Vec<f32> = (0..64 * N).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();
    for kind in Cores::KINDS {
        let raw = Raw::noise(kind, R, N, &mut next);
        let data = interleave_wide(&[&raw]);
        assert_eq!(data.len(), wide_bytes(kind, R, N));
        let w = up.put(&data).expect("weights");
        for parts in [1, 2, 4] {
            // the rows start with row `first` of x0
            let run = |nt: u32, first: usize| cores.run(&w, kind, (nt, WRITE, parts), |i| x0[(i + first * N) % x0.len()], (R, 1, 0))[..nt as usize * R].to_vec();
            let all = run(64, 0);
            let mut w = vec![0f32; N];
            let (mut off, mut size) = (0f64, 0f64);
            for r in 0..R {
                assert!(raw.read(r, &mut w));
                for t in 0..64 {
                    let want: f64 = w.iter().zip(&x0[t * N..]).map(|(a, b)| *a as f64 * *b as f64).sum();
                    off += (all[t * R + r] as f64 - want).powi(2);
                    size += want * want;
                }
            }
            let off = (off / size).sqrt();
            assert!(off < 1e-3, "{kind:?} in {parts} parts: off by {off}");
            for nt in [16, 32, 48] {
                assert!(run(nt, 0) == all[..nt as usize * R], "{kind:?} in {parts} parts: {nt} rows at a time give other bits");
                assert!(run(nt, 5)[..11 * R] == all[5 * R..16 * R], "{kind:?} in {parts} parts: {nt} rows, moved by 5, give other bits");
            }
        }
    }
}

/// A row with a single 1 gives one column of the matrix back.  In a sum of
/// 1536 products a weight that is off by one step would not be seen.
#[test]
fn matrix_cores_read_every_weight() {
    const N: usize = Cores::N;
    const R: usize = Cores::R;
    let Some(cores) = Cores::new() else { return };
    let mut up = Loader::new(&cores.gpu).expect("loader");
    let mut next = noise();
    for kind in Cores::KINDS {
        let raw = Raw::noise(kind, R, N, &mut next);
        let w = up.put(&interleave_wide(&[&raw])).expect("weights");
        // 64 columns, spread over all of them
        let column = |t: usize| t * 23 + t % 5;
        let got = cores.run(&w, kind, (64, WRITE, 1), |i| (i % N == column(i / N)) as u32 as f32, (R, 1, 0));
        let mut row = vec![0f32; N];
        for r in 0..R {
            assert!(raw.read(r, &mut row));
            let most = row.iter().fold(0f32, |m, v| m.max(v.abs()));
            for t in 0..64 {
                let (got, want) = (got[t * R + r], row[column(t)]);
                assert!((got - want).abs() <= most * 2e-3, "{kind:?} row {r} column {}: {got} instead of {want}", column(t));
            }
        }
    }
}

/// Matrices of different weight types below each other, as one `Tall`.
#[test]
fn a_tall_matrix_of_mixed_kinds_matches_plain_arithmetic() {
    const N: usize = Cores::N;
    let gpu = Gpu::open().expect("a GPU");
    let mut up = Loader::new(&gpu).expect("loader");
    if !up.wide {
        assert!(!gpu.matrix_cores, "this GPU has matrix cores, but spreads matrices in an unknown way");
        return;
    }
    let mut p = Pipes::new(&gpu, 64, false).expect("pipelines");
    p.need_quant(&gpu, Acts::Plain, N, true).expect("pipeline");
    let mut next = noise();
    let x0: Vec<f32> = (0..64 * N).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();
    let x = gpu.buffer((64 * N * 4) as u64, Place::VramMapped).expect("buffer");
    let half = gpu.buffer((64 * N * 2) as u64, Place::Vram).expect("buffer");
    x.slice::<f32>().copy_from_slice(&x0);
    use Kind::{Iq4, Q4K, Q5K, Q6K, Q8};
    // the matrices of a stack, and the rows where its parts have to start
    let stacks: [(&[(Kind, usize)], &[usize]); 5] = [
        (&[(Q4K, 128), (Q6K, 64), (Q4K, 192)], &[0, 128, 192]),
        (&[(Q8, 64), (Q4K, 96)], &[0, 64]),
        (&[(Q5K, 128)], &[0]),
        (&[(Q6K, 64), (Iq4, 64), (Q8, 64), (Q5K, 64), (Q4K, 64)], &[0, 64, 128, 192, 256]),
        (&[(Q4K, 64), (Q4K, 64), (Q6K, 64)], &[0, 128]),
    ];
    let mut compared = 0;
    for (stack, starts) in stacks {
        let raws: Vec<Raw> = stack.iter().map(|&(kind, rows)| Raw::noise(kind, rows, N, &mut next)).collect();
        // which matrix row r of the stack is in, and where there
        let find = |mut r: usize| {
            let i = raws.iter().position(|m| r < m.rows || { r -= m.rows; false }).expect("a row of the stack");
            (&raws[i], r)
        };
        let rows: usize = raws.iter().map(|m| m.rows).sum();
        // beyond the last row there is none, as with `Loader::cores`
        let tall = up.tall(rows, N, |r| if r < rows { let (m, r) = find(r); (m.kind, m.row(r)) } else { (Q4K, None) }).expect("matrix");
        assert_eq!(tall.parts.iter().map(|part| part.1).collect::<Vec<_>>(), starts, "{stack:?}");
        p.need_tall(&gpu, &tall, WRITE).expect("pipeline");
        let stride = rows.next_multiple_of(64) + 64;
        let y = gpu.buffer((64 * stride * 4) as u64, Place::Readback).expect("buffer");
        let want: Vec<Vec<f64>> = (0..rows).map(|r| {
            let (m, r) = find(r);
            let mut w = vec![0f32; N];
            assert!(m.read(r, &mut w));
            x0.chunks_exact(N).map(|x| w.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum()).collect()
        }).collect();
        for t in [1, 17, 64] {
            y.slice::<f32>().fill(f32::NAN);
            let c = gpu.cmd().expect("commands");
            let mut r = Tape { g: &gpu, c: &c, p: &p, rope: 0, ps: 0, t: t as u32, eps: 1e-6, stamps: None };
            r.begin().expect("begin");
            r.quant(Acts::Plain, true, Quant { x: x.addr, n: N, stride: N, ..Default::default() }, Input::half(&half), N);
            r.mark("");
            r.mul_tall(WRITE, &tall, Input::half(&half), y.addr, stride);
            gpu.end(&c).expect("end");
            gpu.run(&c).expect("run");
            let got = y.slice::<f32>().to_vec();
            for row in 0..t {
                let ends = starts.iter().skip(1).copied().chain([rows]);
                for (&from, to) in starts.iter().zip(ends) {
                    // as in `matrix_cores_match_plain_arithmetic`, for each part alone
                    let (mut off, mut size) = (0f64, 0f64);
                    for c in from..to {
                        let (got, want) = (got[row * stride + c] as f64, want[c][row]);
                        off += (got - want).powi(2);
                        size += want * want;
                        compared += 1;
                    }
                    let off = (off / size).sqrt();
                    assert!(off < 1e-3, "{stack:?}, {t} rows: x row {row}, weight rows {from}..{to}: off by {off}");
                }
                assert!(got[row * stride + stride - 64..][..64].iter().all(|v| v.is_nan()), "{stack:?}, {t} rows: written beside row {row}");
            }
            assert!(got[t.next_multiple_of(16) * stride..].iter().all(|v| v.is_nan()), "{stack:?}, {t} rows: written below them");
        }
    }
    assert_eq!(compared, (384 + 160 + 128 + 320 + 192) * (1 + 17 + 64));
    println!("a tall matrix of mixed kinds: {compared} values compared");
    let raws = [Raw::noise(Q4K, 128, N, &mut next), Raw::noise(Q6K, 128, N, &mut next)];
    let error = up.tall(128, N, |r| { let m = &raws[(r >= 96) as usize]; (m.kind, m.row(r)) }).err().expect("an error");
    assert!(error.to_string().contains("row 96"), "{error}");
    let error = up.tall(0, N, |r| (Q4K, raws[0].row(r))).err().expect("an error");
    assert!(error.to_string().contains("without rows"), "{error}");
}

/// The matrices of chosen experts give the same bits as each one alone.
#[test]
fn chosen_experts_match_plain_matrices() {
    const N: usize = Cores::N;
    // two experts of 64 rows
    const R: usize = 64;
    let Some(cores) = Cores::new() else { return };
    let mut up = Loader::new(&cores.gpu).expect("loader");
    let mut next = noise();
    let x0: Vec<f32> = (0..64 * N).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();
    let x = |i: usize| x0[i];
    let raw = Raw::noise(Kind::Q5K, 2 * R, N, &mut next);
    let w = up.put(&interleave_wide(&[&raw])).expect("weights");
    // expert 1 comes first; every third row does not want it, and all rows want expert 0
    let chosen = [1usize, 0];
    let rank = |z: usize, t: usize| if z == 0 && t.is_multiple_of(3) { None } else { Some((t + z) % 8) };
    let plan = cores.plan.slice::<u32>();
    for (z, &e) in chosen.iter().enumerate() {
        plan[8 + z] = e as u32;
        (0..64).for_each(|t| plan[8 + 256 + z * 64 + t] = rank(z, t).map_or(255, |r| r as u32));
    }
    for parts in [1, 4] {
        let plain = cores.run(&w, Kind::Q5K, (32, WRITE, parts), x, (2 * R, 1, 0))[..32 * 2 * R].to_vec();
        let alone = |t: usize, e: usize| &plain[(t * 2 + e) * R..][..R];
        let first = cores.run(&w, Kind::Q5K, (32, FIRST, parts), x, (R, 2, 32));
        for (z, &e) in chosen.iter().enumerate() {
            (0..32).for_each(|t| assert!(&first[(z * 32 + t) * R..][..R] == alone(t, e), "first, expert {e} row {t}"));
        }
        // here every expert has rows of its own: the second one starts at row 32
        let second = cores.run(&w, Kind::Q5K, (32, SECOND, parts), |i| x0[i % (32 * N)], (R, 2, 32));
        for (z, &e) in chosen.iter().enumerate() {
            for t in 0..32 {
                if let Some(k) = rank(z, t) {
                    assert!(&second[(t * 8 + k) * R..][..R] == alone(t, e), "second, expert {e} row {t}");
                }
            }
        }
    }
}

/// Small matrices are cut by columns until the GPU is busy, but never finer
/// than the blocks they are made of.
#[test]
fn small_matrices_are_shared_out() {
    // weight rows, columns, and the subgroups per workgroup measured as best
    for (rows, cols, want) in [(64, 2048, 4), (1024, 2048, 4), (1280, 2048, 4), (2048, 4096, 4), (2048, 512, 2), (8192, 256, 1), (6656, 4096, 2), (9216, 2048, 1), (12288, 2048, 1), (256 * 1024, 2048, 1)] {
        assert_eq!(1 << super::mat::waves(rows / 16, cols / 32, 8, 2), want, "{rows} x {cols}");
    }
}

/// The same numbers every time.
fn noise() -> impl FnMut() -> u32 {
    let mut seed = 1u32;
    move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        seed >> 13
    }
}
