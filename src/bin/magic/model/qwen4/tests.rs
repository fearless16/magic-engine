//! The kernels of this model against plain arithmetic.

use super::*;
use crate::gpu::spv;
use crate::weights::{f16_to_f32, f32_to_f16};

/// The blocks index.comp picks for rows of a tree after a long text,
/// against the same rule in plain arithmetic.
#[test]
fn long_texts_are_read_by_the_rule() {
    let gpu = Gpu::open().expect("a GPU");
    const PAST: usize = 9003;
    let slots = PAST + MAX_ROWS;
    let floats = |n: usize| gpu.buffer(n as u64 * 4, Place::VramMapped).expect("buffer");
    let (y, norms, rope, q) = (floats(3 * 640), floats(256), floats(slots * 256), floats(3 * 512));
    let half = |place| gpu.buffer((slots * 256) as u64, place).expect("buffer");
    let (tokens, blocks, keys, picks) = (half(Place::Ram), half(Place::VramMapped), floats(4), floats(3 * 513));
    keys.slice::<u64>()[..2].copy_from_slice(&[tokens.addr, blocks.addr]);
    let pass = Pass::new(&gpu, slots).expect("buffer");
    let mut state = 3u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 13) as f32 % 2001.0 / 1000.0 - 1.0
    };
    y.slice::<f32>().iter_mut().for_each(|v| *v = next());
    norms.slice::<f32>().iter_mut().for_each(|v| *v = next() + 1.5);
    [&tokens, &blocks].into_iter().for_each(|b| b.slice::<u16>().iter_mut().for_each(|v| *v = f32_to_f16(next())));
    for (i, v) in rope.slice::<f32>().chunks_exact_mut(2).enumerate() {
        let a = (i / 128) as f32 * 0.7f32.powi((i % 128) as i32);
        (v[0], v[1]) = (a.cos(), a.sin());
    }
    // the text lies in the cache back to front
    let used: Vec<u32> = (0..PAST as u32).map(|i| slots as u32 - 1 - i).collect();
    pass.keep(0, &used);
    // position 9003 completes a block; 9004 follows it, and a rival of it
    pass.write(PAST, Sampling::default(), (1.0, 0.0), &[(ROOT, 5), (0, 9), (0, 2)]);
    let index = spv!("index");
    let c = gpu.cmd().expect("cmd");
    gpu.begin(&c).expect("begin");
    for (mode, m, lanes) in [(0, 1, 64), (1, 1, 64), (2, slots.div_ceil(4 * 1024) as u32, 1024)] {
        let places = [y.addr, norms.addr, rope.addr, keys.addr, q.addr, picks.addr, pass.addr()];
        gpu.dispatch(&c, gpu.pipeline(index, 64, &[mode, m, 0, lanes]).expect("pipeline"), places, [128, 1e-6f32.to_bits()], [3, 1, 1]);
        gpu.barrier(&c);
    }
    gpu.end(&c).expect("end");
    gpu.run(&c).expect("run");

    let (y, norms, rope, tokens, blocks) = (y.slice::<f32>(), norms.slice::<f32>(), rope.slice::<f32>(), tokens.slice::<u16>(), blocks.slice::<u16>());
    let turned = |v: &[f32], gain: usize, pos: usize| -> Vec<f32> {
        let size = (v.iter().map(|v| v * v).sum::<f32>() / 128.0 + 1e-6).sqrt();
        let v: Vec<f32> = v.iter().zip(&norms[gain..]).map(|(v, g)| v / size * g).collect();
        let r = |i: usize| (rope[pos * 256 + i * 2], rope[pos * 256 + i * 2 + 1]);
        (0..128).map(|i| match i {
            0..32 => v[i] * r(i).0 - v[i + 32] * r(i).1,
            32..64 => v[i - 32] * r(i - 32).1 + v[i] * r(i - 32).0,
            _ => v[i],
        }).collect()
    };
    for (t, (pos, slot)) in [(PAST, 5usize), (PAST + 1, 9), (PAST + 1, 2)].into_iter().enumerate() {
        let kept: Vec<f32> = tokens[slot * 128..][..128].iter().map(|&k| f16_to_f32(k)).collect();
        assert!(kept.iter().zip(&y[t * 640 + 512..]).all(|(a, b)| (a - b).abs() < 1e-3));
        let at = |j: usize| if j < PAST { used[j] as usize } else { 5 };
        let block = |b: usize| -> Vec<f32> { blocks[at(b * 4 + 3) * 128..][..128].iter().map(|&k| f16_to_f32(k)).collect() };
        if t == 0 {
            let mean: Vec<f32> = (0..128).map(|i| (0..4).map(|j| f16_to_f32(tokens[at(pos - 3 + j) * 128 + i])).sum::<f32>() / 4.0).collect();
            let want = turned(&mean, 128, pos - 3);
            assert!(want.iter().zip(block(pos / 4)).all(|(a, b)| (a - b).abs() < 4e-3), "key of the new block");
        }
        let qs: Vec<Vec<f32>> = (0..4).map(|h| turned(&y[t * 640 + h * 128..][..128], 0, pos)).collect();
        let whole = (pos + 1) / 4;
        let score: Vec<f32> = (0..whole).map(|b| {
            let k = block(b);
            qs.iter().map(|q| q.iter().zip(&k).map(|(a, b)| a * b).sum::<f32>().max(0.0)).sum()
        }).collect();
        let got = &picks.slice::<u32>()[t * 513..][..513];
        assert_eq!(got[0], 0);
        assert!(got[1..].windows(2).all(|w| w[0] < w[1]) && (got[512] as usize) < whole, "in text order");
        let least = got[1..].iter().map(|&b| score[b as usize]).fold(f32::MAX, f32::min);
        let most = (0..whole).filter(|b| !got[1..].contains(&(*b as u32))).map(|b| score[b]).fold(0.0, f32::max);
        assert!(least > most - 0.02, "row {t}: picked {least}, left out {most}");
    }
}

/// Small float matrices of every width `sizes` lets through, not only the one
/// of the model at hand.
#[test]
fn loose_matrices_of_any_width_are_read_once() {
    use crate::weights::interleave_words;
    let gpu = Gpu::open().expect("a GPU");
    let e = steps::Extra::new(&gpu, DENSE).expect("pipelines");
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
