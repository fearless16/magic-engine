//! The encoder against plain arithmetic, with small random weights.

use std::collections::HashMap;
use std::io;
use std::time::Instant;

use super::lens::{Lens, RULES, order};
use super::steps::Eyes;
use super::{Picture, Weights};
use crate::gpu::{Gpu, Loader, Place};
use crate::image::{self, Image};
use crate::loader::gguf::scan_gguf;
use crate::weights::{Source, f16_to_f32, f32_to_f16, invalid};

struct Noise(u32);

impl Noise {
    /// From -1 to 1.
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 13) as f32 / (1 << 18) as f32 - 1.0
    }
}

/// Weights made up on the spot, as the file would hold them.
pub struct Made(HashMap<String, Vec<f32>>);

impl Weights for Made {
    fn halves(&self, name: &str, rows: usize, cols: usize) -> io::Result<Vec<u16>> {
        Ok(self.floats(name, rows * cols)?.iter().map(|&v| f32_to_f16(v)).collect())
    }

    fn floats(&self, name: &str, n: usize) -> io::Result<Vec<f32>> {
        self.0.get(name).filter(|v| v.len() == n).cloned().ok_or_else(|| invalid(format!("{name}: no {n} values")))
    }

    fn names(&self) -> Vec<String> {
        self.0.keys().cloned().collect()
    }
}

/// An encoder whose sizes fit no tile: 24 values per head, 200 in the ffn.
pub(super) fn small() -> Lens {
    Lens { patch: 4, merge: 2, d: 96, ffn: 200, heads: 4, layers: 3, eps: 1e-6, out: 40, side: 5, mean: [0.5, 0.4, 0.3], std: [0.5, 0.6, 0.7], rule: &RULES[0] }
}

fn weights(l: &Lens, seed: u32) -> Made {
    let mut r = Noise(seed);
    let mut m = HashMap::new();
    let mut put = |name: String, n: usize, size: f32, off: f32| {
        let v = (0..n).map(|_| f16_to_f32(f32_to_f16(r.next() * size + off))).collect();
        m.insert(name, v);
    };
    let mut both = |name: &str, rows: usize, cols: usize| {
        put(format!("{name}.weight"), rows * cols, 1.5 / (cols as f32).sqrt(), 0.0);
        put(format!("{name}.bias"), rows, 0.2, 0.0);
    };
    let (d, wide) = (l.d, l.d * l.merge * l.merge);
    both("v.patch_embd", d, l.patch * l.patch * 3);
    for i in 0..l.layers {
        let n = |t: &str| format!("v.blk.{i}.{t}");
        // large queries and keys, so that some patches matter much more
        both(&n("attn_qkv"), 3 * d, d);
        both(&n("attn_out"), d, d);
        both(&n("ffn_up"), l.ffn, d);
        both(&n("ffn_down"), d, l.ffn);
    }
    both("mm.0", wide, wide);
    both("mm.2", l.out, wide);
    put("v.patch_embd.weight.1".into(), d * l.patch * l.patch * 3, 0.1, 0.0);
    put("v.position_embd.weight".into(), l.side * l.side * d, 0.5, 0.0);
    let norms = (0..l.layers).flat_map(|i| [format!("v.blk.{i}.ln1"), format!("v.blk.{i}.ln2")]).chain(["v.post_ln".to_string()]);
    for n in norms {
        put(format!("{n}.weight"), d, 0.5, 2.0);
        put(format!("{n}.bias"), d, 0.2, 0.0);
    }
    Made(m)
}

fn mul(w: &Made, name: &str, x: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let (m, b) = (&w.0[&format!("{name}.weight")], &w.0[&format!("{name}.bias")]);
    let cols = m.len() / b.len();
    x.iter().map(|x| m.chunks_exact(cols).zip(b).map(|(m, b)| m.iter().zip(x).map(|(a, b)| *a as f64 * b).sum::<f64>() + *b as f64).collect()).collect()
}

fn norm(w: &Made, name: &str, x: &[Vec<f64>], eps: f64) -> Vec<Vec<f64>> {
    let (g, b) = (&w.0[&format!("{name}.weight")], &w.0[&format!("{name}.bias")]);
    let one = |x: &Vec<f64>| {
        let mean = x.iter().sum::<f64>() / x.len() as f64;
        let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / x.len() as f64;
        x.iter().zip(g).zip(b).map(|((v, g), b)| (v - mean) / (var + eps).sqrt() * *g as f64 + *b as f64).collect()
    };
    x.iter().map(one).collect()
}

/// The error function by its series, for the exact gelu.
fn erf(x: f64) -> f64 {
    let x = x.clamp(-5.0, 5.0);
    let (mut t, mut s) = (x, x);
    for n in 1..200 {
        t *= -x * x / n as f64;
        s += t / (2 * n + 1) as f64;
    }
    s * 2.0 / std::f64::consts::PI.sqrt()
}

fn add(x: &mut [Vec<f64>], y: &[Vec<f64>]) {
    x.iter_mut().zip(y).for_each(|(x, y)| x.iter_mut().zip(y).for_each(|(x, y)| *x += y));
}

/// The whole encoder of `qwen3vl_merger`, written down as the papers have it.
fn plain(l: &Lens, w: &Made, img: &Image) -> Vec<Vec<f64>> {
    let (p, d) = (l.patch, l.d);
    let (rows, cols) = (img.h / p, img.w / p);
    let at: Vec<(usize, usize)> = order(rows, cols, l.merge).collect();
    assert_eq!(at.len(), rows * cols);
    let mut both = Made(w.0.clone());
    let more = both.0["v.patch_embd.weight.1"].clone();
    both.0.get_mut("v.patch_embd.weight").expect("weight").iter_mut().zip(&more).for_each(|(a, b)| *a += b);
    let pixels: Vec<Vec<f64>> = at.iter().map(|&(r, c)| {
        let px = |ch: usize, y: usize, x: usize| (img.rgb[((r * p + y) * img.w + c * p + x) * 3 + ch] as f64 / 255.0 - l.mean[ch] as f64) / l.std[ch] as f64;
        (0..3 * p * p).map(|i| px(i / (p * p), i / p % p, i % p)).collect()
    }).collect();
    let mut x = mul(&both, "v.patch_embd", &pixels);
    let table = &w.0["v.position_embd.weight"];
    let along = |v: usize, n: usize| if n > 1 { v as f64 * (l.side - 1) as f64 / (n - 1) as f64 } else { 0.0 };
    for (x, &(r, c)) in x.iter_mut().zip(&at) {
        let (y, z) = (along(r, rows), along(c, cols));
        for (i, x) in x.iter_mut().enumerate() {
            let cell = |a: usize, b: usize| table[(a.min(l.side - 1) * l.side + b.min(l.side - 1)) * d + i] as f64;
            let (a, b, fa, fb) = (y as usize, z as usize, y.fract(), z.fract());
            *x += (cell(a, b) * (1.0 - fb) + cell(a, b + 1) * fb) * (1.0 - fa) + (cell(a + 1, b) * (1.0 - fb) + cell(a + 1, b + 1) * fb) * fa;
        }
    }
    let hd = d / l.heads;
    let turn = |v: &[f64], (r, c): (usize, usize)| -> Vec<f64> {
        let (half, q) = (hd / 2, hd / 4);
        let mut out = vec![0.0; hd];
        for i in 0..half {
            let a = if i < q { r } else { c } as f64 * 10000f64.powf(-((i % q) as f64) / q as f64);
            out[i] = v[i] * a.cos() - v[i + half] * a.sin();
            out[i + half] = v[i] * a.sin() + v[i + half] * a.cos();
        }
        out
    };
    for i in 0..l.layers {
        let n = |t: &str| format!("v.blk.{i}.{t}");
        let qkv = mul(w, &n("attn_qkv"), &norm(w, &n("ln1"), &x, l.eps as f64));
        let mut seen = vec![vec![0.0; d]; x.len()];
        for h in 0..l.heads {
            let cut = |part: usize| qkv.iter().map(move |v| &v[part * d + h * hd..][..hd]);
            let q: Vec<_> = cut(0).zip(&at).map(|(v, &p)| turn(v, p)).collect();
            let k: Vec<_> = cut(1).zip(&at).map(|(v, &p)| turn(v, p)).collect();
            for (q, seen) in q.iter().zip(&mut seen) {
                let s: Vec<f64> = k.iter().map(|k| q.iter().zip(k).map(|(a, b)| a * b).sum::<f64>() / (hd as f64).sqrt()).collect();
                let top = s.iter().copied().fold(f64::MIN, f64::max);
                let all: f64 = s.iter().map(|s| (s - top).exp()).sum();
                for (s, v) in s.iter().zip(cut(2)) {
                    seen[h * hd..][..hd].iter_mut().zip(v).for_each(|(o, v)| *o += (s - top).exp() / all * v);
                }
            }
        }
        add(&mut x, &mul(w, &n("attn_out"), &seen));
        let mut up = mul(w, &n("ffn_up"), &norm(w, &n("ln2"), &x, l.eps as f64));
        let gelu = |v: f64| 0.5 * v * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (v + 0.044715 * v * v * v)).tanh());
        up.iter_mut().flatten().for_each(|v| *v = gelu(*v));
        add(&mut x, &mul(w, &n("ffn_down"), &up));
    }
    let x: Vec<Vec<f64>> = norm(w, "v.post_ln", &x, l.eps as f64).chunks(l.merge * l.merge).map(|c| c.concat()).collect();
    let mut x = mul(w, "mm.0", &x);
    x.iter_mut().flatten().for_each(|v| *v *= 0.5 * (1.0 + erf(*v / 2f64.sqrt())));
    mul(w, "mm.2", &x)
}

fn noise_image(w: usize, h: usize, seed: u32) -> Image {
    let mut r = Noise(seed);
    Image { w, h, rgb: (0..w * h * 3).map(|_| ((r.next() + 1.0) * 127.9) as u8).collect() }
}

fn picture(l: &Lens, img: Image, key: u128) -> Picture {
    let cell = l.patch * l.merge;
    Picture { key, rows: img.h / cell, cols: img.w / cell, image: img }
}

/// Pictures of any shape, large after small and the other way round.
#[test]
fn the_encoder_matches_plain_arithmetic() {
    let gpu = Gpu::open().expect("a GPU");
    let mut up = Loader::new(&gpu).expect("loader");
    if !up.far {
        assert!(!gpu.matrix_cores, "this GPU has matrix cores, but spreads matrices in an unknown way");
        return;
    }
    let l = small();
    let w = weights(&l, 7);
    let mut eyes = Eyes::build(&mut up, small(), &w).expect("an encoder");
    let mut first = Vec::new();
    for (i, (rows, cols)) in [(3, 5), (1, 1), (9, 11), (1, 17), (3, 5)].into_iter().enumerate() {
        let img = noise_image(cols * 8, rows * 8, 100 + (rows * cols) as u32);
        let want = plain(&l, &w, &img);
        let got = eyes.see(&gpu, &picture(&l, img, 5)).expect("vectors");
        assert_eq!((got.key, got.rows, got.cols, got.vectors.len()), (5, rows, cols, rows * cols * l.out));
        let (mut off, mut size) = (0.0, 0.0);
        for (g, w) in got.vectors.iter().zip(want.iter().flatten()) {
            off += (*g as f64 - w).powi(2);
            size += w * w;
        }
        let off = (off / size).sqrt();
        assert!(off < 2e-3, "{rows} x {cols}: off by {off}");
        if i == 0 {
            first = got.vectors;
        } else if i == 4 {
            assert!(got.vectors == first, "the same picture gives other bits");
        }
    }
    // weights in system memory give the same bits
    up.place = Place::Ram;
    let mut far = Eyes::build(&mut up, small(), &w).expect("an encoder");
    let got = far.see(&gpu, &picture(&l, noise_image(5 * 8, 3 * 8, 115), 5)).expect("vectors");
    assert!(got.vectors == first, "system memory changes the vectors");
}

/// A file with something we do not know must not load as if we did.
#[test]
fn unknown_parts_are_refused() {
    let gpu = Gpu::open().expect("a GPU");
    let mut up = Loader::new(&gpu).expect("loader");
    if !up.far {
        return;
    }
    let mut w = weights(&small(), 7);
    w.0.insert("v.blk.1.attn_q_norm.weight".into(), vec![1.0; 24]);
    let e = Eyes::build(&mut up, small(), &w).err().expect("refused").to_string();
    assert!(e.contains("attn_q_norm"), "{e}");
    w.0.remove("v.blk.1.attn_q_norm.weight");
    w.0.remove("v.blk.2.ln2.bias");
    assert!(Eyes::build(&mut up, small(), &w).is_err());
}

/// Where the time goes with random weights of the real size.
#[test]
#[ignore = "a stopwatch, not a check"]
fn encoder_speed() {
    let gpu = Gpu::open().expect("a GPU");
    let mut up = Loader::new(&gpu).expect("loader");
    // 3 layers in place of 27, to spare the time to make them up
    let l = || Lens { patch: 16, d: 1152, ffn: 4304, heads: 16, layers: 3, out: 2048, side: 48, ..small() };
    let w = weights(&l(), 3);
    let mut eyes = Eyes::build(&mut up, l(), &w).expect("an encoder");
    for (rows, cols) in [(10, 14), (24, 32), (46, 46)] {
        let p = picture(&l(), noise_image(cols * 32, rows * 32, 1), 0);
        (0..5).for_each(|_| drop(eyes.see(&gpu, &p).expect("vectors")));
        let steps = eyes.profile(&gpu, &p).expect("times");
        let all: f64 = steps.iter().map(|s| s.2 * if s.1 >= 3 { 9.0 } else { 1.0 }).sum();
        let list: Vec<String> = steps.iter().filter(|s| s.1 >= 3).map(|(name, _, ms)| format!("{name} {:.1}", ms * 9.0)).collect();
        println!("{:>5} tokens, 27 layers: {all:>6.1} ms: {}", rows * cols, list.join(", "));
    }
}

/// Whole files through the real weights, against the vectors that
/// `target/hybrid/vision_exact.py` calculated in f32 with nothing sped up.
///   EYES=<vision file> cargo test --release --bin magic real_weights -- --ignored --nocapture
#[test]
#[ignore = "needs a vision file and the exact vectors"]
fn real_weights_give_the_exact_vectors() {
    let file = std::path::PathBuf::from(std::env::var("EYES").expect("EYES names the vision file"));
    let src = Source::open(&file, scan_gguf(&file).expect("a GGUF file")).expect("source");
    let gpu = Gpu::open().expect("a GPU");
    let mut up = Loader::new(&gpu).expect("loader");
    let (lens, free, t) = (Lens::open(&src).expect("lens"), gpu.vram_free().0, Instant::now());
    let mut eyes = Eyes::build(&mut up, lens.clone(), &src).expect("an encoder");
    println!("loaded in {:.2} s", t.elapsed().as_secs_f64());
    let home = std::path::Path::new("target/hybrid/vision");
    let mut fine = true;
    for name in ["2048", "1024", "448"] {
        let bytes = std::fs::read(home.join(format!("{name}.png"))).expect("a picture");
        let t = Instant::now();
        let p = lens.picture(1, image::open(&bytes).expect("opens"));
        let ready = t.elapsed();
        assert!(p.image.rgb == std::fs::read(home.join(format!("{name}.rgb"))).expect("pixels"), "{name}: other pixels");
        let _ = eyes.see(&gpu, &p).expect("warm");
        let t = Instant::now();
        let got = eyes.see(&gpu, &p).expect("vectors");
        let seen = t.elapsed();
        let raw = std::fs::read(home.join(format!("{name}.f32"))).expect("vectors");
        let want: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        println!("{name}: {} tokens, picture ready in {:.1} ms, seen in {:.1} ms", got.rows * got.cols, ready.as_secs_f64() * 1e3, seen.as_secs_f64() * 1e3);
        if want.len() != got.vectors.len() {
            println!("  vectors of another model, not compared");
            assert!(got.vectors.iter().all(|v| v.is_finite()));
            continue;
        }
        let size = |v: &[f32]| v.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt();
        let off = |a: &[f32], b: &[f32]| size(&a.iter().zip(b).map(|(a, b)| a - b).collect::<Vec<_>>()) / size(b);
        let mut each: Vec<(f64, usize)> = got.vectors.chunks(lens.out).zip(want.chunks(lens.out)).map(|(a, b)| off(a, b)).zip(0..).collect();
        each.sort_by(|a, b| b.0.total_cmp(&a.0));
        let (median, far) = (each[each.len() / 2].0, each.iter().filter(|e| e.0 > 0.02).count());
        println!("  worst tokens {:.4?}, median {median:.4}", &each[..8]);
        let all = off(&got.vectors, &want);
        println!("  off by {all:.5} in all, {far} tokens by more than 0.02");
        // Rounding to f16 alone moves the exact vectors of 2048 by 0.0036, its
        // median token by 0.0010 and one token (806) by 0.15, so a single token
        // proves nothing.  The other gelu in the merger moves all by 0.0117.
        fine &= all < 0.005 && median < 0.002 && far * 100 <= each.len();
    }
    assert!(fine, "not the vectors of the model");
    let took = free.saturating_sub(gpu.vram_free().0);
    println!("takes {:.2} GB, planned {:.2}", took as f64 / 1e9, (Eyes::bytes(&lens).0 + Eyes::bytes(&lens).1) as f64 / 1e9);
}
