//! `magic probe`: the physical limits every design decision is checked against.

use std::io;
use std::time::Instant;

use rayon::prelude::*;

use crate::gpu::{Buf, Cmd, Gpu, Pipe, Place, spv};
use crate::mem;
use crate::weights::{Kind, wide_bytes};

const NB: u32 = 128; // 4096 columns

/// Median time in ms of a full read of `w` against `t` activation rows.
#[allow(clippy::too_many_arguments)]
fn pass(g: &Gpu, c: &Cmd, pipe: Pipe, nt: u32, t: u32, w: &Buf, aux: &Buf, groups: u32) -> io::Result<f64> {
    let a = aux.addr;
    // scales, activations and outputs live in one small buffer
    let places = [w.addr, w.addr, a, a + (4 << 20), a + (8 << 20), a, a];
    let mut v = Vec::new();
    for _ in 0..5 {
        g.begin(c)?;
        g.reset_stamps(c);
        g.stamp(c, 0);
        g.dispatch(c, pipe, places, [NB, groups * 64, 0, groups], [t.div_ceil(nt), groups, 1]);
        g.barrier(c);
        g.stamp(c, 1);
        g.end(c)?;
        g.run(c)?;
        let s = g.stamps(2)?;
        v.push((s[1] - s[0]) / 1e6);
    }
    v.sort_by(f64::total_cmp);
    Ok(v[v.len() / 2])
}

fn cpu_read(data: &[u64], reps: usize) -> f64 {
    let t = Instant::now();
    for _ in 0..reps {
        let s: u64 = data.par_chunks(1 << 17).map(|c| c.iter().fold(0u64, |a, b| a ^ b)).reduce(|| 0, |a, b| a ^ b);
        std::hint::black_box(s);
    }
    (data.len() * 8 * reps) as f64 / t.elapsed().as_secs_f64() / 1e9
}

pub fn run() -> io::Result<()> {
    let g = Gpu::open()?;
    let (free, total) = g.vram_free();
    println!("GPU: {} ({:.1} of {:.1} GB free)", g.name, free as f64 / 1e9, total as f64 / 1e9);
    println!("matrix shapes: {:?}", g.matrix_shapes);
    let c = g.cmd()?;
    let kernel = spv!("matmul");
    let aux = g.buffer(64 << 20, Place::Vram)?;

    // round trip of an empty submission
    let mut rt = Vec::new();
    for _ in 0..200 {
        g.begin(&c)?;
        g.end(&c)?;
        let t = Instant::now();
        g.run(&c)?;
        rt.push(t.elapsed().as_secs_f64() * 1e6);
    }
    rt.sort_by(f64::total_cmp);
    println!("round trip CPU -> GPU -> CPU: {:.0} us median", rt[100]);

    let group_bytes = NB as u64 * 2048;
    let groups = (1_800_000_000 / group_bytes) as u32;
    let bytes = groups as f64 * (group_bytes + NB as u64 * 128) as f64;
    let weights = g.buffer(groups as u64 * group_bytes, Place::Vram)?;
    let macs = groups as f64 * 64.0 * NB as f64 * 32.0;
    println!("\nint8 weights in GPU memory, one pass over {:.2} GB:", bytes / 1e9);
    let mut one = 0.0;
    for (t, nt) in [(1u32, 1u32), (4, 4), (8, 8), (16, 8), (32, 8), (64, 8)] {
        let p = g.pipeline(kernel, 64, &[nt, 3])?;
        let ms = pass(&g, &c, p, nt, t, &weights, &aux, groups)?;
        if t == 1 {
            one = ms;
        }
        println!("  {t:>2} rows: {ms:>6.2} ms  {:>5.0} GB/s  {:>5.1} T mult/s  {:.2}x the 1-row time", bytes / ms / 1e6, macs * t as f64 / ms / 1e9, ms / one);
    }
    let p1 = g.pipeline(kernel, 64, &[1, 3])?;

    let rgroups = groups / 2;
    let rbytes = rgroups as f64 * (group_bytes + NB as u64 * 128) as f64;
    let host = g.buffer(rgroups as u64 * group_bytes, Place::Ram)?;
    let pcie = rbytes / pass(&g, &c, p1, 1, 1, &host, &aux, rgroups)? / 1e6;
    println!("\nGPU reading weights straight from system RAM: {pcie:.1} GB/s");

    let data = vec![1u64; 1 << 28]; // 2 GB
    let pool = rayon::ThreadPoolBuilder::new().num_threads(mem::threads()).build().map_err(io::Error::other)?;
    let alone = pool.install(|| cpu_read(&data, 4));
    println!("CPU reading RAM alone ({} threads): {alone:.1} GB/s", mem::threads());
    for (name, w, n) in [("GPU memory", &weights, groups), ("system RAM", &host, rgroups)] {
        let stop = std::sync::atomic::AtomicBool::new(false);
        let (cpu, gpu) = std::thread::scope(|s| -> io::Result<(f64, f64)> {
            let h = s.spawn(|| {
                let r = pool.install(|| cpu_read(&data, 12));
                stop.store(true, std::sync::atomic::Ordering::Relaxed);
                r
            });
            let mut v = Vec::new();
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                v.push(pass(&g, &c, p1, 1, 1, w, &aux, n)?);
            }
            v.sort_by(f64::total_cmp);
            let b = n as f64 * (group_bytes + NB as u64 * 128) as f64;
            Ok((h.join().expect("cpu reader"), b / v[v.len() / 2] / 1e6))
        })?;
        println!("both at once, GPU on {name}: CPU {cpu:.1} GB/s + GPU {gpu:.1} GB/s");
    }
    let (rf, rt) = mem::ram();
    println!("\nsystem RAM: {:.1} of {:.1} GB free", rf as f64 / 1e9, rt as f64 / 1e9);
    Ok(())
}

/// `magic probe <file.spv> <type> [parts ...]`: times a matmul_f16 shader on
/// the matrix sizes of real models, without loading one or building again.
/// `parts`: how many subgroups share the columns.
pub fn kernel(spv: &str, kind: Kind, parts: &[u32]) -> io::Result<()> {
    let g = Gpu::open()?;
    let code = std::fs::read(spv)?;
    let c = g.cmd()?;
    // The GPU has a 64 MB cache that is 3 times as fast as its memory.  A pass
    // never finds its weights there, so the same ones only come back after this.
    const FAR: u64 = 1_200_000_000;
    // columns, groups; the second half is a model with many small matrices
    let shapes = [("heads", 6656u32, 136u32), ("attn out", 4096, 104), ("ffn in", 6656, 624), ("ffn out", 19968, 104), ("mix down", 2048, 20), ("mix up", 256, 128), ("memory in", 2048, 192), ("memory out", 4096, 32), ("shared in", 2048, 16), ("shared out", 512, 32), ("experts in", 2048, 288), ("experts out", 512, 576), ("head", 2048, 3880)];
    let w = g.buffer(FAR, Place::Vram)?;
    let x = g.buffer(64 * 19968 * 2, Place::Vram)?;
    let y = g.buffer(64 * 3880 * 64 * 4, Place::Vram)?;
    let mut warm = false;
    for (name, cols, groups) in shapes {
        let stride = groups * 64;
        let bytes = wide_bytes(kind, groups as usize * 64, cols as usize) as u64;
        let copies = (FAR / bytes).min(200);
        println!("{name}: {:.1} us at 630 GB/s", bytes as f64 / 630e3);
        for &parts in parts.iter().filter(|&&n| n * 256 <= cols) {
            print!("  {parts} parts ");
            for (t, nt) in [(16u32, 16u32), (32, 16), (32, 32), (48, 48), (64, 32), (64, 64)] {
                let p = g.pipeline(&code, 32, &[nt, 0, 0, 32 * parts, kind.code()])?;
                let mut v = Vec::new();
                // the GPU needs a moment to reach its full clock
                for _ in 0..if warm { 9 } else { 60 } {
                    g.begin(&c)?;
                    g.reset_stamps(&c);
                    g.stamp(&c, 0);
                    for i in 0..copies {
                        let at = w.addr + i * bytes;
                        let places = [at, at, x.addr, x.addr, y.addr, y.addr, y.addr];
                        g.dispatch(&c, p, places, [cols / 32, groups * 64, stride, groups, 0], [t.div_ceil(nt), groups * 4, 1]);
                        g.barrier(&c);
                    }
                    g.stamp(&c, 1);
                    g.end(&c)?;
                    g.run(&c)?;
                    let s = g.stamps(2)?;
                    v.push((s[1] - s[0]) / 1e3 / copies as f64);
                }
                warm = true;
                let last = v.len() - 9;
                v[last..].sort_by(f64::total_cmp);
                print!("  {t}/{nt}:{:>6.1}", v[last + 4]);
            }
            println!();
        }
    }
    Ok(())
}
