//! E23: drafter acceptance on Qwen4 (or any llama.cpp model), measured from one
//! teacher-forced pass per sequence.
//!
//! Key fact: with greedy verification, a chain draft is accepted up to its first
//! miss, and while it is accepted the drafter's context equals the target's greedy
//! prefix. So one target pass over the greedy text gives g[t] = target argmax at
//! every position, and any drafter can be scored exactly from it (no generation loop).
//!
//! `research e23 <llama_dir> <model.gguf> <seqs.txt> <label>`
//!   seqs line format: P:<prompt ids>|G:<generated ids>
//!   capture: per position argmax g, top1-top2 logit margin, top-8 (id, logit),
//!   final hidden `result_norm` (bf16) -> target/research-cache/e23_<label>.bin,
//!   then runs the training-free drafter analysis below.
//! `research e23a <label>`  analysis only, from the cache.
//!
//! Env: E23_GPU=1 offloads to the GPU (offline data only), E23_THREADS (default 8).

use super::e22_route::{
    sym, wide, Batch, CtxParams, ModelParams, Tensor, GetProcAddress, LoadLibraryW, SetDllDirectoryW,
};
use rayon::prelude::*;
use std::ffi::{c_char, c_void, CStr, CString};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const TOPK: usize = 8;
const MAGIC: u32 = 0xE23A_0001;

pub struct Seq {
    pub toks: Vec<i32>,
    pub rs: usize,                    // first response position
    pub g: Vec<i32>,                  // target argmax after position t
    pub margin: Vec<f32>,             // top1 - top2 logit
    pub top: Vec<[(i32, f32); TOPK]>, // top-8 per position
    pub h: Vec<u16>,                  // bf16 result_norm, [t * d + i]
}

pub fn cache_path(label: &str) -> PathBuf {
    Path::new("target").join("research-cache").join(format!("e23_{label}.bin"))
}

fn bf16(x: f32) -> u16 {
    let b = x.to_bits();
    let r = b.wrapping_add(0x7fff + ((b >> 16) & 1));
    (r >> 16) as u16
}
pub fn f32_of(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

pub fn read_seqs_txt(p: &str) -> io::Result<Vec<(Vec<i32>, usize)>> {
    let mut out = Vec::new();
    for line in std::fs::read_to_string(p)?.lines() {
        let line = line.trim();
        if line.is_empty() { continue; }
        let (a, b) = line.split_once("|G:").expect("bad seq line");
        let parse = |s: &str| -> Vec<i32> {
            s.split(',').filter(|x| !x.is_empty()).map(|x| x.trim().parse().unwrap()).collect()
        };
        let p = parse(a.strip_prefix("P:").unwrap());
        let g = parse(b);
        let rs = p.len();
        let mut t = p;
        t.extend(g);
        out.push((t, rs));
    }
    Ok(out)
}

pub fn save(label: &str, d: usize, seqs: &[Seq]) -> io::Result<()> {
    let mut b: Vec<u8> = Vec::new();
    let w32 = |b: &mut Vec<u8>, x: u32| b.extend_from_slice(&x.to_le_bytes());
    w32(&mut b, MAGIC);
    w32(&mut b, seqs.len() as u32);
    w32(&mut b, d as u32);
    for s in seqs {
        w32(&mut b, s.toks.len() as u32);
        w32(&mut b, s.rs as u32);
        for &x in &s.toks { b.extend_from_slice(&x.to_le_bytes()); }
        for &x in &s.g { b.extend_from_slice(&x.to_le_bytes()); }
        for &x in &s.margin { b.extend_from_slice(&x.to_le_bytes()); }
        for r in &s.top { for &(i, l) in r { b.extend_from_slice(&i.to_le_bytes()); b.extend_from_slice(&l.to_le_bytes()); } }
        for &x in &s.h { b.extend_from_slice(&x.to_le_bytes()); }
    }
    let p = cache_path(label);
    std::fs::create_dir_all(p.parent().unwrap())?;
    std::fs::write(p, b)
}

pub fn load(label: &str) -> io::Result<(usize, Vec<Seq>)> {
    let b = std::fs::read(cache_path(label))?;
    let mut o = 0usize;
    let r32 = |o: &mut usize| { let v = u32::from_le_bytes(b[*o..*o + 4].try_into().unwrap()); *o += 4; v };
    assert_eq!(r32(&mut o), MAGIC, "bad e23 cache");
    let ns = r32(&mut o) as usize;
    let d = r32(&mut o) as usize;
    let mut seqs = Vec::with_capacity(ns);
    for _ in 0..ns {
        let n = r32(&mut o) as usize;
        let rs = r32(&mut o) as usize;
        let rd_i = |o: &mut usize, k: usize| -> Vec<i32> {
            let v = (0..k).map(|i| i32::from_le_bytes(b[*o + 4 * i..*o + 4 * i + 4].try_into().unwrap())).collect();
            *o += 4 * k; v
        };
        let toks = rd_i(&mut o, n);
        let g = rd_i(&mut o, n);
        let margin: Vec<f32> = (0..n).map(|i| f32::from_le_bytes(b[o + 4 * i..o + 4 * i + 4].try_into().unwrap())).collect();
        o += 4 * n;
        let mut top = vec![[(0i32, 0f32); TOPK]; n];
        for r in top.iter_mut() {
            for e in r.iter_mut() {
                let i = i32::from_le_bytes(b[o..o + 4].try_into().unwrap());
                let l = f32::from_le_bytes(b[o + 4..o + 8].try_into().unwrap());
                *e = (i, l); o += 8;
            }
        }
        let h: Vec<u16> = (0..n * d).map(|i| u16::from_le_bytes(b[o + 2 * i..o + 2 * i + 2].try_into().unwrap())).collect();
        o += 2 * n * d;
        seqs.push(Seq { toks, rs, g, margin, top, h });
    }
    Ok((d, seqs))
}

struct HCap {
    d: usize,
    base: usize,
    h: Vec<u16>,
    caps: usize,
    // E23_FEAT: block-input features hc_mixed-<il> (first occurrence per graph) of chosen layers
    feat_slot: Vec<usize>,   // il -> slot (usize::MAX = not captured)
    seen: Vec<bool>,         // per il, reset at result_norm (graph end)
    nf: usize,
    f: Vec<u16>,             // [t][slot][i]
}

/// Copies a contiguous f32 [ne0, ne1] tensor; aborts on anything else rather than
/// read a strided or non-f32 tensor as if it were packed f32.
fn copy_f32(t: &Tensor, n_el: usize) -> Vec<f32> {
    let name = unsafe { CStr::from_ptr(t.name.as_ptr()).to_string_lossy() };
    assert!(t.typ == 0 && t.nb[0] == 4 && t.nb[1] == 4 * t.ne[0] as usize && t.ne[2] == 1 && t.ne[3] == 1
        && n_el == (t.ne[0] * t.ne[1]) as usize,
        "{name}: need contiguous f32 [d, n], got typ {} ne {:?} nb {:?}", t.typ, t.ne, t.nb);
    let mut buf = vec![0f32; n_el];
    unsafe {
        let host = IS_HOST.map_or(false, |f| !t.buffer.is_null() && f(t.buffer));
        if host {
            std::ptr::copy_nonoverlapping(t.data as *const f32, buf.as_mut_ptr(), n_el);
        } else {
            (GET_TENSOR.unwrap())(t, buf.as_mut_ptr() as *mut c_void, 0, 4 * n_el);
        }
    }
    buf
}

pub fn feat_path(label: &str) -> PathBuf {
    Path::new("target").join("research-cache").join(format!("e23_{label}.feat"))
}

/// Feature file: "FEAT", nseq, d, nf, layers[nf], then per seq: n, [n][nf][d] bf16.
pub fn save_feats(label: &str, d: usize, layers: &[usize], fs: &[Vec<u16>]) -> io::Result<()> {
    use std::io::Write as _;
    let mut w = io::BufWriter::new(std::fs::File::create(feat_path(label))?);
    for x in [0x5441_4546u32, fs.len() as u32, d as u32, layers.len() as u32] { w.write_all(&x.to_le_bytes())?; }
    for &l in layers { w.write_all(&(l as u32).to_le_bytes())?; }
    for f in fs {
        w.write_all(&((f.len() / (d * layers.len())) as u32).to_le_bytes())?;
        let bytes: Vec<u8> = f.iter().flat_map(|x| x.to_le_bytes()).collect();
        w.write_all(&bytes)?;
    }
    Ok(())
}

pub fn load_feats(label: &str) -> io::Result<(Vec<usize>, Vec<Vec<u16>>)> {
    let b = std::fs::read(feat_path(label))?;
    let r = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
    assert_eq!(r(0), 0x5441_4546, "bad feat magic");
    let (ns, d, nf) = (r(4), r(8), r(12));
    let layers: Vec<usize> = (0..nf).map(|i| r(16 + 4 * i)).collect();
    let mut o = 16 + 4 * nf;
    let mut out = Vec::with_capacity(ns);
    for _ in 0..ns {
        let n = r(o); o += 4;
        let k = n * nf * d;
        out.push(b[o..o + 2 * k].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect());
        o += 2 * k;
    }
    Ok((layers, out))
}

static mut DUMP_NAMES: bool = false;
static mut IS_HOST: Option<unsafe extern "C" fn(*mut c_void) -> bool> = None;
static mut GET_TENSOR: Option<unsafe extern "C" fn(*const Tensor, *mut c_void, usize, usize)> = None;

unsafe extern "C" fn hcb(t: *mut Tensor, ask: bool, ud: *mut c_void) -> bool {
    let t = &*t;
    let name = CStr::from_ptr(t.name.as_ptr()).to_string_lossy();
    if DUMP_NAMES && ask {
        eprintln!("CBNAME {name} {:?} nb {:?} typ {}", &t.ne[..4], &t.nb[..4], t.typ);
    }
    let c = &mut *(ud as *mut HCap);
    if c.nf > 0 {
        if let Some(il) = name.strip_prefix("hc_mixed-").and_then(|x| x.parse::<usize>().ok()) {
            if il < c.feat_slot.len() && c.feat_slot[il] != usize::MAX && !c.seen[il] {
                if ask { return true; }
                c.seen[il] = true;
                let d = t.ne[0] as usize;
                let n = t.ne[1] as usize;
                let buf = copy_f32(t, d * n);
                let need = (c.base + n) * c.nf * d;
                if c.f.len() < need { c.f.resize(need, 0); }
                let sl = c.feat_slot[il];
                for j in 0..n {
                    let o = ((c.base + j) * c.nf + sl) * d;
                    for i in 0..d { c.f[o + i] = bf16(buf[j * d + i]); }
                }
                return true;
            }
        }
    }
    if name != "result_norm" { return !ask; }
    if ask { return true; }
    for s in c.seen.iter_mut() { *s = false; }
    assert_eq!(t.typ, 0, "result_norm not f32");
    let d = t.ne[0] as usize;
    let n = t.ne[1] as usize;
    c.d = d;
    let buf = copy_f32(t, d * n);
    let need = (c.base + n) * d;
    if c.h.len() < need { c.h.resize(need, 0); }
    for (i, &x) in buf.iter().enumerate() { c.h[c.base * d + i] = bf16(x); }
    c.caps += 1;
    true
}

pub fn capture(llama_dir: &str, model: &str, seqs_txt: &str, label: &str) -> io::Result<()> {
    let input = read_seqs_txt(seqs_txt)?;
    let gpu = std::env::var("E23_GPU").map_or(false, |v| v == "1");
    let nth: i32 = std::env::var("E23_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let mut out: Vec<Seq> = Vec::with_capacity(input.len());
    let mut d_model = 0usize;
    unsafe {
        SetDllDirectoryW(wide(llama_dir).as_ptr());
        let ggml = LoadLibraryW(wide(&format!("{llama_dir}\\ggml.dll")).as_ptr());
        let base = LoadLibraryW(wide(&format!("{llama_dir}\\ggml-base.dll")).as_ptr());
        let llama = LoadLibraryW(wide(&format!("{llama_dir}\\llama.dll")).as_ptr());
        assert!(!ggml.is_null() && !base.is_null() && !llama.is_null(), "dll load failed");
        let _ = GetProcAddress;
        let backend_load: unsafe extern "C" fn(*const c_char) -> *mut c_void = sym(ggml, "ggml_backend_load");
        let cpu = CString::new(format!("{llama_dir}\\ggml-cpu-zen4.dll")).unwrap();
        assert!(!backend_load(cpu.as_ptr()).is_null(), "cpu backend load failed");
        if gpu {
            let vk = CString::new(format!("{llama_dir}\\ggml-vulkan.dll")).unwrap();
            assert!(!backend_load(vk.as_ptr()).is_null(), "vulkan backend load failed");
        }
        DUMP_NAMES = std::env::var("E23_NAMES").map_or(false, |v| v == "1");
        IS_HOST = Some(sym(base, "ggml_backend_buffer_is_host"));
        GET_TENSOR = Some(sym(base, "ggml_backend_tensor_get"));
        let model_default_params: unsafe extern "C" fn() -> ModelParams = sym(llama, "llama_model_default_params");
        let context_default_params: unsafe extern "C" fn() -> CtxParams = sym(llama, "llama_context_default_params");
        let backend_init: unsafe extern "C" fn() = sym(llama, "llama_backend_init");
        let load_model: unsafe extern "C" fn(*const c_char, ModelParams) -> *mut c_void = sym(llama, "llama_model_load_from_file");
        let init_ctx: unsafe extern "C" fn(*mut c_void, CtxParams) -> *mut c_void = sym(llama, "llama_init_from_model");
        let get_vocab: unsafe extern "C" fn(*const c_void) -> *const c_void = sym(llama, "llama_model_get_vocab");
        let n_tokens_v: unsafe extern "C" fn(*const c_void) -> i32 = sym(llama, "llama_vocab_n_tokens");
        let decode: unsafe extern "C" fn(*mut c_void, Batch) -> i32 = sym(llama, "llama_decode");
        let get_memory: unsafe extern "C" fn(*const c_void) -> *mut c_void = sym(llama, "llama_get_memory");
        let memory_clear: unsafe extern "C" fn(*mut c_void, bool) = sym(llama, "llama_memory_clear");
        let logits_ith: unsafe extern "C" fn(*mut c_void, i32) -> *mut f32 = sym(llama, "llama_get_logits_ith");
        let is_eog: unsafe extern "C" fn(*const c_void, i32) -> bool = sym(llama, "llama_vocab_is_eog");
        // E23_GEN=<max_new>: ignore the file's response; greedy-generate it one token per decode (n=1),
        // capturing at the same time, so the text follows the captured argmax exactly.
        let gen_max: usize = std::env::var("E23_GEN").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        backend_init();

        let mut no_dev: [*mut c_void; 1] = [std::ptr::null_mut()];
        let mut mp = model_default_params();
        let ovr_pat = CString::new("per_layer_token_embd").unwrap();
        // tensor_buft_overrides {pattern, buft} + null terminator; buft = CPU buffer type
        let mut ovr: [(*const c_char, *mut c_void); 2] = [(std::ptr::null(), std::ptr::null_mut()); 2];
        if gpu {
            let dev_by_type: unsafe extern "C" fn(i32) -> *mut c_void = sym(ggml, "ggml_backend_dev_by_type");
            let dev_buft: unsafe extern "C" fn(*mut c_void) -> *mut c_void = sym(base, "ggml_backend_dev_buffer_type");
            let cpu_dev = dev_by_type(0);
            assert!(!cpu_dev.is_null());
            ovr[0] = (ovr_pat.as_ptr(), dev_buft(cpu_dev));
            mp.overrides = ovr.as_ptr() as *const c_void;
            mp.n_gpu_layers = 999;
        } else {
            mp.devices = no_dev.as_mut_ptr();
            mp.n_gpu_layers = 0;
        }
        let mpath = CString::new(model).unwrap();
        let t0 = Instant::now();
        let m = load_model(mpath.as_ptr(), mp);
        assert!(!m.is_null(), "model load failed");
        let vocab = get_vocab(m);
        let nv = n_tokens_v(vocab) as usize;
        eprintln!("model loaded in {:.1}s, vocab {nv}, gpu {gpu}", t0.elapsed().as_secs_f64());

        let max_t = input.iter().map(|(t, rs)| if gen_max > 0 { rs + gen_max } else { t.len() }).max().unwrap();
        let feat_layers: Vec<usize> = std::env::var("E23_FEAT").ok().map_or(Vec::new(), |v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect());
        let mut feat_slot = vec![usize::MAX; 256];
        for (k, &l) in feat_layers.iter().enumerate() { feat_slot[l] = k; }
        let mut cap = Box::new(HCap { d: 0, base: 0, h: Vec::new(), caps: 0, feat_slot, seen: vec![false; 256], nf: feat_layers.len(), f: Vec::new() });
        let mut feats_out: Vec<Vec<u16>> = Vec::new();
        let mut cp = context_default_params();
        cp.n_ctx = (max_t as u32 + 64).next_power_of_two().max(1024);
        cp.n_batch = 512;
        cp.n_ubatch = 512;
        cp.n_threads = nth;
        cp.n_threads_batch = nth;
        cp.cb_eval = Some(hcb);
        cp.cb_eval_user_data = &mut *cap as *mut HCap as *mut c_void;
        let ctx = init_ctx(m, cp);
        assert!(!ctx.is_null(), "context init failed");

        let t1 = Instant::now();
        let mut ntot = 0usize;
        for (si, (toks, rs)) in input.iter().enumerate() {
            memory_clear(get_memory(ctx), true);
            cap.h.clear();
            cap.f.clear();
            let (mut toks_m, n_goal) = if gen_max > 0 { (toks[..*rs].to_vec(), rs + gen_max) } else { (toks.clone(), toks.len()) };
            let mut g: Vec<i32> = Vec::new();
            let mut margin: Vec<f32> = Vec::new();
            let mut top: Vec<[(i32, f32); TOPK]> = Vec::new();
            let mut off = 0;
            loop {
                let n_have = toks_m.len();
                if off >= n_have {
                    if gen_max == 0 { break; }
                    let nxt = g[n_have - 1];
                    if n_have >= n_goal || is_eog(vocab, nxt) { break; }
                    toks_m.push(nxt);
                    continue;
                }
                let n = (n_have - off).min(512);
                g.resize(off + n, 0);
                margin.resize(off + n, 0.0);
                top.resize(off + n, [(0i32, 0f32); TOPK]);
                cap.base = off;
                let mut pos: Vec<i32> = (off as i32..(off + n) as i32).collect();
                let mut nsq: Vec<i32> = vec![1; n];
                let mut sq0: i32 = 0;
                let mut sqp: Vec<*mut i32> = vec![&mut sq0 as *mut i32; n];
                let mut lg: Vec<i8> = vec![1; n];
                let b = Batch {
                    n_tokens: n as i32,
                    token: toks_m.as_mut_ptr().add(off),
                    embd: std::ptr::null_mut(),
                    pos: pos.as_mut_ptr(),
                    n_seq_id: nsq.as_mut_ptr(),
                    seq_id: sqp.as_mut_ptr(),
                    logits: lg.as_mut_ptr(),
                };
                assert_eq!(decode(ctx, b), 0, "decode failed");
                let rows: Vec<usize> = (0..n).map(|j| logits_ith(ctx, j as i32) as usize).collect();
                let res: Vec<(i32, f32, [(i32, f32); TOPK])> = rows
                    .par_iter()
                    .map(|&p| {
                        let l = std::slice::from_raw_parts(p as *const f32, nv);
                        let mut best = [(0i32, f32::NEG_INFINITY); TOPK];
                        for (i, &x) in l.iter().enumerate() {
                            if x > best[TOPK - 1].1 {
                                let mut k = TOPK - 1;
                                while k > 0 && best[k - 1].1 < x { best[k] = best[k - 1]; k -= 1; }
                                best[k] = (i as i32, x);
                            }
                        }
                        (best[0].0, best[0].1 - best[1].1, best)
                    })
                    .collect();
                for (j, (a, mg, tp)) in res.into_iter().enumerate() {
                    g[off + j] = a;
                    margin[off + j] = mg;
                    top[off + j] = tp;
                }
                off += n;
            }
            let d = cap.d;
            d_model = d;
            let n_tot = toks_m.len();
            assert_eq!(cap.h.len(), n_tot * d, "hidden capture size");
            ntot += n_tot;
            if cap.nf > 0 {
                assert_eq!(cap.f.len(), n_tot * cap.nf * d, "feature capture size (layer names?)");
                feats_out.push(std::mem::take(&mut cap.f));
            }
            out.push(Seq { toks: toks_m, rs: *rs, g, margin, top, h: std::mem::take(&mut cap.h) });
            if si % 16 == 15 || si + 1 == input.len() {
                let s = t1.elapsed().as_secs_f64();
                eprintln!("  {}/{} seqs, {ntot} tok, {:.0} tok/s", si + 1, input.len(), ntot as f64 / s);
            }
        }
        println!("== e23 capture {label}: {} seqs, {ntot} tokens, d {d_model}, {:.1}s, gpu {gpu}, feats {feat_layers:?}", input.len(), t1.elapsed().as_secs_f64());
        if !feat_layers.is_empty() { save_feats(label, d_model, &feat_layers, &feats_out)?; }
    }
    save(label, d_model, &out)?;
    analyze(label)
}

// ---------------------------------------------------------------- analysis

/// Pass bytes for Qwen4 (E22): 2.58 GB + 0.647 GB * u(N), u from own text.
pub fn pass_gb(n: usize) -> f64 {
    let u = match n { 1 => 1.0, 2 => 1.57, 3 => 2.04, 4 => 2.47, 5 => 2.85, 6 => 3.20, 7 => 3.52,
        8 => 3.84, 9 => 4.12, 10 => 4.40, 11 => 4.66, 12 => 4.92, 16 => 5.81, _ => 5.81 + (n as f64 - 16.0) * 0.16 };
    2.58 + 0.647 * u
}

/// A drafter proposes up to `k` tokens after context x[0..=t].
pub trait Drafter: Sync {
    fn name(&self) -> String;
    fn draft(&self, si: usize, x: &[i32], t: usize, k: usize) -> Vec<i32>;
}

/// Longest-suffix match in the sequence's own context (most recent occurrence).
pub struct CtxLookup { pub min_m: usize, pub max_m: usize }
impl Drafter for CtxLookup {
    fn name(&self) -> String { format!("ctx-lookup m>={} (<= {})", self.min_m, self.max_m) }
    fn draft(&self, _si: usize, x: &[i32], t: usize, k: usize) -> Vec<i32> {
        // find j < t with x[j-m+1..=j] == x[t-m+1..=t], largest m, then most recent j
        let mut best: Option<(usize, usize)> = None; // (m, j)
        for j in (0..t).rev() {
            let mut m = 0;
            while m < self.max_m && m <= j && x[j - m] == x[t - m] { m += 1; }
            if m >= self.min_m && best.map_or(true, |(bm, _)| m > bm) {
                best = Some((m, j));
                if m == self.max_m { break; }
            }
        }
        match best {
            Some((_, j)) => x[j + 1..(j + 1 + k).min(t + 1)].to_vec(),
            None => Vec::new(),
        }
    }
}

/// Result of a greedy decode simulated with chain drafts of length N-1.
pub struct Sim { pub passes: usize, pub produced: usize, pub hist: Vec<usize>, pub off_path: usize }

pub fn simulate(seqs: &[Seq], dr: &dyn Drafter, n: usize) -> Sim {
    let k = n - 1;
    let per: Vec<(usize, usize, Vec<usize>, usize)> = seqs
        .par_iter()
        .enumerate()
        .map(|(si, s)| {
            let x = &s.toks;
            let tn = x.len();
            let mut hist = vec![0usize; n];
            let (mut passes, mut produced, mut off) = (0, 0, 0);
            // the pass at t holds x[t]; the first response token is predicted at t = rs-1
            let mut t = s.rs.max(1) - 1;
            while t + 1 < tn {
                let d = if k > 0 { dr.draft(si, x, t, k) } else { Vec::new() };
                let mut a = 0;
                while a < d.len() && t + 1 + a < tn {
                    // draft d[a] is for position t+1+a; the target emits g[t+a]
                    let on_path = x[t + 1 + a] == s.g[t + a];
                    if !on_path { off += 1; break; }
                    if d[a] != s.g[t + a] { break; }
                    a += 1;
                }
                hist[a] += 1;
                passes += 1;
                let adv = (a + 1).min(tn - 1 - t);
                produced += adv;
                t += adv;
            }
            (passes, produced, hist, off)
        })
        .collect();
    let mut s = Sim { passes: 0, produced: 0, hist: vec![0; n], off_path: 0 };
    for (p, q, h, o) in per {
        s.passes += p; s.produced += q; s.off_path += o;
        for (i, v) in h.into_iter().enumerate() { s.hist[i] += v; }
    }
    s
}

pub fn report(seqs: &[Seq], dr: &dyn Drafter, ns: &[usize]) {
    println!("-- drafter: {}", dr.name());
    for &n in ns {
        let s = simulate(seqs, dr, n);
        let e = s.produced as f64 / s.passes as f64;
        let pass = pass_gb(n);
        let tps = e * 62.7 / pass;
        let acc1 = 1.0 - s.hist[0] as f64 / s.passes as f64;
        println!("   N={n:2}  E {e:5.3}  P(>=1 accepted) {acc1:.3}  Pass {pass:5.2} GB  -> {tps:5.1} tok/s   off-path {}", s.off_path);
    }
}

pub fn analyze(label: &str) -> io::Result<()> {
    let (d, seqs) = load(label)?;
    let resp: usize = seqs.iter().map(|s| s.toks.len() - s.rs).sum();
    // on-path: does the text follow the CPU greedy argmax?
    let (mut on, mut tot) = (0usize, 0usize);
    let mut mg: Vec<f32> = Vec::new();
    for s in &seqs {
        for t in s.rs.max(1) - 1..s.toks.len() - 1 {
            tot += 1;
            if s.toks[t + 1] == s.g[t] { on += 1; }
            mg.push(s.margin[t]);
        }
    }
    mg.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |p: f64| mg[((mg.len() - 1) as f64 * p) as usize];
    let frac = |th: f32| mg.iter().filter(|&&m| m > th).count() as f64 / mg.len() as f64;
    println!("== e23 analysis {label}: {} seqs, {resp} response tokens, d {d}", seqs.len());
    println!("   text follows CPU argmax: {on}/{tot} = {:.4}", on as f64 / tot as f64);
    println!("   greedy top1-top2 logit margin q10 {:.2} q50 {:.2} q90 {:.2};  >1 {:.2}  >2 {:.2}  >4 {:.2}",
        q(0.1), q(0.5), q(0.9), frac(1.0), frac(2.0), frac(4.0));
    // where does the GPU-greedy text leave the CPU argmax?
    let mut gaps: Vec<f32> = Vec::new();
    let mut rel: Vec<usize> = Vec::new();
    let mut not_top8 = 0usize;
    for s in &seqs {
        for t in s.rs.max(1) - 1..s.toks.len() - 1 {
            if s.toks[t + 1] != s.g[t] {
                rel.push(t + 1 - s.rs);
                match s.top[t].iter().find(|e| e.0 == s.toks[t + 1]) {
                    Some(e) => gaps.push(s.top[t][0].1 - e.1),
                    None => not_top8 += 1,
                }
            }
        }
    }
    gaps.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if !gaps.is_empty() {
        let qg = |p: f64| gaps[((gaps.len() - 1) as f64 * p) as usize];
        println!("   off-argmax text tokens: {} (not in CPU top-8: {not_top8}); CPU logit gap argmax-text q10 {:.3} q50 {:.3} q90 {:.3} max {:.3}",
            rel.len(), qg(0.1), qg(0.5), qg(0.9), gaps[gaps.len() - 1]);
        println!("   first offsets in response: {:?}", &rel[..rel.len().min(24)]);
    }
    let ns = [1usize, 2, 4, 6, 8, 12, 16];
    for (mn, mx) in [(1, 8), (2, 8), (3, 16)] {
        report(&seqs, &CtxLookup { min_m: mn, max_m: mx }, &ns);
    }
    println!("   (no drafter: N=1 -> {:.1} tok/s)", 62.7 / pass_gb(1));
    io::stdout().flush()
}
