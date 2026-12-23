//! E22: MoE routing locality u(N), measured directly (not from timing).
//!
//! Loads a prebuilt llama.cpp (llama.dll, CPU backend only) through its C API,
//! hooks `cb_eval` and captures, for every token and every MoE layer,
//! the router softmax `ffn_moe_probs-<il>` and the selected experts `ffn_moe_topk-<il>`.
//! Routing is causal per token, so one prefill pass over a text gives the exact
//! expert set each position would use in a verify pass of any width N.
//!
//! u(N) = mean over windows of N consecutive tokens and over layers of
//!        |union of selected experts| / n_used   (u(1) = 1).
//! Bytes model (Qwen4-35B-A3B UD-Q4_K_M): Pass(N) = 2.58 GB + 0.647 GB * u(N).
//!
//! Usage: research e22route <llama_dir> <model.gguf> <text1> [text2 ...]

#![allow(unsafe_op_in_unsafe_fn, non_camel_case_types, static_mut_refs)]

use std::ffi::{c_char, c_void, CStr, CString};
use std::io::{self, Write};
use std::path::Path;
use std::time::Instant;

const TOPN: usize = 16; // stored per token per layer (ids + probs)
const MAXL: usize = 64;

#[link(name = "kernel32")]
unsafe extern "system" {
    pub(crate) fn LoadLibraryW(p: *const u16) -> *mut c_void;
    pub(crate) fn GetProcAddress(h: *mut c_void, n: *const c_char) -> *mut c_void;
    pub(crate) fn SetDllDirectoryW(p: *const u16) -> i32;
}

pub(crate) fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

pub(crate) unsafe fn sym<T: Copy>(lib: *mut c_void, name: &str) -> T {
    let c = CString::new(name).unwrap();
    let p = GetProcAddress(lib, c.as_ptr());
    assert!(!p.is_null(), "missing symbol {name}");
    std::mem::transmute_copy(&p)
}

#[repr(C)]
pub(crate) struct Tensor {
    pub(crate) typ: i32,
    pub(crate) buffer: *mut c_void,
    pub(crate) ne: [i64; 4],
    pub(crate) nb: [usize; 4],
    pub(crate) op: i32,
    pub(crate) op_params: [i32; 16],
    pub(crate) flags: i32,
    pub(crate) src: [*mut Tensor; 10],
    pub(crate) view_src: *mut Tensor,
    pub(crate) view_offs: usize,
    pub(crate) data: *mut c_void,
    pub(crate) name: [c_char; 64],
    pub(crate) extra: *mut c_void,
    pub(crate) padding: [u8; 8],
}

#[repr(C)]
pub(crate) struct ModelParams {
    pub(crate) devices: *mut *mut c_void,
    pub(crate) overrides: *const c_void,
    pub(crate) n_gpu_layers: i32,
    pub(crate) rest: [u8; 1024],
}

pub(crate) type EvalCb = unsafe extern "C" fn(*mut Tensor, bool, *mut c_void) -> bool;

#[repr(C)]
pub(crate) struct CtxParams {
    pub(crate) n_ctx: u32,
    pub(crate) n_batch: u32,
    pub(crate) n_ubatch: u32,
    pub(crate) n_seq_max: u32,
    pub(crate) n_rs_seq: u32,
    pub(crate) n_outputs_max: u32,
    pub(crate) n_outputs_max_per_seq: u32,
    pub(crate) n_threads: i32,
    pub(crate) n_threads_batch: i32,
    pub(crate) enums: [i32; 5],
    pub(crate) floats: [f32; 6],
    pub(crate) yarn_orig_ctx: u32,
    pub(crate) cb_eval: Option<EvalCb>,
    pub(crate) cb_eval_user_data: *mut c_void,
    pub(crate) rest: [u8; 1024],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Batch {
    pub(crate) n_tokens: i32,
    pub(crate) token: *mut i32,
    pub(crate) embd: *mut f32,
    pub(crate) pos: *mut i32,
    pub(crate) n_seq_id: *mut i32,
    pub(crate) seq_id: *mut *mut i32,
    pub(crate) logits: *mut i8,
}

struct Api {
    model_default_params: unsafe extern "C" fn() -> ModelParams,
    context_default_params: unsafe extern "C" fn() -> CtxParams,
    backend_init: unsafe extern "C" fn(),
    load_model: unsafe extern "C" fn(*const c_char, ModelParams) -> *mut c_void,
    init_ctx: unsafe extern "C" fn(*mut c_void, CtxParams) -> *mut c_void,
    get_vocab: unsafe extern "C" fn(*const c_void) -> *const c_void,
    tokenize: unsafe extern "C" fn(*const c_void, *const c_char, i32, *mut i32, i32, bool, bool) -> i32,
    batch_get_one: unsafe extern "C" fn(*mut i32, i32) -> Batch,
    decode: unsafe extern "C" fn(*mut c_void, Batch) -> i32,
    get_memory: unsafe extern "C" fn(*const c_void) -> *mut c_void,
    memory_clear: unsafe extern "C" fn(*mut c_void, bool),
    buffer_is_host: unsafe extern "C" fn(*mut c_void) -> bool,
}

/// Capture state shared with the eval callback.
struct Cap {
    base: usize,     // global token index of the current ubatch start
    cur_n: usize,    // tokens in the current ubatch
    short_caps: usize, // captures with fewer rows than the ubatch
    n_used: usize,   // experts per token (from topk ne0)
    top: Vec<[(u8, f32); TOPN]>, // [tok * MAXL + il]
    sel: Vec<u64x4>, // selected set from ffn_moe_topk, [tok * MAXL + il]
    max_il: usize,
    n_probs: usize,
    n_topk: usize,
    non_host: usize,
}

type u64x4 = [u64; 4];

static mut API_IS_HOST: Option<unsafe extern "C" fn(*mut c_void) -> bool> = None;

fn parse_layer(name: &str, prefix: &str) -> Option<usize> {
    let rest = name.strip_prefix(prefix)?;
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    rest.parse().ok()
}

unsafe extern "C" fn eval_cb(t: *mut Tensor, ask: bool, ud: *mut c_void) -> bool {
    let t = &*t;
    let name = CStr::from_ptr(t.name.as_ptr()).to_string_lossy();
    let probs_l = parse_layer(&name, "ffn_moe_probs-");
    let topk_l = parse_layer(&name, "ffn_moe_topk-");
    if ask {
        return probs_l.is_some() || topk_l.is_some();
    }
    let cap = &mut *(ud as *mut Cap);
    let host = API_IS_HOST.map_or(false, |f| !t.buffer.is_null() && f(t.buffer));
    if !host {
        cap.non_host += 1;
        return true;
    }
    let n_tok = t.ne[1] as usize;
    if n_tok != cap.cur_n { cap.short_caps += 1; }
    let base = t.data as *const u8;
    if let Some(il) = probs_l {
        assert_eq!(t.typ, 0, "probs not f32");
        let ne0 = t.ne[0] as usize;
        for j in 0..n_tok {
            let col = std::slice::from_raw_parts(base.add(j * t.nb[1]) as *const f32, ne0);
            let mut idx: Vec<usize> = (0..ne0).collect();
            idx.select_nth_unstable_by(TOPN, |&a, &b| col[b].partial_cmp(&col[a]).unwrap());
            let mut best: Vec<usize> = idx[..TOPN].to_vec();
            best.sort_by(|&a, &b| col[b].partial_cmp(&col[a]).unwrap());
            let g = (cap.base + j) * MAXL + il;
            for (k, &e) in best.iter().enumerate() {
                cap.top[g][k] = (e as u8, col[e]);
            }
        }
        cap.max_il = cap.max_il.max(il);
        cap.n_probs += 1;
    }
    if let Some(il) = topk_l {
        assert_eq!(t.typ, 26, "topk not i32");
        cap.n_used = t.ne[0] as usize;
        for j in 0..n_tok {
            let mut s = [0u64; 4];
            for k in 0..cap.n_used {
                let e = *(base.add(k * t.nb[0] + j * t.nb[1]) as *const i32) as usize;
                s[e >> 6] |= 1u64 << (e & 63);
            }
            cap.sel[(cap.base + j) * MAXL + il] = s;
        }
        cap.n_topk += 1;
    }
    true
}

fn popc(s: &u64x4) -> u32 {
    s.iter().map(|w| w.count_ones()).sum()
}

pub(crate) fn alpha_for(e_req: f64, n: usize) -> Option<f64> {
    // chain of n verify positions: E = (1 - a^n) / (1 - a)
    if e_req > n as f64 {
        return None;
    }
    let (mut lo, mut hi) = (0.0f64, 0.999999f64);
    for _ in 0..80 {
        let a = 0.5 * (lo + hi);
        let e = (1.0 - a.powi(n as i32)) / (1.0 - a);
        if e < e_req { lo = a } else { hi = a }
    }
    Some(0.5 * (lo + hi))
}

pub fn run(llama_dir: &str, model: &str, texts: &[String]) -> io::Result<()> {
    unsafe {
        SetDllDirectoryW(wide(llama_dir).as_ptr());
        let ggml = LoadLibraryW(wide(&format!("{llama_dir}\\ggml.dll")).as_ptr());
        let base = LoadLibraryW(wide(&format!("{llama_dir}\\ggml-base.dll")).as_ptr());
        let llama = LoadLibraryW(wide(&format!("{llama_dir}\\llama.dll")).as_ptr());
        assert!(!ggml.is_null() && !base.is_null() && !llama.is_null(), "dll load failed");
        let backend_load: unsafe extern "C" fn(*const c_char) -> *mut c_void = sym(ggml, "ggml_backend_load");
        let cpu = CString::new(format!("{llama_dir}\\ggml-cpu-zen4.dll")).unwrap();
        assert!(!backend_load(cpu.as_ptr()).is_null(), "cpu backend load failed");
        let api = Api {
            model_default_params: sym(llama, "llama_model_default_params"),
            context_default_params: sym(llama, "llama_context_default_params"),
            backend_init: sym(llama, "llama_backend_init"),
            load_model: sym(llama, "llama_model_load_from_file"),
            init_ctx: sym(llama, "llama_init_from_model"),
            get_vocab: sym(llama, "llama_model_get_vocab"),
            tokenize: sym(llama, "llama_tokenize"),
            batch_get_one: sym(llama, "llama_batch_get_one"),
            decode: sym(llama, "llama_decode"),
            get_memory: sym(llama, "llama_get_memory"),
            memory_clear: sym(llama, "llama_memory_clear"),
            buffer_is_host: sym(base, "ggml_backend_buffer_is_host"),
        };
        API_IS_HOST = Some(api.buffer_is_host);
        (api.backend_init)();

        let mut no_dev: [*mut c_void; 1] = [std::ptr::null_mut()];
        let mut mp = (api.model_default_params)();
        mp.devices = no_dev.as_mut_ptr();
        mp.n_gpu_layers = 0;
        let mpath = CString::new(model).unwrap();
        let t0 = Instant::now();
        let m = (api.load_model)(mpath.as_ptr(), mp);
        assert!(!m.is_null(), "model load failed");
        eprintln!("model loaded in {:.1}s", t0.elapsed().as_secs_f64());
        let vocab = (api.get_vocab)(m);

        // tokenize all texts first, to size the capture buffers
        let mut toks_all: Vec<(String, Vec<i32>)> = Vec::new();
        for tp in texts {
            let txt = std::fs::read_to_string(tp)?;
            let c = CString::new(txt.clone()).unwrap();
            let mut buf = vec![0i32; txt.len() + 16];
            let n = (api.tokenize)(vocab, c.as_ptr(), txt.len() as i32, buf.as_mut_ptr(), buf.len() as i32, true, false);
            assert!(n > 0, "tokenize failed");
            buf.truncate(n as usize);
            let label = Path::new(tp).file_stem().unwrap().to_string_lossy().to_string();
            toks_all.push((label, buf));
        }
        let max_t = toks_all.iter().map(|(_, t)| t.len()).max().unwrap();

        let mut cap = Box::new(Cap {
            base: 0,
            cur_n: 0,
            short_caps: 0,
            n_used: 0,
            top: vec![[(0u8, 0f32); TOPN]; max_t * MAXL],
            sel: vec![[0u64; 4]; max_t * MAXL],
            max_il: 0,
            n_probs: 0,
            n_topk: 0,
            non_host: 0,
        });
        let mut cp = (api.context_default_params)();
        cp.n_ctx = (max_t as u32 + 512).next_power_of_two().max(4096);
        cp.n_batch = 512;
        cp.n_ubatch = 512;
        cp.n_threads = 8;
        cp.n_threads_batch = 8;
        cp.cb_eval = Some(eval_cb);
        cp.cb_eval_user_data = &mut *cap as *mut Cap as *mut c_void;
        let ctx = (api.init_ctx)(m, cp);
        assert!(!ctx.is_null(), "context init failed");

        let out_dir = Path::new("target").join("research-cache");
        std::fs::create_dir_all(&out_dir)?;
        let ns = [1usize, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32];
        let mut summary: Vec<(String, Vec<f64>)> = Vec::new();

        for (label, toks) in &toks_all {
            (api.memory_clear)((api.get_memory)(ctx), true);
            for v in cap.sel.iter_mut() { *v = [0; 4]; }
            cap.n_probs = 0;
            cap.n_topk = 0;
            cap.short_caps = 0;
            let t1 = Instant::now();
            let mut toks = toks.clone();
            let n_tot = toks.len();
            let mut off = 0;
            while off < n_tot {
                let n = (n_tot - off).min(512);
                cap.base = off;
                cap.cur_n = n;
                // explicit batch with every position marked as output, so the last
                // layer (which llama.cpp prunes to output rows) still routes all tokens
                let mut pos: Vec<i32> = (off as i32..(off + n) as i32).collect();
                let mut nsq: Vec<i32> = vec![1; n];
                let mut sq0: i32 = 0;
                let mut sqp: Vec<*mut i32> = vec![&mut sq0 as *mut i32; n];
                let mut lg: Vec<i8> = vec![1; n];
                let _ = api.batch_get_one;
                let b = Batch {
                    n_tokens: n as i32,
                    token: toks.as_mut_ptr().add(off),
                    embd: std::ptr::null_mut(),
                    pos: pos.as_mut_ptr(),
                    n_seq_id: nsq.as_mut_ptr(),
                    seq_id: sqp.as_mut_ptr(),
                    logits: lg.as_mut_ptr(),
                };
                let rc = (api.decode)(ctx, b);
                assert_eq!(rc, 0, "decode failed at {off}");
                off += n;
            }
            let secs = t1.elapsed().as_secs_f64();
            let nl = cap.max_il + 1;
            let k = cap.n_used.max(1);
            println!("== {label}: {n_tot} tokens, {nl} MoE layers, n_used {k}, prefill {secs:.1}s ({:.0} tok/s); probs caps {}, topk caps {}, non-host {}, short caps {}",
                n_tot as f64 / secs, cap.n_probs, cap.n_topk, cap.non_host, cap.short_caps);

            // consistency: topk set == top-k of probs (ties aside)
            let mut mism = 0usize;
            for t in 0..n_tot {
                for il in 0..nl {
                    let g = t * MAXL + il;
                    let mut s = [0u64; 4];
                    for j in 0..k { let e = cap.top[g][j].0 as usize; s[e >> 6] |= 1 << (e & 63); }
                    if s != cap.sel[g] { mism += 1; }
                }
            }
            println!("   topk vs top-{k}(probs) mismatches: {mism} of {}", n_tot * nl);

            // dump top-16 ids+probs for later (routing predictors)
            let mut bin: Vec<u8> = Vec::with_capacity(n_tot * nl * TOPN * 5 + 16);
            bin.extend_from_slice(&(n_tot as u32).to_le_bytes());
            bin.extend_from_slice(&(nl as u32).to_le_bytes());
            bin.extend_from_slice(&(TOPN as u32).to_le_bytes());
            bin.extend_from_slice(&(k as u32).to_le_bytes());
            for (i, &tk) in toks.iter().enumerate() {
                let _ = i;
                bin.extend_from_slice(&tk.to_le_bytes());
            }
            for t in 0..n_tot {
                for il in 0..nl {
                    for j in 0..TOPN {
                        let (e, p) = cap.top[t * MAXL + il][j];
                        bin.push(e);
                        bin.extend_from_slice(&p.to_le_bytes());
                    }
                }
            }
            std::fs::write(out_dir.join(format!("e22_route_{label}.bin")), &bin)?;

            // u(N): sliding windows, mean over layers of |union| / k
            let mut us = Vec::new();
            for &n in &ns {
                if n > n_tot { break; }
                let mut acc = 0f64;
                let mut cnt = 0usize;
                for s in 0..=(n_tot - n) {
                    for il in 0..nl {
                        let mut u = [0u64; 4];
                        for t in s..s + n {
                            let v = &cap.sel[t * MAXL + il];
                            for w in 0..4 { u[w] |= v[w]; }
                        }
                        acc += popc(&u) as f64 / k as f64;
                        cnt += 1;
                    }
                }
                us.push(acc / cnt as f64);
            }
            print!("   u(N):");
            for (i, u) in us.iter().enumerate() { print!("  N={} {:.2}", ns[i], u); }
            println!();
            print!("   random-routing u(N):");
            for &n in ns.iter().take(us.len()) {
                let ne = 256.0f64; let kk = k as f64;
                print!("  {:.2}", ne / kk * (1.0 - (1.0 - kk / ne).powi(n as i32)));
            }
            println!();

            // per-layer u(8) and adjacent-token overlap
            let n8 = 8.min(n_tot);
            let mut line = String::new();
            let mut ov_all = 0f64;
            for il in 0..nl {
                let mut acc = 0f64; let mut cnt = 0;
                for s in 0..=(n_tot - n8) {
                    let mut u = [0u64; 4];
                    for t in s..s + n8 { let v = &cap.sel[t * MAXL + il]; for w in 0..4 { u[w] |= v[w]; } }
                    acc += popc(&u) as f64 / k as f64; cnt += 1;
                }
                let mut ov = 0f64;
                for t in 1..n_tot {
                    let a = &cap.sel[t * MAXL + il]; let b = &cap.sel[(t - 1) * MAXL + il];
                    let mut i = [0u64; 4]; for w in 0..4 { i[w] = a[w] & b[w]; }
                    ov += popc(&i) as f64 / k as f64;
                }
                ov /= (n_tot - 1) as f64;
                ov_all += ov;
                line += &format!(" L{il}:{:.1}/{:.2}", acc / cnt as f64, ov);
            }
            println!("   per-layer u(8)/adjacent-overlap:{line}");
            println!("   mean adjacent-token expert overlap: {:.3} (random {:.3})", ov_all / nl as f64, k as f64 / 256.0);

            // router confidence: p_k / p_(k+1) (selection margin) quantiles
            let mut marg: Vec<f32> = Vec::with_capacity(n_tot * nl);
            let mut mass: Vec<f32> = Vec::with_capacity(n_tot * nl);
            for t in 0..n_tot { for il in 0..nl {
                let r = &cap.top[t * MAXL + il];
                marg.push((r[k - 1].1 / r[k].1.max(1e-30)).ln());
                mass.push(r[..k].iter().map(|x| x.1).sum());
            }}
            marg.sort_by(|a, b| a.partial_cmp(b).unwrap());
            mass.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let q = |v: &Vec<f32>, p: f64| v[((v.len() - 1) as f64 * p) as usize];
            println!("   ln(p{k}/p{}) q10 {:.3} q50 {:.3} q90 {:.3};  top-{k} mass q10 {:.3} q50 {:.3} q90 {:.3}",
                k + 1, q(&marg, 0.1), q(&marg, 0.5), q(&marg, 0.9), q(&mass, 0.1), q(&mass, 0.5), q(&mass, 0.9));
            summary.push((label.clone(), us));
            io::stdout().flush()?;
        }

        // bytes model and what E / alpha 50 tok/s needs
        println!("\n== Qwen4 bytes model: Pass(N) = 2.58 + 0.647*u(N) GB; 50 tok/s @ 62.7 GB/s needs Pass/E <= 1.254 GB");
        for (label, us) in &summary {
            println!("-- {label}");
            for (i, u) in us.iter().enumerate() {
                let n = ns[i];
                let pass = 2.58 + 0.647 * u;
                let e_req = pass / 1.254;
                let a = alpha_for(e_req, n).map_or("  n/a".to_string(), |a| format!("{a:.3}"));
                println!("   N={n:2}  u {u:5.2}  Pass {pass:5.2} GB  E_req {e_req:5.2}  chain alpha_req {a}");
            }
        }
    }
    Ok(())
}
