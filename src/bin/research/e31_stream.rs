//! E31: does the model have to live in RAM at all?
//!
//! One pass over the weights costs
//!
//!   t(N) = max( SSD bytes / S ,  all bytes / M ,  N * MACs / F )
//!
//! S = SSD read rate, M = RAM read rate, F = int8 MAC rate, N = rows (tokens)
//! that share the pass.  The SSD term does not depend on N, the compute term
//! grows with N, so past some N the disk is no longer what we wait for.
//!
//!   e31 hw   <file>            raw S (cache bypassed) and M
//!   e31 pack <gguf> <pack>     one-time re-layout of a Q8_0 Qwen3 model
//!   e31 run  <gguf> <pack> <ram_fraction> <N,N,..> <new tokens> [out.txt]
//!   e31 big  <file> <N,N,..>   any large file read as int8 weights
//!                              (real disk + real kernel, meaningless output)
//!
//! `run` uses one code path for every ram_fraction: 1 = all weights resident,
//! 0 = only a small ring of slots is resident and disk threads refill it.
//! Reads use FILE_FLAG_NO_BUFFERING, so the Windows file cache cannot help.

use std::alloc::{Layout, alloc_zeroed};
use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::mem::ManuallyDrop;
use std::os::windows::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use crate::e7_server::distill_prompts;
use crate::e8_engine::{QAct, QMat, SendPtr, attend, group_chunk, groups_dot, qmatmul, rmsnorm, silu_mul};
use crate::loader::gguf::scan_gguf;
use crate::model::{f16_to_f32, load_vec};
use crate::spin_pool::pool;
use crate::tokenizer::{Gpt2BpeTokenizer, render_qwen_chat_prompt};

const NO_BUFFERING: u32 = 0x2000_0000;
const PAGE: usize = 4096;
const CHUNK: usize = 1 << 20;
const MAX_POS: usize = 4096;

fn env(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d)
}

fn direct(path: &Path) -> io::Result<File> {
    OpenOptions::new().read(true).custom_flags(NO_BUFFERING).open(path)
}

/// Page-aligned zeroed memory, never freed (lives as long as the process).
fn aligned(len: usize) -> *mut u8 {
    let p = unsafe { alloc_zeroed(Layout::from_size_align(len.max(PAGE), PAGE).unwrap()) };
    assert!(!p.is_null(), "out of memory");
    p
}

fn read_at(f: &File, p: *mut u8, len: usize, off: u64) {
    let mut done = 0;
    while done < len {
        let b = unsafe { std::slice::from_raw_parts_mut(p.add(done), len - done) };
        let n = f.seek_read(b, off + done as u64).expect("disk read");
        assert!(n > 0, "unexpected end of file");
        done += n;
    }
}

#[repr(C)]
#[derive(Default)]
struct MemCounters {
    cb: u32,
    faults: u32,
    peak_ws: usize,
    rest: [usize; 7],
}
unsafe extern "system" {
    fn K32GetProcessMemoryInfo(h: isize, c: *mut MemCounters, cb: u32) -> i32;
    fn GetCurrentProcess() -> isize;
}
fn peak_mb() -> f64 {
    let mut c = MemCounters::default();
    let cb = std::mem::size_of::<MemCounters>() as u32;
    c.cb = cb;
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, cb) };
    c.peak_ws as f64 / 1e6
}

// ---------------------------------------------------------------------------
// Weight stream: pinned items stay in RAM, the rest cycle through a ring
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Item {
    off: u64,
    len: usize, // multiple of PAGE
}

struct RingState {
    q: u64,          // stream item being handed out to readers
    pos: usize,      // next byte inside it
    released: u64,   // stream items the CPU is finished with
    left: Vec<usize>, // chunks outstanding, per slot
    ready: Vec<u64>, // q + 1 once slot holds stream item q
    stop: bool,
}

struct Ring {
    st: Mutex<RingState>,
    cv: Condvar,
    slots: Vec<SendPtr<u8>>,
    order: Vec<Item>,
}

struct Weights {
    pinned: Vec<Option<SendPtr<u8>>>,
    ring: Option<Arc<Ring>>,
    readers: Vec<std::thread::JoinHandle<()>>,
    next_q: u64,
    pub resident: usize,
    pub streamed: usize,
    pub stall: f64,
}

impl Weights {
    fn new(path: &Path, items: &[Item], ram_fraction: f64, slots: usize, threads: usize) -> io::Result<Self> {
        let total: usize = items.iter().map(|i| i.len).sum();
        let f = direct(path)?;
        let mut pinned = Vec::new();
        let mut order = Vec::new();
        let (mut seen, mut resident) = (0usize, 0usize);
        for it in items {
            // spread the pinned items evenly over the pass, so that disk
            // reads for the others overlap with work on resident ones
            seen += it.len;
            if (resident + it.len) as f64 <= ram_fraction * seen as f64 + 1.0 || ram_fraction >= 1.0 {
                let p = aligned(it.len);
                read_at(&f, p, it.len, it.off);
                resident += it.len;
                pinned.push(Some(SendPtr(p)));
            } else {
                order.push(*it);
                pinned.push(None);
            }
        }
        let streamed = total - resident;
        let mut readers = Vec::new();
        let ring = if order.is_empty() {
            None
        } else {
            let sz = order.iter().map(|i| i.len).max().unwrap();
            let s = slots.min(order.len());
            resident += s * sz;
            let r = Arc::new(Ring {
                st: Mutex::new(RingState { q: 0, pos: 0, released: 0, left: vec![0; s], ready: vec![0; s], stop: false }),
                cv: Condvar::new(),
                slots: (0..s).map(|_| SendPtr(aligned(sz))).collect(),
                order,
            });
            for _ in 0..threads {
                let (r, f) = (r.clone(), direct(path)?);
                readers.push(std::thread::spawn(move || reader(&r, &f)));
            }
            Some(r)
        };
        Ok(Weights { pinned, ring, readers, next_q: 0, resident, streamed, stall: 0.0 })
    }

    /// Items must be requested in pass order; returns the item's bytes.
    fn acquire(&mut self, item: usize) -> *const u8 {
        if let Some(p) = self.pinned[item] {
            return p.0;
        }
        let r = self.ring.as_ref().unwrap();
        let slot = (self.next_q % r.slots.len() as u64) as usize;
        let t0 = Instant::now();
        let mut st = r.st.lock().unwrap();
        while st.ready[slot] != self.next_q + 1 {
            st = r.cv.wait(st).unwrap();
        }
        self.stall += t0.elapsed().as_secs_f64();
        r.slots[slot].0
    }

    fn release(&mut self, item: usize) {
        if self.pinned[item].is_none() {
            let r = self.ring.as_ref().unwrap();
            self.next_q += 1;
            r.st.lock().unwrap().released = self.next_q;
            r.cv.notify_all();
        }
    }
}

impl Drop for Weights {
    fn drop(&mut self) {
        if let Some(r) = &self.ring {
            r.st.lock().unwrap().stop = true;
            r.cv.notify_all();
        }
        for h in self.readers.drain(..) {
            let _ = h.join();
        }
    }
}

fn reader(r: &Ring, f: &File) {
    let ns = r.slots.len() as u64;
    let mut st = r.st.lock().unwrap();
    loop {
        if st.stop {
            return;
        }
        if st.q >= st.released + ns {
            st = r.cv.wait(st).unwrap();
            continue;
        }
        let q = st.q;
        let slot = (q % ns) as usize;
        let it = r.order[(q % r.order.len() as u64) as usize];
        if st.pos == 0 {
            st.left[slot] = it.len.div_ceil(CHUNK);
        }
        let pos = st.pos;
        let len = CHUNK.min(it.len - pos);
        st.pos += len;
        if st.pos == it.len {
            st.pos = 0;
            st.q += 1;
        }
        drop(st);
        read_at(f, unsafe { r.slots[slot].0.add(pos) }, len, it.off + pos as u64);
        st = r.st.lock().unwrap();
        st.left[slot] -= 1;
        if st.left[slot] == 0 {
            st.ready[slot] = q + 1;
            r.cv.notify_all();
        }
    }
}

/// A matrix view onto slot memory (never dropped, never resized).
fn view(p: *const u8, rows: usize, cols: usize) -> ManuallyDrop<QMat> {
    let (nb, ng) = (cols / 32, rows.div_ceil(16));
    let (n, m) = (ng * nb * 512, ng * nb * 16);
    unsafe {
        ManuallyDrop::new(QMat {
            rows,
            cols,
            nb,
            qs: Vec::new(),
            d: Vec::new(),
            il: Vec::from_raw_parts(p as *mut u8, n, n),
            ils: Vec::from_raw_parts(p.add(n) as *mut u16, m, m),
        })
    }
}

fn mat_bytes(rows: usize, cols: usize) -> usize {
    rows.div_ceil(16) * (cols / 32) * 544
}

// ---------------------------------------------------------------------------
// Real model (Qwen3, Q8_0)
// ---------------------------------------------------------------------------

struct Cfg {
    n_layer: usize,
    d: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    ffn: usize,
    vocab: usize,
    eps: f32,
    theta: f32,
}

impl Cfg {
    /// (rows, cols) of the four matrices of a layer, in pack order
    fn mats(&self) -> [(usize, usize); 4] {
        let (qd, kvd) = (self.nh * self.hd, self.nkv * self.hd);
        [(qd + 2 * kvd, self.d), (self.d, qd), (2 * self.ffn, self.d), (self.d, self.ffn)]
    }
    fn head_part(&self) -> usize {
        // head rows per item: about one layer's worth of bytes
        let layer: usize = self.mats().iter().map(|m| mat_bytes(m.0, m.1)).sum();
        layer / mat_bytes(16, self.d) * 16
    }
    fn items(&self) -> Vec<Item> {
        let layer: usize = self.mats().iter().map(|m| mat_bytes(m.0, m.1)).sum();
        let mut v = Vec::new();
        let mut off = 0u64;
        let mut push = |len: usize| {
            let len = len.next_multiple_of(PAGE);
            v.push(Item { off, len });
            off += len as u64;
        };
        (0..self.n_layer).for_each(|_| push(layer));
        let mut r = 0;
        while r < self.vocab {
            let n = self.head_part().min(self.vocab - r);
            push(mat_bytes(n, self.d));
            r += n;
        }
        v
    }
}

fn cfg(path: &Path) -> io::Result<(Cfg, crate::loader::gguf::GgufFileIndex)> {
    let idx = scan_gguf(path)?;
    let g = |k: &str| idx.metadata(&format!("qwen3.{k}")).unwrap_or_else(|| panic!("missing qwen3.{k}"));
    let u = |k: &str| g(k).as_u64().unwrap() as usize;
    let c = Cfg {
        n_layer: u("block_count"),
        d: u("embedding_length"),
        nh: u("attention.head_count"),
        nkv: u("attention.head_count_kv"),
        hd: u("attention.key_length"),
        ffn: u("feed_forward_length"),
        vocab: idx.tensor("token_embd.weight").unwrap().dimensions[1] as usize,
        eps: g("attention.layer_norm_rms_epsilon").as_f32().unwrap(),
        theta: g("rope.freq_base").as_f32().unwrap(),
    };
    Ok((c, idx))
}

fn pack(gguf: &Path, out: &Path) -> io::Result<()> {
    let (c, idx) = cfg(gguf)?;
    let items = c.items();
    let mut f = io::BufWriter::new(File::create(out)?);
    let mut written = 0usize;
    let put = |f: &mut dyn Write, m: &QMat| -> io::Result<usize> {
        f.write_all(&m.il)?;
        for s in &m.ils {
            f.write_all(&s.to_le_bytes())?;
        }
        Ok(m.bytes())
    };
    for l in 0..c.n_layer {
        let q = |s: &str| QMat::load(gguf, &idx, &format!("blk.{l}.{s}.weight"));
        let ms = [
            QMat::concat(vec![q("attn_q")?, q("attn_k")?, q("attn_v")?]),
            q("attn_output")?,
            QMat::concat(vec![q("ffn_gate")?, q("ffn_up")?]),
            q("ffn_down")?,
        ];
        let mut n = 0;
        for (mut m, dims) in ms.into_iter().zip(c.mats()) {
            assert_eq!((m.rows, m.cols), dims);
            m.interleave();
            n += put(&mut f, &m)?;
        }
        f.write_all(&vec![0; items[l].len - n])?;
        written += items[l].len;
    }
    let e = QMat::load(gguf, &idx, "token_embd.weight")?;
    let mut r = 0;
    for it in &items[c.n_layer..] {
        let n = c.head_part().min(c.vocab - r);
        let mut m = QMat {
            rows: n,
            cols: e.cols,
            nb: e.nb,
            qs: e.qs[r * e.cols..(r + n) * e.cols].to_vec(),
            d: e.d[r * e.nb..(r + n) * e.nb].to_vec(),
            il: Vec::new(),
            ils: Vec::new(),
        };
        m.interleave();
        let b = put(&mut f, &m)?;
        f.write_all(&vec![0; it.len - b])?;
        written += it.len;
        r += n;
    }
    f.flush()?;
    println!("packed {} items, {:.1} MB -> {}", items.len(), written as f64 / 1e6, out.display());
    Ok(())
}

struct Norms {
    attn: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    ffn: Vec<f32>,
}

struct Seq {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    len: usize,
}

struct StreamEngine {
    c: Cfg,
    norms: Vec<Norms>,
    out_norm: Vec<f32>,
    /// (sin, cos) per position and frequency
    rot: Vec<(f32, f32)>,
    /// one unbuffered handle per worker for embedding-row reads
    emb: Vec<(File, SendPtr<u8>)>,
    emb_off: u64,
    w: Weights,
    scratch: Scratch,
    matmul_s: f64,
}

#[derive(Default)]
struct Scratch {
    qa: QAct,
    y: Vec<f32>,
    att: Vec<f32>,
    act: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
}

fn timed(f: impl FnOnce()) -> f64 {
    let t0 = Instant::now();
    f();
    t0.elapsed().as_secs_f64()
}

impl StreamEngine {
    fn open(gguf: &Path, packf: &Path, frac: f64, slots: usize, threads: usize) -> io::Result<Self> {
        let (c, idx) = cfg(gguf)?;
        let items = c.items();
        let end = items.last().map(|i| i.off + i.len as u64).unwrap();
        assert_eq!(std::fs::metadata(packf)?.len(), end, "pack does not match the model");
        let norms = (0..c.n_layer)
            .map(|l| -> io::Result<Norms> {
                let v = |s: &str| load_vec(gguf, &idx, &format!("blk.{l}.{s}.weight"));
                Ok(Norms { attn: v("attn_norm")?, q: v("attn_q_norm")?, k: v("attn_k_norm")?, ffn: v("ffn_norm")? })
            })
            .collect::<io::Result<Vec<_>>>()?;
        let emb = (0..pool().threads()).map(|_| Ok((direct(gguf)?, SendPtr(aligned(4 * PAGE))))).collect::<io::Result<Vec<_>>>()?;
        let half = c.hd / 2;
        let rot = (0..MAX_POS * half)
            .map(|j| ((j / half) as f32 * c.theta.powf(-(2.0 * (j % half) as f32) / c.hd as f32)).sin_cos())
            .collect();
        Ok(StreamEngine {
            rot,
            norms,
            out_norm: load_vec(gguf, &idx, "output_norm.weight")?,
            emb,
            emb_off: idx.tensor("token_embd.weight").unwrap().data_offset,
            w: Weights::new(packf, &items, frac, slots, threads)?,
            c,
            scratch: Scratch::default(),
            matmul_s: 0.0,
        })
    }

    fn rope(&self, s: &mut [f32], pos: usize) {
        let half = self.c.hd / 2;
        let tab = &self.rot[pos * half..(pos + 1) * half];
        for i in 0..half {
            let (sn, c) = tab[i];
            let (a, b) = (s[i], s[i + half]);
            s[i] = a * c - b * sn;
            s[i + half] = a * sn + b * c;
        }
    }

    /// Embedding rows straight from disk: one small read per token.
    fn embed(&self, toks: &[usize], x: &mut [f32]) {
        let d = self.c.d;
        let rb = d / 32 * 34;
        assert!(rb <= 2 * PAGE);
        let xp = SendPtr(x.as_mut_ptr());
        let next = std::sync::atomic::AtomicUsize::new(0);
        pool().run(&|tid| {
            let xp = xp;
            let (f, buf) = &self.emb[tid];
            loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= toks.len() {
                    break;
                }
                let off = self.emb_off + (toks[i] * rb) as u64;
                let a = off / PAGE as u64 * PAGE as u64;
                let s = (off - a) as usize;
                read_at(f, buf.0, (s + rb).next_multiple_of(PAGE), a);
                let raw = unsafe { std::slice::from_raw_parts(buf.0.add(s), rb) };
                let out = unsafe { std::slice::from_raw_parts_mut(xp.0.add(i * d), d) };
                for (o, b) in out.chunks_exact_mut(32).zip(raw.chunks_exact(34)) {
                    let sc = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                    for j in 0..32 {
                        o[j] = sc * (b[2 + j] as i8) as f32;
                    }
                }
            }
        });
    }

    /// One pass over the weights for `rows` = (token, sequence).  Rows of one
    /// sequence must appear in order.  Appends K/V; returns argmax per row.
    fn forward(&mut self, rows: &[(usize, usize)], seqs: &mut [Seq]) -> Vec<usize> {
        let t = rows.len();
        let (d, nh, nkv, hd, ffn, eps) = (self.c.d, self.c.nh, self.c.nkv, self.c.hd, self.c.ffn, self.c.eps);
        let (qd, kvd, group) = (nh * hd, nkv * hd, nh / nkv);
        let scale = 1.0 / (hd as f32).sqrt();
        let mats = self.c.mats();
        let mut anc: Vec<Vec<usize>> = Vec::with_capacity(t);
        let mut last: Vec<Option<usize>> = vec![None; seqs.len()];
        for (i, &(_, s)) in rows.iter().enumerate() {
            let mut a: Vec<usize> = last[s].map_or(Vec::new(), |p| anc[p].clone());
            a.push(i);
            anc.push(a);
            last[s] = Some(i);
        }
        let toks: Vec<usize> = rows.iter().map(|r| r.0).collect();
        let mut x = vec![0.0f32; t * d];
        self.embed(&toks, &mut x);
        let Scratch { mut qa, mut y, mut att, mut act, mut q, mut k, mut v } = std::mem::take(&mut self.scratch);
        att.resize(t * qd, 0.0);
        act.resize(t * ffn, 0.0);
        q.resize(t * qd, 0.0);
        k.resize(t * kvd, 0.0);
        v.resize(t * kvd, 0.0);
        let mut mm = 0.0f64; // time inside weight matmuls
        let pl = pool();
        for l in 0..self.c.n_layer {
            let base = self.w.acquire(l);
            let mut off = 0;
            let [qkv, wo, gu, wd] = mats.map(|(r, c)| {
                let m = view(unsafe { base.add(off) }, r, c);
                off += mat_bytes(r, c);
                m
            });
            let nm = &self.norms[l];
            qa.quantize(&x, t, d, Some((&nm.attn, eps)));
            mm += timed(|| qmatmul(&qkv, &qa, &mut y));
            let w = qd + 2 * kvd;
            {
                let (qp, kp, vp) = (SendPtr(q.as_mut_ptr()), SendPtr(k.as_mut_ptr()), SendPtr(v.as_mut_ptr()));
                let (y, anc, seqs, me) = (&y, &anc, &*seqs, &*self);
                pl.par_for(t, 1, |r| {
                    let (qp, kp, vp) = (qp, kp, vp);
                    let mut tmp = vec![0.0f32; hd];
                    for i in r {
                        let pos = seqs[rows[i].1].len + anc[i].len() - 1;
                        let row = &y[i * w..(i + 1) * w];
                        let (q, k, v) = unsafe {
                            (
                                std::slice::from_raw_parts_mut(qp.0.add(i * qd), qd),
                                std::slice::from_raw_parts_mut(kp.0.add(i * kvd), kvd),
                                std::slice::from_raw_parts_mut(vp.0.add(i * kvd), kvd),
                            )
                        };
                        v.copy_from_slice(&row[qd + kvd..]);
                        for (dst, src, g) in [(q, &row[..qd], &nm.q), (k, &row[qd..qd + kvd], &nm.k)] {
                            for (o, s) in dst.chunks_exact_mut(hd).zip(src.chunks_exact(hd)) {
                                tmp.copy_from_slice(s);
                                rmsnorm(&tmp, g, eps, o);
                                me.rope(o, pos);
                            }
                        }
                    }
                });
            }
            {
                let ap = SendPtr(att.as_mut_ptr());
                let (q, k, v, anc, seqs) = (&q, &k, &v, &anc, &*seqs);
                pl.par_for(t * nh, 4, |r| {
                    let ap = ap;
                    let mut sc = Vec::new();
                    for ix in r {
                        let (i, hh) = (ix / nh, ix % nh);
                        let s = &seqs[rows[i].1];
                        let o = unsafe { std::slice::from_raw_parts_mut(ap.0.add(ix * hd), hd) };
                        let qh = &q[ix * hd..(ix + 1) * hd];
                        unsafe { attend(qh, &s.k[l], &s.v[l], s.len, k, v, &anc[i], kvd, hh / group * hd, scale, &mut sc, o) };
                    }
                });
            }
            qa.quantize(&att, t, qd, None);
            mm += timed(|| qmatmul(&wo, &qa, &mut y));
            add_rows(&mut x, &y, d);
            qa.quantize(&x, t, d, Some((&nm.ffn, eps)));
            mm += timed(|| qmatmul(&gu, &qa, &mut y));
            {
                let ap = SendPtr(act.as_mut_ptr());
                let y = &y;
                pl.par_for(t, 1, |r| {
                    let ap = ap;
                    for i in r {
                        let row = &y[i * 2 * ffn..(i + 1) * 2 * ffn];
                        unsafe { silu_mul(&row[..ffn], &row[ffn..], std::slice::from_raw_parts_mut(ap.0.add(i * ffn), ffn)) };
                    }
                });
            }
            qa.quantize(&act, t, ffn, None);
            mm += timed(|| qmatmul(&wd, &qa, &mut y));
            add_rows(&mut x, &y, d);
            self.w.release(l);
            let (sp, last, anc, k, v) = (SendPtr(seqs.as_mut_ptr()), &last, &anc, &k, &v);
            pl.par_for(last.len(), 4, |r| {
                let sp = &sp;
                for s in r {
                    let Some(e) = last[s] else { continue };
                    let q = unsafe { &mut *sp.0.add(s) };
                    for &i in &anc[e] {
                        q.k[l].extend_from_slice(&k[i * kvd..(i + 1) * kvd]);
                        q.v[l].extend_from_slice(&v[i * kvd..(i + 1) * kvd]);
                    }
                }
            });
        }
        qa.quantize(&x, t, d, Some((&self.out_norm, eps)));
        let mut best = vec![(f32::NEG_INFINITY, usize::MAX); t];
        let (part, vocab) = (self.c.head_part(), self.c.vocab);
        for (p, r0) in (0..vocab).step_by(part).enumerate() {
            let it = self.c.n_layer + p;
            let m = view(self.w.acquire(it), part.min(vocab - r0), d);
            mm += timed(|| argmax_part(&m, &qa, r0, &mut best));
            self.w.release(it);
        }
        for &(_, s) in rows {
            seqs[s].len += 1;
        }
        self.matmul_s += mm;
        self.scratch = Scratch { qa, y, att, act, q, k, v };
        best.iter().map(|b| b.1).collect()
    }
}

fn add_rows(x: &mut [f32], y: &[f32], d: usize) {
    let xp = SendPtr(x.as_mut_ptr());
    pool().par_for(x.len() / d, 8, |r| {
        let xp = xp;
        let x = unsafe { std::slice::from_raw_parts_mut(xp.0.add(r.start * d), r.len() * d) };
        x.iter_mut().zip(&y[r.start * d..r.end * d]).for_each(|(a, b)| *a += b);
    });
}

/// Fold the rows of one head part into the running argmax (lowest id wins ties).
fn argmax_part(w: &QMat, a: &QAct, r0: usize, best: &mut [(f32, usize)]) {
    let t = best.len();
    let ng = w.rows.div_ceil(16);
    let all = Mutex::new(best);
    pool().par_for(ng, group_chunk(ng), |gr| {
        let mut loc = vec![(f32::NEG_INFINITY, usize::MAX); t];
        groups_dot(w, a, gr, |ti, r, v| {
            if v > loc[ti].0 {
                loc[ti] = (v, r0 + r);
            }
        });
        let mut b = all.lock().unwrap();
        for (b, l) in b.iter_mut().zip(loc) {
            if l.0 > b.0 || (l.0 == b.0 && l.1 < b.1) {
                *b = l;
            }
        }
    });
}

fn run_model(a: &[String]) -> io::Result<()> {
    let (gguf, packf) = (PathBuf::from(&a[0]), PathBuf::from(&a[1]));
    let frac: f64 = a[2].parse().unwrap();
    let ns: Vec<usize> = a[3].split(',').map(|s| s.parse().unwrap()).collect();
    let n_new: usize = a[4].parse().unwrap();
    let (slots, threads) = (env("E31_SLOTS", 4), env("E31_IO", 8));
    let mut e = StreamEngine::open(&gguf, &packf, frac, slots, threads)?;
    let total: usize = e.c.items().iter().map(|i| i.len).sum();
    println!(
        "ram_fraction {frac}: weights {:.0} MB, held in RAM {:.0} MB, read from SSD per pass {:.0} MB",
        total as f64 / 1e6,
        e.w.resident as f64 / 1e6,
        e.w.streamed as f64 / 1e6
    );
    let tok = Gpt2BpeTokenizer::from_gguf(&scan_gguf(&gguf)?)?;
    let texts = distill_prompts(0);
    let step = texts.len() / ns.iter().max().unwrap();
    let mut log = String::new();
    for &n in &ns {
        let prompts: Vec<Vec<usize>> =
            (0..n).map(|i| tok.encode(&render_qwen_chat_prompt(&texts[i * step]))).collect::<io::Result<_>>()?;
        let mut seqs: Vec<Seq> =
            (0..n).map(|i| {
                let kv = || (0..e.c.n_layer).map(|_| Vec::with_capacity((prompts[i].len() + n_new) * e.c.nkv * e.c.hd)).collect();
                Seq { k: kv(), v: kv(), len: 0 }
            })
            .collect();
        let rows: Vec<(usize, usize)> = prompts.iter().enumerate().flat_map(|(s, p)| p.iter().map(move |&t| (t, s))).collect();
        let mut cur = vec![0usize; n];
        let t0 = Instant::now();
        for ch in rows.chunks(512) {
            let am = e.forward(ch, &mut seqs);
            for (r, m) in ch.iter().zip(am) {
                cur[r.1] = m;
            }
        }
        let tp = t0.elapsed().as_secs_f64();
        let mut outs: Vec<Vec<usize>> = cur.iter().map(|&t| vec![t]).collect();
        e.w.stall = 0.0;
        e.matmul_s = 0.0;
        let t0 = Instant::now();
        // end-of-text is ignored so that N stays constant for the timing
        for _ in 1..n_new {
            let rows: Vec<(usize, usize)> = cur.iter().enumerate().map(|(s, &t)| (t, s)).collect();
            cur = e.forward(&rows, &mut seqs);
            outs.iter_mut().zip(&cur).for_each(|(o, &t)| o.push(t));
        }
        let td = t0.elapsed().as_secs_f64();
        let np = (n_new - 1) as f64;
        println!(
            "  N={n:<4} pass {:7.1} ms | total {:7.1} tok/s | per stream {:6.2} tok/s | waiting for SSD {:4.0}% | matmul {:4.0}% | prompt {} tok at {:.0} tok/s",
            td / np * 1e3,
            n as f64 * np / td,
            np / td,
            100.0 * e.w.stall / td,
            100.0 * e.matmul_s / td,
            rows.len(),
            rows.len() as f64 / tp
        );
        for (i, o) in outs.iter().enumerate() {
            log.push_str(&format!("{} {:?}\n", i * step, o));
        }
    }
    println!("  peak process memory {:.0} MB (weights + KV + buffers)", peak_mb());
    if let Some(f) = a.get(5) {
        std::fs::write(f, log)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Hardware numbers
// ---------------------------------------------------------------------------

fn hw(path: &Path) -> io::Result<()> {
    let size = std::fs::metadata(path)?.len();
    println!("SSD reads, Windows cache bypassed, {}:", path.display());
    for (label, bs, random) in [("sequential 1 MB", 1usize << 20, false), ("sequential 4 MB", 4 << 20, false), ("random 256 KB", 256 << 10, true), ("random 4 KB", 4096, true)] {
        print!("  {label:16}");
        for th in [1usize, 4, 8, 16, 32] {
            let budget: u64 = if bs == 4096 { 400 << 20 } else { 8 << 30 };
            let count = budget / bs as u64;
            let blocks = size / bs as u64;
            let next = std::sync::atomic::AtomicU64::new(0);
            let t0 = Instant::now();
            std::thread::scope(|s| {
                for _ in 0..th {
                    s.spawn(|| {
                        let f = direct(path).unwrap();
                        let lay = Layout::from_size_align(bs, PAGE).unwrap();
                        let b = unsafe { alloc_zeroed(lay) };
                        loop {
                            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if i >= count {
                                break;
                            }
                            let j = if random { i.wrapping_mul(0x9E37_79B9_7F4A_7C15) % (blocks - 1) } else { i % (blocks - 1) };
                            read_at(&f, b, bs, j * bs as u64);
                        }
                        unsafe { std::alloc::dealloc(b, lay) };
                    });
                }
            });
            print!("  {th:>2}T {:5.2}", budget as f64 / t0.elapsed().as_secs_f64() / 1e9);
        }
        println!("  GB/s");
    }
    let n = 4usize << 30;
    let p = SendPtr(aligned(n));
    pool().run(&|t| {
        let p = p;
        let part = n / pool().threads();
        unsafe { std::ptr::write_bytes(p.0.add(t * part), 1, part) };
    });
    let mut best = 0f64;
    for _ in 0..5 {
        let t0 = Instant::now();
        pool().run(&|t| {
            let p = p;
            let part = n / pool().threads();
            std::hint::black_box(unsafe { sum(p.0.add(t * part), part) });
        });
        best = best.max(n as f64 / t0.elapsed().as_secs_f64() / 1e9);
    }
    println!("RAM read, {} threads: {best:.1} GB/s", pool().threads());
    Ok(())
}

#[target_feature(enable = "avx512f")]
unsafe fn sum(p: *const u8, n: usize) -> i64 {
    use std::arch::x86_64::*;
    unsafe {
        let mut a = [_mm512_setzero_si512(); 4];
        let mut i = 0;
        while i + 256 <= n {
            for (j, a) in a.iter_mut().enumerate() {
                *a = _mm512_add_epi64(*a, _mm512_load_si512(p.add(i + j * 64) as *const _));
            }
            i += 256;
        }
        _mm512_reduce_add_epi64(_mm512_add_epi64(_mm512_add_epi64(a[0], a[1]), _mm512_add_epi64(a[2], a[3])))
    }
}

/// Stream a large file through the int8 kernel: timing only.
fn big(path: &Path, ns: &[usize]) -> io::Result<()> {
    const COLS: usize = 4096;
    let group = mat_bytes(16, COLS);
    let len = (group * 512).next_multiple_of(PAGE);
    let rows = 16 * 512;
    let size = std::fs::metadata(path)?.len() as usize;
    let items: Vec<Item> = (0..size / len).map(|i| Item { off: (i * len) as u64, len }).collect();
    let bytes = items.len() * len;
    let (slots, threads) = (env("E31_SLOTS", 8), env("E31_IO", 8));
    let mut w = Weights::new(path, &items, 0.0, slots, threads)?;
    println!(
        "{}: {:.1} GB per pass = {:.1} G int8 weights, held in RAM {:.0} MB",
        path.display(),
        bytes as f64 / 1e9,
        (items.len() * rows * COLS) as f64 / 1e9,
        w.resident as f64 / 1e6
    );
    let mut y = Vec::new();
    for &n in ns {
        let x: Vec<f32> = (0..n * COLS).map(|i| ((i * 7919) % 255) as f32 / 255.0 - 0.5).collect();
        let mut qa = QAct::default();
        qa.quantize(&x, n, COLS, None);
        w.stall = 0.0;
        let t0 = Instant::now();
        for i in 0..items.len() {
            let m = view(w.acquire(i), rows, COLS);
            qmatmul(&m, &qa, &mut y);
            w.release(i);
        }
        let s = t0.elapsed().as_secs_f64();
        println!(
            "  N={n:<4} pass {s:6.2} s | {:6.1} rows/s | SSD {:5.2} GB/s | waiting for SSD {:3.0}%",
            n as f64 / s,
            bytes as f64 / s / 1e9,
            100.0 * w.stall / s
        );
    }
    println!("  peak process memory {:.0} MB", peak_mb());
    Ok(())
}

pub fn run(a: &[String]) -> io::Result<()> {
    match a[0].as_str() {
        "hw" => hw(Path::new(&a[1])),
        "pack" => pack(Path::new(&a[1]), Path::new(&a[2])),
        "run" => run_model(&a[1..]),
        "big" => big(Path::new(&a[1]), &a[2].split(',').map(|s| s.parse().unwrap()).collect::<Vec<_>>()),
        o => panic!("unknown e31 command {o}"),
    }
}
