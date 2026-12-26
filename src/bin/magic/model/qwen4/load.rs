//! Reads the file: which sizes the engine knows, where everything goes.

use std::io;

use super::ngram::TABLE;
use super::{BACK, BLOCK, Before, Body, DENSE, EXPERTS, Experts, Gates, Guesser, HEAD, Held, Index, Layer, Mix, Net, Ngram, POOL, Qwen4, Room, S, SCOUT, SCOUTS, SNAPS, Sizes, Turns, USED, mtp, steps};
use crate::gpu::{Acts, Answers, Buf, Far, Finder, Gpu, Loader, Mat, Pass, Pipes, Place, STRETCH, Slots, Tall, WIDEST_HEAD};
use crate::loader::gguf::GgufFileIndex;
use crate::mem;
use crate::model::{Plan, Recorded};
use crate::rows::{MAX_ROWS, WIDE_ROWS};
use crate::vision::Album;
use crate::weights::{Kind, Raw, Source, interleave_words, invalid, whole};

/// What a `qwen35` file may hold, after `qwen35.` and after `blk.N.`; anything
/// else could change what the model says.
const PLAIN_KEYS: [&str; 19] = [
    "block_count", "context_length", "embedding_length", "feed_forward_length", "nextn_predict_layers", "full_attention_interval",
    "attention.head_count", "attention.head_count_kv", "attention.key_length", "attention.value_length", "attention.layer_norm_rms_epsilon",
    "rope.dimension_sections", "rope.freq_base", "rope.dimension_count",
    "ssm.conv_kernel", "ssm.state_size", "ssm.group_count", "ssm.time_step_rank", "ssm.inner_size",
];
const PLAIN_TENSORS: [&str; 20] = [
    "attn_norm.weight", "post_attention_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
    "attn_qkv.weight", "attn_gate.weight", "ssm_a", "ssm_alpha.weight", "ssm_beta.weight", "ssm_conv1d.weight", "ssm_dt.bias", "ssm_norm.weight", "ssm_out.weight",
    "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_q_norm.weight", "attn_k_norm.weight", "attn_output.weight",
];

const GUESS_TENSORS: [&str; 4] = ["nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight", "nextn.shared_head_norm.weight"];

/// Says what in a `qwen35` file the engine does not know.
fn plain(idx: &GgufFileIndex) -> Result<(), String> {
    if let Some(k) = idx.metadata.keys().filter_map(|k| k.strip_prefix("qwen35.")).find(|k| !PLAIN_KEYS.contains(k)) {
        return Err(format!("qwen35.{k}: a setting the engine does not know"));
    }
    let number = |key: &str| idx.metadata(&format!("qwen35.{key}")).and_then(whole).unwrap_or(0);
    let layers = number("block_count").saturating_sub(number("nextn_predict_layers"));
    let known = |name: &str| match name.strip_prefix("blk.").and_then(|n| n.split_once('.')) {
        // the blocks after the last layer are the one that guesses, which has
        // a few tensors of its own
        Some((l, t)) => l.parse::<usize>().is_ok_and(|l| PLAIN_TENSORS.contains(&t) || (l >= layers && GUESS_TENSORS.contains(&t))),
        None => ["token_embd.weight", "output_norm.weight", "output.weight"].contains(&name),
    };
    match idx.tensors.iter().find(|t| !known(&t.name)) {
        Some(t) => Err(format!("{}: a tensor the engine does not know", t.name)),
        None => Ok(()),
    }
}

/// Size of the buffer in held.glsl.
const BOOK_WORDS: usize = 8 + 7 * EXPERTS;
/// Marks a place in system memory there.
const CELL: u32 = 0x10000;

impl Held {
    /// The first `slots` experts lie in `first` and `second`; in system memory
    /// the others in their order, then copies of the first ones.
    pub fn new(gpu: &Gpu, experts: usize, room: Room, (first, second): (Buf, Buf)) -> io::Result<Held> {
        // after this the CPU only reads what was counted
        let book = gpu.buffer(BOOK_WORDS as u64 * 4, Place::VramMapped)?;
        let words = book.slice::<u32>();
        words.fill(0);
        let Room { slots, copies } = room;
        for e in 0..experts {
            if e < slots {
                words[8 + e] = e as u32;
            }
            if e < copies {
                words[8 + 2 * EXPERTS + e] = (1 + experts - slots + e) as u32;
            }
            words[8 + 3 * EXPERTS + e] = if e < slots { e as u32 } else { CELL + (e - slots) as u32 };
        }
        Ok(Held { room, book, first, second })
    }
}

/// Values that the filter of a delta net sees per row.
pub fn raw_width(s: &Sizes) -> usize {
    (2 * s.nk + s.nv) * HEAD
}

pub fn supports(idx: &GgufFileIndex) -> Result<(), String> {
    if idx.architecture() == Some("qwen35") {
        plain(idx)?;
    }
    match idx.tensors.iter().find(|t| ![0, 1, 30].contains(&t.ggml_type) && Kind::of(t.ggml_type).is_none()) {
        Some(t) => Err(format!("{}: weight type {} is not supported", t.name, t.ggml_type)),
        None => Ok(()),
    }
}

/// Reads the parts a layer is made of.
pub struct Parts<'a> {
    pub up: Loader<'a>,
    pub src: &'a Source,
    s: &'a Sizes,
    /// Bytes per layer with full attention: keys or values, and one index.
    kv_bytes: u64,
    index_bytes: u64,
    /// The keys of tokens in the index lie in system memory.
    keys_outside: bool,
    /// How many of `kv_bytes` lie in GPU memory, by layers with full attention
    /// from the last on; the others lie in system memory.
    kv_near: Vec<u64>,
    /// Experts per layer that the GPU holds, if not all.
    held: Option<Room>,
}

/// Matrices of the same width, one below the other.
struct Below(Vec<Raw>);

impl Below {
    fn find(&self, mut r: usize) -> Option<(&Raw, usize)> {
        self.0.iter().find_map(|m| if r < m.rows { Some((m, r)) } else { r -= m.rows; None })
    }

    /// Weight type and bytes of row `r`.
    fn row(&self, r: usize) -> (Kind, Option<&[u8]>) {
        self.find(r).map_or((self.0[0].kind, None), |(m, r)| (m.kind, m.row(r)))
    }

    /// The weight type, if all parts have the same.
    fn kind(&self, what: &str) -> io::Result<Kind> {
        let kind = self.0[0].kind;
        if self.0.iter().all(|m| m.kind == kind) { Ok(kind) } else { Err(invalid(format!("{what}: its parts have different weight types"))) }
    }
}

impl Parts<'_> {
    fn mat(&self, name: &str, rows: usize, cols: usize) -> io::Result<Raw> {
        Ok(self.src.matrix(name)?.sized(name, rows, cols)?.filled())
    }

    /// Matrices one below the other: as one tensor called `whole`, or, where
    /// the file has none, as those in `parts` with that many rows each.
    fn below(&self, whole: &str, parts: [(&str, usize); 2], cols: usize) -> io::Result<Below> {
        if self.src.has(whole) {
            return Ok(Below(vec![self.mat(whole, parts[0].1 + parts[1].1, cols)?]));
        }
        Ok(Below(parts.into_iter().map(|(name, rows)| self.mat(name, rows, cols)).collect::<io::Result<_>>()?))
    }

    pub fn one(&mut self, name: &str, rows: usize, cols: usize) -> io::Result<Mat> {
        let m = self.mat(name, rows, cols)?;
        self.up.cores(m.kind, 1, rows, m.cols, |r| m.row(r))
    }

    /// `down` may hold the shares of the streams too, or the file has them
    /// apart; the mix at the end has none.
    pub fn mix(&mut self, norm: &str, down: &str, up: &str, share: Option<[&str; 2]>) -> io::Result<Mix> {
        let (d, low, stride) = (self.s.d, self.s.low, self.s.low_stride());
        // one matrix per stream: a matrix with this few rows would keep
        // only a few parts of the GPU busy
        let m = match share {
            Some([alone, share]) => self.below(down, [(alone, low), (share, S)], S * d)?,
            None => Below(vec![self.mat(down, low, S * d)?]),
        };
        let down = self.up.cores(m.kind(down)?, S, stride, d, |r| m.find(r % stride).and_then(|(m, at)| m.piece(at, r / stride, d)))?;
        Ok(Mix { norm: self.up.floats(&self.src.vector(norm, S * d)?)?, down, up: self.one(up, S * d, low)? })
    }

    /// `count` experts of layer `l`: for each its gate, then its values.  With
    /// `near`, that many of them apart.
    fn pair(&mut self, l: usize, a: Raw, b: Raw, count: usize, near: Option<Room>) -> io::Result<(Mat, Option<Buf>)> {
        if a.kind != b.kind {
            return Err(invalid(format!("layer {l}: the two halves of an expert or feed-forward have different weight types")));
        }
        let ffn = self.s.ffn;
        self.stacked(a.kind, (count, near), 2 * ffn, self.s.d, |r| {
            let (e, r) = (r / (2 * ffn), r % (2 * ffn));
            if r < ffn { a.row(e * ffn + r) } else { b.row(e * ffn + r - ffn) }
        })
    }

    /// Gate and values of a feed-forward that is no expert: they may differ in
    /// their weight type.
    fn both(&mut self, a: &Raw, b: &Raw) -> io::Result<Tall> {
        let ffn = self.s.ffn;
        self.up.tall(2 * ffn, self.s.d, |r| if r < ffn { (a.kind, a.row(r)) } else { (b.kind, b.row(r - ffn)) })
    }

    fn stacked<'b>(&mut self, kind: Kind, (count, near): (usize, Option<Room>), rows: usize, cols: usize, row: impl Fn(usize) -> Option<&'b [u8]> + Sync) -> io::Result<(Mat, Option<Buf>)> {
        match near {
            None => Ok((self.up.cores(kind, count, rows, cols, row)?, None)),
            Some(near) => self.up.cores_apart(kind, (count, near.slots, near.copies), rows, cols, row).map(|(m, b)| (m, Some(b))),
        }
    }

    /// Everything around the body of layer `l`.
    pub fn layer(&mut self, l: usize, body: Body) -> io::Result<Layer> {
        let (d, ffn, src) = (self.s.d, self.s.ffn, self.src);
        let n = |t: &str| format!("blk.{l}.{t}.weight");
        if self.s.streams == 1 {
            let [gate, up] = [self.mat(&n("ffn_gate"), ffn, d)?, self.mat(&n("ffn_up"), ffn, d)?];
            return Ok(Layer {
                before_body: Before::Norm(self.up.floats(&src.vector(&n("attn_norm"), d)?)?),
                body,
                before_ffn: Before::Norm(self.up.floats(&src.vector(&n("post_attention_norm"), d)?)?),
                net: Net::Dense { pair: self.pair(l, gate, up, 1, None)?.0, down: self.one(&n("ffn_down"), d, ffn)? },
            });
        }
        let experts = self.s.experts;
        let mut router = src.loose_f32(&n("ffn_gate_inp"), experts, d)?;
        router.extend(src.loose_f32(&n("ffn_gate_inp_shexp"), 1, d)?);
        let stack = |t: &str, rows: usize, cols: usize| src.stack(&n(t), experts, rows, cols).map(Raw::filled);
        let down = stack("ffn_down_exps", d, ffn)?;
        let shared = [self.mat(&n("ffn_gate_shexp"), ffn, d)?, self.mat(&n("ffn_up_shexp"), ffn, d)?];
        let [gates, values] = shared;
        let (first, near1) = self.pair(l, stack("ffn_gate_exps", ffn, d)?, stack("ffn_up_exps", ffn, d)?, experts, self.held)?;
        let (second, near2) = self.stacked(down.kind, (experts, self.held), d, down.cols, |r| down.row(r))?;
        let held = self.held.zip(near1.zip(near2)).map(|(room, near)| Held::new(self.up.gpu, experts, room, near)).transpose()?;
        Ok(Layer {
            before_body: Before::Mix(Box::new(self.mix(&n("hc_attn_norm"), &n("hc_attn_down_inject"), &n("hc_attn_up"), Some([&n("hc_attn_down"), &n("hc_attn_inject")]))?)),
            body,
            before_ffn: Before::Mix(Box::new(self.mix(&n("hc_ffn_norm"), &n("hc_ffn_down_inject"), &n("hc_ffn_up"), Some([&n("hc_ffn_down"), &n("hc_ffn_inject")]))?)),
            net: Net::Experts(Box::new(Experts {
                router: self.up.put(&interleave_words(&router, d * 4))?,
                first,
                second,
                held,
                shared_first: self.both(&gates, &values)?,
                shared_second: self.one(&n("ffn_down_shexp"), d, ffn)?,
            })),
        })
    }

    /// The body of layer `l` with a gated delta net, whose state starts at
    /// byte `state`.
    fn delta(&mut self, l: usize, state: u64) -> io::Result<Body> {
        let (s, src, gpu) = (self.s, self.src, self.up.gpu);
        let n = |t: &str| format!("blk.{l}.{t}");
        let (raw, zd) = (raw_width(s), s.nv * HEAD);
        let mut filter = src.vector(&n("ssm_conv1d.weight"), raw * 4)?;
        filter.extend(src.vector(&n("ssm_dt.bias"), s.nv)?);
        filter.extend(src.vector(&n("ssm_a"), s.nv)?);
        // the gate and the two rates may be apart
        let m = self.below(&n("attn_qkv_gate.weight"), [(&n("attn_qkv.weight"), raw), (&n("attn_gate.weight"), zd)], s.d)?;
        let qkvz = self.up.tall(raw + zd, s.d, |r| m.row(r))?;
        let gates = self.rates(l)?;
        Ok(Body::Delta {
            qkvz,
            gates,
            filter: self.up.floats(&filter)?,
            norm: self.up.floats(&src.vector(&n("ssm_norm.weight"), HEAD)?)?,
            out: self.one(&n("ssm_out.weight"), s.d, zd)?,
            raw: gpu.buffer((POOL * raw * 4) as u64, Place::Vram)?,
            kv: gpu.buffer((POOL * kv_width(s) * 4) as u64, Place::Vram)?,
            state,
        })
    }

    /// The two rates of a delta net, beta first.
    fn rates(&mut self, l: usize) -> io::Result<Gates> {
        let (nv, d) = (self.s.nv, self.s.d);
        let [beta, alpha] = ["beta", "alpha"].map(|t| format!("blk.{l}.ssm_{t}.weight"));
        let whole = format!("blk.{l}.ssm_beta_alpha.weight");
        if !self.src.has(&whole) && self.src.is_f32(&beta)? && self.src.is_f32(&alpha)? {
            let (mut both, alpha) = (self.src.loose(&beta, nv, d)?.0, self.src.loose(&alpha, nv, d)?.0);
            both.extend(alpha);
            return Ok(Gates::Loose(self.up.put(&interleave_words(&both, d * 4))?));
        }
        let m = self.below(&whole, [(&beta, nv), (&alpha, nv)], d)?;
        Ok(Gates::Packed(self.up.cores(m.kind(&whole)?, 1, 2 * nv, d, |r| m.row(r).1)?))
    }

    /// Room for the keys or the values of a layer, `near` bytes on the GPU.
    fn cache(&self, near: u64) -> io::Result<Buf> {
        let gpu = self.up.gpu;
        match near {
            0 => gpu.buffer(self.kv_bytes, Place::Ram),
            _ if near == self.kv_bytes => gpu.buffer(near, Place::Vram),
            _ => gpu.split_buffer(self.kv_bytes, near),
        }
    }

    /// The body of layer `l` with full attention.
    pub fn full(&mut self, l: usize) -> io::Result<Body> {
        let near = self.kv_near.pop().expect("counted");
        let (s, src) = (self.s, self.src);
        let n = |t: &str| format!("blk.{l}.{t}.weight");
        let (qd, kd) = (s.nh * s.hd, s.nkv * s.hd);
        let (q, k, v) = (self.mat(&n("attn_q"), 2 * qd, s.d)?, self.mat(&n("attn_k"), kd, s.d)?, self.mat(&n("attn_v"), kd, s.d)?);
        // the file has queries and gate of each head side by side; here all
        // queries come first, then keys, values and all gates
        let of_head = |r: usize, gate: usize| (r / s.hd * 2 + gate) * s.hd + r % s.hd;
        let row = |r: usize| {
            let (m, r) = if r < qd {
                (&q, of_head(r, 0))
            } else if r < qd + kd {
                (&k, r - qd)
            } else if r < qd + 2 * kd {
                (&v, r - qd - kd)
            } else {
                (&q, of_head(r - qd - 2 * kd, 1))
            };
            (m.kind, m.row(r))
        };
        let mut norms = src.vector(&n("attn_q_norm"), s.hd)?;
        norms.extend(src.vector(&n("attn_k_norm"), s.hd)?);
        let index = if self.index_bytes == 0 { None } else { Some(self.index(l)?) };
        Ok(Body::Full {
            index,
            qkvg: self.up.tall(2 * qd + 2 * kd, s.d, row)?,
            norms: self.up.floats(&norms)?,
            out: self.one(&n("attn_output"), s.d, qd)?,
            k: self.cache(near)?,
            v: self.cache(near)?,
        })
    }

    fn index(&mut self, l: usize) -> io::Result<Index> {
        let place = if self.keys_outside { Place::Ram } else { Place::Vram };
        let (d, src, up) = (self.s.d, self.src, &mut self.up);
        let n = |t: &str| format!("blk.{l}.indexer.{t}.weight");
        let (mut proj, key) = (src.loose(&n("q_proj"), SCOUTS * SCOUT, d)?, src.loose(&n("k_proj"), SCOUT, d)?);
        if !proj.1 || !key.1 {
            return Err(invalid(format!("layer {l}: the index matrices are not bf16")));
        }
        proj.0.extend(key.0);
        let mut norms = src.vector(&n("q_norm"), SCOUT)?;
        norms.extend(src.vector(&n("k_norm"), SCOUT)?);
        let (tokens, blocks) = (up.gpu.buffer(self.index_bytes, place)?, up.gpu.buffer(self.index_bytes, Place::Vram)?);
        let keys = up.gpu.buffer(16, Place::VramMapped)?;
        keys.slice::<u64>()[..2].copy_from_slice(&[tokens.addr, blocks.addr]);
        Ok(Index { proj: up.put(&interleave_words(&proj.0, d * 2))?, norms: up.floats(&norms)?, keys, tokens, blocks })
    }
}

/// What every layer is, where the file has no list of it: 1 is a delta net, 0
/// full attention, which is every `every`th layer.
pub fn kinds(layers: usize, every: usize) -> Vec<usize> {
    (0..layers).map(|l| usize::from(!(l + 1).is_multiple_of(every.max(1)))).collect()
}

/// What a row adds to the state of a delta net.
fn kv_width(s: &Sizes) -> usize {
    (s.nk + s.nv) * HEAD + 2 * s.nv
}

/// The sizes in the file, and how many layers.  Many are fixed in the
/// shaders, the others end up in buffers, so they have to be sane.
fn sizes(src: &Source) -> io::Result<(Sizes, usize)> {
    let plain = src.idx.architecture() == Some("qwen35");
    let layers = src.int("block_count")? - src.int("nextn_predict_layers").unwrap_or(0);
    let s = Sizes {
        streams: if plain { 1 } else { S },
        d: src.int("embedding_length")?,
        nh: src.int("attention.head_count")?,
        nkv: src.int("attention.head_count_kv")?,
        hd: src.int("attention.key_length")?,
        ffn: src.int(if plain { "feed_forward_length" } else { "expert_feed_forward_length" })?,
        nk: src.int("ssm.group_count")?,
        nv: src.int("ssm.time_step_rank")?,
        low: if plain { 0 } else { src.int("hyper_connection.low_rank")? },
        experts: if plain { 0 } else { src.int("expert_count")? },
        used: if plain { 0 } else { src.int("expert_used_count")? },
        eps: src.float("attention.layer_norm_rms_epsilon")?,
    };
    let sane = |v: usize| (1..=1 << 16).contains(&v);
    let whole = [s.d, s.nh * s.hd, s.nk * HEAD, s.nv * HEAD].iter().all(|v| v.is_multiple_of(256));
    // rows of a matrix come in groups of 64
    let whole = whole && s.ffn.is_multiple_of(if plain { 256 } else { 64 });
    let moe = plain || (s.low.is_multiple_of(64) && (64..=1024).contains(&s.low) && s.experts.is_multiple_of(64) && (64..=EXPERTS).contains(&s.experts) && (1..=USED.min(s.experts)).contains(&s.used));
    let shared = [
        ("ssm.state_size", HEAD),
        ("ssm.conv_kernel", 4),
        ("ssm.inner_size", s.nv * HEAD),
        ("attention.value_length", s.hd),
        ("rope.dimension_count", 64),
    ];
    let experts = [
        ("hyper_connection.count", S),
        ("expert_shared_feed_forward_length", s.ffn),
        ("ple.ngram_size", 3),
        ("ple.conv_kernel", 4),
    ];
    for &(key, want) in shared.iter().chain(experts.iter().filter(|_| !plain)) {
        if src.int(key)? != want {
            return Err(invalid(format!("{key} is {}, the engine only knows {want}", src.int(key)?)));
        }
    }
    if ![layers, s.d, s.nh, s.nkv, s.hd, s.ffn, s.nk, s.nv].into_iter().all(sane) || !whole || !moe || !s.nh.is_multiple_of(s.nkv) || !s.nv.is_multiple_of(s.nk) || !(64..=WIDEST_HEAD).contains(&s.hd) {
        return Err(invalid("the sizes in the file make no sense"));
    }
    Ok((s, layers))
}

impl Qwen4 {
    pub fn load(plan: Plan) -> io::Result<Qwen4> {
        let mut src = Source::open(&plan.path, plan.idx)?;
        let (s, layers) = sizes(&src)?;
        let one = s.streams == 1;
        let listed = !one && src.idx.metadata("qwen4exp.attention.recurrent_layers").is_some();
        let kinds = if listed { src.list("attention.recurrent_layers")? } else { kinds(layers, src.int("full_attention_interval")?) };
        if kinds.len() < layers || kinds[..layers].iter().any(|&k| k > 1) {
            return Err(invalid("the file does not say what kind every layer is"));
        }
        // the layer that guesses comes last, and not every file has it
        let guesses = src.int("nextn_predict_layers").unwrap_or(0) == 1;
        // what the model takes; a newer version of that layer is no larger
        let size = src.size((!one).then_some(TABLE));
        if let Some(newer) = plan.drafter.filter(|_| guesses) {
            src.replace(&newer, &format!("blk.{layers}."))?;
        }
        let known = layers + guesses as usize;
        // a layer without this ratio always looks at everything
        let blocks = if one { Vec::new() } else { src.list("attention.compress_ratios")? };
        let full = |l: usize| l == layers || kinds[l] == 0;
        if !one && (blocks.len() < known || (0..known).any(|l| full(l) && blocks[l] != BLOCK)) {
            return Err(invalid("the file does not say how to read long texts"));
        }

        let gpu = Gpu::open()?;
        let deltas = kinds[..layers].iter().filter(|&&k| k == 1).count();
        let state_each = (s.nv * HEAD * HEAD * 4) as u64;
        let state_bytes = deltas as u64 * state_each;
        let slot_bytes = (POOL * (raw_width(&s) + kv_width(&s)) * 4) as u64;
        // state, `raw` and `kv` of the history per delta layer, and that of the
        // n-grams if there are any
        let snap_bytes = deltas as u64 * (state_each + (BACK * (raw_width(&s) + kv_width(&s)) * 4) as u64) + if one { 0 } else { (BACK * S * s.d * 4) as u64 };
        // the n-gram table and the embeddings stay in system memory
        let embd = src.matrix("token_embd.weight")?;
        let in_ram = embd.bytes();
        let (eyes_weights, eyes_work) = plan.eyes;
        // our small buffers take 0.25 GB, and the driver counts up to 0.8 GB
        // more than all we ask for (measured)
        let need = size - in_ram + state_bytes + slot_bytes * deltas as u64 + (1 << 30) + eyes_work + if guesses { Finder::bytes(embd.rows, s.d) + Guesser::wide(&s) } else { 0 } + if one { Far::work(s.nh, s.hd) } else { 0 } + steps::Work::wide(&s);
        // keys, values and the index of every layer, the rotation, two lists of
        // slots for every block of rows, and the scores of the blocks
        let fulls = known - deltas;
        let kv = (2 * s.nkv * s.hd * 2) as u64;
        // keys of tokens and of blocks take the same
        let keys = if one { 0 } else { (SCOUT * 2) as u64 };
        let each = fulls as u64 * keys + s.hd as u64 * 4 + 4 * (2 * WIDE_ROWS / MAX_ROWS) as u64 + if one { Far::each(s.nh, s.hd) } else { steps::score_bytes(1 << 20) >> 20 };
        // what moves to system memory if the text needs it, in this order
        let mut parts = vec![mem::Part { fixed: eyes_weights, each: 0, slow: false }, mem::Part { fixed: 0, each: fulls as u64 * keys, slow: false }];
        parts.resize(2 + fulls, mem::Part { fixed: 0, each: kv, slow: false });
        let (ram_free, ram_total) = mem::system(gpu.ram_free());
        let ram = (ram_free.saturating_sub(SNAPS as u64 * snap_bytes), ram_total);
        let longest = src.int("context_length").unwrap_or(mem::USUAL);
        let wish = plan.ctx;
        // the experts that the text leaves no room for go to system memory
        let mut need = need;
        let mut ram = ram;
        let mut held = None;
        if !one {
            let names = (0..layers).flat_map(|l| ["gate", "up", "down"].map(|t| format!("blk.{l}.ffn_{t}_exps.weight")));
            let experts = names.map(|n| src.bytes_of(&n)).sum::<io::Result<u64>>()?;
            let expert = experts / s.experts as u64;
            let least = if wish == 0 || wish == usize::MAX { mem::LEAST } else { wish }.min(longest) + MAX_ROWS;
            let text = parts.iter().map(|p| p.fixed + p.each * least as u64).sum::<u64>() + each * least as u64;
            if let Some((slots, copies)) = mem::experts(gpu.vram_free(), ram, need - experts + text, expert, s.experts, plan.held)? {
                let outside = (s.experts - slots + copies) as u64 * expert;
                eprintln!("the GPU holds {slots} of {} experts per layer, system memory the others and {copies} copies, {:.1} GB", s.experts, outside as f64 / 1e9);
                need -= (s.experts - slots) as u64 * expert;
                ram.0 -= outside;
                held = Some(Room { slots, copies });
            }
        }
        let (ctx, moved) = mem::context(gpu.vram_free(), ram, need, each, wish, longest, &parts)?;
        // the encoder of pictures is placed, and told about, where it is built
        let layers_out = moved.saturating_sub(2);
        // one stream has no index, so its second part is empty
        let told = (moved >= 2 + one as usize).then(|| {
            let bytes: u64 = parts[1..moved].iter().map(|p| p.each * (ctx + MAX_ROWS) as u64).sum();
            let and = match layers_out {
                0 => String::new(),
                _ if gpu.two_memories => format!("keys and values after the first {} tokens", (ctx + MAX_ROWS) * (fulls - layers_out) / fulls),
                n => format!("keys and values of {n} of {fulls} layers"),
            };
            let index = match (one, layers_out) {
                (true, _) => "",
                (false, 0) => "the keys of the index",
                (false, _) => "the keys of the index and ",
            };
            format!("{index}{and}, {:.1} GB", bytes as f64 / 1e9)
        });
        mem::report(wish, ctx, longest, told);
        let kv_slots = ctx + MAX_ROWS;
        // there is no index to choose the blocks of a long text with
        let long = !one && ctx > DENSE;
        let index_bytes = if long { (kv_slots * SCOUT * 2) as u64 } else { 0 };

        let kv_bytes = (kv_slots * s.nkv * s.hd * 2) as u64;
        // A text fills its cache from the start on, so what does not fit is the
        // end of every layer: short texts then stay on the GPU as a whole.
        // Where the driver cannot do that, whole layers move, the first ones.
        let kv_near = match layers_out {
            0 => vec![kv_bytes; fulls],
            n if gpu.two_memories => vec![(kv_slots * (fulls - n) / fulls * s.nkv * s.hd * 2) as u64; fulls],
            n => (0..fulls).map(|l| if l < fulls - n { kv_bytes } else { 0 }).collect(),
        };
        let mut from = Parts { up: Loader::new(&gpu)?, src: &src, s: &s, kv_bytes, index_bytes, keys_outside: moved >= 2, kv_near, held };
        let vocab = embd.rows;
        let embd = embd.sized("token_embd.weight", vocab, s.d)?;
        let mut all = Vec::with_capacity(layers);
        let mut state_at = 0;
        for (l, &kind) in kinds[..layers].iter().enumerate() {
            let body = if kind == 1 {
                state_at += state_each;
                from.delta(l, state_at - state_each)?
            } else {
                from.full(l)?
            };
            all.push(from.layer(l, body)?);
        }
        let ngram = if one { None } else { Some(Ngram::load(&mut from.up, &src, &s, layers)?) };
        let last = if one {
            Before::Norm(from.up.floats(&src.vector("output_norm.weight", s.d)?)?)
        } else {
            Before::Mix(Box::new(from.mix("output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", None)?))
        };
        let raw = from.mat("output.weight", vocab, s.d)?;
        let head = from.up.cores(raw.kind, 1, vocab, raw.cols, |r| raw.row(r))?;
        // the layer that guesses runs most often, so it stays whole
        from.held = None;
        let guesser = if guesses && vocab >= Finder::LEAST {
            let find = Finder::new(&mut from.up, &raw, &head, mtp::FAN)?;
            Some(Guesser::load(&mut from, &gpu, &s, layers, kv_slots, find)?)
        } else {
            None
        };
        drop(raw);
        let turns = Turns::new(&gpu, kv_slots, s.hd / 2, src.float("rope.freq_base")? as f64, &src.list("rope.dimension_sections")?)?;

        let seen = if one { STRETCH } else { DENSE + MAX_ROWS };
        let mut p = Pipes::new(&gpu, kv_slots.min(seen), long)?;
        p.widest = WIDE_ROWS;
        if !one {
            p.share_keys(&gpu, (s.nh, s.nkv, s.hd), long, from.up.far)?;
        }
        let answers = Answers::new(&gpu, &mut p, &head)?;
        let far = if one { Far::new(&from.up, (s.nh, s.nkv, s.hd), kv_slots, kv_slots.min(seen), WIDE_ROWS)? } else { None };
        last.need(&mut p, &gpu, s.d)?;
        all.iter().try_for_each(|l| l.need(&mut p, &gpu, s.d))?;
        guesser.iter().try_for_each(|g| g.need(&mut p, &gpu, s.d))?;
        p.need_quant(&gpu, Acts::Silu, s.ffn, true)?;
        p.need_quant(&gpu, Acts::Gated, s.nh * s.hd, true)?;
        let (e, w) = (steps::Extra::new(&gpu, ctx, &s)?, steps::Work::new(&gpu, ctx, &s)?);
        let weight_bytes = from.up.done();
        let (pass, state, state_cmd) = (Pass::wide(&gpu, kv_slots, WIDE_ROWS)?, gpu.buffer(state_bytes, Place::Vram)?, gpu.cmd()?);
        let mut q = Qwen4 {
            gpu,
            s,
            embd,
            turns,
            album: Album::default(),
            layers: all,
            ngram,
            last,
            head,
            p,
            e,
            w,
            pass,
            answers,
            guesser,
            state,
            state_cmd,
            snaps: Vec::new(),
            parked: Vec::new(),
            cmds: Recorded::new(),
            long: far,
            text: Vec::new(),
            slots: Slots::whole(kv_slots),
            trail: Vec::new(),
            folded: 0,
            own: Vec::new(),
            want_snap: false,
            held: Vec::new(),
            next: Vec::new(),
            ahead: None,
            ctx,
            weight_bytes,
        };
        q.restore(None)?;
        Ok(q)
    }
}
