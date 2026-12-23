use std::io;
use std::path::Path;

use crate::layers::attention::Attention;
use crate::layers::attention_block::AttentionBlock;
use crate::layers::embedding::Embedding;
use crate::layers::ffn::Ffn;
use crate::layers::ffn_block::FfnBlock;
use crate::layers::linear::Linear;
use crate::layers::transformer_block::TransformerBlock;
use crate::loader::gguf::{
    GGML_TYPE_F16, GGML_TYPE_Q8_0, GgufFileIndex, GgufTensorInfo, read_tensor as read_gguf_tensor,
};
use crate::loader::gguf_f16::read_f16_matrix;
use crate::loader::gguf_q8_0::read_q8_0_matrix;
use crate::loader::model_file::TensorIndexEntry;
use crate::loader::model_index::ModelIndex;
use crate::model::language_model::TinyLanguageModel;
use crate::model::tiny_transformer::TinyTransformer;
use crate::storage::io_trace;
use crate::storage::placement::{PlacementPlan, plan_from_simulation};
use crate::storage::ram_cache::RamCache;
use crate::storage::reuse::analyze_reuse;
use crate::storage::weight::Weight;
use crate::tensor::Tensor;
use crate::trace::TraceEvent;

pub const DEFAULT_TOY_RAM_CACHE_BYTES: usize = 136;

const DEFAULT_ROPE_THETA: f32 = 10_000.0;
const LEGACY_RMS_NORM_EPSILON: f32 = 0.0;

const ATTENTION_PROJECTIONS: [&str; 4] = ["q_proj", "k_proj", "v_proj", "o_proj"];
const FFN_PROJECTIONS: [&str; 3] = ["gate", "up", "down"];

#[derive(Debug, Clone, Copy, PartialEq)]
struct ModelSpec {
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    layer_count: usize,

    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,

    rope_theta: f32,
    rms_norm_epsilon: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PackedGgufPlan {
    enabled: bool,
    cache_budget_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToyPlacementPolicy {
    Lru,
    PinnedAttention,
}

impl ToyPlacementPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lru => "lru",
            Self::PinnedAttention => "pinned-attention",
        }
    }
}

pub fn load_toy_language_model(path: &Path) -> io::Result<TinyLanguageModel> {
    load_toy_language_model_with_placement(
        path,
        DEFAULT_TOY_RAM_CACHE_BYTES,
        ToyPlacementPolicy::Lru,
    )
}

pub fn load_toy_language_model_with_cache(
    path: &Path,
    cache_bytes: usize,
) -> io::Result<TinyLanguageModel> {
    load_toy_language_model_with_placement(path, cache_bytes, ToyPlacementPolicy::Lru)
}

pub fn load_toy_language_model_with_placement(
    path: &Path,
    ram_budget_bytes: usize,
    policy: ToyPlacementPolicy,
) -> io::Result<TinyLanguageModel> {
    let index = ModelIndex::open(path)?;

    let (pinned_names, pinned_bytes) = match policy {
        ToyPlacementPolicy::Lru => (Vec::new(), 0),
        ToyPlacementPolicy::PinnedAttention => plan_pinned_attention(&index, ram_budget_bytes)?,
    };

    build_model(path, &index, ram_budget_bytes, &pinned_names, pinned_bytes)
}

/*
Original-GGUF execution path.

Small always-used tensors remain on the certified f32 Tensor path:
- token embeddings
- per-layer RMSNorm weights
- final RMSNorm weight

Large 2D matrices use packed execution when their physical F16/Q8_0
storage fits inside the configured GGUF RAM budget. In that mode the
weights are read once during model construction and remain packed in RAM.
F32 matrices continue to use the existing RamCache with the remaining
budget.

If packed F16 matrices do not fit, the engine preserves the previous
cached-f32 GGUF path. Q8_0 has no legacy f32 decoder, so a Q8_0 model
requires enough budget for its packed matrices.
*/
pub fn load_gguf_language_model_direct(
    path: &Path,
    index: &GgufFileIndex,
    ram_budget_bytes: usize,
) -> io::Result<TinyLanguageModel> {
    let spec = infer_gguf_model_spec(index)?;

    let packed_plan = plan_gguf_packed_matrices(index, spec, ram_budget_bytes)?;
    let cache = RamCache::new(packed_plan.cache_budget_bytes);

    let embedding_shape = [spec.vocab_size, spec.hidden_size];
    let embedding_weight = load_gguf_resident_tensor(
        path,
        index,
        "tok_embeddings.weight",
        "token_embd.weight",
        &embedding_shape,
    )?;

    let norm_shape = [spec.hidden_size];
    let final_norm = load_gguf_resident_tensor(
        path,
        index,
        "model.norm.weight",
        "output_norm.weight",
        &norm_shape,
    )?;

    let mut blocks = Vec::with_capacity(spec.layer_count);

    for layer_index in 0..spec.layer_count {
        blocks.push(build_gguf_transformer_block(
            path,
            index,
            &cache,
            packed_plan.enabled,
            layer_index,
            &spec,
        )?);
    }

    let transformer = TinyTransformer::new(blocks);
    let embedding = Embedding::new("tok_embeddings", embedding_weight);

    let lm_head_shape = [spec.vocab_size, spec.hidden_size];

    let lm_head_source = if index.tensor("output.weight").is_some() {
        "output.weight"
    } else {
        "token_embd.weight"
    };

    let lm_head_weight = gguf_disk_weight(
        path,
        index,
        &cache,
        "lm_head.weight",
        lm_head_source,
        &lm_head_shape,
        packed_plan.enabled,
    )?;

    let lm_head = Linear::new("lm_head", lm_head_weight, None);

    Ok(TinyLanguageModel::new(
        embedding,
        transformer,
        final_norm,
        spec.rms_norm_epsilon,
        lm_head,
    ))
}

pub fn build_toy_placement_plan(
    path: &Path,
    events: &[TraceEvent],
    ram_budget_bytes: usize,
) -> io::Result<PlacementPlan> {
    let index = ModelIndex::open(path)?;
    let candidate_names = placement_candidate_names(&index)?;

    let candidate_refs = candidate_names
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>();

    let reuse_stats = analyze_reuse(events, &candidate_refs)?;

    plan_from_simulation(
        &index,
        events,
        &reuse_stats,
        &candidate_refs,
        ram_budget_bytes,
    )
}

pub fn load_toy_language_model_with_plan(
    path: &Path,
    plan: &PlacementPlan,
) -> io::Result<TinyLanguageModel> {
    let index = ModelIndex::open(path)?;

    build_model(
        path,
        &index,
        plan.budget_bytes(),
        plan.pinned_names(),
        plan.used_bytes(),
    )
}

fn build_model(
    path: &Path,
    index: &ModelIndex,
    ram_budget_bytes: usize,
    pinned_names: &[String],
    pinned_bytes: usize,
) -> io::Result<TinyLanguageModel> {
    if pinned_bytes > ram_budget_bytes {
        return Err(invalid_data("pinned weights exceed ram budget"));
    }

    let spec = infer_model_spec(index)?;

    debug_assert_eq!(spec.num_attention_heads * spec.head_dim, spec.hidden_size);

    let cache = RamCache::new(ram_budget_bytes - pinned_bytes);

    let embedding_shape = [spec.vocab_size, spec.hidden_size];
    let embedding_weight = load_resident_tensor(index, "tok_embeddings.weight", &embedding_shape)?;

    let norm_shape = [spec.hidden_size];
    let final_norm = load_resident_tensor(index, "model.norm.weight", &norm_shape)?;

    let mut blocks = Vec::with_capacity(spec.layer_count);

    for layer_index in 0..spec.layer_count {
        blocks.push(build_transformer_block(
            path,
            index,
            &cache,
            pinned_names,
            layer_index,
            &spec,
        )?);
    }

    let transformer = TinyTransformer::new(blocks);
    let embedding = Embedding::new("tok_embeddings", embedding_weight);

    let lm_head_shape = [spec.vocab_size, spec.hidden_size];

    let lm_head_weight = placed_weight(
        path,
        index,
        &cache,
        pinned_names,
        "lm_head.weight",
        &lm_head_shape,
    )?;

    let lm_head = Linear::new("lm_head", lm_head_weight, None);

    Ok(TinyLanguageModel::new(
        embedding,
        transformer,
        final_norm,
        spec.rms_norm_epsilon,
        lm_head,
    ))
}

fn build_transformer_block(
    path: &Path,
    index: &ModelIndex,
    cache: &RamCache,
    pinned_names: &[String],
    layer_index: usize,
    spec: &ModelSpec,
) -> io::Result<TransformerBlock> {
    let attention_prefix = format!("layers.{layer_index}.attn");
    let ffn_prefix = format!("layers.{layer_index}.ffn");

    let norm_shape = [spec.hidden_size];

    let attention_norm_name = format!("{attention_prefix}.norm.weight");
    let attention_norm = load_resident_tensor(index, &attention_norm_name, &norm_shape)?;

    let q_name = format!("{attention_prefix}.q_proj.weight");
    let k_name = format!("{attention_prefix}.k_proj.weight");
    let v_name = format!("{attention_prefix}.v_proj.weight");
    let o_name = format!("{attention_prefix}.o_proj.weight");

    let q_shape = attention_projection_shape(*spec, "q_proj")?;
    let k_shape = attention_projection_shape(*spec, "k_proj")?;
    let v_shape = attention_projection_shape(*spec, "v_proj")?;
    let o_shape = attention_projection_shape(*spec, "o_proj")?;

    let q_proj = placed_weight(path, index, cache, pinned_names, &q_name, &q_shape)?;
    let k_proj = placed_weight(path, index, cache, pinned_names, &k_name, &k_shape)?;
    let v_proj = placed_weight(path, index, cache, pinned_names, &v_name, &v_shape)?;
    let o_proj = placed_weight(path, index, cache, pinned_names, &o_name, &o_shape)?;

    let attention = Attention::with_gqa(
        Linear::new(format!("{attention_prefix}.q_proj"), q_proj, None),
        Linear::new(format!("{attention_prefix}.k_proj"), k_proj, None),
        Linear::new(format!("{attention_prefix}.v_proj"), v_proj, None),
        Linear::new(format!("{attention_prefix}.o_proj"), o_proj, None),
        spec.num_attention_heads,
        spec.num_key_value_heads,
        spec.rope_theta,
    );

    let attention_block = AttentionBlock::new(
        attention_prefix,
        attention_norm,
        spec.rms_norm_epsilon,
        attention,
    );

    let ffn_norm_name = format!("{ffn_prefix}.norm.weight");
    let ffn_norm = load_resident_tensor(index, &ffn_norm_name, &norm_shape)?;

    let gate_up_shape = [spec.intermediate_size, spec.hidden_size];
    let down_shape = [spec.hidden_size, spec.intermediate_size];

    let gate_name = format!("{ffn_prefix}.gate.weight");
    let up_name = format!("{ffn_prefix}.up.weight");
    let down_name = format!("{ffn_prefix}.down.weight");

    let gate_proj = placed_weight(path, index, cache, pinned_names, &gate_name, &gate_up_shape)?;
    let up_proj = placed_weight(path, index, cache, pinned_names, &up_name, &gate_up_shape)?;
    let down_proj = placed_weight(path, index, cache, pinned_names, &down_name, &down_shape)?;

    let ffn = Ffn::new(
        Linear::new(format!("{ffn_prefix}.gate"), gate_proj, None),
        Linear::new(format!("{ffn_prefix}.up"), up_proj, None),
        Linear::new(format!("{ffn_prefix}.down"), down_proj, None),
    );

    let ffn_block = FfnBlock::new(ffn_prefix, ffn_norm, spec.rms_norm_epsilon, ffn);

    Ok(TransformerBlock::new(attention_block, ffn_block))
}

fn build_gguf_transformer_block(
    path: &Path,
    index: &GgufFileIndex,
    cache: &RamCache,
    packed_matrices: bool,
    layer_index: usize,
    spec: &ModelSpec,
) -> io::Result<TransformerBlock> {
    let attention_prefix = format!("layers.{layer_index}.attn");
    let ffn_prefix = format!("layers.{layer_index}.ffn");

    let norm_shape = [spec.hidden_size];

    let attention_norm = load_gguf_resident_tensor(
        path,
        index,
        &format!("{attention_prefix}.norm.weight"),
        &format!("blk.{layer_index}.attn_norm.weight"),
        &norm_shape,
    )?;

    let q_shape = attention_projection_shape(*spec, "q_proj")?;
    let k_shape = attention_projection_shape(*spec, "k_proj")?;
    let v_shape = attention_projection_shape(*spec, "v_proj")?;
    let o_shape = attention_projection_shape(*spec, "o_proj")?;

    let q_proj = gguf_disk_weight(
        path,
        index,
        cache,
        &format!("{attention_prefix}.q_proj.weight"),
        &format!("blk.{layer_index}.attn_q.weight"),
        &q_shape,
        packed_matrices,
    )?;

    let k_proj = gguf_disk_weight(
        path,
        index,
        cache,
        &format!("{attention_prefix}.k_proj.weight"),
        &format!("blk.{layer_index}.attn_k.weight"),
        &k_shape,
        packed_matrices,
    )?;

    let v_proj = gguf_disk_weight(
        path,
        index,
        cache,
        &format!("{attention_prefix}.v_proj.weight"),
        &format!("blk.{layer_index}.attn_v.weight"),
        &v_shape,
        packed_matrices,
    )?;

    let o_proj = gguf_disk_weight(
        path,
        index,
        cache,
        &format!("{attention_prefix}.o_proj.weight"),
        &format!("blk.{layer_index}.attn_output.weight"),
        &o_shape,
        packed_matrices,
    )?;

    let attention = Attention::with_gqa(
        Linear::new(format!("{attention_prefix}.q_proj"), q_proj, None),
        Linear::new(format!("{attention_prefix}.k_proj"), k_proj, None),
        Linear::new(format!("{attention_prefix}.v_proj"), v_proj, None),
        Linear::new(format!("{attention_prefix}.o_proj"), o_proj, None),
        spec.num_attention_heads,
        spec.num_key_value_heads,
        spec.rope_theta,
    );

    let attention_block = AttentionBlock::new(
        attention_prefix,
        attention_norm,
        spec.rms_norm_epsilon,
        attention,
    );

    let ffn_norm = load_gguf_resident_tensor(
        path,
        index,
        &format!("{ffn_prefix}.norm.weight"),
        &format!("blk.{layer_index}.ffn_norm.weight"),
        &norm_shape,
    )?;

    let gate_up_shape = [spec.intermediate_size, spec.hidden_size];
    let down_shape = [spec.hidden_size, spec.intermediate_size];

    let gate_proj = gguf_disk_weight(
        path,
        index,
        cache,
        &format!("{ffn_prefix}.gate.weight"),
        &format!("blk.{layer_index}.ffn_gate.weight"),
        &gate_up_shape,
        packed_matrices,
    )?;

    let up_proj = gguf_disk_weight(
        path,
        index,
        cache,
        &format!("{ffn_prefix}.up.weight"),
        &format!("blk.{layer_index}.ffn_up.weight"),
        &gate_up_shape,
        packed_matrices,
    )?;

    let down_proj = gguf_disk_weight(
        path,
        index,
        cache,
        &format!("{ffn_prefix}.down.weight"),
        &format!("blk.{layer_index}.ffn_down.weight"),
        &down_shape,
        packed_matrices,
    )?;

    let ffn = Ffn::new(
        Linear::new(format!("{ffn_prefix}.gate"), gate_proj, None),
        Linear::new(format!("{ffn_prefix}.up"), up_proj, None),
        Linear::new(format!("{ffn_prefix}.down"), down_proj, None),
    );

    let ffn_block = FfnBlock::new(ffn_prefix, ffn_norm, spec.rms_norm_epsilon, ffn);

    Ok(TransformerBlock::new(attention_block, ffn_block))
}

fn infer_gguf_model_spec(index: &GgufFileIndex) -> io::Result<ModelSpec> {
    match index.architecture() {
        Some("llama") => {}
        Some(architecture) => {
            return Err(invalid_data(format!(
                "direct GGUF execution currently supports llama architecture only, found {architecture}"
            )));
        }
        None => {
            return Err(invalid_data("GGUF metadata missing general.architecture"));
        }
    }

    let vocab_size = gguf_metadata_usize(index, "llama.vocab_size")?;
    let hidden_size = gguf_metadata_usize(index, "llama.embedding_length")?;
    let intermediate_size = gguf_metadata_usize(index, "llama.feed_forward_length")?;
    let layer_count = gguf_metadata_usize(index, "llama.block_count")?;
    let num_attention_heads = gguf_metadata_usize(index, "llama.attention.head_count")?;
    let num_key_value_heads = gguf_metadata_usize(index, "llama.attention.head_count_kv")?;
    let rope_theta = gguf_metadata_f32(index, "llama.rope.freq_base")?;
    let rms_norm_epsilon = gguf_metadata_f32(index, "llama.attention.layer_norm_rms_epsilon")?;

    for (name, value) in [
        ("vocab size", vocab_size),
        ("hidden size", hidden_size),
        ("intermediate size", intermediate_size),
        ("layer count", layer_count),
        ("attention head count", num_attention_heads),
        ("key/value head count", num_key_value_heads),
    ] {
        if value == 0 {
            return Err(invalid_data(format!(
                "GGUF {name} must be greater than zero"
            )));
        }
    }

    if !hidden_size.is_multiple_of(num_attention_heads) {
        return Err(invalid_data(format!(
            "hidden size {hidden_size} is not divisible by attention head count {num_attention_heads}"
        )));
    }

    if !num_attention_heads.is_multiple_of(num_key_value_heads) {
        return Err(invalid_data(format!(
            "attention head count {num_attention_heads} must be divisible by key/value head count {num_key_value_heads}"
        )));
    }

    if !rope_theta.is_finite() || rope_theta <= 0.0 {
        return Err(invalid_data(
            "GGUF rope theta must be finite and greater than zero",
        ));
    }

    if !rms_norm_epsilon.is_finite() || rms_norm_epsilon <= 0.0 {
        return Err(invalid_data(
            "GGUF RMSNorm epsilon must be finite and greater than zero",
        ));
    }

    let head_dim = hidden_size / num_attention_heads;

    if !head_dim.is_multiple_of(2) {
        return Err(invalid_data(format!(
            "attention head dimension must be even for current RoPE implementation, got {head_dim}"
        )));
    }

    let spec = ModelSpec {
        vocab_size,
        hidden_size,
        intermediate_size,
        layer_count,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        rope_theta,
        rms_norm_epsilon,
    };

    validate_gguf_model_spec(index, spec)?;

    Ok(spec)
}

fn validate_gguf_model_spec(index: &GgufFileIndex, spec: ModelSpec) -> io::Result<()> {
    let embedding_shape = [spec.vocab_size, spec.hidden_size];
    checked_gguf_tensor(index, "token_embd.weight", &embedding_shape)?;

    let norm_shape = [spec.hidden_size];
    checked_gguf_tensor(index, "output_norm.weight", &norm_shape)?;

    let lm_head_source = if index.tensor("output.weight").is_some() {
        "output.weight"
    } else {
        "token_embd.weight"
    };
    checked_gguf_tensor(index, lm_head_source, &embedding_shape)?;

    let gate_up_shape = [spec.intermediate_size, spec.hidden_size];
    let down_shape = [spec.hidden_size, spec.intermediate_size];

    for layer_index in 0..spec.layer_count {
        checked_gguf_tensor(
            index,
            &format!("blk.{layer_index}.attn_norm.weight"),
            &norm_shape,
        )?;

        checked_gguf_tensor(
            index,
            &format!("blk.{layer_index}.attn_q.weight"),
            &attention_projection_shape(spec, "q_proj")?,
        )?;

        checked_gguf_tensor(
            index,
            &format!("blk.{layer_index}.attn_k.weight"),
            &attention_projection_shape(spec, "k_proj")?,
        )?;

        checked_gguf_tensor(
            index,
            &format!("blk.{layer_index}.attn_v.weight"),
            &attention_projection_shape(spec, "v_proj")?,
        )?;

        checked_gguf_tensor(
            index,
            &format!("blk.{layer_index}.attn_output.weight"),
            &attention_projection_shape(spec, "o_proj")?,
        )?;

        checked_gguf_tensor(
            index,
            &format!("blk.{layer_index}.ffn_norm.weight"),
            &norm_shape,
        )?;

        checked_gguf_tensor(
            index,
            &format!("blk.{layer_index}.ffn_gate.weight"),
            &gate_up_shape,
        )?;

        checked_gguf_tensor(
            index,
            &format!("blk.{layer_index}.ffn_up.weight"),
            &gate_up_shape,
        )?;

        checked_gguf_tensor(
            index,
            &format!("blk.{layer_index}.ffn_down.weight"),
            &down_shape,
        )?;
    }

    Ok(())
}

fn plan_gguf_packed_matrices(
    index: &GgufFileIndex,
    spec: ModelSpec,
    ram_budget_bytes: usize,
) -> io::Result<PackedGgufPlan> {
    let (packed_bytes, contains_q8_0) = packed_gguf_matrix_requirements(index, spec)?;

    if packed_bytes <= ram_budget_bytes {
        return Ok(PackedGgufPlan {
            enabled: true,
            cache_budget_bytes: ram_budget_bytes - packed_bytes,
        });
    }

    if contains_q8_0 {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "GGUF Q8_0 packed matrices require {packed_bytes} RAM bytes, budget is {ram_budget_bytes}"
            ),
        ));
    }

    Ok(PackedGgufPlan {
        enabled: false,
        cache_budget_bytes: ram_budget_bytes,
    })
}

fn packed_gguf_matrix_requirements(
    index: &GgufFileIndex,
    spec: ModelSpec,
) -> io::Result<(usize, bool)> {
    let mut packed_bytes = 0_usize;
    let mut contains_q8_0 = false;

    let mut account = |source_name: &str, expected_shape: &[usize]| -> io::Result<()> {
        let info = checked_gguf_tensor(index, source_name, expected_shape)?;

        if matches!(info.ggml_type, GGML_TYPE_F16 | GGML_TYPE_Q8_0) {
            let storage_bytes = usize::try_from(info.storage_byte_len()?).map_err(|_| {
                invalid_data(format!(
                    "GGUF packed matrix byte length does not fit usize: {source_name}"
                ))
            })?;

            packed_bytes = packed_bytes
                .checked_add(storage_bytes)
                .ok_or_else(|| invalid_data("GGUF packed matrix RAM requirement overflow"))?;
        }

        contains_q8_0 |= info.ggml_type == GGML_TYPE_Q8_0;

        Ok(())
    };

    let embedding_shape = [spec.vocab_size, spec.hidden_size];
    let lm_head_source = if index.tensor("output.weight").is_some() {
        "output.weight"
    } else {
        "token_embd.weight"
    };

    account(lm_head_source, &embedding_shape)?;

    let gate_up_shape = [spec.intermediate_size, spec.hidden_size];
    let down_shape = [spec.hidden_size, spec.intermediate_size];

    for layer_index in 0..spec.layer_count {
        account(
            &format!("blk.{layer_index}.attn_q.weight"),
            &attention_projection_shape(spec, "q_proj")?,
        )?;
        account(
            &format!("blk.{layer_index}.attn_k.weight"),
            &attention_projection_shape(spec, "k_proj")?,
        )?;
        account(
            &format!("blk.{layer_index}.attn_v.weight"),
            &attention_projection_shape(spec, "v_proj")?,
        )?;
        account(
            &format!("blk.{layer_index}.attn_output.weight"),
            &attention_projection_shape(spec, "o_proj")?,
        )?;
        account(
            &format!("blk.{layer_index}.ffn_gate.weight"),
            &gate_up_shape,
        )?;
        account(&format!("blk.{layer_index}.ffn_up.weight"), &gate_up_shape)?;
        account(&format!("blk.{layer_index}.ffn_down.weight"), &down_shape)?;
    }

    Ok((packed_bytes, contains_q8_0))
}

fn gguf_disk_weight(
    path: &Path,
    index: &GgufFileIndex,
    cache: &RamCache,
    runtime_name: &str,
    source_name: &str,
    expected_shape: &[usize],
    packed_matrices: bool,
) -> io::Result<Weight> {
    let info = checked_gguf_tensor(index, source_name, expected_shape)?;

    if packed_matrices {
        match info.ggml_type {
            GGML_TYPE_F16 => {
                let matrix = read_f16_matrix(path, &info)?;

                io_trace::record_read(runtime_name, info.storage_byte_len()?);

                return Ok(Weight::resident_f16(matrix));
            }

            GGML_TYPE_Q8_0 => {
                let matrix = read_q8_0_matrix(path, &info)?;

                io_trace::record_read(runtime_name, info.storage_byte_len()?);

                return Ok(Weight::resident_q8_0(matrix));
            }

            _ => {}
        }
    }

    Weight::cached_gguf_disk(
        path.to_path_buf(),
        runtime_name.to_string(),
        info,
        cache.clone(),
    )
}

fn load_gguf_resident_tensor(
    path: &Path,
    index: &GgufFileIndex,
    runtime_name: &str,
    source_name: &str,
    expected_shape: &[usize],
) -> io::Result<Tensor> {
    let info = checked_gguf_tensor(index, source_name, expected_shape)?;

    let tensor = read_gguf_tensor(path, &info)?;

    io_trace::record_read(runtime_name, info.storage_byte_len()?);

    Ok(tensor)
}

fn checked_gguf_tensor(
    index: &GgufFileIndex,
    source_name: &str,
    expected_shape: &[usize],
) -> io::Result<GgufTensorInfo> {
    let info = index
        .tensor(source_name)
        .ok_or_else(|| invalid_data(format!("missing GGUF tensor: {source_name}")))?;

    let shape = info.engine_shape()?;

    if shape.as_slice() != expected_shape {
        return Err(invalid_data(format!(
            "GGUF tensor shape mismatch for {source_name}: expected {expected_shape:?}, got {shape:?}"
        )));
    }

    Ok(info.clone())
}

fn gguf_metadata_usize(index: &GgufFileIndex, key: &str) -> io::Result<usize> {
    let value = index
        .metadata(key)
        .and_then(|value| value.as_u64())
        .ok_or_else(|| invalid_data(format!("missing or invalid GGUF integer metadata: {key}")))?;

    usize::try_from(value)
        .map_err(|_| invalid_data(format!("GGUF metadata does not fit usize: {key}={value}")))
}

fn gguf_metadata_f32(index: &GgufFileIndex, key: &str) -> io::Result<f32> {
    index
        .metadata(key)
        .and_then(|value| value.as_f32())
        .ok_or_else(|| invalid_data(format!("missing or invalid GGUF float metadata: {key}")))
}

fn infer_model_spec(index: &ModelIndex) -> io::Result<ModelSpec> {
    let (vocab_size, hidden_size, layer_count, rope_theta) = match index.metadata() {
        Some(metadata) => {
            if metadata.vocab_size == 0 {
                return Err(invalid_data(
                    "model metadata vocab size must be greater than zero",
                ));
            }

            if metadata.hidden_size == 0 {
                return Err(invalid_data(
                    "model metadata hidden size must be greater than zero",
                ));
            }

            if metadata.layer_count == 0 {
                return Err(invalid_data(
                    "model metadata layer count must be greater than zero",
                ));
            }

            if !metadata.rope_theta.is_finite() || metadata.rope_theta <= 0.0 {
                return Err(invalid_data(
                    "model rope theta must be finite and greater than zero",
                ));
            }

            let detected_layers = transformer_layer_count(index)?;

            if detected_layers != metadata.layer_count {
                return Err(invalid_data(format!(
                    "model metadata layer count mismatch: metadata says {}, tensor structure contains {detected_layers}",
                    metadata.layer_count
                )));
            }

            (
                metadata.vocab_size,
                metadata.hidden_size,
                metadata.layer_count,
                metadata.rope_theta,
            )
        }

        None => {
            let embedding = index
                .get("tok_embeddings.weight")
                .ok_or_else(|| invalid_data("missing tensor: tok_embeddings.weight"))?;

            if embedding.shape.len() != 2 {
                return Err(invalid_data(format!(
                    "tok_embeddings.weight must be rank 2, got shape {:?}",
                    embedding.shape
                )));
            }

            let vocab_size = embedding.shape[0];
            let hidden_size = embedding.shape[1];

            if vocab_size == 0 {
                return Err(invalid_data("model vocab size must be greater than zero"));
            }

            if hidden_size == 0 {
                return Err(invalid_data("model hidden size must be greater than zero"));
            }

            let layer_count = transformer_layer_count(index)?;

            (vocab_size, hidden_size, layer_count, DEFAULT_ROPE_THETA)
        }
    };

    let intermediate_size = infer_intermediate_size(index, hidden_size)?;

    let (num_attention_heads, num_key_value_heads) = match index.attention_metadata() {
        Some(attention) => (attention.num_attention_heads, attention.num_key_value_heads),
        None => (1, 1),
    };

    if num_attention_heads == 0 {
        return Err(invalid_data(
            "attention head count must be greater than zero",
        ));
    }

    if num_key_value_heads == 0 {
        return Err(invalid_data(
            "key/value head count must be greater than zero",
        ));
    }

    if !hidden_size.is_multiple_of(num_attention_heads) {
        return Err(invalid_data(format!(
            "hidden size {hidden_size} is not divisible by attention head count {num_attention_heads}"
        )));
    }

    if !num_attention_heads.is_multiple_of(num_key_value_heads) {
        return Err(invalid_data(format!(
            "attention head count {num_attention_heads} must be divisible by key/value head count {num_key_value_heads}"
        )));
    }

    let head_dim = hidden_size / num_attention_heads;

    if !head_dim.is_multiple_of(2) {
        return Err(invalid_data(format!(
            "attention head dimension must be even for current RoPE implementation, got {head_dim}"
        )));
    }

    /*
    V5 stores RMSNorm epsilon explicitly.

    V1-V4 had no normalization metadata, so preserve
    their historical runtime behavior exactly.
    */
    let rms_norm_epsilon = match index.normalization_metadata() {
        Some(normalization) => {
            let epsilon = normalization.rms_norm_epsilon;

            if !epsilon.is_finite() || epsilon <= 0.0 {
                return Err(invalid_data(
                    "RMSNorm epsilon must be finite and greater than zero",
                ));
            }

            epsilon
        }

        None => LEGACY_RMS_NORM_EPSILON,
    };

    let spec = ModelSpec {
        vocab_size,
        hidden_size,
        intermediate_size,
        layer_count,

        num_attention_heads,
        num_key_value_heads,
        head_dim,

        rope_theta,
        rms_norm_epsilon,
    };

    key_value_width(spec)?;
    validate_model_spec(index, spec)?;

    Ok(spec)
}

fn infer_intermediate_size(index: &ModelIndex, hidden_size: usize) -> io::Result<usize> {
    let name = "layers.0.ffn.gate.weight";

    let entry = index
        .get(name)
        .ok_or_else(|| invalid_data(format!("missing tensor: {name}")))?;

    if entry.shape.len() != 2 {
        return Err(invalid_data(format!(
            "{name} must be rank 2, got shape {:?}",
            entry.shape
        )));
    }

    let intermediate_size = entry.shape[0];
    let input_size = entry.shape[1];

    if intermediate_size == 0 {
        return Err(invalid_data(
            "model intermediate size must be greater than zero",
        ));
    }

    if input_size != hidden_size {
        return Err(invalid_data(format!(
            "{name} input size mismatch: expected hidden size {hidden_size}, got {input_size}"
        )));
    }

    Ok(intermediate_size)
}

fn validate_model_spec(index: &ModelIndex, spec: ModelSpec) -> io::Result<()> {
    let embedding_shape = [spec.vocab_size, spec.hidden_size];

    checked_entry(index, "tok_embeddings.weight", &embedding_shape)?;

    let norm_shape = [spec.hidden_size];

    checked_entry(index, "model.norm.weight", &norm_shape)?;

    let lm_head_shape = [spec.vocab_size, spec.hidden_size];

    checked_entry(index, "lm_head.weight", &lm_head_shape)?;

    let gate_up_shape = [spec.intermediate_size, spec.hidden_size];
    let down_shape = [spec.hidden_size, spec.intermediate_size];

    for layer_index in 0..spec.layer_count {
        let attention_norm = format!("layers.{layer_index}.attn.norm.weight");

        checked_entry(index, &attention_norm, &norm_shape)?;

        for projection in ATTENTION_PROJECTIONS {
            let name = format!("layers.{layer_index}.attn.{projection}.weight");
            let shape = attention_projection_shape(spec, projection)?;

            checked_entry(index, &name, &shape)?;
        }

        let ffn_norm = format!("layers.{layer_index}.ffn.norm.weight");

        checked_entry(index, &ffn_norm, &norm_shape)?;

        let gate_name = format!("layers.{layer_index}.ffn.gate.weight");
        checked_entry(index, &gate_name, &gate_up_shape)?;

        let up_name = format!("layers.{layer_index}.ffn.up.weight");
        checked_entry(index, &up_name, &gate_up_shape)?;

        let down_name = format!("layers.{layer_index}.ffn.down.weight");
        checked_entry(index, &down_name, &down_shape)?;
    }

    Ok(())
}

fn attention_projection_shape(spec: ModelSpec, projection: &str) -> io::Result<[usize; 2]> {
    match projection {
        "q_proj" | "o_proj" => Ok([spec.hidden_size, spec.hidden_size]),

        "k_proj" | "v_proj" => Ok([key_value_width(spec)?, spec.hidden_size]),

        _ => Err(invalid_data(format!(
            "unknown attention projection: {projection}"
        ))),
    }
}

fn key_value_width(spec: ModelSpec) -> io::Result<usize> {
    spec.num_key_value_heads
        .checked_mul(spec.head_dim)
        .ok_or_else(|| invalid_data("attention key/value width overflow"))
}

fn transformer_layer_count(index: &ModelIndex) -> io::Result<usize> {
    let mut layer_count = 0_usize;

    loop {
        let name = format!("layers.{layer_count}.attn.norm.weight");

        if index.get(&name).is_none() {
            break;
        }

        layer_count = layer_count
            .checked_add(1)
            .ok_or_else(|| invalid_data("transformer layer count overflow"))?;
    }

    if layer_count == 0 {
        return Err(invalid_data("model contains no transformer layers"));
    }

    Ok(layer_count)
}

fn placement_candidate_names(index: &ModelIndex) -> io::Result<Vec<String>> {
    let spec = infer_model_spec(index)?;

    let capacity = spec
        .layer_count
        .checked_mul(7)
        .and_then(|count| count.checked_add(1))
        .ok_or_else(|| invalid_data("placement candidate count overflow"))?;

    let mut names = Vec::with_capacity(capacity);

    for layer_index in 0..spec.layer_count {
        for projection in ATTENTION_PROJECTIONS {
            names.push(format!("layers.{layer_index}.attn.{projection}.weight"));
        }

        for projection in FFN_PROJECTIONS {
            names.push(format!("layers.{layer_index}.ffn.{projection}.weight"));
        }
    }

    names.push("lm_head.weight".to_string());

    Ok(names)
}

fn plan_pinned_attention(
    index: &ModelIndex,
    ram_budget_bytes: usize,
) -> io::Result<(Vec<String>, usize)> {
    let spec = infer_model_spec(index)?;

    let mut pinned = Vec::new();
    let mut used_bytes: usize = 0;

    for layer_index in 0..spec.layer_count {
        for projection in ATTENTION_PROJECTIONS {
            let name = format!("layers.{layer_index}.attn.{projection}.weight");
            let shape = attention_projection_shape(spec, projection)?;
            let entry = checked_entry(index, &name, &shape)?;

            let resident_bytes = entry.resident_byte_len()?;

            let bytes = usize::try_from(resident_bytes).map_err(|_| {
                invalid_data(format!(
                    "resident tensor byte length does not fit usize: {name}"
                ))
            })?;

            let next_used = used_bytes
                .checked_add(bytes)
                .ok_or_else(|| invalid_data("pinned weight resident byte count overflow"))?;

            if next_used > ram_budget_bytes {
                continue;
            }

            pinned.push(name);
            used_bytes = next_used;
        }
    }

    Ok((pinned, used_bytes))
}

fn load_resident_tensor(
    index: &ModelIndex,
    name: &str,
    expected_shape: &[usize],
) -> io::Result<Tensor> {
    let entry = checked_entry(index, name, expected_shape)?;

    index.load(&entry.name)
}

fn placed_weight(
    path: &Path,
    index: &ModelIndex,
    cache: &RamCache,
    pinned_names: &[String],
    name: &str,
    expected_shape: &[usize],
) -> io::Result<Weight> {
    let entry = checked_entry(index, name, expected_shape)?;

    let is_pinned = pinned_names.iter().any(|pinned| pinned == name);

    if is_pinned {
        return Ok(Weight::resident(index.load(&entry.name)?));
    }

    Ok(Weight::cached_disk(
        path.to_path_buf(),
        entry,
        cache.clone(),
    ))
}

fn checked_entry(
    index: &ModelIndex,
    name: &str,
    expected_shape: &[usize],
) -> io::Result<TensorIndexEntry> {
    let entry = index
        .get(name)
        .ok_or_else(|| invalid_data(format!("missing tensor: {name}")))?;

    if entry.shape.as_slice() != expected_shape {
        return Err(invalid_data(format!(
            "tensor shape mismatch for {name}: expected {expected_shape:?}, got {:?}",
            entry.shape
        )));
    }

    Ok(entry.clone())
}

fn invalid_data(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::inference::generation::generate_greedy;
    use crate::loader::model_file::{
        AttentionMetadata, ModelMetadata, NamedTensor, NormalizationMetadata, write_model,
        write_model_v4_quantized_with_metadata, write_model_v5_quantized_with_metadata,
    };
    use crate::storage::{cache_trace, io_trace};
    use crate::trace;

    static FILE_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_model_path() -> PathBuf {
        let id = FILE_ID.fetch_add(1, Ordering::Relaxed);

        std::env::temp_dir().join(format!(
            "magic-engine-model-{}-{id}.mge",
            std::process::id(),
        ))
    }

    fn toy_model_tensors() -> Vec<NamedTensor> {
        generic_model_tensors(1, 3, 2, 2)
    }

    fn two_layer_model_tensors() -> Vec<NamedTensor> {
        generic_model_tensors(2, 3, 2, 2)
    }

    fn generic_model_tensors(
        layer_count: usize,
        vocab_size: usize,
        hidden_size: usize,
        intermediate_size: usize,
    ) -> Vec<NamedTensor> {
        model_tensors_with_attention(
            layer_count,
            vocab_size,
            hidden_size,
            intermediate_size,
            1,
            1,
        )
    }

    fn model_tensors_with_attention(
        layer_count: usize,
        vocab_size: usize,
        hidden_size: usize,
        intermediate_size: usize,
        num_attention_heads: usize,
        num_key_value_heads: usize,
    ) -> Vec<NamedTensor> {
        assert!(num_attention_heads > 0);
        assert!(num_key_value_heads > 0);
        assert!(hidden_size.is_multiple_of(num_attention_heads));

        let head_dim = hidden_size / num_attention_heads;
        let kv_width = num_key_value_heads * head_dim;

        let embedding = if vocab_size == 3 && hidden_size == 2 {
            Tensor::new(&[3, 2], vec![1.0, 1.0, 1.0, -1.0, -1.0, 1.0])
        } else {
            let mut data = Vec::with_capacity(vocab_size * hidden_size);

            for token in 0..vocab_size {
                for dimension in 0..hidden_size {
                    data.push((token + dimension + 1) as f32);
                }
            }

            Tensor::new(&[vocab_size, hidden_size], data)
        };

        let mut tensors = vec![NamedTensor {
            name: "tok_embeddings.weight".to_string(),
            tensor: embedding,
        }];

        for layer_index in 0..layer_count {
            tensors.extend(layer_tensors(
                layer_index,
                hidden_size,
                intermediate_size,
                kv_width,
            ));
        }

        tensors.push(NamedTensor {
            name: "model.norm.weight".to_string(),
            tensor: norm_weight(hidden_size),
        });

        let lm_head = if vocab_size == 3 && hidden_size == 2 {
            Tensor::new(&[3, 2], vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        } else {
            let mut data = vec![0.0; vocab_size * hidden_size];

            for row in 0..vocab_size {
                let column = row % hidden_size;
                data[row * hidden_size + column] = 1.0;
            }

            Tensor::new(&[vocab_size, hidden_size], data)
        };

        tensors.push(NamedTensor {
            name: "lm_head.weight".to_string(),
            tensor: lm_head,
        });

        tensors
    }

    fn layer_tensors(
        layer_index: usize,
        hidden_size: usize,
        intermediate_size: usize,
        kv_width: usize,
    ) -> Vec<NamedTensor> {
        vec![
            NamedTensor {
                name: format!("layers.{layer_index}.attn.norm.weight"),
                tensor: norm_weight(hidden_size),
            },
            NamedTensor {
                name: format!("layers.{layer_index}.attn.q_proj.weight"),
                tensor: matrix_weight(hidden_size, hidden_size),
            },
            NamedTensor {
                name: format!("layers.{layer_index}.attn.k_proj.weight"),
                tensor: matrix_weight(kv_width, hidden_size),
            },
            NamedTensor {
                name: format!("layers.{layer_index}.attn.v_proj.weight"),
                tensor: matrix_weight(kv_width, hidden_size),
            },
            NamedTensor {
                name: format!("layers.{layer_index}.attn.o_proj.weight"),
                tensor: matrix_weight(hidden_size, hidden_size),
            },
            NamedTensor {
                name: format!("layers.{layer_index}.ffn.norm.weight"),
                tensor: norm_weight(hidden_size),
            },
            NamedTensor {
                name: format!("layers.{layer_index}.ffn.gate.weight"),
                tensor: matrix_weight(intermediate_size, hidden_size),
            },
            NamedTensor {
                name: format!("layers.{layer_index}.ffn.up.weight"),
                tensor: matrix_weight(intermediate_size, hidden_size),
            },
            NamedTensor {
                name: format!("layers.{layer_index}.ffn.down.weight"),
                tensor: matrix_weight(hidden_size, intermediate_size),
            },
        ]
    }

    fn norm_weight(hidden_size: usize) -> Tensor {
        Tensor::new(&[hidden_size], vec![1.0; hidden_size])
    }

    fn matrix_weight(rows: usize, columns: usize) -> Tensor {
        let mut data = vec![0.0; rows * columns];

        for index in 0..rows.min(columns) {
            data[index * columns + index] = 1.0;
        }

        Tensor::new(&[rows, columns], data)
    }

    fn run_with_policy(
        ram_budget_bytes: usize,
        policy: ToyPlacementPolicy,
    ) -> (Vec<usize>, u64, u64) {
        let path = temp_model_path();

        write_model(&path, &toy_model_tensors()).expect("failed to write toy model");

        let model = load_toy_language_model_with_placement(&path, ram_budget_bytes, policy)
            .expect("failed to load toy model");

        trace::init();
        io_trace::init();
        cache_trace::init();

        let mut cache = model.new_cache();

        let tokens = generate_greedy(&model, 0, 4, &mut cache);

        let reads = io_trace::read_count();
        let bytes = io_trace::total_bytes();

        fs::remove_file(&path).expect("failed to remove toy model");

        (tokens, reads, bytes)
    }

    #[test]
    fn infers_model_dimensions_from_index() {
        let path = temp_model_path();

        write_model(&path, &generic_model_tensors(3, 7, 4, 6))
            .expect("failed to write generic model");

        let index = ModelIndex::open(&path).expect("failed to open model index");

        let spec = infer_model_spec(&index).expect("failed to infer model spec");

        fs::remove_file(&path).expect("failed to remove generic model");

        assert_eq!(
            spec,
            ModelSpec {
                vocab_size: 7,
                hidden_size: 4,
                intermediate_size: 6,
                layer_count: 3,

                num_attention_heads: 1,
                num_key_value_heads: 1,
                head_dim: 4,

                rope_theta: DEFAULT_ROPE_THETA,
                rms_norm_epsilon: LEGACY_RMS_NORM_EPSILON,
            }
        );
    }

    #[test]
    fn v4_model_spec_reads_attention_heads() {
        let path = temp_model_path();

        let tensors = model_tensors_with_attention(1, 5, 4, 6, 2, 2);

        write_model_v4_quantized_with_metadata(
            &path,
            ModelMetadata {
                vocab_size: 5,
                hidden_size: 4,
                layer_count: 1,
                rope_theta: 5_000.0,
            },
            AttentionMetadata {
                num_attention_heads: 2,
                num_key_value_heads: 2,
            },
            &tensors,
            &[],
        )
        .expect("failed to write multi-head model");

        let index = ModelIndex::open(&path).expect("failed to index multi-head model");

        let spec = infer_model_spec(&index).expect("failed to infer multi-head model spec");

        fs::remove_file(&path).expect("failed to remove multi-head model");

        assert_eq!(
            spec,
            ModelSpec {
                vocab_size: 5,
                hidden_size: 4,
                intermediate_size: 6,
                layer_count: 1,

                num_attention_heads: 2,
                num_key_value_heads: 2,
                head_dim: 2,

                rope_theta: 5_000.0,
                rms_norm_epsilon: LEGACY_RMS_NORM_EPSILON,
            }
        );
    }

    #[test]
    fn v5_model_spec_reads_rms_norm_epsilon() {
        let path = temp_model_path();

        let tensors = model_tensors_with_attention(1, 5, 4, 6, 2, 2);

        write_model_v5_quantized_with_metadata(
            &path,
            ModelMetadata {
                vocab_size: 5,
                hidden_size: 4,
                layer_count: 1,
                rope_theta: 10_000.0,
            },
            AttentionMetadata {
                num_attention_heads: 2,
                num_key_value_heads: 2,
            },
            NormalizationMetadata {
                rms_norm_epsilon: 1e-5,
            },
            &tensors,
            &[],
        )
        .expect("failed to write v5 model");

        let index = ModelIndex::open(&path).expect("failed to open v5 model");

        let spec = infer_model_spec(&index).expect("failed to infer v5 model spec");

        fs::remove_file(&path).expect("failed to remove v5 model");

        assert_eq!(spec.rms_norm_epsilon, 1e-5);
        assert_eq!(spec.num_attention_heads, 2);
        assert_eq!(spec.num_key_value_heads, 2);
    }

    #[test]
    fn v5_epsilon_keeps_zero_embedding_inference_finite() {
        let path = temp_model_path();

        let mut tensors = model_tensors_with_attention(1, 5, 4, 6, 2, 2);

        let embedding = tensors
            .iter_mut()
            .find(|tensor| tensor.name == "tok_embeddings.weight")
            .expect("missing embedding fixture");

        embedding.tensor.data[0..4].fill(0.0);

        write_model_v5_quantized_with_metadata(
            &path,
            ModelMetadata {
                vocab_size: 5,
                hidden_size: 4,
                layer_count: 1,
                rope_theta: 10_000.0,
            },
            AttentionMetadata {
                num_attention_heads: 2,
                num_key_value_heads: 2,
            },
            NormalizationMetadata {
                rms_norm_epsilon: 1e-5,
            },
            &tensors,
            &[],
        )
        .expect("failed to write zero-embedding v5 model");

        let model = load_toy_language_model_with_cache(&path, 0).expect("failed to load v5 model");

        let mut cache = model.new_cache();

        let logits = model.forward_step(0, &mut cache);

        fs::remove_file(&path).expect("failed to remove v5 model");

        assert!(logits.data.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn gqa_model_spec_uses_compact_kv_width() {
        let path = temp_model_path();

        let tensors = model_tensors_with_attention(1, 5, 8, 12, 4, 2);

        write_model_v4_quantized_with_metadata(
            &path,
            ModelMetadata {
                vocab_size: 5,
                hidden_size: 8,
                layer_count: 1,
                rope_theta: 10_000.0,
            },
            AttentionMetadata {
                num_attention_heads: 4,
                num_key_value_heads: 2,
            },
            &tensors,
            &[],
        )
        .expect("failed to write gqa model");

        let index = ModelIndex::open(&path).expect("failed to open gqa model");

        let spec = infer_model_spec(&index).expect("failed to infer gqa spec");

        assert_eq!(spec.head_dim, 2);
        assert_eq!(
            key_value_width(spec).expect("failed to compute kv width"),
            4
        );

        let key = index
            .get("layers.0.attn.k_proj.weight")
            .expect("missing gqa key projection");

        let value = index
            .get("layers.0.attn.v_proj.weight")
            .expect("missing gqa value projection");

        assert_eq!(key.shape, vec![4, 8]);
        assert_eq!(value.shape, vec![4, 8]);

        fs::remove_file(&path).expect("failed to remove gqa model");
    }

    #[test]
    fn multi_head_model_runs_complete_transformer_step() {
        let path = temp_model_path();

        let tensors = model_tensors_with_attention(1, 5, 4, 6, 2, 2);

        write_model_v4_quantized_with_metadata(
            &path,
            ModelMetadata {
                vocab_size: 5,
                hidden_size: 4,
                layer_count: 1,
                rope_theta: 10_000.0,
            },
            AttentionMetadata {
                num_attention_heads: 2,
                num_key_value_heads: 2,
            },
            &tensors,
            &[],
        )
        .expect("failed to write two-head model");

        let model =
            load_toy_language_model_with_cache(&path, 0).expect("failed to load two-head model");

        let mut cache = model.new_cache();

        let logits = model.forward_step(0, &mut cache);

        assert_eq!(logits.shape, vec![5]);
        assert_eq!(cache.layer_len(0), 1);

        fs::remove_file(&path).expect("failed to remove two-head model");
    }

    #[test]
    fn gqa_model_runs_complete_transformer_step() {
        let path = temp_model_path();

        let tensors = model_tensors_with_attention(1, 5, 8, 12, 4, 2);

        write_model_v4_quantized_with_metadata(
            &path,
            ModelMetadata {
                vocab_size: 5,
                hidden_size: 8,
                layer_count: 1,
                rope_theta: 10_000.0,
            },
            AttentionMetadata {
                num_attention_heads: 4,
                num_key_value_heads: 2,
            },
            &tensors,
            &[],
        )
        .expect("failed to write gqa model");

        let model = load_toy_language_model_with_cache(&path, 0).expect("failed to load gqa model");

        let mut cache = model.new_cache();

        let first = model.forward_step(0, &mut cache);
        let second = model.forward_step(1, &mut cache);

        assert_eq!(first.shape, vec![5]);
        assert_eq!(second.shape, vec![5]);
        assert_eq!(cache.layer_len(0), 2);

        fs::remove_file(&path).expect("failed to remove gqa model");
    }

    #[test]
    fn loader_rejects_invalid_gqa_projection_shape() {
        let path = temp_model_path();

        let mut tensors = model_tensors_with_attention(1, 5, 8, 12, 4, 2);

        let key = tensors
            .iter_mut()
            .find(|tensor| tensor.name == "layers.0.attn.k_proj.weight")
            .expect("missing key fixture");

        key.tensor = matrix_weight(8, 8);

        write_model_v4_quantized_with_metadata(
            &path,
            ModelMetadata {
                vocab_size: 5,
                hidden_size: 8,
                layer_count: 1,
                rope_theta: 10_000.0,
            },
            AttentionMetadata {
                num_attention_heads: 4,
                num_key_value_heads: 2,
            },
            &tensors,
            &[],
        )
        .expect("failed to write malformed gqa model");

        let error = match load_toy_language_model_with_cache(&path, 0) {
            Ok(_) => panic!("wrong GQA key shape should fail"),
            Err(error) => error,
        };

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);

        fs::remove_file(&path).expect("failed to remove malformed gqa model");
    }

    #[test]
    fn loader_rejects_odd_rope_head_dimension() {
        let path = temp_model_path();

        let tensors = model_tensors_with_attention(1, 5, 6, 8, 2, 2);

        write_model_v4_quantized_with_metadata(
            &path,
            ModelMetadata {
                vocab_size: 5,
                hidden_size: 6,
                layer_count: 1,
                rope_theta: 10_000.0,
            },
            AttentionMetadata {
                num_attention_heads: 2,
                num_key_value_heads: 2,
            },
            &tensors,
            &[],
        )
        .expect("failed to write odd-head-dim model");

        let error = match load_toy_language_model_with_cache(&path, 0) {
            Ok(_) => panic!("odd head dimension should fail"),
            Err(error) => error,
        };

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);

        assert!(
            error
                .to_string()
                .contains("attention head dimension must be even")
        );

        fs::remove_file(&path).expect("failed to remove odd-head-dim model");
    }

    #[test]
    fn loader_accepts_realistic_ffn_intermediate_size() {
        let path = temp_model_path();

        write_model(&path, &generic_model_tensors(2, 5, 4, 6))
            .expect("failed to write generic model");

        let model = load_toy_language_model_with_cache(&path, 0)
            .expect("loader should accept rectangular ffn matrices");

        let mut cache = model.new_cache();

        let _ = model.forward_step(0, &mut cache);

        fs::remove_file(&path).expect("failed to remove generic model");
    }

    #[test]
    fn loader_rejects_ffn_up_dimension_mismatch() {
        let path = temp_model_path();

        let mut tensors = generic_model_tensors(1, 5, 4, 6);

        let up = tensors
            .iter_mut()
            .find(|tensor| tensor.name == "layers.0.ffn.up.weight")
            .expect("missing up projection fixture");

        up.tensor = matrix_weight(5, 4);

        write_model(&path, &tensors).expect("failed to write malformed model");

        let error = match load_toy_language_model_with_cache(&path, 0) {
            Ok(_) => panic!("mismatched ffn intermediate size should fail"),
            Err(error) => error,
        };

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);

        fs::remove_file(&path).expect("failed to remove malformed model");
    }

    #[test]
    fn loader_rejects_ffn_down_dimension_mismatch() {
        let path = temp_model_path();

        let mut tensors = generic_model_tensors(1, 5, 4, 6);

        let down = tensors
            .iter_mut()
            .find(|tensor| tensor.name == "layers.0.ffn.down.weight")
            .expect("missing down projection fixture");

        down.tensor = matrix_weight(4, 5);

        write_model(&path, &tensors).expect("failed to write malformed model");

        let error = match load_toy_language_model_with_cache(&path, 0) {
            Ok(_) => panic!("mismatched ffn down projection should fail"),
            Err(error) => error,
        };

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);

        fs::remove_file(&path).expect("failed to remove malformed model");
    }

    #[test]
    fn loader_rejects_attention_matrix_that_disagrees_with_hidden_size() {
        let path = temp_model_path();

        let mut tensors = generic_model_tensors(1, 5, 4, 6);

        let q_proj = tensors
            .iter_mut()
            .find(|tensor| tensor.name == "layers.0.attn.q_proj.weight")
            .expect("missing q projection fixture");

        q_proj.tensor = Tensor::new(&[4, 2], vec![0.0; 8]);

        write_model(&path, &tensors).expect("failed to write malformed model");

        let error = match load_toy_language_model_with_cache(&path, 0) {
            Ok(_) => panic!("mismatched attention matrix should fail"),
            Err(error) => error,
        };

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);

        fs::remove_file(&path).expect("failed to remove malformed model");
    }

    #[test]
    fn detects_single_transformer_layer() {
        let path = temp_model_path();

        write_model(&path, &toy_model_tensors()).expect("failed to write toy model");

        let index = ModelIndex::open(&path).expect("failed to open model index");

        assert_eq!(
            transformer_layer_count(&index).expect("failed to detect layer count"),
            1
        );

        fs::remove_file(&path).expect("failed to remove toy model");
    }

    #[test]
    fn detects_multiple_transformer_layers() {
        let path = temp_model_path();

        write_model(&path, &two_layer_model_tensors()).expect("failed to write two-layer model");

        let index = ModelIndex::open(&path).expect("failed to open model index");

        assert_eq!(
            transformer_layer_count(&index).expect("failed to detect layer count"),
            2
        );

        fs::remove_file(&path).expect("failed to remove two-layer model");
    }

    #[test]
    fn placement_candidates_scale_with_layer_count() {
        let path = temp_model_path();

        write_model(&path, &two_layer_model_tensors()).expect("failed to write two-layer model");

        let index = ModelIndex::open(&path).expect("failed to open model index");

        let candidates =
            placement_candidate_names(&index).expect("failed to build placement candidates");

        assert_eq!(candidates.len(), 15);

        fs::remove_file(&path).expect("failed to remove two-layer model");
    }

    #[test]
    fn two_layer_model_runs_from_disk() {
        let path = temp_model_path();

        write_model(&path, &two_layer_model_tensors()).expect("failed to write two-layer model");

        let model =
            load_toy_language_model_with_cache(&path, 248).expect("failed to load two-layer model");

        trace::init();
        io_trace::init();
        cache_trace::init();

        let mut cache = model.new_cache();

        let tokens = generate_greedy(&model, 0, 4, &mut cache);

        assert_eq!(tokens.len(), 5);
        assert_eq!(tokens[0], 0);

        assert_eq!(cache.layer_len(0), 4);
        assert_eq!(cache.layer_len(1), 4);

        assert_eq!(io_trace::read_count(), 15);
        assert_eq!(io_trace::total_bytes(), 248);

        fs::remove_file(&path).expect("failed to remove two-layer model");
    }

    #[test]
    fn model_loaded_from_file_generates_expected_tokens() {
        let (tokens, reads, bytes) =
            run_with_policy(DEFAULT_TOY_RAM_CACHE_BYTES, ToyPlacementPolicy::Lru);

        assert_eq!(tokens, vec![0, 2, 1, 0, 2]);
        assert_eq!(reads, 8);
        assert_eq!(bytes, 136);
    }

    #[test]
    fn cache_budget_changes_disk_traffic() {
        let cases = [(0, 32, 544), (32, 32, 544), (64, 32, 544), (136, 8, 136)];

        for (cache_bytes, expected_reads, expected_bytes) in cases {
            let (tokens, reads, bytes) = run_with_policy(cache_bytes, ToyPlacementPolicy::Lru);

            assert_eq!(tokens, vec![0, 2, 1, 0, 2]);
            assert_eq!(reads, expected_reads);
            assert_eq!(bytes, expected_bytes);
        }
    }

    #[test]
    fn pinned_attention_beats_lru_thrashing() {
        let (_, lru_reads, lru_bytes) = run_with_policy(64, ToyPlacementPolicy::Lru);

        let (tokens, pinned_reads, pinned_bytes) =
            run_with_policy(64, ToyPlacementPolicy::PinnedAttention);

        assert_eq!(tokens, vec![0, 2, 1, 0, 2]);

        assert_eq!(lru_reads, 32);
        assert_eq!(lru_bytes, 544);

        assert_eq!(pinned_reads, 16);
        assert_eq!(pinned_bytes, 288);
    }

    #[test]
    fn automatic_plan_matches_simulated_storage_cost() {
        let path = temp_model_path();

        write_model(&path, &toy_model_tensors()).expect("failed to write toy model");

        let calibration_model =
            load_toy_language_model_with_placement(&path, 0, ToyPlacementPolicy::Lru)
                .expect("failed to load calibration model");

        trace::init();
        io_trace::init();
        cache_trace::init();

        let mut calibration_cache = calibration_model.new_cache();

        let calibration_tokens = generate_greedy(&calibration_model, 0, 4, &mut calibration_cache);

        assert_eq!(calibration_tokens, vec![0, 2, 1, 0, 2]);

        let events = trace::events();

        let plan = build_toy_placement_plan(&path, &events, 64)
            .expect("failed to build automatic placement plan");

        assert_eq!(plan.observed_lru_bytes(), Some(136));

        assert_eq!(plan.used_bytes(), 64);
        assert_eq!(plan.len(), 4);

        assert_eq!(plan.baseline_total_bytes(), 544);

        assert_eq!(plan.predicted_preload_bytes(), 64);
        assert_eq!(plan.predicted_inference_bytes(), 288);
        assert_eq!(plan.predicted_total_bytes(), 352);
        assert_eq!(plan.predicted_total_reads(), 20);
        assert_eq!(plan.predicted_saved_bytes(), 192);

        let model =
            load_toy_language_model_with_plan(&path, &plan).expect("failed to load planned model");

        trace::init();
        io_trace::init();
        cache_trace::init();

        let mut cache = model.new_cache();

        let tokens = generate_greedy(&model, 0, 4, &mut cache);

        assert_eq!(tokens, vec![0, 2, 1, 0, 2]);

        assert_eq!(io_trace::read_count(), 16);
        assert_eq!(io_trace::total_bytes(), 288);

        fs::remove_file(&path).expect("failed to remove toy model");
    }

    #[test]
    fn model_loader_rejects_missing_tensor() {
        let path = temp_model_path();

        let mut tensors = toy_model_tensors();

        tensors.retain(|tensor| tensor.name != "lm_head.weight");

        write_model(&path, &tensors).expect("failed to write incomplete model");

        let error = match load_toy_language_model(&path) {
            Ok(_) => panic!("incomplete model should fail"),
            Err(error) => error,
        };

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);

        fs::remove_file(&path).expect("failed to remove incomplete model");
    }

    #[test]
    fn model_loader_rejects_wrong_tensor_shape() {
        let path = temp_model_path();

        let mut tensors = toy_model_tensors();

        let lm_head = tensors
            .iter_mut()
            .find(|tensor| tensor.name == "lm_head.weight")
            .expect("missing lm head fixture");

        lm_head.tensor = Tensor::new(&[2, 2], vec![1.0, 0.0, 0.0, 1.0]);

        write_model(&path, &tensors).expect("failed to write invalid model");

        let error = match load_toy_language_model(&path) {
            Ok(_) => panic!("wrong tensor shape should fail"),
            Err(error) => error,
        };

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);

        fs::remove_file(&path).expect("failed to remove invalid model");
    }
}
