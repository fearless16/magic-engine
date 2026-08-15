use std::io;
use std::path::Path;

use crate::layers::attention::Attention;
use crate::layers::attention_block::AttentionBlock;
use crate::layers::embedding::Embedding;
use crate::layers::ffn::Ffn;
use crate::layers::ffn_block::FfnBlock;
use crate::layers::linear::Linear;
use crate::layers::transformer_block::TransformerBlock;
use crate::loader::model_file::TensorIndexEntry;
use crate::loader::model_index::ModelIndex;
use crate::model::language_model::TinyLanguageModel;
use crate::model::tiny_transformer::TinyTransformer;
use crate::storage::placement::{PlacementPlan, plan_from_simulation};
use crate::storage::ram_cache::RamCache;
use crate::storage::reuse::analyze_reuse;
use crate::storage::weight::Weight;
use crate::tensor::Tensor;
use crate::trace::TraceEvent;

pub const DEFAULT_TOY_RAM_CACHE_BYTES: usize = 136;

const PINNED_ATTENTION_WEIGHTS: [&str; 4] = [
    "layers.0.attn.q_proj.weight",
    "layers.0.attn.k_proj.weight",
    "layers.0.attn.v_proj.weight",
    "layers.0.attn.o_proj.weight",
];

const TOY_PLACEMENT_CANDIDATES: [&str; 8] = [
    "layers.0.attn.q_proj.weight",
    "layers.0.attn.k_proj.weight",
    "layers.0.attn.v_proj.weight",
    "layers.0.attn.o_proj.weight",
    "layers.0.ffn.gate.weight",
    "layers.0.ffn.up.weight",
    "layers.0.ffn.down.weight",
    "lm_head.weight",
];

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

pub fn build_toy_placement_plan(
    path: &Path,
    events: &[TraceEvent],
    ram_budget_bytes: usize,
) -> io::Result<PlacementPlan> {
    let index = ModelIndex::open(path)?;

    let reuse_stats = analyze_reuse(events, &TOY_PLACEMENT_CANDIDATES)?;

    plan_from_simulation(
        &index,
        events,
        &reuse_stats,
        &TOY_PLACEMENT_CANDIDATES,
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

    let cache = RamCache::new(ram_budget_bytes - pinned_bytes);

    let embedding_weight = load_resident_tensor(index, "tok_embeddings.weight", &[3, 2])?;

    let attention_norm = load_resident_tensor(index, "layers.0.attn.norm.weight", &[2])?;

    let ffn_norm = load_resident_tensor(index, "layers.0.ffn.norm.weight", &[2])?;

    let final_norm = load_resident_tensor(index, "model.norm.weight", &[2])?;

    let q_proj = placed_weight(
        path,
        index,
        &cache,
        pinned_names,
        "layers.0.attn.q_proj.weight",
        &[2, 2],
    )?;

    let k_proj = placed_weight(
        path,
        index,
        &cache,
        pinned_names,
        "layers.0.attn.k_proj.weight",
        &[2, 2],
    )?;

    let v_proj = placed_weight(
        path,
        index,
        &cache,
        pinned_names,
        "layers.0.attn.v_proj.weight",
        &[2, 2],
    )?;

    let o_proj = placed_weight(
        path,
        index,
        &cache,
        pinned_names,
        "layers.0.attn.o_proj.weight",
        &[2, 2],
    )?;

    let gate_proj = placed_weight(
        path,
        index,
        &cache,
        pinned_names,
        "layers.0.ffn.gate.weight",
        &[2, 2],
    )?;

    let up_proj = placed_weight(
        path,
        index,
        &cache,
        pinned_names,
        "layers.0.ffn.up.weight",
        &[2, 2],
    )?;

    let down_proj = placed_weight(
        path,
        index,
        &cache,
        pinned_names,
        "layers.0.ffn.down.weight",
        &[2, 2],
    )?;

    let lm_head_weight =
        placed_weight(path, index, &cache, pinned_names, "lm_head.weight", &[3, 2])?;

    let attention = Attention::new(
        Linear::new("layers.0.attn.q_proj", q_proj, None),
        Linear::new("layers.0.attn.k_proj", k_proj, None),
        Linear::new("layers.0.attn.v_proj", v_proj, None),
        Linear::new("layers.0.attn.o_proj", o_proj, None),
    );

    let attention_block = AttentionBlock::new("layers.0.attn", attention_norm, 0.0, attention);

    let ffn = Ffn::new(
        Linear::new("layers.0.ffn.gate", gate_proj, None),
        Linear::new("layers.0.ffn.up", up_proj, None),
        Linear::new("layers.0.ffn.down", down_proj, None),
    );

    let ffn_block = FfnBlock::new("layers.0.ffn", ffn_norm, 0.0, ffn);

    let block = TransformerBlock::new(attention_block, ffn_block);

    let transformer = TinyTransformer::new(vec![block]);

    let embedding = Embedding::new("tok_embeddings", embedding_weight);

    let lm_head = Linear::new("lm_head", lm_head_weight, None);

    Ok(TinyLanguageModel::new(
        embedding,
        transformer,
        final_norm,
        0.0,
        lm_head,
    ))
}

fn plan_pinned_attention(
    index: &ModelIndex,
    ram_budget_bytes: usize,
) -> io::Result<(Vec<String>, usize)> {
    let mut pinned = Vec::new();

    let mut used_bytes: usize = 0;

    for name in PINNED_ATTENTION_WEIGHTS {
        let entry = checked_entry(index, name, &[2, 2])?;

        let bytes = usize::try_from(entry.byte_len)
            .map_err(|_| invalid_data(format!("tensor byte length does not fit usize: {name}")))?;

        let next_used = used_bytes
            .checked_add(bytes)
            .ok_or_else(|| invalid_data("pinned weight byte count overflow"))?;

        if next_used <= ram_budget_bytes {
            pinned.push(name.to_string());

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
    use crate::loader::model_file::{NamedTensor, write_model};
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
        vec![
            NamedTensor {
                name: "tok_embeddings.weight".to_string(),

                tensor: Tensor::new(&[3, 2], vec![1.0, 1.0, 1.0, -1.0, -1.0, 1.0]),
            },
            NamedTensor {
                name: "layers.0.attn.norm.weight".to_string(),

                tensor: Tensor::new(&[2], vec![1.0, 1.0]),
            },
            NamedTensor {
                name: "layers.0.attn.q_proj.weight".to_string(),

                tensor: identity_weight(),
            },
            NamedTensor {
                name: "layers.0.attn.k_proj.weight".to_string(),

                tensor: identity_weight(),
            },
            NamedTensor {
                name: "layers.0.attn.v_proj.weight".to_string(),

                tensor: identity_weight(),
            },
            NamedTensor {
                name: "layers.0.attn.o_proj.weight".to_string(),

                tensor: identity_weight(),
            },
            NamedTensor {
                name: "layers.0.ffn.norm.weight".to_string(),

                tensor: Tensor::new(&[2], vec![1.0, 1.0]),
            },
            NamedTensor {
                name: "layers.0.ffn.gate.weight".to_string(),

                tensor: identity_weight(),
            },
            NamedTensor {
                name: "layers.0.ffn.up.weight".to_string(),

                tensor: identity_weight(),
            },
            NamedTensor {
                name: "layers.0.ffn.down.weight".to_string(),

                tensor: identity_weight(),
            },
            NamedTensor {
                name: "model.norm.weight".to_string(),

                tensor: Tensor::new(&[2], vec![1.0, 1.0]),
            },
            NamedTensor {
                name: "lm_head.weight".to_string(),

                tensor: Tensor::new(&[3, 2], vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
            },
        ]
    }

    fn identity_weight() -> Tensor {
        Tensor::new(&[2, 2], vec![1.0, 0.0, 0.0, 1.0])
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
    fn pinned_attention_beats_lru_at_same_budget() {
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

        assert_eq!(io_trace::read_count(), 32);

        assert_eq!(io_trace::total_bytes(), 544);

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

        assert!(plan.pins("layers.0.attn.q_proj.weight"));

        assert!(plan.pins("layers.0.attn.k_proj.weight"));

        assert!(plan.pins("layers.0.attn.v_proj.weight"));

        assert!(plan.pins("layers.0.attn.o_proj.weight"));

        let full_plan = build_toy_placement_plan(&path, &events, 136)
            .expect("failed to build full-budget placement plan");

        assert!(full_plan.is_empty());

        assert_eq!(full_plan.predicted_total_bytes(), 136);

        assert_eq!(full_plan.predicted_saved_bytes(), 0);

        let model =
            load_toy_language_model_with_plan(&path, &plan).expect("failed to load planned model");

        /*
        Pinned preload happened during model load.

        Resetting I/O tracing here means the
        measurement below intentionally records
        inference traffic only.
        */
        trace::init();
        io_trace::init();
        cache_trace::init();

        let mut cache = model.new_cache();

        let tokens = generate_greedy(&model, 0, 4, &mut cache);

        fs::remove_file(&path).expect("failed to remove toy model");

        assert_eq!(tokens, vec![0, 2, 1, 0, 2]);

        assert_eq!(io_trace::read_count(), 16);

        assert_eq!(io_trace::total_bytes(), 288);

        assert_eq!(cache_trace::hit_count(), 0);

        assert_eq!(cache_trace::miss_count(), 16);

        assert_eq!(cache_trace::bypass_count(), 16);
    }

    #[test]
    fn model_loader_rejects_missing_tensor() {
        let path = temp_model_path();

        let mut tensors = toy_model_tensors();

        tensors.retain(|tensor| tensor.name != "lm_head.weight");

        write_model(&path, &tensors).expect("failed to write incomplete model");

        let error = match load_toy_language_model(&path) {
            Ok(_) => {
                panic!("incomplete model should fail");
            }

            Err(error) => error,
        };

        fs::remove_file(&path).expect("failed to remove incomplete model");

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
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
            Ok(_) => {
                panic!("wrong tensor shape should fail");
            }

            Err(error) => error,
        };

        fs::remove_file(&path).expect("failed to remove invalid model");

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }
}
