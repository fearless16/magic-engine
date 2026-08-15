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
use crate::storage::placement::{
    PlacementPlan,
    plan_from_simulation,
};
use crate::storage::ram_cache::RamCache;
use crate::storage::reuse::analyze_reuse;
use crate::storage::weight::Weight;
use crate::tensor::Tensor;
use crate::trace::TraceEvent;

pub const DEFAULT_TOY_RAM_CACHE_BYTES: usize = 136;

const ATTENTION_PROJECTIONS: [&str; 4] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
];

const FFN_PROJECTIONS: [&str; 3] = [
    "gate",
    "up",
    "down",
];

#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
)]
struct ModelSpec {
    vocab_size: usize,
    hidden_size: usize,
    layer_count: usize,
}

#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
)]
pub enum ToyPlacementPolicy {
    Lru,
    PinnedAttention,
}

impl ToyPlacementPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lru => "lru",

            Self::PinnedAttention => {
                "pinned-attention"
            }
        }
    }
}

pub fn load_toy_language_model(
    path: &Path,
) -> io::Result<TinyLanguageModel> {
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
    load_toy_language_model_with_placement(
        path,
        cache_bytes,
        ToyPlacementPolicy::Lru,
    )
}

pub fn load_toy_language_model_with_placement(
    path: &Path,
    ram_budget_bytes: usize,
    policy: ToyPlacementPolicy,
) -> io::Result<TinyLanguageModel> {
    let index =
        ModelIndex::open(path)?;

    let (
        pinned_names,
        pinned_bytes,
    ) =
        match policy {
            ToyPlacementPolicy::Lru => {
                (
                    Vec::new(),
                    0,
                )
            }

            ToyPlacementPolicy::PinnedAttention => {
                plan_pinned_attention(
                    &index,
                    ram_budget_bytes,
                )?
            }
        };

    build_model(
        path,
        &index,
        ram_budget_bytes,
        &pinned_names,
        pinned_bytes,
    )
}

pub fn build_toy_placement_plan(
    path: &Path,
    events: &[TraceEvent],
    ram_budget_bytes: usize,
) -> io::Result<PlacementPlan> {
    let index =
        ModelIndex::open(path)?;

    let candidate_names =
        placement_candidate_names(
            &index,
        )?;

    let candidate_refs =
        candidate_names
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>();

    let reuse_stats =
        analyze_reuse(
            events,
            &candidate_refs,
        )?;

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
    let index =
        ModelIndex::open(path)?;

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
    if pinned_bytes
        > ram_budget_bytes
    {
        return Err(
            invalid_data(
                "pinned weights exceed ram budget",
            ),
        );
    }

    let spec =
        infer_model_spec(
            index,
        )?;

    let cache =
        RamCache::new(
            ram_budget_bytes
                - pinned_bytes,
        );

    let embedding_shape = [
        spec.vocab_size,
        spec.hidden_size,
    ];

    let embedding_weight =
        load_resident_tensor(
            index,
            "tok_embeddings.weight",
            &embedding_shape,
        )?;

    let norm_shape = [
        spec.hidden_size,
    ];

    let final_norm =
        load_resident_tensor(
            index,
            "model.norm.weight",
            &norm_shape,
        )?;

    let mut blocks =
        Vec::with_capacity(
            spec.layer_count,
        );

    for layer_index in
        0..spec.layer_count
    {
        let block =
            build_transformer_block(
                path,
                index,
                &cache,
                pinned_names,
                layer_index,
                spec.hidden_size,
            )?;

        blocks.push(block);
    }

    let transformer =
        TinyTransformer::new(
            blocks,
        );

    let embedding =
        Embedding::new(
            "tok_embeddings",
            embedding_weight,
        );

    let lm_head_shape = [
        spec.vocab_size,
        spec.hidden_size,
    ];

    let lm_head_weight =
        placed_weight(
            path,
            index,
            &cache,
            pinned_names,
            "lm_head.weight",
            &lm_head_shape,
        )?;

    let lm_head =
        Linear::new(
            "lm_head",
            lm_head_weight,
            None,
        );

    Ok(
        TinyLanguageModel::new(
            embedding,
            transformer,
            final_norm,
            0.0,
            lm_head,
        ),
    )
}

fn build_transformer_block(
    path: &Path,
    index: &ModelIndex,
    cache: &RamCache,
    pinned_names: &[String],
    layer_index: usize,
    hidden_size: usize,
) -> io::Result<TransformerBlock> {
    let attention_prefix =
        format!(
            "layers.{layer_index}.attn"
        );

    let ffn_prefix =
        format!(
            "layers.{layer_index}.ffn"
        );

    let norm_shape = [
        hidden_size,
    ];

    let matrix_shape = [
        hidden_size,
        hidden_size,
    ];

    let attention_norm_name =
        format!(
            "{attention_prefix}.norm.weight"
        );

    let attention_norm =
        load_resident_tensor(
            index,
            &attention_norm_name,
            &norm_shape,
        )?;

    let q_name =
        format!(
            "{attention_prefix}.q_proj.weight"
        );

    let k_name =
        format!(
            "{attention_prefix}.k_proj.weight"
        );

    let v_name =
        format!(
            "{attention_prefix}.v_proj.weight"
        );

    let o_name =
        format!(
            "{attention_prefix}.o_proj.weight"
        );

    let q_proj =
        placed_weight(
            path,
            index,
            cache,
            pinned_names,
            &q_name,
            &matrix_shape,
        )?;

    let k_proj =
        placed_weight(
            path,
            index,
            cache,
            pinned_names,
            &k_name,
            &matrix_shape,
        )?;

    let v_proj =
        placed_weight(
            path,
            index,
            cache,
            pinned_names,
            &v_name,
            &matrix_shape,
        )?;

    let o_proj =
        placed_weight(
            path,
            index,
            cache,
            pinned_names,
            &o_name,
            &matrix_shape,
        )?;

    let attention =
        Attention::new(
            Linear::new(
                format!(
                    "{attention_prefix}.q_proj"
                ),
                q_proj,
                None,
            ),
            Linear::new(
                format!(
                    "{attention_prefix}.k_proj"
                ),
                k_proj,
                None,
            ),
            Linear::new(
                format!(
                    "{attention_prefix}.v_proj"
                ),
                v_proj,
                None,
            ),
            Linear::new(
                format!(
                    "{attention_prefix}.o_proj"
                ),
                o_proj,
                None,
            ),
        );

    let attention_block =
        AttentionBlock::new(
            attention_prefix,
            attention_norm,
            0.0,
            attention,
        );

    let ffn_norm_name =
        format!(
            "{ffn_prefix}.norm.weight"
        );

    let ffn_norm =
        load_resident_tensor(
            index,
            &ffn_norm_name,
            &norm_shape,
        )?;

    let gate_name =
        format!(
            "{ffn_prefix}.gate.weight"
        );

    let up_name =
        format!(
            "{ffn_prefix}.up.weight"
        );

    let down_name =
        format!(
            "{ffn_prefix}.down.weight"
        );

    let gate_proj =
        placed_weight(
            path,
            index,
            cache,
            pinned_names,
            &gate_name,
            &matrix_shape,
        )?;

    let up_proj =
        placed_weight(
            path,
            index,
            cache,
            pinned_names,
            &up_name,
            &matrix_shape,
        )?;

    let down_proj =
        placed_weight(
            path,
            index,
            cache,
            pinned_names,
            &down_name,
            &matrix_shape,
        )?;

    let ffn =
        Ffn::new(
            Linear::new(
                format!(
                    "{ffn_prefix}.gate"
                ),
                gate_proj,
                None,
            ),
            Linear::new(
                format!(
                    "{ffn_prefix}.up"
                ),
                up_proj,
                None,
            ),
            Linear::new(
                format!(
                    "{ffn_prefix}.down"
                ),
                down_proj,
                None,
            ),
        );

    let ffn_block =
        FfnBlock::new(
            ffn_prefix,
            ffn_norm,
            0.0,
            ffn,
        );

    Ok(
        TransformerBlock::new(
            attention_block,
            ffn_block,
        ),
    )
}

fn infer_model_spec(
    index: &ModelIndex,
) -> io::Result<ModelSpec> {
    let embedding =
        index
            .get(
                "tok_embeddings.weight",
            )
            .ok_or_else(|| {
                invalid_data(
                    "missing tensor: tok_embeddings.weight",
                )
            })?;

    if embedding.shape.len()
        != 2
    {
        return Err(
            invalid_data(
                format!(
                    "tok_embeddings.weight must be rank 2, got shape {:?}",
                    embedding.shape
                ),
            ),
        );
    }

    let vocab_size =
        embedding.shape[0];

    let hidden_size =
        embedding.shape[1];

    if vocab_size == 0 {
        return Err(
            invalid_data(
                "model vocab size must be greater than zero",
            ),
        );
    }

    if hidden_size == 0 {
        return Err(
            invalid_data(
                "model hidden size must be greater than zero",
            ),
        );
    }

    /*
    Current RoPE implementation operates on
    pairs of hidden values.

    This is a runtime architecture constraint,
    not a loader hardcode.
    */
    if !hidden_size
        .is_multiple_of(2)
    {
        return Err(
            invalid_data(
                format!(
                    "model hidden size must be even for current RoPE implementation, got {hidden_size}"
                ),
            ),
        );
    }

    let layer_count =
        transformer_layer_count(
            index,
        )?;

    let spec =
        ModelSpec {
            vocab_size,
            hidden_size,
            layer_count,
        };

    validate_model_spec(
        index,
        spec,
    )?;

    Ok(spec)
}

fn validate_model_spec(
    index: &ModelIndex,
    spec: ModelSpec,
) -> io::Result<()> {
    let embedding_shape = [
        spec.vocab_size,
        spec.hidden_size,
    ];

    checked_entry(
        index,
        "tok_embeddings.weight",
        &embedding_shape,
    )?;

    let norm_shape = [
        spec.hidden_size,
    ];

    checked_entry(
        index,
        "model.norm.weight",
        &norm_shape,
    )?;

    let lm_head_shape = [
        spec.vocab_size,
        spec.hidden_size,
    ];

    checked_entry(
        index,
        "lm_head.weight",
        &lm_head_shape,
    )?;

    let matrix_shape = [
        spec.hidden_size,
        spec.hidden_size,
    ];

    for layer_index in
        0..spec.layer_count
    {
        let attention_norm =
            format!(
                "layers.{layer_index}.attn.norm.weight"
            );

        checked_entry(
            index,
            &attention_norm,
            &norm_shape,
        )?;

        for projection in
            ATTENTION_PROJECTIONS
        {
            let name =
                format!(
                    "layers.{layer_index}.attn.{projection}.weight"
                );

            checked_entry(
                index,
                &name,
                &matrix_shape,
            )?;
        }

        let ffn_norm =
            format!(
                "layers.{layer_index}.ffn.norm.weight"
            );

        checked_entry(
            index,
            &ffn_norm,
            &norm_shape,
        )?;

        for projection in
            FFN_PROJECTIONS
        {
            let name =
                format!(
                    "layers.{layer_index}.ffn.{projection}.weight"
                );

            checked_entry(
                index,
                &name,
                &matrix_shape,
            )?;
        }
    }

    Ok(())
}

fn transformer_layer_count(
    index: &ModelIndex,
) -> io::Result<usize> {
    let mut layer_count =
        0_usize;

    loop {
        let name =
            format!(
                "layers.{layer_count}.attn.norm.weight"
            );

        if index
            .get(
                &name,
            )
            .is_none()
        {
            break;
        }

        layer_count =
            layer_count
                .checked_add(1)
                .ok_or_else(|| {
                    invalid_data(
                        "transformer layer count overflow",
                    )
                })?;
    }

    if layer_count == 0 {
        return Err(
            invalid_data(
                "model contains no transformer layers",
            ),
        );
    }

    Ok(layer_count)
}

fn placement_candidate_names(
    index: &ModelIndex,
) -> io::Result<Vec<String>> {
    let spec =
        infer_model_spec(
            index,
        )?;

    let capacity =
        spec.layer_count
            .checked_mul(7)
            .and_then(
                |count| {
                    count
                        .checked_add(1)
                },
            )
            .ok_or_else(|| {
                invalid_data(
                    "placement candidate count overflow",
                )
            })?;

    let mut names =
        Vec::with_capacity(
            capacity,
        );

    for layer_index in
        0..spec.layer_count
    {
        for projection in
            ATTENTION_PROJECTIONS
        {
            names.push(
                format!(
                    "layers.{layer_index}.attn.{projection}.weight"
                ),
            );
        }

        for projection in
            FFN_PROJECTIONS
        {
            names.push(
                format!(
                    "layers.{layer_index}.ffn.{projection}.weight"
                ),
            );
        }
    }

    names.push(
        "lm_head.weight"
            .to_string(),
    );

    Ok(names)
}

fn plan_pinned_attention(
    index: &ModelIndex,
    ram_budget_bytes: usize,
) -> io::Result<(
    Vec<String>,
    usize,
)> {
    let spec =
        infer_model_spec(
            index,
        )?;

    let matrix_shape = [
        spec.hidden_size,
        spec.hidden_size,
    ];

    let mut pinned =
        Vec::new();

    let mut used_bytes =
        0_usize;

    for layer_index in
        0..spec.layer_count
    {
        for projection in
            ATTENTION_PROJECTIONS
        {
            let name =
                format!(
                    "layers.{layer_index}.attn.{projection}.weight"
                );

            let entry =
                checked_entry(
                    index,
                    &name,
                    &matrix_shape,
                )?;

            let bytes =
                usize::try_from(
                    entry.byte_len,
                )
                .map_err(|_| {
                    invalid_data(
                        format!(
                            "tensor byte length does not fit usize: {name}"
                        ),
                    )
                })?;

            let next_used =
                used_bytes
                    .checked_add(
                        bytes,
                    )
                    .ok_or_else(|| {
                        invalid_data(
                            "pinned weight byte count overflow",
                        )
                    })?;

            if next_used
                > ram_budget_bytes
            {
                continue;
            }

            pinned.push(name);

            used_bytes =
                next_used;
        }
    }

    Ok((
        pinned,
        used_bytes,
    ))
}

fn load_resident_tensor(
    index: &ModelIndex,
    name: &str,
    expected_shape: &[usize],
) -> io::Result<Tensor> {
    let entry =
        checked_entry(
            index,
            name,
            expected_shape,
        )?;

    index.load(
        &entry.name,
    )
}

fn placed_weight(
    path: &Path,
    index: &ModelIndex,
    cache: &RamCache,
    pinned_names: &[String],
    name: &str,
    expected_shape: &[usize],
) -> io::Result<Weight> {
    let entry =
        checked_entry(
            index,
            name,
            expected_shape,
        )?;

    let is_pinned =
        pinned_names
            .iter()
            .any(
                |pinned| {
                    pinned == name
                },
            );

    if is_pinned {
        return Ok(
            Weight::resident(
                index.load(
                    &entry.name,
                )?,
            ),
        );
    }

    Ok(
        Weight::cached_disk(
            path.to_path_buf(),
            entry,
            cache.clone(),
        ),
    )
}

fn checked_entry(
    index: &ModelIndex,
    name: &str,
    expected_shape: &[usize],
) -> io::Result<TensorIndexEntry> {
    let entry =
        index
            .get(name)
            .ok_or_else(|| {
                invalid_data(
                    format!(
                        "missing tensor: {name}"
                    ),
                )
            })?;

    if entry.shape.as_slice()
        != expected_shape
    {
        return Err(
            invalid_data(
                format!(
                    "tensor shape mismatch for {name}: expected {expected_shape:?}, got {:?}",
                    entry.shape
                ),
            ),
        );
    }

    Ok(entry.clone())
}

fn invalid_data(
    message: impl Into<String>,
) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        message.into(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{
        AtomicU64,
        Ordering,
    };

    use crate::inference::generation::generate_greedy;
    use crate::loader::model_file::{
        NamedTensor,
        write_model,
    };
    use crate::storage::{
        cache_trace,
        io_trace,
    };
    use crate::trace;

    static FILE_ID: AtomicU64 =
        AtomicU64::new(0);

    fn temp_model_path() -> PathBuf {
        let id =
            FILE_ID.fetch_add(
                1,
                Ordering::Relaxed,
            );

        std::env::temp_dir().join(
            format!(
                "magic-engine-model-{}-{id}.mge",
                std::process::id(),
            ),
        )
    }

    fn toy_model_tensors()
        -> Vec<NamedTensor>
    {
        vec![
            NamedTensor {
                name:
                    "tok_embeddings.weight"
                        .to_string(),

                tensor:
                    Tensor::new(
                        &[3, 2],
                        vec![
                            1.0, 1.0,
                            1.0, -1.0,
                            -1.0, 1.0,
                        ],
                    ),
            },

            NamedTensor {
                name:
                    "layers.0.attn.norm.weight"
                        .to_string(),

                tensor:
                    norm_weight(2),
            },

            NamedTensor {
                name:
                    "layers.0.attn.q_proj.weight"
                        .to_string(),

                tensor:
                    identity_weight(2),
            },

            NamedTensor {
                name:
                    "layers.0.attn.k_proj.weight"
                        .to_string(),

                tensor:
                    identity_weight(2),
            },

            NamedTensor {
                name:
                    "layers.0.attn.v_proj.weight"
                        .to_string(),

                tensor:
                    identity_weight(2),
            },

            NamedTensor {
                name:
                    "layers.0.attn.o_proj.weight"
                        .to_string(),

                tensor:
                    identity_weight(2),
            },

            NamedTensor {
                name:
                    "layers.0.ffn.norm.weight"
                        .to_string(),

                tensor:
                    norm_weight(2),
            },

            NamedTensor {
                name:
                    "layers.0.ffn.gate.weight"
                        .to_string(),

                tensor:
                    identity_weight(2),
            },

            NamedTensor {
                name:
                    "layers.0.ffn.up.weight"
                        .to_string(),

                tensor:
                    identity_weight(2),
            },

            NamedTensor {
                name:
                    "layers.0.ffn.down.weight"
                        .to_string(),

                tensor:
                    identity_weight(2),
            },

            NamedTensor {
                name:
                    "model.norm.weight"
                        .to_string(),

                tensor:
                    norm_weight(2),
            },

            NamedTensor {
                name:
                    "lm_head.weight"
                        .to_string(),

                tensor:
                    Tensor::new(
                        &[3, 2],
                        vec![
                            1.0, 0.0,
                            0.0, 1.0,
                            1.0, 1.0,
                        ],
                    ),
            },
        ]
    }

    fn two_layer_model_tensors()
        -> Vec<NamedTensor>
    {
        let mut tensors =
            toy_model_tensors();

        tensors.extend(
            layer_tensors(
                1,
                2,
            ),
        );

        tensors
    }

    fn generic_model_tensors(
        layer_count: usize,
        vocab_size: usize,
        hidden_size: usize,
    ) -> Vec<NamedTensor> {
        let mut tensors =
            Vec::new();

        tensors.push(
            NamedTensor {
                name:
                    "tok_embeddings.weight"
                        .to_string(),

                tensor:
                    Tensor::new(
                        &[
                            vocab_size,
                            hidden_size,
                        ],
                        vec![
                            0.0;
                            vocab_size
                                * hidden_size
                        ],
                    ),
            },
        );

        for layer_index in
            0..layer_count
        {
            tensors.extend(
                layer_tensors(
                    layer_index,
                    hidden_size,
                ),
            );
        }

        tensors.push(
            NamedTensor {
                name:
                    "model.norm.weight"
                        .to_string(),

                tensor:
                    norm_weight(
                        hidden_size,
                    ),
            },
        );

        tensors.push(
            NamedTensor {
                name:
                    "lm_head.weight"
                        .to_string(),

                tensor:
                    Tensor::new(
                        &[
                            vocab_size,
                            hidden_size,
                        ],
                        vec![
                            0.0;
                            vocab_size
                                * hidden_size
                        ],
                    ),
            },
        );

        tensors
    }

    fn layer_tensors(
        layer_index: usize,
        hidden_size: usize,
    ) -> Vec<NamedTensor> {
        vec![
            NamedTensor {
                name:
                    format!(
                        "layers.{layer_index}.attn.norm.weight"
                    ),

                tensor:
                    norm_weight(
                        hidden_size,
                    ),
            },

            NamedTensor {
                name:
                    format!(
                        "layers.{layer_index}.attn.q_proj.weight"
                    ),

                tensor:
                    identity_weight(
                        hidden_size,
                    ),
            },

            NamedTensor {
                name:
                    format!(
                        "layers.{layer_index}.attn.k_proj.weight"
                    ),

                tensor:
                    identity_weight(
                        hidden_size,
                    ),
            },

            NamedTensor {
                name:
                    format!(
                        "layers.{layer_index}.attn.v_proj.weight"
                    ),

                tensor:
                    identity_weight(
                        hidden_size,
                    ),
            },

            NamedTensor {
                name:
                    format!(
                        "layers.{layer_index}.attn.o_proj.weight"
                    ),

                tensor:
                    identity_weight(
                        hidden_size,
                    ),
            },

            NamedTensor {
                name:
                    format!(
                        "layers.{layer_index}.ffn.norm.weight"
                    ),

                tensor:
                    norm_weight(
                        hidden_size,
                    ),
            },

            NamedTensor {
                name:
                    format!(
                        "layers.{layer_index}.ffn.gate.weight"
                    ),

                tensor:
                    identity_weight(
                        hidden_size,
                    ),
            },

            NamedTensor {
                name:
                    format!(
                        "layers.{layer_index}.ffn.up.weight"
                    ),

                tensor:
                    identity_weight(
                        hidden_size,
                    ),
            },

            NamedTensor {
                name:
                    format!(
                        "layers.{layer_index}.ffn.down.weight"
                    ),

                tensor:
                    identity_weight(
                        hidden_size,
                    ),
            },
        ]
    }

    fn norm_weight(
        hidden_size: usize,
    ) -> Tensor {
        Tensor::new(
            &[
                hidden_size,
            ],
            vec![
                1.0;
                hidden_size
            ],
        )
    }

    fn identity_weight(
        hidden_size: usize,
    ) -> Tensor {
        let mut data =
            vec![
                0.0;
                hidden_size
                    * hidden_size
            ];

        for index in
            0..hidden_size
        {
            data[
                index
                    * hidden_size
                    + index
            ] = 1.0;
        }

        Tensor::new(
            &[
                hidden_size,
                hidden_size,
            ],
            data,
        )
    }

    fn run_with_policy(
        ram_budget_bytes: usize,
        policy: ToyPlacementPolicy,
    ) -> (
        Vec<usize>,
        u64,
        u64,
    ) {
        let path =
            temp_model_path();

        write_model(
            &path,
            &toy_model_tensors(),
        )
        .expect(
            "failed to write toy model",
        );

        let model =
            load_toy_language_model_with_placement(
                &path,
                ram_budget_bytes,
                policy,
            )
            .expect(
                "failed to load toy model",
            );

        trace::init();
        io_trace::init();
        cache_trace::init();

        let mut cache =
            model.new_cache();

        let tokens =
            generate_greedy(
                &model,
                0,
                4,
                &mut cache,
            );

        let reads =
            io_trace::read_count();

        let bytes =
            io_trace::total_bytes();

        fs::remove_file(
            &path,
        )
        .expect(
            "failed to remove toy model",
        );

        (
            tokens,
            reads,
            bytes,
        )
    }

    #[test]
    fn infers_model_dimensions_from_index() {
        let path =
            temp_model_path();

        write_model(
            &path,
            &generic_model_tensors(
                3,
                7,
                4,
            ),
        )
        .expect(
            "failed to write generic model",
        );

        let index =
            ModelIndex::open(
                &path,
            )
            .expect(
                "failed to open model index",
            );

        let spec =
            infer_model_spec(
                &index,
            )
            .expect(
                "failed to infer model spec",
            );

        fs::remove_file(
            &path,
        )
        .expect(
            "failed to remove generic model",
        );

        assert_eq!(
            spec,
            ModelSpec {
                vocab_size: 7,
                hidden_size: 4,
                layer_count: 3,
            }
        );
    }

    #[test]
    fn loader_accepts_non_toy_hidden_and_vocab_sizes() {
        let path =
            temp_model_path();

        write_model(
            &path,
            &generic_model_tensors(
                2,
                5,
                4,
            ),
        )
        .expect(
            "failed to write generic model",
        );

        let model =
            load_toy_language_model_with_cache(
                &path,
                0,
            )
            .expect(
                "loader should derive dimensions from model",
            );

        let cache =
            model.new_cache();

        assert_eq!(
            cache.layer_len(0),
            0
        );

        assert_eq!(
            cache.layer_len(1),
            0
        );

        fs::remove_file(
            &path,
        )
        .expect(
            "failed to remove generic model",
        );
    }

    #[test]
    fn loader_rejects_odd_hidden_size_for_current_rope() {
        let path =
            temp_model_path();

        write_model(
            &path,
            &generic_model_tensors(
                1,
                5,
                3,
            ),
        )
        .expect(
            "failed to write odd-hidden model",
        );

        let error =
            match load_toy_language_model_with_cache(
                &path,
                0,
            ) {
                Ok(_) => {
                    panic!(
                        "odd hidden size should fail"
                    );
                }

                Err(error) => error,
            };

        fs::remove_file(
            &path,
        )
        .expect(
            "failed to remove odd-hidden model",
        );

        assert_eq!(
            error.kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn loader_rejects_layer_matrix_that_disagrees_with_hidden_size() {
        let path =
            temp_model_path();

        let mut tensors =
            generic_model_tensors(
                1,
                5,
                4,
            );

        let q_proj =
            tensors
                .iter_mut()
                .find(
                    |tensor| {
                        tensor.name
                            == "layers.0.attn.q_proj.weight"
                    },
                )
                .expect(
                    "missing q projection fixture",
                );

        q_proj.tensor =
            Tensor::new(
                &[4, 2],
                vec![
                    0.0;
                    8
                ],
            );

        write_model(
            &path,
            &tensors,
        )
        .expect(
            "failed to write malformed model",
        );

        let error =
            match load_toy_language_model_with_cache(
                &path,
                0,
            ) {
                Ok(_) => {
                    panic!(
                        "mismatched matrix should fail"
                    );
                }

                Err(error) => error,
            };

        fs::remove_file(
            &path,
        )
        .expect(
            "failed to remove malformed model",
        );

        assert_eq!(
            error.kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn detects_single_transformer_layer() {
        let path =
            temp_model_path();

        write_model(
            &path,
            &toy_model_tensors(),
        )
        .expect(
            "failed to write toy model",
        );

        let index =
            ModelIndex::open(
                &path,
            )
            .expect(
                "failed to open model index",
            );

        assert_eq!(
            transformer_layer_count(
                &index,
            )
            .expect(
                "failed to detect layer count",
            ),
            1
        );

        fs::remove_file(
            &path,
        )
        .expect(
            "failed to remove toy model",
        );
    }

    #[test]
    fn detects_multiple_transformer_layers() {
        let path =
            temp_model_path();

        write_model(
            &path,
            &two_layer_model_tensors(),
        )
        .expect(
            "failed to write two-layer model",
        );

        let index =
            ModelIndex::open(
                &path,
            )
            .expect(
                "failed to open model index",
            );

        assert_eq!(
            transformer_layer_count(
                &index,
            )
            .expect(
                "failed to detect layer count",
            ),
            2
        );

        fs::remove_file(
            &path,
        )
        .expect(
            "failed to remove two-layer model",
        );
    }

    #[test]
    fn placement_candidates_scale_with_layer_count() {
        let path =
            temp_model_path();

        write_model(
            &path,
            &two_layer_model_tensors(),
        )
        .expect(
            "failed to write two-layer model",
        );

        let index =
            ModelIndex::open(
                &path,
            )
            .expect(
                "failed to open model index",
            );

        let candidates =
            placement_candidate_names(
                &index,
            )
            .expect(
                "failed to build placement candidates",
            );

        fs::remove_file(
            &path,
        )
        .expect(
            "failed to remove two-layer model",
        );

        assert_eq!(
            candidates.len(),
            15
        );

        assert!(
            candidates.contains(
                &"layers.0.attn.q_proj.weight"
                    .to_string(),
            )
        );

        assert!(
            candidates.contains(
                &"layers.1.attn.q_proj.weight"
                    .to_string(),
            )
        );

        assert!(
            candidates.contains(
                &"layers.1.ffn.down.weight"
                    .to_string(),
            )
        );

        assert!(
            candidates.contains(
                &"lm_head.weight"
                    .to_string(),
            )
        );
    }

    #[test]
    fn two_layer_model_runs_from_disk() {
        let path =
            temp_model_path();

        write_model(
            &path,
            &two_layer_model_tensors(),
        )
        .expect(
            "failed to write two-layer model",
        );

        let model =
            load_toy_language_model_with_cache(
                &path,
                248,
            )
            .expect(
                "failed to load two-layer model",
            );

        trace::init();
        io_trace::init();
        cache_trace::init();

        let mut cache =
            model.new_cache();

        let tokens =
            generate_greedy(
                &model,
                0,
                4,
                &mut cache,
            );

        let reads =
            io_trace::read_count();

        let bytes =
            io_trace::total_bytes();

        let hits =
            cache_trace::hit_count();

        let misses =
            cache_trace::miss_count();

        assert_eq!(
            tokens.len(),
            5
        );

        assert_eq!(
            tokens[0],
            0
        );

        assert_eq!(
            cache.layer_len(0),
            4
        );

        assert_eq!(
            cache.layer_len(1),
            4
        );

        assert_eq!(
            reads,
            15
        );

        assert_eq!(
            bytes,
            248
        );

        assert_eq!(
            misses,
            15
        );

        assert_eq!(
            hits,
            45
        );

        fs::remove_file(
            &path,
        )
        .expect(
            "failed to remove two-layer model",
        );
    }

    #[test]
    fn model_loaded_from_file_generates_expected_tokens() {
        let (
            tokens,
            reads,
            bytes,
        ) =
            run_with_policy(
                DEFAULT_TOY_RAM_CACHE_BYTES,
                ToyPlacementPolicy::Lru,
            );

        assert_eq!(
            tokens,
            vec![
                0, 2, 1, 0, 2
            ]
        );

        assert_eq!(
            reads,
            8
        );

        assert_eq!(
            bytes,
            136
        );
    }

    #[test]
    fn cache_budget_changes_disk_traffic() {
        let cases = [
            (
                0,
                32,
                544,
            ),
            (
                32,
                32,
                544,
            ),
            (
                64,
                32,
                544,
            ),
            (
                136,
                8,
                136,
            ),
        ];

        for (
            cache_bytes,
            expected_reads,
            expected_bytes,
        ) in cases
        {
            let (
                tokens,
                reads,
                bytes,
            ) =
                run_with_policy(
                    cache_bytes,
                    ToyPlacementPolicy::Lru,
                );

            assert_eq!(
                tokens,
                vec![
                    0, 2, 1, 0, 2
                ]
            );

            assert_eq!(
                reads,
                expected_reads
            );

            assert_eq!(
                bytes,
                expected_bytes
            );
        }
    }

    #[test]
    fn pinned_attention_beats_lru_at_same_budget() {
        let (
            _,
            lru_reads,
            lru_bytes,
        ) =
            run_with_policy(
                64,
                ToyPlacementPolicy::Lru,
            );

        let (
            tokens,
            pinned_reads,
            pinned_bytes,
        ) =
            run_with_policy(
                64,
                ToyPlacementPolicy::PinnedAttention,
            );

        assert_eq!(
            tokens,
            vec![
                0, 2, 1, 0, 2
            ]
        );

        assert_eq!(
            lru_reads,
            32
        );

        assert_eq!(
            lru_bytes,
            544
        );

        assert_eq!(
            pinned_reads,
            16
        );

        assert_eq!(
            pinned_bytes,
            288
        );
    }

    #[test]
    fn automatic_plan_matches_simulated_storage_cost() {
        let path =
            temp_model_path();

        write_model(
            &path,
            &toy_model_tensors(),
        )
        .expect(
            "failed to write toy model",
        );

        let calibration_model =
            load_toy_language_model_with_placement(
                &path,
                0,
                ToyPlacementPolicy::Lru,
            )
            .expect(
                "failed to load calibration model",
            );

        trace::init();
        io_trace::init();
        cache_trace::init();

        let mut calibration_cache =
            calibration_model
                .new_cache();

        let calibration_tokens =
            generate_greedy(
                &calibration_model,
                0,
                4,
                &mut calibration_cache,
            );

        assert_eq!(
            calibration_tokens,
            vec![
                0, 2, 1, 0, 2
            ]
        );

        assert_eq!(
            io_trace::read_count(),
            32
        );

        assert_eq!(
            io_trace::total_bytes(),
            544
        );

        let events =
            trace::events();

        let plan =
            build_toy_placement_plan(
                &path,
                &events,
                64,
            )
            .expect(
                "failed to build automatic placement plan",
            );

        assert_eq!(
            plan.observed_lru_bytes(),
            Some(136)
        );

        assert_eq!(
            plan.used_bytes(),
            64
        );

        assert_eq!(
            plan.len(),
            4
        );

        assert_eq!(
            plan.baseline_total_bytes(),
            544
        );

        assert_eq!(
            plan.predicted_preload_bytes(),
            64
        );

        assert_eq!(
            plan.predicted_inference_bytes(),
            288
        );

        assert_eq!(
            plan.predicted_total_bytes(),
            352
        );

        assert_eq!(
            plan.predicted_total_reads(),
            20
        );

        assert_eq!(
            plan.predicted_saved_bytes(),
            192
        );

        let full_plan =
            build_toy_placement_plan(
                &path,
                &events,
                136,
            )
            .expect(
                "failed to build full-budget placement plan",
            );

        assert!(
            full_plan.is_empty()
        );

        assert_eq!(
            full_plan
                .predicted_total_bytes(),
            136
        );

        assert_eq!(
            full_plan
                .predicted_saved_bytes(),
            0
        );

        let model =
            load_toy_language_model_with_plan(
                &path,
                &plan,
            )
            .expect(
                "failed to load planned model",
            );

        trace::init();
        io_trace::init();
        cache_trace::init();

        let mut cache =
            model.new_cache();

        let tokens =
            generate_greedy(
                &model,
                0,
                4,
                &mut cache,
            );

        fs::remove_file(
            &path,
        )
        .expect(
            "failed to remove toy model",
        );

        assert_eq!(
            tokens,
            vec![
                0, 2, 1, 0, 2
            ]
        );

        assert_eq!(
            io_trace::read_count(),
            16
        );

        assert_eq!(
            io_trace::total_bytes(),
            288
        );

        assert_eq!(
            cache_trace::hit_count(),
            0
        );

        assert_eq!(
            cache_trace::miss_count(),
            16
        );

        assert_eq!(
            cache_trace::bypass_count(),
            16
        );
    }

    #[test]
    fn model_loader_rejects_missing_tensor() {
        let path =
            temp_model_path();

        let mut tensors =
            toy_model_tensors();

        tensors.retain(
            |tensor| {
                tensor.name
                    != "lm_head.weight"
            },
        );

        write_model(
            &path,
            &tensors,
        )
        .expect(
            "failed to write incomplete model",
        );

        let error =
            match load_toy_language_model(
                &path,
            ) {
                Ok(_) => {
                    panic!(
                        "incomplete model should fail"
                    );
                }

                Err(error) => error,
            };

        fs::remove_file(
            &path,
        )
        .expect(
            "failed to remove incomplete model",
        );

        assert_eq!(
            error.kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn model_loader_rejects_wrong_tensor_shape() {
        let path =
            temp_model_path();

        let mut tensors =
            toy_model_tensors();

        let lm_head =
            tensors
                .iter_mut()
                .find(
                    |tensor| {
                        tensor.name
                            == "lm_head.weight"
                    },
                )
                .expect(
                    "missing lm head fixture",
                );

        lm_head.tensor =
            Tensor::new(
                &[2, 2],
                vec![
                    1.0, 0.0,
                    0.0, 1.0,
                ],
            );

        write_model(
            &path,
            &tensors,
        )
        .expect(
            "failed to write invalid model",
        );

        let error =
            match load_toy_language_model(
                &path,
            ) {
                Ok(_) => {
                    panic!(
                        "wrong tensor shape should fail"
                    );
                }

                Err(error) => error,
            };

        fs::remove_file(
            &path,
        )
        .expect(
            "failed to remove invalid model",
        );

        assert_eq!(
            error.kind(),
            io::ErrorKind::InvalidData
        );
    }
}