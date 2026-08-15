use std::fs;
use std::io;
use std::path::Path;

use crate::loader::model_file::{
    AttentionMetadata, ModelMetadata, NamedTensor, write_model_v4_quantized_with_metadata,
};
use crate::tensor::Tensor;

const Q8_TENSOR_NAMES: [&str; 8] = [
    "layers.0.attn.q_proj.weight",
    "layers.0.attn.k_proj.weight",
    "layers.0.attn.v_proj.weight",
    "layers.0.attn.o_proj.weight",
    "layers.0.ffn.gate.weight",
    "layers.0.ffn.up.weight",
    "layers.0.ffn.down.weight",
    "lm_head.weight",
];

pub fn write_toy_model(path: &Path) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }

    let metadata = ModelMetadata {
        vocab_size: 3,
        hidden_size: 2,
        layer_count: 1,
        rope_theta: 10000.0,
    };

    /*
    Current toy remains one attention head.

    V4 now records this explicitly instead
    of the runtime silently assuming it.
    */
    let attention_metadata = AttentionMetadata {
        num_attention_heads: 1,
        num_key_value_heads: 1,
    };

    write_model_v4_quantized_with_metadata(
        path,
        metadata,
        attention_metadata,
        &toy_tensors(),
        &Q8_TENSOR_NAMES,
    )
}

fn toy_tensors() -> Vec<NamedTensor> {
    vec![
        NamedTensor {
            name: "tok_embeddings.weight".to_string(),

            tensor: Tensor::new(&[3, 2], vec![1.0, 1.0, 1.0, -1.0, -1.0, 1.0]),
        },
        NamedTensor {
            name: "layers.0.attn.norm.weight".to_string(),

            tensor: norm_weight(),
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

            tensor: norm_weight(),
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

            tensor: norm_weight(),
        },
        NamedTensor {
            name: "lm_head.weight".to_string(),

            tensor: Tensor::new(&[3, 2], vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
        },
    ]
}

fn norm_weight() -> Tensor {
    Tensor::new(&[2], vec![1.0, 1.0])
}

fn identity_weight() -> Tensor {
    Tensor::new(&[2, 2], vec![1.0, 0.0, 0.0, 1.0])
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::loader::model_file::TensorDType;
    use crate::loader::model_index::ModelIndex;

    static FILE_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_path() -> PathBuf {
        let id = FILE_ID.fetch_add(1, Ordering::Relaxed);

        std::env::temp_dir().join(format!(
            "magic-engine-toy-model-{}-{id}.mge",
            std::process::id(),
        ))
    }

    #[test]
    fn toy_model_contains_v4_attention_metadata_and_q8_weights() {
        let path = temp_path();

        write_toy_model(&path).expect("failed to write toy model");

        let index = ModelIndex::open(&path).expect("failed to index toy model");

        assert_eq!(index.version(), 4);

        assert_eq!(
            index.metadata(),
            Some(ModelMetadata {
                vocab_size: 3,
                hidden_size: 2,
                layer_count: 1,
                rope_theta: 10000.0,
            })
        );

        assert_eq!(
            index.attention_metadata(),
            Some(AttentionMetadata {
                num_attention_heads: 1,
                num_key_value_heads: 1,
            })
        );

        let q_proj = index
            .get("layers.0.attn.q_proj.weight")
            .expect("missing q projection");

        assert_eq!(q_proj.dtype, TensorDType::Q8);

        assert_eq!(q_proj.storage_byte_len(), 8);

        assert_eq!(
            q_proj
                .resident_byte_len()
                .expect("failed to calculate q projection resident bytes",),
            16
        );

        let lm_head = index.get("lm_head.weight").expect("missing lm head");

        assert_eq!(lm_head.dtype, TensorDType::Q8);

        assert_eq!(lm_head.storage_byte_len(), 10);

        assert_eq!(
            lm_head
                .resident_byte_len()
                .expect("failed to calculate lm head resident bytes",),
            24
        );

        fs::remove_file(&path).expect("failed to remove toy model");
    }
}
