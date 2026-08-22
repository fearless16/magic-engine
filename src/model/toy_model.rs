use std::fs;
use std::io;
use std::path::Path;

use crate::loader::model_file::{
    AttentionMetadata, ModelMetadata, NamedTensor, NormalizationMetadata,
    write_model_v5_quantized_with_metadata,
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

const RMS_NORM_EPSILON: f32 = 1e-5;

pub fn write_toy_model(path: &Path) -> io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let tensors = toy_model_tensors();

    write_model_v5_quantized_with_metadata(
        path,
        ModelMetadata {
            vocab_size: 3,
            hidden_size: 2,
            layer_count: 1,
            rope_theta: 10_000.0,
        },
        AttentionMetadata {
            num_attention_heads: 1,
            num_key_value_heads: 1,
        },
        NormalizationMetadata {
            rms_norm_epsilon: RMS_NORM_EPSILON,
        },
        &tensors,
        &Q8_TENSOR_NAMES,
    )
}

pub fn toy_model_tensors() -> Vec<NamedTensor> {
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
            tensor: identity_2x2(),
        },
        NamedTensor {
            name: "layers.0.attn.k_proj.weight".to_string(),
            tensor: identity_2x2(),
        },
        NamedTensor {
            name: "layers.0.attn.v_proj.weight".to_string(),
            tensor: identity_2x2(),
        },
        NamedTensor {
            name: "layers.0.attn.o_proj.weight".to_string(),
            tensor: identity_2x2(),
        },
        NamedTensor {
            name: "layers.0.ffn.norm.weight".to_string(),
            tensor: Tensor::new(&[2], vec![1.0, 1.0]),
        },
        NamedTensor {
            name: "layers.0.ffn.gate.weight".to_string(),
            tensor: identity_2x2(),
        },
        NamedTensor {
            name: "layers.0.ffn.up.weight".to_string(),
            tensor: identity_2x2(),
        },
        NamedTensor {
            name: "layers.0.ffn.down.weight".to_string(),
            tensor: identity_2x2(),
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

fn identity_2x2() -> Tensor {
    Tensor::new(&[2, 2], vec![1.0, 0.0, 0.0, 1.0])
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::loader::model_file::{TensorDType, scan_model_with_metadata};

    static FILE_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_path() -> PathBuf {
        let id = FILE_ID.fetch_add(1, Ordering::Relaxed);

        std::env::temp_dir().join(format!(
            "magic-engine-toy-model-{}-{id}.mge",
            std::process::id(),
        ))
    }

    #[test]
    fn toy_model_contains_v5_metadata_and_q8_weights() {
        let path = temp_path();

        write_toy_model(&path).expect("failed to write toy model");

        let index = scan_model_with_metadata(&path).expect("failed to scan toy model");

        fs::remove_file(&path).expect("failed to remove toy model");

        assert_eq!(index.version, 5);

        assert_eq!(
            index.metadata,
            Some(ModelMetadata {
                vocab_size: 3,
                hidden_size: 2,
                layer_count: 1,
                rope_theta: 10_000.0,
            })
        );

        assert_eq!(
            index.attention_metadata,
            Some(AttentionMetadata {
                num_attention_heads: 1,
                num_key_value_heads: 1,
            })
        );

        assert_eq!(
            index.normalization_metadata,
            Some(NormalizationMetadata {
                rms_norm_epsilon: RMS_NORM_EPSILON,
            })
        );

        assert_eq!(index.entries.len(), 12);

        for name in Q8_TENSOR_NAMES {
            let entry = index
                .entries
                .iter()
                .find(|entry| entry.name == name)
                .unwrap_or_else(|| panic!("missing q8 tensor: {name}"));

            assert_eq!(entry.dtype, TensorDType::Q8);
        }
    }

    #[test]
    fn toy_model_keeps_norms_and_embeddings_as_f32() {
        let path = temp_path();

        write_toy_model(&path).expect("failed to write toy model");

        let index = scan_model_with_metadata(&path).expect("failed to scan toy model");

        fs::remove_file(&path).expect("failed to remove toy model");

        for name in [
            "tok_embeddings.weight",
            "layers.0.attn.norm.weight",
            "layers.0.ffn.norm.weight",
            "model.norm.weight",
        ] {
            let entry = index
                .entries
                .iter()
                .find(|entry| entry.name == name)
                .unwrap_or_else(|| panic!("missing f32 tensor: {name}"));

            assert_eq!(entry.dtype, TensorDType::F32);
        }
    }

    #[test]
    fn toy_model_tensor_shapes_match_runtime_contract() {
        let tensors = toy_model_tensors();

        let find = |name: &str| {
            tensors
                .iter()
                .find(|tensor| tensor.name == name)
                .unwrap_or_else(|| panic!("missing tensor: {name}"))
        };

        assert_eq!(find("tok_embeddings.weight").tensor.shape, vec![3, 2]);
        assert_eq!(find("layers.0.attn.q_proj.weight").tensor.shape, vec![2, 2]);
        assert_eq!(find("layers.0.attn.k_proj.weight").tensor.shape, vec![2, 2]);
        assert_eq!(find("layers.0.attn.v_proj.weight").tensor.shape, vec![2, 2]);
        assert_eq!(find("layers.0.ffn.gate.weight").tensor.shape, vec![2, 2]);
        assert_eq!(find("lm_head.weight").tensor.shape, vec![3, 2]);
    }
}
