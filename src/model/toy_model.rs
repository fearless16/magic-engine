use std::fs;
use std::io;
use std::path::Path;

use crate::loader::model_file::{NamedTensor, write_model};
use crate::tensor::Tensor;

pub fn write_toy_model(path: &Path) -> io::Result<()> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)?;
    }

    write_model(path, &toy_model_tensors())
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

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::loader::model_file::read_model;

    static FILE_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_model_path() -> std::path::PathBuf {
        let id = FILE_ID.fetch_add(1, Ordering::Relaxed);

        std::env::temp_dir().join(format!("magic-engine-toy-{}-{id}.mge", std::process::id(),))
    }

    #[test]
    fn toy_model_file_contains_expected_tensors() {
        let path = temp_model_path();

        write_toy_model(&path).expect("failed to write toy model");

        let tensors = read_model(&path).expect("failed to read toy model");

        fs::remove_file(&path).expect("failed to remove toy model");

        assert_eq!(tensors.len(), 12);

        assert_eq!(tensors[0].name, "tok_embeddings.weight");

        assert_eq!(tensors[11].name, "lm_head.weight");
    }
}
