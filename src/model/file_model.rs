use std::io;
use std::path::Path;

use crate::layers::attention::Attention;
use crate::layers::attention_block::AttentionBlock;
use crate::layers::embedding::Embedding;
use crate::layers::ffn::Ffn;
use crate::layers::ffn_block::FfnBlock;
use crate::layers::linear::Linear;
use crate::layers::transformer_block::TransformerBlock;
use crate::loader::model_index::ModelIndex;
use crate::model::language_model::TinyLanguageModel;
use crate::model::tiny_transformer::TinyTransformer;
use crate::storage::weight::Weight;
use crate::tensor::Tensor;

pub fn load_toy_language_model(path: &Path) -> io::Result<TinyLanguageModel> {
    let index = ModelIndex::open(path)?;

    /*
    Keep small, always-used tensors resident.

    These are loaded once during startup.
    */
    let embedding_weight = load_resident_tensor(&index, "tok_embeddings.weight", &[3, 2])?;

    let attention_norm = load_resident_tensor(&index, "layers.0.attn.norm.weight", &[2])?;

    let ffn_norm = load_resident_tensor(&index, "layers.0.ffn.norm.weight", &[2])?;

    let final_norm = load_resident_tensor(&index, "model.norm.weight", &[2])?;

    /*
    Large matrix weights remain on disk.

    Only metadata is stored in the model:
        path
        shape
        offset
        byte length
    */
    let q_proj = disk_weight(path, &index, "layers.0.attn.q_proj.weight", &[2, 2])?;

    let k_proj = disk_weight(path, &index, "layers.0.attn.k_proj.weight", &[2, 2])?;

    let v_proj = disk_weight(path, &index, "layers.0.attn.v_proj.weight", &[2, 2])?;

    let o_proj = disk_weight(path, &index, "layers.0.attn.o_proj.weight", &[2, 2])?;

    let gate_proj = disk_weight(path, &index, "layers.0.ffn.gate.weight", &[2, 2])?;

    let up_proj = disk_weight(path, &index, "layers.0.ffn.up.weight", &[2, 2])?;

    let down_proj = disk_weight(path, &index, "layers.0.ffn.down.weight", &[2, 2])?;

    let lm_head_weight = disk_weight(path, &index, "lm_head.weight", &[3, 2])?;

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

fn load_resident_tensor(
    index: &ModelIndex,
    name: &str,
    expected_shape: &[usize],
) -> io::Result<Tensor> {
    let entry = checked_entry(index, name, expected_shape)?;

    let tensor = index.load(&entry.name)?;

    Ok(tensor)
}

fn disk_weight(
    path: &Path,
    index: &ModelIndex,
    name: &str,
    expected_shape: &[usize],
) -> io::Result<Weight> {
    let entry = checked_entry(index, name, expected_shape)?;

    Ok(Weight::disk(path.to_path_buf(), entry))
}

fn checked_entry(
    index: &ModelIndex,
    name: &str,
    expected_shape: &[usize],
) -> io::Result<crate::loader::model_file::TensorIndexEntry> {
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
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::inference::generation::generate_greedy;
    use crate::loader::model_file::{NamedTensor, write_model};

    static FILE_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_model_path() -> std::path::PathBuf {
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

    #[test]
    fn model_loaded_from_file_generates_expected_tokens() {
        let path = temp_model_path();

        write_model(&path, &toy_model_tensors()).expect("failed to write toy model");

        let model = load_toy_language_model(&path).expect("failed to load toy model");

        /*
        LM head should remain disk-backed
        after model construction.
        */
        assert!(!model.lm_head.weight.is_resident());

        let mut cache = model.new_cache();

        let tokens = generate_greedy(&model, 0, 4, &mut cache);

        /*
        Important:

        Remove the file AFTER generation.

        Disk-backed weights still need the
        model file while inference runs.
        */
        fs::remove_file(&path).expect("failed to remove toy model");

        assert_eq!(tokens, vec![0, 2, 1, 0, 2]);

        assert_eq!(cache.layer_len(0), 4);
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

        assert_eq!(error.to_string(), "missing tensor: lm_head.weight");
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

        assert_eq!(
            error.to_string(),
            "tensor shape mismatch for lm_head.weight: expected [3, 2], got [2, 2]"
        );
    }
}
