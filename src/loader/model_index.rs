use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};

use crate::loader::model_file::{
    AttentionMetadata, ModelMetadata, NormalizationMetadata, TensorIndexEntry, read_indexed_tensor,
    scan_model_with_metadata,
};
use crate::tensor::Tensor;

#[derive(Debug, Clone)]
pub struct ModelIndex {
    path: PathBuf,
    version: u32,
    metadata: Option<ModelMetadata>,
    attention_metadata: Option<AttentionMetadata>,
    normalization_metadata: Option<NormalizationMetadata>,
    entries: HashMap<String, TensorIndexEntry>,
}

impl ModelIndex {
    pub fn open(path: &Path) -> io::Result<Self> {
        let scanned = scan_model_with_metadata(path)?;
        let mut entries = HashMap::with_capacity(scanned.entries.len());

        for entry in scanned.entries {
            let name = entry.name.clone();

            if entries.insert(name.clone(), entry).is_some() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("duplicate tensor name: {name}"),
                ));
            }
        }

        Ok(Self {
            path: path.to_path_buf(),
            version: scanned.version,
            metadata: scanned.metadata,
            attention_metadata: scanned.attention_metadata,
            normalization_metadata: scanned.normalization_metadata,
            entries,
        })
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn metadata(&self) -> Option<ModelMetadata> {
        self.metadata
    }

    pub fn attention_metadata(&self) -> Option<AttentionMetadata> {
        self.attention_metadata
    }

    pub fn normalization_metadata(&self) -> Option<NormalizationMetadata> {
        self.normalization_metadata
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get(&self, name: &str) -> Option<&TensorIndexEntry> {
        self.entries.get(name)
    }

    pub fn load(&self, name: &str) -> io::Result<Tensor> {
        let entry = self.get(name).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("tensor not found: {name}"))
        })?;

        read_indexed_tensor(&self.path, entry)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::loader::model_file::{
        NamedTensor, write_model, write_model_v4_quantized_with_metadata,
        write_model_v5_quantized_with_metadata,
    };

    static FILE_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_path() -> PathBuf {
        let id = FILE_ID.fetch_add(1, Ordering::Relaxed);

        std::env::temp_dir().join(format!(
            "magic-engine-model-index-{}-{id}.mge",
            std::process::id(),
        ))
    }

    fn metadata() -> ModelMetadata {
        ModelMetadata {
            vocab_size: 3,
            hidden_size: 4,
            layer_count: 1,
            rope_theta: 10000.0,
        }
    }

    fn attention_metadata() -> AttentionMetadata {
        AttentionMetadata {
            num_attention_heads: 2,
            num_key_value_heads: 1,
        }
    }

    fn normalization_metadata() -> NormalizationMetadata {
        NormalizationMetadata {
            rms_norm_epsilon: 1e-5,
        }
    }

    fn test_tensor() -> NamedTensor {
        NamedTensor {
            name: "test.weight".to_string(),
            tensor: Tensor::new(&[4], vec![1.0, 2.0, 3.0, 4.0]),
        }
    }

    #[test]
    fn indexes_and_loads_named_tensor() {
        let path = temp_path();

        write_model(
            &path,
            &[NamedTensor {
                name: "test.weight".to_string(),
                tensor: Tensor::new(&[2], vec![3.0, 4.0]),
            }],
        )
        .expect("failed to write model");

        let index = ModelIndex::open(&path).expect("failed to open model index");

        assert_eq!(index.version(), 1);
        assert_eq!(index.len(), 1);
        assert!(!index.is_empty());
        assert_eq!(index.metadata(), None);
        assert_eq!(index.attention_metadata(), None);
        assert_eq!(index.normalization_metadata(), None);

        let entry = index.get("test.weight").expect("missing tensor entry");

        assert_eq!(entry.shape, vec![2]);

        let tensor = index.load("test.weight").expect("failed to load tensor");

        fs::remove_file(&path).expect("failed to remove model");

        assert_eq!(tensor.data, vec![3.0, 4.0]);
    }

    #[test]
    fn exposes_version_four_attention_metadata() {
        let path = temp_path();
        let metadata = metadata();
        let attention = attention_metadata();

        write_model_v4_quantized_with_metadata(
            &path,
            metadata,
            attention,
            &[test_tensor()],
            &["test.weight"],
        )
        .expect("failed to write v4 model");

        let index = ModelIndex::open(&path).expect("failed to open v4 model");

        fs::remove_file(&path).expect("failed to remove model");

        assert_eq!(index.version(), 4);
        assert_eq!(index.metadata(), Some(metadata));
        assert_eq!(index.attention_metadata(), Some(attention));
        assert_eq!(index.normalization_metadata(), None);
    }

    #[test]
    fn exposes_version_five_normalization_metadata() {
        let path = temp_path();
        let metadata = metadata();
        let attention = attention_metadata();
        let normalization = normalization_metadata();

        write_model_v5_quantized_with_metadata(
            &path,
            metadata,
            attention,
            normalization,
            &[test_tensor()],
            &["test.weight"],
        )
        .expect("failed to write v5 model");

        let index = ModelIndex::open(&path).expect("failed to open v5 model");

        fs::remove_file(&path).expect("failed to remove model");

        assert_eq!(index.version(), 5);
        assert_eq!(index.metadata(), Some(metadata));
        assert_eq!(index.attention_metadata(), Some(attention));
        assert_eq!(index.normalization_metadata(), Some(normalization));
    }
}
