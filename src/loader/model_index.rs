use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};

use crate::loader::model_file::{
    ModelMetadata, TensorIndexEntry, read_indexed_tensor, scan_model_with_metadata,
};
use crate::tensor::Tensor;

#[derive(Debug)]
pub struct ModelIndex {
    path: PathBuf,
    version: u32,
    metadata: Option<ModelMetadata>,
    entries: HashMap<String, TensorIndexEntry>,
}

impl ModelIndex {
    pub fn open(path: &Path) -> io::Result<Self> {
        let scanned = scan_model_with_metadata(path)?;

        let mut entries = HashMap::with_capacity(scanned.entries.len());

        for entry in scanned.entries {
            let name = entry.name.clone();

            if entries.insert(name.clone(), entry).is_some() {
                return Err(invalid_data(format!("duplicate tensor name: {name}")));
            }
        }

        Ok(Self {
            path: path.to_path_buf(),

            version: scanned.version,

            metadata: scanned.metadata,

            entries,
        })
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn metadata(&self) -> Option<ModelMetadata> {
        self.metadata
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

fn invalid_data(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::loader::model_file::{NamedTensor, write_model, write_model_with_metadata};

    static FILE_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_path() -> PathBuf {
        let id = FILE_ID.fetch_add(1, Ordering::Relaxed);

        std::env::temp_dir().join(format!(
            "magic-engine-model-index-{}-{id}.mge",
            std::process::id(),
        ))
    }

    #[test]
    fn indexes_and_loads_named_tensor() {
        let path = temp_path();

        write_model(
            &path,
            &[NamedTensor {
                name: "test.weight".to_string(),

                tensor: Tensor::new(&[2], vec![1.0, 2.0]),
            }],
        )
        .expect("failed to write model");

        let index = ModelIndex::open(&path).expect("failed to open index");

        assert_eq!(index.len(), 1);

        assert!(!index.is_empty());

        assert_eq!(index.metadata(), None);

        let tensor = index.load("test.weight").expect("failed to load tensor");

        fs::remove_file(&path).expect("failed to remove model");

        assert_eq!(tensor.data, vec![1.0, 2.0,]);
    }

    #[test]
    fn exposes_version_two_metadata() {
        let path = temp_path();

        let metadata = ModelMetadata {
            vocab_size: 5,
            hidden_size: 4,
            layer_count: 2,
            rope_theta: 10000.0,
        };

        write_model_with_metadata(
            &path,
            metadata,
            &[NamedTensor {
                name: "test.weight".to_string(),

                tensor: Tensor::new(&[1], vec![1.0]),
            }],
        )
        .expect("failed to write v2 model");

        let index = ModelIndex::open(&path).expect("failed to open v2 index");

        fs::remove_file(&path).expect("failed to remove v2 model");

        assert_eq!(index.version(), 2);

        assert_eq!(index.metadata(), Some(metadata));
    }
}
