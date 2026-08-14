use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::io;
use std::path::{Path, PathBuf};

use crate::loader::model_file::{TensorIndexEntry, read_indexed_tensor, scan_model};
use crate::tensor::Tensor;

pub struct ModelIndex {
    path: PathBuf,
    entries: HashMap<String, TensorIndexEntry>,
}

impl ModelIndex {
    pub fn open(path: &Path) -> io::Result<Self> {
        let scanned = scan_model(path)?;

        let mut entries = HashMap::with_capacity(scanned.len());

        for entry in scanned {
            match entries.entry(entry.name.clone()) {
                Entry::Vacant(slot) => {
                    slot.insert(entry);
                }

                Entry::Occupied(_) => {
                    return Err(invalid_data(format!("duplicate tensor: {}", entry.name)));
                }
            }
        }

        Ok(Self {
            path: path.to_path_buf(),
            entries,
        })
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
        let entry = self
            .get(name)
            .ok_or_else(|| invalid_data(format!("missing tensor: {name}")))?;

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

    use crate::loader::model_file::{NamedTensor, write_model};

    static FILE_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_model_path() -> PathBuf {
        let id = FILE_ID.fetch_add(1, Ordering::Relaxed);

        std::env::temp_dir().join(format!(
            "magic-engine-index-{}-{id}.mge",
            std::process::id(),
        ))
    }

    fn test_tensors() -> Vec<NamedTensor> {
        vec![
            NamedTensor {
                name: "embedding.weight".to_string(),

                tensor: Tensor::new(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]),
            },
            NamedTensor {
                name: "norm.weight".to_string(),

                tensor: Tensor::new(&[2], vec![5.0, 6.0]),
            },
        ]
    }

    #[test]
    fn model_index_finds_tensor_by_name() {
        let path = temp_model_path();

        write_model(&path, &test_tensors()).expect("failed to write model");

        let index = ModelIndex::open(&path).expect("failed to open model index");

        let entry = index
            .get("embedding.weight")
            .expect("missing embedding tensor");

        fs::remove_file(&path).expect("failed to remove model");

        assert_eq!(index.len(), 2);

        assert!(!index.is_empty());

        assert_eq!(entry.shape, vec![2, 2]);

        assert_eq!(entry.byte_len, 16);
    }

    #[test]
    fn model_index_loads_tensor_by_name() {
        let path = temp_model_path();

        write_model(&path, &test_tensors()).expect("failed to write model");

        let index = ModelIndex::open(&path).expect("failed to open model index");

        let tensor = index
            .load("norm.weight")
            .expect("failed to load norm tensor");

        fs::remove_file(&path).expect("failed to remove model");

        assert_eq!(tensor.shape, vec![2]);

        assert_eq!(tensor.data, vec![5.0, 6.0]);
    }

    #[test]
    fn model_index_rejects_missing_tensor() {
        let path = temp_model_path();

        write_model(&path, &test_tensors()).expect("failed to write model");

        let index = ModelIndex::open(&path).expect("failed to open model index");

        let error = index
            .load("missing.weight")
            .expect_err("missing tensor should fail");

        fs::remove_file(&path).expect("failed to remove model");

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);

        assert_eq!(error.to_string(), "missing tensor: missing.weight");
    }

    #[test]
    fn model_index_rejects_duplicate_names() {
        let path = temp_model_path();

        let tensors = vec![
            NamedTensor {
                name: "duplicate.weight".to_string(),

                tensor: Tensor::new(&[1], vec![1.0]),
            },
            NamedTensor {
                name: "duplicate.weight".to_string(),

                tensor: Tensor::new(&[1], vec![2.0]),
            },
        ];

        write_model(&path, &tensors).expect("failed to write model");

        let error = match ModelIndex::open(&path) {
            Ok(_) => {
                panic!("duplicate tensor names should fail");
            }

            Err(error) => error,
        };

        fs::remove_file(&path).expect("failed to remove model");

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);

        assert_eq!(error.to_string(), "duplicate tensor: duplicate.weight");
    }
}
