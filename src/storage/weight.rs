use std::io;
use std::path::{Path, PathBuf};

use crate::loader::model_file::{TensorIndexEntry, read_indexed_tensor};
use crate::storage::io_trace;
use crate::storage::ram_cache::RamCache;
use crate::tensor::Tensor;

#[derive(Debug, Clone)]
pub enum Weight {
    Resident(Tensor),

    Disk {
        path: PathBuf,
        entry: TensorIndexEntry,
    },

    CachedDisk {
        path: PathBuf,
        entry: TensorIndexEntry,
        cache: RamCache,
    },
}

impl Weight {
    pub fn resident(tensor: Tensor) -> Self {
        Self::Resident(tensor)
    }

    pub fn disk(path: impl Into<PathBuf>, entry: TensorIndexEntry) -> Self {
        Self::Disk {
            path: path.into(),
            entry,
        }
    }

    pub fn cached_disk(path: impl Into<PathBuf>, entry: TensorIndexEntry, cache: RamCache) -> Self {
        Self::CachedDisk {
            path: path.into(),
            entry,
            cache,
        }
    }

    pub fn shape(&self) -> &[usize] {
        match self {
            Self::Resident(tensor) => &tensor.shape,

            Self::Disk { entry, .. } | Self::CachedDisk { entry, .. } => &entry.shape,
        }
    }

    pub fn is_resident(&self) -> bool {
        matches!(self, Self::Resident(_))
    }

    pub fn is_disk_backed(&self) -> bool {
        matches!(self, Self::Disk { .. } | Self::CachedDisk { .. })
    }

    pub fn is_cached(&self) -> bool {
        match self {
            Self::CachedDisk { entry, cache, .. } => cache.contains(&entry.name),

            _ => false,
        }
    }

    pub fn with_tensor<R>(&self, operation: impl FnOnce(&Tensor) -> R) -> io::Result<R> {
        match self {
            Self::Resident(tensor) => Ok(operation(tensor)),

            Self::Disk { path, entry } => {
                let tensor = load_disk_tensor(path, entry)?;

                Ok(operation(&tensor))
            }

            Self::CachedDisk { path, entry, cache } => {
                cache.with_tensor(&entry.name, || load_disk_tensor(path, entry), operation)
            }
        }
    }
}

impl From<Tensor> for Weight {
    fn from(tensor: Tensor) -> Self {
        Self::resident(tensor)
    }
}

fn load_disk_tensor(path: &Path, entry: &TensorIndexEntry) -> io::Result<Tensor> {
    let tensor = read_indexed_tensor(path, entry)?;

    io_trace::record_read(&entry.name, entry.byte_len);

    Ok(tensor)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::loader::model_file::{NamedTensor, scan_model, write_model};

    static FILE_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_model_path() -> PathBuf {
        let id = FILE_ID.fetch_add(1, Ordering::Relaxed);

        std::env::temp_dir().join(format!(
            "magic-engine-weight-{}-{id}.mge",
            std::process::id(),
        ))
    }

    #[test]
    fn resident_weight_uses_existing_tensor() {
        io_trace::init();

        let weight = Weight::resident(Tensor::new(&[2], vec![1.0, 2.0]));

        assert!(weight.is_resident());

        assert!(!weight.is_disk_backed());

        let sum = weight
            .with_tensor(|tensor| tensor.data.iter().sum::<f32>())
            .expect("resident weight access failed");

        assert_eq!(sum, 3.0);

        assert_eq!(io_trace::read_count(), 0);
    }

    #[test]
    fn tensor_converts_to_resident_weight() {
        let tensor = Tensor::new(&[2], vec![3.0, 4.0]);

        let weight: Weight = tensor.into();

        assert!(weight.is_resident());
    }

    #[test]
    fn disk_weight_loads_indexed_tensor() {
        io_trace::init();

        let path = temp_model_path();

        write_model(
            &path,
            &[NamedTensor {
                name: "disk.weight".to_string(),

                tensor: Tensor::new(&[2], vec![5.0, 6.0]),
            }],
        )
        .expect("failed to write model");

        let entry = scan_model(&path)
            .expect("failed to scan model")
            .into_iter()
            .next()
            .expect("missing disk tensor");

        let weight = Weight::disk(path.clone(), entry);

        let values = weight
            .with_tensor(|tensor| tensor.data.clone())
            .expect("disk weight read failed");

        fs::remove_file(&path).expect("failed to remove model");

        assert_eq!(values, vec![5.0, 6.0,]);

        assert_eq!(io_trace::read_count(), 1);

        assert_eq!(io_trace::total_bytes(), 8);
    }

    #[test]
    fn shared_ram_cache_reuses_disk_weight() {
        io_trace::init();

        let path = temp_model_path();

        write_model(
            &path,
            &[NamedTensor {
                name: "cached.weight".to_string(),

                tensor: Tensor::new(&[2], vec![5.0, 6.0]),
            }],
        )
        .expect("failed to write model");

        let entry = scan_model(&path)
            .expect("failed to scan model")
            .into_iter()
            .next()
            .expect("missing cached tensor");

        let cache = RamCache::new(8);

        let weight = Weight::cached_disk(path.clone(), entry, cache.clone());

        assert!(!weight.is_cached());

        let first = weight
            .with_tensor(|tensor| tensor.data.clone())
            .expect("first cached read failed");

        assert!(weight.is_cached());

        let second = weight
            .with_tensor(|tensor| tensor.data.clone())
            .expect("second cached read failed");

        fs::remove_file(&path).expect("failed to remove model");

        let third = weight
            .with_tensor(|tensor| tensor.data.clone())
            .expect("cached tensor should survive file removal");

        assert_eq!(first, vec![5.0, 6.0,]);

        assert_eq!(second, first);

        assert_eq!(third, first);

        assert_eq!(cache.used_bytes(), 8);

        assert_eq!(io_trace::read_count(), 1);

        assert_eq!(io_trace::total_bytes(), 8);
    }

    #[test]
    fn disk_weight_reports_read_error() {
        io_trace::init();

        let path = temp_model_path();

        write_model(
            &path,
            &[NamedTensor {
                name: "weight".to_string(),

                tensor: Tensor::new(&[2], vec![1.0, 2.0]),
            }],
        )
        .expect("failed to write model");

        let entry = scan_model(&path)
            .expect("failed to scan model")
            .into_iter()
            .next()
            .expect("missing tensor entry");

        let weight = Weight::disk(path.clone(), entry);

        fs::remove_file(&path).expect("failed to remove model");

        let error = weight
            .with_tensor(|_| ())
            .expect_err("missing model should fail");

        assert_eq!(error.kind(), io::ErrorKind::NotFound);

        assert_eq!(io_trace::read_count(), 0);
    }
}
