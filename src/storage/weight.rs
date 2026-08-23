use std::io;
use std::path::{Path, PathBuf};

use crate::loader::gguf::{GgufTensorInfo, read_tensor as read_gguf_tensor};
use crate::loader::model_file::{TensorIndexEntry, read_indexed_tensor};
use crate::ops::f16_matvec::F16Matrix;
use crate::ops::q8_0_matvec::Q8_0Matrix;
use crate::storage::io_trace;
use crate::storage::ram_cache::RamCache;
use crate::tensor::Tensor;

#[derive(Debug, Clone)]
pub enum Weight {
    Resident(Tensor),

    ResidentF16 {
        matrix: F16Matrix,
        shape: Vec<usize>,
    },

    ResidentQ8_0 {
        matrix: Q8_0Matrix,
        shape: Vec<usize>,
    },

    Disk {
        path: PathBuf,
        entry: TensorIndexEntry,
    },

    CachedDisk {
        path: PathBuf,
        entry: TensorIndexEntry,
        cache: RamCache,
    },

    GgufDisk {
        path: PathBuf,
        runtime_name: String,
        info: GgufTensorInfo,
        shape: Vec<usize>,
    },

    CachedGgufDisk {
        path: PathBuf,
        runtime_name: String,
        info: GgufTensorInfo,
        shape: Vec<usize>,
        cache: RamCache,
    },
}

impl Weight {
    pub fn resident(tensor: Tensor) -> Self {
        Self::Resident(tensor)
    }

    pub fn resident_f16(matrix: F16Matrix) -> Self {
        let shape = vec![matrix.rows(), matrix.columns()];

        Self::ResidentF16 { matrix, shape }
    }

    pub fn resident_q8_0(matrix: Q8_0Matrix) -> Self {
        let shape = vec![matrix.rows(), matrix.columns()];

        Self::ResidentQ8_0 { matrix, shape }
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

    pub fn gguf_disk(
        path: impl Into<PathBuf>,
        runtime_name: impl Into<String>,
        info: GgufTensorInfo,
    ) -> io::Result<Self> {
        let shape = info.engine_shape()?;

        Ok(Self::GgufDisk {
            path: path.into(),
            runtime_name: runtime_name.into(),
            info,
            shape,
        })
    }

    pub fn cached_gguf_disk(
        path: impl Into<PathBuf>,
        runtime_name: impl Into<String>,
        info: GgufTensorInfo,
        cache: RamCache,
    ) -> io::Result<Self> {
        let shape = info.engine_shape()?;

        Ok(Self::CachedGgufDisk {
            path: path.into(),
            runtime_name: runtime_name.into(),
            info,
            shape,
            cache,
        })
    }

    pub fn shape(&self) -> &[usize] {
        match self {
            Self::Resident(tensor) => &tensor.shape,

            Self::ResidentF16 { shape, .. } | Self::ResidentQ8_0 { shape, .. } => shape,

            Self::Disk { entry, .. } | Self::CachedDisk { entry, .. } => &entry.shape,

            Self::GgufDisk { shape, .. } | Self::CachedGgufDisk { shape, .. } => shape,
        }
    }

    pub fn is_resident(&self) -> bool {
        matches!(
            self,
            Self::Resident(_) | Self::ResidentF16 { .. } | Self::ResidentQ8_0 { .. }
        )
    }

    pub fn is_disk_backed(&self) -> bool {
        matches!(
            self,
            Self::Disk { .. }
                | Self::CachedDisk { .. }
                | Self::GgufDisk { .. }
                | Self::CachedGgufDisk { .. }
        )
    }

    pub fn is_cached(&self) -> bool {
        match self {
            Self::CachedDisk { entry, cache, .. } => cache.contains(&entry.name),

            Self::CachedGgufDisk {
                runtime_name,
                cache,
                ..
            } => cache.contains(runtime_name),

            _ => false,
        }
    }

    pub fn with_tensor<R>(&self, operation: impl FnOnce(&Tensor) -> R) -> io::Result<R> {
        match self {
            Self::Resident(tensor) => Ok(operation(tensor)),

            Self::ResidentF16 { .. } | Self::ResidentQ8_0 { .. } => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "packed matrix weight requires WeightMatvec execution",
            )),

            Self::Disk { path, entry } => {
                let tensor = load_disk_tensor(path, entry)?;

                Ok(operation(&tensor))
            }

            Self::CachedDisk { path, entry, cache } => {
                cache.with_tensor(&entry.name, || load_disk_tensor(path, entry), operation)
            }

            Self::GgufDisk {
                path,
                runtime_name,
                info,
                ..
            } => {
                let tensor = load_gguf_disk_tensor(path, runtime_name, info)?;

                Ok(operation(&tensor))
            }

            Self::CachedGgufDisk {
                path,
                runtime_name,
                info,
                cache,
                ..
            } => cache.with_tensor(
                runtime_name,
                || load_gguf_disk_tensor(path, runtime_name, info),
                operation,
            ),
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

fn load_gguf_disk_tensor(
    path: &Path,
    runtime_name: &str,
    info: &GgufTensorInfo,
) -> io::Result<Tensor> {
    let tensor = read_gguf_tensor(path, info)?;

    let storage_bytes = info.storage_byte_len()?;

    io_trace::record_read(runtime_name, storage_bytes);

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

    fn gguf_info(
        name: &str,
        dimensions: &[u64],
        ggml_type: u32,
        data_offset: u64,
    ) -> GgufTensorInfo {
        GgufTensorInfo {
            name: name.to_string(),
            dimensions: dimensions.to_vec(),
            ggml_type,
            relative_offset: 0,
            data_offset,
        }
    }

    #[test]
    fn gguf_disk_weight_uses_engine_shape() {
        let weight = Weight::gguf_disk(
            temp_model_path(),
            "layers.0.attn.q_proj.weight",
            gguf_info(
                "blk.0.attn_q.weight",
                &[2, 3],
                crate::loader::gguf::GGML_TYPE_F16,
                128,
            ),
        )
        .expect("failed to build GGUF disk weight");

        assert_eq!(weight.shape(), &[3, 2]);
        assert!(weight.is_disk_backed());
        assert!(!weight.is_resident());
        assert!(!weight.is_cached());
    }

    #[test]
    fn packed_f16_weight_is_resident_and_keeps_matrix_shape() {
        let matrix = F16Matrix::new(2, 2, vec![0x3c00, 0x4000, 0x4200, 0x4400]);
        let weight = Weight::resident_f16(matrix);

        assert_eq!(weight.shape(), &[2, 2]);
        assert!(weight.is_resident());
        assert!(!weight.is_disk_backed());
        assert!(!weight.is_cached());
    }

    #[test]
    fn packed_q8_0_weight_is_resident_and_keeps_matrix_shape() {
        use crate::ops::q8_0_matvec::Q8_0Block;

        let block = Q8_0Block::new(0x3c00, [1; 32]);
        let weight = Weight::resident_q8_0(Q8_0Matrix::new(1, 32, vec![block]));

        assert_eq!(weight.shape(), &[1, 32]);
        assert!(weight.is_resident());
        assert!(!weight.is_disk_backed());
        assert!(!weight.is_cached());
    }

    #[test]
    fn packed_weight_refuses_generic_tensor_materialization() {
        let matrix = F16Matrix::new(1, 2, vec![0x3c00, 0x4000]);
        let weight = Weight::resident_f16(matrix);

        let error = weight
            .with_tensor(|_| ())
            .expect_err("packed weight must stay out of generic f32 materialization");

        assert_eq!(error.kind(), io::ErrorKind::Unsupported);
    }

    #[test]
    fn missing_gguf_disk_weight_reports_read_error_without_io_count() {
        io_trace::init();

        let path = temp_model_path();

        let weight = Weight::gguf_disk(
            path,
            "layers.0.attn.q_proj.weight",
            gguf_info(
                "blk.0.attn_q.weight",
                &[2, 3],
                crate::loader::gguf::GGML_TYPE_F16,
                128,
            ),
        )
        .expect("failed to build GGUF disk weight");

        let error = weight
            .with_tensor(|_| ())
            .expect_err("missing GGUF file should fail");

        assert_eq!(error.kind(), io::ErrorKind::NotFound);
        assert_eq!(io_trace::read_count(), 0);
        assert_eq!(io_trace::total_bytes(), 0);
    }
}
