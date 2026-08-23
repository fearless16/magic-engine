use std::io;

use crate::storage::weight::Weight;
use crate::storage::weight_exec::WeightMatvec;
use crate::tensor::Tensor;

#[derive(Debug, Clone)]
pub struct Linear {
    pub name: String,
    pub weight: Weight,
    pub bias: Option<Tensor>,
}

impl Linear {
    pub fn new(name: impl Into<String>, weight: impl Into<Weight>, bias: Option<Tensor>) -> Self {
        Self {
            name: name.into(),
            weight: weight.into(),
            bias,
        }
    }

    /*
    Legacy/infallible execution contract.

    Existing in-memory model code expects Linear::forward() -> Tensor.
    Disk-backed paths that need to propagate I/O errors use try_forward().
    */
    pub fn forward(&self, input: &Tensor) -> Tensor {
        self.try_forward(input).expect("linear forward failed")
    }

    /*
    Fallible execution contract.

    All actual weight execution goes through WeightMatvec so packed F16/Q8
    can later be dispatched here without teaching Linear about storage
    formats.
    */
    pub fn try_forward(&self, input: &Tensor) -> io::Result<Tensor> {
        let weight_name = weight_tensor_name(&self.name);

        let mut output = self.weight.matvec(&weight_name, input)?;

        if let Some(bias) = &self.bias {
            assert_eq!(
                output.shape, bias.shape,
                "linear bias shape mismatch: output={:?}, bias={:?}",
                output.shape, bias.shape
            );

            for (value, bias_value) in output.data.iter_mut().zip(&bias.data) {
                *value += *bias_value;
            }
        }

        Ok(output)
    }
}

fn weight_tensor_name(name: &str) -> String {
    if name.ends_with(".weight") {
        name.to_string()
    } else {
        format!("{name}.weight")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::loader::model_file::{NamedTensor, scan_model, write_model};

    static FILE_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_model_path() -> PathBuf {
        let id = FILE_ID.fetch_add(1, Ordering::Relaxed);

        std::env::temp_dir().join(format!(
            "magic-engine-linear-{}-{id}.mge",
            std::process::id(),
        ))
    }

    #[test]
    fn linear_forward_works() {
        let weight = Tensor::new(
            &[2, 2],
            vec![
                1.0, 2.0, //
                3.0, 4.0,
            ],
        );

        let bias = Tensor::new(&[2], vec![0.5, -0.5]);

        let linear = Linear::new("linear", weight, Some(bias));

        let input = Tensor::new(&[2], vec![5.0, 6.0]);

        let output = linear.forward(&input);

        assert_eq!(output.shape, vec![2]);
        assert_eq!(output.data, vec![17.5, 38.5]);
    }

    #[test]
    fn linear_can_compute_from_disk_weight() {
        let path = temp_model_path();

        write_model(
            &path,
            &[NamedTensor {
                name: "disk.weight".to_string(),
                tensor: Tensor::new(
                    &[2, 2],
                    vec![
                        1.0, 2.0, //
                        3.0, 4.0,
                    ],
                ),
            }],
        )
        .expect("failed to write model");

        let entry = scan_model(&path)
            .expect("failed to scan model")
            .into_iter()
            .next()
            .expect("missing disk tensor");

        let linear = Linear::new("disk", Weight::disk(path.clone(), entry), None);

        let input = Tensor::new(&[2], vec![5.0, 6.0]);

        let output = linear
            .try_forward(&input)
            .expect("disk-backed linear forward failed");

        fs::remove_file(path).expect("failed to remove model");

        assert_eq!(output.data, vec![17.0, 39.0]);
    }

    #[test]
    fn linear_propagates_disk_read_error() {
        let path = temp_model_path();

        write_model(
            &path,
            &[NamedTensor {
                name: "missing.weight".to_string(),
                tensor: Tensor::new(&[2, 2], vec![1.0; 4]),
            }],
        )
        .expect("failed to write model");

        let entry = scan_model(&path)
            .expect("failed to scan model")
            .into_iter()
            .next()
            .expect("missing tensor entry");

        let linear = Linear::new("missing", Weight::disk(path.clone(), entry), None);

        fs::remove_file(path).expect("failed to remove model");

        let input = Tensor::new(&[2], vec![1.0, 1.0]);

        let error = linear
            .try_forward(&input)
            .expect_err("missing model file should fail");

        assert_eq!(error.kind(), io::ErrorKind::NotFound);
    }

    #[test]
    fn weight_name_is_not_double_suffixed() {
        assert_eq!(weight_tensor_name("layer"), "layer.weight");
        assert_eq!(weight_tensor_name("layer.weight"), "layer.weight");
    }
}
