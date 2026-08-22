use std::io;

use crate::ops::matvec;
use crate::storage::weight::Weight;
use crate::tensor::Tensor;

pub struct Linear {
    pub name: String,
    pub weight: Weight,
    pub bias: Option<Tensor>,
}

impl Linear {
    pub fn new(name: impl Into<String>, weight: impl Into<Weight>, bias: Option<Tensor>) -> Self {
        let weight = weight.into();

        assert_eq!(weight.shape().len(), 2, "linear weight must be 2D");

        if let Some(bias) = &bias {
            assert_eq!(bias.shape.len(), 1, "linear bias must be 1D");

            assert_eq!(
                bias.shape[0],
                weight.shape()[0],
                "linear bias size must match output size"
            );
        }

        Self {
            name: name.into(),
            weight,
            bias,
        }
    }

    pub fn try_forward(&self, input: &Tensor) -> io::Result<Tensor> {
        let weight_name = format!("{}.weight", self.name);

        let mut output = self
            .weight
            .with_tensor(|weight| matvec(&weight_name, weight, input))?;

        if let Some(bias) = &self.bias {
            assert_eq!(output.shape, bias.shape, "linear bias shape mismatch");

            for (output_value, bias_value) in output.data.iter_mut().zip(&bias.data) {
                *output_value += bias_value;
            }
        }

        Ok(output)
    }

    pub fn forward(&self, input: &Tensor) -> Tensor {
        self.try_forward(input)
            .expect("linear weight access failed")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::loader::model_file::{NamedTensor, scan_model, write_model};
    use crate::trace;

    static FILE_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_model_path() -> std::path::PathBuf {
        let id = FILE_ID.fetch_add(1, Ordering::Relaxed);

        std::env::temp_dir().join(format!(
            "magic-engine-linear-{}-{id}.mge",
            std::process::id(),
        ))
    }

    #[test]
    fn linear_forward_works() {
        trace::init();

        let layer = Linear::new(
            "test",
            Tensor::new(&[2, 2], vec![1.0, 0.0, 0.0, 1.0]),
            Some(Tensor::new(&[2], vec![1.0, 2.0])),
        );

        let input = Tensor::new(&[2], vec![10.0, 20.0]);

        let output = layer.forward(&input);

        assert_eq!(output.shape, vec![2]);

        assert_eq!(output.data, vec![11.0, 22.0,]);

        assert_eq!(trace::access_count(), 1);

        assert_eq!(trace::total_bytes(), 16);
    }

    #[test]
    fn linear_can_compute_from_disk_weight() {
        trace::init();

        let path = temp_model_path();

        let tensors = vec![NamedTensor {
            name: "disk_linear.weight".to_string(),

            tensor: Tensor::new(&[2, 2], vec![2.0, 0.0, 0.0, 3.0]),
        }];

        write_model(&path, &tensors).expect("failed to write model");

        let entry = scan_model(&path)
            .expect("failed to scan model")
            .into_iter()
            .next()
            .expect("missing weight entry");

        let layer = Linear::new("disk_linear", Weight::disk(path.clone(), entry), None);

        assert!(!layer.weight.is_resident());

        let input = Tensor::new(&[2], vec![4.0, 5.0]);

        let output = layer
            .try_forward(&input)
            .expect("disk linear forward failed");

        fs::remove_file(&path).expect("failed to remove model");

        assert_eq!(output.data, vec![8.0, 15.0,]);

        assert_eq!(trace::access_count(), 1);

        assert_eq!(trace::total_bytes(), 16);
    }

    #[test]
    fn linear_propagates_disk_read_error() {
        trace::init();

        let path = temp_model_path();

        write_model(
            &path,
            &[NamedTensor {
                name: "disk_linear.weight".to_string(),

                tensor: Tensor::new(&[2, 2], vec![1.0, 0.0, 0.0, 1.0]),
            }],
        )
        .expect("failed to write model");

        let entry = scan_model(&path)
            .expect("failed to scan model")
            .into_iter()
            .next()
            .expect("missing weight entry");

        let layer = Linear::new("disk_linear", Weight::disk(path.clone(), entry), None);

        fs::remove_file(&path).expect("failed to remove model");

        let input = Tensor::new(&[2], vec![1.0, 2.0]);

        let error = layer
            .try_forward(&input)
            .expect_err("missing disk weight should fail");

        assert_eq!(error.kind(), io::ErrorKind::NotFound);

        assert_eq!(trace::access_count(), 0);
    }
}
