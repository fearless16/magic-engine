use std::io;

use crate::ops::matvec as dense_matvec;
use crate::storage::weight::Weight;
use crate::tensor::Tensor;

pub trait WeightMatvec {
    fn matvec(&self, name: &str, input: &Tensor) -> io::Result<Tensor>;
}

impl WeightMatvec for Weight {
    fn matvec(&self, name: &str, input: &Tensor) -> io::Result<Tensor> {
        match self {
            Weight::ResidentF16 { matrix, .. } => Ok(matrix.matvec(name, input)),
            Weight::ResidentQ8_0 { matrix, .. } => Ok(matrix.matvec(name, input)),
            _ => self.with_tensor(|weights| dense_matvec(name, weights, input)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::ops::f16_matvec::F16Matrix;
    use crate::ops::q8_0_matvec::{Q8_0Block, Q8_0Matrix};

    #[test]
    fn resident_weight_executes_through_matvec_seam() {
        let weight = Weight::resident(Tensor::new(
            &[2, 2],
            vec![
                1.0, 2.0, //
                3.0, 4.0,
            ],
        ));

        let input = Tensor::new(&[2], vec![5.0, 6.0]);

        let output = WeightMatvec::matvec(&weight, "dense.weight", &input)
            .expect("resident weight matvec failed");

        assert_eq!(output.shape, vec![2]);
        assert_eq!(output.data, vec![17.0, 39.0]);
    }

    #[test]
    fn packed_f16_executes_without_generic_tensor_materialization() {
        let matrix = F16Matrix::new(
            2,
            2,
            vec![
                0x3c00, 0x4000, // 1, 2
                0x4200, 0x4400, // 3, 4
            ],
        );

        let weight = Weight::resident_f16(matrix);
        let input = Tensor::new(&[2], vec![5.0, 6.0]);

        let output = weight
            .matvec("f16.weight", &input)
            .expect("packed F16 matvec failed");

        assert_eq!(output.data, vec![17.0, 39.0]);
    }

    #[test]
    fn packed_q8_0_executes_without_generic_tensor_materialization() {
        let row0 = Q8_0Block::new(0x3c00, [1; 32]);
        let row1 = Q8_0Block::new(0x4000, [1; 32]);
        let matrix = Q8_0Matrix::new(2, 32, vec![row0, row1]);

        let weight = Weight::resident_q8_0(matrix);
        let input = Tensor::new(&[32], vec![1.0; 32]);

        let output = weight
            .matvec("q8.weight", &input)
            .expect("packed Q8_0 matvec failed");

        assert_eq!(output.data, vec![32.0, 64.0]);
    }

    #[test]
    fn matvec_seam_propagates_shape_validation() {
        let weight = Weight::resident(Tensor::new(&[2, 2], vec![1.0; 4]));
        let input = Tensor::new(&[3], vec![1.0, 2.0, 3.0]);

        let panic = std::panic::catch_unwind(|| {
            let _ = WeightMatvec::matvec(&weight, "bad.weight", &input);
        });

        assert!(panic.is_err());
    }
}
