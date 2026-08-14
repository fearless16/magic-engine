use crate::tensor::Tensor;
use crate::trace;

pub fn matvec(name: &str, weights: &Tensor, input: &Tensor) -> Tensor {
    assert_eq!(weights.shape.len(), 2, "weights must be a 2D tensor");

    assert_eq!(input.shape.len(), 1, "input must be a 1D tensor");

    let rows = weights.shape[0];
    let cols = weights.shape[1];

    assert_eq!(
        input.shape[0], cols,
        "input size does not match matrix columns"
    );

    trace::record(name, weights.bytes());

    let mut output = vec![0.0_f32; rows];
    for (row, out) in output.iter_mut().enumerate() {
        let row_start = row * cols;
        let row_end = row_start + cols;

        let weight_row = &weights.data[row_start..row_end];

        *out = weight_row
            .iter()
            .zip(&input.data)
            .map(|(weight, input)| weight * input)
            .sum();
    }
    Tensor::new(&[rows], output)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());

        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-6, "{x} != {y}");
        }
    }

    #[test]
    fn identity_matrix_returns_same_vector() {
        let weights = Tensor::new(&[2, 2], vec![1.0, 0.0, 0.0, 1.0]);

        let input = Tensor::new(&[2], vec![1.0, 2.0]);

        let output = matvec("test.identity", &weights, &input);

        assert_eq!(output.shape, vec![2]);
        assert_close(&output.data, &[1.0, 2.0]);
    }

    #[test]
    fn matvec_computes_correct_values() {
        let weights = Tensor::new(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]);

        let input = Tensor::new(&[2], vec![5.0, 6.0]);

        let output = matvec("test.matrix", &weights, &input);

        assert_close(&output.data, &[17.0, 39.0]);
    }
}
