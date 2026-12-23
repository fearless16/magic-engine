use crate::tensor::Tensor;

pub fn weighted_sum(weights: &Tensor, values: &Tensor) -> Tensor {
    assert_eq!(weights.shape.len(), 1, "attention weights must be 1D");

    assert_eq!(values.shape.len(), 2, "attention values must be 2D");

    let num_values = values.shape[0];
    let head_dim = values.shape[1];

    assert!(num_values > 0, "attention values must not be empty");

    assert_eq!(
        weights.shape[0], num_values,
        "attention weights and values count must match"
    );

    let mut output = vec![0.0_f32; head_dim];

    for value_index in 0..num_values {
        let weight = weights.data[value_index];

        let row_start = value_index * head_dim;
        let row_end = row_start + head_dim;

        let value_row = &values.data[row_start..row_end];

        for (out, value) in output.iter_mut().zip(value_row) {
            *out += weight * value;
        }
    }

    Tensor::new(&[head_dim], output)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());

        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
        }
    }

    #[test]
    fn weighted_sum_combines_values() {
        let weights = Tensor::new(&[2], vec![0.25, 0.75]);

        let values = Tensor::new(&[2, 2], vec![2.0, 4.0, 6.0, 8.0]);

        let output = weighted_sum(&weights, &values);

        assert_close(&output.data, &[5.0, 7.0]);

        assert_eq!(output.shape, vec![2]);
    }

    #[test]
    fn weighted_sum_can_select_one_value() {
        let weights = Tensor::new(&[2], vec![1.0, 0.0]);

        let values = Tensor::new(&[2, 3], vec![1.0, 2.0, 3.0, 9.0, 8.0, 7.0]);

        let output = weighted_sum(&weights, &values);

        assert_close(&output.data, &[1.0, 2.0, 3.0]);
    }

    #[test]
    #[should_panic(expected = "attention weights and values count must match")]
    fn weighted_sum_rejects_count_mismatch() {
        let weights = Tensor::new(&[2], vec![0.5, 0.5]);

        let values = Tensor::new(&[3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

        let _ = weighted_sum(&weights, &values);
    }

    #[test]
    #[should_panic(expected = "attention values must not be empty")]
    fn weighted_sum_rejects_empty_values() {
        let weights = Tensor::new(&[0], vec![]);

        let values = Tensor::new(&[0, 2], vec![]);

        let _ = weighted_sum(&weights, &values);
    }
}
