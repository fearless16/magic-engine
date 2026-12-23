use crate::tensor::Tensor;

pub fn softmax(input: &Tensor) -> Tensor {
    assert_eq!(input.shape.len(), 1, "softmax input must be 1D");

    assert!(!input.data.is_empty(), "softmax input must not be empty");

    let max = input.data.iter().copied().fold(f32::NEG_INFINITY, f32::max);

    let exp_values: Vec<f32> = input
        .data
        .iter()
        .map(|&value| (value - max).exp())
        .collect();

    let sum: f32 = exp_values.iter().sum();

    assert!(sum.is_finite() && sum > 0.0, "softmax normalization failed");

    let data = exp_values.into_iter().map(|value| value / sum).collect();

    Tensor::new(&input.shape, data)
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
    fn softmax_uniform_values_are_equal() {
        let input = Tensor::new(&[3], vec![1.0, 1.0, 1.0]);

        let output = softmax(&input);

        assert_close(&output.data, &[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]);
    }

    #[test]
    fn softmax_outputs_sum_to_one() {
        let input = Tensor::new(&[3], vec![1.0, 2.0, 3.0]);

        let output = softmax(&input);

        let sum: f32 = output.data.iter().sum();

        assert!((sum - 1.0).abs() < 1e-5, "softmax output sum was {sum}");
    }

    #[test]
    fn softmax_handles_large_values() {
        let input = Tensor::new(&[2], vec![1000.0, 1000.0]);

        let output = softmax(&input);

        assert_close(&output.data, &[0.5, 0.5]);
    }

    #[test]
    #[should_panic(expected = "softmax input must not be empty")]
    fn softmax_rejects_empty_input() {
        let input = Tensor::new(&[0], vec![]);

        let _ = softmax(&input);
    }
}
