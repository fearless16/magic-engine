use crate::tensor::Tensor;

pub fn silu(input: &Tensor) -> Tensor {
    let data = input.data.iter().map(|&x| x / (1.0 + (-x).exp())).collect();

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
    fn silu_handles_zero() {
        let input = Tensor::new(&[1], vec![0.0]);

        let output = silu(&input);

        assert_close(&output.data, &[0.0]);
    }

    #[test]
    fn silu_computes_expected_values() {
        let input = Tensor::new(&[3], vec![-1.0, 1.0, 2.0]);

        let output = silu(&input);

        let expected = [
            -1.0 / (1.0 + 1.0_f32.exp()),
            1.0 / (1.0 + (-1.0_f32).exp()),
            2.0 / (1.0 + (-2.0_f32).exp()),
        ];

        assert_close(&output.data, &expected);
    }

    #[test]
    fn silu_preserves_shape() {
        let input = Tensor::new(&[4], vec![1.0, 2.0, 3.0, 4.0]);

        let output = silu(&input);

        assert_eq!(output.shape, vec![4],);
    }
}
