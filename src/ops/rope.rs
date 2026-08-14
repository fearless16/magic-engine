use crate::tensor::Tensor;

pub fn rope(input: &Tensor, position: usize, base: f32) -> Tensor {
    assert_eq!(input.shape.len(), 1, "rope input must be 1D");

    assert!(!input.data.is_empty(), "rope input must not be empty");

    assert_eq!(input.data.len() % 2, 0, "rope dimension must be even");

    assert!(base > 0.0, "rope base must be positive");

    let dim = input.data.len();

    let mut output = vec![0.0_f32; dim];

    for pair in 0..(dim / 2) {
        let i = pair * 2;

        let exponent = (2 * pair) as f32 / dim as f32;

        let frequency = 1.0 / base.powf(exponent);

        let angle = position as f32 * frequency;

        let cos = angle.cos();
        let sin = angle.sin();

        let x0 = input.data[i];
        let x1 = input.data[i + 1];

        output[i] = x0 * cos - x1 * sin;

        output[i + 1] = x0 * sin + x1 * cos;
    }

    Tensor::new(&input.shape, output)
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
    fn rope_position_zero_returns_same_vector() {
        let input = Tensor::new(&[4], vec![1.0, 2.0, 3.0, 4.0]);

        let output = rope(&input, 0, 10_000.0);

        assert_close(&output.data, &input.data);
    }

    #[test]
    fn rope_rotates_two_dimensional_vector() {
        let input = Tensor::new(&[2], vec![1.0, 0.0]);

        let output = rope(&input, 1, 10_000.0);

        assert_close(&output.data, &[1.0_f32.cos(), 1.0_f32.sin()]);
    }

    #[test]
    fn rope_preserves_vector_norm() {
        let input = Tensor::new(&[4], vec![1.0, 2.0, 3.0, 4.0]);

        let output = rope(&input, 7, 10_000.0);

        let input_norm: f32 = input.data.iter().map(|x| x * x).sum();

        let output_norm: f32 = output.data.iter().map(|x| x * x).sum();

        assert!(
            (input_norm - output_norm).abs() < 1e-4,
            "{input_norm} != {output_norm}"
        );
    }

    #[test]
    #[should_panic(expected = "rope dimension must be even")]
    fn rope_rejects_odd_dimension() {
        let input = Tensor::new(&[3], vec![1.0, 2.0, 3.0]);

        let _ = rope(&input, 1, 10_000.0);
    }

    #[test]
    #[should_panic(expected = "rope input must not be empty")]
    fn rope_rejects_empty_input() {
        let input = Tensor::new(&[0], vec![]);

        let _ = rope(&input, 0, 10_000.0);
    }
}
