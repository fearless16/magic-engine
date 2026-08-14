use crate::tensor::Tensor;

pub fn rmsnorm(input: &Tensor, weight: &Tensor, eps: f32) -> Tensor {
    assert_eq!(input.shape.len(), 1, "rmsnorm input must be 1D");

    assert_eq!(weight.shape.len(), 1, "rmsnorm weight must be 1D");

    assert_eq!(
        input.data.len(),
        weight.data.len(),
        "rmsnorm input and weight size mismatch"
    );

    let mean_square =
        input.data.iter().map(|value| value * value).sum::<f32>() / input.data.len() as f32;

    let scale = 1.0 / (mean_square + eps).sqrt();

    let data = input
        .data
        .iter()
        .zip(&weight.data)
        .map(|(value, weight)| value * scale * weight)
        .collect();

    Tensor::new(&input.shape, data)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());

        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() < 1e-5, "{a} != {e}");
        }
    }

    #[test]
    fn rmsnorm_normalizes_vector() {
        let input = Tensor::new(&[2], vec![3.0, 4.0]);

        let weight = Tensor::new(&[2], vec![1.0, 1.0]);

        let output = rmsnorm(&input, &weight, 0.0);

        let rms = ((3.0_f32 * 3.0 + 4.0 * 4.0) / 2.0).sqrt();

        let expected = [3.0 / rms, 4.0 / rms];

        assert_close(&output.data, &expected);
    }

    #[test]
    fn rmsnorm_applies_weight() {
        let input = Tensor::new(&[2], vec![1.0, 1.0]);

        let weight = Tensor::new(&[2], vec![2.0, 3.0]);

        let output = rmsnorm(&input, &weight, 0.0);

        assert_close(&output.data, &[2.0, 3.0]);
    }
}
