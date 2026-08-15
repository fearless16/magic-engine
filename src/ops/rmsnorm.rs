use crate::tensor::Tensor;
use crate::trace;

pub fn rmsnorm(name: &str, input: &Tensor, weight: &Tensor, eps: f32) -> Tensor {
    assert_eq!(input.shape.len(), 1, "rmsnorm input must be 1D");

    assert_eq!(weight.shape.len(), 1, "rmsnorm weight must be 1D");

    assert_eq!(
        input.data.len(),
        weight.data.len(),
        "rmsnorm input and weight size mismatch"
    );

    trace::record(name, weight.bytes());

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

        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
        }
    }

    #[test]
    fn rmsnorm_normalizes_vector() {
        trace::init();

        let input = Tensor::new(&[2], vec![3.0, 4.0]);

        let weight = Tensor::new(&[2], vec![1.0, 1.0]);

        let output = rmsnorm("test.rmsnorm.weight", &input, &weight, 0.0);

        let rms = ((3.0_f32 * 3.0 + 4.0 * 4.0) / 2.0).sqrt();

        let expected = [3.0 / rms, 4.0 / rms];

        assert_close(&output.data, &expected);

        assert_eq!(trace::access_count(), 1);

        assert_eq!(
            trace::total_bytes(),
            u64::try_from(weight.bytes()).expect("weight byte count does not fit u64"),
        );
    }

    #[test]
    fn rmsnorm_applies_weight() {
        trace::init();

        let input = Tensor::new(&[2], vec![1.0, 1.0]);

        let weight = Tensor::new(&[2], vec![2.0, 3.0]);

        let output = rmsnorm("test.rmsnorm.weight", &input, &weight, 0.0);

        assert_close(&output.data, &[2.0, 3.0]);

        assert_eq!(trace::access_count(), 1);
    }
}
