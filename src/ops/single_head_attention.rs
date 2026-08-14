use crate::ops::attention_weights::attention_weights;
use crate::ops::weighted_sum::weighted_sum;
use crate::tensor::Tensor;

pub fn single_head_attention(query: &Tensor, keys: &Tensor, values: &Tensor) -> Tensor {
    assert_eq!(query.shape.len(), 1, "attention query must be 1D");

    assert_eq!(keys.shape.len(), 2, "attention keys must be 2D");

    assert_eq!(values.shape.len(), 2, "attention values must be 2D");

    assert_eq!(
        keys.shape[0], values.shape[0],
        "attention keys and values count must match"
    );

    let weights = attention_weights(query, keys);

    weighted_sum(&weights, values)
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
    fn single_head_attention_prefers_matching_value() {
        let query = Tensor::new(&[2], vec![1.0, 0.0]);

        let keys = Tensor::new(&[2, 2], vec![1.0, 0.0, 0.0, 1.0]);

        let values = Tensor::new(&[2, 2], vec![10.0, 0.0, 0.0, 20.0]);

        let output = single_head_attention(&query, &keys, &values);

        let matching_score = 1.0_f32 / 2.0_f32.sqrt();

        let other_score = 0.0_f32;

        let matching_exp = matching_score.exp();

        let other_exp = other_score.exp();

        let total = matching_exp + other_exp;

        let matching_weight = matching_exp / total;

        let other_weight = other_exp / total;

        let expected = [matching_weight * 10.0, other_weight * 20.0];

        assert_close(&output.data, &expected);

        assert_eq!(output.shape, vec![2]);
    }

    #[test]
    fn single_head_attention_handles_single_key() {
        let query = Tensor::new(&[2], vec![1.0, 2.0]);

        let keys = Tensor::new(&[1, 2], vec![3.0, 4.0]);

        let values = Tensor::new(&[1, 3], vec![5.0, 6.0, 7.0]);

        let output = single_head_attention(&query, &keys, &values);

        assert_close(&output.data, &[5.0, 6.0, 7.0]);

        assert_eq!(output.shape, vec![3]);
    }

    #[test]
    #[should_panic(expected = "attention keys and values count must match")]
    fn single_head_attention_rejects_count_mismatch() {
        let query = Tensor::new(&[2], vec![1.0, 0.0]);

        let keys = Tensor::new(&[2, 2], vec![1.0, 0.0, 0.0, 1.0]);

        let values = Tensor::new(&[1, 2], vec![10.0, 20.0]);

        let _ = single_head_attention(&query, &keys, &values);
    }
}
