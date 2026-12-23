use crate::ops::attention_score::attention_score;
use crate::ops::softmax::softmax;
use crate::tensor::Tensor;

pub fn attention_weights(query: &Tensor, keys: &Tensor) -> Tensor {
    assert_eq!(query.shape.len(), 1, "attention query must be 1D");

    assert_eq!(keys.shape.len(), 2, "attention keys must be 2D");

    let num_keys = keys.shape[0];
    let head_dim = keys.shape[1];

    assert!(num_keys > 0, "attention keys must not be empty");

    assert_eq!(
        query.shape[0], head_dim,
        "attention query and key dimensions must match"
    );

    let mut scores = Vec::with_capacity(num_keys);

    for row in 0..num_keys {
        let start = row * head_dim;
        let end = start + head_dim;

        let key = Tensor::new(&[head_dim], keys.data[start..end].to_vec());

        scores.push(attention_score(query, &key));
    }

    let scores = Tensor::new(&[num_keys], scores);

    softmax(&scores)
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
    fn attention_weights_prefers_matching_key() {
        let query = Tensor::new(&[2], vec![1.0, 0.0]);

        let keys = Tensor::new(&[2, 2], vec![1.0, 0.0, 0.0, 1.0]);

        let output = attention_weights(&query, &keys);

        let score0 = 1.0_f32 / 2.0_f32.sqrt();

        let score1 = 0.0_f32;

        let exp0 = score0.exp();
        let exp1 = score1.exp();

        let sum = exp0 + exp1;

        let expected = [exp0 / sum, exp1 / sum];

        assert_close(&output.data, &expected);

        assert!(output.data[0] > output.data[1]);
    }

    #[test]
    fn attention_weights_sum_to_one() {
        let query = Tensor::new(&[2], vec![1.0, 1.0]);

        let keys = Tensor::new(&[3, 2], vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);

        let output = attention_weights(&query, &keys);

        let sum: f32 = output.data.iter().sum();

        assert!((sum - 1.0).abs() < 1e-5, "attention weights sum was {sum}");

        assert_eq!(output.shape, vec![3]);
    }

    #[test]
    #[should_panic(expected = "attention query and key dimensions must match")]
    fn attention_weights_rejects_dimension_mismatch() {
        let query = Tensor::new(&[3], vec![1.0, 2.0, 3.0]);

        let keys = Tensor::new(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]);

        let _ = attention_weights(&query, &keys);
    }

    #[test]
    #[should_panic(expected = "attention keys must not be empty")]
    fn attention_weights_rejects_empty_keys() {
        let query = Tensor::new(&[2], vec![1.0, 2.0]);

        let keys = Tensor::new(&[0, 2], vec![]);

        let _ = attention_weights(&query, &keys);
    }
}
