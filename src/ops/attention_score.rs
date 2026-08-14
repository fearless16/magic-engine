use crate::ops::dot;
use crate::tensor::Tensor;

pub fn attention_score(query: &Tensor, key: &Tensor) -> f32 {
    assert_eq!(query.shape.len(), 1, "attention query must be 1D");

    assert_eq!(key.shape.len(), 1, "attention key must be 1D");

    assert_eq!(
        query.shape, key.shape,
        "attention query and key shapes must match"
    );

    assert!(!query.data.is_empty(), "attention query must not be empty");

    let head_dim = query.data.len() as f32;

    dot(&query.data, &key.data) / head_dim.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f32, expected: f32) {
        assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
    }

    #[test]
    fn attention_score_computes_scaled_dot_product() {
        let query = Tensor::new(&[2], vec![1.0, 2.0]);

        let key = Tensor::new(&[2], vec![3.0, 4.0]);

        let output = attention_score(&query, &key);

        let expected = 11.0_f32 / 2.0_f32.sqrt();

        assert_close(output, expected);
    }

    #[test]
    fn attention_score_can_be_zero() {
        let query = Tensor::new(&[2], vec![1.0, 0.0]);

        let key = Tensor::new(&[2], vec![0.0, 1.0]);

        let output = attention_score(&query, &key);

        assert_close(output, 0.0);
    }

    #[test]
    #[should_panic(expected = "attention query and key shapes must match")]
    fn attention_score_rejects_different_shapes() {
        let query = Tensor::new(&[2], vec![1.0, 2.0]);

        let key = Tensor::new(&[3], vec![1.0, 2.0, 3.0]);

        let _ = attention_score(&query, &key);
    }

    #[test]
    #[should_panic(expected = "attention query must not be empty")]
    fn attention_score_rejects_empty_query() {
        let query = Tensor::new(&[0], vec![]);

        let key = Tensor::new(&[0], vec![]);

        let _ = attention_score(&query, &key);
    }
}
