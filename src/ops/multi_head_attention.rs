use crate::tensor::Tensor;

pub fn multi_head_attention(
    query: &Tensor,
    keys: &[Tensor],
    values: &[Tensor],
    num_heads: usize,
) -> Tensor {
    assert!(
        !query.data.is_empty(),
        "multi-head attention requires non-empty query"
    );

    assert!(
        !keys.is_empty(),
        "multi-head attention requires at least one key"
    );

    assert_eq!(
        keys.len(),
        values.len(),
        "multi-head attention key/value count mismatch"
    );

    assert!(
        num_heads > 0,
        "multi-head attention requires at least one head"
    );

    assert_eq!(
        query.shape.len(),
        1,
        "multi-head attention query must be rank 1"
    );

    let hidden_size = query.data.len();

    assert!(
        hidden_size.is_multiple_of(num_heads,),
        "hidden size must be divisible by number of heads"
    );

    let head_dim = hidden_size / num_heads;

    assert!(
        head_dim > 0,
        "attention head dimension must be greater than zero"
    );

    for key in keys {
        assert_eq!(
            key.shape, query.shape,
            "multi-head attention key shape mismatch"
        );
    }

    for value in values {
        assert_eq!(
            value.shape, query.shape,
            "multi-head attention value shape mismatch"
        );
    }

    let mut output = vec![0.0_f32; hidden_size];

    for head_index in 0..num_heads {
        let start = head_index * head_dim;

        let end = start + head_dim;

        let query_head = &query.data[start..end];

        let scale = 1.0_f32 / (head_dim as f32).sqrt();

        let mut scores = Vec::with_capacity(keys.len());

        for key in keys {
            let key_head = &key.data[start..end];

            let score = dot(query_head, key_head) * scale;

            scores.push(score);
        }

        softmax_in_place(&mut scores);

        for (token_index, value) in values.iter().enumerate() {
            let weight = scores[token_index];

            let value_head = &value.data[start..end];

            for (output_value, input_value) in output[start..end].iter_mut().zip(value_head.iter())
            {
                *output_value += weight * input_value;
            }
        }
    }

    Tensor::new(&[hidden_size], output)
}

fn dot(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len(), "dot product length mismatch");

    left.iter()
        .zip(right.iter())
        .map(|(left, right)| left * right)
        .sum()
}

fn softmax_in_place(values: &mut [f32]) {
    assert!(!values.is_empty(), "softmax requires non-empty values");

    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);

    let mut total = 0.0_f32;

    for value in values.iter_mut() {
        *value = (*value - max).exp();

        total += *value;
    }

    assert!(
        total.is_finite() && total > 0.0,
        "softmax normalization must be finite and positive"
    );

    for value in values.iter_mut() {
        *value /= total;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vector(values: &[f32]) -> Tensor {
        Tensor::new(&[values.len()], values.to_vec())
    }

    fn assert_close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 1e-5,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn one_head_matches_standard_attention_shape() {
        let query = vector(&[1.0, 0.0]);

        let keys = [vector(&[1.0, 0.0])];

        let values = [vector(&[3.0, 4.0])];

        let output = multi_head_attention(&query, &keys, &values, 1);

        assert_eq!(output.shape, vec![2,]);

        assert_eq!(output.data, vec![3.0, 4.0,]);
    }

    #[test]
    fn two_heads_attend_independently() {
        /*
        hidden = 4
        heads  = 2
        dim    = 2

        Head 0 query:
        [1, 0]

        Head 1 query:
        [0, 1]

        Head 0 prefers token 0.
        Head 1 prefers token 1.
        */
        let query = vector(&[1.0, 0.0, 0.0, 1.0]);

        let keys = [vector(&[1.0, 0.0, 1.0, 0.0]), vector(&[0.0, 1.0, 0.0, 1.0])];

        let values = [
            vector(&[10.0, 0.0, 100.0, 0.0]),
            vector(&[0.0, 20.0, 0.0, 200.0]),
        ];

        let output = multi_head_attention(&query, &keys, &values, 2);

        assert_eq!(output.shape, vec![4,]);

        /*
        Not checking exact softmax constants
        here.

        What matters is independent head
        preference.

        Head 0 should pull strongly toward:
        [10, 0]

        Head 1 should pull strongly toward:
        [0, 200]
        */
        assert!(output.data[0] > output.data[1]);

        assert!(output.data[3] > output.data[2]);
    }

    #[test]
    fn heads_are_concatenated_in_original_order() {
        let query = vector(&[1.0, 0.0, 1.0, 0.0]);

        let keys = [vector(&[1.0, 0.0, 1.0, 0.0])];

        let values = [vector(&[1.0, 2.0, 3.0, 4.0])];

        let output = multi_head_attention(&query, &keys, &values, 2);

        assert_eq!(output.data, vec![1.0, 2.0, 3.0, 4.0,]);
    }

    #[test]
    fn two_head_output_matches_manual_softmax() {
        let query = vector(&[1.0, 0.0, 0.0, 1.0]);

        let keys = [vector(&[1.0, 0.0, 0.0, 1.0]), vector(&[0.0, 1.0, 1.0, 0.0])];

        let values = [
            vector(&[10.0, 0.0, 0.0, 20.0]),
            vector(&[0.0, 10.0, 20.0, 0.0]),
        ];

        let output = multi_head_attention(&query, &keys, &values, 2);

        let scale = 1.0_f32 / 2.0_f32.sqrt();

        let preferred = scale.exp() / (scale.exp() + 1.0);

        let other = 1.0 - preferred;

        assert_close(output.data[0], preferred * 10.0);

        assert_close(output.data[1], other * 10.0);

        assert_close(output.data[2], other * 20.0);

        assert_close(output.data[3], preferred * 20.0);
    }

    #[test]
    #[should_panic(expected = "hidden size must be divisible by number of heads")]
    fn rejects_hidden_size_not_divisible_by_heads() {
        let query = vector(&[1.0, 2.0, 3.0]);

        let keys = [query.clone()];

        let values = [query.clone()];

        let _ = multi_head_attention(&query, &keys, &values, 2);
    }

    #[test]
    #[should_panic(expected = "multi-head attention key/value count mismatch")]
    fn rejects_key_value_count_mismatch() {
        let query = vector(&[1.0, 0.0, 0.0, 1.0]);

        let keys = [query.clone()];

        let values: [Tensor; 0] = [];

        let _ = multi_head_attention(&query, &keys, &values, 2);
    }

    #[test]
    #[should_panic(expected = "multi-head attention requires at least one head")]
    fn rejects_zero_heads() {
        let query = vector(&[1.0, 0.0]);

        let keys = [query.clone()];

        let values = [query.clone()];

        let _ = multi_head_attention(&query, &keys, &values, 0);
    }
}
