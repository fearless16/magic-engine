use crate::tensor::Tensor;

/*
Standard multi-head attention compatibility wrapper.

For ordinary MHA:

    num_attention_heads == num_key_value_heads

So every query head has its own K/V head.

Existing runtime callers keep using this function unchanged.
*/
pub fn multi_head_attention(
    query: &Tensor,
    keys: &[Tensor],
    values: &[Tensor],
    num_heads: usize,
) -> Tensor {
    grouped_query_attention(query, keys, values, num_heads, num_heads)
}

/*
Grouped-query attention.

Query layout:

    [Q head 0][Q head 1]...[Q head N]

Key/value layout:

    [KV head 0][KV head 1]...[KV head M]

where:

    num_attention_heads >= num_key_value_heads

and:

    num_attention_heads % num_key_value_heads == 0

Example:

    attention heads = 8
    kv heads        = 2

Mapping:

    Q0 ─┐
    Q1  │
    Q2  ├── KV0
    Q3 ─┘

    Q4 ─┐
    Q5  │
    Q6  ├── KV1
    Q7 ─┘

This is the important architectural difference between
plain MHA and GQA:

    Q width = attention_heads * head_dim
    K width = kv_heads * head_dim
    V width = kv_heads * head_dim
*/
pub fn grouped_query_attention(
    query: &Tensor,
    keys: &[Tensor],
    values: &[Tensor],
    num_attention_heads: usize,
    num_key_value_heads: usize,
) -> Tensor {
    assert!(
        num_attention_heads > 0,
        "attention requires at least one query head"
    );

    assert!(
        num_key_value_heads > 0,
        "attention requires at least one key/value head"
    );

    assert!(
        num_attention_heads.is_multiple_of(num_key_value_heads),
        "attention head count must be divisible by key/value head count"
    );

    assert!(!keys.is_empty(), "attention requires at least one key");

    assert_eq!(
        keys.len(),
        values.len(),
        "attention key/value count mismatch"
    );

    assert_eq!(query.shape.len(), 1, "attention query must be rank 1");

    assert!(!query.data.is_empty(), "attention query must not be empty");

    assert!(
        query.data.len().is_multiple_of(num_attention_heads),
        "query width must be divisible by attention head count"
    );

    let head_dim = query.data.len() / num_attention_heads;

    assert!(
        head_dim > 0,
        "attention head dimension must be greater than zero"
    );

    let expected_kv_width = num_key_value_heads
        .checked_mul(head_dim)
        .expect("key/value width overflow");

    for key in keys {
        validate_kv_tensor(key, expected_kv_width, "key");
    }

    for value in values {
        validate_kv_tensor(value, expected_kv_width, "value");
    }

    let query_heads_per_kv_head = num_attention_heads / num_key_value_heads;

    let mut output = vec![0.0_f32; query.data.len()];

    for query_head_index in 0..num_attention_heads {
        /*
        Example:

            Q heads = 8
            KV heads = 2
            group size = 4

        q0..q3 -> kv0
        q4..q7 -> kv1
        */
        let kv_head_index = query_head_index / query_heads_per_kv_head;

        let query_start = query_head_index * head_dim;

        let query_end = query_start + head_dim;

        let kv_start = kv_head_index * head_dim;

        let kv_end = kv_start + head_dim;

        let query_head = &query.data[query_start..query_end];

        let scale = 1.0_f32 / (head_dim as f32).sqrt();

        let mut scores = Vec::with_capacity(keys.len());

        for key in keys {
            let key_head = &key.data[kv_start..kv_end];

            scores.push(dot(query_head, key_head) * scale);
        }

        softmax_in_place(&mut scores);

        let output_head = &mut output[query_start..query_end];

        for (token_index, value) in values.iter().enumerate() {
            let value_head = &value.data[kv_start..kv_end];

            let weight = scores[token_index];

            for (output_value, value_element) in output_head.iter_mut().zip(value_head.iter()) {
                *output_value += weight * value_element;
            }
        }
    }

    Tensor::new(&[query.data.len()], output)
}

fn validate_kv_tensor(tensor: &Tensor, expected_width: usize, kind: &str) {
    assert_eq!(tensor.shape.len(), 1, "attention {kind} must be rank 1");

    assert_eq!(
        tensor.data.len(),
        expected_width,
        "attention {kind} width mismatch"
    );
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
    fn one_head_attention_returns_only_value_for_single_token() {
        let query = vector(&[1.0, 0.0]);

        let keys = [vector(&[1.0, 0.0])];

        let values = [vector(&[3.0, 4.0])];

        let output = multi_head_attention(&query, &keys, &values, 1);

        assert_eq!(output.shape, vec![2]);

        assert_eq!(output.data, vec![3.0, 4.0,]);
    }

    #[test]
    fn two_standard_heads_remain_independent() {
        let query = vector(&[1.0, 0.0, 0.0, 1.0]);

        let keys = [vector(&[1.0, 0.0, 1.0, 0.0]), vector(&[0.0, 1.0, 0.0, 1.0])];

        let values = [
            vector(&[10.0, 0.0, 100.0, 0.0]),
            vector(&[0.0, 20.0, 0.0, 200.0]),
        ];

        let output = multi_head_attention(&query, &keys, &values, 2);

        assert_eq!(output.shape, vec![4]);

        /*
        Head 0 prefers token 0.

        Head 1 prefers token 1.
        */
        assert!(output.data[0] > output.data[1]);

        assert!(output.data[3] > output.data[2]);
    }

    #[test]
    fn mha_wrapper_matches_gqa_when_head_counts_are_equal() {
        let query = vector(&[1.0, 0.0, 0.0, 1.0]);

        let keys = [vector(&[1.0, 0.0, 0.0, 1.0])];

        let values = [vector(&[2.0, 3.0, 4.0, 5.0])];

        let mha = multi_head_attention(&query, &keys, &values, 2);

        let gqa = grouped_query_attention(&query, &keys, &values, 2, 2);

        assert_eq!(mha.shape, gqa.shape);
        assert_eq!(mha.data, gqa.data);
    }

    #[test]
    fn four_query_heads_can_share_two_kv_heads() {
        /*
        head_dim = 2

        Query:
            4 heads * 2 = width 8

        K/V:
            2 heads * 2 = width 4

        Mapping:

            q0 -> kv0
            q1 -> kv0

            q2 -> kv1
            q3 -> kv1
        */

        let query = vector(&[1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]);

        let keys = [vector(&[1.0, 0.0, 0.0, 1.0])];

        let values = [vector(&[10.0, 20.0, 30.0, 40.0])];

        let output = grouped_query_attention(&query, &keys, &values, 4, 2);

        assert_eq!(output.shape, vec![8]);

        /*
        With exactly one token, softmax weight = 1.

        q0/q1 share kv0's value.
        q2/q3 share kv1's value.
        */
        assert_eq!(
            output.data,
            vec![10.0, 20.0, 10.0, 20.0, 30.0, 40.0, 30.0, 40.0,]
        );
    }

    #[test]
    fn gqa_heads_use_shared_kv_attention_scores() {
        /*
        2 query heads
        1 KV head
        head_dim = 2

        Both query heads consume the same K/V sequence,
        but each query still computes its own attention
        scores.
        */

        let query = vector(&[1.0, 0.0, 0.0, 1.0]);

        let keys = [vector(&[1.0, 0.0]), vector(&[0.0, 1.0])];

        let values = [vector(&[10.0, 0.0]), vector(&[0.0, 20.0])];

        let output = grouped_query_attention(&query, &keys, &values, 2, 1);

        /*
        Query head 0 prefers key 0.

        Query head 1 prefers key 1.

        Both queries use the same single KV head.
        */
        assert!(output.data[0] > output.data[1]);

        assert!(output.data[3] > output.data[2]);
    }

    #[test]
    fn gqa_matches_manual_softmax() {
        let query = vector(&[1.0, 0.0]);

        let keys = [vector(&[1.0, 0.0]), vector(&[0.0, 1.0])];

        let values = [vector(&[10.0, 0.0]), vector(&[0.0, 10.0])];

        let output = grouped_query_attention(&query, &keys, &values, 1, 1);

        let scale = 1.0_f32 / 2.0_f32.sqrt();

        let preferred = scale.exp() / (scale.exp() + 1.0);

        let other = 1.0 - preferred;

        assert_close(output.data[0], preferred * 10.0);

        assert_close(output.data[1], other * 10.0);
    }

    #[test]
    #[should_panic(expected = "attention head count must be divisible by key/value head count")]
    fn rejects_invalid_gqa_ratio() {
        let query = vector(&[1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);

        let keys = [vector(&[1.0, 0.0, 1.0, 0.0])];

        let values = [vector(&[1.0, 0.0, 1.0, 0.0])];

        let _ = grouped_query_attention(&query, &keys, &values, 3, 2);
    }

    #[test]
    #[should_panic(expected = "attention key width mismatch")]
    fn rejects_wrong_compact_key_width() {
        let query = vector(&[1.0, 0.0, 0.0, 1.0]);

        /*
        Q:
            heads = 2
            head_dim = 2

        KV:
            heads = 1

        Expected K width = 2.

        This fixture incorrectly gives width 4.
        */
        let keys = [vector(&[1.0, 0.0, 0.0, 1.0])];

        let values = [vector(&[1.0, 0.0])];

        let _ = grouped_query_attention(&query, &keys, &values, 2, 1);
    }

    #[test]
    #[should_panic(expected = "attention value width mismatch")]
    fn rejects_wrong_compact_value_width() {
        let query = vector(&[1.0, 0.0, 0.0, 1.0]);

        let keys = [vector(&[1.0, 0.0])];

        let values = [vector(&[1.0, 0.0, 0.0, 1.0])];

        let _ = grouped_query_attention(&query, &keys, &values, 2, 1);
    }

    #[test]
    #[should_panic(expected = "attention key/value count mismatch")]
    fn rejects_key_value_count_mismatch() {
        let query = vector(&[1.0, 0.0]);

        let keys = [vector(&[1.0, 0.0])];

        let values: [Tensor; 0] = [];

        let _ = grouped_query_attention(&query, &keys, &values, 1, 1);
    }

    #[test]
    #[should_panic(expected = "attention requires at least one query head")]
    fn rejects_zero_query_heads() {
        let query = vector(&[1.0, 0.0]);

        let keys = [query.clone()];

        let values = [query.clone()];

        let _ = grouped_query_attention(&query, &keys, &values, 0, 1);
    }

    #[test]
    #[should_panic(expected = "attention requires at least one key/value head")]
    fn rejects_zero_kv_heads() {
        let query = vector(&[1.0, 0.0]);

        let keys = [query.clone()];

        let values = [query.clone()];

        let _ = grouped_query_attention(&query, &keys, &values, 1, 0);
    }
}
