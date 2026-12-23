use std::io;

use crate::inference::kv_cache::KvCache;
use crate::layers::linear::Linear;
use crate::ops::multi_head_attention::grouped_query_attention;
use crate::ops::rope::rope;
use crate::tensor::Tensor;

const DEFAULT_ROPE_THETA: f32 = 10_000.0;

pub struct Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    rope_theta: f32,
}

impl Attention {
    /*
    Legacy compatibility constructor.

    Old manually-created attention layers remain:

        attention heads = 1
        kv heads        = 1
    */
    pub fn new(q_proj: Linear, k_proj: Linear, v_proj: Linear, o_proj: Linear) -> Self {
        Self::with_gqa(q_proj, k_proj, v_proj, o_proj, 1, 1, DEFAULT_ROPE_THETA)
    }

    /*
    Standard multi-head attention compatibility.

    MHA has:

        attention heads == kv heads
    */
    pub fn with_heads(
        q_proj: Linear,
        k_proj: Linear,
        v_proj: Linear,
        o_proj: Linear,
        num_heads: usize,
    ) -> Self {
        Self::with_gqa(
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            num_heads,
            num_heads,
            DEFAULT_ROPE_THETA,
        )
    }

    /*
    Full attention architecture constructor.

    Supports:

        MHA:
            attention_heads == kv_heads

        GQA:
            attention_heads > kv_heads

        MQA:
            kv_heads == 1
    */
    pub fn with_gqa(
        q_proj: Linear,
        k_proj: Linear,
        v_proj: Linear,
        o_proj: Linear,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        rope_theta: f32,
    ) -> Self {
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

        assert!(
            rope_theta.is_finite() && rope_theta > 0.0,
            "RoPE theta must be finite and greater than zero"
        );

        Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            num_attention_heads,
            num_key_value_heads,
            rope_theta,
        }
    }

    /*
    Compatibility name used by existing tests/callers.
    */
    pub fn num_heads(&self) -> usize {
        self.num_attention_heads
    }

    pub fn num_attention_heads(&self) -> usize {
        self.num_attention_heads
    }

    pub fn num_key_value_heads(&self) -> usize {
        self.num_key_value_heads
    }

    pub fn rope_theta(&self) -> f32 {
        self.rope_theta
    }

    /*
    Single-token reference attention.

    With only one key/value token, softmax weight is 1.

    This path intentionally does not apply RoPE because
    there is no positional competition between tokens.
    */
    pub fn forward(&self, input: &Tensor) -> Tensor {
        self.try_forward(input)
            .expect("attention weight access failed")
    }

    pub fn try_forward(&self, input: &Tensor) -> io::Result<Tensor> {
        let q = self.q_proj.try_forward(input)?;
        let k = self.k_proj.try_forward(input)?;
        let v = self.v_proj.try_forward(input)?;

        let head_dim = self.validate_qkv(&q, &k, &v);

        debug_assert_eq!(q.data.len(), self.num_attention_heads * head_dim);

        let attended = grouped_query_attention(
            &q,
            &[k],
            &[v],
            self.num_attention_heads,
            self.num_key_value_heads,
        );

        self.o_proj.try_forward(&attended)
    }

    /*
    Reference full-context implementation.

    K/V are recomputed for all supplied tokens.
    Incremental generation should use forward_step().
    */
    pub fn forward_context(&self, input: &Tensor, context: &[Tensor], position: usize) -> Tensor {
        self.try_forward_context(input, context, position)
            .expect("attention context weight access failed")
    }

    pub fn try_forward_context(
        &self,
        input: &Tensor,
        context: &[Tensor],
        position: usize,
    ) -> io::Result<Tensor> {
        assert!(!context.is_empty(), "attention requires non-empty context");

        let q = self.q_proj.try_forward(input)?;

        let head_dim = validate_query_layout(&q, self.num_attention_heads);

        let q = apply_rope_per_head(&q, position, self.num_attention_heads, self.rope_theta);

        let expected_kv_width = checked_kv_width(self.num_key_value_heads, head_dim);

        let mut keys = Vec::with_capacity(context.len());
        let mut values = Vec::with_capacity(context.len());

        for (context_position, token) in context.iter().enumerate() {
            let k = self.k_proj.try_forward(token)?;
            let v = self.v_proj.try_forward(token)?;

            validate_kv_layout(&k, expected_kv_width, "key");

            validate_kv_layout(&v, expected_kv_width, "value");

            /*
            K has only KV heads.

            Therefore RoPE must split K using
            num_key_value_heads, not query-head count.
            */
            let k = apply_rope_per_head(
                &k,
                context_position,
                self.num_key_value_heads,
                self.rope_theta,
            );

            keys.push(k);
            values.push(v);
        }

        let attended = grouped_query_attention(
            &q,
            &keys,
            &values,
            self.num_attention_heads,
            self.num_key_value_heads,
        );

        self.o_proj.try_forward(&attended)
    }

    /*
    Incremental generation.

    Position is the number of tokens already present
    in this layer's KV cache.
    */
    pub fn forward_step(&self, input: &Tensor, cache: &mut KvCache) -> Tensor {
        self.try_forward_step(input, cache)
            .expect("attention step weight access failed")
    }

    pub fn try_forward_step(&self, input: &Tensor, cache: &mut KvCache) -> io::Result<Tensor> {
        let position = cache.len();

        let q = self.q_proj.try_forward(input)?;
        let k = self.k_proj.try_forward(input)?;
        let v = self.v_proj.try_forward(input)?;

        self.validate_qkv(&q, &k, &v);

        let q = apply_rope_per_head(&q, position, self.num_attention_heads, self.rope_theta);

        let k = apply_rope_per_head(&k, position, self.num_key_value_heads, self.rope_theta);

        /*
        Compact K/V go directly into cache.

        Example:

            hidden      = 8
            query heads = 4
            kv heads    = 2
            head_dim    = 2

        Q width = 8
        K width = 4
        V width = 4

        Cache stores only those compact 4-element
        K/V vectors instead of expanding them to 8.
        */
        cache.push(&k, &v);

        let attended = grouped_query_attention(
            &q,
            cache.key_vectors(),
            cache.value_vectors(),
            self.num_attention_heads,
            self.num_key_value_heads,
        );

        self.o_proj.try_forward(&attended)
    }

    fn validate_qkv(&self, query: &Tensor, key: &Tensor, value: &Tensor) -> usize {
        let head_dim = validate_query_layout(query, self.num_attention_heads);

        let expected_kv_width = checked_kv_width(self.num_key_value_heads, head_dim);

        validate_kv_layout(key, expected_kv_width, "key");

        validate_kv_layout(value, expected_kv_width, "value");

        head_dim
    }
}

fn validate_query_layout(tensor: &Tensor, num_attention_heads: usize) -> usize {
    assert!(
        num_attention_heads > 0,
        "attention requires at least one query head"
    );

    assert_eq!(
        tensor.shape.len(),
        1,
        "attention query projection output must be rank 1"
    );

    assert!(
        !tensor.data.is_empty(),
        "attention query projection output must not be empty"
    );

    assert!(
        tensor.data.len().is_multiple_of(num_attention_heads),
        "query projection width must be divisible by attention head count"
    );

    let head_dim = tensor.data.len() / num_attention_heads;

    assert!(
        head_dim > 0,
        "attention head dimension must be greater than zero"
    );

    /*
    Current RoPE rotates adjacent pairs independently
    inside each head.
    */
    assert!(
        head_dim.is_multiple_of(2),
        "attention head dimension must be even for current RoPE"
    );

    head_dim
}

fn validate_kv_layout(tensor: &Tensor, expected_width: usize, kind: &str) {
    assert_eq!(
        tensor.shape.len(),
        1,
        "attention {kind} projection output must be rank 1"
    );

    assert_eq!(
        tensor.data.len(),
        expected_width,
        "attention {kind} projection width mismatch"
    );
}

fn checked_kv_width(num_key_value_heads: usize, head_dim: usize) -> usize {
    num_key_value_heads
        .checked_mul(head_dim)
        .expect("attention key/value width overflow")
}

fn apply_rope_per_head(
    tensor: &Tensor,
    position: usize,
    num_heads: usize,
    rope_theta: f32,
) -> Tensor {
    assert!(num_heads > 0, "RoPE requires at least one head");

    assert_eq!(tensor.shape.len(), 1, "RoPE attention input must be rank 1");

    assert!(
        !tensor.data.is_empty(),
        "RoPE attention input must not be empty"
    );

    assert!(
        tensor.data.len().is_multiple_of(num_heads),
        "RoPE attention width must be divisible by head count"
    );

    assert!(
        rope_theta.is_finite() && rope_theta > 0.0,
        "RoPE theta must be finite and greater than zero"
    );

    let head_dim = tensor.data.len() / num_heads;

    assert!(
        head_dim.is_multiple_of(2),
        "attention head dimension must be even for current RoPE"
    );

    let mut output = Vec::with_capacity(tensor.data.len());

    for head_index in 0..num_heads {
        let start = head_index * head_dim;

        let end = start + head_dim;

        let head = Tensor::new(&[head_dim], tensor.data[start..end].to_vec());

        let rotated = rope(&head, position, rope_theta);

        output.extend(rotated.data);
    }

    Tensor::new(&[tensor.data.len()], output)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::storage::weight::Weight;

    fn linear(name: &str, weight: Tensor) -> Linear {
        Linear::new(name, Weight::resident(weight), None)
    }

    fn matrix(rows: usize, columns: usize) -> Tensor {
        let mut data = vec![0.0; rows * columns];

        for index in 0..rows.min(columns) {
            data[index * columns + index] = 1.0;
        }

        Tensor::new(&[rows, columns], data)
    }

    fn mha_attention(hidden_size: usize, num_heads: usize) -> Attention {
        Attention::with_heads(
            linear("q", matrix(hidden_size, hidden_size)),
            linear("k", matrix(hidden_size, hidden_size)),
            linear("v", matrix(hidden_size, hidden_size)),
            linear("o", matrix(hidden_size, hidden_size)),
            num_heads,
        )
    }

    fn gqa_attention(
        hidden_size: usize,
        num_attention_heads: usize,
        num_key_value_heads: usize,
    ) -> Attention {
        let head_dim = hidden_size / num_attention_heads;

        let kv_width = num_key_value_heads * head_dim;

        Attention::with_gqa(
            linear("q", matrix(hidden_size, hidden_size)),
            linear("k", matrix(kv_width, hidden_size)),
            linear("v", matrix(kv_width, hidden_size)),
            linear("o", matrix(hidden_size, hidden_size)),
            num_attention_heads,
            num_key_value_heads,
            DEFAULT_ROPE_THETA,
        )
    }

    #[test]
    fn legacy_constructor_uses_one_head() {
        let attention = Attention::new(
            linear("q", matrix(2, 2)),
            linear("k", matrix(2, 2)),
            linear("v", matrix(2, 2)),
            linear("o", matrix(2, 2)),
        );

        assert_eq!(attention.num_attention_heads(), 1);

        assert_eq!(attention.num_key_value_heads(), 1);
    }

    #[test]
    fn standard_mha_uses_same_query_and_kv_head_count() {
        let attention = mha_attention(4, 2);

        assert_eq!(attention.num_heads(), 2);

        assert_eq!(attention.num_attention_heads(), 2);

        assert_eq!(attention.num_key_value_heads(), 2);
    }

    #[test]
    fn gqa_tracks_separate_query_and_kv_head_counts() {
        let attention = gqa_attention(8, 4, 2);

        assert_eq!(attention.num_attention_heads(), 4);

        assert_eq!(attention.num_key_value_heads(), 2);
    }

    #[test]
    fn attention_forward_works_for_single_token() {
        let attention = mha_attention(2, 1);

        let input = Tensor::new(&[2], vec![2.0, 3.0]);

        let output = attention.forward(&input);

        assert_eq!(output.shape, vec![2]);

        assert_eq!(output.data, input.data);
    }

    #[test]
    fn multi_head_attention_supports_two_heads() {
        let attention = mha_attention(4, 2);

        let input = Tensor::new(&[4], vec![1.0, 2.0, 3.0, 4.0]);

        let output = attention.forward(&input);

        assert_eq!(output.shape, vec![4]);

        assert_eq!(output.data, input.data);
    }

    #[test]
    fn gqa_forward_uses_compact_kv_projections() {
        let attention = gqa_attention(8, 4, 2);

        let input = Tensor::new(&[8], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);

        let output = attention.forward(&input);

        /*
        K/V width is only 4:

            kv heads = 2
            head_dim = 2

        With one token, every query head receives the
        value from its mapped KV head.
        */
        assert_eq!(output.shape, vec![8]);

        assert_eq!(output.data, vec![1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0,]);
    }

    #[test]
    fn attention_context_supports_gqa() {
        let attention = gqa_attention(8, 4, 2);

        let input = Tensor::new(&[8], vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]);

        let context = [input.clone()];

        let output = attention.forward_context(&input, &context, 0);

        assert_eq!(output.shape, vec![8]);
    }

    #[test]
    fn attention_step_reuses_cached_keys_and_values() {
        let attention = mha_attention(2, 1);

        let mut cache = KvCache::new();

        let first = Tensor::new(&[2], vec![1.0, 0.0]);

        let second = Tensor::new(&[2], vec![0.0, 1.0]);

        let _ = attention.forward_step(&first, &mut cache);

        let _ = attention.forward_step(&second, &mut cache);

        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn gqa_step_stores_compact_kv_cache() {
        let attention = gqa_attention(8, 4, 2);

        let mut cache = KvCache::new();

        let input = Tensor::new(&[8], vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]);

        let output = attention.forward_step(&input, &mut cache);

        assert_eq!(output.shape, vec![8]);

        assert_eq!(cache.len(), 1);

        /*
        hidden      = 8
        query heads = 4
        kv heads    = 2
        head_dim    = 2

        cached K/V width = 2 * 2 = 4
        */
        assert_eq!(cache.key_width(), Some(4));

        assert_eq!(cache.value_width(), Some(4));
    }

    #[test]
    fn gqa_step_reuses_compact_cache_across_tokens() {
        let attention = gqa_attention(8, 4, 2);

        let mut cache = KvCache::new();

        let first = Tensor::new(&[8], vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]);

        let second = Tensor::new(&[8], vec![0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0]);

        let _ = attention.forward_step(&first, &mut cache);

        let output = attention.forward_step(&second, &mut cache);

        assert_eq!(output.shape, vec![8]);

        assert_eq!(cache.len(), 2);

        assert_eq!(cache.key_width(), Some(4));
    }

    #[test]
    fn rope_is_applied_independently_per_head() {
        let tensor = Tensor::new(&[4], vec![1.0, 0.0, 0.0, 1.0]);

        let rotated = apply_rope_per_head(&tensor, 1, 2, DEFAULT_ROPE_THETA);

        let first_head_norm =
            (rotated.data[0] * rotated.data[0] + rotated.data[1] * rotated.data[1]).sqrt();

        let second_head_norm =
            (rotated.data[2] * rotated.data[2] + rotated.data[3] * rotated.data[3]).sqrt();

        assert!((first_head_norm - 1.0).abs() < 1e-5);

        assert!((second_head_norm - 1.0).abs() < 1e-5);
    }

    #[test]
    fn custom_rope_theta_is_stored() {
        let attention = Attention::with_gqa(
            linear("q", matrix(4, 4)),
            linear("k", matrix(4, 4)),
            linear("v", matrix(4, 4)),
            linear("o", matrix(4, 4)),
            2,
            2,
            5_000.0,
        );

        assert_eq!(attention.rope_theta(), 5_000.0);
    }

    #[test]
    #[should_panic(expected = "attention head count must be divisible by key/value head count")]
    fn rejects_invalid_gqa_ratio() {
        let _ = Attention::with_gqa(
            linear("q", matrix(6, 6)),
            linear("k", matrix(4, 6)),
            linear("v", matrix(4, 6)),
            linear("o", matrix(6, 6)),
            3,
            2,
            DEFAULT_ROPE_THETA,
        );
    }

    #[test]
    #[should_panic(expected = "attention head dimension must be even for current RoPE")]
    fn rejects_odd_head_dimension_for_rope() {
        let attention = mha_attention(6, 2);

        let input = Tensor::new(&[6], vec![1.0; 6]);

        let mut cache = KvCache::new();

        let _ = attention.forward_step(&input, &mut cache);
    }

    #[test]
    #[should_panic(expected = "attention key projection width mismatch")]
    fn rejects_wrong_gqa_key_width() {
        let attention = Attention::with_gqa(
            linear("q", matrix(8, 8)),
            /*
            Expected width:

                kv_heads 2 * head_dim 2 = 4

            Incorrect fixture gives width 8.
            */
            linear("k", matrix(8, 8)),
            linear("v", matrix(4, 8)),
            linear("o", matrix(8, 8)),
            4,
            2,
            DEFAULT_ROPE_THETA,
        );

        let input = Tensor::new(&[8], vec![1.0; 8]);

        let _ = attention.forward(&input);
    }

    #[test]
    #[should_panic(expected = "attention requires non-empty context")]
    fn attention_rejects_empty_context() {
        let attention = mha_attention(2, 1);

        let input = Tensor::new(&[2], vec![1.0, 0.0]);

        let _ = attention.forward_context(&input, &[], 0);
    }
}
