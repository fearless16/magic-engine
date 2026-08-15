use std::io;

use crate::inference::kv_cache::KvCache;
use crate::layers::linear::Linear;
use crate::ops::multi_head_attention::multi_head_attention;
use crate::ops::rope::rope;
use crate::tensor::Tensor;

const DEFAULT_ROPE_THETA: f32 = 10_000.0;

pub struct Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    num_heads: usize,
}

impl Attention {
    /*
    Compatibility constructor.

    Existing manually-created attention layers remain
    one-head unless explicitly configured otherwise.
    */
    pub fn new(q_proj: Linear, k_proj: Linear, v_proj: Linear, o_proj: Linear) -> Self {
        Self::with_heads(q_proj, k_proj, v_proj, o_proj, 1)
    }

    pub fn with_heads(
        q_proj: Linear,
        k_proj: Linear,
        v_proj: Linear,
        o_proj: Linear,
        num_heads: usize,
    ) -> Self {
        assert!(num_heads > 0, "attention requires at least one head");

        Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            num_heads,
        }
    }

    pub fn num_heads(&self) -> usize {
        self.num_heads
    }

    /*
    One-token self-attention reference path.
    */
    pub fn forward(&self, input: &Tensor) -> Tensor {
        self.try_forward(input)
            .expect("attention weight access failed")
    }

    pub fn try_forward(&self, input: &Tensor) -> io::Result<Tensor> {
        let q = self.q_proj.try_forward(input)?;

        let k = self.k_proj.try_forward(input)?;

        let v = self.v_proj.try_forward(input)?;

        validate_head_layout(&q, self.num_heads);

        validate_head_layout(&k, self.num_heads);

        validate_head_layout(&v, self.num_heads);

        let attended = multi_head_attention(&q, &[k], &[v], self.num_heads);

        self.o_proj.try_forward(&attended)
    }

    /*
    Full-context reference implementation.

    This recomputes K/V for the supplied context and is
    useful for correctness testing.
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

        validate_head_layout(&q, self.num_heads);

        let q = apply_rope_per_head(&q, position, self.num_heads, DEFAULT_ROPE_THETA);

        let mut keys = Vec::with_capacity(context.len());

        let mut values = Vec::with_capacity(context.len());

        for (context_position, token) in context.iter().enumerate() {
            let k = self.k_proj.try_forward(token)?;

            let v = self.v_proj.try_forward(token)?;

            validate_head_layout(&k, self.num_heads);

            validate_head_layout(&v, self.num_heads);

            keys.push(apply_rope_per_head(
                &k,
                context_position,
                self.num_heads,
                DEFAULT_ROPE_THETA,
            ));

            values.push(v);
        }

        let attended = multi_head_attention(&q, &keys, &values, self.num_heads);

        self.o_proj.try_forward(&attended)
    }

    /*
    Incremental generation.

    Position is derived from the number of K/V entries
    already stored.

    This preserves the existing engine API:

        attention.forward_step(input, cache)

    instead of forcing position through every block,
    transformer and language-model layer.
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

        validate_head_layout(&q, self.num_heads);

        validate_head_layout(&k, self.num_heads);

        validate_head_layout(&v, self.num_heads);

        let q = apply_rope_per_head(&q, position, self.num_heads, DEFAULT_ROPE_THETA);

        let k = apply_rope_per_head(&k, position, self.num_heads, DEFAULT_ROPE_THETA);

        /*
        Current KvCache owns cloned tensors and therefore
        receives references here.
        */
        cache.push(&k, &v);

        /*
        Existing KvCache returns stacked rank-2 tensors:

            [sequence_length, hidden_size]

        Multi-head primitive intentionally operates on:

            &[Tensor]

        where every Tensor is one token vector.

        Convert only at this boundary for now. GQA will
        change this representation later anyway.
        */
        let cached_keys = cache.keys();

        let cached_values = cache.values();

        let keys = split_sequence_tensor(&cached_keys, q.data.len(), "key");

        let values = split_sequence_tensor(&cached_values, q.data.len(), "value");

        let attended = multi_head_attention(&q, &keys, &values, self.num_heads);

        self.o_proj.try_forward(&attended)
    }
}

fn validate_head_layout(tensor: &Tensor, num_heads: usize) {
    assert!(num_heads > 0, "attention requires at least one head");

    assert_eq!(
        tensor.shape.len(),
        1,
        "attention projection output must be rank 1"
    );

    assert!(
        !tensor.data.is_empty(),
        "attention projection output must not be empty"
    );

    assert!(
        tensor.data.len().is_multiple_of(num_heads,),
        "attention projection width must be divisible by head count"
    );

    let head_dim = tensor.data.len() / num_heads;

    assert!(
        head_dim.is_multiple_of(2),
        "attention head dimension must be even for current RoPE"
    );
}

fn apply_rope_per_head(
    tensor: &Tensor,
    position: usize,
    num_heads: usize,
    rope_theta: f32,
) -> Tensor {
    validate_head_layout(tensor, num_heads);

    assert!(
        rope_theta.is_finite() && rope_theta > 0.0,
        "RoPE theta must be finite and greater than zero"
    );

    let hidden_size = tensor.data.len();

    let head_dim = hidden_size / num_heads;

    let mut output = Vec::with_capacity(hidden_size);

    for head_index in 0..num_heads {
        let start = head_index * head_dim;

        let end = start + head_dim;

        let head = Tensor::new(&[head_dim], tensor.data[start..end].to_vec());

        let rotated = rope(&head, position, rope_theta);

        output.extend(rotated.data);
    }

    Tensor::new(&[hidden_size], output)
}

fn split_sequence_tensor(tensor: &Tensor, expected_width: usize, kind: &str) -> Vec<Tensor> {
    assert_eq!(tensor.shape.len(), 2, "cached {kind} tensor must be rank 2");

    let sequence_length = tensor.shape[0];

    let width = tensor.shape[1];

    assert_eq!(width, expected_width, "cached {kind} width mismatch");

    assert_eq!(
        tensor.data.len(),
        sequence_length * width,
        "cached {kind} tensor shape/data mismatch"
    );

    tensor
        .data
        .chunks_exact(width)
        .map(|row| Tensor::new(&[width], row.to_vec()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::storage::weight::Weight;

    fn linear(name: &str, weight: Tensor) -> Linear {
        Linear::new(name, Weight::resident(weight), None)
    }

    fn identity(size: usize) -> Tensor {
        let mut data = vec![0.0; size * size];

        for index in 0..size {
            data[index * size + index] = 1.0;
        }

        Tensor::new(&[size, size], data)
    }

    fn attention(hidden_size: usize, num_heads: usize) -> Attention {
        Attention::with_heads(
            linear("q", identity(hidden_size)),
            linear("k", identity(hidden_size)),
            linear("v", identity(hidden_size)),
            linear("o", identity(hidden_size)),
            num_heads,
        )
    }

    #[test]
    fn attention_forward_works_for_single_token() {
        let attention = attention(2, 1);

        let input = Tensor::new(&[2], vec![2.0, 3.0]);

        let output = attention.forward(&input);

        assert_eq!(output.shape, vec![2]);

        assert_eq!(output.data, input.data);
    }

    #[test]
    fn legacy_constructor_uses_one_head() {
        let attention = Attention::new(
            linear("q", identity(2)),
            linear("k", identity(2)),
            linear("v", identity(2)),
            linear("o", identity(2)),
        );

        assert_eq!(attention.num_heads(), 1);
    }

    #[test]
    fn attention_supports_two_heads() {
        let attention = attention(4, 2);

        let input = Tensor::new(&[4], vec![1.0, 2.0, 3.0, 4.0]);

        let output = attention.forward(&input);

        assert_eq!(output.shape, vec![4]);

        assert_eq!(output.data, input.data);
    }

    #[test]
    fn attention_context_applies_rope_by_position() {
        let attention = attention(2, 1);

        let input = Tensor::new(&[2], vec![1.0, 0.0]);

        let context = [Tensor::new(&[2], vec![1.0, 0.0])];

        let position_zero = attention.forward_context(&input, &context, 0);

        let position_one = attention.forward_context(&input, &context, 1);

        assert_eq!(position_zero.shape, vec![2]);

        assert_eq!(position_one.shape, vec![2]);
    }

    #[test]
    fn rope_is_applied_independently_per_head() {
        let tensor = Tensor::new(&[4], vec![1.0, 0.0, 0.0, 1.0]);

        let rotated = apply_rope_per_head(&tensor, 1, 2, DEFAULT_ROPE_THETA);

        assert_eq!(rotated.shape, vec![4]);

        let first_head_norm =
            (rotated.data[0] * rotated.data[0] + rotated.data[1] * rotated.data[1]).sqrt();

        let second_head_norm =
            (rotated.data[2] * rotated.data[2] + rotated.data[3] * rotated.data[3]).sqrt();

        assert!((first_head_norm - 1.0).abs() < 1e-5);

        assert!((second_head_norm - 1.0).abs() < 1e-5);
    }

    #[test]
    fn attention_step_reuses_cached_keys_and_values() {
        let attention = attention(2, 1);

        let mut cache = KvCache::new();

        let first = Tensor::new(&[2], vec![1.0, 0.0]);

        let second = Tensor::new(&[2], vec![0.0, 1.0]);

        let _ = attention.forward_step(&first, &mut cache);

        let _ = attention.forward_step(&second, &mut cache);

        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn two_head_attention_step_populates_cache_once_per_token() {
        let attention = attention(4, 2);

        let mut cache = KvCache::new();

        let input = Tensor::new(&[4], vec![1.0, 0.0, 0.0, 1.0]);

        let output = attention.forward_step(&input, &mut cache);

        assert_eq!(output.shape, vec![4]);

        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn split_sequence_tensor_returns_token_vectors() {
        let tensor = Tensor::new(&[2, 4], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);

        let rows = split_sequence_tensor(&tensor, 4, "key");

        assert_eq!(rows.len(), 2);

        assert_eq!(rows[0].data, vec![1.0, 2.0, 3.0, 4.0,]);

        assert_eq!(rows[1].data, vec![5.0, 6.0, 7.0, 8.0,]);
    }

    #[test]
    #[should_panic(expected = "attention head dimension must be even for current RoPE")]
    fn rejects_odd_head_dimension_for_rope() {
        let attention = attention(6, 2);

        let input = Tensor::new(&[6], vec![1.0; 6]);

        let mut cache = KvCache::new();

        let _ = attention.forward_step(&input, &mut cache);
    }

    #[test]
    #[should_panic(expected = "attention projection width must be divisible by head count")]
    fn rejects_projection_width_not_divisible_by_heads() {
        let attention = attention(4, 3);

        let input = Tensor::new(&[4], vec![1.0; 4]);

        let _ = attention.forward(&input);
    }

    #[test]
    #[should_panic(expected = "attention requires non-empty context")]
    fn attention_rejects_empty_context() {
        let attention = attention(2, 1);

        let input = Tensor::new(&[2], vec![1.0, 0.0]);

        let _ = attention.forward_context(&input, &[], 0);
    }
}
