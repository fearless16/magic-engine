use crate::inference::kv_cache::KvCache;
use crate::layers::linear::Linear;
use crate::ops::rope::rope;
use crate::ops::single_head_attention::single_head_attention;
use crate::tensor::Tensor;

const ROPE_BASE: f32 = 10_000.0;

pub struct Attention {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
}

impl Attention {
    pub fn new(q_proj: Linear, k_proj: Linear, v_proj: Linear, o_proj: Linear) -> Self {
        Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
        }
    }

    pub fn forward(&self, input: &Tensor) -> Tensor {
        self.forward_context(std::slice::from_ref(input))
    }

    pub fn forward_context(&self, inputs: &[Tensor]) -> Tensor {
        assert!(!inputs.is_empty(), "attention context must not be empty");

        let input_shape = &inputs[0].shape;

        assert_eq!(input_shape.len(), 1, "attention inputs must be 1D");

        for input in inputs {
            assert_eq!(
                input.shape, *input_shape,
                "attention inputs must have identical shapes"
            );
        }

        let query_input = inputs.last().expect("attention context must not be empty");

        let query_position = inputs.len() - 1;

        let query = self.q_proj.forward(query_input);

        let query = rope(&query, query_position, ROPE_BASE);

        let mut keys_data = Vec::new();
        let mut values_data = Vec::new();

        let mut key_dim = None;
        let mut value_dim = None;

        for (position, input) in inputs.iter().enumerate() {
            let key = self.k_proj.forward(input);

            let key = rope(&key, position, ROPE_BASE);

            let value = self.v_proj.forward(input);

            match key_dim {
                Some(expected) => {
                    assert_eq!(
                        key.data.len(),
                        expected,
                        "attention key dimensions must match"
                    );
                }
                None => {
                    key_dim = Some(key.data.len());
                }
            }

            match value_dim {
                Some(expected) => {
                    assert_eq!(
                        value.data.len(),
                        expected,
                        "attention value dimensions must match"
                    );
                }
                None => {
                    value_dim = Some(value.data.len());
                }
            }

            keys_data.extend_from_slice(&key.data);

            values_data.extend_from_slice(&value.data);
        }

        let key_dim = key_dim.expect("attention context must not be empty");

        let value_dim = value_dim.expect("attention context must not be empty");

        assert_eq!(
            query.data.len(),
            key_dim,
            "attention query and key dimensions must match"
        );

        let keys = Tensor::new(&[inputs.len(), key_dim], keys_data);

        let values = Tensor::new(&[inputs.len(), value_dim], values_data);

        let attended = single_head_attention(&query, &keys, &values);

        self.o_proj.forward(&attended)
    }

    pub fn forward_step(&self, input: &Tensor, cache: &mut KvCache) -> Tensor {
        assert_eq!(input.shape.len(), 1, "attention input must be 1D");

        let position = cache.len();

        let query = self.q_proj.forward(input);

        let query = rope(&query, position, ROPE_BASE);

        let key = self.k_proj.forward(input);

        let key = rope(&key, position, ROPE_BASE);

        let value = self.v_proj.forward(input);

        assert_eq!(
            query.data.len(),
            key.data.len(),
            "attention query and key dimensions must match"
        );

        cache.push(&key, &value);

        let keys = cache.keys();

        let values = cache.values();

        let attended = single_head_attention(&query, &keys, &values);

        self.o_proj.forward(&attended)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace;

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());

        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
        }
    }

    fn identity_linear(name: &str) -> Linear {
        Linear::new(name, Tensor::new(&[2, 2], vec![1.0, 0.0, 0.0, 1.0]), None)
    }

    fn identity_attention() -> Attention {
        Attention::new(
            identity_linear("attn.q_proj"),
            identity_linear("attn.k_proj"),
            identity_linear("attn.v_proj"),
            identity_linear("attn.o_proj"),
        )
    }

    #[test]
    fn attention_forward_works_for_single_token() {
        trace::init();

        let attention = identity_attention();

        let input = Tensor::new(&[2], vec![1.0, 2.0]);

        let output = attention.forward(&input);

        assert_close(&output.data, &[1.0, 2.0]);

        assert_eq!(trace::access_count(), 4);

        assert_eq!(trace::total_bytes(), 64);
    }

    #[test]
    fn attention_context_applies_rope_by_position() {
        trace::init();

        let attention = identity_attention();

        let inputs = vec![
            Tensor::new(&[2], vec![1.0, 0.0]),
            Tensor::new(&[2], vec![0.0, 1.0]),
        ];

        let output = attention.forward_context(&inputs);

        let score0 = -1.0_f32.sin() / 2.0_f32.sqrt();

        let score1 = 1.0_f32 / 2.0_f32.sqrt();

        let exp0 = score0.exp();
        let exp1 = score1.exp();

        let total = exp0 + exp1;

        let weight0 = exp0 / total;

        let weight1 = exp1 / total;

        assert_close(&output.data, &[weight0, weight1]);

        assert!(output.data[1] > output.data[0]);

        assert_eq!(trace::access_count(), 6);

        assert_eq!(trace::total_bytes(), 96);
    }

    #[test]
    fn attention_step_reuses_cached_keys_and_values() {
        let attention = identity_attention();

        let inputs = vec![
            Tensor::new(&[2], vec![1.0, 0.0]),
            Tensor::new(&[2], vec![0.0, 1.0]),
        ];

        let expected = attention.forward_context(&inputs);

        let mut cache = KvCache::new();

        trace::init();

        let _ = attention.forward_step(&inputs[0], &mut cache);

        assert_eq!(cache.len(), 1);

        /*
        Clear only trace statistics.
        KV cache remains populated.
        */
        trace::init();

        let output = attention.forward_step(&inputs[1], &mut cache);

        assert_eq!(cache.len(), 2);

        assert_close(&output.data, &expected.data);

        /*
        Second token touches only:

        q_proj
        k_proj
        v_proj
        o_proj

        Previous token K/V are reused.
        */
        assert_eq!(trace::access_count(), 4);

        assert_eq!(trace::total_bytes(), 64);
    }

    #[test]
    #[should_panic(expected = "attention context must not be empty")]
    fn attention_rejects_empty_context() {
        let attention = identity_attention();

        let inputs: Vec<Tensor> = Vec::new();

        let _ = attention.forward_context(&inputs);
    }
}
