use crate::layers::linear::Linear;
use crate::ops::single_head_attention::single_head_attention;
use crate::tensor::Tensor;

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

        let first_shape = &inputs[0].shape;

        assert_eq!(first_shape.len(), 1, "attention inputs must be 1D");

        for input in inputs {
            assert_eq!(
                input.shape, *first_shape,
                "attention inputs must have identical shapes"
            );
        }

        let query_input = inputs.last().expect("attention context must not be empty");

        let query = self.q_proj.forward(query_input);

        let mut keys_data = Vec::new();
        let mut values_data = Vec::new();

        let mut key_dim = None;
        let mut value_dim = None;

        for input in inputs {
            let key = self.k_proj.forward(input);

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

    #[test]
    fn attention_forward_works_for_single_token() {
        trace::init();

        let attention = Attention::new(
            identity_linear("attn.q_proj"),
            identity_linear("attn.k_proj"),
            identity_linear("attn.v_proj"),
            identity_linear("attn.o_proj"),
        );

        let input = Tensor::new(&[2], vec![1.0, 2.0]);

        let output = attention.forward(&input);

        assert_close(&output.data, &[1.0, 2.0]);

        assert_eq!(trace::access_count(), 4);

        assert_eq!(trace::total_bytes(), 64);
    }

    #[test]
    fn attention_forward_context_uses_multiple_tokens() {
        trace::init();

        let attention = Attention::new(
            identity_linear("attn.q_proj"),
            identity_linear("attn.k_proj"),
            identity_linear("attn.v_proj"),
            identity_linear("attn.o_proj"),
        );

        let inputs = vec![
            Tensor::new(&[2], vec![1.0, 0.0]),
            Tensor::new(&[2], vec![0.0, 1.0]),
        ];

        let output = attention.forward_context(&inputs);

        let matching_score = 1.0_f32 / 2.0_f32.sqrt();

        let other_score = 0.0_f32;

        let matching_exp = matching_score.exp();

        let other_exp = other_score.exp();

        let total = matching_exp + other_exp;

        let other_weight = other_exp / total;

        let matching_weight = matching_exp / total;

        assert_close(&output.data, &[other_weight, matching_weight]);

        assert!(output.data[1] > output.data[0]);

        assert_eq!(trace::access_count(), 6);

        assert_eq!(trace::total_bytes(), 96);
    }

    #[test]
    #[should_panic(expected = "attention context must not be empty")]
    fn attention_rejects_empty_context() {
        let attention = Attention::new(
            identity_linear("attn.q_proj"),
            identity_linear("attn.k_proj"),
            identity_linear("attn.v_proj"),
            identity_linear("attn.o_proj"),
        );

        let inputs: Vec<Tensor> = Vec::new();

        let _ = attention.forward_context(&inputs);
    }
}
