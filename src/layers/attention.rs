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
        let query = self.q_proj.forward(input);
        let key = self.k_proj.forward(input);
        let value = self.v_proj.forward(input);

        let key_dim = key.data.len();
        let value_dim = value.data.len();

        let keys = Tensor::new(&[1, key_dim], key.data);

        let values = Tensor::new(&[1, value_dim], value.data);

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
            Linear::new(
                "attn.o_proj",
                Tensor::new(&[2, 2], vec![2.0, 0.0, 0.0, 3.0]),
                None,
            ),
        );

        let input = Tensor::new(&[2], vec![1.0, 2.0]);

        let output = attention.forward(&input);

        assert_close(&output.data, &[2.0, 6.0]);

        assert_eq!(output.shape, vec![2]);

        assert_eq!(trace::access_count(), 4);

        assert_eq!(trace::total_bytes(), 64);
    }
}
