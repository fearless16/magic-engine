use crate::inference::kv_cache::KvCache;
use crate::layers::attention::Attention;
use crate::ops;
use crate::tensor::Tensor;

pub struct AttentionBlock {
    pub name: String,
    pub norm_weight: Tensor,
    pub norm_eps: f32,
    pub attention: Attention,
}

impl AttentionBlock {
    pub fn new(
        name: impl Into<String>,
        norm_weight: Tensor,
        norm_eps: f32,
        attention: Attention,
    ) -> Self {
        Self {
            name: name.into(),
            norm_weight,
            norm_eps,
            attention,
        }
    }

    pub fn forward(&self, input: &Tensor) -> Tensor {
        let norm_name = format!("{}.norm.weight", self.name);

        let normalized = ops::rmsnorm::rmsnorm(&norm_name, input, &self.norm_weight, self.norm_eps);

        let attention_output = self.attention.forward(&normalized);

        ops::add::add(input, &attention_output)
    }

    pub fn forward_step(&self, input: &Tensor, cache: &mut KvCache) -> Tensor {
        let norm_name = format!("{}.norm.weight", self.name);

        let normalized = ops::rmsnorm::rmsnorm(&norm_name, input, &self.norm_weight, self.norm_eps);

        let attention_output = self.attention.forward_step(&normalized, cache);

        ops::add::add(input, &attention_output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::linear::Linear;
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
            identity_linear("block.attn.q_proj"),
            identity_linear("block.attn.k_proj"),
            identity_linear("block.attn.v_proj"),
            identity_linear("block.attn.o_proj"),
        )
    }

    fn test_block() -> AttentionBlock {
        AttentionBlock::new(
            "block.attn",
            Tensor::new(&[2], vec![1.0, 1.0]),
            0.0,
            identity_attention(),
        )
    }

    #[test]
    fn attention_block_forward_works() {
        trace::init();

        let block = test_block();

        let input = Tensor::new(&[2], vec![1.0, 1.0]);

        let output = block.forward(&input);

        /*
        RMSNorm([1, 1]) = [1, 1]

        Single-token attention with
        identity projections returns:

            [1, 1]

        Residual:

            [1, 1] + [1, 1]
            =
            [2, 2]
        */

        assert_close(&output.data, &[2.0, 2.0]);

        assert_eq!(output.shape, vec![2]);

        /*
        norm weight
        q_proj
        k_proj
        v_proj
        o_proj
        */
        assert_eq!(trace::access_count(), 5);

        /*
        norm = 2 f32 = 8 bytes

        q/k/v/o:
        4 matrices
        each 2x2 f32
        each = 16 bytes

        8 + 64 = 72 bytes
        */
        assert_eq!(trace::total_bytes(), 72);
    }

    #[test]
    fn attention_block_forward_step_populates_cache() {
        trace::init();

        let block = test_block();

        let mut cache = KvCache::new();

        let input = Tensor::new(&[2], vec![1.0, 1.0]);

        let output = block.forward_step(&input, &mut cache);

        assert_close(&output.data, &[2.0, 2.0]);

        assert_eq!(cache.len(), 1);

        assert_eq!(trace::access_count(), 5);

        assert_eq!(trace::total_bytes(), 72);
    }
}
