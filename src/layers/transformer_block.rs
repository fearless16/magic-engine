use crate::inference::kv_cache::KvCache;
use crate::layers::attention_block::AttentionBlock;
use crate::layers::ffn_block::FfnBlock;
use crate::tensor::Tensor;

pub struct TransformerBlock {
    pub attention: AttentionBlock,
    pub ffn: FfnBlock,
}

impl TransformerBlock {
    pub fn new(attention: AttentionBlock, ffn: FfnBlock) -> Self {
        Self { attention, ffn }
    }

    pub fn forward(&self, input: &Tensor) -> Tensor {
        let hidden = self.attention.forward(input);

        self.ffn.forward(&hidden)
    }

    pub fn forward_step(&self, input: &Tensor, cache: &mut KvCache) -> Tensor {
        let hidden = self.attention.forward_step(input, cache);

        self.ffn.forward(&hidden)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::layers::attention::Attention;
    use crate::layers::ffn::Ffn;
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

    fn test_transformer_block() -> TransformerBlock {
        let attention = Attention::new(
            identity_linear("block.attn.q_proj"),
            identity_linear("block.attn.k_proj"),
            identity_linear("block.attn.v_proj"),
            identity_linear("block.attn.o_proj"),
        );

        let attention_block = AttentionBlock::new(
            "block.attn",
            Tensor::new(&[2], vec![1.0, 1.0]),
            0.0,
            attention,
        );

        let ffn = Ffn::new(
            identity_linear("block.ffn.gate"),
            identity_linear("block.ffn.up"),
            identity_linear("block.ffn.down"),
        );

        let ffn_block = FfnBlock::new("block.ffn", Tensor::new(&[2], vec![1.0, 1.0]), 0.0, ffn);

        TransformerBlock::new(attention_block, ffn_block)
    }

    #[test]
    fn transformer_block_forward_works() {
        trace::init();

        let block = test_transformer_block();

        let input = Tensor::new(&[2], vec![1.0, 1.0]);

        let output = block.forward(&input);

        /*
        Attention block:

        input = [1, 1]

        RMSNorm -> [1, 1]

        Identity single-token attention
        -> [1, 1]

        residual:
        [1, 1] + [1, 1]
        =
        [2, 2]


        FFN block:

        RMSNorm([2, 2])
        =
        [1, 1]

        gate = [1, 1]
        up   = [1, 1]

        SiLU(1) = s

        gated =
        [s, s]

        down identity =
        [s, s]

        residual:
        [2, 2] + [s, s]
        */

        let silu_one = 1.0_f32 / (1.0 + (-1.0_f32).exp());

        let expected = 2.0 + silu_one;

        assert_close(&output.data, &[expected, expected]);

        assert_eq!(output.shape, vec![2]);

        /*
        Attention block:

        norm
        q
        k
        v
        o

        = 5 accesses


        FFN block:

        norm
        gate
        up
        down

        = 4 accesses

        Total = 9
        */

        assert_eq!(trace::access_count(), 9);

        /*
        Attention:
        72 bytes

        FFN:
        56 bytes

        Total:
        128 bytes
        */

        assert_eq!(trace::total_bytes(), 128);
    }

    #[test]
    fn transformer_block_forward_step_uses_cache() {
        trace::init();

        let block = test_transformer_block();

        let mut cache = KvCache::new();

        let input = Tensor::new(&[2], vec![1.0, 1.0]);

        let output = block.forward_step(&input, &mut cache);

        let silu_one = 1.0_f32 / (1.0 + (-1.0_f32).exp());

        let expected = 2.0 + silu_one;

        assert_close(&output.data, &[expected, expected]);

        assert_eq!(cache.len(), 1);

        assert_eq!(trace::access_count(), 9);

        assert_eq!(trace::total_bytes(), 128);
    }
}
