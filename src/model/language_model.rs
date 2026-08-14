use crate::layers::embedding::Embedding;
use crate::layers::linear::Linear;
use crate::model::tiny_transformer::{TinyTransformer, TinyTransformerCache};
use crate::ops;
use crate::tensor::Tensor;

pub struct TinyLanguageModel {
    pub embedding: Embedding,
    pub transformer: TinyTransformer,
    pub final_norm_weight: Tensor,
    pub final_norm_eps: f32,
    pub lm_head: Linear,
}

impl TinyLanguageModel {
    pub fn new(
        embedding: Embedding,
        transformer: TinyTransformer,
        final_norm_weight: Tensor,
        final_norm_eps: f32,
        lm_head: Linear,
    ) -> Self {
        assert_eq!(
            final_norm_weight.shape.len(),
            1,
            "final norm weight must be 1D"
        );

        Self {
            embedding,
            transformer,
            final_norm_weight,
            final_norm_eps,
            lm_head,
        }
    }

    pub fn new_cache(&self) -> TinyTransformerCache {
        TinyTransformerCache::new(self.transformer.num_layers())
    }

    pub fn forward_token(&self, token_id: usize) -> Tensor {
        let hidden = self.embedding.forward(token_id);

        let hidden = self.transformer.forward(&hidden);

        let hidden = ops::rmsnorm::rmsnorm(
            "model.norm.weight",
            &hidden,
            &self.final_norm_weight,
            self.final_norm_eps,
        );

        self.lm_head.forward(&hidden)
    }

    pub fn forward_step(&self, token_id: usize, cache: &mut TinyTransformerCache) -> Tensor {
        let hidden = self.embedding.forward(token_id);

        let hidden = self.transformer.forward_step(&hidden, cache);

        let hidden = ops::rmsnorm::rmsnorm(
            "model.norm.weight",
            &hidden,
            &self.final_norm_weight,
            self.final_norm_eps,
        );

        self.lm_head.forward(&hidden)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::layers::attention::Attention;
    use crate::layers::attention_block::AttentionBlock;
    use crate::layers::ffn::Ffn;
    use crate::layers::ffn_block::FfnBlock;
    use crate::layers::transformer_block::TransformerBlock;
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

    fn make_block() -> TransformerBlock {
        let attention = Attention::new(
            identity_linear("layers.0.attn.q_proj"),
            identity_linear("layers.0.attn.k_proj"),
            identity_linear("layers.0.attn.v_proj"),
            identity_linear("layers.0.attn.o_proj"),
        );

        let attention_block = AttentionBlock::new(
            "layers.0.attn",
            Tensor::new(&[2], vec![1.0, 1.0]),
            0.0,
            attention,
        );

        let ffn = Ffn::new(
            identity_linear("layers.0.ffn.gate"),
            identity_linear("layers.0.ffn.up"),
            identity_linear("layers.0.ffn.down"),
        );

        let ffn_block = FfnBlock::new("layers.0.ffn", Tensor::new(&[2], vec![1.0, 1.0]), 0.0, ffn);

        TransformerBlock::new(attention_block, ffn_block)
    }

    fn test_model() -> TinyLanguageModel {
        let embedding = Embedding::new(
            "tok_embeddings",
            Tensor::new(&[3, 2], vec![1.0, 1.0, 1.0, -1.0, -1.0, 1.0]),
        );

        let transformer = TinyTransformer::new(vec![make_block()]);

        let final_norm_weight = Tensor::new(&[2], vec![1.0, 1.0]);

        let lm_head = Linear::new(
            "lm_head",
            Tensor::new(&[3, 2], vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
            None,
        );

        TinyLanguageModel::new(embedding, transformer, final_norm_weight, 0.0, lm_head)
    }

    #[test]
    fn language_model_produces_logits() {
        trace::init();

        let model = test_model();

        let logits = model.forward_token(0);

        /*
        token 0 embedding:
            [1, 1]

        transformer output:
            equal positive values

        final RMSNorm:
            [1, 1]

        lm_head:
            [1, 0] -> 1
            [0, 1] -> 1
            [1, 1] -> 2
        */

        assert_close(&logits.data, &[1.0, 1.0, 2.0]);

        assert_eq!(logits.shape, vec![3]);

        /*
        embedding row      = 1 access
        transformer block  = 9 accesses
        final RMSNorm      = 1 access
        LM head            = 1 access

        total = 12
        */

        assert_eq!(trace::access_count(), 12);

        /*
        embedding row = 8 bytes
        transformer   = 128 bytes
        final norm    = 8 bytes
        lm head       = 24 bytes

        total = 168
        */

        assert_eq!(trace::total_bytes(), 168);
    }

    #[test]
    fn language_model_step_updates_cache() {
        trace::init();

        let model = test_model();

        let mut cache = model.new_cache();

        let logits = model.forward_step(0, &mut cache);

        assert_close(&logits.data, &[1.0, 1.0, 2.0]);

        assert_eq!(cache.num_layers(), 1);

        assert_eq!(cache.layer_len(0), 1);

        assert_eq!(trace::access_count(), 12);

        assert_eq!(trace::total_bytes(), 168);
    }
}
