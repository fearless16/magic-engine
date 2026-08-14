use crate::inference::kv_cache::KvCache;
use crate::layers::transformer_block::TransformerBlock;
use crate::tensor::Tensor;

pub struct TinyTransformer {
    pub blocks: Vec<TransformerBlock>,
}

impl TinyTransformer {
    pub fn new(blocks: Vec<TransformerBlock>) -> Self {
        assert!(
            !blocks.is_empty(),
            "transformer must contain at least one block"
        );

        Self { blocks }
    }

    pub fn num_layers(&self) -> usize {
        self.blocks.len()
    }

    pub fn forward(&self, input: &Tensor) -> Tensor {
        let mut hidden = input.clone();

        for block in &self.blocks {
            hidden = block.forward(&hidden);
        }

        hidden
    }

    pub fn forward_step(&self, input: &Tensor, cache: &mut TinyTransformerCache) -> Tensor {
        assert_eq!(
            cache.layers.len(),
            self.blocks.len(),
            "transformer cache layer count mismatch"
        );

        let mut hidden = input.clone();

        for (block, layer_cache) in self.blocks.iter().zip(cache.layers.iter_mut()) {
            hidden = block.forward_step(&hidden, layer_cache);
        }

        hidden
    }
}

pub struct TinyTransformerCache {
    layers: Vec<KvCache>,
}

impl TinyTransformerCache {
    pub fn new(num_layers: usize) -> Self {
        assert!(
            num_layers > 0,
            "transformer cache must contain at least one layer"
        );

        let layers = (0..num_layers).map(|_| KvCache::new()).collect();

        Self { layers }
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn layer_len(&self, layer: usize) -> usize {
        self.layers
            .get(layer)
            .expect("transformer cache layer out of bounds")
            .len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::layers::attention::Attention;
    use crate::layers::attention_block::AttentionBlock;
    use crate::layers::ffn::Ffn;
    use crate::layers::ffn_block::FfnBlock;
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

    fn make_block(layer: usize) -> TransformerBlock {
        let attention = Attention::new(
            identity_linear(&format!("layers.{layer}.attn.q_proj")),
            identity_linear(&format!("layers.{layer}.attn.k_proj")),
            identity_linear(&format!("layers.{layer}.attn.v_proj")),
            identity_linear(&format!("layers.{layer}.attn.o_proj")),
        );

        let attention_block = AttentionBlock::new(
            format!("layers.{layer}.attn"),
            Tensor::new(&[2], vec![1.0, 1.0]),
            0.0,
            attention,
        );

        let ffn = Ffn::new(
            identity_linear(&format!("layers.{layer}.ffn.gate")),
            identity_linear(&format!("layers.{layer}.ffn.up")),
            identity_linear(&format!("layers.{layer}.ffn.down")),
        );

        let ffn_block = FfnBlock::new(
            format!("layers.{layer}.ffn"),
            Tensor::new(&[2], vec![1.0, 1.0]),
            0.0,
            ffn,
        );

        TransformerBlock::new(attention_block, ffn_block)
    }

    fn test_model() -> TinyTransformer {
        TinyTransformer::new(vec![make_block(0), make_block(1)])
    }

    #[test]
    fn transformer_runs_multiple_layers() {
        trace::init();

        let model = test_model();

        let input = Tensor::new(&[2], vec![1.0, 1.0]);

        let output = model.forward(&input);

        let silu_one = 1.0_f32 / (1.0 + (-1.0_f32).exp());

        let expected = 3.0 + 2.0 * silu_one;

        assert_close(&output.data, &[expected, expected]);

        assert_eq!(model.num_layers(), 2);

        assert_eq!(trace::access_count(), 18);

        assert_eq!(trace::total_bytes(), 256);
    }

    #[test]
    fn transformer_step_uses_separate_layer_caches() {
        trace::init();

        let model = test_model();

        let mut cache = TinyTransformerCache::new(model.num_layers());

        let input = Tensor::new(&[2], vec![1.0, 1.0]);

        let _ = model.forward_step(&input, &mut cache);

        assert_eq!(cache.num_layers(), 2);

        assert_eq!(cache.layer_len(0), 1);

        assert_eq!(cache.layer_len(1), 1);

        assert_eq!(trace::access_count(), 18);

        assert_eq!(trace::total_bytes(), 256);
    }
}
