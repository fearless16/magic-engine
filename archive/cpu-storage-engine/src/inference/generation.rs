use crate::model::language_model::TinyLanguageModel;
use crate::model::tiny_transformer::TinyTransformerCache;
use crate::trace::byte_trace;

pub fn generate_greedy(
    model: &TinyLanguageModel,
    start_token: usize,
    max_new_tokens: usize,
    cache: &mut TinyTransformerCache,
) -> Vec<usize> {
    let mut tokens = Vec::with_capacity(max_new_tokens + 1);

    tokens.push(start_token);

    let mut current_token = start_token;

    for token_index in 0..max_new_tokens {
        byte_trace::begin_token(token_index, current_token);

        let next_token = model.next_token(current_token, cache);

        byte_trace::end_token();

        tokens.push(next_token);

        current_token = next_token;
    }

    tokens
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::layers::attention::Attention;
    use crate::layers::attention_block::AttentionBlock;
    use crate::layers::embedding::Embedding;
    use crate::layers::ffn::Ffn;
    use crate::layers::ffn_block::FfnBlock;
    use crate::layers::linear::Linear;
    use crate::layers::transformer_block::TransformerBlock;
    use crate::model::tiny_transformer::TinyTransformer;
    use crate::tensor::Tensor;
    use crate::trace;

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
    fn greedy_generation_generates_requested_tokens() {
        trace::init();

        let model = test_model();

        let mut cache = model.new_cache();

        let tokens = generate_greedy(&model, 0, 3, &mut cache);

        /*
        Start token + 3 generated tokens.
        */
        assert_eq!(tokens.len(), 4);

        assert_eq!(tokens[0], 0);

        /*
        First prediction from token 0
        is known to be token 2.
        */
        assert_eq!(tokens[1], 2);

        /*
        Three forward steps were executed.

        Each step adds one K/V entry
        to every transformer layer.
        */
        assert_eq!(cache.layer_len(0), 3);

        /*
        One generation step touches:

        embedding      1
        transformer    9
        final norm     1
        lm head        1

        = 12 accesses

        Three steps:

        12 * 3 = 36
        */
        assert_eq!(trace::access_count(), 36);
    }

    #[test]
    fn zero_new_tokens_returns_only_start_token() {
        let model = test_model();

        let mut cache = model.new_cache();

        let tokens = generate_greedy(&model, 1, 0, &mut cache);

        assert_eq!(tokens, vec![1]);

        assert_eq!(cache.layer_len(0), 0);
    }
}
