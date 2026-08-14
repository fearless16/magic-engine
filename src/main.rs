#![allow(dead_code)]

mod inference;
mod layers;
mod loader;
mod model;
mod ops;
mod storage;
mod tensor;
mod trace;

use inference::generation::generate_greedy;
use layers::attention::Attention;
use layers::attention_block::AttentionBlock;
use layers::embedding::Embedding;
use layers::ffn::Ffn;
use layers::ffn_block::FfnBlock;
use layers::linear::Linear;
use layers::transformer_block::TransformerBlock;
use model::language_model::TinyLanguageModel;
use model::tiny_transformer::TinyTransformer;
use tensor::Tensor;

fn identity_linear(name: &str) -> Linear {
    Linear::new(name, Tensor::new(&[2, 2], vec![1.0, 0.0, 0.0, 1.0]), None)
}

fn build_toy_model() -> TinyLanguageModel {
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

    let block = TransformerBlock::new(attention_block, ffn_block);

    let transformer = TinyTransformer::new(vec![block]);

    let embedding = Embedding::new(
        "tok_embeddings",
        Tensor::new(&[3, 2], vec![1.0, 1.0, 1.0, -1.0, -1.0, 1.0]),
    );

    let final_norm_weight = Tensor::new(&[2], vec![1.0, 1.0]);

    let lm_head = Linear::new(
        "lm_head",
        Tensor::new(&[3, 2], vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
        None,
    );

    TinyLanguageModel::new(embedding, transformer, final_norm_weight, 0.0, lm_head)
}

fn main() {
    println!("magic-engine");
    println!("============");
    println!();

    trace::init();

    let model = build_toy_model();

    let mut cache = model.new_cache();

    let start_token = 0;
    let max_new_tokens = 4;

    println!("start token: {start_token}");

    println!("max new tokens: {max_new_tokens}");

    println!();

    let tokens = generate_greedy(&model, start_token, max_new_tokens, &mut cache);

    println!();
    println!("generated tokens: {tokens:?}");

    println!("layer 0 cache entries: {}", cache.layer_len(0));

    println!("tensor accesses: {}", trace::access_count());

    println!("total bytes touched: {}", trace::total_bytes());

    trace::print_summary();
}
