#![allow(dead_code)]

mod inference;
mod layers;
mod loader;
mod model;
mod ops;
mod storage;
mod tensor;
mod trace;

use std::error::Error;
use std::path::PathBuf;

use inference::generation::generate_greedy;
use model::file_model::load_toy_language_model;
use model::toy_model::write_toy_model;

fn main() -> Result<(), Box<dyn Error>> {
    println!("magic-engine");
    println!("============");
    println!();

    let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("models")
        .join("toy.mge");

    /*
    Transitional fixture:

    Create the toy model once if it does not
    exist. Inference itself always loads the
    model from disk.
    */
    if !model_path.exists() {
        write_toy_model(&model_path)?;

        println!("created toy model: {}", model_path.display());
    }

    loader::inspect(&model_path)?;

    let model = load_toy_language_model(&model_path)?;

    println!("model loaded");
    println!();

    trace::init();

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

    Ok(())
}
