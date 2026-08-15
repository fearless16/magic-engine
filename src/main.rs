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
use std::io;
use std::path::PathBuf;

use inference::generation::generate_greedy;
use model::file_model::{
    DEFAULT_TOY_RAM_CACHE_BYTES, ToyPlacementPolicy, load_toy_language_model_with_placement,
};
use model::toy_model::write_toy_model;

fn main() -> Result<(), Box<dyn Error>> {
    println!("magic-engine");
    println!("============");
    println!();

    let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("models")
        .join("toy.mge");

    if !model_path.exists() {
        write_toy_model(&model_path)?;

        println!("created toy model: {}", model_path.display());
    }

    loader::inspect(&model_path)?;

    let ram_cache_bytes = ram_cache_budget()?;

    let placement = placement_policy()?;

    println!("ram cache budget: {ram_cache_bytes} bytes");

    println!("placement policy: {}", placement.as_str());

    let model = load_toy_language_model_with_placement(&model_path, ram_cache_bytes, placement)?;

    println!("model loaded");
    println!();

    trace::init();
    storage::io_trace::init();
    storage::cache_trace::init();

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

    println!("disk reads: {}", storage::io_trace::read_count());

    println!("disk bytes read: {}", storage::io_trace::total_bytes());

    println!("cache hits: {}", storage::cache_trace::hit_count());

    println!("cache misses: {}", storage::cache_trace::miss_count());

    println!("cache inserts: {}", storage::cache_trace::insert_count());

    println!(
        "cache evictions: {}",
        storage::cache_trace::eviction_count()
    );

    println!("cache bypasses: {}", storage::cache_trace::bypass_count());

    trace::print_summary();
    storage::io_trace::print_summary();
    storage::cache_trace::print_summary();

    Ok(())
}

fn ram_cache_budget() -> Result<usize, Box<dyn Error>> {
    match std::env::var("MAGIC_RAM_CACHE_BYTES") {
        Ok(value) => Ok(value.parse::<usize>()?),

        Err(std::env::VarError::NotPresent) => Ok(DEFAULT_TOY_RAM_CACHE_BYTES),

        Err(error) => Err(Box::new(error)),
    }
}

fn placement_policy() -> Result<ToyPlacementPolicy, Box<dyn Error>> {
    match std::env::var("MAGIC_PLACEMENT") {
        Ok(value) => match value.as_str() {
            "lru" => Ok(ToyPlacementPolicy::Lru),

            "pinned-attention" => Ok(ToyPlacementPolicy::PinnedAttention),

            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid MAGIC_PLACEMENT: {value}; expected lru or pinned-attention"),
            )
            .into()),
        },

        Err(std::env::VarError::NotPresent) => Ok(ToyPlacementPolicy::Lru),

        Err(error) => Err(Box::new(error)),
    }
}
