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
    DEFAULT_TOY_RAM_CACHE_BYTES, ToyPlacementPolicy, build_toy_placement_plan,
    load_toy_language_model_with_placement, load_toy_language_model_with_plan,
};
use model::toy_model::write_toy_model;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlacementMode {
    Lru,
    PinnedAttention,
    Auto,
}

impl PlacementMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Lru => "lru",

            Self::PinnedAttention => "pinned-attention",

            Self::Auto => "auto",
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    println!("magic-engine");
    println!("============");
    println!();

    let model_path = model_path();

    if !model_path.exists() {
        write_toy_model(&model_path)?;

        println!("created toy model: {}", model_path.display());
    }

    loader::inspect(&model_path)?;

    let ram_cache_bytes = ram_cache_budget()?;

    let placement = placement_mode()?;

    println!("ram cache budget: {ram_cache_bytes} bytes");

    println!("placement policy: {}", placement.as_str());

    let start_token = 0;
    let max_new_tokens = 4;

    let model = match placement {
        PlacementMode::Lru => load_toy_language_model_with_placement(
            &model_path,
            ram_cache_bytes,
            ToyPlacementPolicy::Lru,
        )?,

        PlacementMode::PinnedAttention => load_toy_language_model_with_placement(
            &model_path,
            ram_cache_bytes,
            ToyPlacementPolicy::PinnedAttention,
        )?,

        PlacementMode::Auto => {
            println!();
            println!("calibration pass");
            println!("================");

            /*
            Calibration intentionally uses
            no RAM weight cache.

            That makes every disk-backed
            weight access visible in the
            calibration event stream.
            */
            let calibration_model =
                load_toy_language_model_with_placement(&model_path, 0, ToyPlacementPolicy::Lru)?;

            trace::init();
            storage::io_trace::init();
            storage::cache_trace::init();

            let mut calibration_cache = calibration_model.new_cache();

            let calibration_tokens = generate_greedy(
                &calibration_model,
                start_token,
                max_new_tokens,
                &mut calibration_cache,
            );

            let calibration_reads = storage::io_trace::read_count();

            let calibration_bytes = storage::io_trace::total_bytes();

            let events = trace::events();

            println!();

            println!("calibration tokens: {calibration_tokens:?}");

            println!("calibration disk reads: {calibration_reads}");

            println!("calibration disk bytes read: {calibration_bytes}");

            let plan = build_toy_placement_plan(&model_path, &events, ram_cache_bytes)?;

            println!();
            println!("automatic placement plan");
            println!("========================");

            match plan.observed_lru_bytes() {
                Some(bytes) => {
                    println!("observed lru bytes required: {bytes}");
                }

                None => {
                    println!("observed lru bytes required: n/a");
                }
            }

            println!("placement budget: {} bytes", plan.budget_bytes());

            println!("placement used: {} bytes", plan.used_bytes());

            println!("placement remaining: {} bytes", plan.remaining_bytes());

            println!("placement pinned tensors: {}", plan.len());

            println!("baseline total disk bytes: {}", plan.baseline_total_bytes());

            println!(
                "predicted preload disk bytes: {}",
                plan.predicted_preload_bytes()
            );

            println!(
                "predicted inference disk bytes: {}",
                plan.predicted_inference_bytes()
            );

            println!(
                "predicted total disk bytes: {}",
                plan.predicted_total_bytes()
            );

            println!(
                "predicted total disk reads: {}",
                plan.predicted_total_reads()
            );

            println!(
                "predicted saved disk bytes: {}",
                plan.predicted_saved_bytes()
            );

            for name in plan.pinned_names() {
                println!("pin: {name}");
            }

            load_toy_language_model_with_plan(&model_path, &plan)?
        }
    };

    println!();
    println!("model loaded");
    println!();

    /*
    Calibration and model-loading I/O must
    not leak into final inference metrics.
    */
    trace::init();
    storage::io_trace::init();
    storage::cache_trace::init();

    let mut cache = model.new_cache();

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

fn model_path() -> PathBuf {
    match std::env::var_os("MAGIC_MODEL_PATH") {
        Some(path) => PathBuf::from(path),

        None => PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join("toy.mge"),
    }
}

fn ram_cache_budget() -> Result<usize, Box<dyn Error>> {
    match std::env::var("MAGIC_RAM_CACHE_BYTES") {
        Ok(value) => Ok(value.parse::<usize>()?),

        Err(std::env::VarError::NotPresent) => Ok(DEFAULT_TOY_RAM_CACHE_BYTES),

        Err(error) => Err(Box::new(error)),
    }
}

fn placement_mode() -> Result<PlacementMode, Box<dyn Error>> {
    match std::env::var("MAGIC_PLACEMENT") {
        Ok(value) => match value.as_str() {
            "lru" => Ok(PlacementMode::Lru),

            "pinned-attention" => Ok(PlacementMode::PinnedAttention),

            "auto" => Ok(PlacementMode::Auto),

            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "invalid MAGIC_PLACEMENT: {value}; expected lru, pinned-attention, or auto"
                ),
            )
            .into()),
        },

        Err(std::env::VarError::NotPresent) => Ok(PlacementMode::Lru),

        Err(error) => Err(Box::new(error)),
    }
}
