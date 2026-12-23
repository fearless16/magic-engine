#![allow(dead_code)]

mod cpu_execution;
mod cpu_executor;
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
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use cpu_executor::CpuExecutor;
use inference::generation::generate_greedy;
use model::file_model::{
    DEFAULT_TOY_RAM_CACHE_BYTES, ToyPlacementPolicy, build_toy_placement_plan,
    load_toy_language_model_with_placement, load_toy_language_model_with_plan,
};
use model::gguf_runtime::{load_gguf_language_model, load_gguf_language_model_direct};
use model::toy_model::write_toy_model;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GgufExecutionMode {
    NativeCache,
    Direct,
}

impl GgufExecutionMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::NativeCache => "native",
            Self::Direct => "direct",
        }
    }
}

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

fn main() -> Result<(), Box<dyn Error + Send + Sync>> {
    println!("magic-engine");
    println!("============");
    println!();

    let executor = CpuExecutor::detect()?;

    println!("cpu execution");
    println!("=============");
    println!("logical threads : {}", executor.logical_threads());
    println!("reserved threads: {}", executor.reserved_threads());
    println!("engine workers  : {}", executor.worker_threads());
    println!();

    let model_path = model_path();

    executor.install(|| {
        if is_gguf(&model_path) {
            run_gguf_model(&model_path)
        } else {
            run_native_model(&model_path)
        }
    })
}

fn run_gguf_model(model_path: &Path) -> Result<(), Box<dyn Error + Send + Sync>> {
    if !model_path.exists() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("GGUF model not found: {}", model_path.display()),
        )
        .into());
    }

    let ram_cache_bytes = ram_cache_budget()?;
    let execution = gguf_execution_mode()?;
    let max_new_tokens = real_model_new_tokens()?;

    println!("model format: GGUF");
    println!("source model: {}", model_path.display());
    println!("GGUF execution: {}", execution.as_str());
    println!("ram cache budget: {ram_cache_bytes} bytes");
    println!();

    /*
    Keep the original GGUF index regardless of execution mode.

    Both baseline and direct execution are mapped against the same
    source-file tensor layout for the trusted byte reports.
    */
    let gguf_index = loader::gguf::scan_gguf(model_path)?;

    storage::io_trace::init();
    storage::cache_trace::init();

    let (model, start_token, eos_token, native_cache_path) = match execution {
        GgufExecutionMode::NativeCache => {
            let loaded = load_gguf_language_model(model_path, ram_cache_bytes)?;

            (
                loaded.model,
                loaded.bos_token_id,
                loaded.eos_token_id,
                Some(loaded.native_cache_path),
            )
        }

        GgufExecutionMode::Direct => {
            let loaded = load_gguf_language_model_direct(model_path, ram_cache_bytes)?;

            (loaded.model, loaded.bos_token_id, loaded.eos_token_id, None)
        }
    };

    let placement_disk_reads = storage::io_trace::read_count();
    let placement_disk_bytes = storage::io_trace::total_bytes();

    println!();
    println!("real GGUF model loaded");

    match native_cache_path.as_deref() {
        Some(path) => {
            println!("runtime source: native .mge execution cache");
            println!("native cache: {}", path.display());
        }
        None => {
            println!("runtime source: original GGUF");
            println!("native cache: NONE");
        }
    }

    println!("placement disk reads: {placement_disk_reads}");
    println!("placement disk bytes: {placement_disk_bytes}");
    println!();

    if cpu_bench_mode()? {
        println!("cpu benchmark warm-up");
        println!("=====================");
        println!("running one untimed forward step");
        println!("warm-up I/O is excluded from measured inference counters");
        println!();

        let mut warmup_cache = model.new_cache();
        let _ = model.forward_step(start_token, &mut warmup_cache);
    }

    trace::init();
    trace::byte_trace::init();
    storage::io_trace::init();
    storage::cache_trace::init();

    let mut cache = model.new_cache();

    println!("start token: {start_token} (BOS)");
    println!("eos token  : {eos_token}");
    println!("max new tokens: {max_new_tokens}");
    println!();

    let inference_started = Instant::now();
    let tokens = generate_greedy(&model, start_token, max_new_tokens, &mut cache);
    let inference_elapsed = inference_started.elapsed();

    let inference_disk_reads = storage::io_trace::read_count();
    let inference_disk_bytes = storage::io_trace::total_bytes();

    let total_disk_reads = placement_disk_reads
        .checked_add(inference_disk_reads)
        .ok_or_else(|| io::Error::other("total disk read count overflow"))?;

    let total_disk_bytes = placement_disk_bytes
        .checked_add(inference_disk_bytes)
        .ok_or_else(|| io::Error::other("total disk byte count overflow"))?;

    println!();
    println!("REAL MODEL FORWARD COMPLETE");
    println!("===========================");
    println!();

    println!("GGUF execution: {}", execution.as_str());
    println!("generated tokens: {tokens:?}");
    print_inference_timing(tokens.len().saturating_sub(1), inference_elapsed);

    if let Some(next_token) = tokens.get(1) {
        println!("first predicted token: {next_token}");

        if *next_token == eos_token {
            println!("first predicted token is EOS");
        }
    }

    println!("layer 0 cache entries: {}", cache.layer_len(0));
    println!("tensor accesses: {}", trace::access_count());
    println!("total bytes touched: {}", trace::total_bytes());

    println!("inference disk reads: {inference_disk_reads}");
    println!("inference disk bytes: {inference_disk_bytes}");
    println!("placement disk reads: {placement_disk_reads}");
    println!("placement disk bytes: {placement_disk_bytes}");
    println!("total disk reads: {total_disk_reads}");
    println!("total disk bytes: {total_disk_bytes}");

    println!("cache hits: {}", storage::cache_trace::hit_count());
    println!("cache misses: {}", storage::cache_trace::miss_count());
    println!("cache inserts: {}", storage::cache_trace::insert_count());
    println!(
        "cache evictions: {}",
        storage::cache_trace::eviction_count()
    );
    println!("cache bypasses: {}", storage::cache_trace::bypass_count());

    println!();
    println!("runtime metadata");
    println!("================");

    if let Some(path) = native_cache_path.as_deref() {
        let model_file_index = loader::model_file::scan_model_with_metadata(path)?;

        if let Some(metadata) = model_file_index.metadata {
            println!("vocab size : {}", metadata.vocab_size);
            println!("hidden size: {}", metadata.hidden_size);
            println!("layers     : {}", metadata.layer_count);
            println!("rope theta : {}", metadata.rope_theta);
        }

        if let Some(attention) = model_file_index.attention_metadata {
            println!("q heads    : {}", attention.num_attention_heads);
            println!("kv heads   : {}", attention.num_key_value_heads);
        }

        if let Some(normalization) = model_file_index.normalization_metadata {
            println!("rms epsilon: {}", normalization.rms_norm_epsilon);
        }

        println!("runtime tensor count: {}", model_file_index.entries.len());
    } else {
        println!(
            "architecture: {}",
            gguf_index.architecture().unwrap_or("<unknown>")
        );
        println!("source tensor count: {}", gguf_index.tensor_count());
    }

    println!();
    println!("disk io summary");
    println!("===============");
    storage::io_trace::print_summary();

    println!();
    println!("ram cache summary");
    println!("=================");
    storage::cache_trace::print_summary();

    println!();
    println!("trusted original-GGUF byte trace");
    println!("================================");

    trace::file_byte_trace::print_required_gguf_model_bytes(&gguf_index)?;
    trace::file_byte_trace::print_gguf_reuse_report(&gguf_index)?;

    Ok(())
}

fn run_native_model(model_path: &Path) -> Result<(), Box<dyn Error + Send + Sync>> {
    if !model_path.exists() {
        write_toy_model(model_path)?;

        println!("created toy model: {}", model_path.display());
    }

    loader::inspect(model_path)?;

    let model_file_index = loader::model_file::scan_model_with_metadata(model_path)?;

    let ram_cache_bytes = ram_cache_budget()?;

    let placement = placement_mode()?;

    println!("ram cache budget: {ram_cache_bytes} bytes");

    println!("placement policy: {}", placement.as_str());

    let start_token = 0;
    let max_new_tokens = 4;

    /*
    Keep placement/preload I/O separate from
    inference I/O.

    Previously final inference counters were reset
    after model construction, which meant pinned
    preload traffic disappeared from placement
    comparisons.
    */
    let (model, placement_disk_reads, placement_disk_bytes) = match placement {
        PlacementMode::Lru => {
            storage::io_trace::init();

            let model = load_toy_language_model_with_placement(
                model_path,
                ram_cache_bytes,
                ToyPlacementPolicy::Lru,
            )?;

            let reads = storage::io_trace::read_count();

            let bytes = storage::io_trace::total_bytes();

            (model, reads, bytes)
        }

        PlacementMode::PinnedAttention => {
            storage::io_trace::init();

            let model = load_toy_language_model_with_placement(
                model_path,
                ram_cache_bytes,
                ToyPlacementPolicy::PinnedAttention,
            )?;

            let reads = storage::io_trace::read_count();

            let bytes = storage::io_trace::total_bytes();

            (model, reads, bytes)
        }

        PlacementMode::Auto => {
            println!();
            println!("calibration pass");
            println!("================");

            let calibration_model =
                load_toy_language_model_with_placement(model_path, 0, ToyPlacementPolicy::Lru)?;

            trace::init();
            trace::byte_trace::init();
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

            let plan = build_toy_placement_plan(model_path, &events, ram_cache_bytes)?;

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

            /*
            Calibration is not part of placement
            preload cost.

            Reset immediately before constructing
            the final planned model.
            */
            storage::io_trace::init();

            let model = load_toy_language_model_with_plan(model_path, &plan)?;

            let reads = storage::io_trace::read_count();

            let bytes = storage::io_trace::total_bytes();

            (model, reads, bytes)
        }
    };

    println!();
    println!("model loaded");

    println!("placement disk reads: {placement_disk_reads}");

    println!("placement disk bytes: {placement_disk_bytes}");

    println!();

    if cpu_bench_mode()? {
        println!("cpu benchmark warm-up");
        println!("=====================");
        println!("running one untimed forward step");
        println!("warm-up I/O is excluded from measured inference counters");
        println!();

        let mut warmup_cache = model.new_cache();
        let _ = model.forward_step(start_token, &mut warmup_cache);
    }

    /*
    Placement/model-construction traffic and benchmark warm-up traffic
    must not leak into inference-only counters.
    */
    trace::init();
    trace::byte_trace::init();
    storage::io_trace::init();
    storage::cache_trace::init();

    let mut cache = model.new_cache();

    println!("start token: {start_token}");

    println!("max new tokens: {max_new_tokens}");

    println!();

    let inference_started = Instant::now();
    let tokens = generate_greedy(&model, start_token, max_new_tokens, &mut cache);
    let inference_elapsed = inference_started.elapsed();

    let inference_disk_reads = storage::io_trace::read_count();

    let inference_disk_bytes = storage::io_trace::total_bytes();

    let total_disk_reads = placement_disk_reads + inference_disk_reads;

    let total_disk_bytes = placement_disk_bytes + inference_disk_bytes;

    println!();

    println!("generated tokens: {tokens:?}");
    print_inference_timing(tokens.len().saturating_sub(1), inference_elapsed);

    println!("layer 0 cache entries: {}", cache.layer_len(0));

    println!("tensor accesses: {}", trace::access_count());

    println!("total bytes touched: {}", trace::total_bytes());

    println!("disk reads: {inference_disk_reads}");

    println!("disk bytes read: {inference_disk_bytes}");

    println!("placement disk reads: {placement_disk_reads}");

    println!("placement disk bytes: {placement_disk_bytes}");

    println!("total disk reads: {total_disk_reads}");

    println!("total disk bytes: {total_disk_bytes}");

    println!("cache hits: {}", storage::cache_trace::hit_count());

    println!("cache misses: {}", storage::cache_trace::miss_count());

    println!("cache inserts: {}", storage::cache_trace::insert_count());

    println!(
        "cache evictions: {}",
        storage::cache_trace::eviction_count()
    );

    println!("cache bypasses: {}", storage::cache_trace::bypass_count());

    trace::file_byte_trace::print_required_model_bytes(&model_file_index.entries)?;

    trace::file_byte_trace::print_tensor_pattern_matrix();

    trace::predictability::print_report(&model_file_index.entries)?;

    trace::requirements::print_report(&model_file_index.entries)?;

    trace::print_summary();

    storage::io_trace::print_summary();

    storage::cache_trace::print_summary();

    Ok(())
}

fn cpu_bench_mode() -> Result<bool, Box<dyn Error + Send + Sync>> {
    match std::env::var("MAGIC_CPU_BENCH") {
        Ok(value) => match value.as_str() {
            "0" => Ok(false),
            "1" => Ok(true),

            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid MAGIC_CPU_BENCH: {value}; expected 0 or 1"),
            )
            .into()),
        },

        Err(std::env::VarError::NotPresent) => Ok(false),

        Err(error) => Err(Box::new(error)),
    }
}

fn print_inference_timing(generated_tokens: usize, elapsed: Duration) {
    let seconds = elapsed.as_secs_f64();
    let milliseconds = seconds * 1_000.0;

    println!("inference elapsed ms: {milliseconds:.3}");

    if generated_tokens == 0 || seconds == 0.0 {
        println!("tokens/sec: n/a");
        return;
    }

    let tokens_per_second = generated_tokens as f64 / seconds;

    println!("tokens/sec: {tokens_per_second:.3}");
}

fn model_path() -> PathBuf {
    /*
    CLI argument wins.

    This is the missing piece that caused:

        cargo run ... model.gguf

    to silently continue using toy.mge.
    */
    if let Some(path) = std::env::args_os().nth(1) {
        return PathBuf::from(path);
    }

    match std::env::var_os("MAGIC_MODEL_PATH") {
        Some(path) => PathBuf::from(path),

        None => PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join("toy.mge"),
    }
}

fn is_gguf(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
}

fn gguf_execution_mode() -> Result<GgufExecutionMode, Box<dyn Error + Send + Sync>> {
    match std::env::var("MAGIC_GGUF_EXECUTION") {
        Ok(value) => match value.as_str() {
            "native" => Ok(GgufExecutionMode::NativeCache),
            "direct" => Ok(GgufExecutionMode::Direct),

            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid MAGIC_GGUF_EXECUTION: {value}; expected native or direct"),
            )
            .into()),
        },

        Err(std::env::VarError::NotPresent) => Ok(GgufExecutionMode::NativeCache),

        Err(error) => Err(Box::new(error)),
    }
}

fn real_model_new_tokens() -> Result<usize, Box<dyn Error + Send + Sync>> {
    match std::env::var("MAGIC_MAX_NEW_TOKENS") {
        Ok(value) => {
            let value = value.parse::<usize>()?;

            if value == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "MAGIC_MAX_NEW_TOKENS must be greater than zero",
                )
                .into());
            }

            Ok(value)
        }

        Err(std::env::VarError::NotPresent) => Ok(1),

        Err(error) => Err(Box::new(error)),
    }
}

fn ram_cache_budget() -> Result<usize, Box<dyn Error + Send + Sync>> {
    match std::env::var("MAGIC_RAM_CACHE_BYTES") {
        Ok(value) => Ok(value.parse::<usize>()?),

        Err(std::env::VarError::NotPresent) => Ok(DEFAULT_TOY_RAM_CACHE_BYTES),

        Err(error) => Err(Box::new(error)),
    }
}

fn placement_mode() -> Result<PlacementMode, Box<dyn Error + Send + Sync>> {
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
