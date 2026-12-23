use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use crate::loader::gguf::{GgufValue, scan_gguf};
use crate::loader::model_file::{NormalizationMetadata, write_model_v5_quantized_with_metadata};
use crate::model::file_model::{
    ToyPlacementPolicy, load_gguf_language_model_direct as build_gguf_language_model_direct,
    load_toy_language_model_with_placement,
};
use crate::model::gguf_import::import_gguf_model;
use crate::model::language_model::TinyLanguageModel;

pub struct LoadedGgufModel {
    pub model: TinyLanguageModel,

    pub bos_token_id: usize,

    pub eos_token_id: usize,

    pub native_cache_path: PathBuf,
}

pub struct LoadedDirectGgufModel {
    pub model: TinyLanguageModel,

    pub bos_token_id: usize,

    pub eos_token_id: usize,
}

pub fn load_gguf_language_model(
    gguf_path: &Path,
    ram_budget_bytes: usize,
) -> io::Result<LoadedGgufModel> {
    let gguf_index = scan_gguf(gguf_path)?;

    let bos_token_id = metadata_token_id(&gguf_index.metadata, "tokenizer.ggml.bos_token_id")?;

    let eos_token_id = metadata_token_id(&gguf_index.metadata, "tokenizer.ggml.eos_token_id")?;

    let native_cache_path = native_cache_path(gguf_path)?;

    if !native_cache_path.exists() {
        build_native_cache(gguf_path, &native_cache_path)?;
    }

    let model = match load_toy_language_model_with_placement(
        &native_cache_path,
        ram_budget_bytes,
        ToyPlacementPolicy::Lru,
    ) {
        Ok(model) => model,

        Err(first_error) => {
            eprintln!("native cache load failed, rebuilding: {first_error}");

            if native_cache_path.exists() {
                fs::remove_file(&native_cache_path)?;
            }

            build_native_cache(gguf_path, &native_cache_path)?;

            load_toy_language_model_with_placement(
                &native_cache_path,
                ram_budget_bytes,
                ToyPlacementPolicy::Lru,
            )?
        }
    };

    Ok(LoadedGgufModel {
        model,
        bos_token_id,
        eos_token_id,
        native_cache_path,
    })
}

/*
Direct original-GGUF execution experiment.

Unlike load_gguf_language_model(), this path:

- does not create or read a .mge execution cache
- builds the runtime model directly from GGUF metadata
- keeps large matrix weights backed by the original GGUF file
- decodes F16/F32 tensors only when the runtime requests them
- uses the existing RamCache for decoded large tensors

This is intentionally a narrow experimental path for the currently
verified llama-family GGUF model, not a new universal model-loader API.
*/
pub fn load_gguf_language_model_direct(
    gguf_path: &Path,
    ram_budget_bytes: usize,
) -> io::Result<LoadedDirectGgufModel> {
    let gguf_index = scan_gguf(gguf_path)?;

    let bos_token_id = metadata_token_id(&gguf_index.metadata, "tokenizer.ggml.bos_token_id")?;

    let eos_token_id = metadata_token_id(&gguf_index.metadata, "tokenizer.ggml.eos_token_id")?;

    let model = build_gguf_language_model_direct(gguf_path, &gguf_index, ram_budget_bytes)?;

    Ok(LoadedDirectGgufModel {
        model,
        bos_token_id,
        eos_token_id,
    })
}

fn build_native_cache(gguf_path: &Path, native_path: &Path) -> io::Result<()> {
    println!();
    println!("importing GGUF");
    println!("==============");
    println!("source: {}", gguf_path.display());

    let imported = import_gguf_model(gguf_path)?;

    println!("vocab size      : {}", imported.metadata.vocab_size);

    println!("hidden size     : {}", imported.metadata.hidden_size);

    println!("layers          : {}", imported.metadata.layer_count);

    println!(
        "attention heads : {}",
        imported.attention_metadata.num_attention_heads
    );

    println!(
        "kv heads        : {}",
        imported.attention_metadata.num_key_value_heads
    );

    println!("ffn size        : {}", imported.feed_forward_size);

    println!("context length  : {}", imported.context_length);

    println!("rope theta      : {}", imported.metadata.rope_theta);

    println!("rms epsilon     : {}", imported.rms_norm_epsilon);

    println!("bos token       : {}", imported.bos_token_id);

    println!("eos token       : {}", imported.eos_token_id);

    println!("runtime tensors : {}", imported.tensors.len());

    if let Some(parent) = native_path.parent() {
        fs::create_dir_all(parent)?;
    }

    println!();
    println!("building native execution cache");
    println!("===============================");
    println!("cache: {}", native_path.display());

    /*
    First real-model correctness run deliberately
    keeps imported tensors as F32.

    No additional Q8 quantization yet.

    We first need to prove that real SmolLM2
    weights produce a valid forward pass.
    */
    write_model_v5_quantized_with_metadata(
        native_path,
        imported.metadata,
        imported.attention_metadata,
        NormalizationMetadata {
            rms_norm_epsilon: imported.rms_norm_epsilon,
        },
        &imported.tensors,
        &[],
    )?;

    let cache_bytes = fs::metadata(native_path)?.len();

    println!("native cache bytes: {cache_bytes}");

    Ok(())
}

fn native_cache_path(gguf_path: &Path) -> io::Result<PathBuf> {
    let metadata = fs::metadata(gguf_path)?;

    let modified = metadata
        .modified()?
        .duration_since(UNIX_EPOCH)
        .map_err(|error| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("model modification time is before Unix epoch: {error}"),
            )
        })?;

    let file_stem = gguf_path
        .file_stem()
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("GGUF path has no file stem: {}", gguf_path.display()),
            )
        })?
        .to_string_lossy();

    let cache_name = format!("{file_stem}-{}-{}.mge", metadata.len(), modified.as_nanos(),);

    let parent = gguf_path.parent().unwrap_or_else(|| Path::new("."));

    Ok(parent.join(".magic-engine-cache").join(cache_name))
}

fn metadata_token_id(
    metadata: &std::collections::HashMap<String, GgufValue>,
    key: &str,
) -> io::Result<usize> {
    let value = metadata.get(key).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("required GGUF metadata missing: {key}"),
        )
    })?;

    match value {
        GgufValue::Uint8(value) => Ok(usize::from(*value)),

        GgufValue::Uint16(value) => Ok(usize::from(*value)),

        GgufValue::Uint32(value) => {
            usize::try_from(*value).map_err(|_| invalid_token_id(key, value))
        }

        GgufValue::Uint64(value) => {
            usize::try_from(*value).map_err(|_| invalid_token_id(key, value))
        }

        GgufValue::Int8(value) if *value >= 0 => Ok(*value as usize),

        GgufValue::Int16(value) if *value >= 0 => Ok(*value as usize),

        GgufValue::Int32(value) if *value >= 0 => {
            usize::try_from(*value).map_err(|_| invalid_token_id(key, value))
        }

        GgufValue::Int64(value) if *value >= 0 => {
            usize::try_from(*value).map_err(|_| invalid_token_id(key, value))
        }

        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("GGUF metadata {key} is not a valid token id: {other:?}"),
        )),
    }
}

fn invalid_token_id(key: &str, value: impl std::fmt::Display) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("GGUF token id {key} does not fit usize: {value}"),
    )
}
