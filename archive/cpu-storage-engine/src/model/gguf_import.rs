use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

use crate::loader::model_file::{AttentionMetadata, ModelMetadata, NamedTensor};
use crate::tensor::Tensor;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";

const GGUF_TYPE_UINT8: u32 = 0;
const GGUF_TYPE_INT8: u32 = 1;
const GGUF_TYPE_UINT16: u32 = 2;
const GGUF_TYPE_INT16: u32 = 3;
const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_UINT64: u32 = 10;
const GGUF_TYPE_INT64: u32 = 11;
const GGUF_TYPE_FLOAT64: u32 = 12;

const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_F16: u32 = 1;

const DEFAULT_ALIGNMENT: u64 = 32;

#[derive(Debug, Clone)]
pub struct ImportedGgufModel {
    pub metadata: ModelMetadata,
    pub attention_metadata: AttentionMetadata,

    pub rms_norm_epsilon: f32,

    pub context_length: usize,

    pub feed_forward_size: usize,

    pub bos_token_id: usize,

    pub eos_token_id: usize,

    pub tensors: Vec<NamedTensor>,
}

#[derive(Debug, Clone)]
struct GgufTensorDescriptor {
    name: String,

    dimensions: Vec<usize>,

    ggml_type: u32,

    relative_offset: u64,

    element_count: usize,

    byte_len: u64,
}

#[derive(Debug, Clone)]
enum MetadataScalar {
    Unsigned(u64),

    Signed(i64),

    Float(f64),

    Bool(bool),

    String(String),
}

pub fn import_gguf_model(path: &Path) -> io::Result<ImportedGgufModel> {
    let mut file = File::open(path)?;

    let file_len = file.metadata()?.len();

    let mut magic = [0_u8; 4];

    file.read_exact(&mut magic)?;

    if &magic != GGUF_MAGIC {
        return Err(invalid_data(
            format!("not a GGUF file: {}", path.display(),),
        ));
    }

    let version = read_u32(&mut file)?;

    if !matches!(version, 2 | 3) {
        return Err(invalid_data(format!("unsupported GGUF version: {version}")));
    }

    let tensor_count = read_u64(&mut file)?;

    let metadata_count = read_u64(&mut file)?;

    let metadata = read_metadata_map(&mut file, metadata_count)?;

    validate_architecture(&metadata)?;

    let alignment = optional_unsigned(&metadata, "general.alignment")?.unwrap_or(DEFAULT_ALIGNMENT);

    if alignment == 0 {
        return Err(invalid_data("GGUF alignment cannot be zero"));
    }

    let model_metadata = build_model_metadata(&metadata)?;

    let attention_metadata = build_attention_metadata(&metadata)?;

    let rms_norm_epsilon = required_f32(&metadata, "llama.attention.layer_norm_rms_epsilon")?;

    if !rms_norm_epsilon.is_finite() || rms_norm_epsilon <= 0.0 {
        return Err(invalid_data(format!(
            "invalid RMSNorm epsilon: {rms_norm_epsilon}"
        )));
    }

    let context_length = required_usize(&metadata, "llama.context_length")?;

    let feed_forward_size = required_usize(&metadata, "llama.feed_forward_length")?;

    let bos_token_id = required_usize(&metadata, "tokenizer.ggml.bos_token_id")?;

    let eos_token_id = required_usize(&metadata, "tokenizer.ggml.eos_token_id")?;

    validate_head_dimension(&metadata, model_metadata, attention_metadata)?;

    let descriptors = read_tensor_descriptors(&mut file, tensor_count)?;

    let descriptor_end = file.stream_position()?;

    let tensor_data_base = align_offset(descriptor_end, alignment)?;

    validate_tensor_bounds(&descriptors, tensor_data_base, file_len)?;

    let mut tensors = load_runtime_tensors(&mut file, &descriptors, tensor_data_base)?;

    add_tied_lm_head_if_needed(&mut tensors)?;

    validate_runtime_contract(
        &tensors,
        model_metadata,
        attention_metadata,
        feed_forward_size,
    )?;

    Ok(ImportedGgufModel {
        metadata: model_metadata,

        attention_metadata,

        rms_norm_epsilon,

        context_length,

        feed_forward_size,

        bos_token_id,

        eos_token_id,

        tensors,
    })
}

fn validate_architecture(metadata: &HashMap<String, MetadataScalar>) -> io::Result<()> {
    let architecture = required_string(metadata, "general.architecture")?;

    if architecture != "llama" {
        return Err(invalid_data(format!(
            "unsupported GGUF architecture: {architecture}; first runtime bridge supports llama"
        )));
    }

    Ok(())
}

fn build_model_metadata(metadata: &HashMap<String, MetadataScalar>) -> io::Result<ModelMetadata> {
    Ok(ModelMetadata {
        vocab_size: required_usize(metadata, "llama.vocab_size")?,

        hidden_size: required_usize(metadata, "llama.embedding_length")?,

        layer_count: required_usize(metadata, "llama.block_count")?,

        rope_theta: required_f32(metadata, "llama.rope.freq_base")?,
    })
}

fn build_attention_metadata(
    metadata: &HashMap<String, MetadataScalar>,
) -> io::Result<AttentionMetadata> {
    Ok(AttentionMetadata {
        num_attention_heads: required_usize(metadata, "llama.attention.head_count")?,

        num_key_value_heads: required_usize(metadata, "llama.attention.head_count_kv")?,
    })
}

fn validate_head_dimension(
    metadata: &HashMap<String, MetadataScalar>,
    model: ModelMetadata,
    attention: AttentionMetadata,
) -> io::Result<()> {
    if attention.num_attention_heads == 0 {
        return Err(invalid_data("attention head count cannot be zero"));
    }

    if attention.num_key_value_heads == 0 {
        return Err(invalid_data("key/value head count cannot be zero"));
    }

    if !model
        .hidden_size
        .is_multiple_of(attention.num_attention_heads)
    {
        return Err(invalid_data(format!(
            "hidden size {} is not divisible by attention head count {}",
            model.hidden_size, attention.num_attention_heads,
        )));
    }

    if !attention
        .num_attention_heads
        .is_multiple_of(attention.num_key_value_heads)
    {
        return Err(invalid_data(format!(
            "attention head count {} is not divisible by KV head count {}",
            attention.num_attention_heads, attention.num_key_value_heads,
        )));
    }

    let head_dim = model.hidden_size / attention.num_attention_heads;

    let rope_dimension = required_usize(metadata, "llama.rope.dimension_count")?;

    if rope_dimension != head_dim {
        return Err(invalid_data(format!(
            "RoPE dimension mismatch: metadata={rope_dimension}, calculated head_dim={head_dim}"
        )));
    }

    if !head_dim.is_multiple_of(2) {
        return Err(invalid_data(format!(
            "RoPE head dimension must be even: {head_dim}"
        )));
    }

    Ok(())
}

fn read_metadata_map(
    file: &mut File,
    metadata_count: u64,
) -> io::Result<HashMap<String, MetadataScalar>> {
    let capacity = usize::try_from(metadata_count)
        .map_err(|_| invalid_data("GGUF metadata count does not fit usize"))?;

    let mut metadata = HashMap::with_capacity(capacity);

    for _ in 0..metadata_count {
        let key = read_string(file)?;

        let value_type = read_u32(file)?;

        let value = read_metadata_scalar(file, value_type)?;
        if let Some(value) = value
            && metadata.insert(key.clone(), value).is_some()
        {
            return Err(invalid_data(format!("duplicate GGUF metadata key: {key}")));
        }
    }

    Ok(metadata)
}

fn read_metadata_scalar(file: &mut File, value_type: u32) -> io::Result<Option<MetadataScalar>> {
    match value_type {
        GGUF_TYPE_UINT8 => Ok(Some(MetadataScalar::Unsigned(u64::from(read_u8(file)?)))),

        GGUF_TYPE_INT8 => Ok(Some(MetadataScalar::Signed(i64::from(read_i8(file)?)))),

        GGUF_TYPE_UINT16 => Ok(Some(MetadataScalar::Unsigned(u64::from(read_u16(file)?)))),

        GGUF_TYPE_INT16 => Ok(Some(MetadataScalar::Signed(i64::from(read_i16(file)?)))),

        GGUF_TYPE_UINT32 => Ok(Some(MetadataScalar::Unsigned(u64::from(read_u32(file)?)))),

        GGUF_TYPE_INT32 => Ok(Some(MetadataScalar::Signed(i64::from(read_i32(file)?)))),

        GGUF_TYPE_FLOAT32 => Ok(Some(MetadataScalar::Float(f64::from(read_f32(file)?)))),

        GGUF_TYPE_BOOL => {
            let value = read_u8(file)?;

            match value {
                0 => Ok(Some(MetadataScalar::Bool(false))),

                1 => Ok(Some(MetadataScalar::Bool(true))),

                _ => Err(invalid_data(format!("invalid GGUF bool value: {value}"))),
            }
        }

        GGUF_TYPE_STRING => Ok(Some(MetadataScalar::String(read_string(file)?))),

        GGUF_TYPE_ARRAY => {
            let element_type = read_u32(file)?;

            let count = read_u64(file)?;

            for _ in 0..count {
                skip_metadata_value(file, element_type)?;
            }

            Ok(None)
        }

        GGUF_TYPE_UINT64 => Ok(Some(MetadataScalar::Unsigned(read_u64(file)?))),

        GGUF_TYPE_INT64 => Ok(Some(MetadataScalar::Signed(read_i64(file)?))),

        GGUF_TYPE_FLOAT64 => Ok(Some(MetadataScalar::Float(read_f64(file)?))),

        other => Err(invalid_data(format!(
            "unsupported GGUF metadata type: {other}"
        ))),
    }
}

fn skip_metadata_value(file: &mut File, value_type: u32) -> io::Result<()> {
    match value_type {
        GGUF_TYPE_UINT8 | GGUF_TYPE_INT8 | GGUF_TYPE_BOOL => skip_bytes(file, 1),

        GGUF_TYPE_UINT16 | GGUF_TYPE_INT16 => skip_bytes(file, 2),

        GGUF_TYPE_UINT32 | GGUF_TYPE_INT32 | GGUF_TYPE_FLOAT32 => skip_bytes(file, 4),

        GGUF_TYPE_UINT64 | GGUF_TYPE_INT64 | GGUF_TYPE_FLOAT64 => skip_bytes(file, 8),

        GGUF_TYPE_STRING => {
            let length = read_u64(file)?;

            skip_bytes(file, length)
        }

        GGUF_TYPE_ARRAY => {
            let element_type = read_u32(file)?;

            let count = read_u64(file)?;

            for _ in 0..count {
                skip_metadata_value(file, element_type)?;
            }

            Ok(())
        }

        other => Err(invalid_data(format!(
            "unsupported GGUF metadata type while skipping: {other}"
        ))),
    }
}

fn read_tensor_descriptors(
    file: &mut File,
    tensor_count: u64,
) -> io::Result<Vec<GgufTensorDescriptor>> {
    let capacity = usize::try_from(tensor_count)
        .map_err(|_| invalid_data("GGUF tensor count does not fit usize"))?;

    let mut descriptors = Vec::with_capacity(capacity);

    let mut names = BTreeSet::<String>::new();

    for _ in 0..tensor_count {
        let name = read_string(file)?;

        if !names.insert(name.clone()) {
            return Err(invalid_data(format!("duplicate GGUF tensor: {name}")));
        }

        let dimension_count = read_u32(file)?;

        let dimension_count = usize::try_from(dimension_count)
            .map_err(|_| invalid_data("GGUF dimension count does not fit usize"))?;

        if dimension_count == 0 {
            return Err(invalid_data(format!(
                "GGUF tensor has zero dimensions: {name}"
            )));
        }

        let mut dimensions = Vec::with_capacity(dimension_count);

        for _ in 0..dimension_count {
            let dimension = read_u64(file)?;

            let dimension = usize::try_from(dimension).map_err(|_| {
                invalid_data(format!("tensor dimension does not fit usize: {name}"))
            })?;

            if dimension == 0 {
                return Err(invalid_data(format!(
                    "tensor has zero-sized dimension: {name}"
                )));
            }

            dimensions.push(dimension);
        }

        let ggml_type = read_u32(file)?;

        if !matches!(ggml_type, GGML_TYPE_F32 | GGML_TYPE_F16) {
            return Err(invalid_data(format!(
                "unsupported tensor type for first real-model bridge: {name} type={ggml_type}"
            )));
        }

        let relative_offset = read_u64(file)?;

        let element_count = checked_element_count(&dimensions, &name)?;

        let bytes_per_element = match ggml_type {
            GGML_TYPE_F32 => 4_u64,

            GGML_TYPE_F16 => 2_u64,

            _ => unreachable!("tensor type validated above"),
        };

        let byte_len = u64::try_from(element_count)
            .map_err(|_| invalid_data(format!("tensor element count does not fit u64: {name}")))?
            .checked_mul(bytes_per_element)
            .ok_or_else(|| invalid_data(format!("tensor byte length overflow: {name}")))?;

        descriptors.push(GgufTensorDescriptor {
            name,
            dimensions,
            ggml_type,
            relative_offset,
            element_count,
            byte_len,
        });
    }

    Ok(descriptors)
}

fn validate_tensor_bounds(
    descriptors: &[GgufTensorDescriptor],
    tensor_data_base: u64,
    file_len: u64,
) -> io::Result<()> {
    for descriptor in descriptors {
        let start = tensor_data_base
            .checked_add(descriptor.relative_offset)
            .ok_or_else(|| {
                invalid_data(format!("tensor file offset overflow: {}", descriptor.name))
            })?;

        let end = start.checked_add(descriptor.byte_len).ok_or_else(|| {
            invalid_data(format!("tensor file end overflow: {}", descriptor.name))
        })?;

        if end > file_len {
            return Err(invalid_data(format!(
                "tensor extends past GGUF file: {} end={} file={file_len}",
                descriptor.name, end,
            )));
        }
    }

    Ok(())
}

fn load_runtime_tensors(
    file: &mut File,
    descriptors: &[GgufTensorDescriptor],
    tensor_data_base: u64,
) -> io::Result<Vec<NamedTensor>> {
    let mut tensors = Vec::new();

    let mut runtime_names = BTreeSet::<String>::new();

    for descriptor in descriptors {
        let Some(runtime_name) = canonical_tensor_name(&descriptor.name) else {
            continue;
        };

        if !runtime_names.insert(runtime_name.clone()) {
            return Err(invalid_data(format!(
                "multiple GGUF tensors map to runtime tensor: {runtime_name}"
            )));
        }

        let absolute_offset = tensor_data_base
            .checked_add(descriptor.relative_offset)
            .ok_or_else(|| invalid_data(format!("tensor offset overflow: {}", descriptor.name)))?;

        file.seek(SeekFrom::Start(absolute_offset))?;

        let data = read_tensor_data(file, descriptor)?;

        let runtime_shape = runtime_shape(descriptor)?;

        tensors.push(NamedTensor {
            name: runtime_name,

            tensor: Tensor::new(&runtime_shape, data),
        });
    }

    Ok(tensors)
}

fn runtime_shape(descriptor: &GgufTensorDescriptor) -> io::Result<Vec<usize>> {
    match descriptor.dimensions.as_slice() {
        [length] => Ok(vec![*length]),

        [inner, outer] => {
            /*
            GGML stores ne[0] as the contiguous
            dimension.

            A linear matrix described as:

                [input, output]

            therefore has output rows, each with
            input contiguous values.

            magic-engine Tensor expects:

                [output, input]

            Data itself stays in the same order.
            Only the logical shape reverses.
            */
            Ok(vec![*outer, *inner])
        }

        dimensions => Err(invalid_data(format!(
            "runtime bridge currently supports only 1D/2D tensors: {} dims={dimensions:?}",
            descriptor.name,
        ))),
    }
}

fn read_tensor_data(file: &mut File, descriptor: &GgufTensorDescriptor) -> io::Result<Vec<f32>> {
    match descriptor.ggml_type {
        GGML_TYPE_F32 => read_f32_tensor_data(file, descriptor),

        GGML_TYPE_F16 => read_f16_tensor_data(file, descriptor),

        _ => unreachable!("tensor type validated during scan"),
    }
}

fn read_f32_tensor_data(
    file: &mut File,
    descriptor: &GgufTensorDescriptor,
) -> io::Result<Vec<f32>> {
    let byte_len = descriptor
        .element_count
        .checked_mul(4)
        .ok_or_else(|| invalid_data(format!("F32 buffer length overflow: {}", descriptor.name)))?;

    let mut bytes = vec![0_u8; byte_len];

    file.read_exact(&mut bytes)?;

    let mut data = Vec::with_capacity(descriptor.element_count);

    for chunk in bytes.chunks_exact(4) {
        data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }

    Ok(data)
}

fn read_f16_tensor_data(
    file: &mut File,
    descriptor: &GgufTensorDescriptor,
) -> io::Result<Vec<f32>> {
    let byte_len = descriptor
        .element_count
        .checked_mul(2)
        .ok_or_else(|| invalid_data(format!("F16 buffer length overflow: {}", descriptor.name)))?;

    let mut bytes = vec![0_u8; byte_len];

    file.read_exact(&mut bytes)?;

    let mut data = Vec::with_capacity(descriptor.element_count);

    for chunk in bytes.chunks_exact(2) {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);

        data.push(f16_to_f32(bits));
    }

    Ok(data)
}

fn canonical_tensor_name(gguf_name: &str) -> Option<String> {
    match gguf_name {
        "token_embd.weight" => {
            return Some("tok_embeddings.weight".to_string());
        }

        "output_norm.weight" => {
            return Some("model.norm.weight".to_string());
        }

        "output.weight" => {
            return Some("lm_head.weight".to_string());
        }

        _ => {}
    }

    let rest = gguf_name.strip_prefix("blk.")?;

    let (layer, suffix) = rest.split_once('.')?;

    let layer = layer.parse::<usize>().ok()?;

    let runtime_suffix = match suffix {
        "attn_norm.weight" => "attn.norm.weight",

        "attn_q.weight" => "attn.q_proj.weight",

        "attn_k.weight" => "attn.k_proj.weight",

        "attn_v.weight" => "attn.v_proj.weight",

        "attn_output.weight" => "attn.o_proj.weight",

        "ffn_norm.weight" => "ffn.norm.weight",

        "ffn_gate.weight" => "ffn.gate.weight",

        "ffn_up.weight" => "ffn.up.weight",

        "ffn_down.weight" => "ffn.down.weight",

        _ => return None,
    };

    Some(format!("layers.{layer}.{runtime_suffix}"))
}

fn add_tied_lm_head_if_needed(tensors: &mut Vec<NamedTensor>) -> io::Result<()> {
    if tensors.iter().any(|tensor| tensor.name == "lm_head.weight") {
        return Ok(());
    }

    let embedding = tensors
        .iter()
        .find(|tensor| tensor.name == "tok_embeddings.weight")
        .ok_or_else(|| {
            invalid_data("GGUF has no output.weight and no token_embd.weight for tied LM head")
        })?
        .tensor
        .clone();

    tensors.push(NamedTensor {
        name: "lm_head.weight".to_string(),

        tensor: embedding,
    });

    Ok(())
}

fn validate_runtime_contract(
    tensors: &[NamedTensor],
    model: ModelMetadata,
    attention: AttentionMetadata,
    feed_forward_size: usize,
) -> io::Result<()> {
    let mut by_name = HashMap::<&str, &Tensor>::with_capacity(tensors.len());

    for tensor in tensors {
        if by_name
            .insert(tensor.name.as_str(), &tensor.tensor)
            .is_some()
        {
            return Err(invalid_data(format!(
                "duplicate runtime tensor: {}",
                tensor.name
            )));
        }
    }

    require_shape(
        &by_name,
        "tok_embeddings.weight",
        &[model.vocab_size, model.hidden_size],
    )?;

    require_shape(
        &by_name,
        "lm_head.weight",
        &[model.vocab_size, model.hidden_size],
    )?;

    require_shape(&by_name, "model.norm.weight", &[model.hidden_size])?;

    let head_dim = model.hidden_size / attention.num_attention_heads;

    let kv_width = attention
        .num_key_value_heads
        .checked_mul(head_dim)
        .ok_or_else(|| invalid_data("KV width overflow"))?;

    for layer in 0..model.layer_count {
        require_shape(
            &by_name,
            &format!("layers.{layer}.attn.norm.weight"),
            &[model.hidden_size],
        )?;

        require_shape(
            &by_name,
            &format!("layers.{layer}.attn.q_proj.weight"),
            &[model.hidden_size, model.hidden_size],
        )?;

        require_shape(
            &by_name,
            &format!("layers.{layer}.attn.k_proj.weight"),
            &[kv_width, model.hidden_size],
        )?;

        require_shape(
            &by_name,
            &format!("layers.{layer}.attn.v_proj.weight"),
            &[kv_width, model.hidden_size],
        )?;

        require_shape(
            &by_name,
            &format!("layers.{layer}.attn.o_proj.weight"),
            &[model.hidden_size, model.hidden_size],
        )?;

        require_shape(
            &by_name,
            &format!("layers.{layer}.ffn.norm.weight"),
            &[model.hidden_size],
        )?;

        require_shape(
            &by_name,
            &format!("layers.{layer}.ffn.gate.weight"),
            &[feed_forward_size, model.hidden_size],
        )?;

        require_shape(
            &by_name,
            &format!("layers.{layer}.ffn.up.weight"),
            &[feed_forward_size, model.hidden_size],
        )?;

        require_shape(
            &by_name,
            &format!("layers.{layer}.ffn.down.weight"),
            &[model.hidden_size, feed_forward_size],
        )?;
    }

    Ok(())
}

fn require_shape(
    tensors: &HashMap<&str, &Tensor>,
    name: &str,
    expected: &[usize],
) -> io::Result<()> {
    let tensor = tensors
        .get(name)
        .ok_or_else(|| invalid_data(format!("required runtime tensor missing: {name}")))?;

    if tensor.shape != expected {
        return Err(invalid_data(format!(
            "runtime tensor shape mismatch for {name}: expected={expected:?}, actual={:?}",
            tensor.shape,
        )));
    }

    Ok(())
}

fn required_string<'a>(
    metadata: &'a HashMap<String, MetadataScalar>,
    key: &str,
) -> io::Result<&'a str> {
    match metadata.get(key) {
        Some(MetadataScalar::String(value)) => Ok(value),

        Some(value) => Err(invalid_data(format!(
            "GGUF metadata {key} has wrong type: {value:?}"
        ))),

        None => Err(invalid_data(format!(
            "required GGUF metadata missing: {key}"
        ))),
    }
}

fn required_usize(metadata: &HashMap<String, MetadataScalar>, key: &str) -> io::Result<usize> {
    let value = required_unsigned(metadata, key)?;

    usize::try_from(value)
        .map_err(|_| invalid_data(format!("GGUF metadata {key} does not fit usize: {value}")))
}

fn required_unsigned(metadata: &HashMap<String, MetadataScalar>, key: &str) -> io::Result<u64> {
    optional_unsigned(metadata, key)?
        .ok_or_else(|| invalid_data(format!("required GGUF metadata missing: {key}")))
}

fn optional_unsigned(
    metadata: &HashMap<String, MetadataScalar>,
    key: &str,
) -> io::Result<Option<u64>> {
    match metadata.get(key) {
        Some(MetadataScalar::Unsigned(value)) => Ok(Some(*value)),

        Some(MetadataScalar::Signed(value)) if *value >= 0 => {
            Ok(Some(u64::try_from(*value).map_err(|_| {
                invalid_data(format!("GGUF metadata {key} cannot convert to u64"))
            })?))
        }

        Some(value) => Err(invalid_data(format!(
            "GGUF metadata {key} is not a non-negative integer: {value:?}"
        ))),

        None => Ok(None),
    }
}

fn required_f32(metadata: &HashMap<String, MetadataScalar>, key: &str) -> io::Result<f32> {
    let value = match metadata.get(key) {
        Some(MetadataScalar::Float(value)) => *value,

        Some(MetadataScalar::Unsigned(value)) => *value as f64,

        Some(MetadataScalar::Signed(value)) => *value as f64,

        Some(value) => {
            return Err(invalid_data(format!(
                "GGUF metadata {key} is not numeric: {value:?}"
            )));
        }

        None => {
            return Err(invalid_data(format!(
                "required GGUF metadata missing: {key}"
            )));
        }
    };

    if !value.is_finite() || value > f64::from(f32::MAX) || value < f64::from(f32::MIN) {
        return Err(invalid_data(format!(
            "GGUF metadata {key} does not fit finite f32: {value}"
        )));
    }

    Ok(value as f32)
}

fn checked_element_count(dimensions: &[usize], name: &str) -> io::Result<usize> {
    dimensions.iter().try_fold(1_usize, |count, dimension| {
        count
            .checked_mul(*dimension)
            .ok_or_else(|| invalid_data(format!("tensor element count overflow: {name}")))
    })
}

fn align_offset(offset: u64, alignment: u64) -> io::Result<u64> {
    if alignment == 0 {
        return Err(invalid_data("alignment cannot be zero"));
    }

    let remainder = offset % alignment;

    if remainder == 0 {
        return Ok(offset);
    }

    offset
        .checked_add(alignment - remainder)
        .ok_or_else(|| invalid_data("GGUF aligned offset overflow"))
}

fn skip_bytes(file: &mut File, bytes: u64) -> io::Result<()> {
    let bytes =
        i64::try_from(bytes).map_err(|_| invalid_data("GGUF skip length does not fit i64"))?;

    file.seek(SeekFrom::Current(bytes))?;

    Ok(())
}

fn read_string(reader: &mut impl Read) -> io::Result<String> {
    let length = read_u64(reader)?;

    let length = usize::try_from(length)
        .map_err(|_| invalid_data("GGUF string length does not fit usize"))?;

    let mut bytes = vec![0_u8; length];

    reader.read_exact(&mut bytes)?;

    String::from_utf8(bytes)
        .map_err(|error| invalid_data(format!("invalid GGUF UTF-8 string: {error}")))
}

fn read_u8(reader: &mut impl Read) -> io::Result<u8> {
    let mut bytes = [0_u8; 1];

    reader.read_exact(&mut bytes)?;

    Ok(bytes[0])
}

fn read_i8(reader: &mut impl Read) -> io::Result<i8> {
    let mut bytes = [0_u8; 1];

    reader.read_exact(&mut bytes)?;

    Ok(i8::from_le_bytes(bytes))
}

fn read_u16(reader: &mut impl Read) -> io::Result<u16> {
    let mut bytes = [0_u8; 2];

    reader.read_exact(&mut bytes)?;

    Ok(u16::from_le_bytes(bytes))
}

fn read_i16(reader: &mut impl Read) -> io::Result<i16> {
    let mut bytes = [0_u8; 2];

    reader.read_exact(&mut bytes)?;

    Ok(i16::from_le_bytes(bytes))
}

fn read_u32(reader: &mut impl Read) -> io::Result<u32> {
    let mut bytes = [0_u8; 4];

    reader.read_exact(&mut bytes)?;

    Ok(u32::from_le_bytes(bytes))
}

fn read_i32(reader: &mut impl Read) -> io::Result<i32> {
    let mut bytes = [0_u8; 4];

    reader.read_exact(&mut bytes)?;

    Ok(i32::from_le_bytes(bytes))
}

fn read_f32(reader: &mut impl Read) -> io::Result<f32> {
    let mut bytes = [0_u8; 4];

    reader.read_exact(&mut bytes)?;

    Ok(f32::from_le_bytes(bytes))
}

fn read_u64(reader: &mut impl Read) -> io::Result<u64> {
    let mut bytes = [0_u8; 8];

    reader.read_exact(&mut bytes)?;

    Ok(u64::from_le_bytes(bytes))
}

fn read_i64(reader: &mut impl Read) -> io::Result<i64> {
    let mut bytes = [0_u8; 8];

    reader.read_exact(&mut bytes)?;

    Ok(i64::from_le_bytes(bytes))
}

fn read_f64(reader: &mut impl Read) -> io::Result<f64> {
    let mut bytes = [0_u8; 8];

    reader.read_exact(&mut bytes)?;

    Ok(f64::from_le_bytes(bytes))
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = (u32::from(bits & 0x8000)) << 16;

    let exponent = u32::from((bits >> 10) & 0x1f);

    let fraction = u32::from(bits & 0x03ff);

    let value = match exponent {
        0 => {
            if fraction == 0 {
                sign
            } else {
                let mut mantissa = fraction;

                let mut shift = 0_u32;

                while (mantissa & 0x0400) == 0 {
                    mantissa <<= 1;

                    shift += 1;
                }

                mantissa &= 0x03ff;

                let exponent_f32 = 113_u32 - shift;

                sign | (exponent_f32 << 23) | (mantissa << 13)
            }
        }

        0x1f => sign | 0x7f80_0000 | (fraction << 13),

        _ => {
            let exponent_f32 = exponent + 112;

            sign | (exponent_f32 << 23) | (fraction << 13)
        }
    };

    f32::from_bits(value)
}

fn invalid_data(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ggml_matrix_shape_reverses_for_runtime() {
        let descriptor = GgufTensorDescriptor {
            name: "blk.0.attn_k.weight".to_string(),

            dimensions: vec![576, 192],

            ggml_type: GGML_TYPE_F16,

            relative_offset: 0,

            element_count: 576 * 192,

            byte_len: (576 * 192 * 2) as u64,
        };

        assert_eq!(
            runtime_shape(&descriptor).expect("shape conversion failed",),
            vec![192, 576,],
        );
    }

    #[test]
    fn gguf_block_names_map_to_runtime_names() {
        assert_eq!(
            canonical_tensor_name("blk.7.attn_q.weight",),
            Some("layers.7.attn.q_proj.weight".to_string(),),
        );

        assert_eq!(
            canonical_tensor_name("blk.7.ffn_down.weight",),
            Some("layers.7.ffn.down.weight".to_string(),),
        );
    }

    #[test]
    fn global_tensor_names_map_to_runtime_names() {
        assert_eq!(
            canonical_tensor_name("token_embd.weight",),
            Some("tok_embeddings.weight".to_string(),),
        );

        assert_eq!(
            canonical_tensor_name("output_norm.weight",),
            Some("model.norm.weight".to_string(),),
        );
    }

    #[test]
    fn f16_conversion_handles_basic_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0,);

        assert_eq!(f16_to_f32(0x3c00), 1.0,);

        assert_eq!(f16_to_f32(0xc000), -2.0,);
    }

    #[test]
    fn f16_conversion_handles_infinity() {
        assert!(f16_to_f32(0x7c00).is_infinite());

        assert!(f16_to_f32(0xfc00).is_infinite());
    }

    #[test]
    fn unknown_tensor_is_not_silently_mapped() {
        assert_eq!(
            canonical_tensor_name("blk.0.some_future_tensor.weight",),
            None,
        );
    }
}
