use std::collections::BTreeMap;
use std::env;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::PathBuf;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";

const TYPE_UINT8: u32 = 0;
const TYPE_INT8: u32 = 1;
const TYPE_UINT16: u32 = 2;
const TYPE_INT16: u32 = 3;
const TYPE_UINT32: u32 = 4;
const TYPE_INT32: u32 = 5;
const TYPE_FLOAT32: u32 = 6;
const TYPE_BOOL: u32 = 7;
const TYPE_STRING: u32 = 8;
const TYPE_ARRAY: u32 = 9;
const TYPE_UINT64: u32 = 10;
const TYPE_INT64: u32 = 11;
const TYPE_FLOAT64: u32 = 12;

#[derive(Debug)]
struct TensorInfo {
    name: String,
    dimensions: Vec<u64>,
    ggml_type: u32,
    relative_offset: u64,
}

fn main() -> io::Result<()> {
    let path = model_path()?;

    println!("GGUF probe");
    println!("==========");
    println!("file: {}", path.display());
    println!();

    let mut file = File::open(&path)?;

    let mut magic = [0_u8; 4];
    file.read_exact(&mut magic)?;

    if &magic != GGUF_MAGIC {
        return Err(invalid_data(format!("not a GGUF file: magic={magic:?}")));
    }

    let version = read_u32(&mut file)?;

    if !matches!(version, 2 | 3) {
        return Err(invalid_data(format!("unsupported GGUF version: {version}")));
    }

    let tensor_count = read_u64(&mut file)?;
    let metadata_count = read_u64(&mut file)?;

    println!("version        : {version}");
    println!("tensor count   : {tensor_count}");
    println!("metadata count : {metadata_count}");
    println!();

    println!("metadata");
    println!("========");

    let mut alignment = 32_u64;

    for _ in 0..metadata_count {
        let key = read_string(&mut file)?;

        let value_type = read_u32(&mut file)?;

        let summary = read_metadata_summary(&mut file, value_type)?;

        if key == "general.alignment"
            && let Ok(parsed) = summary.parse::<u64>()
        {
            alignment = parsed;
        }

        println!("{key} = {summary}");
    }

    if alignment == 0 {
        return Err(invalid_data("general.alignment must be greater than zero"));
    }

    println!();
    println!("tensor descriptors");
    println!("==================");

    let mut tensors = Vec::with_capacity(
        usize::try_from(tensor_count)
            .map_err(|_| invalid_data("tensor count does not fit usize"))?,
    );

    for _ in 0..tensor_count {
        let name = read_string(&mut file)?;

        let dimension_count = read_u32(&mut file)?;

        let mut dimensions = Vec::with_capacity(
            usize::try_from(dimension_count)
                .map_err(|_| invalid_data("dimension count does not fit usize"))?,
        );

        for _ in 0..dimension_count {
            dimensions.push(read_u64(&mut file)?);
        }

        let ggml_type = read_u32(&mut file)?;

        let relative_offset = read_u64(&mut file)?;

        tensors.push(TensorInfo {
            name,
            dimensions,
            ggml_type,
            relative_offset,
        });
    }

    let descriptor_end = file.stream_position()?;

    let tensor_data_base = align_offset(descriptor_end, alignment)?;

    println!("alignment        : {alignment}");
    println!("descriptor end   : {descriptor_end}");
    println!("tensor data base : {tensor_data_base}");
    println!();

    let mut type_counts = BTreeMap::<u32, usize>::new();

    let mut highest_block = None::<usize>;

    for tensor in &tensors {
        *type_counts.entry(tensor.ggml_type).or_default() += 1;

        if let Some(block) = block_index(&tensor.name) {
            highest_block = Some(highest_block.map_or(block, |current| current.max(block)));
        }
    }

    println!("tensor types");
    println!("============");

    for (ggml_type, count) in &type_counts {
        println!("{:<12} count={count}", ggml_type_name(*ggml_type),);
    }

    println!();

    match highest_block {
        Some(block) => {
            println!("highest blk index: {block}");
            println!("observed layers  : {}", block + 1);
        }

        None => {
            println!("highest blk index: n/a");
            println!("observed layers  : n/a");
        }
    }

    println!();
    println!("global tensors");
    println!("==============");

    for tensor in tensors
        .iter()
        .filter(|tensor| block_index(&tensor.name).is_none())
    {
        print_tensor(tensor, tensor_data_base)?;
    }

    println!();
    println!("block 0 tensors");
    println!("===============");

    for tensor in tensors
        .iter()
        .filter(|tensor| block_index(&tensor.name) == Some(0))
    {
        print_tensor(tensor, tensor_data_base)?;
    }

    if let Some(last_block) = highest_block
        && last_block != 0
    {
        println!();
        println!("block {last_block} tensors");
        println!(
            "{}",
            "=".repeat(format!("block {last_block} tensors").len()),
        );

        for tensor in tensors
            .iter()
            .filter(|tensor| block_index(&tensor.name) == Some(last_block))
        {
            print_tensor(tensor, tensor_data_base)?;
        }
    }

    println!();
    println!("probe complete");

    Ok(())
}

fn model_path() -> io::Result<PathBuf> {
    match env::args_os().nth(1) {
        Some(path) => Ok(PathBuf::from(path)),

        None => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "usage: cargo run --release --bin gguf_probe -- <model.gguf>",
        )),
    }
}

fn read_metadata_summary(file: &mut File, value_type: u32) -> io::Result<String> {
    match value_type {
        TYPE_UINT8 => Ok(read_u8(file)?.to_string()),

        TYPE_INT8 => Ok(read_i8(file)?.to_string()),

        TYPE_UINT16 => Ok(read_u16(file)?.to_string()),

        TYPE_INT16 => Ok(read_i16(file)?.to_string()),

        TYPE_UINT32 => Ok(read_u32(file)?.to_string()),

        TYPE_INT32 => Ok(read_i32(file)?.to_string()),

        TYPE_FLOAT32 => Ok(read_f32(file)?.to_string()),

        TYPE_BOOL => match read_u8(file)? {
            0 => Ok("false".to_string()),
            1 => Ok("true".to_string()),

            value => Err(invalid_data(format!("invalid GGUF bool value: {value}"))),
        },

        TYPE_STRING => {
            let value = read_string(file)?;

            Ok(short_string(&value))
        }

        TYPE_ARRAY => {
            let element_type = read_u32(file)?;
            let count = read_u64(file)?;

            for _ in 0..count {
                skip_metadata_value(file, element_type)?;
            }

            Ok(format!("[{}; {count}]", metadata_type_name(element_type),))
        }

        TYPE_UINT64 => Ok(read_u64(file)?.to_string()),

        TYPE_INT64 => Ok(read_i64(file)?.to_string()),

        TYPE_FLOAT64 => Ok(read_f64(file)?.to_string()),

        other => Err(invalid_data(format!(
            "unsupported GGUF metadata value type: {other}"
        ))),
    }
}

fn skip_metadata_value(file: &mut File, value_type: u32) -> io::Result<()> {
    match value_type {
        TYPE_UINT8 | TYPE_INT8 | TYPE_BOOL => skip_bytes(file, 1),

        TYPE_UINT16 | TYPE_INT16 => skip_bytes(file, 2),

        TYPE_UINT32 | TYPE_INT32 | TYPE_FLOAT32 => skip_bytes(file, 4),

        TYPE_UINT64 | TYPE_INT64 | TYPE_FLOAT64 => skip_bytes(file, 8),

        TYPE_STRING => {
            let length = read_u64(file)?;

            skip_bytes(file, length)
        }

        TYPE_ARRAY => {
            let element_type = read_u32(file)?;
            let count = read_u64(file)?;

            for _ in 0..count {
                skip_metadata_value(file, element_type)?;
            }

            Ok(())
        }

        other => Err(invalid_data(format!(
            "unsupported GGUF metadata value type while skipping: {other}"
        ))),
    }
}

fn print_tensor(tensor: &TensorInfo, tensor_data_base: u64) -> io::Result<()> {
    let absolute_offset = tensor_data_base
        .checked_add(tensor.relative_offset)
        .ok_or_else(|| invalid_data(format!("tensor absolute offset overflow: {}", tensor.name)))?;

    println!(
        "{:<40} dims={:?} type={:<10} rel={} abs={}",
        tensor.name,
        tensor.dimensions,
        ggml_type_name(tensor.ggml_type),
        tensor.relative_offset,
        absolute_offset,
    );

    Ok(())
}

fn block_index(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;

    let index = rest.split('.').next()?;

    index.parse::<usize>().ok()
}

fn ggml_type_name(value: u32) -> &'static str {
    match value {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        24 => "I8",
        25 => "I16",
        26 => "I32",
        27 => "I64",
        28 => "F64",
        29 => "IQ1_M",
        30 => "BF16",
        39 => "MXFP4",
        _ => "UNKNOWN",
    }
}

fn metadata_type_name(value: u32) -> &'static str {
    match value {
        TYPE_UINT8 => "u8",
        TYPE_INT8 => "i8",
        TYPE_UINT16 => "u16",
        TYPE_INT16 => "i16",
        TYPE_UINT32 => "u32",
        TYPE_INT32 => "i32",
        TYPE_FLOAT32 => "f32",
        TYPE_BOOL => "bool",
        TYPE_STRING => "string",
        TYPE_ARRAY => "array",
        TYPE_UINT64 => "u64",
        TYPE_INT64 => "i64",
        TYPE_FLOAT64 => "f64",
        _ => "unknown",
    }
}

fn short_string(value: &str) -> String {
    const LIMIT: usize = 120;

    let mut chars = value.chars();

    let shortened = chars.by_ref().take(LIMIT).collect::<String>();

    if chars.next().is_some() {
        format!("{shortened}...")
    } else {
        shortened
    }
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
        .ok_or_else(|| invalid_data("aligned offset overflow"))
}

fn skip_bytes(file: &mut File, bytes: u64) -> io::Result<()> {
    let offset =
        i64::try_from(bytes).map_err(|_| invalid_data("skip distance does not fit i64"))?;

    file.seek(SeekFrom::Current(offset))?;

    Ok(())
}

fn read_string(reader: &mut impl Read) -> io::Result<String> {
    let length = read_u64(reader)?;

    let length = usize::try_from(length)
        .map_err(|_| invalid_data("GGUF string length does not fit usize"))?;

    let mut bytes = vec![0_u8; length];

    reader.read_exact(&mut bytes)?;

    String::from_utf8(bytes)
        .map_err(|error| invalid_data(format!("invalid UTF-8 GGUF string: {error}")))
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

fn invalid_data(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}
