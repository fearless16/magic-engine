use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::Path;

use crate::tensor::Tensor;

const GGUF_MAGIC: [u8; 4] = *b"GGUF";

const GGUF_VERSION_2: u32 = 2;
const GGUF_VERSION_3: u32 = 3;

const GGUF_DEFAULT_ALIGNMENT: u32 = 32;

const GGUF_MAX_TENSOR_DIMENSIONS: usize = 4;
const GGUF_MAX_KEY_BYTES: u64 = 65_535;
const GGUF_MAX_TENSOR_NAME_BYTES: u64 = 64;
const GGUF_MAX_ARRAY_DEPTH: usize = 16;

pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_F16: u32 = 1;
pub const GGML_TYPE_Q8_0: u32 = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufValueType {
    Uint8,
    Int8,
    Uint16,
    Int16,
    Uint32,
    Int32,
    Float32,
    Bool,
    String,
    Array,
    Uint64,
    Int64,
    Float64,
}

impl GgufValueType {
    fn from_code(code: u32) -> io::Result<Self> {
        match code {
            0 => Ok(Self::Uint8),
            1 => Ok(Self::Int8),
            2 => Ok(Self::Uint16),
            3 => Ok(Self::Int16),
            4 => Ok(Self::Uint32),
            5 => Ok(Self::Int32),
            6 => Ok(Self::Float32),
            7 => Ok(Self::Bool),
            8 => Ok(Self::String),
            9 => Ok(Self::Array),
            10 => Ok(Self::Uint64),
            11 => Ok(Self::Int64),
            12 => Ok(Self::Float64),

            _ => Err(invalid_data(format!(
                "unsupported GGUF metadata value type: {code}"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),

    Array {
        element_type: GgufValueType,
        values: Vec<GgufValue>,
    },

    Uint64(u64),
    Int64(i64),
    Float64(f64),
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Uint8(value) => Some(u64::from(*value)),
            Self::Uint16(value) => Some(u64::from(*value)),
            Self::Uint32(value) => Some(u64::from(*value)),
            Self::Uint64(value) => Some(*value),

            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::Float32(value) => Some(*value),
            Self::Float64(value) => Some(*value as f32),

            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value),

            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            Self::Array { values, .. } => Some(values),

            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorInfo {
    pub name: String,

    /*
    GGML dimension order.

    A matrix generally appears as:

        [input_width, output_width]

    magic-engine represents it as:

        [output_width, input_width]
    */
    pub dimensions: Vec<u64>,

    pub ggml_type: u32,

    /*
    Offset relative to the GGUF tensor-data blob.
    */
    pub relative_offset: u64,

    /*
    Absolute byte offset inside the file.
    */
    pub data_offset: u64,
}

impl GgufTensorInfo {
    pub fn element_count(&self) -> io::Result<u64> {
        self.dimensions.iter().try_fold(1_u64, |count, dimension| {
            count.checked_mul(*dimension).ok_or_else(|| {
                invalid_data(format!("GGUF tensor element count overflow: {}", self.name))
            })
        })
    }

    pub fn storage_byte_len(&self) -> io::Result<u64> {
        let element_count = self.element_count()?;

        match self.ggml_type {
            GGML_TYPE_F32 => element_count.checked_mul(4).ok_or_else(|| {
                invalid_data(format!("GGUF F32 tensor byte size overflow: {}", self.name))
            }),

            GGML_TYPE_F16 => element_count.checked_mul(2).ok_or_else(|| {
                invalid_data(format!("GGUF F16 tensor byte size overflow: {}", self.name))
            }),

            GGML_TYPE_Q8_0 => {
                const BLOCK_ELEMENTS: u64 = 32;
                const BLOCK_BYTES: u64 = 34;

                if !element_count.is_multiple_of(BLOCK_ELEMENTS) {
                    return Err(invalid_data(format!(
                        "GGUF Q8_0 tensor element count must be a multiple of {BLOCK_ELEMENTS}: {}",
                        self.name
                    )));
                }

                let block_count = element_count / BLOCK_ELEMENTS;

                block_count.checked_mul(BLOCK_BYTES).ok_or_else(|| {
                    invalid_data(format!(
                        "GGUF Q8_0 tensor byte size overflow: {}",
                        self.name
                    ))
                })
            }

            ggml_type => Err(unsupported(format!(
                "GGUF storage byte size is not implemented for tensor type {ggml_type}: {}",
                self.name
            ))),
        }
    }

    pub fn file_range(&self) -> io::Result<Range<u64>> {
        let storage_byte_len = self.storage_byte_len()?;

        let end = self
            .data_offset
            .checked_add(storage_byte_len)
            .ok_or_else(|| {
                invalid_data(format!("GGUF tensor file range overflow: {}", self.name))
            })?;

        Ok(self.data_offset..end)
    }

    pub fn engine_shape(&self) -> io::Result<Vec<usize>> {
        self.dimensions
            .iter()
            .rev()
            .map(|dimension| {
                usize::try_from(*dimension).map_err(|_| {
                    invalid_data(format!(
                        "GGUF tensor dimension does not fit usize: {}",
                        self.name
                    ))
                })
            })
            .collect()
    }
}

#[derive(Debug, Clone)]
pub struct GgufFileIndex {
    pub version: u32,
    pub alignment: u32,
    pub tensor_data_offset: u64,

    pub metadata: HashMap<String, GgufValue>,
    pub tensors: Vec<GgufTensorInfo>,
}

impl GgufFileIndex {
    pub fn metadata(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }

    pub fn tensor(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensors.iter().find(|tensor| tensor.name == name)
    }

    pub fn architecture(&self) -> Option<&str> {
        self.metadata("general.architecture")
            .and_then(GgufValue::as_str)
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn metadata_count(&self) -> usize {
        self.metadata.len()
    }
}

/// The start of a file, read in large pieces: a vocabulary has some 400,000
/// texts, and asking Windows for each took two seconds.
struct Head {
    file: BufReader<File>,
    at: u64,
}

impl Read for Head {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let n = self.file.read(out)?;

        self.at += n as u64;

        Ok(n)
    }
}

pub fn scan_gguf(path: &Path) -> io::Result<GgufFileIndex> {
    scan(File::open(path)?).map_err(|error| match error.kind() {
        io::ErrorKind::UnexpectedEof => invalid_data("the file ends too early"),

        _ => error,
    })
}

fn scan(file: File) -> io::Result<GgufFileIndex> {
    let file_len = file.metadata()?.len();

    let mut file = Head {
        file: BufReader::with_capacity(1 << 16, file),
        at: 0,
    };

    read_magic(&mut file)?;

    let version = read_version(&mut file)?;

    let tensor_count = usize::try_from(read_u64(&mut file)?)
        .map_err(|_| invalid_data("GGUF tensor count does not fit usize"))?;

    let metadata_count = usize::try_from(read_u64(&mut file)?)
        .map_err(|_| invalid_data("GGUF metadata count does not fit usize"))?;

    // memory for the lists is taken before they are read
    let most = tensor_count.max(metadata_count);

    if most as u64 > file_len {
        return Err(invalid_data(format!(
            "GGUF header counts {most} entries in a file of {file_len} bytes"
        )));
    }

    let metadata = read_metadata(&mut file, file_len, metadata_count)?;

    let alignment = read_alignment(&metadata)?;

    let mut tensors = read_tensor_infos(&mut file, file_len, tensor_count, alignment)?;

    let tensor_info_end = file.at;

    let tensor_data_offset = if tensors.is_empty() {
        tensor_info_end
    } else {
        align_offset(tensor_info_end, u64::from(alignment))?
    };

    if !tensors.is_empty() && tensor_data_offset >= file_len {
        return Err(invalid_data(
            "GGUF tensor data section begins outside the file",
        ));
    }

    for tensor in &mut tensors {
        tensor.data_offset = tensor_data_offset
            .checked_add(tensor.relative_offset)
            .ok_or_else(|| {
                invalid_data(format!("GGUF tensor data offset overflow: {}", tensor.name))
            })?;

        if tensor.data_offset >= file_len {
            return Err(invalid_data(format!(
                "GGUF tensor data offset is outside the file: {}",
                tensor.name
            )));
        }
    }

    Ok(GgufFileIndex {
        version,
        alignment,
        tensor_data_offset,
        metadata,
        tensors,
    })
}

pub fn read_tensor(path: &Path, info: &GgufTensorInfo) -> io::Result<Tensor> {
    match info.ggml_type {
        GGML_TYPE_F32 => read_f32_tensor(path, info),

        GGML_TYPE_F16 => read_f16_tensor(path, info),

        GGML_TYPE_Q8_0 => read_q8_0_tensor(path, info),

        ggml_type => Err(unsupported(format!(
            "unsupported GGUF tensor type {ggml_type}: {}",
            info.name
        ))),
    }
}

fn read_f32_tensor(path: &Path, info: &GgufTensorInfo) -> io::Result<Tensor> {
    let element_count = info.element_count()?;

    let byte_len = dense_tensor_byte_len(info, element_count, 4, "F32")?;

    let element_count = usize::try_from(element_count).map_err(|_| {
        invalid_data(format!(
            "GGUF F32 tensor element count does not fit usize: {}",
            info.name
        ))
    })?;

    let mut file = open_tensor_payload(path, info, byte_len)?;

    let mut data = Vec::new();

    data.try_reserve_exact(element_count)
        .map_err(|_| invalid_data(format!("failed to allocate GGUF F32 tensor: {}", info.name)))?;

    for _ in 0..element_count {
        data.push(read_f32(&mut file)?);
    }

    let shape = info.engine_shape()?;

    Ok(Tensor::new(&shape, data))
}

fn read_f16_tensor(path: &Path, info: &GgufTensorInfo) -> io::Result<Tensor> {
    let element_count = info.element_count()?;

    let byte_len = dense_tensor_byte_len(info, element_count, 2, "F16")?;

    let element_count = usize::try_from(element_count).map_err(|_| {
        invalid_data(format!(
            "GGUF F16 tensor element count does not fit usize: {}",
            info.name
        ))
    })?;

    let mut file = open_tensor_payload(path, info, byte_len)?;

    let mut data = Vec::new();

    data.try_reserve_exact(element_count)
        .map_err(|_| invalid_data(format!("failed to allocate GGUF F16 tensor: {}", info.name)))?;

    for _ in 0..element_count {
        let bits = read_u16(&mut file)?;

        data.push(f16_to_f32(bits));
    }

    let shape = info.engine_shape()?;

    Ok(Tensor::new(&shape, data))
}

fn read_q8_0_tensor(path: &Path, info: &GgufTensorInfo) -> io::Result<Tensor> {
    const Q8_0_BLOCK_SIZE: u64 = 32;
    const Q8_0_BLOCK_BYTES: u64 = 34;

    let element_count = info.element_count()?;

    if !element_count.is_multiple_of(Q8_0_BLOCK_SIZE) {
        return Err(invalid_data(format!(
            "GGUF Q8_0 tensor element count must be a multiple of {Q8_0_BLOCK_SIZE}: {}",
            info.name
        )));
    }

    let block_count = element_count / Q8_0_BLOCK_SIZE;

    let byte_len = block_count.checked_mul(Q8_0_BLOCK_BYTES).ok_or_else(|| {
        invalid_data(format!(
            "GGUF Q8_0 tensor byte size overflow: {}",
            info.name
        ))
    })?;

    let element_count = usize::try_from(element_count).map_err(|_| {
        invalid_data(format!(
            "GGUF Q8_0 tensor element count does not fit usize: {}",
            info.name
        ))
    })?;

    let block_count = usize::try_from(block_count).map_err(|_| {
        invalid_data(format!(
            "GGUF Q8_0 tensor block count does not fit usize: {}",
            info.name
        ))
    })?;

    let mut file = open_tensor_payload(path, info, byte_len)?;

    let mut data = Vec::new();

    data.try_reserve_exact(element_count).map_err(|_| {
        invalid_data(format!(
            "failed to allocate GGUF Q8_0 tensor: {}",
            info.name
        ))
    })?;

    let mut quantized = [0_u8; Q8_0_BLOCK_SIZE as usize];

    for _ in 0..block_count {
        let scale = f16_to_f32(read_u16(&mut file)?);

        file.read_exact(&mut quantized)?;

        for byte in quantized {
            let value = i8::from_le_bytes([byte]);
            data.push(scale * f32::from(value));
        }
    }

    let shape = info.engine_shape()?;

    Ok(Tensor::new(&shape, data))
}

fn dense_tensor_byte_len(
    info: &GgufTensorInfo,
    element_count: u64,
    bytes_per_element: u64,
    dtype: &str,
) -> io::Result<u64> {
    element_count.checked_mul(bytes_per_element).ok_or_else(|| {
        invalid_data(format!(
            "GGUF {dtype} tensor byte size overflow: {}",
            info.name
        ))
    })
}

fn open_tensor_payload(path: &Path, info: &GgufTensorInfo, byte_len: u64) -> io::Result<File> {
    let mut file = File::open(path)?;

    let file_len = file.metadata()?.len();

    let end = info
        .data_offset
        .checked_add(byte_len)
        .ok_or_else(|| invalid_data(format!("GGUF tensor end offset overflow: {}", info.name)))?;

    if end > file_len {
        return Err(invalid_data(format!(
            "GGUF tensor data is truncated: {}",
            info.name
        )));
    }

    file.seek(SeekFrom::Start(info.data_offset))?;

    Ok(file)
}

/*
IEEE-754 binary16 -> binary32.

binary16:

    sign      1 bit
    exponent  5 bits
    fraction 10 bits

binary32:

    sign      1 bit
    exponent  8 bits
    fraction 23 bits

Every finite F16 value is exactly representable in F32,
so this conversion does not require rounding.
*/
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;

    let exponent = u32::from((bits >> 10) & 0x001f);

    let fraction = u32::from(bits & 0x03ff);

    let f32_bits = match exponent {
        /*
        Zero or subnormal.
        */
        0 => {
            if fraction == 0 {
                sign
            } else {
                /*
                F16 subnormal:

                    value =
                        fraction
                        * 2^-24

                Since every F16 subnormal is exactly
                representable as F32, build the F32
                exponent/fraction directly.

                Normalize the 10-bit fraction until its
                leading one reaches bit 10.
                */
                let mut mantissa = fraction;

                let mut exponent_unbiased = -14_i32;

                while mantissa & 0x0400 == 0 {
                    mantissa <<= 1;

                    exponent_unbiased -= 1;
                }

                mantissa &= 0x03ff;

                let f32_exponent = u32::try_from(exponent_unbiased + 127)
                    .expect("normalized F16 exponent must fit F32");

                sign | (f32_exponent << 23) | (mantissa << 13)
            }
        }

        /*
        Infinity or NaN.
        */
        0x1f => {
            if fraction == 0 {
                sign | 0x7f80_0000
            } else {
                /*
                Preserve the available payload bits.

                Also force the quiet-NaN bit so simply
                loading a GGUF NaN cannot create a
                signaling NaN in our runtime.
                */
                sign | 0x7f80_0000 | (fraction << 13) | 0x0040_0000
            }
        }

        /*
        Normal number.

        F16 bias = 15
        F32 bias = 127

        therefore:

            f32 exponent =
                f16 exponent + 112
        */
        _ => {
            let f32_exponent = exponent + 112;

            sign | (f32_exponent << 23) | (fraction << 13)
        }
    };

    f32::from_bits(f32_bits)
}

fn read_magic(file: &mut Head) -> io::Result<()> {
    let mut magic = [0_u8; 4];

    file.read_exact(&mut magic)?;

    if magic != GGUF_MAGIC {
        return Err(invalid_data("invalid GGUF magic"));
    }

    Ok(())
}

fn read_version(file: &mut Head) -> io::Result<u32> {
    let mut bytes = [0_u8; 4];

    file.read_exact(&mut bytes)?;

    let little_endian = u32::from_le_bytes(bytes);

    if matches!(little_endian, GGUF_VERSION_2 | GGUF_VERSION_3) {
        return Ok(little_endian);
    }

    let big_endian = u32::from_be_bytes(bytes);

    if matches!(big_endian, GGUF_VERSION_2 | GGUF_VERSION_3) {
        return Err(unsupported("big-endian GGUF files are not supported yet"));
    }

    Err(invalid_data(format!(
        "unsupported GGUF version: {little_endian}"
    )))
}

fn read_metadata(
    file: &mut Head,
    file_len: u64,
    metadata_count: usize,
) -> io::Result<HashMap<String, GgufValue>> {
    let mut metadata = HashMap::new();

    metadata
        .try_reserve(metadata_count)
        .map_err(|_| invalid_data("failed to allocate GGUF metadata index"))?;

    for _ in 0..metadata_count {
        let key = read_string(file, file_len, Some(GGUF_MAX_KEY_BYTES))?;

        if key.is_empty() {
            return Err(invalid_data("GGUF metadata key must not be empty"));
        }

        if !key.is_ascii() {
            return Err(invalid_data(format!(
                "GGUF metadata key must be ASCII: {key}"
            )));
        }

        let value_type = GgufValueType::from_code(read_u32(file)?)?;

        let value = read_value(file, file_len, value_type, 0)?;

        if metadata.insert(key.clone(), value).is_some() {
            return Err(invalid_data(format!("duplicate GGUF metadata key: {key}")));
        }
    }

    Ok(metadata)
}

fn read_alignment(metadata: &HashMap<String, GgufValue>) -> io::Result<u32> {
    let alignment = match metadata.get("general.alignment") {
        None => GGUF_DEFAULT_ALIGNMENT,

        Some(GgufValue::Uint32(value)) => *value,

        Some(_) => {
            return Err(invalid_data("GGUF general.alignment must be UINT32"));
        }
    };

    if alignment == 0 || !alignment.is_multiple_of(8) {
        return Err(invalid_data(
            "GGUF alignment must be a non-zero multiple of 8",
        ));
    }

    Ok(alignment)
}

fn read_tensor_infos(
    file: &mut Head,
    file_len: u64,
    tensor_count: usize,
    alignment: u32,
) -> io::Result<Vec<GgufTensorInfo>> {
    let mut tensors = Vec::new();

    tensors
        .try_reserve_exact(tensor_count)
        .map_err(|_| invalid_data("failed to allocate GGUF tensor index"))?;

    let mut names = HashSet::new();

    names
        .try_reserve(tensor_count)
        .map_err(|_| invalid_data("failed to allocate GGUF tensor-name index"))?;

    for _ in 0..tensor_count {
        let name = read_string(file, file_len, Some(GGUF_MAX_TENSOR_NAME_BYTES))?;

        if name.is_empty() {
            return Err(invalid_data("GGUF tensor name must not be empty"));
        }

        if !names.insert(name.clone()) {
            return Err(invalid_data(format!("duplicate GGUF tensor name: {name}")));
        }

        let dimension_count = usize::try_from(read_u32(file)?)
            .map_err(|_| invalid_data("GGUF tensor dimension count does not fit usize"))?;

        if dimension_count == 0 || dimension_count > GGUF_MAX_TENSOR_DIMENSIONS {
            return Err(invalid_data(format!(
                "GGUF tensor {name} has invalid dimension count: {dimension_count}"
            )));
        }

        let mut dimensions = Vec::with_capacity(dimension_count);

        for _ in 0..dimension_count {
            let dimension = read_u64(file)?;

            if dimension == 0 {
                return Err(invalid_data(format!(
                    "GGUF tensor {name} has zero-sized dimension"
                )));
            }

            dimensions.push(dimension);
        }

        let ggml_type = read_u32(file)?;

        let relative_offset = read_u64(file)?;

        if !relative_offset.is_multiple_of(u64::from(alignment)) {
            return Err(invalid_data(format!(
                "GGUF tensor {name} offset {relative_offset} is not aligned to {alignment} bytes"
            )));
        }

        let tensor = GgufTensorInfo {
            name,
            dimensions,
            ggml_type,
            relative_offset,
            data_offset: 0,
        };

        tensor.element_count()?;

        tensors.push(tensor);
    }

    Ok(tensors)
}

fn read_value(
    file: &mut Head,
    file_len: u64,
    value_type: GgufValueType,
    depth: usize,
) -> io::Result<GgufValue> {
    if depth >= GGUF_MAX_ARRAY_DEPTH {
        return Err(invalid_data("GGUF metadata array nesting is too deep"));
    }

    match value_type {
        GgufValueType::Uint8 => Ok(GgufValue::Uint8(read_u8(file)?)),

        GgufValueType::Int8 => Ok(GgufValue::Int8(read_i8(file)?)),

        GgufValueType::Uint16 => Ok(GgufValue::Uint16(read_u16(file)?)),

        GgufValueType::Int16 => Ok(GgufValue::Int16(read_i16(file)?)),

        GgufValueType::Uint32 => Ok(GgufValue::Uint32(read_u32(file)?)),

        GgufValueType::Int32 => Ok(GgufValue::Int32(read_i32(file)?)),

        GgufValueType::Float32 => Ok(GgufValue::Float32(read_f32(file)?)),

        GgufValueType::Bool => {
            let value = read_u8(file)?;

            match value {
                0 => Ok(GgufValue::Bool(false)),
                1 => Ok(GgufValue::Bool(true)),

                _ => Err(invalid_data(format!("invalid GGUF boolean value: {value}"))),
            }
        }

        GgufValueType::String => Ok(GgufValue::String(read_string(file, file_len, None)?)),

        GgufValueType::Array => {
            let element_type = GgufValueType::from_code(read_u32(file)?)?;

            let element_count = read_u64(file)?;

            let position = file.at;

            let remaining = file_len
                .checked_sub(position)
                .ok_or_else(|| invalid_data("GGUF metadata reader passed end of file"))?;

            if element_count > remaining {
                return Err(invalid_data(
                    "GGUF metadata array length exceeds remaining file size",
                ));
            }

            let element_count = usize::try_from(element_count)
                .map_err(|_| invalid_data("GGUF metadata array length does not fit usize"))?;

            let mut values = Vec::new();

            values
                .try_reserve_exact(element_count)
                .map_err(|_| invalid_data("failed to allocate GGUF metadata array"))?;

            for _ in 0..element_count {
                values.push(read_value(file, file_len, element_type, depth + 1)?);
            }

            Ok(GgufValue::Array {
                element_type,
                values,
            })
        }

        GgufValueType::Uint64 => Ok(GgufValue::Uint64(read_u64(file)?)),

        GgufValueType::Int64 => Ok(GgufValue::Int64(read_i64(file)?)),

        GgufValueType::Float64 => Ok(GgufValue::Float64(read_f64(file)?)),
    }
}

fn read_string(file: &mut Head, file_len: u64, max_len: Option<u64>) -> io::Result<String> {
    let length = read_u64(file)?;

    if let Some(max_len) = max_len
        && length > max_len
    {
        return Err(invalid_data(format!(
            "GGUF string length {length} exceeds limit {max_len}"
        )));
    }

    let position = file.at;

    let end = position
        .checked_add(length)
        .ok_or_else(|| invalid_data("GGUF string offset overflow"))?;

    if end > file_len {
        return Err(invalid_data("truncated GGUF string"));
    }

    let length = usize::try_from(length)
        .map_err(|_| invalid_data("GGUF string length does not fit usize"))?;

    let mut bytes = Vec::new();

    bytes
        .try_reserve_exact(length)
        .map_err(|_| invalid_data("failed to allocate GGUF string"))?;

    bytes.resize(length, 0);

    file.read_exact(&mut bytes)?;

    String::from_utf8(bytes).map_err(|_| invalid_data("GGUF string is not valid UTF-8"))
}

fn align_offset(offset: u64, alignment: u64) -> io::Result<u64> {
    if alignment == 0 {
        return Err(invalid_data("GGUF alignment must not be zero"));
    }

    let remainder = offset % alignment;

    if remainder == 0 {
        return Ok(offset);
    }

    offset
        .checked_add(alignment - remainder)
        .ok_or_else(|| invalid_data("GGUF aligned offset overflow"))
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

fn read_f32(reader: &mut impl Read) -> io::Result<f32> {
    let mut bytes = [0_u8; 4];

    reader.read_exact(&mut bytes)?;

    Ok(f32::from_le_bytes(bytes))
}

fn read_f64(reader: &mut impl Read) -> io::Result<f64> {
    let mut bytes = [0_u8; 8];

    reader.read_exact(&mut bytes)?;

    Ok(f64::from_le_bytes(bytes))
}

fn invalid_data(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn unsupported(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::Unsupported, message.into())
}

/// The bytes of a file with these keys and these tensors: name, dimensions,
/// type and data.
#[cfg(test)]
pub fn sample(keys: &[(&str, GgufValue)], tensors: &[(&str, &[u64], u32, &[u8])]) -> Vec<u8> {
    fn text(b: &mut Vec<u8>, s: &str) {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s.as_bytes());
    }
    let mut b = b"GGUF\x03\0\0\0".to_vec();
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend((keys.len() as u64).to_le_bytes());
    for (key, value) in keys {
        text(&mut b, key);
        match value {
            GgufValue::String(s) => {
                b.extend(8_u32.to_le_bytes());
                text(&mut b, s);
            }
            GgufValue::Uint32(v) => b.extend([4_u32.to_le_bytes(), v.to_le_bytes()].concat()),
            _ => unimplemented!("no test needs it"),
        }
    }
    let mut data = Vec::new();
    for (name, dimensions, ggml_type, bytes) in tensors {
        text(&mut b, name);
        b.extend((dimensions.len() as u32).to_le_bytes());
        dimensions.iter().for_each(|d| b.extend(d.to_le_bytes()));
        b.extend(ggml_type.to_le_bytes());
        b.extend((data.len() as u64).to_le_bytes());
        data.extend_from_slice(bytes);
        data.resize(data.len().next_multiple_of(32), 0);
    }
    b.resize(b.len().next_multiple_of(32), 0);
    b.extend(data);
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::fs;
    use std::io::Write;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static FILE_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_path() -> PathBuf {
        let id = FILE_ID.fetch_add(1, Ordering::Relaxed);

        std::env::temp_dir().join(format!(
            "magic-engine-gguf-{}-{id}.gguf",
            std::process::id(),
        ))
    }

    fn push_u16(bytes: &mut Vec<u8>, value: u16) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn push_u32(bytes: &mut Vec<u8>, value: u32) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn push_u64(bytes: &mut Vec<u8>, value: u64) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn push_f32(bytes: &mut Vec<u8>, value: f32) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn push_string(bytes: &mut Vec<u8>, value: &str) {
        push_u64(bytes, value.len() as u64);

        bytes.extend_from_slice(value.as_bytes());
    }

    fn push_metadata_string(bytes: &mut Vec<u8>, key: &str, value: &str) {
        push_string(bytes, key);

        push_u32(bytes, 8);

        push_string(bytes, value);
    }

    fn push_metadata_u32(bytes: &mut Vec<u8>, key: &str, value: u32) {
        push_string(bytes, key);

        push_u32(bytes, 4);

        push_u32(bytes, value);
    }

    fn write_bytes(path: &Path, bytes: &[u8]) {
        let mut file = File::create(path).expect("failed to create test GGUF");

        file.write_all(bytes).expect("failed to write test GGUF");
    }

    fn push_single_tensor_header(bytes: &mut Vec<u8>, ggml_type: u32, dimensions: &[u64]) {
        bytes.extend_from_slice(b"GGUF");

        push_u32(bytes, 3);

        push_u64(bytes, 1);
        push_u64(bytes, 0);

        push_string(bytes, "test.weight");

        push_u32(bytes, dimensions.len() as u32);

        for dimension in dimensions {
            push_u64(bytes, *dimension);
        }

        push_u32(bytes, ggml_type);

        push_u64(bytes, 0);

        while !bytes.len().is_multiple_of(32) {
            bytes.push(0);
        }
    }

    fn f32_gguf() -> Vec<u8> {
        let mut bytes = Vec::new();

        bytes.extend_from_slice(b"GGUF");

        push_u32(&mut bytes, 3);

        push_u64(&mut bytes, 1);
        push_u64(&mut bytes, 2);

        push_metadata_string(&mut bytes, "general.architecture", "llama");

        push_metadata_u32(&mut bytes, "general.alignment", 32);

        push_string(&mut bytes, "test.weight");

        push_u32(&mut bytes, 2);

        push_u64(&mut bytes, 2);
        push_u64(&mut bytes, 3);

        push_u32(&mut bytes, GGML_TYPE_F32);

        push_u64(&mut bytes, 0);

        while !bytes.len().is_multiple_of(32) {
            bytes.push(0);
        }

        for value in [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0] {
            push_f32(&mut bytes, value);
        }

        bytes
    }

    fn f16_gguf() -> Vec<u8> {
        let mut bytes = Vec::new();

        push_single_tensor_header(&mut bytes, GGML_TYPE_F16, &[2, 3]);

        /*
        Six F16 values:

            1.0
            -2.0
            0.5
            65504.0
            smallest normal
            smallest subnormal
        */
        for bits in [0x3c00_u16, 0xc000, 0x3800, 0x7bff, 0x0400, 0x0001] {
            push_u16(&mut bytes, bits);
        }

        bytes
    }

    #[test]
    fn scans_f32_gguf() {
        let path = temp_path();

        write_bytes(&path, &f32_gguf());

        let index = scan_gguf(&path).expect("failed to scan GGUF");

        fs::remove_file(&path).expect("failed to remove GGUF");

        assert_eq!(index.version, 3,);

        assert_eq!(index.alignment, 32,);

        assert_eq!(index.tensor_count(), 1,);

        assert_eq!(index.metadata_count(), 2,);

        assert_eq!(index.architecture(), Some("llama"),);

        let tensor = index.tensor("test.weight").expect("missing tensor");

        assert_eq!(tensor.dimensions, vec![2, 3],);

        assert_eq!(tensor.ggml_type, GGML_TYPE_F32,);

        assert_eq!(tensor.relative_offset, 0,);

        assert_eq!(
            tensor
                .storage_byte_len()
                .expect("failed to calculate F32 storage bytes",),
            24,
        );

        assert_eq!(
            tensor
                .file_range()
                .expect("failed to calculate F32 file range",),
            index.tensor_data_offset..index.tensor_data_offset + 24,
        );

        assert_eq!(
            tensor.element_count().expect("failed to count elements",),
            6,
        );

        assert_eq!(
            tensor
                .engine_shape()
                .expect("failed to build engine shape",),
            vec![3, 2],
        );
    }

    #[test]
    fn reads_f32_tensor() {
        let path = temp_path();

        write_bytes(&path, &f32_gguf());

        let index = scan_gguf(&path).expect("failed to scan GGUF");

        let info = index.tensor("test.weight").expect("missing test tensor");

        let tensor = read_tensor(&path, info).expect("failed to load F32 tensor");

        fs::remove_file(&path).expect("failed to remove GGUF");

        assert_eq!(tensor.shape, vec![3, 2],);

        assert_eq!(tensor.data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0,],);
    }

    #[test]
    fn f16_conversion_handles_normal_values() {
        assert_eq!(f16_to_f32(0x3c00), 1.0,);

        assert_eq!(f16_to_f32(0xc000), -2.0,);

        assert_eq!(f16_to_f32(0x3800), 0.5,);

        assert_eq!(f16_to_f32(0x7bff), 65_504.0,);
    }

    #[test]
    fn f16_conversion_preserves_signed_zero() {
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0x0000_0000,);

        assert_eq!(f16_to_f32(0x8000).to_bits(), 0x8000_0000,);
    }

    #[test]
    fn f16_conversion_handles_subnormals() {
        /*
        Smallest positive normal binary16:

            2^-14
        */
        assert_eq!(f16_to_f32(0x0400), 2_f32.powi(-14),);

        /*
        Smallest positive subnormal binary16:

            2^-24
        */
        assert_eq!(f16_to_f32(0x0001), 2_f32.powi(-24),);

        assert_eq!(f16_to_f32(0x03ff), 1023.0 * 2_f32.powi(-24),);
    }

    #[test]
    fn f16_conversion_handles_infinity_and_nan() {
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY,);

        assert_eq!(f16_to_f32(0xfc00), f32::NEG_INFINITY,);

        assert!(f16_to_f32(0x7e00).is_nan());

        assert!(f16_to_f32(0xfe00).is_nan());
    }

    #[test]
    fn reads_f16_tensor_into_f32_runtime_tensor() {
        let path = temp_path();

        write_bytes(&path, &f16_gguf());

        let index = scan_gguf(&path).expect("failed to scan F16 GGUF");

        let info = index.tensor("test.weight").expect("missing F16 tensor");

        assert_eq!(info.ggml_type, GGML_TYPE_F16,);

        assert_eq!(
            info.storage_byte_len()
                .expect("failed to calculate F16 storage bytes",),
            12,
        );

        assert_eq!(
            info.file_range()
                .expect("failed to calculate F16 file range",),
            index.tensor_data_offset..index.tensor_data_offset + 12,
        );

        let tensor = read_tensor(&path, info).expect("failed to decode F16 tensor");

        fs::remove_file(&path).expect("failed to remove GGUF");

        assert_eq!(tensor.shape, vec![3, 2],);

        assert_eq!(
            tensor.data,
            vec![1.0, -2.0, 0.5, 65_504.0, 2_f32.powi(-14), 2_f32.powi(-24),],
        );
    }

    #[test]
    fn rejects_truncated_f16_tensor() {
        let path = temp_path();

        let mut bytes = f16_gguf();

        bytes.truncate(bytes.len() - 2);

        write_bytes(&path, &bytes);

        let index = scan_gguf(&path).expect("index should still scan");

        let info = index.tensor("test.weight").expect("missing tensor");

        let error = match read_tensor(&path, info) {
            Ok(_) => {
                panic!("truncated F16 tensor should fail");
            }

            Err(error) => error,
        };

        fs::remove_file(&path).expect("failed to remove GGUF");

        assert_eq!(error.kind(), io::ErrorKind::InvalidData,);

        assert!(error.to_string().contains("tensor data is truncated"));
    }

    #[test]
    fn reads_q8_0_tensor_into_f32() {
        let path = temp_path();

        let mut bytes = Vec::new();

        push_single_tensor_header(&mut bytes, GGML_TYPE_Q8_0, &[32]);

        /*
        Q8_0 block:

            f16 scale = 0.5
            32 signed i8 values
        */
        bytes.extend_from_slice(&0x3800_u16.to_le_bytes());

        for value in -16_i8..16_i8 {
            bytes.push(value.to_le_bytes()[0]);
        }

        write_bytes(&path, &bytes);

        let index = scan_gguf(&path).expect("failed to scan Q8_0 GGUF");

        let info = index.tensor("test.weight").expect("missing Q8_0 tensor");

        assert_eq!(
            info.storage_byte_len()
                .expect("failed to calculate Q8_0 storage bytes",),
            34,
        );

        assert_eq!(
            info.file_range()
                .expect("failed to calculate Q8_0 file range",),
            index.tensor_data_offset..index.tensor_data_offset + 34,
        );

        let tensor = read_tensor(&path, info).expect("failed to decode Q8_0 tensor");

        fs::remove_file(&path).expect("failed to remove GGUF");

        assert_eq!(tensor.shape, vec![32]);
        assert_eq!(tensor.data.len(), 32);

        for (index, value) in (-16_i8..16_i8).enumerate() {
            assert_eq!(tensor.data[index], 0.5 * f32::from(value));
        }
    }

    #[test]
    fn rejects_truncated_q8_0_tensor_payload() {
        let path = temp_path();

        let mut bytes = Vec::new();

        push_single_tensor_header(&mut bytes, GGML_TYPE_Q8_0, &[32]);

        bytes.extend_from_slice(&[0_u8; 33]);

        write_bytes(&path, &bytes);

        let index = scan_gguf(&path).expect("index should still scan");

        let info = index.tensor("test.weight").expect("missing Q8_0 tensor");

        let error = read_tensor(&path, info).expect_err("truncated Q8_0 tensor should fail");

        fs::remove_file(&path).expect("failed to remove GGUF");

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("tensor data is truncated"));
    }

    #[test]
    fn rejects_q8_0_storage_size_for_partial_block() {
        let info = GgufTensorInfo {
            name: "bad-q8.weight".to_string(),
            dimensions: vec![31],
            ggml_type: GGML_TYPE_Q8_0,
            relative_offset: 0,
            data_offset: 128,
        };

        let error = info
            .storage_byte_len()
            .expect_err("partial Q8_0 block must be rejected");

        assert_eq!(error.kind(), io::ErrorKind::InvalidData,);

        assert!(
            error
                .to_string()
                .contains("element count must be a multiple of 32")
        );
    }

    #[test]
    fn accepts_alignment_multiple_of_eight() {
        let metadata = HashMap::from([("general.alignment".to_string(), GgufValue::Uint32(24))]);

        assert_eq!(
            read_alignment(&metadata).expect("24-byte alignment should work",),
            24,
        );
    }

    #[test]
    fn defaults_alignment_to_32() {
        let metadata = HashMap::new();

        assert_eq!(
            read_alignment(&metadata).expect("default alignment should work",),
            32,
        );
    }

    #[test]
    fn rejects_invalid_magic() {
        let path = temp_path();

        let mut bytes = f32_gguf();

        bytes[0..4].copy_from_slice(b"NOPE");

        write_bytes(&path, &bytes);

        let error = scan_gguf(&path).expect_err("bad magic should fail");

        fs::remove_file(&path).expect("failed to remove GGUF");

        assert_eq!(error.kind(), io::ErrorKind::InvalidData,);
    }

    #[test]
    fn rejects_unsupported_version() {
        let path = temp_path();

        let mut bytes = Vec::new();

        bytes.extend_from_slice(b"GGUF");

        push_u32(&mut bytes, 99);

        write_bytes(&path, &bytes);

        let error = scan_gguf(&path).expect_err("unsupported version should fail");

        fs::remove_file(&path).expect("failed to remove GGUF");

        assert_eq!(error.kind(), io::ErrorKind::InvalidData,);
    }

    /// A download that stopped before the first weight.
    #[test]
    fn a_file_that_ends_in_its_header_says_so() {
        let path = temp_path();

        let whole = f32_gguf();

        for length in 0..whole.len() - 24 {
            write_bytes(&path, &whole[..length]);

            let error = scan_gguf(&path).expect_err("half a header should fail");

            assert_eq!(error.kind(), io::ErrorKind::InvalidData, "{length} bytes: {error}");
        }

        fs::remove_file(&path).expect("failed to remove GGUF");
    }

    #[test]
    fn counts_larger_than_the_file_are_refused() {
        let path = temp_path();

        for at in [8, 16] {
            let mut bytes = f32_gguf();

            bytes[at..at + 8].copy_from_slice(&(1_u64 << 24).to_le_bytes());

            write_bytes(&path, &bytes);

            let error = scan_gguf(&path).expect_err("too many entries").to_string();

            assert!(error.contains("16777216"), "{error}");
        }

        fs::remove_file(&path).expect("failed to remove GGUF");
    }

    /// `src.float(..).unwrap_or(1.0)` must not hide a number that is there.
    #[test]
    fn numbers_with_64_bits_are_numbers_too() {
        assert_eq!(GgufValue::Float64(0.25).as_f32(), Some(0.25));
    }

    #[test]
    fn rejects_big_endian_for_now() {
        let path = temp_path();

        let mut bytes = Vec::new();

        bytes.extend_from_slice(b"GGUF");

        bytes.extend_from_slice(&GGUF_VERSION_3.to_be_bytes());

        write_bytes(&path, &bytes);

        let error = scan_gguf(&path).expect_err("big-endian GGUF should fail");

        fs::remove_file(&path).expect("failed to remove GGUF");

        assert_eq!(error.kind(), io::ErrorKind::Unsupported,);
    }
}
