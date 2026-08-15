use std::collections::HashSet;
use std::fs::File;
use std::io::{
    self,
    Read,
    Seek,
    SeekFrom,
    Write,
};
use std::path::Path;

use crate::storage::q8::{
    Q8Tensor,
    dequantize,
    quantize,
};
use crate::tensor::Tensor;

const MAGIC: &[u8; 8] = b"MAGICENG";

const VERSION_V1: u32 = 1;
const VERSION_V2: u32 = 2;
const VERSION_V3: u32 = 3;

#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
)]
pub enum TensorDType {
    F32,
    Q8,
}

impl TensorDType {
    fn code(self) -> u32 {
        match self {
            Self::F32 => 1,
            Self::Q8 => 2,
        }
    }

    fn from_code(
        code: u32,
    ) -> io::Result<Self> {
        match code {
            1 => Ok(Self::F32),
            2 => Ok(Self::Q8),

            _ => {
                Err(
                    invalid_data(
                        format!(
                            "unsupported tensor dtype code: {code}"
                        ),
                    ),
                )
            }
        }
    }

    pub fn bytes_per_element(
        self,
    ) -> u64 {
        match self {
            Self::F32 => 4,
            Self::Q8 => 1,
        }
    }

    pub fn encoded_byte_len(
        self,
        element_count: u64,
    ) -> io::Result<u64> {
        match self {
            Self::F32 => {
                element_count
                    .checked_mul(4)
                    .ok_or_else(|| {
                        invalid_data(
                            "f32 tensor byte length overflow",
                        )
                    })
            }

            /*
            Current Q8 format:

            f32 scale
            +
            one signed i8 per tensor element

            Example:

            4 elements
            =
            4-byte scale
            +
            4-byte quantized payload
            =
            8 bytes
            */
            Self::Q8 => {
                element_count
                    .checked_add(4)
                    .ok_or_else(|| {
                        invalid_data(
                            "q8 tensor byte length overflow",
                        )
                    })
            }
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Q8 => "q8",
        }
    }
}

#[derive(Debug, Clone)]
pub struct NamedTensor {
    pub name: String,
    pub tensor: Tensor,
}

#[derive(
    Debug,
    Clone,
    PartialEq,
    Eq,
)]
pub struct TensorIndexEntry {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: TensorDType,
    pub data_offset: u64,
    pub byte_len: u64,
}

#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
)]
pub struct ModelMetadata {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub layer_count: usize,
    pub rope_theta: f32,
}

#[derive(Debug, Clone)]
pub struct ModelFileIndex {
    pub version: u32,
    pub metadata: Option<ModelMetadata>,
    pub entries: Vec<TensorIndexEntry>,
}

/*
V1:

- no model metadata
- no explicit tensor dtype
- all tensors implicitly F32
*/
pub fn write_model(
    path: &Path,
    tensors: &[NamedTensor],
) -> io::Result<()> {
    let mut file =
        File::create(path)?;

    write_header(
        &mut file,
        VERSION_V1,
        tensors.len(),
    )?;

    write_tensors(
        &mut file,
        tensors,
        VERSION_V1,
    )
}

/*
V2:

- model metadata
- tensor dtype still implicit F32
*/
pub fn write_model_with_metadata(
    path: &Path,
    metadata: ModelMetadata,
    tensors: &[NamedTensor],
) -> io::Result<()> {
    validate_metadata(
        metadata,
    )?;

    let mut file =
        File::create(path)?;

    write_header(
        &mut file,
        VERSION_V2,
        tensors.len(),
    )?;

    write_metadata(
        &mut file,
        metadata,
    )?;

    write_tensors(
        &mut file,
        tensors,
        VERSION_V2,
    )
}

/*
V3 default writer:

- model metadata
- explicit tensor dtype
- currently writes all tensors as F32
*/
pub fn write_model_v3_with_metadata(
    path: &Path,
    metadata: ModelMetadata,
    tensors: &[NamedTensor],
) -> io::Result<()> {
    validate_metadata(
        metadata,
    )?;

    let mut file =
        File::create(path)?;

    write_header(
        &mut file,
        VERSION_V3,
        tensors.len(),
    )?;

    write_metadata(
        &mut file,
        metadata,
    )?;

    write_tensors(
        &mut file,
        tensors,
        VERSION_V3,
    )
}

/*
V3 quantized writer.

Only tensor names listed in q8_tensor_names
are encoded as Q8.

Everything else remains F32.

This allows mixed models such as:

norms      -> F32
embeddings -> F32
Q/K/V/O    -> Q8
FFN        -> Q8
lm_head    -> Q8
*/
pub fn write_model_v3_quantized_with_metadata(
    path: &Path,
    metadata: ModelMetadata,
    tensors: &[NamedTensor],
    q8_tensor_names: &[&str],
) -> io::Result<()> {
    validate_metadata(
        metadata,
    )?;

    let mut requested =
        HashSet::new();

    for &name in
        q8_tensor_names
    {
        if !requested.insert(name) {
            return Err(
                invalid_data(
                    format!(
                        "duplicate q8 tensor request: {name}"
                    ),
                ),
            );
        }
    }

    let available =
        tensors
            .iter()
            .map(
                |tensor| {
                    tensor.name.as_str()
                },
            )
            .collect::<HashSet<_>>();

    for &name in
        &requested
    {
        if !available.contains(name) {
            return Err(
                invalid_data(
                    format!(
                        "q8 tensor not found in model: {name}"
                    ),
                ),
            );
        }
    }

    let mut file =
        File::create(path)?;

    write_header(
        &mut file,
        VERSION_V3,
        tensors.len(),
    )?;

    write_metadata(
        &mut file,
        metadata,
    )?;

    write_tensors_with_q8(
        &mut file,
        tensors,
        VERSION_V3,
        &requested,
    )
}

pub fn read_model(
    path: &Path,
) -> io::Result<Vec<NamedTensor>> {
    let index =
        scan_model(path)?;

    index
        .iter()
        .map(
            |entry| {
                let tensor =
                    read_indexed_tensor(
                        path,
                        entry,
                    )?;

                Ok(
                    NamedTensor {
                        name:
                            entry
                                .name
                                .clone(),

                        tensor,
                    },
                )
            },
        )
        .collect()
}

pub fn scan_model(
    path: &Path,
) -> io::Result<Vec<TensorIndexEntry>> {
    Ok(
        scan_model_with_metadata(
            path,
        )?
        .entries,
    )
}

pub fn scan_model_with_metadata(
    path: &Path,
) -> io::Result<ModelFileIndex> {
    let mut file =
        File::open(path)?;

    let mut magic =
        [0_u8; 8];

    file.read_exact(
        &mut magic,
    )?;

    if &magic != MAGIC {
        return Err(
            invalid_data(
                "invalid magic-engine model magic",
            ),
        );
    }

    let version =
        read_u32(
            &mut file,
        )?;

    let tensor_count =
        read_u32(
            &mut file,
        )?;

    let metadata =
        match version {
            VERSION_V1 => None,

            VERSION_V2
            | VERSION_V3 => {
                Some(
                    read_metadata(
                        &mut file,
                    )?,
                )
            }

            _ => {
                return Err(
                    invalid_data(
                        format!(
                            "unsupported magic-engine model version: {version}"
                        ),
                    ),
                );
            }
        };

    let tensor_count =
        usize::try_from(
            tensor_count,
        )
        .map_err(|_| {
            invalid_data(
                "tensor count does not fit usize",
            )
        })?;

    let mut entries =
        Vec::with_capacity(
            tensor_count,
        );

    for _ in 0..tensor_count {
        entries.push(
            scan_tensor_entry(
                &mut file,
                version,
            )?,
        );
    }

    Ok(
        ModelFileIndex {
            version,
            metadata,
            entries,
        },
    )
}

pub fn read_indexed_tensor(
    path: &Path,
    entry: &TensorIndexEntry,
) -> io::Result<Tensor> {
    let element_count =
        checked_shape_elements(
            &entry.shape,
        )?;

    let element_count_u64 =
        u64::try_from(
            element_count,
        )
        .map_err(|_| {
            invalid_data(
                format!(
                    "tensor element count does not fit u64: {}",
                    entry.name
                ),
            )
        })?;

    let expected_byte_len =
        entry
            .dtype
            .encoded_byte_len(
                element_count_u64,
            )?;

    if expected_byte_len
        != entry.byte_len
    {
        return Err(
            invalid_data(
                format!(
                    "indexed tensor encoded length mismatch for {}: expected {expected_byte_len} bytes, index contains {}",
                    entry.name,
                    entry.byte_len
                ),
            ),
        );
    }

    let mut file =
        File::open(path)?;

    file.seek(
        SeekFrom::Start(
            entry.data_offset,
        ),
    )?;

    match entry.dtype {
        TensorDType::F32 => {
            let mut data =
                Vec::with_capacity(
                    element_count,
                );

            for _ in
                0..element_count
            {
                data.push(
                    read_f32(
                        &mut file,
                    )?,
                );
            }

            Ok(
                Tensor::new(
                    &entry.shape,
                    data,
                ),
            )
        }

        TensorDType::Q8 => {
            let scale =
                read_f32(
                    &mut file,
                )?;

            if !scale.is_finite()
                || scale <= 0.0
            {
                return Err(
                    invalid_data(
                        format!(
                            "invalid q8 scale for {}: {scale}",
                            entry.name
                        ),
                    ),
                );
            }

            let mut values =
                Vec::with_capacity(
                    element_count,
                );

            for _ in
                0..element_count
            {
                values.push(
                    read_i8(
                        &mut file,
                    )?,
                );
            }

            Ok(
                dequantize(
                    &entry.shape,
                    &Q8Tensor {
                        scale,
                        values,
                    },
                ),
            )
        }
    }
}

fn write_header(
    file: &mut File,
    version: u32,
    tensor_count: usize,
) -> io::Result<()> {
    file.write_all(
        MAGIC,
    )?;

    write_u32(
        file,
        version,
    )?;

    let tensor_count =
        u32::try_from(
            tensor_count,
        )
        .map_err(|_| {
            invalid_data(
                "tensor count does not fit u32",
            )
        })?;

    write_u32(
        file,
        tensor_count,
    )
}

fn write_metadata(
    file: &mut File,
    metadata: ModelMetadata,
) -> io::Result<()> {
    let vocab_size =
        u64::try_from(
            metadata.vocab_size,
        )
        .map_err(|_| {
            invalid_data(
                "vocab size does not fit u64",
            )
        })?;

    let hidden_size =
        u64::try_from(
            metadata.hidden_size,
        )
        .map_err(|_| {
            invalid_data(
                "hidden size does not fit u64",
            )
        })?;

    let layer_count =
        u32::try_from(
            metadata.layer_count,
        )
        .map_err(|_| {
            invalid_data(
                "layer count does not fit u32",
            )
        })?;

    write_u64(
        file,
        vocab_size,
    )?;

    write_u64(
        file,
        hidden_size,
    )?;

    write_u32(
        file,
        layer_count,
    )?;

    write_f32(
        file,
        metadata.rope_theta,
    )
}

fn read_metadata(
    file: &mut File,
) -> io::Result<ModelMetadata> {
    let vocab_size =
        read_u64(
            file,
        )?;

    let hidden_size =
        read_u64(
            file,
        )?;

    let layer_count =
        read_u32(
            file,
        )?;

    let rope_theta =
        read_f32(
            file,
        )?;

    let metadata =
        ModelMetadata {
            vocab_size:
                usize::try_from(
                    vocab_size,
                )
                .map_err(|_| {
                    invalid_data(
                        "vocab size does not fit usize",
                    )
                })?,

            hidden_size:
                usize::try_from(
                    hidden_size,
                )
                .map_err(|_| {
                    invalid_data(
                        "hidden size does not fit usize",
                    )
                })?,

            layer_count:
                usize::try_from(
                    layer_count,
                )
                .map_err(|_| {
                    invalid_data(
                        "layer count does not fit usize",
                    )
                })?,

            rope_theta,
        };

    validate_metadata(
        metadata,
    )?;

    Ok(metadata)
}

fn validate_metadata(
    metadata: ModelMetadata,
) -> io::Result<()> {
    if metadata.vocab_size == 0 {
        return Err(
            invalid_data(
                "model metadata vocab size must be greater than zero",
            ),
        );
    }

    if metadata.hidden_size == 0 {
        return Err(
            invalid_data(
                "model metadata hidden size must be greater than zero",
            ),
        );
    }

    if metadata.layer_count == 0 {
        return Err(
            invalid_data(
                "model metadata layer count must be greater than zero",
            ),
        );
    }

    if !metadata
        .rope_theta
        .is_finite()
        || metadata.rope_theta
            <= 0.0
    {
        return Err(
            invalid_data(
                "model metadata rope theta must be finite and greater than zero",
            ),
        );
    }

    Ok(())
}

fn write_tensors(
    file: &mut File,
    tensors: &[NamedTensor],
    version: u32,
) -> io::Result<()> {
    let q8_tensor_names =
        HashSet::new();

    write_tensors_with_q8(
        file,
        tensors,
        version,
        &q8_tensor_names,
    )
}

fn write_tensors_with_q8(
    file: &mut File,
    tensors: &[NamedTensor],
    version: u32,
    q8_tensor_names: &HashSet<&str>,
) -> io::Result<()> {
    for named in tensors {
        let dtype =
            if version == VERSION_V3
                && q8_tensor_names
                    .contains(
                        named.name.as_str(),
                    )
            {
                TensorDType::Q8
            } else {
                TensorDType::F32
            };

        write_tensor(
            file,
            named,
            version,
            dtype,
        )?;
    }

    Ok(())
}

fn write_tensor(
    file: &mut File,
    named: &NamedTensor,
    version: u32,
    dtype: TensorDType,
) -> io::Result<()> {
    let name_bytes =
        named.name.as_bytes();

    let name_len =
        u32::try_from(
            name_bytes.len(),
        )
        .map_err(|_| {
            invalid_data(
                format!(
                    "tensor name too long: {}",
                    named.name
                ),
            )
        })?;

    write_u32(
        file,
        name_len,
    )?;

    file.write_all(
        name_bytes,
    )?;

    let rank =
        u32::try_from(
            named.tensor.shape.len(),
        )
        .map_err(|_| {
            invalid_data(
                format!(
                    "tensor rank does not fit u32: {}",
                    named.name
                ),
            )
        })?;

    write_u32(
        file,
        rank,
    )?;

    for &dimension in
        &named.tensor.shape
    {
        let dimension =
            u64::try_from(
                dimension,
            )
            .map_err(|_| {
                invalid_data(
                    format!(
                        "tensor dimension does not fit u64: {}",
                        named.name
                    ),
                )
            })?;

        write_u64(
            file,
            dimension,
        )?;
    }

    let shape_elements =
        checked_shape_elements(
            &named.tensor.shape,
        )?;

    if shape_elements
        != named.tensor.data.len()
    {
        return Err(
            invalid_data(
                format!(
                    "tensor shape/data mismatch for {}: shape implies {shape_elements} elements, data contains {}",
                    named.name,
                    named.tensor.data.len()
                ),
            ),
        );
    }

    if version == VERSION_V3 {
        write_u32(
            file,
            dtype.code(),
        )?;
    } else if dtype != TensorDType::F32 {
        return Err(
            invalid_data(
                "quantized tensors require mge version 3",
            ),
        );
    }

    let element_count =
        u64::try_from(
            named.tensor.data.len(),
        )
        .map_err(|_| {
            invalid_data(
                format!(
                    "tensor element count does not fit u64: {}",
                    named.name
                ),
            )
        })?;

    write_u64(
        file,
        element_count,
    )?;

    match dtype {
        TensorDType::F32 => {
            for &value in
                &named.tensor.data
            {
                write_f32(
                    file,
                    value,
                )?;
            }
        }

        TensorDType::Q8 => {
            let quantized =
                quantize(
                    &named.tensor,
                )?;

            write_f32(
                file,
                quantized.scale,
            )?;

            for value in
                quantized.values
            {
                write_i8(
                    file,
                    value,
                )?;
            }
        }
    }

    Ok(())
}

fn scan_tensor_entry(
    file: &mut File,
    version: u32,
) -> io::Result<TensorIndexEntry> {
    let name_len =
        read_u32(
            file,
        )?;

    let name_len =
        usize::try_from(
            name_len,
        )
        .map_err(|_| {
            invalid_data(
                "tensor name length does not fit usize",
            )
        })?;

    let mut name_bytes =
        vec![
            0_u8;
            name_len
        ];

    file.read_exact(
        &mut name_bytes,
    )?;

    let name =
        String::from_utf8(
            name_bytes,
        )
        .map_err(|_| {
            invalid_data(
                "tensor name is not valid UTF-8",
            )
        })?;

    let rank =
        read_u32(
            file,
        )?;

    let rank =
        usize::try_from(
            rank,
        )
        .map_err(|_| {
            invalid_data(
                format!(
                    "tensor rank does not fit usize: {name}"
                ),
            )
        })?;

    let mut shape =
        Vec::with_capacity(
            rank,
        );

    for _ in 0..rank {
        let dimension =
            read_u64(
                file,
            )?;

        shape.push(
            usize::try_from(
                dimension,
            )
            .map_err(|_| {
                invalid_data(
                    format!(
                        "tensor dimension does not fit usize: {name}"
                    ),
                )
            })?,
        );
    }

    let dtype =
        if version == VERSION_V3 {
            TensorDType::from_code(
                read_u32(
                    file,
                )?,
            )?
        } else {
            /*
            V1 and V2 tensor payloads
            are implicitly F32.
            */
            TensorDType::F32
        };

    let element_count =
        read_u64(
            file,
        )?;

    let expected_elements =
        checked_shape_elements_u64(
            &shape,
        )?;

    if expected_elements
        != element_count
    {
        return Err(
            invalid_data(
                format!(
                    "tensor shape/data mismatch for {name}: shape implies {expected_elements} elements, file declares {element_count}"
                ),
            ),
        );
    }

    let byte_len =
        dtype
            .encoded_byte_len(
                element_count,
            )
            .map_err(
                |error| {
                    invalid_data(
                        format!(
                            "failed to calculate encoded size for {name}: {error}"
                        ),
                    )
                },
            )?;

    let data_offset =
        file.stream_position()?;

    let end_offset =
        data_offset
            .checked_add(
                byte_len,
            )
            .ok_or_else(|| {
                invalid_data(
                    format!(
                        "tensor data offset overflow: {name}"
                    ),
                )
            })?;

    file.seek(
        SeekFrom::Start(
            end_offset,
        ),
    )?;

    Ok(
        TensorIndexEntry {
            name,
            shape,
            dtype,
            data_offset,
            byte_len,
        },
    )
}

fn checked_shape_elements(
    shape: &[usize],
) -> io::Result<usize> {
    shape
        .iter()
        .try_fold(
            1_usize,
            |count, dimension| {
                count
                    .checked_mul(
                        *dimension,
                    )
                    .ok_or_else(|| {
                        invalid_data(
                            "tensor element count overflow",
                        )
                    })
            },
        )
}

fn checked_shape_elements_u64(
    shape: &[usize],
) -> io::Result<u64> {
    shape
        .iter()
        .try_fold(
            1_u64,
            |count, dimension| {
                let dimension =
                    u64::try_from(
                        *dimension,
                    )
                    .map_err(|_| {
                        invalid_data(
                            "tensor dimension does not fit u64",
                        )
                    })?;

                count
                    .checked_mul(
                        dimension,
                    )
                    .ok_or_else(|| {
                        invalid_data(
                            "tensor element count overflow",
                        )
                    })
            },
        )
}

fn write_u32(
    writer: &mut impl Write,
    value: u32,
) -> io::Result<()> {
    writer.write_all(
        &value.to_le_bytes(),
    )
}

fn write_u64(
    writer: &mut impl Write,
    value: u64,
) -> io::Result<()> {
    writer.write_all(
        &value.to_le_bytes(),
    )
}

fn write_f32(
    writer: &mut impl Write,
    value: f32,
) -> io::Result<()> {
    writer.write_all(
        &value.to_le_bytes(),
    )
}

fn write_i8(
    writer: &mut impl Write,
    value: i8,
) -> io::Result<()> {
    writer.write_all(
        &[
            value as u8,
        ],
    )
}

fn read_u32(
    reader: &mut impl Read,
) -> io::Result<u32> {
    let mut bytes =
        [0_u8; 4];

    reader.read_exact(
        &mut bytes,
    )?;

    Ok(
        u32::from_le_bytes(
            bytes,
        ),
    )
}

fn read_u64(
    reader: &mut impl Read,
) -> io::Result<u64> {
    let mut bytes =
        [0_u8; 8];

    reader.read_exact(
        &mut bytes,
    )?;

    Ok(
        u64::from_le_bytes(
            bytes,
        ),
    )
}

fn read_f32(
    reader: &mut impl Read,
) -> io::Result<f32> {
    let mut bytes =
        [0_u8; 4];

    reader.read_exact(
        &mut bytes,
    )?;

    Ok(
        f32::from_le_bytes(
            bytes,
        ),
    )
}

fn read_i8(
    reader: &mut impl Read,
) -> io::Result<i8> {
    let mut byte =
        [0_u8; 1];

    reader.read_exact(
        &mut byte,
    )?;

    Ok(
        byte[0] as i8,
    )
}

fn invalid_data(
    message: impl Into<String>,
) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        message.into(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{
        AtomicU64,
        Ordering,
    };

    static FILE_ID: AtomicU64 =
        AtomicU64::new(0);

    fn temp_path() -> PathBuf {
        let id =
            FILE_ID.fetch_add(
                1,
                Ordering::Relaxed,
            );

        std::env::temp_dir().join(
            format!(
                "magic-engine-model-file-{}-{id}.mge",
                std::process::id(),
            ),
        )
    }

    fn tensors()
        -> Vec<NamedTensor>
    {
        vec![
            NamedTensor {
                name:
                    "a.weight"
                        .to_string(),

                tensor:
                    Tensor::new(
                        &[2],
                        vec![
                            1.0,
                            2.0,
                        ],
                    ),
            },

            NamedTensor {
                name:
                    "b.weight"
                        .to_string(),

                tensor:
                    Tensor::new(
                        &[2, 2],
                        vec![
                            3.0,
                            4.0,
                            5.0,
                            6.0,
                        ],
                    ),
            },
        ]
    }

    fn metadata()
        -> ModelMetadata
    {
        ModelMetadata {
            vocab_size: 3,
            hidden_size: 2,
            layer_count: 1,
            rope_theta: 10000.0,
        }
    }

    #[test]
    fn version_one_model_has_implicit_f32_dtype() {
        let path =
            temp_path();

        write_model(
            &path,
            &tensors(),
        )
        .expect(
            "failed to write v1 model",
        );

        let index =
            scan_model_with_metadata(
                &path,
            )
            .expect(
                "failed to scan v1 model",
            );

        fs::remove_file(
            &path,
        )
        .expect(
            "failed to remove v1 model",
        );

        assert_eq!(
            index.version,
            VERSION_V1
        );

        assert_eq!(
            index.metadata,
            None
        );

        assert_eq!(
            index.entries.len(),
            2
        );

        assert!(
            index
                .entries
                .iter()
                .all(
                    |entry| {
                        entry.dtype
                            == TensorDType::F32
                    },
                )
        );
    }

    #[test]
    fn version_two_model_has_metadata_and_implicit_f32_dtype() {
        let path =
            temp_path();

        write_model_with_metadata(
            &path,
            metadata(),
            &tensors(),
        )
        .expect(
            "failed to write v2 model",
        );

        let index =
            scan_model_with_metadata(
                &path,
            )
            .expect(
                "failed to scan v2 model",
            );

        fs::remove_file(
            &path,
        )
        .expect(
            "failed to remove v2 model",
        );

        assert_eq!(
            index.version,
            VERSION_V2
        );

        assert_eq!(
            index.metadata,
            Some(
                metadata(),
            )
        );

        assert!(
            index
                .entries
                .iter()
                .all(
                    |entry| {
                        entry.dtype
                            == TensorDType::F32
                    },
                )
        );
    }

    #[test]
    fn version_three_stores_explicit_f32_dtype() {
        let path =
            temp_path();

        write_model_v3_with_metadata(
            &path,
            metadata(),
            &tensors(),
        )
        .expect(
            "failed to write v3 model",
        );

        let index =
            scan_model_with_metadata(
                &path,
            )
            .expect(
                "failed to scan v3 model",
            );

        fs::remove_file(
            &path,
        )
        .expect(
            "failed to remove v3 model",
        );

        assert_eq!(
            index.version,
            VERSION_V3
        );

        assert_eq!(
            index.metadata,
            Some(
                metadata(),
            )
        );

        assert_eq!(
            index.entries.len(),
            2
        );

        assert_eq!(
            index.entries[0].dtype,
            TensorDType::F32
        );

        assert_eq!(
            index.entries[0].byte_len,
            8
        );

        assert_eq!(
            index.entries[1].dtype,
            TensorDType::F32
        );

        assert_eq!(
            index.entries[1].byte_len,
            16
        );
    }

    #[test]
    fn indexed_f32_tensor_can_be_read_from_v3_model() {
        let path =
            temp_path();

        write_model_v3_with_metadata(
            &path,
            metadata(),
            &tensors(),
        )
        .expect(
            "failed to write v3 model",
        );

        let index =
            scan_model_with_metadata(
                &path,
            )
            .expect(
                "failed to scan v3 model",
            );

        let entry =
            index
                .entries
                .iter()
                .find(
                    |entry| {
                        entry.name
                            == "b.weight"
                    },
                )
                .expect(
                    "missing indexed tensor",
                );

        let tensor =
            read_indexed_tensor(
                &path,
                entry,
            )
            .expect(
                "failed to read indexed tensor",
            );

        fs::remove_file(
            &path,
        )
        .expect(
            "failed to remove v3 model",
        );

        assert_eq!(
            tensor.shape,
            vec![
                2,
                2,
            ]
        );

        assert_eq!(
            tensor.data,
            vec![
                3.0,
                4.0,
                5.0,
                6.0,
            ]
        );
    }

    #[test]
    fn q8_tensor_uses_smaller_encoded_payload() {
        let path =
            temp_path();

        let tensors =
            vec![
                NamedTensor {
                    name:
                        "q.weight"
                            .to_string(),

                    tensor:
                        Tensor::new(
                            &[4],
                            vec![
                                -1.0,
                                -0.5,
                                0.5,
                                1.0,
                            ],
                        ),
                },
            ];

        write_model_v3_quantized_with_metadata(
            &path,
            metadata(),
            &tensors,
            &[
                "q.weight",
            ],
        )
        .expect(
            "failed to write q8 model",
        );

        let index =
            scan_model_with_metadata(
                &path,
            )
            .expect(
                "failed to scan q8 model",
            );

        let entry =
            &index.entries[0];

        assert_eq!(
            entry.dtype,
            TensorDType::Q8
        );

        /*
        F32:
        4 elements * 4 bytes = 16 bytes.

        Q8:
        4-byte scale + 4 i8 values = 8 bytes.
        */
        assert_eq!(
            entry.byte_len,
            8
        );

        let tensor =
            read_indexed_tensor(
                &path,
                entry,
            )
            .expect(
                "failed to read q8 tensor",
            );

        fs::remove_file(
            &path,
        )
        .expect(
            "failed to remove q8 model",
        );

        assert_eq!(
            tensor.shape,
            vec![
                4,
            ]
        );

        let expected = [
            -1.0_f32,
            -0.5,
            0.5,
            1.0,
        ];

        for (
            actual,
            expected,
        ) in tensor
            .data
            .iter()
            .zip(
                expected.iter(),
            )
        {
            assert!(
                (
                    actual
                        - expected
                )
                .abs()
                    < 0.01
            );
        }
    }

    #[test]
    fn v3_model_can_mix_f32_and_q8_tensors() {
        let path =
            temp_path();

        let tensors =
            vec![
                NamedTensor {
                    name:
                        "resident.norm"
                            .to_string(),

                    tensor:
                        Tensor::new(
                            &[2],
                            vec![
                                1.0,
                                1.0,
                            ],
                        ),
                },

                NamedTensor {
                    name:
                        "matrix.weight"
                            .to_string(),

                    tensor:
                        Tensor::new(
                            &[2, 2],
                            vec![
                                1.0,
                                0.0,
                                0.0,
                                1.0,
                            ],
                        ),
                },
            ];

        write_model_v3_quantized_with_metadata(
            &path,
            metadata(),
            &tensors,
            &[
                "matrix.weight",
            ],
        )
        .expect(
            "failed to write mixed model",
        );

        let index =
            scan_model_with_metadata(
                &path,
            )
            .expect(
                "failed to scan mixed model",
            );

        let norm =
            index
                .entries
                .iter()
                .find(
                    |entry| {
                        entry.name
                            == "resident.norm"
                    },
                )
                .expect(
                    "missing norm",
                );

        let matrix =
            index
                .entries
                .iter()
                .find(
                    |entry| {
                        entry.name
                            == "matrix.weight"
                    },
                )
                .expect(
                    "missing matrix",
                );

        assert_eq!(
            norm.dtype,
            TensorDType::F32
        );

        assert_eq!(
            norm.byte_len,
            8
        );

        assert_eq!(
            matrix.dtype,
            TensorDType::Q8
        );

        assert_eq!(
            matrix.byte_len,
            8
        );

        let loaded_matrix =
            read_indexed_tensor(
                &path,
                matrix,
            )
            .expect(
                "failed to load q8 matrix",
            );

        fs::remove_file(
            &path,
        )
        .expect(
            "failed to remove mixed model",
        );

        assert_eq!(
            loaded_matrix.shape,
            vec![
                2,
                2,
            ]
        );

        assert_eq!(
            loaded_matrix.data,
            vec![
                1.0,
                0.0,
                0.0,
                1.0,
            ]
        );
    }

    #[test]
    fn quantized_writer_rejects_unknown_tensor_name() {
        let path =
            temp_path();

        let error =
            write_model_v3_quantized_with_metadata(
                &path,
                metadata(),
                &tensors(),
                &[
                    "missing.weight",
                ],
            )
            .expect_err(
                "unknown q8 tensor should fail",
            );

        if path.exists() {
            fs::remove_file(
                &path,
            )
            .expect(
                "failed to remove temporary model",
            );
        }

        assert_eq!(
            error.kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn quantized_writer_rejects_duplicate_tensor_request() {
        let path =
            temp_path();

        let error =
            write_model_v3_quantized_with_metadata(
                &path,
                metadata(),
                &tensors(),
                &[
                    "a.weight",
                    "a.weight",
                ],
            )
            .expect_err(
                "duplicate q8 tensor request should fail",
            );

        if path.exists() {
            fs::remove_file(
                &path,
            )
            .expect(
                "failed to remove temporary model",
            );
        }

        assert_eq!(
            error.kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn dtype_reports_storage_properties() {
        assert_eq!(
            TensorDType::F32
                .bytes_per_element(),
            4
        );

        assert_eq!(
            TensorDType::Q8
                .bytes_per_element(),
            1
        );

        assert_eq!(
            TensorDType::F32
                .encoded_byte_len(4)
                .expect(
                    "f32 size failed",
                ),
            16
        );

        assert_eq!(
            TensorDType::Q8
                .encoded_byte_len(4)
                .expect(
                    "q8 size failed",
                ),
            8
        );

        assert_eq!(
            TensorDType::F32
                .as_str(),
            "f32"
        );

        assert_eq!(
            TensorDType::Q8
                .as_str(),
            "q8"
        );
    }
}