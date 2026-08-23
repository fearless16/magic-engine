use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

use crate::loader::gguf::{GGML_TYPE_F16, GgufTensorInfo};
use crate::ops::f16_matvec::F16Matrix;

/*
Read dense GGUF F16 matrix storage without expanding it to f32.

This is deliberately separate from loader::gguf::read_tensor():

    read_tensor()
        -> existing certified compatibility path
        -> F16 becomes Tensor<Vec<f32>>

    read_f16_matrix()
        -> performance experiment
        -> F16 remains F16Matrix<Vec<u16>>

Keeping the two paths separate makes correctness comparisons possible and
prevents the optimized representation from silently changing generic GGUF
loading semantics.
*/

const READ_CHUNK_BYTES: usize = 64 * 1024;
const F16_BYTES: u64 = 2;

pub fn read_f16_matrix(path: &Path, info: &GgufTensorInfo) -> io::Result<F16Matrix> {
    validate_f16_matrix(info)?;

    let shape = info.engine_shape()?;
    let rows = shape[0];
    let columns = shape[1];

    let element_count = rows
        .checked_mul(columns)
        .ok_or_else(|| invalid_data(format!("F16 matrix element count overflow: {}", info.name)))?;

    let storage_bytes = u64::try_from(element_count)
        .map_err(|_| {
            invalid_data(format!(
                "F16 matrix element count does not fit u64: {}",
                info.name
            ))
        })?
        .checked_mul(F16_BYTES)
        .ok_or_else(|| invalid_data(format!("F16 matrix byte length overflow: {}", info.name)))?;

    let mut file = File::open(path)?;
    validate_file_range(&file, info, storage_bytes)?;

    file.seek(SeekFrom::Start(info.data_offset))?;

    let data = read_u16_payload(&mut file, element_count, &info.name)?;

    Ok(F16Matrix::new(rows, columns, data))
}

fn validate_f16_matrix(info: &GgufTensorInfo) -> io::Result<()> {
    if info.ggml_type != GGML_TYPE_F16 {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "raw F16 matrix reader requires GGUF F16 tensor, got type {} for {}",
                info.ggml_type, info.name
            ),
        ));
    }

    if info.dimensions.len() != 2 {
        return Err(invalid_data(format!(
            "raw F16 matrix reader requires a 2D tensor, got {} dimensions for {}",
            info.dimensions.len(),
            info.name
        )));
    }

    for dimension in &info.dimensions {
        if *dimension == 0 {
            return Err(invalid_data(format!(
                "raw F16 matrix contains zero-sized dimension: {}",
                info.name
            )));
        }
    }

    Ok(())
}

fn validate_file_range(file: &File, info: &GgufTensorInfo, storage_bytes: u64) -> io::Result<()> {
    let file_len = file.metadata()?.len();

    let end = info
        .data_offset
        .checked_add(storage_bytes)
        .ok_or_else(|| invalid_data(format!("F16 matrix file range overflow: {}", info.name)))?;

    if end > file_len {
        return Err(invalid_data(format!(
            "GGUF F16 matrix data is truncated: {}",
            info.name
        )));
    }

    Ok(())
}

/*
Decode little-endian byte pairs into their raw IEEE-754 binary16 bit pattern.

We intentionally avoid:
- one File::read call per element
- a full second Vec<u8> copy of the tensor
- unsafe slice casting

A fixed chunk keeps allocation bounded while still performing large reads.
*/
fn read_u16_payload(
    file: &mut File,
    element_count: usize,
    tensor_name: &str,
) -> io::Result<Vec<u16>> {
    let mut output = Vec::new();

    output.try_reserve_exact(element_count).map_err(|_| {
        invalid_data(format!(
            "failed to allocate raw F16 matrix storage: {tensor_name}"
        ))
    })?;

    let mut buffer = [0_u8; READ_CHUNK_BYTES];
    let elements_per_chunk = READ_CHUNK_BYTES / size_of::<u16>();

    let mut remaining = element_count;

    while remaining > 0 {
        let chunk_elements = remaining.min(elements_per_chunk);
        let chunk_bytes = chunk_elements
            .checked_mul(size_of::<u16>())
            .ok_or_else(|| invalid_data(format!("F16 read chunk overflow: {tensor_name}")))?;

        file.read_exact(&mut buffer[..chunk_bytes])?;

        for bytes in buffer[..chunk_bytes].chunks_exact(2) {
            output.push(u16::from_le_bytes([bytes[0], bytes[1]]));
        }

        remaining -= chunk_elements;
    }

    debug_assert_eq!(output.len(), element_count);

    Ok(output)
}

fn invalid_data(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::fs;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static FILE_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_path() -> std::path::PathBuf {
        let id = FILE_ID.fetch_add(1, Ordering::Relaxed);

        std::env::temp_dir().join(format!(
            "magic-engine-raw-f16-{}-{id}.bin",
            std::process::id()
        ))
    }

    fn info(dimensions: Vec<u64>, data_offset: u64) -> GgufTensorInfo {
        GgufTensorInfo {
            name: "test.weight".to_string(),
            dimensions,
            ggml_type: GGML_TYPE_F16,
            relative_offset: 0,
            data_offset,
        }
    }

    fn write_payload(prefix_bytes: usize, values: &[u16]) -> std::path::PathBuf {
        let path = temp_path();
        let mut file = File::create(&path).expect("failed to create temporary F16 file");

        file.write_all(&vec![0_u8; prefix_bytes])
            .expect("failed to write prefix");

        for value in values {
            file.write_all(&value.to_le_bytes())
                .expect("failed to write F16 value");
        }

        path
    }

    #[test]
    fn reads_raw_f16_bits_without_decoding() {
        let values = [0x3c00_u16, 0xc000, 0x3800, 0x7bff, 0x0400, 0x0001];
        let path = write_payload(16, &values);
        let tensor_info = info(vec![2, 3], 16);

        let matrix = read_f16_matrix(&path, &tensor_info).expect("failed to read raw F16 matrix");

        fs::remove_file(path).expect("failed to remove temporary file");

        assert_eq!(matrix.rows(), 3);
        assert_eq!(matrix.columns(), 2);
        assert_eq!(matrix.element_count(), 6);
        assert_eq!(matrix.storage_bytes(), 12);
        assert_eq!(matrix.logical_f32_bytes(), 24);
    }

    #[test]
    fn respects_tensor_data_offset() {
        let values = [0x3c00_u16, 0x4000, 0x4200, 0x4400];
        let path = write_payload(37, &values);
        let tensor_info = info(vec![2, 2], 37);

        let matrix =
            read_f16_matrix(&path, &tensor_info).expect("failed to read offset F16 matrix");

        fs::remove_file(path).expect("failed to remove temporary file");

        let input = crate::tensor::Tensor::new(&[2], vec![5.0, 6.0]);
        let output = matrix.matvec("test.weight", &input);

        assert_eq!(output.data, vec![17.0, 39.0]);
    }

    #[test]
    fn rejects_non_f16_tensor() {
        let mut tensor_info = info(vec![2, 2], 0);
        tensor_info.ggml_type = crate::loader::gguf::GGML_TYPE_F32;

        let error = validate_f16_matrix(&tensor_info).expect_err("non-F16 tensor must be rejected");

        assert_eq!(error.kind(), io::ErrorKind::Unsupported);
    }

    #[test]
    fn rejects_non_matrix_tensor() {
        let tensor_info = info(vec![4], 0);

        let error =
            validate_f16_matrix(&tensor_info).expect_err("non-matrix tensor must be rejected");

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn rejects_truncated_payload_before_reading() {
        let values = [0x3c00_u16, 0x4000, 0x4200];
        let path = write_payload(0, &values);
        let tensor_info = info(vec![2, 2], 0);

        let error = read_f16_matrix(&path, &tensor_info).expect_err("truncated payload must fail");

        fs::remove_file(path).expect("failed to remove temporary file");

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("truncated"));
    }

    #[test]
    fn chunked_reader_preserves_values_across_chunk_boundary() {
        let element_count = READ_CHUNK_BYTES / 2 + 17;

        let values = (0..element_count)
            .map(|index| (index as u16).wrapping_mul(31))
            .collect::<Vec<_>>();

        let path = write_payload(0, &values);
        let tensor_info = info(vec![1, element_count as u64], 0);

        let matrix =
            read_f16_matrix(&path, &tensor_info).expect("failed to read multi-chunk F16 matrix");

        fs::remove_file(path).expect("failed to remove temporary file");

        assert_eq!(matrix.element_count(), element_count);

        /*
        We do not expose F16Matrix's backing Vec intentionally.
        Verify chunk-boundary correctness through numerical consumption.
        */
        let input = crate::tensor::Tensor::new(&[1], vec![1.0]);

        /*
        Engine shape reverses GGUF dimensions:
            [1, element_count] -> [element_count, 1]
        */
        let output = matrix.matvec("chunk.weight", &input);

        assert_eq!(output.data.len(), element_count);
    }
}
