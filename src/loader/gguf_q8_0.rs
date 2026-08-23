use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

use crate::loader::gguf::{GGML_TYPE_Q8_0, GgufTensorInfo};
use crate::ops::q8_0_matvec::{Q8_0_BLOCK_BYTES, Q8_0_BLOCK_SIZE, Q8_0Block, Q8_0Matrix};

/*
Read GGUF Q8_0 matrix storage without expanding it to f32.

GGUF Q8_0 stores 32 logical weights per block:

    2 bytes  : F16 scale
    32 bytes : signed i8 quantized values

The runtime keeps those blocks packed and lets q8_0_matvec dequantize each
value only when it is consumed by the dot product.

This deliberately does not reuse storage::q8::Q8Tensor. That native engine
format has one f32 scale for an entire tensor and is not GGUF Q8_0.
*/

const READ_CHUNK_BYTES: usize = 64 * 1024;

pub fn read_q8_0_matrix(path: &Path, info: &GgufTensorInfo) -> io::Result<Q8_0Matrix> {
    validate_q8_0_matrix(info)?;

    let shape = info.engine_shape()?;
    let rows = shape[0];
    let columns = shape[1];

    let element_count = rows.checked_mul(columns).ok_or_else(|| {
        invalid_data(format!("Q8_0 matrix element count overflow: {}", info.name))
    })?;

    let block_count = element_count / Q8_0_BLOCK_SIZE;

    let storage_bytes = u64::try_from(block_count)
        .map_err(|_| {
            invalid_data(format!(
                "Q8_0 matrix block count does not fit u64: {}",
                info.name
            ))
        })?
        .checked_mul(u64::try_from(Q8_0_BLOCK_BYTES).expect("Q8_0 block byte size fits u64"))
        .ok_or_else(|| invalid_data(format!("Q8_0 matrix byte length overflow: {}", info.name)))?;

    let mut file = File::open(path)?;

    validate_file_range(&file, info, storage_bytes)?;

    file.seek(SeekFrom::Start(info.data_offset))?;

    let blocks = read_q8_0_payload(&mut file, block_count, &info.name)?;

    Ok(Q8_0Matrix::new(rows, columns, blocks))
}

fn validate_q8_0_matrix(info: &GgufTensorInfo) -> io::Result<()> {
    if info.ggml_type != GGML_TYPE_Q8_0 {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "raw Q8_0 matrix reader requires GGUF Q8_0 tensor, got type {} for {}",
                info.ggml_type, info.name
            ),
        ));
    }

    if info.dimensions.len() != 2 {
        return Err(invalid_data(format!(
            "raw Q8_0 matrix reader requires a 2D tensor, got {} dimensions for {}",
            info.dimensions.len(),
            info.name
        )));
    }

    for dimension in &info.dimensions {
        if *dimension == 0 {
            return Err(invalid_data(format!(
                "raw Q8_0 matrix contains zero-sized dimension: {}",
                info.name
            )));
        }
    }

    let shape = info.engine_shape()?;
    let columns = shape[1];

    if columns % Q8_0_BLOCK_SIZE != 0 {
        return Err(invalid_data(format!(
            "GGUF Q8_0 matrix input width must be divisible by {Q8_0_BLOCK_SIZE}: {} has {columns}",
            info.name
        )));
    }

    Ok(())
}

fn validate_file_range(file: &File, info: &GgufTensorInfo, storage_bytes: u64) -> io::Result<()> {
    let file_len = file.metadata()?.len();

    let end = info
        .data_offset
        .checked_add(storage_bytes)
        .ok_or_else(|| invalid_data(format!("Q8_0 matrix file range overflow: {}", info.name)))?;

    if end > file_len {
        return Err(invalid_data(format!(
            "GGUF Q8_0 matrix data is truncated: {}",
            info.name
        )));
    }

    Ok(())
}

/*
Read complete Q8_0 blocks in bounded chunks.

The chunk size is rounded down to a whole number of 34-byte blocks so block
boundaries never straddle reads. That keeps parsing simple while avoiding:
- one read syscall per block
- a second full-size Vec<u8> tensor copy
- unsafe layout casts
*/
fn read_q8_0_payload(
    file: &mut File,
    block_count: usize,
    tensor_name: &str,
) -> io::Result<Vec<Q8_0Block>> {
    let mut output = Vec::new();

    output.try_reserve_exact(block_count).map_err(|_| {
        invalid_data(format!(
            "failed to allocate raw Q8_0 matrix storage: {tensor_name}"
        ))
    })?;

    let blocks_per_chunk = (READ_CHUNK_BYTES / Q8_0_BLOCK_BYTES).max(1);

    let chunk_capacity_bytes = blocks_per_chunk
        .checked_mul(Q8_0_BLOCK_BYTES)
        .ok_or_else(|| invalid_data(format!("Q8_0 read chunk overflow: {tensor_name}")))?;

    let mut buffer = vec![0_u8; chunk_capacity_bytes];
    let mut remaining = block_count;

    while remaining > 0 {
        let chunk_blocks = remaining.min(blocks_per_chunk);

        let chunk_bytes = chunk_blocks
            .checked_mul(Q8_0_BLOCK_BYTES)
            .ok_or_else(|| invalid_data(format!("Q8_0 read chunk overflow: {tensor_name}")))?;

        file.read_exact(&mut buffer[..chunk_bytes])?;

        for raw_block in buffer[..chunk_bytes].chunks_exact(Q8_0_BLOCK_BYTES) {
            let scale_f16_bits = u16::from_le_bytes([raw_block[0], raw_block[1]]);

            let mut values = [0_i8; Q8_0_BLOCK_SIZE];

            for (destination, source) in values.iter_mut().zip(&raw_block[2..2 + Q8_0_BLOCK_SIZE]) {
                *destination = i8::from_ne_bytes([*source]);
            }

            output.push(Q8_0Block::new(scale_f16_bits, values));
        }

        remaining -= chunk_blocks;
    }

    debug_assert_eq!(output.len(), block_count);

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
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::tensor::Tensor;

    static FILE_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_path() -> PathBuf {
        let id = FILE_ID.fetch_add(1, Ordering::Relaxed);

        std::env::temp_dir().join(format!(
            "magic-engine-raw-q8-0-{}-{id}.bin",
            std::process::id()
        ))
    }

    fn info(dimensions: Vec<u64>, data_offset: u64) -> GgufTensorInfo {
        GgufTensorInfo {
            name: "test.weight".to_string(),
            dimensions,
            ggml_type: GGML_TYPE_Q8_0,
            relative_offset: 0,
            data_offset,
        }
    }

    fn block(scale_f16_bits: u16, values: [i8; Q8_0_BLOCK_SIZE]) -> Q8_0Block {
        Q8_0Block::new(scale_f16_bits, values)
    }

    fn repeated_block(scale_f16_bits: u16, value: i8) -> Q8_0Block {
        block(scale_f16_bits, [value; Q8_0_BLOCK_SIZE])
    }

    fn write_payload(prefix_bytes: usize, blocks: &[Q8_0Block]) -> PathBuf {
        let path = temp_path();
        let mut file = File::create(&path).expect("failed to create temporary Q8_0 file");

        file.write_all(&vec![0_u8; prefix_bytes])
            .expect("failed to write prefix");

        for block in blocks {
            file.write_all(&block.scale_f16_bits().to_le_bytes())
                .expect("failed to write Q8_0 scale");

            for &value in block.values() {
                file.write_all(&value.to_ne_bytes())
                    .expect("failed to write Q8_0 value");
            }
        }

        path
    }

    #[test]
    fn reads_raw_q8_0_blocks_without_dequantizing() {
        let first_values =
            std::array::from_fn(|index| i8::try_from(index).expect("test index fits i8") - 16);

        let second_values =
            std::array::from_fn(|index| 15 - i8::try_from(index).expect("test index fits i8"));

        let blocks = [block(0x3800, first_values), block(0x3c00, second_values)];

        let path = write_payload(16, &blocks);
        let tensor_info = info(vec![32, 2], 16);

        let matrix = read_q8_0_matrix(&path, &tensor_info).expect("failed to read raw Q8_0 matrix");

        fs::remove_file(path).expect("failed to remove temporary file");

        assert_eq!(matrix.rows(), 2);
        assert_eq!(matrix.columns(), 32);
        assert_eq!(matrix.block_count(), 2);
        assert_eq!(matrix.storage_bytes(), 68);
        assert_eq!(matrix.logical_f32_bytes(), 256);

        assert_eq!(matrix.blocks()[0], blocks[0]);
        assert_eq!(matrix.blocks()[1], blocks[1]);
    }

    #[test]
    fn respects_tensor_data_offset_and_executes_directly() {
        let blocks = [
            repeated_block(0x3c00, 1), // 1.0
            repeated_block(0x4000, 1), // 2.0
        ];

        let path = write_payload(37, &blocks);
        let tensor_info = info(vec![32, 2], 37);

        let matrix =
            read_q8_0_matrix(&path, &tensor_info).expect("failed to read offset Q8_0 matrix");

        fs::remove_file(path).expect("failed to remove temporary file");

        let input = Tensor::new(&[32], vec![1.0; 32]);
        let output = matrix.matvec("test.weight", &input);

        assert_eq!(output.data, vec![32.0, 64.0]);
    }

    #[test]
    fn preserves_multiple_blocks_per_row() {
        let blocks = [
            repeated_block(0x3c00, 1), // row 0, first 32 = 1
            repeated_block(0x4000, 1), // row 0, next 32  = 2
            repeated_block(0x4200, 1), // row 1, first 32 = 3
            repeated_block(0x4400, 1), // row 1, next 32  = 4
        ];

        let path = write_payload(0, &blocks);
        let tensor_info = info(vec![64, 2], 0);

        let matrix =
            read_q8_0_matrix(&path, &tensor_info).expect("failed to read multi-block Q8_0 matrix");

        fs::remove_file(path).expect("failed to remove temporary file");

        let input = Tensor::new(&[64], vec![1.0; 64]);
        let output = matrix.matvec("test.weight", &input);

        assert_eq!(output.data, vec![96.0, 224.0]);
    }

    #[test]
    fn rejects_non_q8_0_tensor() {
        let mut tensor_info = info(vec![32, 1], 0);
        tensor_info.ggml_type = crate::loader::gguf::GGML_TYPE_F16;

        let error =
            validate_q8_0_matrix(&tensor_info).expect_err("non-Q8_0 tensor must be rejected");

        assert_eq!(error.kind(), io::ErrorKind::Unsupported);
    }

    #[test]
    fn rejects_non_matrix_tensor() {
        let tensor_info = info(vec![32], 0);

        let error =
            validate_q8_0_matrix(&tensor_info).expect_err("non-matrix tensor must be rejected");

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn rejects_non_block_aligned_input_width() {
        let tensor_info = info(vec![33, 2], 0);

        let error = validate_q8_0_matrix(&tensor_info)
            .expect_err("non-block-aligned Q8_0 matrix must be rejected");

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("divisible by 32"));
    }

    #[test]
    fn rejects_zero_sized_dimension() {
        let tensor_info = info(vec![32, 0], 0);

        let error = validate_q8_0_matrix(&tensor_info)
            .expect_err("zero-sized Q8_0 dimension must be rejected");

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn rejects_truncated_payload() {
        let path = temp_path();

        let mut file = File::create(&path).expect("failed to create truncated Q8_0 file");
        file.write_all(&[0_u8; Q8_0_BLOCK_BYTES - 1])
            .expect("failed to write truncated Q8_0 data");
        drop(file);

        let tensor_info = info(vec![32, 1], 0);

        let error =
            read_q8_0_matrix(&path, &tensor_info).expect_err("truncated Q8_0 data must fail");

        fs::remove_file(path).expect("failed to remove temporary file");

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("truncated"));
    }

    #[test]
    fn chunked_reader_preserves_blocks_across_chunk_boundaries() {
        let blocks_per_chunk = (READ_CHUNK_BYTES / Q8_0_BLOCK_BYTES).max(1);
        let block_count = blocks_per_chunk + 2;

        let blocks = (0..block_count)
            .map(|index| {
                let value = i8::try_from(index % 127).expect("test value fits i8");

                repeated_block(0x3c00, value)
            })
            .collect::<Vec<_>>();

        let columns = Q8_0_BLOCK_SIZE
            .checked_mul(block_count)
            .expect("test width overflow");

        let columns_u64 = u64::try_from(columns).expect("test width fits u64");

        let path = write_payload(0, &blocks);
        let tensor_info = info(vec![columns_u64, 1], 0);

        let matrix = read_q8_0_matrix(&path, &tensor_info).expect("chunked Q8_0 read failed");

        fs::remove_file(path).expect("failed to remove temporary file");

        assert_eq!(matrix.block_count(), block_count);
        assert_eq!(matrix.blocks().first(), blocks.first());
        assert_eq!(matrix.blocks().last(), blocks.last());
    }
}
