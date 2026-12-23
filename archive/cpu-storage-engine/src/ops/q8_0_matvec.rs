use std::sync::OnceLock;

use rayon::prelude::*;

use crate::tensor::Tensor;
use crate::trace::{self, byte_trace};

#[cfg(target_arch = "x86")]
use std::arch::x86::{
    __m128i, __m256, _mm_loadu_si128, _mm_srli_si128, _mm256_cvtepi8_epi32, _mm256_cvtepi32_ps,
    _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps,
};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m128i, __m256, _mm_loadu_si128, _mm_srli_si128, _mm256_cvtepi8_epi32, _mm256_cvtepi32_ps,
    _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps,
};

pub const Q8_0_BLOCK_SIZE: usize = 32;
pub const Q8_0_BLOCK_BYTES: usize = 34;

const PARALLEL_Q8_0_MATVEC_MIN_MULTIPLIES: usize = 32 * 1024;
const TARGET_TASKS_PER_WORKER: usize = 4;
const SIMD_LANES: usize = 8;
const SIMD_VALUES_PER_LOAD: usize = 16;

static AVX2_AVAILABLE: OnceLock<bool> = OnceLock::new();

#[repr(C)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Q8_0Block {
    scale_f16_bits: u16,
    values: [i8; Q8_0_BLOCK_SIZE],
}

impl Q8_0Block {
    pub fn new(scale_f16_bits: u16, values: [i8; Q8_0_BLOCK_SIZE]) -> Self {
        Self {
            scale_f16_bits,
            values,
        }
    }

    pub fn scale_f16_bits(&self) -> u16 {
        self.scale_f16_bits
    }

    pub fn values(&self) -> &[i8; Q8_0_BLOCK_SIZE] {
        &self.values
    }

    #[inline]
    fn scale(&self) -> f32 {
        f16_bits_to_f32(self.scale_f16_bits)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Q8_0Matrix {
    rows: usize,
    columns: usize,
    blocks: Vec<Q8_0Block>,
}

impl Q8_0Matrix {
    pub fn new(rows: usize, columns: usize, blocks: Vec<Q8_0Block>) -> Self {
        assert!(rows > 0, "Q8_0 matrix must have at least one row");
        assert!(columns > 0, "Q8_0 matrix must have at least one column");
        assert_eq!(
            columns % Q8_0_BLOCK_SIZE,
            0,
            "Q8_0 matrix column count must be divisible by {Q8_0_BLOCK_SIZE}"
        );

        let blocks_per_row = columns / Q8_0_BLOCK_SIZE;

        let expected_blocks = rows
            .checked_mul(blocks_per_row)
            .expect("Q8_0 matrix block count overflow");

        assert_eq!(
            blocks.len(),
            expected_blocks,
            "Q8_0 matrix block count mismatch: expected {expected_blocks}, got {}",
            blocks.len()
        );

        Self {
            rows,
            columns,
            blocks,
        }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn columns(&self) -> usize {
        self.columns
    }

    pub fn blocks(&self) -> &[Q8_0Block] {
        &self.blocks
    }

    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    pub fn storage_bytes(&self) -> usize {
        self.blocks
            .len()
            .checked_mul(Q8_0_BLOCK_BYTES)
            .expect("Q8_0 storage byte count overflow")
    }

    pub fn logical_f32_bytes(&self) -> usize {
        self.rows
            .checked_mul(self.columns)
            .and_then(|elements| elements.checked_mul(std::mem::size_of::<f32>()))
            .expect("Q8_0 logical byte count overflow")
    }

    pub fn matvec(&self, name: &str, input: &Tensor) -> Tensor {
        assert_eq!(
            input.shape,
            vec![self.columns],
            "Q8_0 matvec input shape mismatch: expected [{}], got {:?}",
            self.columns,
            input.shape
        );

        let logical_bytes = self.logical_f32_bytes();

        trace::record(name, logical_bytes);

        let traced_logical_bytes =
            u64::try_from(logical_bytes).expect("Q8_0 logical byte count does not fit u64");

        byte_trace::record(name, 0, traced_logical_bytes);

        let multiplies = self
            .rows
            .checked_mul(self.columns)
            .expect("Q8_0 matvec multiply count overflow");

        let use_simd = avx2_available();

        let output = if should_parallelize(multiplies, self.rows) {
            self.parallel_matvec(input, use_simd)
        } else {
            self.scalar_matvec(input, use_simd)
        };

        Tensor::new(&[self.rows], output)
    }

    fn scalar_matvec(&self, input: &Tensor, use_simd: bool) -> Vec<f32> {
        let blocks_per_row = self.columns / Q8_0_BLOCK_SIZE;

        self.blocks
            .chunks_exact(blocks_per_row)
            .map(|row_blocks| row_dot_q8_0(row_blocks, &input.data, use_simd))
            .collect()
    }

    fn parallel_matvec(&self, input: &Tensor, use_simd: bool) -> Vec<f32> {
        let blocks_per_row = self.columns / Q8_0_BLOCK_SIZE;

        let worker_count = rayon::current_num_threads().max(1);

        let target_tasks = worker_count.saturating_mul(TARGET_TASKS_PER_WORKER).max(1);

        let minimum_rows_per_task = self.rows.div_ceil(target_tasks).max(1);

        self.blocks
            .par_chunks_exact(blocks_per_row)
            .with_min_len(minimum_rows_per_task)
            .map(|row_blocks| row_dot_q8_0(row_blocks, &input.data, use_simd))
            .collect()
    }
}

#[inline]
fn should_parallelize(multiplies: usize, rows: usize) -> bool {
    rows > 1
        && rayon::current_num_threads() > 1
        && multiplies >= PARALLEL_Q8_0_MATVEC_MIN_MULTIPLIES
}

#[inline]
fn row_dot_q8_0(blocks: &[Q8_0Block], input: &[f32], use_simd: bool) -> f32 {
    let expected_input = blocks
        .len()
        .checked_mul(Q8_0_BLOCK_SIZE)
        .expect("Q8_0 row width overflow");

    assert_eq!(input.len(), expected_input, "Q8_0 row/input width mismatch");

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if use_simd {
        /*
        SAFETY:
        - runtime feature detection confirmed AVX2 support.
        - every Q8_0 block contains exactly 32 i8 values.
        - input length is checked against block_count * 32 above.
        - loads are explicitly unaligned.
        */
        return unsafe { row_dot_q8_0_avx2(blocks, input) };
    }

    let _ = use_simd;

    row_dot_q8_0_scalar(blocks, input)
}

/*
Reference/portable implementation.

Its operation order defines the numerical contract:
    decoded = f32(q) * scale
    product = decoded * input
    sum += product

The SIMD implementation deliberately keeps those two multiplies separate,
does not use FMA, and adds products back to `sum` in original element order.
*/
#[inline]
fn row_dot_q8_0_scalar(blocks: &[Q8_0Block], input: &[f32]) -> f32 {
    let mut sum = 0.0_f32;
    let mut input_index = 0usize;

    for block in blocks {
        let scale = block.scale();

        for &quantized in block.values() {
            let decoded = f32::from(quantized) * scale;
            let product = decoded * input[input_index];

            sum += product;
            input_index += 1;
        }
    }

    sum
}

/*
AVX2 path:
- load 16 signed Q8 values at once,
- widen each 8-value half to i32,
- convert to f32,
- multiply by the block scale,
- multiply by input,
- store 8 products,
- accumulate products left-to-right.

We intentionally do not horizontally reduce the SIMD register. That would
change floating-point addition order and would break the real-GGUF
bit-for-bit certificate.
*/
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn row_dot_q8_0_avx2(blocks: &[Q8_0Block], input: &[f32]) -> f32 {
    let mut sum = 0.0_f32;
    let mut input_index = 0usize;
    let mut products = [0.0_f32; SIMD_LANES];

    for block in blocks {
        let scale = block.scale();
        let scale_vector = _mm256_set1_ps(scale);

        let values = block.values();

        unsafe {
            accumulate_q8_16_avx2(
                values.as_ptr(),
                input.as_ptr().add(input_index),
                scale_vector,
                &mut products,
                &mut sum,
            );

            accumulate_q8_16_avx2(
                values.as_ptr().add(SIMD_VALUES_PER_LOAD),
                input.as_ptr().add(input_index + SIMD_VALUES_PER_LOAD),
                scale_vector,
                &mut products,
                &mut sum,
            );
        }

        input_index += Q8_0_BLOCK_SIZE;
    }

    sum
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn accumulate_q8_16_avx2(
    values: *const i8,
    input: *const f32,
    scale_vector: __m256,
    products: &mut [f32; SIMD_LANES],
    sum: &mut f32,
) {
    let packed = unsafe { _mm_loadu_si128(values.cast::<__m128i>()) };

    let low_i32 = _mm256_cvtepi8_epi32(packed);
    let high_bytes = _mm_srli_si128::<8>(packed);
    let high_i32 = _mm256_cvtepi8_epi32(high_bytes);

    let low_f32 = _mm256_cvtepi32_ps(low_i32);
    let high_f32 = _mm256_cvtepi32_ps(high_i32);

    let low_decoded = _mm256_mul_ps(low_f32, scale_vector);
    let high_decoded = _mm256_mul_ps(high_f32, scale_vector);

    let low_input = unsafe { _mm256_loadu_ps(input) };
    let high_input = unsafe { _mm256_loadu_ps(input.add(SIMD_LANES)) };

    let low_products = _mm256_mul_ps(low_decoded, low_input);
    let high_products = _mm256_mul_ps(high_decoded, high_input);

    unsafe {
        _mm256_storeu_ps(products.as_mut_ptr(), low_products);
    }

    for &product in products.iter() {
        *sum += product;
    }

    unsafe {
        _mm256_storeu_ps(products.as_mut_ptr(), high_products);
    }

    for &product in products.iter() {
        *sum += product;
    }
}

#[inline]
fn avx2_available() -> bool {
    *AVX2_AVAILABLE.get_or_init(detect_avx2)
}

fn detect_avx2() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("avx2")
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

#[inline]
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 0x001f);
    let fraction = u32::from(bits & 0x03ff);

    let value_bits = match exponent {
        0 => {
            if fraction == 0 {
                sign
            } else {
                let mut mantissa = fraction;
                let mut exponent_adjustment = -14_i32;

                while mantissa & 0x0400 == 0 {
                    mantissa <<= 1;
                    exponent_adjustment -= 1;
                }

                mantissa &= 0x03ff;

                let f32_exponent = u32::try_from(exponent_adjustment + 127)
                    .expect("normalized F16 subnormal exponent must fit u32");

                sign | (f32_exponent << 23) | (mantissa << 13)
            }
        }

        0x1f => sign | 0x7f80_0000 | (fraction << 13),

        _ => {
            let f32_exponent = exponent + 112;

            sign | (f32_exponent << 23) | (fraction << 13)
        }
    };

    f32::from_bits(value_bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(scale_f16_bits: u16, value: i8) -> Q8_0Block {
        Q8_0Block::new(scale_f16_bits, [value; Q8_0_BLOCK_SIZE])
    }

    fn decode_matrix(matrix: &Q8_0Matrix) -> Tensor {
        let mut data = Vec::with_capacity(matrix.rows * matrix.columns);

        for block in matrix.blocks() {
            let scale = block.scale();

            for &quantized in block.values() {
                data.push(f32::from(quantized) * scale);
            }
        }

        Tensor::new(&[matrix.rows, matrix.columns], data)
    }

    fn dense_reference(weights: &Tensor, input: &Tensor) -> Tensor {
        let rows = weights.shape[0];
        let columns = weights.shape[1];

        let mut output = Vec::with_capacity(rows);

        for row_index in 0..rows {
            let row_start = row_index * columns;
            let row = &weights.data[row_start..row_start + columns];

            let mut sum = 0.0_f32;

            for (&weight, &input_value) in row.iter().zip(&input.data) {
                sum += weight * input_value;
            }

            output.push(sum);
        }

        Tensor::new(&[rows], output)
    }

    #[test]
    fn block_is_exactly_34_bytes() {
        assert_eq!(std::mem::size_of::<Q8_0Block>(), Q8_0_BLOCK_BYTES);
    }

    #[test]
    fn reports_q8_0_storage_and_logical_bytes() {
        let matrix = Q8_0Matrix::new(2, 32, vec![block(0x3c00, 1), block(0x3c00, 1)]);

        assert_eq!(matrix.block_count(), 2);
        assert_eq!(matrix.storage_bytes(), 68);
        assert_eq!(matrix.logical_f32_bytes(), 256);
    }

    #[test]
    fn q8_0_matvec_computes_expected_value() {
        let matrix = Q8_0Matrix::new(1, 32, vec![block(0x3c00, 2)]);

        let input = Tensor::new(&[32], vec![1.0; 32]);

        let output = matrix.matvec("test.weight", &input);

        assert_eq!(output.shape, vec![1]);
        assert_eq!(output.data, vec![64.0]);
    }

    #[test]
    fn fused_q8_0_matches_decode_then_dense_bit_for_bit() {
        let first_values =
            std::array::from_fn(|index| i8::try_from(index).expect("test index fits i8") - 16);

        let second_values =
            std::array::from_fn(|index| 15 - i8::try_from(index).expect("test index fits i8"));

        let matrix = Q8_0Matrix::new(
            2,
            32,
            vec![
                Q8_0Block::new(0x3800, first_values),
                Q8_0Block::new(0x3400, second_values),
            ],
        );

        let input = Tensor::new(
            &[32],
            (0..32)
                .map(|index| {
                    let index = u16::try_from(index + 1).expect("test index fits u16");
                    f32::from(index) / 7.0
                })
                .collect(),
        );

        let fused = matrix.matvec("test.weight", &input);
        let decoded = decode_matrix(&matrix);
        let reference = dense_reference(&decoded, &input);

        assert_eq!(fused.data, reference.data);
    }

    #[test]
    fn portable_scalar_path_matches_reference_bit_for_bit() {
        let values =
            std::array::from_fn(|index| i8::try_from(index).expect("test index fits i8") - 16);

        let blocks = vec![
            Q8_0Block::new(0x3800, values),
            Q8_0Block::new(0x3400, values),
        ];

        let input = (0..64)
            .map(|index| {
                let centered = index % 29 - 14;
                centered as f32 / 11.0
            })
            .collect::<Vec<_>>();

        let expected = row_dot_q8_0_scalar(&blocks, &input);
        let actual = row_dot_q8_0(&blocks, &input, false);

        assert_eq!(actual.to_bits(), expected.to_bits());
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn avx2_path_matches_scalar_bit_for_bit_when_available() {
        if !avx2_available() {
            return;
        }

        let first_values =
            std::array::from_fn(|index| i8::try_from(index).expect("test index fits i8") - 16);

        let second_values =
            std::array::from_fn(|index| 15 - i8::try_from(index).expect("test index fits i8"));

        let blocks = vec![
            Q8_0Block::new(0x3800, first_values),
            Q8_0Block::new(0x3400, second_values),
        ];

        let input = (0..64)
            .map(|index| {
                let centered = index % 31 - 15;
                centered as f32 / 13.0
            })
            .collect::<Vec<_>>();

        let scalar = row_dot_q8_0_scalar(&blocks, &input);
        let simd = unsafe { row_dot_q8_0_avx2(&blocks, &input) };

        assert_eq!(simd.to_bits(), scalar.to_bits());
    }

    #[test]
    fn supports_multiple_blocks_per_row_without_reordering() {
        let matrix = Q8_0Matrix::new(
            1,
            64,
            vec![
                block(0x3c00, 1), // 1.0
                block(0x4000, 1), // 2.0
            ],
        );

        let input = Tensor::new(&[64], vec![1.0; 64]);

        let output = matrix.matvec("test.weight", &input);

        assert_eq!(output.data, vec![96.0]);
    }

    #[test]
    #[should_panic(expected = "column count must be divisible")]
    fn rejects_non_block_aligned_columns() {
        let _ = Q8_0Matrix::new(1, 33, vec![]);
    }

    #[test]
    #[should_panic(expected = "block count mismatch")]
    fn rejects_wrong_block_count() {
        let _ = Q8_0Matrix::new(2, 32, vec![block(0x3c00, 1)]);
    }

    #[test]
    #[should_panic(expected = "input shape mismatch")]
    fn rejects_wrong_input_width() {
        let matrix = Q8_0Matrix::new(1, 32, vec![block(0x3c00, 1)]);

        let input = Tensor::new(&[31], vec![1.0; 31]);

        let _ = matrix.matvec("test.weight", &input);
    }

    #[test]
    fn f16_scale_conversion_handles_core_cases() {
        assert_eq!(f16_bits_to_f32(0x0000), 0.0);
        assert_eq!(f16_bits_to_f32(0x8000).to_bits(), (-0.0_f32).to_bits());
        assert_eq!(f16_bits_to_f32(0x3c00), 1.0);
        assert_eq!(f16_bits_to_f32(0xc000), -2.0);
        assert_eq!(f16_bits_to_f32(0x7c00), f32::INFINITY);
        assert!(f16_bits_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn real_gguf_q8_0_matches_decoded_f32_when_requested() {
        use std::path::PathBuf;

        use crate::loader::gguf::{GGML_TYPE_Q8_0, read_tensor, scan_gguf};
        use crate::loader::gguf_q8_0::read_q8_0_matrix;

        let Some(model_path) = std::env::var_os("MAGIC_Q8_VERIFY_MODEL") else {
            // Normal test runs do not require a local model file.
            return;
        };

        let model_path = PathBuf::from(model_path);
        let index = scan_gguf(&model_path).expect("failed to scan verification GGUF");

        const CANDIDATES: [&str; 7] = [
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
            "blk.0.attn_output.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
        ];

        let mut compared = 0usize;

        for tensor_name in CANDIDATES {
            let Some(info) = index.tensor(tensor_name) else {
                continue;
            };

            if info.ggml_type != GGML_TYPE_Q8_0 {
                continue;
            }

            let packed =
                read_q8_0_matrix(&model_path, info).expect("failed to read packed Q8_0 matrix");

            let decoded =
                read_tensor(&model_path, info).expect("failed to decode Q8_0 matrix to F32");

            assert_eq!(
                decoded.shape,
                vec![packed.rows(), packed.columns()],
                "decoded shape mismatch for {tensor_name}"
            );

            let input = Tensor::new(
                &[packed.columns()],
                (0..packed.columns())
                    .map(|index| {
                        let centered =
                            i32::try_from(index % 257).expect("verification index fits i32") - 128;

                        centered as f32 / 127.0
                    })
                    .collect(),
            );

            let fused = packed.matvec(tensor_name, &input);
            let reference = dense_reference(&decoded, &input);

            assert_eq!(
                fused.shape, reference.shape,
                "output shape mismatch for {tensor_name}"
            );

            for (output_index, (&actual, &expected)) in
                fused.data.iter().zip(&reference.data).enumerate()
            {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "Q8_0 fused/decode mismatch in {tensor_name} at output {output_index}: \
                     fused={actual:?}, decoded_f32={expected:?}"
                );
            }

            compared += 1;
        }

        assert!(
            compared > 0,
            "verification model contained none of the expected block-0 Q8_0 matrices"
        );

        eprintln!("verified {compared} real GGUF Q8_0 matrices bit-for-bit");
    }
}
