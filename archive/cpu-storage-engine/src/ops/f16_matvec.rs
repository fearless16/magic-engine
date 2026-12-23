use std::sync::OnceLock;

use rayon::prelude::*;

use crate::tensor::Tensor;
use crate::trace::{self, byte_trace};

#[cfg(target_arch = "x86")]
use std::arch::x86::{
    __m128i, _mm_loadu_si128, _mm256_cvtph_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_storeu_ps,
};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m128i, _mm_loadu_si128, _mm256_cvtph_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_storeu_ps,
};

const PARALLEL_F16_MATVEC_MIN_MULTIPLIES: usize = 32 * 1024;
const TARGET_TASKS_PER_WORKER: usize = 4;
const SIMD_LANES: usize = 8;

static F16C_AVX_AVAILABLE: OnceLock<bool> = OnceLock::new();

/*
A dense matrix whose storage stays in IEEE-754 binary16 form.

Important:
- `data` stores the original 16-bit values, not decoded f32 values.
- shape follows magic-engine order: [rows, columns].
- decoding happens only while a row is being consumed by matvec.
- on x86/x86_64, AVX + F16C decode/multiply 8 values at a time when available.

The SIMD path deliberately preserves the scalar accumulation order:
products are computed in vector lanes, stored to a small local array, then
added left-to-right. We do not use FMA or a horizontal SIMD reduction here.

That keeps the current numerical contract while removing the expensive
software binary16 decode from the hot loop.
*/
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct F16Matrix {
    rows: usize,
    columns: usize,
    data: Vec<u16>,
}

impl F16Matrix {
    pub fn new(rows: usize, columns: usize, data: Vec<u16>) -> Self {
        assert!(rows > 0, "F16 matrix row count must be greater than zero");
        assert!(
            columns > 0,
            "F16 matrix column count must be greater than zero"
        );

        let expected_elements = rows
            .checked_mul(columns)
            .expect("F16 matrix element count overflow");

        assert_eq!(
            data.len(),
            expected_elements,
            "F16 matrix data length does not match shape"
        );

        Self {
            rows,
            columns,
            data,
        }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn columns(&self) -> usize {
        self.columns
    }

    pub fn element_count(&self) -> usize {
        self.data.len()
    }

    pub fn storage_bytes(&self) -> usize {
        self.data
            .len()
            .checked_mul(size_of::<u16>())
            .expect("F16 matrix storage byte count overflow")
    }

    pub fn logical_f32_bytes(&self) -> usize {
        self.data
            .len()
            .checked_mul(size_of::<f32>())
            .expect("F16 matrix logical byte count overflow")
    }

    pub fn matvec(&self, name: &str, input: &Tensor) -> Tensor {
        assert_eq!(
            input.shape.len(),
            1,
            "F16 matvec input must be a 1D vector, got shape {:?}",
            input.shape
        );

        assert_eq!(
            input.shape[0], self.columns,
            "F16 matvec input width mismatch: matrix columns={}, input width={}",
            self.columns, input.shape[0]
        );

        let logical_bytes = self.logical_f32_bytes();

        trace::record(name, logical_bytes);

        let traced_logical_bytes =
            u64::try_from(logical_bytes).expect("F16 matvec logical byte count does not fit u64");

        byte_trace::record(name, 0, traced_logical_bytes);

        let multiplies = self.element_count();
        let use_simd = f16c_avx_available();

        let output = if should_parallelize(self.rows, self.columns, multiplies) {
            parallel_matvec_data(&self.data, self.rows, self.columns, &input.data, use_simd)
        } else {
            scalar_matvec_data(&self.data, self.rows, self.columns, &input.data, use_simd)
        };

        Tensor::new(&[self.rows], output)
    }
}

fn should_parallelize(rows: usize, columns: usize, multiplies: usize) -> bool {
    rows > 1
        && columns > 0
        && multiplies >= PARALLEL_F16_MATVEC_MIN_MULTIPLIES
        && rayon::current_num_threads() > 1
}

fn scalar_matvec_data(
    weights: &[u16],
    rows: usize,
    columns: usize,
    input: &[f32],
    use_simd: bool,
) -> Vec<f32> {
    debug_assert_eq!(weights.len(), rows * columns);
    debug_assert_eq!(input.len(), columns);

    let mut output = Vec::with_capacity(rows);

    for row_index in 0..rows {
        let start = row_index
            .checked_mul(columns)
            .expect("F16 matvec row offset overflow");

        let end = start
            .checked_add(columns)
            .expect("F16 matvec row end overflow");

        output.push(row_dot_f16(&weights[start..end], input, use_simd));
    }

    output
}

fn parallel_matvec_data(
    weights: &[u16],
    rows: usize,
    columns: usize,
    input: &[f32],
    use_simd: bool,
) -> Vec<f32> {
    debug_assert_eq!(weights.len(), rows * columns);
    debug_assert_eq!(input.len(), columns);

    let minimum_rows_per_task = rows_per_task(rows);

    weights
        .par_chunks_exact(columns)
        .with_min_len(minimum_rows_per_task)
        .map(|row| row_dot_f16(row, input, use_simd))
        .collect()
}

#[inline]
fn row_dot_f16(row: &[u16], input: &[f32], use_simd: bool) -> f32 {
    debug_assert_eq!(row.len(), input.len());

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if use_simd {
        /*
        SAFETY:
        - runtime feature detection has confirmed AVX + F16C support.
        - row/input have equal lengths.
        - the SIMD loop only loads complete groups of 8 elements.
        - all loads/stores are explicitly unaligned variants.
        */
        return unsafe { row_dot_f16_f16c_avx(row, input) };
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let _ = use_simd;

    row_dot_f16_scalar(row, input)
}

/*
Reference path and tail path.

The accumulation order here defines the numerical contract that the SIMD
path preserves.
*/
#[inline]
fn row_dot_f16_scalar(row: &[u16], input: &[f32]) -> f32 {
    debug_assert_eq!(row.len(), input.len());

    let mut sum = 0.0_f32;

    for index in 0..row.len() {
        sum += f16_bits_to_f32(row[index]) * input[index];
    }

    sum
}

/*
8-wide hardware binary16 decode + multiply.

Important: no horizontal vector reduction and no FMA. Products are added
to `sum` in exactly the same element order as the scalar implementation.
*/
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx,f16c")]
unsafe fn row_dot_f16_f16c_avx(row: &[u16], input: &[f32]) -> f32 {
    debug_assert_eq!(row.len(), input.len());

    let simd_end = row.len() - (row.len() % SIMD_LANES);
    let mut sum = 0.0_f32;
    let mut index = 0usize;
    let mut products = [0.0_f32; SIMD_LANES];

    while index < simd_end {
        let packed = unsafe { _mm_loadu_si128(row.as_ptr().add(index).cast::<__m128i>()) };

        let decoded = _mm256_cvtph_ps(packed);

        let input_values = unsafe { _mm256_loadu_ps(input.as_ptr().add(index)) };

        let product_values = _mm256_mul_ps(decoded, input_values);

        unsafe {
            _mm256_storeu_ps(products.as_mut_ptr(), product_values);
        }

        for product in products {
            sum += product;
        }

        index += SIMD_LANES;
    }

    while index < row.len() {
        sum += f16_bits_to_f32(row[index]) * input[index];
        index += 1;
    }

    sum
}

#[inline]
fn f16c_avx_available() -> bool {
    *F16C_AVX_AVAILABLE.get_or_init(detect_f16c_avx)
}

fn detect_f16c_avx() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("avx") && std::is_x86_feature_detected!("f16c")
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

fn rows_per_task(rows: usize) -> usize {
    let workers = rayon::current_num_threads().max(1);
    let target_tasks = workers.saturating_mul(TARGET_TASKS_PER_WORKER).max(1);

    rows.div_ceil(target_tasks).max(1)
}

/*
IEEE-754 binary16 -> binary32.

This remains the portable fallback and tail conversion path.
Finite F16 values convert exactly to F32.
*/
#[inline]
pub(crate) fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 0x001f);
    let fraction = u32::from(bits & 0x03ff);

    let f32_bits = match exponent {
        0 => {
            if fraction == 0 {
                sign
            } else {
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

        0x1f => {
            if fraction == 0 {
                sign | 0x7f80_0000
            } else {
                sign | 0x7f80_0000 | (fraction << 13) | 0x0040_0000
            }
        }

        _ => {
            let f32_exponent = exponent + 112;

            sign | (f32_exponent << 23) | (fraction << 13)
        }
    };

    f32::from_bits(f32_bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_conversion_matches_known_values() {
        assert_eq!(f16_bits_to_f32(0x3c00), 1.0);
        assert_eq!(f16_bits_to_f32(0xc000), -2.0);
        assert_eq!(f16_bits_to_f32(0x3800), 0.5);
        assert_eq!(f16_bits_to_f32(0x7bff), 65_504.0);
        assert_eq!(f16_bits_to_f32(0x0400), 2_f32.powi(-14));
        assert_eq!(f16_bits_to_f32(0x0001), 2_f32.powi(-24));
    }

    #[test]
    fn f16_conversion_preserves_signed_zero() {
        assert_eq!(f16_bits_to_f32(0x0000).to_bits(), 0x0000_0000);
        assert_eq!(f16_bits_to_f32(0x8000).to_bits(), 0x8000_0000);
    }

    #[test]
    fn f16_conversion_handles_infinity_and_nan() {
        assert_eq!(f16_bits_to_f32(0x7c00), f32::INFINITY);
        assert_eq!(f16_bits_to_f32(0xfc00), f32::NEG_INFINITY);

        assert!(f16_bits_to_f32(0x7e00).is_nan());
        assert!(f16_bits_to_f32(0xfe00).is_nan());
    }

    #[test]
    fn matrix_reports_half_the_physical_bytes_of_f32_logical_bytes() {
        let matrix = F16Matrix::new(2, 3, vec![0x3c00; 6]);

        assert_eq!(matrix.element_count(), 6);
        assert_eq!(matrix.storage_bytes(), 12);
        assert_eq!(matrix.logical_f32_bytes(), 24);
    }

    #[test]
    fn f16_matvec_computes_expected_values() {
        let weights = F16Matrix::new(
            2,
            2,
            vec![
                0x3c00, // 1
                0x4000, // 2
                0x4200, // 3
                0x4400, // 4
            ],
        );

        let input = Tensor::new(&[2], vec![5.0, 6.0]);

        let output = weights.matvec("dense.weight", &input);

        assert_eq!(output.shape, vec![2]);
        assert_eq!(output.data, vec![17.0, 39.0]);
    }

    #[test]
    fn direct_f16_matvec_matches_decode_then_f32_matvec_bit_for_bit() {
        const ROWS: usize = 128;
        const COLUMNS: usize = 512;

        const VALUES: [u16; 12] = [
            0x0000, 0x3c00, 0xbc00, 0x3800, 0xb800, 0x4000, 0xc000, 0x3400, 0xb400, 0x4200, 0xc200,
            0x2e66,
        ];

        let encoded = (0..ROWS * COLUMNS)
            .map(|index| VALUES[index % VALUES.len()])
            .collect::<Vec<_>>();

        let decoded = encoded
            .iter()
            .copied()
            .map(f16_bits_to_f32)
            .collect::<Vec<_>>();

        let input = (0..COLUMNS)
            .map(|index| ((index % 31) as f32 - 15.0) / 31.0)
            .collect::<Vec<_>>();

        let direct = parallel_matvec_data(&encoded, ROWS, COLUMNS, &input, f16c_avx_available());

        let mut baseline = Vec::with_capacity(ROWS);

        for row_index in 0..ROWS {
            let start = row_index * COLUMNS;
            let end = start + COLUMNS;
            let row = &decoded[start..end];

            let mut sum = 0.0_f32;

            for index in 0..COLUMNS {
                sum += row[index] * input[index];
            }

            baseline.push(sum);
        }

        assert_eq!(direct, baseline);
    }

    #[test]
    fn portable_scalar_path_matches_baseline_bit_for_bit() {
        const COLUMNS: usize = 513;

        const VALUES: [u16; 8] = [
            0x3c00, 0xbc00, 0x3800, 0xb800, 0x4000, 0xc000, 0x3400, 0xb400,
        ];

        let row = (0..COLUMNS)
            .map(|index| VALUES[index % VALUES.len()])
            .collect::<Vec<_>>();

        let input = (0..COLUMNS)
            .map(|index| ((index % 19) as f32 - 9.0) / 13.0)
            .collect::<Vec<_>>();

        let expected = row_dot_f16_scalar(&row, &input);
        let actual = row_dot_f16(&row, &input, false);

        assert_eq!(actual.to_bits(), expected.to_bits());
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn f16c_avx_path_matches_scalar_bit_for_bit_when_available() {
        if !f16c_avx_available() {
            return;
        }

        const COLUMNS: usize = 521;

        const VALUES: [u16; 10] = [
            0x0000, 0x3c00, 0xbc00, 0x3800, 0xb800, 0x4000, 0xc000, 0x3400, 0xb400, 0x2e66,
        ];

        let row = (0..COLUMNS)
            .map(|index| VALUES[index % VALUES.len()])
            .collect::<Vec<_>>();

        let input = (0..COLUMNS)
            .map(|index| ((index % 23) as f32 - 11.0) / 17.0)
            .collect::<Vec<_>>();

        let scalar = row_dot_f16_scalar(&row, &input);

        let simd = unsafe { row_dot_f16_f16c_avx(&row, &input) };

        assert_eq!(simd.to_bits(), scalar.to_bits());
    }

    #[test]
    fn trace_remains_logical_f32_size() {
        byte_trace::init();
        byte_trace::begin_token(0, 7);

        let weights = F16Matrix::new(2, 2, vec![0x3c00; 4]);
        let input = Tensor::new(&[2], vec![1.0, 1.0]);

        let _ = weights.matvec("dense.weight", &input);

        byte_trace::end_token();

        let regions = byte_trace::unique_regions_for_token(0);

        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].tensor, "dense.weight");
        assert_eq!(regions[0].tensor_offset, 0);
        assert_eq!(regions[0].bytes, 16);

        assert_eq!(weights.storage_bytes(), 8);
    }

    #[test]
    #[should_panic(expected = "F16 matrix data length does not match shape")]
    fn matrix_rejects_wrong_data_length() {
        let _ = F16Matrix::new(2, 2, vec![0x3c00; 3]);
    }

    #[test]
    #[should_panic(expected = "F16 matvec input width mismatch")]
    fn matvec_rejects_wrong_input_width() {
        let weights = F16Matrix::new(2, 2, vec![0x3c00; 4]);
        let input = Tensor::new(&[3], vec![1.0, 2.0, 3.0]);

        let _ = weights.matvec("dense.weight", &input);
    }
}
