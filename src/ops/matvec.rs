use rayon::prelude::*;

use crate::tensor::Tensor;
use crate::trace::{self, byte_trace};

/*
Do not parallelize tiny matrices.

The threshold is based on actual multiply count, not model names or
architecture assumptions. The smallest real SmolLM2 projection in the
current verified path is comfortably above this value, while toy/unit-test
matrices remain scalar.
*/
const PARALLEL_MATVEC_MIN_MULTIPLIES: usize = 32 * 1024;

/*
Keep several chunks available per worker so Rayon can balance uneven CPU
progress without turning every individual row into a scheduling task.
*/
const TARGET_TASKS_PER_WORKER: usize = 4;

pub fn matvec(name: &str, weights: &Tensor, input: &Tensor) -> Tensor {
    assert_eq!(
        weights.shape.len(),
        2,
        "matvec weights must be a 2D matrix, got shape {:?}",
        weights.shape
    );

    assert_eq!(
        input.shape.len(),
        1,
        "matvec input must be a 1D vector, got shape {:?}",
        input.shape
    );

    let rows = weights.shape[0];
    let columns = weights.shape[1];

    assert_eq!(
        input.shape[0], columns,
        "matvec input width mismatch: matrix columns={columns}, input width={}",
        input.shape[0]
    );

    let expected_elements = rows
        .checked_mul(columns)
        .expect("matvec matrix element count overflow");

    assert_eq!(
        weights.data.len(),
        expected_elements,
        "matvec weight data length does not match matrix shape"
    );

    /*
    Trace once for the logical matrix access, before work fans out.

    Tracing inside parallel row workers would change an observation event
    into N scheduler-dependent events and would corrupt the storage model.
    */
    let weight_bytes = weights.bytes();

    trace::record(name, weight_bytes);

    let traced_weight_bytes =
        u64::try_from(weight_bytes).expect("matvec weight byte count does not fit u64");

    byte_trace::record(name, 0, traced_weight_bytes);

    let multiplies = expected_elements;

    let output = if should_parallelize(rows, columns, multiplies) {
        parallel_matvec_data(weights, input, rows, columns)
    } else {
        scalar_matvec_data(weights, input, rows, columns)
    };

    Tensor::new(&[rows], output)
}

fn should_parallelize(rows: usize, columns: usize, multiplies: usize) -> bool {
    rows > 1
        && columns > 0
        && multiplies >= PARALLEL_MATVEC_MIN_MULTIPLIES
        && rayon::current_num_threads() > 1
}

fn scalar_matvec_data(weights: &Tensor, input: &Tensor, rows: usize, columns: usize) -> Vec<f32> {
    let mut output = Vec::with_capacity(rows);

    for row_index in 0..rows {
        let start = row_index
            .checked_mul(columns)
            .expect("matvec row offset overflow");
        let end = start.checked_add(columns).expect("matvec row end overflow");

        output.push(row_dot(&weights.data[start..end], &input.data));
    }

    output
}

fn parallel_matvec_data(weights: &Tensor, input: &Tensor, rows: usize, columns: usize) -> Vec<f32> {
    let minimum_rows_per_task = rows_per_task(rows);

    weights
        .data
        .par_chunks_exact(columns)
        .with_min_len(minimum_rows_per_task)
        .map(|row| row_dot(row, &input.data))
        .collect()
}

/*
Each row keeps the exact scalar accumulation order.

We deliberately do NOT use a parallel reduction inside a row. Parallel
floating-point reduction would reassociate additions and could perturb
logits even though the mathematics looks equivalent on paper.
*/
#[inline]
fn row_dot(row: &[f32], input: &[f32]) -> f32 {
    debug_assert_eq!(row.len(), input.len());

    let mut sum = 0.0_f32;

    for index in 0..row.len() {
        sum += row[index] * input[index];
    }

    sum
}

fn rows_per_task(rows: usize) -> usize {
    let workers = rayon::current_num_threads().max(1);
    let target_tasks = workers.saturating_mul(TARGET_TASKS_PER_WORKER).max(1);

    rows.div_ceil(target_tasks).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matvec_computes_correct_values() {
        let weights = Tensor::new(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let input = Tensor::new(&[2], vec![5.0, 6.0]);

        let output = matvec("dense.weight", &weights, &input);

        assert_eq!(output.shape, vec![2]);
        assert_eq!(output.data, vec![17.0, 39.0]);
    }

    #[test]
    fn identity_matrix_returns_same_vector() {
        let weights = Tensor::new(
            &[3, 3],
            vec![
                1.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, //
                0.0, 0.0, 1.0,
            ],
        );
        let input = Tensor::new(&[3], vec![2.0, -3.0, 4.5]);

        let output = matvec("identity.weight", &weights, &input);

        assert_eq!(output.data, input.data);
    }

    #[test]
    #[should_panic(expected = "matvec weights must be a 2D matrix")]
    fn matvec_rejects_non_matrix_weights() {
        let weights = Tensor::new(&[4], vec![1.0, 2.0, 3.0, 4.0]);
        let input = Tensor::new(&[2], vec![1.0, 2.0]);

        let _ = matvec("bad.weight", &weights, &input);
    }

    #[test]
    #[should_panic(expected = "matvec input must be a 1D vector")]
    fn matvec_rejects_non_vector_input() {
        let weights = Tensor::new(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let input = Tensor::new(&[1, 2], vec![1.0, 2.0]);

        let _ = matvec("bad.weight", &weights, &input);
    }

    #[test]
    #[should_panic(expected = "matvec input width mismatch")]
    fn matvec_rejects_wrong_input_width() {
        let weights = Tensor::new(&[2, 3], vec![1.0; 6]);
        let input = Tensor::new(&[2], vec![1.0, 2.0]);

        let _ = matvec("bad.weight", &weights, &input);
    }

    #[test]
    fn matvec_traces_complete_weight_matrix() {
        byte_trace::init();
        byte_trace::begin_token(0, 7);

        let weights = Tensor::new(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let input = Tensor::new(&[2], vec![5.0, 6.0]);

        let _ = matvec("dense.weight", &weights, &input);

        byte_trace::end_token();

        let regions = byte_trace::unique_regions_for_token(0);

        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].tensor, "dense.weight");
        assert_eq!(regions[0].tensor_offset, 0);
        assert_eq!(regions[0].bytes, 16);
    }

    #[test]
    fn repeated_matvec_reuses_same_unique_weight_region() {
        byte_trace::init();
        byte_trace::begin_token(0, 7);

        let weights = Tensor::new(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let input = Tensor::new(&[2], vec![5.0, 6.0]);

        let _ = matvec("dense.weight", &weights, &input);
        let _ = matvec("dense.weight", &weights, &input);

        byte_trace::end_token();

        let regions = byte_trace::unique_regions_for_token(0);

        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].tensor, "dense.weight");
        assert_eq!(regions[0].tensor_offset, 0);
        assert_eq!(regions[0].bytes, 16);
    }

    #[test]
    fn different_dense_weights_remain_separate_regions() {
        byte_trace::init();
        byte_trace::begin_token(0, 7);

        let first = Tensor::new(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let second = Tensor::new(&[2, 2], vec![4.0, 3.0, 2.0, 1.0]);
        let input = Tensor::new(&[2], vec![5.0, 6.0]);

        let _ = matvec("first.weight", &first, &input);
        let _ = matvec("second.weight", &second, &input);

        byte_trace::end_token();

        let regions = byte_trace::unique_regions_for_token(0);

        assert_eq!(regions.len(), 2);
        assert!(regions.iter().any(|region| region.tensor == "first.weight"));
        assert!(
            regions
                .iter()
                .any(|region| region.tensor == "second.weight")
        );
    }

    #[test]
    fn parallel_path_matches_scalar_path_bit_for_bit() {
        const ROWS: usize = 128;
        const COLUMNS: usize = 512;

        let data = (0..ROWS * COLUMNS)
            .map(|index| ((index % 97) as f32 - 48.0) / 97.0)
            .collect::<Vec<_>>();

        let input_data = (0..COLUMNS)
            .map(|index| ((index % 31) as f32 - 15.0) / 31.0)
            .collect::<Vec<_>>();

        let weights = Tensor::new(&[ROWS, COLUMNS], data);
        let input = Tensor::new(&[COLUMNS], input_data);

        let scalar = scalar_matvec_data(&weights, &input, ROWS, COLUMNS);
        let parallel = parallel_matvec_data(&weights, &input, ROWS, COLUMNS);

        assert_eq!(parallel, scalar);
    }

    #[test]
    fn real_sized_work_crosses_parallel_threshold() {
        let rows = 192;
        let columns = 576;
        let multiplies = rows * columns;

        assert!(multiplies >= PARALLEL_MATVEC_MIN_MULTIPLIES);
    }
}
