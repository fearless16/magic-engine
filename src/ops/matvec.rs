use crate::tensor::Tensor;
use crate::trace;
use crate::trace::byte_trace;

pub fn matvec(name: &str, weights: &Tensor, input: &Tensor) -> Tensor {
    assert_eq!(weights.shape.len(), 2, "matvec weights must be rank 2");
    assert_eq!(input.shape.len(), 1, "matvec input must be rank 1");

    let rows = weights.shape[0];
    let cols = weights.shape[1];

    assert_eq!(
        input.shape[0], cols,
        "matvec input width must match matrix column count"
    );

    /*
    Dense matrix-vector multiplication:

        y = W * x

    Every output row depends on every value in that row of W.

    Since every output row is produced, the complete matrix W is
    mathematically required for this operation.

    Example:

        W = [2, 2] f32
        elements = 4
        bytes = 16

    Required logical tensor region:

        0..16
    */
    let weight_bytes = weights.bytes();

    trace::record(name, weight_bytes);

    let weight_bytes_u64 =
        u64::try_from(weight_bytes).expect("matvec weight byte length does not fit u64");

    byte_trace::record(name, 0, weight_bytes_u64);

    let mut output = Vec::with_capacity(rows);

    for row in 0..rows {
        let row_start = row.checked_mul(cols).expect("matvec row offset overflow");

        let row_end = row_start
            .checked_add(cols)
            .expect("matvec row end overflow");

        let row_data = &weights.data[row_start..row_end];

        let value = row_data
            .iter()
            .zip(input.data.iter())
            .map(|(weight, input_value)| weight * input_value)
            .sum();

        output.push(value);
    }

    Tensor::new(&[rows], output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matvec_computes_correct_values() {
        trace::init();
        byte_trace::init();

        let weights = Tensor::new(
            &[2, 2],
            vec![
                1.0, 2.0, //
                3.0, 4.0,
            ],
        );

        let input = Tensor::new(&[2], vec![5.0, 6.0]);

        let output = matvec("test.weight", &weights, &input);

        assert_eq!(output.shape, vec![2]);
        assert_eq!(output.data, vec![17.0, 39.0]);
    }

    #[test]
    fn identity_matrix_returns_same_vector() {
        trace::init();
        byte_trace::init();

        let weights = Tensor::new(
            &[2, 2],
            vec![
                1.0, 0.0, //
                0.0, 1.0,
            ],
        );

        let input = Tensor::new(&[2], vec![7.0, -3.0]);

        let output = matvec("identity.weight", &weights, &input);

        assert_eq!(output.shape, vec![2]);
        assert_eq!(output.data, vec![7.0, -3.0]);
    }

    #[test]
    fn matvec_traces_complete_weight_matrix() {
        trace::init();
        byte_trace::init();

        let weights = Tensor::new(
            &[2, 3],
            vec![
                1.0, 2.0, 3.0, //
                4.0, 5.0, 6.0,
            ],
        );

        let input = Tensor::new(&[3], vec![1.0, 1.0, 1.0]);

        let _ = matvec("dense.weight", &weights, &input);

        let events = byte_trace::events();

        assert_eq!(events.len(), 1);
        assert_eq!(events[0].tensor, "dense.weight");

        /*
        2 * 3 f32 values = 6 * 4 = 24 bytes.
        */
        assert_eq!(events[0].tensor_offset, 0);
        assert_eq!(events[0].bytes, 24);
        assert_eq!(events[0].end_offset(), 24);
    }

    #[test]
    fn repeated_matvec_reuses_same_unique_weight_region() {
        trace::init();
        byte_trace::init();

        let weights = Tensor::new(
            &[2, 2],
            vec![
                1.0, 2.0, //
                3.0, 4.0,
            ],
        );

        let input = Tensor::new(&[2], vec![1.0, 1.0]);

        let _ = matvec("dense.weight", &weights, &input);
        let _ = matvec("dense.weight", &weights, &input);
        let _ = matvec("dense.weight", &weights, &input);

        /*
        Matrix is 16 bytes.

        Three executions mathematically consume 48 bytes total,
        but only 16 unique model bytes are involved.
        */
        assert_eq!(byte_trace::event_count(), 3);
        assert_eq!(byte_trace::total_bytes(), 48);
        assert_eq!(byte_trace::unique_bytes(), 16);

        let regions = byte_trace::unique_regions();

        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].tensor, "dense.weight");
        assert_eq!(regions[0].tensor_offset, 0);
        assert_eq!(regions[0].bytes, 16);
    }

    #[test]
    fn different_dense_weights_remain_separate_regions() {
        trace::init();
        byte_trace::init();

        let weights_a = Tensor::new(
            &[2, 2],
            vec![
                1.0, 0.0, //
                0.0, 1.0,
            ],
        );

        let weights_b = Tensor::new(
            &[2, 2],
            vec![
                2.0, 0.0, //
                0.0, 2.0,
            ],
        );

        let input = Tensor::new(&[2], vec![1.0, 2.0]);

        let _ = matvec("a.weight", &weights_a, &input);
        let _ = matvec("b.weight", &weights_b, &input);

        let regions = byte_trace::unique_regions();

        assert_eq!(regions.len(), 2);
        assert_eq!(byte_trace::unique_bytes(), 32);

        assert_eq!(regions[0].tensor, "a.weight");
        assert_eq!(regions[0].tensor_offset, 0);
        assert_eq!(regions[0].bytes, 16);

        assert_eq!(regions[1].tensor, "b.weight");
        assert_eq!(regions[1].tensor_offset, 0);
        assert_eq!(regions[1].bytes, 16);
    }

    #[test]
    #[should_panic(expected = "matvec weights must be rank 2")]
    fn matvec_rejects_non_matrix_weights() {
        let weights = Tensor::new(&[2], vec![1.0, 2.0]);
        let input = Tensor::new(&[2], vec![1.0, 2.0]);

        let _ = matvec("bad.weight", &weights, &input);
    }

    #[test]
    #[should_panic(expected = "matvec input must be rank 1")]
    fn matvec_rejects_non_vector_input() {
        let weights = Tensor::new(
            &[2, 2],
            vec![
                1.0, 0.0, //
                0.0, 1.0,
            ],
        );

        let input = Tensor::new(
            &[1, 2],
            vec![
                1.0, //
                2.0,
            ],
        );

        let _ = matvec("bad.weight", &weights, &input);
    }

    #[test]
    #[should_panic(expected = "matvec input width must match matrix column count")]
    fn matvec_rejects_wrong_input_width() {
        let weights = Tensor::new(
            &[2, 3],
            vec![
                1.0, 2.0, 3.0, //
                4.0, 5.0, 6.0,
            ],
        );

        let input = Tensor::new(&[2], vec![1.0, 2.0]);

        let _ = matvec("bad.weight", &weights, &input);
    }
}
