use crate::tensor::Tensor;
use crate::trace;
use crate::trace::byte_trace;

pub fn rmsnorm(name: &str, input: &Tensor, weight: &Tensor, epsilon: f32) -> Tensor {
    assert_eq!(input.shape.len(), 1, "rmsnorm input must be rank 1");
    assert_eq!(weight.shape.len(), 1, "rmsnorm weight must be rank 1");

    assert!(!input.data.is_empty(), "rmsnorm input must not be empty");

    assert_eq!(
        input.shape, weight.shape,
        "rmsnorm input and weight shapes must match"
    );

    assert!(
        epsilon.is_finite() && epsilon >= 0.0,
        "rmsnorm epsilon must be finite and non-negative"
    );

    /*
    RMSNorm:

        mean_square = sum(x[i]^2) / N

        scale =
            1 / sqrt(mean_square + epsilon)

        output[i] =
            input[i] * scale * weight[i]

    Every output element uses its corresponding weight element.

    Therefore the complete RMSNorm weight vector is
    mathematically required.
    */
    let weight_bytes = weight.bytes();

    trace::record(name, weight_bytes);

    let weight_bytes_u64 =
        u64::try_from(weight_bytes).expect("rmsnorm weight byte length does not fit u64");

    byte_trace::record(name, 0, weight_bytes_u64);

    let mean_square =
        input.data.iter().map(|value| value * value).sum::<f32>() / input.data.len() as f32;

    let scale = 1.0 / (mean_square + epsilon).sqrt();

    let output = input
        .data
        .iter()
        .zip(weight.data.iter())
        .map(|(input_value, weight_value)| input_value * scale * weight_value)
        .collect();

    Tensor::new(&input.shape, output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rmsnorm_normalizes_vector() {
        trace::init();
        byte_trace::init();

        let input = Tensor::new(&[2], vec![3.0, 4.0]);
        let weight = Tensor::new(&[2], vec![1.0, 1.0]);

        let output = rmsnorm("norm.weight", &input, &weight, 0.0);

        let mean_square = (9.0_f32 + 16.0_f32) / 2.0_f32;
        let scale = 1.0_f32 / mean_square.sqrt();

        assert_eq!(output.shape, vec![2]);

        assert!((output.data[0] - 3.0 * scale).abs() < 1e-6);
        assert!((output.data[1] - 4.0 * scale).abs() < 1e-6);
    }

    #[test]
    fn rmsnorm_applies_weight() {
        trace::init();
        byte_trace::init();

        let input = Tensor::new(&[2], vec![3.0, 4.0]);
        let weight = Tensor::new(&[2], vec![2.0, 0.5]);

        let output = rmsnorm("norm.weight", &input, &weight, 0.0);

        let mean_square = (9.0_f32 + 16.0_f32) / 2.0_f32;
        let scale = 1.0_f32 / mean_square.sqrt();

        assert!((output.data[0] - 3.0 * scale * 2.0).abs() < 1e-6);
        assert!((output.data[1] - 4.0 * scale * 0.5).abs() < 1e-6);
    }

    #[test]
    fn rmsnorm_epsilon_affects_normalization() {
        trace::init();
        byte_trace::init();

        let input = Tensor::new(&[2], vec![3.0, 4.0]);
        let weight = Tensor::new(&[2], vec![1.0, 1.0]);

        let epsilon = 1e-5;

        let output = rmsnorm("norm.weight", &input, &weight, epsilon);

        let mean_square = (9.0_f32 + 16.0_f32) / 2.0_f32;
        let scale = 1.0_f32 / (mean_square + epsilon).sqrt();

        assert!((output.data[0] - 3.0 * scale).abs() < 1e-6);
        assert!((output.data[1] - 4.0 * scale).abs() < 1e-6);
    }

    #[test]
    fn rmsnorm_traces_complete_weight_vector() {
        trace::init();
        byte_trace::init();

        let input = Tensor::new(&[3], vec![1.0, 2.0, 3.0]);
        let weight = Tensor::new(&[3], vec![1.0, 1.0, 1.0]);

        let _ = rmsnorm("layers.0.attn.norm.weight", &input, &weight, 1e-5);

        let events = byte_trace::events();

        assert_eq!(events.len(), 1);

        assert_eq!(events[0].tensor, "layers.0.attn.norm.weight");

        /*
        3 f32 values:

            3 * 4 = 12 bytes
        */
        assert_eq!(events[0].tensor_offset, 0);
        assert_eq!(events[0].bytes, 12);
        assert_eq!(events[0].end_offset(), 12);
    }

    #[test]
    fn repeated_rmsnorm_reuses_same_unique_weight_region() {
        trace::init();
        byte_trace::init();

        let input = Tensor::new(&[2], vec![1.0, 2.0]);
        let weight = Tensor::new(&[2], vec![1.0, 1.0]);

        let _ = rmsnorm("norm.weight", &input, &weight, 1e-5);
        let _ = rmsnorm("norm.weight", &input, &weight, 1e-5);
        let _ = rmsnorm("norm.weight", &input, &weight, 1e-5);

        /*
        Weight = 2 f32 = 8 bytes.

        Raw:
            3 accesses * 8 = 24 bytes

        Unique:
            same 8 bytes repeatedly
        */
        assert_eq!(byte_trace::event_count(), 3);
        assert_eq!(byte_trace::total_bytes(), 24);
        assert_eq!(byte_trace::unique_bytes(), 8);

        let regions = byte_trace::unique_regions();

        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].tensor, "norm.weight");
        assert_eq!(regions[0].tensor_offset, 0);
        assert_eq!(regions[0].bytes, 8);
    }

    #[test]
    #[should_panic(expected = "rmsnorm input must be rank 1")]
    fn rmsnorm_rejects_non_vector_input() {
        let input = Tensor::new(
            &[1, 2],
            vec![
                1.0, //
                2.0,
            ],
        );

        let weight = Tensor::new(&[2], vec![1.0, 1.0]);

        let _ = rmsnorm("norm.weight", &input, &weight, 1e-5);
    }

    #[test]
    #[should_panic(expected = "rmsnorm weight must be rank 1")]
    fn rmsnorm_rejects_non_vector_weight() {
        let input = Tensor::new(&[2], vec![1.0, 2.0]);

        let weight = Tensor::new(
            &[1, 2],
            vec![
                1.0, //
                1.0,
            ],
        );

        let _ = rmsnorm("norm.weight", &input, &weight, 1e-5);
    }

    #[test]
    #[should_panic(expected = "rmsnorm input and weight shapes must match")]
    fn rmsnorm_rejects_shape_mismatch() {
        let input = Tensor::new(&[2], vec![1.0, 2.0]);
        let weight = Tensor::new(&[3], vec![1.0, 1.0, 1.0]);

        let _ = rmsnorm("norm.weight", &input, &weight, 1e-5);
    }

    #[test]
    #[should_panic(expected = "rmsnorm epsilon must be finite and non-negative")]
    fn rmsnorm_rejects_negative_epsilon() {
        let input = Tensor::new(&[2], vec![1.0, 2.0]);
        let weight = Tensor::new(&[2], vec![1.0, 1.0]);

        let _ = rmsnorm("norm.weight", &input, &weight, -1.0);
    }
}
