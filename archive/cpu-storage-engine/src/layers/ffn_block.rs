use crate::layers::ffn::Ffn;
use crate::ops;
use crate::tensor::Tensor;

pub struct FfnBlock {
    pub name: String,
    pub norm_weight: Tensor,
    pub norm_eps: f32,
    pub ffn: Ffn,
}

impl FfnBlock {
    pub fn new(name: impl Into<String>, norm_weight: Tensor, norm_eps: f32, ffn: Ffn) -> Self {
        Self {
            name: name.into(),
            norm_weight,
            norm_eps,
            ffn,
        }
    }

    pub fn forward(&self, input: &Tensor) -> Tensor {
        let norm_name = format!("{}.norm.weight", self.name);

        let normalized = ops::rmsnorm::rmsnorm(&norm_name, input, &self.norm_weight, self.norm_eps);

        let ffn_output = self.ffn.forward(&normalized);

        ops::add::add(input, &ffn_output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::linear::Linear;
    use crate::trace;

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());

        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
        }
    }

    #[test]
    fn ffn_block_forward_works() {
        trace::init();

        let gate = Linear::new(
            "block.ffn.gate",
            Tensor::new(&[2, 2], vec![1.0, 0.0, 0.0, 1.0]),
            None,
        );

        let up = Linear::new(
            "block.ffn.up",
            Tensor::new(&[2, 2], vec![1.0, 0.0, 0.0, 1.0]),
            None,
        );

        let down = Linear::new(
            "block.ffn.down",
            Tensor::new(&[2, 2], vec![1.0, 0.0, 0.0, 1.0]),
            None,
        );

        let ffn = Ffn::new(gate, up, down);

        let block = FfnBlock::new("block", Tensor::new(&[2], vec![1.0, 1.0]), 0.0, ffn);

        let input = Tensor::new(&[2], vec![1.0, 1.0]);

        let output = block.forward(&input);

        let silu_one = 1.0 / (1.0 + (-1.0_f32).exp());

        let expected_value = 1.0 + silu_one;

        assert_close(&output.data, &[expected_value, expected_value]);

        assert_eq!(trace::access_count(), 4);

        assert_eq!(trace::total_bytes(), 56);
    }
}
