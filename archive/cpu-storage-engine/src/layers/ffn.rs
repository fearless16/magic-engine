use crate::layers::linear::Linear;
use crate::ops;
use crate::tensor::Tensor;

pub struct Ffn {
    pub gate: Linear,
    pub up: Linear,
    pub down: Linear,
}

impl Ffn {
    pub fn new(gate: Linear, up: Linear, down: Linear) -> Self {
        Self { gate, up, down }
    }

    pub fn forward(&self, input: &Tensor) -> Tensor {
        let gate_output = self.gate.forward(input);

        let gate_activated = ops::silu::silu(&gate_output);

        let up_output = self.up.forward(input);

        let gated = ops::mul::mul(&gate_activated, &up_output);

        self.down.forward(&gated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());

        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
        }
    }

    #[test]
    fn ffn_forward_works() {
        let gate = Linear::new(
            "ffn.gate",
            Tensor::new(&[2, 2], vec![1.0, 0.0, 0.0, 1.0]),
            None,
        );

        let up = Linear::new(
            "ffn.up",
            Tensor::new(&[2, 2], vec![1.0, 0.0, 0.0, 1.0]),
            None,
        );

        let down = Linear::new(
            "ffn.down",
            Tensor::new(&[2, 2], vec![1.0, 0.0, 0.0, 1.0]),
            None,
        );

        let ffn = Ffn::new(gate, up, down);

        let input = Tensor::new(&[2], vec![1.0, 2.0]);

        let output = ffn.forward(&input);

        let expected = [
            1.0 * (1.0 / (1.0 + (-1.0_f32).exp())),
            2.0 * (2.0 / (1.0 + (-2.0_f32).exp())),
        ];

        assert_close(&output.data, &expected);
    }
}
