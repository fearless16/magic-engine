use crate::ops::matvec;
use crate::tensor::Tensor;

pub struct Linear {
    pub name: String,
    pub weight: Tensor,
    pub bias: Option<Tensor>,
}

impl Linear {
    pub fn new(name: impl Into<String>, weight: Tensor, bias: Option<Tensor>) -> Self {
        Self {
            name: name.into(),
            weight,
            bias,
        }
    }

    pub fn forward(&self, input: &Tensor) -> Tensor {
        let mut output = matvec(&format!("{}.weight", self.name), &self.weight, input);

        if let Some(bias) = &self.bias {
            assert_eq!(output.data.len(), bias.data.len(), "bias size mismatch");

            for (out, b) in output.data.iter_mut().zip(&bias.data) {
                *out += b;
            }
        }

        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_forward_works() {
        let layer = Linear::new(
            "test.linear",
            Tensor::new(&[2, 2], vec![1.0, 0.0, 0.0, 1.0]),
            Some(Tensor::new(&[2], vec![10.0, 20.0])),
        );

        let input = Tensor::new(&[2], vec![1.0, 2.0]);

        let output = layer.forward(&input);

        assert_eq!(output.data, vec![11.0, 22.0]);
    }
}
