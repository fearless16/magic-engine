use crate::tensor::Tensor;

pub fn relu(input: &Tensor) -> Tensor {
    let data = input.data.iter().map(|&value| value.max(0.0)).collect();

    Tensor::new(&input.shape, data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relu_clamps_negative_values_to_zero() {
        let input = Tensor::new(&[4], vec![-2.0, 0.0, 3.0, -1.0]);

        let output = relu(&input);

        assert_eq!(output.data, vec![0.0, 0.0, 3.0, 0.0]);
    }
}
