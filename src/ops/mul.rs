use crate::tensor::Tensor;

pub fn mul(a: &Tensor, b: &Tensor) -> Tensor {
    assert_eq!(
        a.shape, b.shape,
        "mul requires tensors with identical shapes"
    );

    let data = a.data.iter().zip(&b.data).map(|(x, y)| x * y).collect();

    Tensor::new(&a.shape, data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mul_multiplies_element_wise() {
        let a = Tensor::new(&[3], vec![1.0, 2.0, 3.0]);

        let b = Tensor::new(&[3], vec![4.0, 5.0, 6.0]);

        let output = mul(&a, &b);

        assert_eq!(output.data, vec![4.0, 10.0, 18.0]);
    }

    #[test]
    #[should_panic(expected = "mul requires tensors with identical shapes")]
    fn mul_rejects_different_shapes() {
        let a = Tensor::new(&[2], vec![1.0, 2.0]);

        let b = Tensor::new(&[1], vec![3.0]);

        let _ = mul(&a, &b);
    }
}
