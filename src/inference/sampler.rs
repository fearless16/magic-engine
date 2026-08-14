use crate::tensor::Tensor;

pub fn argmax(logits: &Tensor) -> usize {
    assert_eq!(logits.shape.len(), 1, "argmax logits must be 1D");

    assert!(!logits.data.is_empty(), "argmax logits must not be empty");

    let mut best_index = 0;
    let mut best_value = logits.data[0];

    for (index, &value) in logits.data.iter().enumerate().skip(1) {
        if value > best_value {
            best_value = value;
            best_index = index;
        }
    }

    best_index
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_returns_largest_index() {
        let logits = Tensor::new(&[4], vec![0.1, 2.5, 1.0, -3.0]);

        assert_eq!(argmax(&logits), 1);
    }

    #[test]
    fn argmax_returns_first_on_tie() {
        let logits = Tensor::new(&[3], vec![2.0, 2.0, 1.0]);

        assert_eq!(argmax(&logits), 0);
    }

    #[test]
    fn argmax_handles_negative_logits() {
        let logits = Tensor::new(&[3], vec![-5.0, -1.0, -3.0]);

        assert_eq!(argmax(&logits), 1);
    }

    #[test]
    #[should_panic(expected = "argmax logits must not be empty")]
    fn argmax_rejects_empty_logits() {
        let logits = Tensor::new(&[0], vec![]);

        let _ = argmax(&logits);
    }
}
