use crate::tensor::Tensor;
use crate::trace;

pub struct Embedding {
    pub name: String,
    pub weight: Tensor,
}

impl Embedding {
    pub fn new(name: impl Into<String>, weight: Tensor) -> Self {
        assert_eq!(weight.shape.len(), 2, "embedding weight must be 2D");

        assert!(
            weight.shape[0] > 0,
            "embedding vocabulary must not be empty"
        );

        assert!(weight.shape[1] > 0, "embedding dimension must not be zero");

        Self {
            name: name.into(),
            weight,
        }
    }

    pub fn forward(&self, token_id: usize) -> Tensor {
        let vocab_size = self.weight.shape[0];
        let hidden_size = self.weight.shape[1];

        assert!(token_id < vocab_size, "embedding token id out of range");

        let start = token_id * hidden_size;
        let end = start + hidden_size;

        let name = format!("{}.weight", self.name);

        trace::record(&name, hidden_size * std::mem::size_of::<f32>());

        Tensor::new(&[hidden_size], self.weight.data[start..end].to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedding_returns_selected_row() {
        trace::init();

        let embedding = Embedding::new(
            "tok_embeddings",
            Tensor::new(&[3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        );

        let output = embedding.forward(1);

        assert_eq!(output.shape, vec![2]);

        assert_eq!(output.data, vec![3.0, 4.0]);

        assert_eq!(trace::access_count(), 1);

        assert_eq!(trace::total_bytes(), 8);
    }

    #[test]
    #[should_panic(expected = "embedding token id out of range")]
    fn embedding_rejects_invalid_token() {
        let embedding = Embedding::new(
            "tok_embeddings",
            Tensor::new(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]),
        );

        let _ = embedding.forward(2);
    }
}
