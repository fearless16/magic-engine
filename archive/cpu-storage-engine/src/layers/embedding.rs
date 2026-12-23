use crate::tensor::Tensor;
use crate::trace;
use crate::trace::byte_trace;

#[derive(Debug, Clone)]
pub struct Embedding {
    pub name: String,
    pub weight: Tensor,
}

impl Embedding {
    pub fn new(name: impl Into<String>, weight: Tensor) -> Self {
        assert_eq!(weight.shape.len(), 2, "embedding weight must be rank 2");

        assert!(
            weight.shape[0] > 0,
            "embedding vocabulary size must be greater than zero"
        );

        assert!(
            weight.shape[1] > 0,
            "embedding hidden size must be greater than zero"
        );

        let mut name = name.into();

        /*
        The trace name must identify the actual model tensor.

        Some callers historically pass:

            tok_embeddings

        while the model-file tensor is:

            tok_embeddings.weight

        Canonicalize once here so later logical byte ranges can be
        matched directly against TensorIndexEntry names.
        */
        if !name.ends_with(".weight") {
            name.push_str(".weight");
        }

        Self { name, weight }
    }

    pub fn forward(&self, token_id: usize) -> Tensor {
        let vocab_size = self.weight.shape[0];
        let hidden_size = self.weight.shape[1];

        assert!(
            token_id < vocab_size,
            "token id {token_id} is out of range for vocabulary size {vocab_size}"
        );

        let start_element = token_id
            .checked_mul(hidden_size)
            .expect("embedding row start overflow");

        let end_element = start_element
            .checked_add(hidden_size)
            .expect("embedding row end overflow");

        let element_bytes = std::mem::size_of::<f32>();

        let row_bytes = hidden_size
            .checked_mul(element_bytes)
            .expect("embedding row byte length overflow");

        let row_offset = start_element
            .checked_mul(element_bytes)
            .expect("embedding row byte offset overflow");

        trace::record(&self.name, row_bytes);

        let row_offset_u64 =
            u64::try_from(row_offset).expect("embedding row byte offset does not fit u64");

        let row_bytes_u64 =
            u64::try_from(row_bytes).expect("embedding row byte length does not fit u64");

        byte_trace::record(&self.name, row_offset_u64, row_bytes_u64);

        Tensor::new(
            &[hidden_size],
            self.weight.data[start_element..end_element].to_vec(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn embedding() -> Embedding {
        Embedding::new(
            "embedding.weight",
            Tensor::new(
                &[3, 2],
                vec![
                    1.0, 2.0, //
                    3.0, 4.0, //
                    5.0, 6.0,
                ],
            ),
        )
    }

    #[test]
    fn embedding_returns_selected_row() {
        trace::init();
        byte_trace::init();

        let embedding = embedding();

        let output = embedding.forward(1);

        assert_eq!(output.shape, vec![2]);
        assert_eq!(output.data, vec![3.0, 4.0]);
    }

    #[test]
    fn embedding_canonicalizes_base_name_to_weight_tensor_name() {
        let embedding = Embedding::new(
            "tok_embeddings",
            Tensor::new(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]),
        );

        assert_eq!(embedding.name, "tok_embeddings.weight");
    }

    #[test]
    fn embedding_keeps_existing_weight_suffix() {
        let embedding = Embedding::new(
            "tok_embeddings.weight",
            Tensor::new(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]),
        );

        assert_eq!(embedding.name, "tok_embeddings.weight");
    }

    #[test]
    fn embedding_traces_selected_row_logical_bytes() {
        trace::init();
        byte_trace::init();

        let embedding = embedding();

        let _ = embedding.forward(1);

        assert_eq!(trace::total_bytes(), 8);
    }

    #[test]
    fn embedding_traces_exact_selected_row_range() {
        trace::init();
        byte_trace::init();

        let embedding = embedding();

        let _ = embedding.forward(1);

        let events = byte_trace::events();

        assert_eq!(events.len(), 1);
        assert_eq!(events[0].tensor, "embedding.weight");
        assert_eq!(events[0].tensor_offset, 8);
        assert_eq!(events[0].bytes, 8);
        assert_eq!(events[0].end_offset(), 16);
    }

    #[test]
    fn different_tokens_trace_different_byte_ranges() {
        trace::init();
        byte_trace::init();

        let embedding = embedding();

        let _ = embedding.forward(0);
        let _ = embedding.forward(2);

        let events = byte_trace::events();

        assert_eq!(events.len(), 2);

        assert_eq!(events[0].tensor, "embedding.weight");
        assert_eq!(events[0].tensor_offset, 0);
        assert_eq!(events[0].bytes, 8);

        assert_eq!(events[1].tensor, "embedding.weight");
        assert_eq!(events[1].tensor_offset, 16);
        assert_eq!(events[1].bytes, 8);
    }

    #[test]
    fn repeated_token_counts_once_in_unique_required_bytes() {
        trace::init();
        byte_trace::init();

        let embedding = embedding();

        let _ = embedding.forward(2);
        let _ = embedding.forward(2);
        let _ = embedding.forward(2);

        assert_eq!(byte_trace::event_count(), 3);
        assert_eq!(byte_trace::total_bytes(), 24);
        assert_eq!(byte_trace::unique_bytes(), 8);

        let regions = byte_trace::unique_regions();

        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].tensor, "embedding.weight");
        assert_eq!(regions[0].tensor_offset, 16);
        assert_eq!(regions[0].bytes, 8);
    }

    #[test]
    fn adjacent_embedding_rows_merge_into_one_required_region() {
        trace::init();
        byte_trace::init();

        let embedding = embedding();

        let _ = embedding.forward(0);
        let _ = embedding.forward(1);

        let regions = byte_trace::unique_regions();

        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].tensor, "embedding.weight");
        assert_eq!(regions[0].tensor_offset, 0);
        assert_eq!(regions[0].bytes, 16);
    }

    #[test]
    #[should_panic(expected = "token id 3 is out of range for vocabulary size 3")]
    fn embedding_rejects_invalid_token() {
        let embedding = embedding();

        let _ = embedding.forward(3);
    }

    #[test]
    #[should_panic(expected = "embedding weight must be rank 2")]
    fn embedding_rejects_non_matrix_weight() {
        let _ = Embedding::new("embedding.weight", Tensor::new(&[3], vec![1.0, 2.0, 3.0]));
    }
}
