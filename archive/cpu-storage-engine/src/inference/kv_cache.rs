use crate::tensor::Tensor;

#[derive(Debug, Default)]
pub struct KvCache {
    keys: Vec<Tensor>,
    values: Vec<Tensor>,
}

impl KvCache {
    pub fn new() -> Self {
        Self {
            keys: Vec::new(),
            values: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /*
    Store one token's key/value vectors.

    Important for GQA:

        key width   = num_key_value_heads * head_dim
        value width = num_key_value_heads * head_dim

    These widths do NOT need to equal hidden_size.

    The only invariant the cache cares about is that
    every token in the same sequence keeps the same
    key width and value width.
    */
    pub fn push(&mut self, key: &Tensor, value: &Tensor) {
        validate_vector(key, "key");

        validate_vector(value, "value");

        if let Some(first_key) = self.keys.first() {
            assert_eq!(key.shape, first_key.shape, "KV cache key dimension changed");
        }

        if let Some(first_value) = self.values.first() {
            assert_eq!(
                value.shape, first_value.shape,
                "KV cache value dimension changed"
            );
        }

        self.keys.push(key.clone());

        self.values.push(value.clone());

        debug_assert_eq!(self.keys.len(), self.values.len());
    }

    /*
    Existing compatibility API.

    Return all cached keys as:

        [sequence_length, key_width]
    */
    pub fn keys(&self) -> Tensor {
        stack_vectors(&self.keys, "key")
    }

    /*
    Existing compatibility API.

    Return all cached values as:

        [sequence_length, value_width]
    */
    pub fn values(&self) -> Tensor {
        stack_vectors(&self.values, "value")
    }

    /*
    New zero-copy access for attention kernels.

    This avoids:

        Vec<Tensor>
          ↓
        stacked Tensor
          ↓
        Vec<Tensor>

    on every generated token.

    Standard MHA and GQA can both consume this directly.
    */
    pub fn key_vectors(&self) -> &[Tensor] {
        &self.keys
    }

    pub fn value_vectors(&self) -> &[Tensor] {
        &self.values
    }

    pub fn key_width(&self) -> Option<usize> {
        self.keys.first().map(|tensor| tensor.data.len())
    }

    pub fn value_width(&self) -> Option<usize> {
        self.values.first().map(|tensor| tensor.data.len())
    }
}

fn validate_vector(tensor: &Tensor, kind: &str) {
    assert_eq!(tensor.shape.len(), 1, "KV cache {kind} must be rank 1");

    assert!(!tensor.data.is_empty(), "KV cache {kind} must not be empty");

    assert_eq!(
        tensor.shape[0],
        tensor.data.len(),
        "KV cache {kind} shape/data mismatch"
    );
}

fn stack_vectors(vectors: &[Tensor], kind: &str) -> Tensor {
    assert!(
        !vectors.is_empty(),
        "cannot materialize empty KV cache {kind}s"
    );

    let width = vectors[0].data.len();

    let mut data = Vec::with_capacity(vectors.len() * width);

    for vector in vectors {
        validate_vector(vector, kind);

        assert_eq!(
            vector.data.len(),
            width,
            "KV cache {kind} dimension changed"
        );

        data.extend_from_slice(&vector.data);
    }

    Tensor::new(&[vectors.len(), width], data)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vector(values: &[f32]) -> Tensor {
        Tensor::new(&[values.len()], values.to_vec())
    }

    #[test]
    fn new_cache_is_empty() {
        let cache = KvCache::new();

        assert!(cache.is_empty());

        assert_eq!(cache.len(), 0);

        assert_eq!(cache.key_width(), None);

        assert_eq!(cache.value_width(), None);
    }

    #[test]
    fn kv_cache_stores_multiple_tokens() {
        let mut cache = KvCache::new();

        let key0 = vector(&[1.0, 2.0]);

        let value0 = vector(&[3.0, 4.0]);

        let key1 = vector(&[5.0, 6.0]);

        let value1 = vector(&[7.0, 8.0]);

        cache.push(&key0, &value0);

        cache.push(&key1, &value1);

        assert_eq!(cache.len(), 2);

        assert!(!cache.is_empty());

        let keys = cache.keys();

        let values = cache.values();

        assert_eq!(keys.shape, vec![2, 2,]);

        assert_eq!(keys.data, vec![1.0, 2.0, 5.0, 6.0,]);

        assert_eq!(values.shape, vec![2, 2,]);

        assert_eq!(values.data, vec![3.0, 4.0, 7.0, 8.0,]);
    }

    #[test]
    fn vector_accessors_return_cached_tokens_without_stacking() {
        let mut cache = KvCache::new();

        cache.push(&vector(&[1.0, 2.0]), &vector(&[3.0, 4.0]));

        cache.push(&vector(&[5.0, 6.0]), &vector(&[7.0, 8.0]));

        let keys = cache.key_vectors();

        let values = cache.value_vectors();

        assert_eq!(keys.len(), 2);

        assert_eq!(values.len(), 2);

        assert_eq!(keys[0].data, vec![1.0, 2.0,]);

        assert_eq!(keys[1].data, vec![5.0, 6.0,]);

        assert_eq!(values[0].data, vec![3.0, 4.0,]);

        assert_eq!(values[1].data, vec![7.0, 8.0,]);
    }

    #[test]
    fn cache_reports_key_and_value_widths() {
        let mut cache = KvCache::new();

        cache.push(&vector(&[1.0, 2.0]), &vector(&[3.0, 4.0]));

        assert_eq!(cache.key_width(), Some(2));

        assert_eq!(cache.value_width(), Some(2));
    }

    #[test]
    fn compact_gqa_vectors_are_valid_cache_entries() {
        let mut cache = KvCache::new();

        /*
        Example architecture:

            hidden_size     = 8
            attention_heads = 4
            kv_heads        = 2
            head_dim        = 2

        Query width = 8.

        Compact K/V width:

            2 kv heads * 2 head_dim
            = 4

        Cache must care about K/V width only.
        */
        let key0 = vector(&[1.0, 0.0, 0.0, 1.0]);

        let value0 = vector(&[10.0, 20.0, 30.0, 40.0]);

        let key1 = vector(&[0.0, 1.0, 1.0, 0.0]);

        let value1 = vector(&[50.0, 60.0, 70.0, 80.0]);

        cache.push(&key0, &value0);

        cache.push(&key1, &value1);

        assert_eq!(cache.len(), 2);

        assert_eq!(cache.key_width(), Some(4));

        assert_eq!(cache.value_width(), Some(4));

        assert_eq!(cache.keys().shape, vec![2, 4,]);

        assert_eq!(cache.values().shape, vec![2, 4,]);
    }

    #[test]
    fn key_and_value_widths_may_differ() {
        let mut cache = KvCache::new();

        /*
        The cache itself should not unnecessarily impose
        K width == V width.

        Transformer attention currently uses equal widths,
        but this keeps the storage primitive generic.
        */
        cache.push(&vector(&[1.0, 2.0]), &vector(&[3.0, 4.0, 5.0]));

        cache.push(&vector(&[6.0, 7.0]), &vector(&[8.0, 9.0, 10.0]));

        assert_eq!(cache.key_width(), Some(2));

        assert_eq!(cache.value_width(), Some(3));

        assert_eq!(cache.keys().shape, vec![2, 2,]);

        assert_eq!(cache.values().shape, vec![2, 3,]);
    }

    #[test]
    #[should_panic(expected = "KV cache key dimension changed")]
    fn kv_cache_rejects_key_dimension_change() {
        let mut cache = KvCache::new();

        cache.push(&vector(&[1.0, 2.0]), &vector(&[3.0, 4.0]));

        cache.push(&vector(&[5.0, 6.0, 7.0]), &vector(&[8.0, 9.0]));
    }

    #[test]
    #[should_panic(expected = "KV cache value dimension changed")]
    fn kv_cache_rejects_value_dimension_change() {
        let mut cache = KvCache::new();

        cache.push(&vector(&[1.0, 2.0]), &vector(&[3.0, 4.0]));

        cache.push(&vector(&[5.0, 6.0]), &vector(&[7.0, 8.0, 9.0]));
    }

    #[test]
    #[should_panic(expected = "KV cache key must be rank 1")]
    fn kv_cache_rejects_non_vector_key() {
        let mut cache = KvCache::new();

        let key = Tensor::new(&[1, 2], vec![1.0, 2.0]);

        let value = vector(&[3.0, 4.0]);

        cache.push(&key, &value);
    }

    #[test]
    #[should_panic(expected = "KV cache value must be rank 1")]
    fn kv_cache_rejects_non_vector_value() {
        let mut cache = KvCache::new();

        let key = vector(&[1.0, 2.0]);

        let value = Tensor::new(&[1, 2], vec![3.0, 4.0]);

        cache.push(&key, &value);
    }
}
