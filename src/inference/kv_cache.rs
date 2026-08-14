use crate::tensor::Tensor;

#[derive(Debug, Default)]
pub struct KvCache {
    keys: Vec<f32>,
    values: Vec<f32>,

    key_dim: Option<usize>,
    value_dim: Option<usize>,

    len: usize,
}

impl KvCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn push(&mut self, key: &Tensor, value: &Tensor) {
        assert_eq!(key.shape.len(), 1, "kv cache key must be 1D");

        assert_eq!(value.shape.len(), 1, "kv cache value must be 1D");

        assert!(!key.data.is_empty(), "kv cache key must not be empty");

        assert!(!value.data.is_empty(), "kv cache value must not be empty");

        let current_key_dim = key.data.len();
        let current_value_dim = value.data.len();

        match self.key_dim {
            Some(expected) => {
                assert_eq!(current_key_dim, expected, "kv cache key dimension mismatch");
            }
            None => {
                self.key_dim = Some(current_key_dim);
            }
        }

        match self.value_dim {
            Some(expected) => {
                assert_eq!(
                    current_value_dim, expected,
                    "kv cache value dimension mismatch"
                );
            }
            None => {
                self.value_dim = Some(current_value_dim);
            }
        }

        self.keys.extend_from_slice(&key.data);
        self.values.extend_from_slice(&value.data);

        self.len += 1;
    }

    pub fn keys(&self) -> Tensor {
        assert!(!self.is_empty(), "kv cache is empty");

        let key_dim = self.key_dim.expect("kv cache key dimension missing");

        Tensor::new(&[self.len, key_dim], self.keys.clone())
    }

    pub fn values(&self) -> Tensor {
        assert!(!self.is_empty(), "kv cache is empty");

        let value_dim = self.value_dim.expect("kv cache value dimension missing");

        Tensor::new(&[self.len, value_dim], self.values.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_cache_stores_multiple_tokens() {
        let mut cache = KvCache::new();

        cache.push(
            &Tensor::new(&[2], vec![1.0, 2.0]),
            &Tensor::new(&[2], vec![3.0, 4.0]),
        );

        cache.push(
            &Tensor::new(&[2], vec![5.0, 6.0]),
            &Tensor::new(&[2], vec![7.0, 8.0]),
        );

        assert_eq!(cache.len(), 2);

        let keys = cache.keys();
        let values = cache.values();

        assert_eq!(keys.shape, vec![2, 2]);

        assert_eq!(values.shape, vec![2, 2]);

        assert_eq!(keys.data, vec![1.0, 2.0, 5.0, 6.0,]);

        assert_eq!(values.data, vec![3.0, 4.0, 7.0, 8.0,]);
    }

    #[test]
    #[should_panic(expected = "kv cache key dimension mismatch")]
    fn kv_cache_rejects_key_dimension_change() {
        let mut cache = KvCache::new();

        cache.push(
            &Tensor::new(&[2], vec![1.0, 2.0]),
            &Tensor::new(&[2], vec![3.0, 4.0]),
        );

        cache.push(
            &Tensor::new(&[3], vec![1.0, 2.0, 3.0]),
            &Tensor::new(&[2], vec![4.0, 5.0]),
        );
    }
}
