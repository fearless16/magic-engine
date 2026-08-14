pub mod generation;
pub mod kv_cache;
pub mod sampler;

#[derive(Debug, Default)]
pub struct InferenceContext {
    pub position: usize,
}

impl InferenceContext {
    pub fn new() -> Self {
        Self::default()
    }
}
