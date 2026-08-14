pub mod kv_cache;

#[derive(Debug, Default)]
pub struct InferenceContext {
    pub position: usize,
}

impl InferenceContext {
    pub fn new() -> Self {
        Self::default()
    }
}
