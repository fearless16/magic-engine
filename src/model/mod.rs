pub mod file_model;
pub mod gguf_import;
pub mod gguf_runtime;
pub mod language_model;
pub mod tiny_transformer;
pub mod toy_model;
#[derive(Debug)]
pub struct Model {
    pub name: String,
}

impl Model {
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into() }
    }
}
