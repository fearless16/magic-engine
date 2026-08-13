//! Model representation.

#[derive(Debug)]
pub struct Model {
    pub name: String,
}

impl Model {
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into() }
    }
}
