#![allow(dead_code)]

mod inference;
mod layers;
mod loader;
mod model;
mod ops;
mod storage;
mod tensor;
mod trace;

use layers::linear::Linear;
use tensor::Tensor;

fn main() {
    println!("magic-engine");
    println!("============");

    trace::init();

    let input = Tensor::new(&[2], vec![1.0, 2.0]);

    let layer = Linear::new(
        "layer0",
        Tensor::new(&[2, 2], vec![1.0, 0.0, 0.0, 1.0]),
        Some(Tensor::new(&[2], vec![10.0, 20.0])),
    );

    let output = layer.forward(&input);

    println!("input: {:?}", input.data);
    println!("output: {:?}", output.data);
    println!("tensor accesses: {}", trace::access_count());
}
