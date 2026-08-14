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

    let input = Tensor::new(&[2], vec![1.0, -2.0]);

    let layer0 = Linear::new(
        "layer0",
        Tensor::new(&[2, 2], vec![1.0, 1.0, 2.0, -1.0]),
        Some(Tensor::new(&[2], vec![0.0, 0.0])),
    );

    let layer1 = Linear::new(
        "layer1",
        Tensor::new(&[2, 2], vec![1.0, 0.5, -1.0, 2.0]),
        Some(Tensor::new(&[2], vec![0.0, 1.0])),
    );

    println!("input: {:?}", input.data);

    let hidden = layer0.forward(&input);

    println!("after layer0: {:?}", hidden.data);

    let activated = ops::relu(&hidden);

    println!("after relu: {:?}", activated.data);

    let output = layer1.forward(&activated);

    println!("output: {:?}", output.data);

    println!("tensor accesses: {}", trace::access_count());

    println!("total bytes touched: {}", trace::total_bytes());

    trace::print_summary();
}
