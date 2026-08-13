# magic-engine

Experimental storage-aware LLM inference engine written in Rust.

## Phase 0

Current goal:

1. Load and inspect a small model.
2. Implement minimal CPU tensor operations.
3. Execute a correct forward path.
4. Trace every model-weight access.
5. Understand access patterns before optimization.

Future hierarchy:

SSD -> RAM -> VRAM

## Development

```bash
cargo run
cargo test
cargo fmt --check
cargo clippy --all-targets --all-features -- -D warnings
cargo build --release
```
# magic-engine

A small experimental LLM inference engine written in Rust.

The project is starting from the lowest useful level: tensors, CPU operations, layers, and tracing. The goal is to first understand exactly what an inference engine touches while performing computation before introducing model formats, SSD streaming, RAM caching, or GPU execution.

## Current Status

`magic-engine` can currently:

* Create simple `f32` tensors
* Perform CPU matrix-vector multiplication
* Perform dot products
* Execute a basic `Linear` layer
* Support an optional bias in the linear layer
* Trace weight tensor accesses
* Report the number of tensor accesses
* Run unit and integration tests

The current execution path is intentionally simple:

```text
Input Tensor
     |
     v
 Linear Layer
     |
     v
 Weight Access
     |
     +----> Trace
     |
     v
 CPU MatVec
     |
     v
 Optional Bias
     |
     v
Output Tensor
```

## Example

The current demo uses:

```text
input = [1.0, 2.0]

weight =
[
    1.0, 0.0,
    0.0, 1.0
]

bias = [10.0, 20.0]
```

Running the engine:

```powershell
cargo run
```

produces output similar to:

```text
magic-engine
============
[trace:0] tensor=layer0.weight bytes=16
input: [1.0, 2.0]
output: [11.0, 22.0]
tensor accesses: 1
```

The important part is not the calculation itself.

The engine knows that `layer0.weight` was accessed during computation and that the tensor contained 16 bytes of weight data.

This tracing mechanism will later allow the engine to observe which model weights are actually being used.

## Project Structure

```text
magic-engine/
├── Cargo.toml
├── rust-toolchain.toml
│
├── src/
│   ├── main.rs
│   │
│   ├── tensor/
│   │   └── mod.rs
│   │
│   ├── ops/
│   │   ├── mod.rs
│   │   └── matvec.rs
│   │
│   ├── layers/
│   │   ├── mod.rs
│   │   └── linear.rs
│   │
│   ├── trace/
│   │   └── mod.rs
│   │
│   ├── model/
│   │   └── mod.rs
│   │
│   ├── loader/
│   │   └── mod.rs
│   │
│   ├── inference/
│   │   └── mod.rs
│   │
│   └── storage/
│       └── mod.rs
│
├── tests/
│   └── basic.rs
│
├── models/
├── benches/
└── scripts/
    └── check.sh
```

## Tensor

The current tensor implementation is deliberately minimal.

```rust
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}
```

For now, tensors live entirely in RAM and contain `f32` values.

There is no quantization, device abstraction, GPU memory, memory mapping, or SSD-backed storage yet.

## CPU Operations

The engine currently implements basic scalar CPU operations.

### Dot Product

```text
dot(a, b)
```

### Matrix-Vector Multiplication

```text
matrix × vector → vector
```

For example:

```text
[1 2]   [5]   [17]
[3 4] × [6] = [39]
```

The implementation is intentionally straightforward scalar Rust.

There is currently no SIMD, threading, BLAS, AVX, or other optimization.

Correctness comes first.

## Linear Layer

The first actual layer abstraction is:

```rust
pub struct Linear {
    pub name: String,
    pub weight: Tensor,
    pub bias: Option<Tensor>,
}
```

Its forward path is:

```text
output = weight × input

if bias exists:
    output += bias
```

The weight access is automatically recorded by the tracing system.

## Tracing

Tracing is an important part of the experiment.

A weight access currently produces:

```text
[trace:0] tensor=layer0.weight bytes=16
```

The engine can therefore observe:

```text
which tensor was used
        +
how much weight data was accessed
        +
how many logical tensor accesses occurred
```

At the moment, tracing records logical tensor accesses rather than every individual floating-point memory read.

## Tests

Run all tests with:

```powershell
cargo test
```

The project currently tests:

* Dot product correctness
* Matrix-vector multiplication correctness
* Identity matrix multiplication
* Linear layer execution
* Binary startup and basic output

Run formatting, tests, and the demo together:

```powershell
cargo fmt && cargo test && cargo run
```

For the complete project checks:

```powershell
./scripts/check.sh
```

## Toolchain

The project currently targets:

```text
Rust 1.97.1
Edition 2024
```

The repository includes `rust-toolchain.toml` so the expected Rust toolchain is explicit.

## Design Rule

For now:

```text
correct
   ↓
observable
   ↓
understandable
   ↓
optimized later
```

The project deliberately avoids ML frameworks and inference libraries at this stage.

The point is to understand the execution path rather than hide it behind an existing inference runtime.

## Next Milestone

The next experiment is small:

```text
Input
  ↓
Linear 0
  ↓
Linear 1
  ↓
Output
```

This will give the tracing system its first multi-layer execution pattern:

```text
[trace:0] tensor=layer0.weight ...
[trace:1] tensor=layer1.weight ...
```

No SSD streaming, GPU execution, model loading, tokenizer, attention, or transformer implementation is part of the current engine yet.

One piece at a time.
