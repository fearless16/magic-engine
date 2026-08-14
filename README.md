# magic-engine

A small experimental storage-aware LLM inference engine written in Rust.

`magic-engine` is being built from the lowest useful level: tensors, scalar CPU operations, neural-network layers, and weight-access tracing.

The long-term goal is to understand exactly which model weights are required during inference and eventually use that information to intelligently place model data across:

```text
SSD -> RAM -> VRAM
```

The project deliberately prioritizes correctness and observability before performance.

## Current Goal

The current development path is:

```text
correct computation
        ↓
observable weight usage
        ↓
understand execution patterns
        ↓
load only what is required
        ↓
optimize placement
```

No performance optimization is being attempted yet.

---

## Current Status

`magic-engine` can currently:

* Create simple `f32` tensors
* Validate tensor shapes and sizes
* Report tensor memory size
* Perform scalar CPU dot products
* Perform CPU matrix-vector multiplication
* Perform element-wise addition
* Perform element-wise multiplication
* Apply ReLU
* Apply SiLU
* Apply RMSNorm
* Execute `Linear` layers
* Support optional linear-layer bias
* Execute a gated FFN
* Execute an RMSNorm + FFN + residual block
* Trace model-weight accesses
* Count logical tensor accesses
* Track total bytes touched
* Print aggregated trace summaries
* Isolate trace state between parallel unit tests
* Run unit and integration tests

The current engine still operates entirely on CPU with tensors stored in RAM.

---

## Current Execution Building Blocks

The engine has progressed from a simple linear path to transformer-style primitives.

### Basic Linear Path

```text
Input Tensor
     |
     v
   Linear
     |
     +----> trace weight access
     |
     v
   MatVec
     |
     v
Optional Bias
     |
     v
Output Tensor
```

### Gated FFN

The engine now supports an LLM-style gated feed-forward network:

```text
                   +-> Gate Linear -> SiLU --+
                   |                         |
Input Tensor ------+                         * ---> Down Linear
                   |                         |
                   +-> Up Linear ------------+
```

Conceptually:

```text
gate = SiLU(W_gate * x)
up   = W_up * x

hidden = gate * up

output = W_down * hidden
```

### FFN Residual Block

The current highest-level transformer-style block is:

```text
Input
  |
  v
RMSNorm
  |
  v
Gated FFN
  |
  v
Residual Add <---- Input
  |
  v
Output
```

Conceptually:

```text
normalized = RMSNorm(input)

ffn_output = FFN(normalized)

output = input + ffn_output
```

Attention has not been implemented yet.

---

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
│   │   ├── matvec.rs
│   │   ├── relu.rs
│   │   ├── silu.rs
│   │   ├── mul.rs
│   │   ├── add.rs
│   │   └── rmsnorm.rs
│   │
│   ├── layers/
│   │   ├── mod.rs
│   │   ├── linear.rs
│   │   ├── ffn.rs
│   │   └── ffn_block.rs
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
```

---

## Tensor

The tensor implementation is deliberately minimal.

```rust
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}
```

For now:

```text
dtype   = f32
device  = CPU
storage = RAM
```

There is currently no:

* quantization
* mmap-backed tensor
* SSD-backed tensor
* GPU tensor
* device abstraction
* SIMD-specific representation

Those will be introduced only when required.

---

## CPU Operations

All operations are currently straightforward scalar Rust implementations.

### Dot Product

```text
dot(a, b)
```

### Matrix-Vector Multiplication

```text
matrix × vector -> vector
```

Example:

```text
[1 2]   [5]   [17]
[3 4] × [6] = [39]
```

The current implementation processes one matrix row at a time.

Conceptually:

```text
for each row:
    take row slice
    multiply with input
    sum products
```

There is currently no:

* SIMD
* AVX
* threading
* BLAS
* GPU kernel
* batching

Correctness comes first.

---

## Element-Wise Operations

### Add

```text
output[i] = a[i] + b[i]
```

Both tensors must have identical shapes.

Used for residual connections.

### Multiply

```text
output[i] = a[i] * b[i]
```

Both tensors must have identical shapes.

Used by the gated FFN.

---

## Activations

### ReLU

```text
ReLU(x) = max(0, x)
```

ReLU was introduced as the first simple activation primitive.

### SiLU

The engine also implements SiLU:

```text
SiLU(x) = x / (1 + exp(-x))
```

SiLU is used by the gated FFN path.

---

## RMSNorm

The engine implements RMSNorm for one-dimensional tensors.

Conceptually:

```text
mean_square =
    sum(x[i]²) / N

scale =
    1 / sqrt(mean_square + epsilon)

output[i] =
    x[i] * scale * weight[i]
```

The RMSNorm weight is treated as model data and therefore participates in tracing.

Example trace:

```text
[trace] tensor=block.norm.weight bytes=8
```

---

## Linear Layer

The current linear abstraction is:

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

Every linear weight access is recorded by the tracing system.

---

## Gated FFN

The FFN contains three linear projections:

```text
gate
up
down
```

Conceptually:

```text
gate_output = gate(input)

activated_gate =
    SiLU(gate_output)

up_output =
    up(input)

gated =
    activated_gate * up_output

output =
    down(gated)
```

This gives the engine its first real LLM-style feed-forward path.

---

## FFN Block

The FFN block currently combines:

```text
RMSNorm
+
Gated FFN
+
Residual Connection
```

Execution:

```text
input
  |
  v
RMSNorm
  |
  v
FFN
  |
  v
+ input
  |
  v
output
```

A test block currently touches four model-weight tensors:

```text
block.norm.weight
block.ffn.gate.weight
block.ffn.up.weight
block.ffn.down.weight
```

For the tiny test dimensions, this corresponds to:

```text
norm = 8 bytes
gate = 16 bytes
up   = 16 bytes
down = 16 bytes

total = 56 bytes
```

---

## Tracing

Tracing is a first-class part of `magic-engine`.

The important question is not only:

```text
Did inference work?
```

The engine also wants to answer:

```text
Which model weights were required?
How often were they required?
How many bytes were touched?
```

A weight access currently looks like:

```text
[trace] tensor=layer0.weight bytes=16
```

The trace system aggregates accesses.

Example:

```text
trace summary
=============
layer0.weight: calls=1 bytes_per_call=16 total_bytes=16
layer1.weight: calls=1 bytes_per_call=16 total_bytes=16

total accesses: 2
total bytes touched: 32
```

Tracing currently records logical tensor accesses.

It does not attempt to record every individual CPU memory load.

---

## Trace State

Normal engine execution uses shared trace state.

Unit tests require isolation because Rust may execute tests concurrently.

The tracing implementation therefore keeps test traces isolated between test threads so that one test cannot corrupt another test's access counts.

This allows tests such as:

```text
expected accesses = 4
```

to remain deterministic even when the Rust test runner executes multiple tests in parallel.

---

## Demo

The current executable still demonstrates the earlier two-layer path:

```text
input
  |
  v
Linear 0
  |
  v
ReLU
  |
  v
Linear 1
  |
  v
output
```

Example:

```text
magic-engine
============
input: [1.0, -2.0]

[trace] tensor=layer0.weight bytes=16
after layer0: [-1.0, 4.0]

after relu: [0.0, 4.0]

[trace] tensor=layer1.weight bytes=16
output: [2.0, 9.0]

tensor accesses: 2
total bytes touched: 32

trace summary
=============
layer0.weight: calls=1 bytes_per_call=16 total_bytes=16
layer1.weight: calls=1 bytes_per_call=16 total_bytes=16

total accesses: 2
total bytes touched: 32
```

The higher-level FFN and RMSNorm components are currently validated through unit tests rather than the main demo.

---

## Tests

The engine currently tests:

* Tensor-backed computation
* Dot product correctness
* Matrix-vector multiplication
* Identity matrix multiplication
* Linear layer execution
* ReLU
* SiLU
* Element-wise multiplication
* Shape mismatch handling for multiplication
* Element-wise addition
* Shape mismatch handling for addition
* RMSNorm normalization
* RMSNorm weight application
* RMSNorm tracing
* Gated FFN execution
* RMSNorm + FFN + residual execution
* Trace access counting
* Trace byte accounting
* Binary startup and output

Current development state passes:

```text
17 unit tests
1 integration test
```

---

## Development

Run formatting:

```bash
cargo fmt
```

Run Clippy with warnings treated as errors:

```bash
cargo clippy --all-targets --all-features -- -D warnings
```

Run tests:

```bash
cargo test
```

Run the engine:

```bash
cargo run
```

Build release mode:

```bash
cargo build --release
```

The repository also contains a development script that runs the project checks together.

```bash
./scripts/start.sh
```

---

## Toolchain

The project currently targets:

```text
Rust 1.97.1
Edition 2024
```

The repository includes:

```text
rust-toolchain.toml
```

so the expected Rust version remains explicit and reproducible.

---

## What Is Not Implemented Yet

The engine deliberately does not yet implement:

* softmax
* attention
* Q/K/V projections
* RoPE
* KV cache
* tokenizer
* embeddings
* logits
* sampling
* model-file parsing
* GGUF loading
* quantization
* mmap
* SSD streaming
* RAM caching
* GPU execution
* VRAM placement
* SIMD optimization
* multithreaded kernels
* batching

These are intentionally being introduced one piece at a time.

---

## Next Milestone

The next development phase is attention primitives.

The order is intentionally small:

```text
softmax
   ↓
Q · K attention score
   ↓
scaled score
   ↓
weighted value sum
   ↓
tiny single-head attention
```

Initially:

* Q, K and V will be tiny hardcoded tensors
* no QKV projection wiring
* no RoPE
* no KV cache
* no multi-head attention

The goal is simply to prove the mathematics of one tiny attention head.

Only after that works will the engine combine attention with the existing:

```text
RMSNorm
+
FFN
+
Residual
```

path.

---

## Long-Term Direction

Eventually the execution path should evolve into:

```text
Model File
    |
    v
Model Scan
    |
    v
Calibration / Profiling
    |
    v
Placement Plan
    |
    +------> VRAM
    |
    +------> RAM
    |
    +------> SSD
    |
    v
Inference
```

The engine should ultimately be able to observe model-weight usage and classify data approximately as:

```text
hot  -> VRAM

warm -> RAM

cold -> SSD
```

But storage optimization is deliberately postponed until real model inference works correctly.

---

## Core Rule

The project follows one progression:

```text
Can we compute it correctly?
        ↓
Can we observe what was used?
        ↓
Can we understand the pattern?
        ↓
Can we avoid loading unnecessary data?
        ↓
Can we place frequently used data closer?
        ↓
Can SSD, RAM, CPU and GPU cooperate efficiently?
```

That progression is `magic-engine`.

No optimization before understanding the execution path.
