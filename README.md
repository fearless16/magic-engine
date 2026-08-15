# magic-engine

A small experimental storage-aware LLM inference engine written in Rust.

`magic-engine` is being built from the lowest useful level upward: tensors, scalar CPU operations, transformer primitives, autoregressive inference, model-file access, storage tracing, RAM caching, and placement planning.

The long-term goal is to understand exactly which model weights are used during inference and use that information to intelligently place model data across:

```text
SSD -> RAM -> VRAM
```

The project deliberately prioritizes correctness, observability, and measurable behavior before performance.

---

## Core Rule

The project follows one progression:

```text
Can we compute it correctly?
        ↓
Can we observe what was used?
        ↓
Can we understand the access pattern?
        ↓
Can we reduce unnecessary storage traffic?
        ↓
Can we place frequently reused data closer?
        ↓
Can SSD, RAM, CPU and GPU cooperate efficiently?
```

A shorter version is:

```text
Observe first. Place second. Optimize last.
```

---

## Current Goal

The engine has moved beyond basic transformer correctness and is now experimenting with storage-aware inference.

The current development path is:

```text
correct CPU inference
        ↓
logical weight tracing
        ↓
SSD-backed model weights
        ↓
physical disk-I/O tracing
        ↓
bounded shared RAM cache
        ↓
calibration and access-order profiling
        ↓
reuse-aware placement planning
        ↓
measured placement simulation
        ↓
GPU / VRAM placement later
```

The current work is intentionally still CPU-first. GPU execution, quantization, GGUF support, and production performance optimization are not the focus yet.

---

## Current Status

`magic-engine` can currently:

- Create and validate simple `f32` tensors
- Report tensor memory size
- Perform scalar CPU dot products
- Perform CPU matrix-vector multiplication
- Perform element-wise addition and multiplication
- Apply ReLU and SiLU
- Apply RMSNorm
- Execute `Linear` layers with optional bias
- Execute gated FFNs
- Execute residual FFN blocks
- Compute softmax
- Compute scaled attention scores
- Compute attention weights and weighted value sums
- Execute tiny single-head attention
- Apply RoPE
- Execute attention residual blocks
- Execute transformer blocks
- Execute multiple transformer layers
- Maintain a per-layer KV cache during autoregressive decoding
- Perform greedy token generation
- Run a tiny language-model path from token embedding to logits
- Serialize and read a custom binary `.mge` model format
- Scan model metadata without loading all tensor data
- Build a name-based model tensor index
- Read individual tensors directly by file offset
- Keep selected model weights SSD-backed during inference
- Keep selected weights resident in RAM
- Use a bounded shared RAM cache for SSD-backed weights
- Evict cached weights using an LRU policy
- Trace logical tensor accesses
- Trace physical disk reads independently from logical accesses
- Trace RAM-cache hits, misses, inserts, evictions, and bypasses
- Preserve ordered tensor-access events during calibration
- Measure reuse distance for repeatedly accessed weights
- Estimate the RAM required for an access pattern to survive normal LRU caching
- Build automatic placement plans from measured access behavior
- Compare normal LRU caching with deliberate pinned placement
- Reset calibration statistics before final inference measurements
- Run unit and integration tests with test-local trace isolation

The engine currently executes computation on CPU. Model weights can now be either resident in RAM or loaded from disk on demand, so the old assumption that all model tensors must already live in RAM no longer applies.

---

## Current End-to-End Execution Path

The current tiny language-model path is approximately:

```text
Token ID
   |
   v
Embedding
   |
   v
Transformer Block
   |
   +--> RMSNorm
   |
   +--> Q / K / V projections
   |
   +--> RoPE
   |
   +--> KV cache
   |
   +--> Attention
   |
   +--> Output projection
   |
   +--> Residual
   |
   +--> RMSNorm
   |
   +--> Gated FFN
   |
   +--> Residual
   |
   v
Final RMSNorm
   |
   v
LM Head
   |
   v
Logits
   |
   v
Argmax sampler
   |
   v
Next token
```

Autoregressive generation repeatedly feeds the generated token back into the model while reusing the per-layer KV cache.

The current toy model deterministically generates:

```text
[0, 2, 1, 0, 2]
```

for the existing four-token generation demo starting from token `0`.

---

## Project Structure

The project has grown into the following major modules:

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
│   │   ├── add.rs
│   │   ├── attention_score.rs
│   │   ├── attention_weights.rs
│   │   ├── matvec.rs
│   │   ├── mul.rs
│   │   ├── relu.rs
│   │   ├── rmsnorm.rs
│   │   ├── rope.rs
│   │   ├── silu.rs
│   │   ├── single_head_attention.rs
│   │   ├── softmax.rs
│   │   └── weighted_sum.rs
│   │
│   ├── layers/
│   │   ├── mod.rs
│   │   ├── attention.rs
│   │   ├── attention_block.rs
│   │   ├── embedding.rs
│   │   ├── ffn.rs
│   │   ├── ffn_block.rs
│   │   ├── linear.rs
│   │   └── transformer_block.rs
│   │
│   ├── inference/
│   │   ├── mod.rs
│   │   ├── generation.rs
│   │   ├── kv_cache.rs
│   │   └── sampler.rs
│   │
│   ├── model/
│   │   ├── mod.rs
│   │   ├── file_model.rs
│   │   ├── language_model.rs
│   │   ├── tiny_transformer.rs
│   │   └── toy_model.rs
│   │
│   ├── loader/
│   │   ├── mod.rs
│   │   ├── model_file.rs
│   │   └── model_index.rs
│   │
│   ├── storage/
│   │   ├── mod.rs
│   │   ├── cache_sim.rs
│   │   ├── cache_trace.rs
│   │   ├── io_trace.rs
│   │   ├── placement.rs
│   │   ├── ram_cache.rs
│   │   ├── reuse.rs
│   │   └── weight.rs
│   │
│   └── trace/
│       └── mod.rs
│
├── tests/
│   └── basic.rs
│
├── models/
│   └── toy.mge
│
└── scripts/
    ├── check.sh
    └── start.sh
```

`cache_sim.rs` represents the current storage-cost simulation milestone. If that experimental file has not yet been committed on the active branch, it is the immediate next addition rather than a dependency of the existing runtime.

---

## Tensor

The tensor implementation remains deliberately minimal:

```rust
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}
```

For computation:

```text
dtype   = f32
device  = CPU
```

The distinction between computation storage and model-weight backing now matters. A weight may be resident in RAM or loaded from the model file on demand.

There is still no general device abstraction, quantized tensor representation, GPU tensor type, or SIMD-specific representation.

---

## CPU Operations

All kernels are intentionally straightforward scalar Rust implementations.

Implemented primitives include:

```text
dot product
matrix-vector multiplication
addition
multiplication
ReLU
SiLU
RMSNorm
softmax
scaled attention score
attention weights
weighted value sum
single-head attention
RoPE
```

There is currently no:

- SIMD-specific kernel path
- AVX-specific implementation
- BLAS dependency
- GPU kernel
- batching engine
- production thread scheduler

Correctness and observability still come before kernel optimization.

---

## Transformer Components

### Embedding

The embedding layer performs selected-row lookup instead of tracing the entire embedding matrix as touched for every token.

### Linear

`Linear` no longer assumes that every weight is an in-memory `Tensor`.

Conceptually it now owns a storage-aware weight:

```text
Linear
  |
  +--> Resident Tensor
  |
  +--> Disk-backed Tensor
  |
  +--> Cached Disk-backed Tensor
```

The forward path still performs normal matrix-vector multiplication once the weight tensor is available.

### Gated FFN

The FFN remains:

```text
gate = SiLU(W_gate * x)
up   = W_up * x

hidden = gate * up

output = W_down * hidden
```

### Attention

The current attention path includes:

```text
RMSNorm
   ↓
Q / K / V projections
   ↓
RoPE
   ↓
append K and V to KV cache
   ↓
attention over cached context
   ↓
output projection
   ↓
residual connection
```

### Transformer Block

The current block is effectively:

```text
input
  |
  v
attention block
  |
  v
FFN block
  |
  v
output
```

Both sub-blocks use pre-normalization and residual connections.

---

## KV Cache

The engine maintains separate key/value caches for each transformer layer during incremental generation.

The current implementation is deliberately simple and correctness-first. It stores cached values in vectors and materializes tensors when required by the attention path.

This is not yet an optimized production KV-cache layout.

---

## Greedy Generation

The inference layer currently supports deterministic greedy generation:

```text
start token
    ↓
model step
    ↓
logits
    ↓
argmax
    ↓
next token
    ↓
repeat
```

The sampler chooses the first index in the event of an exact tie.

---

## Custom `.mge` Model Format

`magic-engine` now has a minimal binary tensor container used for controlled storage experiments.

The current format is intentionally simple and is not intended to replace formats such as GGUF.

Header:

```text
8 bytes   magic = MAGICENG
u32       version = 1
u32       tensor count
```

Each tensor stores:

```text
u32       name length
bytes     UTF-8 tensor name
u32       rank
u64[]     dimensions
u64       element count
f32[]     little-endian tensor data
```

Current properties:

```text
dtype = f32 only
metadata = minimal
quantization = none
```

The important feature is not the format itself. The important feature is that tensors have deterministic byte offsets and can therefore be accessed independently from storage.

---

## Model Indexing

The loader can scan a model file without loading every tensor into RAM.

A tensor index entry records metadata such as:

```text
name
shape
data offset
byte length
```

`ModelIndex` provides name-based lookup and can load an individual indexed tensor directly from its file offset.

This separates:

```text
model structure discovery
```

from:

```text
model tensor materialization
```

That separation is foundational for storage-aware inference.

---

## Weight Storage Abstraction

Model weights can currently be represented approximately as:

```text
Weight::Resident
Weight::Disk
Weight::CachedDisk
```

### Resident

The tensor is already present in RAM.

### Disk

The tensor is read from its indexed position in the model file when required.

### CachedDisk

The tensor is loaded through a shared bounded RAM cache. A cache hit avoids another physical disk read.

The current `Linear` API keeps a convenience `forward()` path while the underlying implementation can propagate I/O errors through a fallible path. Full error propagation through every higher-level transformer layer remains future cleanup.

---

## Logical Weight Tracing

Tracing is a first-class part of the engine.

The logical trace answers:

```text
Which tensors did inference use?
How often were they used?
How many logical bytes were touched?
In what order were they used?
```

A logical event looks like:

```text
[trace] tensor=layers.0.attn.q_proj.weight bytes=16
```

For the current four-token toy generation run, the logical model path performs:

```text
48 tensor accesses
672 logical bytes touched
```

These numbers describe model computation traffic, not physical SSD traffic.

---

## Ordered Access Trace

The trace system now preserves individual access events in addition to aggregated totals.

This means calibration can recover a sequence such as:

```text
q
k
v
o
gate
up
down
lm_head
q
k
v
o
...
```

The ordered sequence is necessary for understanding cache reuse and not merely access frequency.

---

## Physical Disk-I/O Tracing

Logical access and physical storage access are measured separately.

`io_trace` records successful disk-backed tensor reads:

```text
tensor name
read count
total bytes read
```

This allows the engine to distinguish:

```text
logical tensor accesses = 48
```

from, for example:

```text
physical disk reads = 8
physical disk bytes = 136
```

when the entire disk-backed working set fits in the RAM cache.

---

## Shared Bounded RAM Cache

SSD-backed weights can share a byte-limited RAM cache.

Current behavior:

- Shared between disk-backed model weights
- Capacity is expressed in bytes
- Cache hits reuse the resident tensor
- Cache misses load from disk
- LRU eviction is used when the next tensor does not fit
- A tensor larger than the entire cache capacity bypasses the cache
- Disk I/O occurs outside the shared cache lock

The cache budget is currently configurable through:

```bash
MAGIC_RAM_CACHE_BYTES=<bytes>
```

For the toy model, the disk-backed weight working set is:

```text
q_proj      16 B
k_proj      16 B
v_proj      16 B
o_proj      16 B
gate        16 B
up          16 B
down        16 B
lm_head     24 B
----------------
total      136 B
```

---

## Cache Tracing

RAM-cache behavior is independently observable.

The cache trace records:

```text
hits
misses
inserts
evictions
bypasses
```

This exposed an important dense-model behavior in the current toy workload.

With a `64 B` LRU cache:

```text
cache hits      = 0
cache misses    = 32
cache inserts   = 32
cache evictions = 29
```

and physical storage traffic remains:

```text
disk reads      = 32
disk bytes read = 544
```

The RAM exists, but the cyclic access sequence causes complete LRU thrashing.

With a `136 B` cache:

```text
cache hits      = 24
cache misses    = 8
cache evictions = 0
```

and physical storage traffic falls to:

```text
disk reads      = 8
disk bytes read = 136
```

---

## Why 64 B LRU Thrashes

The disk-backed sequence is cyclic:

```text
q -> k -> v -> o -> gate -> up -> down -> lm_head
```

The next use of `q` occurs only after all seven other disk-backed weights have been touched.

For `q`:

```text
bytes between reuses = 120 B
q size               = 16 B
--------------------------------
LRU capacity required = 136 B
```

The same effective working-set requirement applies to the current cycle as a whole.

Therefore:

```text
64 B LRU < 136 B required
```

and every repeated access misses.

---

## Reuse-Distance Analysis

The engine now analyzes ordered trace events to measure reuse behavior.

For each candidate tensor it can report approximately:

```text
access count
reuse count
tensor size
minimum reuse distance
maximum reuse distance
required LRU bytes
```

Resident tensors such as norms and embeddings can be excluded from this analysis because they do not compete for the disk-weight RAM cache.

This moves the engine beyond simple frequency counting. Two weights with the same number of calls may behave very differently under a bounded cache depending on when those calls occur.

---

## Deliberate Pinned Placement

The engine can compare normal LRU caching against deliberate RAM placement.

A manual experimental policy pins the four attention projection matrices:

```text
q_proj
k_proj
v_proj
o_proj
```

Each is `16 B`, so together they consume exactly:

```text
64 B
```

At the same `64 B` RAM budget:

```text
                     LRU        pinned placement
------------------------------------------------
RAM budget           64 B       64 B
logical bytes        672        672
inference disk reads 32         16
inference disk bytes 544        288
output tokens        same       same
```

This demonstrates the main storage thesis of the project:

```text
same RAM capacity
+ better placement policy
= less SSD traffic
```

---

## Calibration and Automatic Placement

`MAGIC_PLACEMENT=auto` introduces an observe-then-place path.

Conceptually:

```text
PASS 1: calibration
    |
    +--> zero-byte RAM cache
    +--> run representative inference
    +--> capture aggregate accesses
    +--> capture ordered events
    +--> measure reuse behavior
    |
    v
build PlacementPlan
    |
    v
reload model
    |
    +--> pin selected tensors
    +--> leave remaining budget to cache
    |
    v
PASS 2: measured inference
```

Calibration statistics are cleared before the final inference pass so profiling work does not contaminate the final runtime metrics.

---

## Reuse-Aware Placement Planning

The current automatic planner uses measured access behavior rather than hardcoding semantic knowledge such as “attention weights are important.”

The planner considers:

```text
access frequency
tensor byte size
reuse distance
required LRU capacity
RAM budget
```

An important V1 rule is:

```text
if the observed reuse working set already fits in LRU:
    do not pin tensors unnecessarily
else:
    use deliberate placement
```

For the current toy workload:

### 64 B budget

```text
observed LRU requirement = 136 B
budget                   = 64 B
```

The planner enters deliberate-placement mode.

### 136 B budget

```text
observed LRU requirement = 136 B
budget                   = 136 B
```

Normal LRU already works, so deliberate pinning is unnecessary and the whole budget can remain available to the shared cache.

This is the first point where automatic placement makes an actual policy decision from observed execution behavior.

---

## Placement Configuration

Current experimental runtime configuration uses environment variables.

RAM budget:

```bash
MAGIC_RAM_CACHE_BYTES=64 cargo run
```

Placement modes:

```bash
MAGIC_PLACEMENT=lru cargo run
MAGIC_PLACEMENT=pinned-attention cargo run
MAGIC_PLACEMENT=auto cargo run
```

Combined example:

```bash
MAGIC_RAM_CACHE_BYTES=64 MAGIC_PLACEMENT=auto cargo run
```

---

## Storage-Cost Simulation

The current placement work is moving toward evaluating policies by replaying the calibration access stream before executing them for real.

The storage simulator models:

```text
pinned preload reads
pinned preload bytes
inference disk reads
inference disk bytes
cache hits
cache misses
cache evictions
cache bypasses
```

The important accounting rule is:

```text
total physical SSD cost
=
pinned preload cost
+
inference storage cost
```

This avoids pretending that pinned weights appeared in RAM for free.

For the current toy sequence, the expected comparison is:

```text
64 B LRU
    preload bytes   = 0
    inference bytes = 544
    total bytes     = 544

64 B pinned q/k/v/o
    preload bytes   = 64
    inference bytes = 288
    total bytes     = 352

136 B LRU
    preload bytes   = 0
    inference bytes = 136
    total bytes     = 136

136 B fully pinned
    preload bytes   = 136
    inference bytes = 0
    total bytes     = 136
```

The last comparison is especially important: moving I/O from inference time to startup time is not automatically a reduction in total physical I/O.

The next placement planner should use measured simulation results instead of relying only on heuristic ranking.

---

## Toy Model

The current custom toy model contains one tiny transformer layer and a tiny vocabulary.

The `.mge` file contains tensors including:

```text
tok_embeddings.weight
layers.0.attn.norm.weight
layers.0.attn.q_proj.weight
layers.0.attn.k_proj.weight
layers.0.attn.v_proj.weight
layers.0.attn.o_proj.weight
layers.0.ffn.norm.weight
layers.0.ffn.gate.weight
layers.0.ffn.up.weight
layers.0.ffn.down.weight
model.norm.weight
lm_head.weight
```

The existing toy model file is approximately:

```text
839 bytes
```

It is intentionally tiny so storage behavior can be reasoned about exactly before scaling to real model formats and model sizes.

---

## Measurement Layers

The engine now has several deliberately separate measurements.

### Logical trace

Answers:

```text
What did the model mathematically use?
```

### Disk-I/O trace

Answers:

```text
What did storage physically serve?
```

### RAM-cache trace

Answers:

```text
Why did a physical read happen or not happen?
```

### Ordered trace and reuse analysis

Answers:

```text
What access pattern caused the cache behavior?
```

### Placement simulation

Answers:

```text
What would a different placement policy cost before we run it?
```

Keeping these concepts separate prevents logical compute traffic, cache behavior, and physical storage traffic from being accidentally treated as the same metric.

---

## Trace State and Parallel Tests

Production tracing uses shared synchronized state.

Rust tests may execute concurrently, so test builds isolate trace state with thread-local storage.

This pattern is used for logical traces and physical I/O traces so tests do not contaminate one another.

It is important that summary functions compute totals while holding only one state access. Nested attempts to acquire the same non-reentrant mutex are deliberately avoided.

---

## Development

Format:

```bash
cargo fmt
```

Run Clippy with warnings treated as errors:

```bash
cargo clippy -- -D warnings
```

Run tests:

```bash
cargo test
```

Run the engine:

```bash
cargo run
```

Run the repository development script:

```bash
./scripts/start.sh
```

When inspecting `scripts/start.sh` output, the initial check/Clippy phase matters. Later tests or runtime output may still appear even after an earlier validation step has failed.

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

The project intentionally avoids external machine-learning frameworks at this stage.

---

## What Is Not Implemented Yet

The engine deliberately does not yet provide production versions of:

- Real tokenizer integration
- Real pretrained model loading
- GGUF loading
- Quantization
- Memory-mapped model tensors
- GPU execution
- VRAM allocation
- GPU/CPU cooperative execution
- SSD/RAM/VRAM multi-tier runtime placement
- Dynamic online re-placement
- Production-quality async prefetching
- SIMD-optimized kernels
- AVX-specific kernels
- BLAS-backed kernels
- Multithreaded compute kernels
- Continuous batching
- Production KV-cache layout
- Multi-head attention optimized for real model dimensions
- Model families such as Qwen or GLM

These are intentionally postponed until the storage-aware CPU architecture is understood and measurable.

---

## Current Milestone

The current milestone is no longer “implement attention.” That phase has been completed for the tiny engine.

The active storage milestone is:

```text
calibration trace
      ↓
ordered access profile
      ↓
reuse-distance analysis
      ↓
placement candidates
      ↓
cache / placement simulation
      ↓
choose the plan with the lowest measured storage cost
```

The immediate objective is to make the automatic planner evaluate candidate placements using simulated total physical SSD traffic:

```text
preload bytes + inference bytes
```

rather than choosing placements only from simple hotness heuristics.

---

## Longer-Term Direction

The intended system eventually becomes:

```text
Model File
    |
    v
Model Scan / Index
    |
    v
Calibration / Profiling
    |
    +--> access counts
    +--> access order
    +--> reuse distance
    +--> tensor sizes
    +--> measured storage cost
    |
    v
Placement Planner
    |
    +------> VRAM
    |
    +------> RAM
    |
    +------> SSD
    |
    v
Inference
    |
    v
Runtime Measurements
    |
    v
Future Placement Adaptation
```

A future model may approximately classify data as:

```text
hot  -> VRAM
warm -> RAM
cold -> SSD
```

but the classification must come from measured execution behavior rather than assumptions about tensor names.

Dense transformer models and mixture-of-experts models may require different placement strategies. Dense models often touch most weights every token, while MoE experts provide much more natural conditional placement targets.

---

## Architecture Progression

The project progression is currently:

```text
1. CPU primitives correctness                 DONE
2. Tiny network + logical tracing             DONE
3. Minimal transformer block                  DONE
4. Real tiny autoregressive model             DONE
5. Access profiling                           DONE
6. SSD-backed tensor access                   DONE
7. Bounded RAM cache                          DONE
8. Calibration / placement experiments        ACTIVE
9. GPU / VRAM support                         LATER
10. Dynamic placement                         LATER
```

The guiding principle remains unchanged:

```text
Understand the execution path first.
Measure storage behavior second.
Optimize only after both are visible.
```

That progression is `magic-engine`.
