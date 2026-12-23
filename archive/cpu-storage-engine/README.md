# magic-engine

A Rust-first experimental language-model runtime focused on understanding and optimizing how model weights move through CPU, RAM, and storage during inference.

The project follows one core principle:

```text
Observe first.
Place second.
Optimize last.
```

The intended user-facing direction is deliberately simple:

```text
MODEL WEIGHTS
     ↓
 magic-engine
     ↓
    RUN
```

No Python runtime, PyTorch runtime, Transformers runtime, llama.cpp runtime, or user-facing standalone converter.

---

## Current Status

`magic-engine` can now execute a complete forward step using a real GGUF language model.

First validated real model:

```text
SmolLM2-135M-Instruct-f16.gguf
```

Observed metadata:

```text
architecture       : llama
vocab size         : 49152
hidden size        : 576
transformer layers : 30
attention heads    : 9
KV heads           : 3
FFN size           : 1536
context length     : 8192
RoPE theta         : 100000
RMSNorm epsilon    : 0.00001
BOS token          : 1
EOS token          : 2
```

A real full-model inference step completed successfully:

```text
start token           : 1
first predicted token : 28
layer 0 cache entries : 1
tensor accesses       : 273
```

The 273 model accesses correspond to:

```text
30 transformer layers × 9 tensors/layer = 270
+ token embeddings
+ final RMSNorm
+ LM head
= 273
```

This proves the real 30-layer model path is executing through the Rust runtime.

---

## Runtime Architecture

The project is being developed around this execution philosophy:

```text
MODEL
  ↓
TRACE
  ↓
PATTERN
  ↓
REQUIREMENT
  ↓
ARCHITECTURE
```

The engine does not only ask whether inference worked. It also asks:

```text
Which model bytes were required?
When were they required?
How often were they reused?
Which regions were stable?
Which regions changed per token?
What came from RAM?
What came from storage?
What should be pinned or cached?
```

---

## Implemented Runtime Components

The runtime currently includes:

- Tensor representation
- Matrix-vector multiplication
- Linear layers
- SiLU
- Element-wise multiplication and addition
- RMSNorm
- Configurable RMSNorm epsilon
- Gated feed-forward network
- Residual connections
- Token embeddings
- Q/K/V projections
- Multi-head attention
- Grouped-query attention (GQA)
- RoPE with configurable base
- KV cache
- Transformer blocks
- Multi-layer transformer execution
- Final normalization
- LM head
- Greedy / argmax generation
- Real-model forward execution

---

## Grouped-Query Attention

For SmolLM2:

```text
query heads : 9
KV heads    : 3
head dim    : 64
```

Compact K/V width:

```text
3 × 64 = 192
```

Query width:

```text
9 × 64 = 576
```

The runtime validates GQA head-count relationships and compact K/V projection shapes.

---

## Native Model File Format

`magic-engine` has an internal native model format. Current version:

```text
V5
```

V5 includes:

- Base model metadata
- Attention architecture metadata
- Normalization metadata
- Explicit tensor dtype
- Q8 tensor support
- Indexed tensor storage

Model metadata includes:

```text
vocab_size
hidden_size
layer_count
rope_theta
```

Attention metadata includes:

```text
num_attention_heads
num_key_value_heads
```

Normalization metadata includes:

```text
rms_norm_epsilon
```

The native `.mge` file is an internal execution/cache format. Users are not expected to create it manually.

---

## GGUF Support

Implemented GGUF functionality includes:

- GGUF magic validation
- GGUF version validation
- Metadata parsing
- Tensor descriptor parsing
- Alignment handling
- F32 tensor loading
- F16 tensor loading
- F16 → F32 runtime conversion
- Explicit rejection of unsupported tensor types
- Architecture detection
- Model metadata extraction
- Special-token metadata extraction
- Tensor-name mapping
- GGML matrix-shape conversion
- Tied embedding handling
- Runtime shape validation

The current real import path accepts:

```text
llama
```

Unsupported architectures are intended to fail explicitly instead of being silently misinterpreted.

---

## GGUF Tensor Mapping

```text
token_embd.weight
    → tok_embeddings.weight

blk.N.attn_norm.weight
    → layers.N.attn.norm.weight

blk.N.attn_q.weight
    → layers.N.attn.q_proj.weight

blk.N.attn_k.weight
    → layers.N.attn.k_proj.weight

blk.N.attn_v.weight
    → layers.N.attn.v_proj.weight

blk.N.attn_output.weight
    → layers.N.attn.o_proj.weight

blk.N.ffn_norm.weight
    → layers.N.ffn.norm.weight

blk.N.ffn_gate.weight
    → layers.N.ffn.gate.weight

blk.N.ffn_up.weight
    → layers.N.ffn.up.weight

blk.N.ffn_down.weight
    → layers.N.ffn.down.weight

output_norm.weight
    → model.norm.weight

output.weight
    → lm_head.weight
```

SmolLM2 does not contain a separate `output.weight`. Its token embeddings are tied, so the importer reuses the token embedding tensor as `lm_head.weight`.

---

## GGML Shape Conversion

GGUF stores matrix dimensions in GGML order. Runtime 2D shapes are reversed while underlying element order is preserved.

Examples:

```text
GGUF token_embd.weight [576, 49152]
Runtime                 [49152, 576]

GGUF attn_k             [576, 192]
Runtime                 [192, 576]

GGUF ffn_gate           [576, 1536]
Runtime                 [1536, 576]

GGUF ffn_down           [1536, 576]
Runtime                 [576, 1536]
```

---

## Automatic GGUF Execution Cache

Current real-model execution path:

```text
GGUF
  ↓
Rust importer
  ↓
canonical runtime tensors
  ↓
automatic internal V5 cache
  ↓
TinyLanguageModel
  ↓
inference
```

The cache is created automatically under:

```text
models/.magic-engine-cache/
```

The user does not manually create or manage it.

---

## First Real GGUF Run

Command:

```bash
cargo run --release --bin magic-engine -- \
  models/SmolLM2-135M-Instruct-f16.gguf
```

The engine successfully:

1. Detected the GGUF model.
2. Imported architecture and model metadata.
3. Imported 273 runtime tensors.
4. Built an internal V5 execution cache.
5. Loaded the model through the existing runtime.
6. Started from BOS token `1`.
7. Executed all 30 transformer layers.
8. Produced a 49152-wide logits vector.
9. Selected the next token using argmax.

Observed result:

```text
REAL MODEL FORWARD COMPLETE

generated tokens: [1, 28]
first predicted token: 28
layer 0 cache entries: 1
tensor accesses: 273
total bytes touched: 538062336
```

---

## Current Real-Model Storage Behavior

The current internal cache for the F16 SmolLM2 model is:

```text
651322674 bytes
```

The source GGUF is approximately 259 MiB.

The native cache is larger because the first correctness implementation expands F16 tensors to F32 runtime tensors. This is intentional for the initial correctness milestone and is not the final storage architecture.

---

## Current RAM-Cache Behavior

The first real-model run inherited the old toy-model RAM cache default:

```text
136 bytes
```

With that intentionally absurd budget, the real-model run observed:

```text
cache hits     : 0
cache misses   : 211
cache inserts  : 0
cache bypasses : 211
```

Inference storage traffic:

```text
disk reads      : 211
disk bytes read : 537919488
```

This confirms the storage tracing correctly exposes the cost of an undersized RAM cache.

A model-aware RAM budget is a near-term task.

---

## Tracing

Tracing is a first-class runtime feature.

The engine can record:

- Tensor name
- Logical bytes touched
- Access order
- Token context
- Model-file byte ranges
- Storage reads
- Cache hits and misses
- Cache insertions
- Cache evictions
- Cache bypasses

Example real-model trace:

```text
[trace] tensor=layers.0.attn.q_proj.weight bytes=1327104
[trace] tensor=layers.0.attn.k_proj.weight bytes=442368
[trace] tensor=layers.0.attn.v_proj.weight bytes=442368
[trace] tensor=layers.0.ffn.gate.weight bytes=3538944
```

---

## Byte Requirement Analysis

The engine can classify model-byte requirements as:

```text
stable
variable
intermittent
```

Meaning:

```text
stable
    same exact logical region whenever required

variable
    required every token but exact region changes

intermittent
    absent on one or more token steps
```

The toy-model analysis demonstrated:

```text
stable exact bytes required every token : 90
variable bytes required every token     : 8
```

---

## Predictability Analysis

The runtime also experiments with predicting future model-byte requirements from previous token observations.

Current experimental rules include:

- Stable-region prediction after repeated observation
- Token-specific reuse of previously observed regions

In the toy sequence, observed prediction coverage reached:

```text
T2 coverage: 91.8%
T3 coverage: 100.0%
```

This work feeds future storage-placement decisions.

---

## Storage Layer

Implemented storage components include:

- Indexed tensor loading
- Resident weights
- Disk-backed weights
- Shared RAM cache
- LRU behavior
- Q8 storage
- Storage read tracing
- Cache tracing
- Placement simulation
- Pinned placement
- Automatic placement planning
- Encoded-size vs resident-size accounting

---

## Q8 Support

The internal native model format supports Q8 tensors.

Current Q8 work includes:

- Quantization
- Dequantization
- Encoded payload accounting
- Resident RAM accounting
- Storage-vs-RAM size distinction
- Placement planner integration

The current real SmolLM2 correctness path keeps imported tensors as F32. Real GGUF quantized execution is not yet active.

---

## Placement Policies

The native/toy path currently supports:

```text
lru
pinned-attention
auto
```

Environment variable:

```bash
MAGIC_PLACEMENT=lru
MAGIC_PLACEMENT=pinned-attention
MAGIC_PLACEMENT=auto
```

Automatic placement uses observed runtime traces to construct a placement plan.

The current real GGUF bridge initially uses LRU while real-model correctness is being established.

---

## Testing

Most recently verified full suite before the final real-model CLI wiring:

```text
257 unit tests passed
3 integration tests passed
0 failed
```

The suite covers areas including:

- Tensor operations
- Attention
- GQA
- RoPE
- RMSNorm
- FFN
- KV cache
- Embeddings
- Logits
- Generation
- GGUF parsing
- F16 conversion
- Model-file versions
- V5 normalization metadata
- Q8 storage
- Disk-backed weights
- RAM caching
- Placement
- Trace analysis
- Byte requirements
- Predictability analysis

After the later CLI/runtime wiring, the real SmolLM2 release run also completed successfully.

A fresh full `cargo test` and strict Clippy pass should remain part of the normal development loop after each milestone.

---

## Development Commands

Format:

```bash
cargo fmt
```

Check:

```bash
cargo check
```

Strict Clippy:

```bash
cargo clippy --all-targets --all-features -- -D warnings
```

Tests:

```bash
cargo test
```

Run the native/toy path:

```bash
cargo run --bin magic-engine
```

Run a GGUF model:

```bash
cargo run --release --bin magic-engine -- \
  models/SmolLM2-135M-Instruct-f16.gguf
```

---

## Environment Variables

RAM cache budget:

```bash
MAGIC_RAM_CACHE_BYTES=<bytes>
```

Placement policy:

```bash
MAGIC_PLACEMENT=lru
MAGIC_PLACEMENT=pinned-attention
MAGIC_PLACEMENT=auto
```

Number of generated tokens for the current raw-token real-model milestone:

```bash
MAGIC_MAX_NEW_TOKENS=1
```

Legacy/native model path:

```bash
MAGIC_MODEL_PATH=<path>
```

A CLI model argument takes precedence in the current executable.

---

## Current Limitations

### Tokenizer

The GGUF contains tokenizer metadata including:

```text
tokenizer.ggml.model = gpt2
tokenizer.ggml.pre = smollm
tokenizer.ggml.tokens
tokenizer.ggml.merges
tokenizer.chat_template
```

The engine currently reads special-token IDs needed for the raw BOS-token forward milestone, but full text tokenization and decoding are not wired yet.

Current real-model input is therefore still a raw token ID.

### Text Generation

Current verified boundary:

```text
BOS token
   ↓
model
   ↓
next token ID
```

Target boundary:

```text
"Hello"
   ↓
tokenizer
   ↓
token IDs
   ↓
model
   ↓
generated token IDs
   ↓
decoder
   ↓
text
```

### Performance

Current CPU kernels prioritize correctness and observability.

Not yet optimized for:

- SIMD
- Multithreading
- Fused kernels
- mmap
- Direct GGUF-backed execution
- Efficient F16 execution
- Quantized GGUF execution
- Batching

### Native Cache Size

Current GGUF import expands F16 weights into F32 native tensors.

Future directions include:

- Direct GGUF-backed disk weights
- F16-native storage
- On-demand decoding
- Quantized execution
- Improved tied-weight representation

---

## Next Milestones

Immediate development sequence:

```text
1. Real-model RAM-budget handling
        ↓
2. GGUF tokenizer in Rust
        ↓
3. Text → token IDs
        ↓
4. Multi-token generation
        ↓
5. Token IDs → text
        ↓
6. Chat-template support
        ↓
7. Leaner/direct GGUF execution
        ↓
8. Storage and placement optimization
```

The next major user-facing target is simple model execution from weights, followed by text input/output without any external runtime or manual conversion step.

---

## Project Direction

The long-term goal is not simply another model runner.

The project is exploring a storage-aware inference architecture where observed execution behavior informs model-weight placement.

```text
MODEL
  ↓
OBSERVE ACCESS
  ↓
DISCOVER PATTERN
  ↓
ESTIMATE REQUIREMENT
  ↓
CHOOSE PLACEMENT
  ↓
RAM / SSD
  ↓
INFERENCE
```

Current hardware focus:

```text
CPU
RAM
SSD
```

GPU/VRAM work is not part of the current milestone.

---

## Current Milestone Summary

`magic-engine` has crossed the boundary from a toy transformer runtime to real-model execution:

```text
SmolLM2-135M-Instruct-f16.gguf
             ↓
        magic-engine
             ↓
       Rust GGUF import
             ↓
 internal native execution cache
             ↓
      TinyLanguageModel
             ↓
        BOS token 1
             ↓
   30 transformer layers
             ↓
      49152 logits
             ↓
       argmax token 28
```

That path has executed successfully.

The next question is no longer:

```text
Can the engine run real model weights?
```

It is now:

```text
Can the engine turn text into tokens,
run the model,
and turn generated tokens back into text?
```

That is the next milestone.
