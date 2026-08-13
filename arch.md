# magic-engine architecture

## 1. Goal

`magic-engine` ka goal ek simple local LLM inference engine banana hai jo pehle CPU par correct inference prove kare, phir model-weight access patterns observe kare, aur us data ke basis par weights ko SSD, RAM aur VRAM ke beech intelligently place kare.

Primary rule:

> Observe first. Place second. Optimize last.

Speed V0 ka goal nahi hai. Correctness aur visibility pehle aayegi.

---

## 2. Final Direction

Long-term execution hierarchy:

```text
                ┌─────────────┐
                │    Model    │
                └──────┬──────┘
                       │
                       v
                ┌─────────────┐
                │ Model Scan  │
                └──────┬──────┘
                       │
                       v
                ┌─────────────┐
                │ Calibration │
                │ / Profiling │
                └──────┬──────┘
                       │
                       v
                ┌─────────────┐
                │ Placement   │
                │    Plan     │
                └──────┬──────┘
                       │
              ┌────────┼────────┐
              v        v        v
            VRAM      RAM      SSD
           hottest    warm     cold
              \        |       /
               \       |      /
                └───────┴─────┘
                        │
                        v
                  Inference
```

The runtime should eventually decide where a tensor or expert should live based on actual usage.

---

## 3. Current V0 Architecture

Right now the engine stays intentionally tiny.

```text
Tensor
  │
  v
Linear
  │
  v
matvec()
  │
  ├──> trace weight access
  │
  v
Tensor output
```

Current responsibilities:

- `tensor`
  - owns shape and `f32` data
  - validates tensor size
  - reports byte size

- `ops`
  - contains primitive CPU math
  - currently `dot` and `matvec`

- `layers`
  - combines primitive operations into reusable neural-network layers
  - currently `Linear`

- `trace`
  - records logical weight accesses
  - later becomes the source of profiling data

- `loader`
  - currently only basic file inspection
  - later loads real model metadata and tensors

- `storage`
  - currently only represents storage tiers
  - later manages SSD, RAM and VRAM placement

- `inference`
  - will eventually own forward-pass state and token generation

---

## 4. Project Structure

```text
magic-engine/
├─ src/
│  ├─ main.rs
│  ├─ tensor/
│  │  └─ mod.rs
│  ├─ ops/
│  │  ├─ mod.rs
│  │  └─ matvec.rs
│  ├─ layers/
│  │  ├─ mod.rs
│  │  └─ linear.rs
│  ├─ trace/
│  │  └─ mod.rs
│  ├─ model/
│  │  └─ mod.rs
│  ├─ loader/
│  │  └─ mod.rs
│  ├─ storage/
│  │  └─ mod.rs
│  └─ inference/
│     └─ mod.rs
├─ tests/
├─ models/
├─ scripts/
├─ Cargo.toml
└─ rust-toolchain.toml
```

---

## 5. Development Phases

### Phase 0 — Primitive CPU path

Goal:

```text
input -> weight -> CPU compute -> output
```

Tasks:

- Tensor
- dot
- matvec
- Linear
- weight-access trace

Success condition:

- math is correct
- tests pass
- every weight access can be observed

---

### Phase 1 — Tiny neural network

Goal:

```text
input
  ↓
Linear
  ↓
activation
  ↓
Linear
  ↓
output
```

Why:

We need multiple layers before tracing becomes useful.

Add only:

- second Linear layer
- one simple activation
- better trace summary

Example trace:

```text
layer0.weight    calls=1    bytes=64
layer1.weight    calls=1    bytes=128
```

---

### Phase 2 — Minimal transformer block

Goal:

Build one transformer-style block ourselves.

Expected path:

```text
input
  ↓
RMSNorm
  ↓
Q / K / V projections
  ↓
RoPE
  ↓
attention
  ↓
residual
  ↓
RMSNorm
  ↓
FFN
  ↓
residual
```

At this point we still use hardcoded or generated tiny weights.

No real model format yet.

---

### Phase 3 — Real tiny model

Goal:

Load one tiny compatible model and generate real output.

Choose only:

- one architecture
- one dtype / quantization initially
- one tokenizer
- one model format

No attempt to support everything.

Pipeline:

```text
model file
   ↓
loader
   ↓
Tensor objects
   ↓
transformer forward
   ↓
logits
   ↓
next token
```

Success condition:

> A real small model generates coherent text using our own engine.

---

### Phase 4 — Access profiler

Now we answer the important question:

> For each generated token, exactly which weights were required?

Collect:

- tensor name
- tensor size
- layer
- access count
- token number
- total bytes touched
- reuse frequency

Example:

```text
tensor                  hits    bytes
--------------------------------------
layer0.q_proj             32     4 MB
layer0.k_proj             32     1 MB
layer0.v_proj             32     1 MB
expert_03                 21    64 MB
expert_19                  2    64 MB
```

---

### Phase 5 — SSD-backed tensors

First storage experiment:

```text
SSD
 ↓
RAM buffer
 ↓
CPU compute
```

Do not optimize yet.

A tensor may live on disk and be loaded only when needed.

Success condition:

> The model still generates the same output even when selected weights are not permanently resident in RAM.

---

### Phase 6 — RAM cache

Add a simple cache:

```text
requested tensor
      │
      ├── RAM hit -> compute
      │
      └── RAM miss
             ↓
            SSD
             ↓
            RAM
             ↓
          compute
```

Start with a basic policy.

Possible first policy:

```text
most frequently used tensors stay in RAM
```

No clever prediction yet.

---

### Phase 7 — Calibration / placement pass

Before inference:

```text
model load
   ↓
structure scan
   ↓
short calibration workload
   ↓
usage statistics
   ↓
placement plan
```

Classification:

```text
always used       -> fastest available memory
frequently used   -> warm cache
rarely used       -> SSD
```

The plan is only an initial placement hint.

Runtime remains free to adapt later.

---

### Phase 8 — GPU / VRAM tier

Only after CPU + SSD + RAM behavior works.

Final hierarchy:

```text
VRAM
 ↓
RAM
 ↓
SSD
```

Likely placement:

- always-used compute-heavy weights -> VRAM
- hot experts -> VRAM
- warm experts -> RAM
- cold experts -> SSD
- KV cache placement decided separately

GPU should not blindly receive "maximum layers".

Placement should be based on value per byte.

---

### Phase 9 — Dynamic placement

Eventually the engine observes runtime usage and moves weights:

```text
cold -> warm -> hot

SSD -> RAM -> VRAM
```

and the reverse when usage drops:

```text
VRAM -> RAM -> SSD
```

Possible future score:

```text
placement_score =
    reuse_probability
    × access_frequency
    × compute_benefit
    ÷ transfer_cost
```

This is future work, not V0.

---

## 6. Trace Philosophy

Tracing is a first-class engine feature.

We do not want only:

```text
"model generated token"
```

We want:

```text
"what exactly was required to generate this token?"
```

Eventually a token trace may look like:

```text
token=42

layer0.q_proj
  tier=VRAM
  bytes=4MB
  hit=true

layer0.expert_7
  tier=SSD
  bytes=64MB
  hit=false
  promoted_to=RAM
```

This information becomes the input to placement decisions.

---

## 7. Storage Abstraction

Compute code should ideally not care where a tensor physically lives.

Future conceptual interface:

```text
TensorHandle
    │
    v
StorageManager
    │
    ├── VRAM
    ├── RAM
    └── SSD
```

The math layer asks for tensor data.

The storage layer decides how to make it available.

This separation matters because we want to change storage strategy without rewriting transformer math.

---

## 8. Things We Are Deliberately NOT Doing Yet

Do not add these until required:

- CUDA
- Vulkan
- Metal
- SIMD optimization
- multithreading complexity
- batching
- distributed inference
- multiple model architectures
- multiple model formats
- multiple quantization formats
- asynchronous prefetch
- expert prediction
- sophisticated cache replacement
- custom GPU kernels

If a feature does not help prove the current phase, it waits.

---

## 9. Immediate Next Steps

Current state:

```text
Tensor -> Linear -> matvec -> trace -> output
```

Next:

```text
Step 1
Two Linear layers

Step 2
Simple activation

Step 3
Trace summary

Step 4
Tiny transformer primitives

Step 5
One real tiny model
```

We should not touch SSD placement until a small real model can generate correct output.

---

## 10. Core Rule

Every phase should answer one question.

```text
Can we compute correctly?
        ↓
Can we observe what was used?
        ↓
Can we load only what is required?
        ↓
Can we keep frequently used data closer?
        ↓
Can we predict what will be required next?
        ↓
Can CPU, RAM, SSD and GPU work together?
```

That progression is `magic-engine`.
