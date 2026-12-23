Bilkul. Is baar doc **engine-first nahi, observation-first** hai. Matlab architecture pehle invent nahi karni; model access behavior observe karke architecture derive karni hai. Ye full replacement document hai.

````markdown
# magic-engine architecture

## 1. Goal

`magic-engine` ka goal pehle se decided LLM runtime architecture banana nahi hai.

Goal hai:

> Model execution ko instrument karke discover karna ki ek token generate karne ke liye model file ke exactly kaunse tensors aur kaunse bytes mathematically required hote hain.

Us observation ke basis par hum decide karenge:

- kya har token par required hai
- kya occasionally required hai
- kya repeatedly reused hota hai
- kya cold hai
- kya next token se pehle predict kiya ja sakta hai
- kya RAM me rehna chahiye
- kya SSD par reh sakta hai
- kya prefetch kiya ja sakta hai

Primary rule:

> Observe first. Understand second. Place third. Optimize last.

Architecture observation se emerge hogi.

---

## 2. Core Question

Project ka first important question ye nahi hai:

```text
Can we run an LLM fast?
````

Aur ye bhi nahi:

```text
Can we support GGUF?
```

Aur ye bhi nahi:

```text
Can we fit a model in RAM?
```

First question hai:

> One token generate karne ke liye model file ke exactly kaunse bytes mathematically required the?

Conceptually:

```text
Model File
    │
    v
Input Token
    │
    v
Forward Execution
    │
    v
Exact Weight Access Trace
    │
    v
Required File Regions
```

Example:

```text
token = 42

tok_embeddings.weight
offset = 12032
bytes  = 8192

layer0.attn.q_proj.weight
offset = 8032448
bytes  = 33554432

layer0.attn.k_proj.weight
offset = 41586880
bytes  = 8388608

layer0.attn.v_proj.weight
offset = 49975488
bytes  = 8388608
```

This trace is the foundation of the project.

---

## 3. Second Core Question

Once exact required bytes are known:

> In required bytes me se kitne next token ke liye pehle predict kiye ja sakte the?

Example:

```text
Tensor          T1   T2   T3   T4   Frequency
------------------------------------------------
embedding       ✓    ✓    ✓    ✓     100%
q_proj          ✓    ✓    ✓    ✓     100%
k_proj          ✓    ✓    ✓    ✓     100%
expert_03       ✗    ✓    ✓    ✗      50%
expert_19       ✓    ✗    ✗    ✗      25%
```

Ab useful questions naturally emerge hote hain:

```text
Which data is always required?

Which data is conditionally required?

Which data has predictable reuse?

Which data can remain on SSD?

Which data should be prefetched?

Which data should stay in RAM?
```

Storage architecture is trace ka output.

Trace storage architecture ka servant nahi hai.

---

## 4. Project Philosophy

Traditional approach:

```text
choose architecture
      ↓
implement loader
      ↓
implement cache
      ↓
implement offload
      ↓
benchmark
```

`magic-engine` approach:

```text
model
  ↓
execute
  ↓
observe
  ↓
measure
  ↓
understand access pattern
  ↓
derive requirements
  ↓
design storage behavior
```

In short:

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

We should not design a complex memory hierarchy before knowing what actual model execution requires.

---

## 5. Initial Scope

Current thinking should deliberately ignore:

* GPU
* VRAM
* CUDA
* Vulkan
* Metal
* distributed inference
* large compatibility layers

Initial physical system:

```text
CPU
 │
 ├── RAM
 │
 └── SSD
```

This is enough to answer the important early questions.

If CPU + RAM + SSD behavior is not understood, adding GPU only makes the experiment harder to reason about.

---

## 6. Minimal Execution Engine

We still need enough inference implementation to produce real access behavior.

But inference engine implementation is a means, not the research objective.

Minimum conceptual path:

```text
Token
  ↓
Embedding
  ↓
Transformer Layers
  ↓
Final Norm
  ↓
LM Head
  ↓
Logits
```

Within each transformer layer:

```text
input
  ↓
RMSNorm
  ↓
Q / K / V
  ↓
RoPE
  ↓
Attention
  ↓
Residual
  ↓
RMSNorm
  ↓
FFN / Experts
  ↓
Residual
```

The engine only needs enough correctness to make traces meaningful.

---

## 7. Why Correctness Comes First

A trace from incorrect inference is useless.

If attention, RoPE, normalization or FFN behavior is wrong:

```text
wrong computation
      ↓
wrong tensor accesses
      ↓
wrong conclusions
      ↓
wrong storage architecture
```

Therefore:

> Trace is valuable only after execution correctness is trusted.

Initial correctness path:

```text
primitive math
   ↓
transformer block
   ↓
real model
   ↓
reference comparison
   ↓
trusted trace
```

---

## 8. Trace Is a First-Class Output

Inference should not only produce:

```text
next_token = 421
```

It should also produce something like:

```text
token = 421

accesses:

tok_embeddings.weight
  logical_bytes = ...
  file_offset   = ...
  storage_bytes = ...

layer0.attn.q_proj.weight
  logical_bytes = ...
  file_offset   = ...
  storage_bytes = ...

layer0.ffn.down.weight
  logical_bytes = ...
  file_offset   = ...
  storage_bytes = ...
```

Eventually:

```text
token = 421

tensor = expert_7
required = true
predicted = true
source = RAM

tensor = expert_19
required = true
predicted = false
source = SSD
```

But prediction comes much later.

---

## 9. Different Kinds of Bytes

The project must distinguish multiple meanings of "bytes".

### Logical bytes

Data mathematically consumed by an operation.

Example:

```text
q_proj logical bytes = 32 MB
```

### Storage bytes

Actual encoded bytes stored in the model file.

Example:

```text
Q8 storage = 8 MB
decoded tensor = 32 MB
```

### Transferred bytes

Bytes physically moved:

```text
SSD -> RAM
```

These are different metrics.

They must not be mixed.

---

## 10. Tensor-Level Observation

First useful observation granularity is tensor-level.

For every tensor access collect:

```text
token number
tensor name
tensor shape
logical size
storage size
file offset
access count
```

Example:

```text
token=1
tensor=layer0.q_proj
offset=120000
storage_bytes=8388608
logical_bytes=33554432
```

This already lets us understand basic reuse.

---

## 11. Byte-Level Observation

Longer-term, tensor-level access may not be enough.

Some operations may mathematically require only part of a tensor.

Future question:

> Does an operation require the entire tensor, or only a specific file region?

Conceptually:

```text
Tensor
 ├── bytes 0..4095       required
 ├── bytes 4096..8191    not required
 └── bytes 8192..12287   required
```

Do not implement this complexity before tensor-level traces prove it is useful.

But the architecture should not assume forever that:

```text
tensor touched == entire tensor required
```

The eventual target is exact required bytes.

---

## 12. Token-to-Token Reuse

For multiple tokens:

```text
T1
 ↓
trace

T2
 ↓
trace

T3
 ↓
trace
```

Then compare.

For each tensor calculate:

```text
access frequency
reuse distance
consecutive reuse
conditional reuse
bytes per access
```

Example:

```text
tensor          hits    frequency
----------------------------------
embedding       1000    100%
q_proj          1000    100%
expert_3         520     52%
expert_19         21      2%
```

This is much more useful than blindly categorizing tensors by layer number.

---

## 13. Dense Models

Dense transformer models are useful for validating:

* transformer correctness
* tracing
* SSD-backed execution
* RAM caching
* transfer accounting

But dense models often touch most layer weights for every token.

Example:

```text
token
 ↓
all layers
 ↓
attention weights
 ↓
FFN weights
```

Therefore dense models may show limited conditional weight usage.

They are still valuable as a baseline.

---

## 14. Sparse / MoE Models

Sparse models are especially interesting for this project.

Conceptually:

```text
token
  ↓
router
  ↓
selected experts
```

Example:

```text
Token 1
  expert_3
  expert_8

Token 2
  expert_3
  expert_19

Token 3
  expert_8
  expert_11
```

Now model-file access becomes conditional.

This creates meaningful storage questions:

```text
expert_3 is hot
expert_19 is cold

Should both occupy the same RAM residency?
```

Probably not.

But the project should discover this from traces rather than assume it beforehand.

---

## 15. Storage Comes After Observation

Initial storage path:

```text
SSD
 ↓
RAM
 ↓
CPU
```

On tensor request:

```text
requested tensor
      │
      ├── RAM present
      │      ↓
      │   compute
      │
      └── RAM missing
             ↓
            SSD
             ↓
            RAM
             ↓
          compute
```

At first this implementation can be stupid.

Correctness matters more than policy quality.

---

## 16. First Storage Experiment

The first storage experiment should answer:

> Can inference remain identical when some required weights are not permanently resident in RAM?

Baseline:

```text
all weights in RAM
        ↓
output A
```

Experiment:

```text
some weights on SSD
        ↓
load on demand
        ↓
output B
```

Success:

```text
A == B
```

Only then optimize transfer behavior.

---

## 17. RAM Cache

After SSD-backed execution works:

```text
tensor request
      ↓
RAM cache lookup
      │
      ├── hit
      │    ↓
      │ compute
      │
      └── miss
           ↓
          SSD
           ↓
          RAM
           ↓
        compute
```

Initial policy can be simple.

Examples:

```text
LRU
frequency-based
manual pinning
```

The first goal is measurement.

Not finding the world's best cache policy.

---

## 18. Cache Metrics

For every workload record:

```text
hits
misses
inserts
evictions
bypasses
SSD reads
SSD bytes
```

Then correlate these with logical model access.

Example:

```text
logical tensor accesses = 1000
SSD reads               = 120
RAM hits                = 880
```

This tells us whether residency policy is helping.

---

## 19. Placement Must Come From Data

Do not begin with:

```text
first N layers -> RAM
remaining -> SSD
```

Instead collect:

```text
frequency
reuse distance
size
transfer cost
conditional probability
```

Then ask:

```text
Which bytes provide the most value if kept in RAM?
```

Possible future score:

```text
value_per_byte =
    expected_future_reuse
    × transfer_cost_saved
    ÷ resident_bytes
```

But do not freeze this formula yet.

First collect data.

---

## 20. Prediction Comes Later

Once token-to-token traces exist:

```text
history
  ↓
next required tensors
```

Then ask:

> Can future accesses be predicted early enough to hide SSD latency?

Example:

```text
token N computation
       │
       ├── currently computing layer 5
       │
       └── predict layer 9 expert
                 ↓
              prefetch
```

Potential flow:

```text
predict
   ↓
SSD read starts early
   ↓
data arrives before use
   ↓
latency hidden
```

This may eventually be more important than simple caching.

But prediction must be justified by trace evidence.

---

## 21. Model Formats Are Plumbing

Model formats are not the project.

Whether source weights come from:

```text
Hugging Face
safetensors
GGUF
custom format
```

is secondary.

External model handling should be minimal.

Preferred approach:

```text
external weights
      ↓
small one-time converter
      ↓
native representation
      ↓
magic-engine experiment
```

Do not build a universal compatibility framework unless experiments require it.

---

## 22. Native Model Representation

A native format is useful because it gives us control over:

```text
tensor offsets
tensor names
storage encoding
random access
storage byte accounting
```

Conceptually:

```text
Model File
  │
  ├── metadata
  ├── tensor index
  └── tensor payloads
```

The native format exists to support experiments.

It should remain simple.

Do not turn it into another universal model ecosystem.

---

## 23. Quantization

Quantization matters because storage bytes and compute bytes differ.

Example:

```text
SSD:
Q8 tensor = 8 MB

RAM:
decoded F32 = 32 MB
```

Questions become:

```text
Should tensor remain compressed in RAM?

Should it decode on demand?

Should decoded tensor be cached?

Does decoding cost less than SSD transfer?
```

These are future experiments.

Do not prematurely support many quantization formats.

---

## 24. Current Development Progress

### Primitive CPU math

Implemented:

```text
Tensor
dot
matvec
Linear
basic activation
```

### Transformer math

Implemented / developed:

```text
RMSNorm
RoPE
attention
multi-head attention
grouped-query attention
residual blocks
FFN
transformer block
KV cache
token generation
```

### Observation

Implemented initial forms:

```text
logical tensor trace
tensor access count
logical bytes touched
```

### Storage

Implemented initial forms:

```text
disk-backed weights
RAM cache
disk I/O trace
cache trace
```

### Placement experiments

Implemented initial forms:

```text
manual placement
reuse analysis
placement simulation
placement plans
```

These are experimental tools.

They are not the final architecture.

---

## 25. Important Correction

The project should not continue by adding compatibility layers.

Current priority is not:

```text
more GGUF support
more architectures
more quant types
more loaders
```

Current priority is:

> Put realistic model weights through the existing execution path and observe real access behavior.

---

## 26. Immediate Next Experiment

Choose one small real transformer model.

Requirements:

```text
small enough to inspect
architecture close to existing math
easy reference implementation
```

Then:

```text
real weights
    ↓
minimal conversion
    ↓
magic-engine representation
```

No generic model framework.

---

## 27. Correctness Experiment

Use the same input token IDs in:

```text
reference implementation
```

and:

```text
magic-engine
```

Compare:

```text
logits
```

Success condition:

```text
reference logits
       ≈
magic-engine logits
```

Until this is true, storage traces should not be treated as authoritative.

---

## 28. First Real Trace Experiment

Once logits are correct:

Generate one token.

Record:

```text
tensor name
file offset
storage bytes
logical bytes
access order
```

Produce:

```text
Token 1 Required Data
=====================

tensor                    offset        bytes
------------------------------------------------
tok_embeddings.weight     ...
layer0.attn.q_proj         ...
layer0.attn.k_proj         ...
layer0.attn.v_proj         ...
...
```

This is the project's first major experimental result.

---

## 29. Multi-Token Experiment

Next:

```text
Token 1 trace
Token 2 trace
Token 3 trace
...
```

Build:

```text
Tensor        T1   T2   T3   T4   Frequency
------------------------------------------------
embedding     ✓    ✓    ✓    ✓     100%
q_proj        ✓    ✓    ✓    ✓     100%
...
```

For sparse models:

```text
expert_3      ✗    ✓    ✓    ✗      50%
expert_19     ✓    ✗    ✗    ✗      25%
```

Now real storage hypotheses can begin.

---

## 30. First Hypotheses

Possible observations:

### Case A

```text
Tensor used every token
```

Hypothesis:

```text
keeping it in RAM may be valuable
```

### Case B

```text
Tensor used once every 100 tokens
```

Hypothesis:

```text
keeping it permanently resident may be wasteful
```

### Case C

```text
Tensor usage predictable one layer earlier
```

Hypothesis:

```text
prefetch may hide SSD latency
```

These remain hypotheses until measured.

---

## 31. Experimental Loop

The project should repeatedly follow:

```text
Observe
   ↓
Form hypothesis
   ↓
Implement smallest experiment
   ↓
Measure
   ↓
Keep or reject idea
```

Not:

```text
Imagine future architecture
   ↓
build 20 abstractions
   ↓
hope they matter
```

---

## 32. What We Deliberately Do Not Design Yet

Do not design until evidence requires them:

```text
GPU abstraction
VRAM tier
CUDA kernels
universal model loader
multiple model architectures
many quantization formats
complex async I/O
prediction networks
expert-placement algorithms
distributed execution
batch scheduling
large plugin architecture
```

No "future-proofing" abstractions without an immediate experiment.

---

## 33. CPU + RAM + SSD Scope

For now the physical experiment is:

```text
               CPU
                ▲
                │
               RAM
                ▲
                │
               SSD
```

Questions:

```text
What must enter RAM?

How long should it remain?

What can stay on SSD?

When should it be fetched?

Can the next fetch be predicted?
```

This is enough work for the current research phase.

---

## 34. Success Milestones

### Milestone 1

Correct tiny transformer math.

### Milestone 2

Correct real-model forward pass.

### Milestone 3

One-token exact tensor access trace.

### Milestone 4

Multi-token reuse trace.

### Milestone 5

SSD-backed inference with identical output.

### Milestone 6

RAM cache reduces physical SSD traffic.

### Milestone 7

Observed traces produce better placement than naive caching.

### Milestone 8

Prefetch prediction reduces waiting without changing output.

### Milestone 9

Sparse / MoE workload exposes conditional weight access.

### Milestone 10

Storage policy adapts from observed behavior.

---

## 35. The Key Metric

Eventually performance matters.

But the first interesting metric is not tokens/sec.

It is:

```text
required_model_bytes_per_token
```

Then:

```text
actual_SSD_bytes_per_token
```

Then:

```text
avoidable_SSD_bytes_per_token
```

And later:

```text
predictable_future_bytes_per_token
```

These metrics directly describe the problem we are trying to understand.

---

## 36. Main Research Questions

In order:

```text
1. What exact model data is required for one token?

2. What repeats across tokens?

3. What access is conditional?

4. What data can remain outside RAM?

5. What data is worth caching?

6. What future access can be predicted?

7. How early can it be predicted?

8. Can prediction hide SSD transfer latency?

9. How does this behavior change for sparse / MoE models?
```

Everything else is secondary.

---

## 37. Architecture Principle

Do not make the model fit a pre-designed runtime architecture.

Instead:

> Observe how the model actually behaves and let the runtime architecture emerge from those observations.

That means:

```text
Model behavior
      ↓
evidence
      ↓
storage requirements
      ↓
runtime design
```

Not the reverse.

---

## 38. Final Direction

The long-term system may eventually look like:

```text
Model
  ↓
Execution
  ↓
Access History
  ↓
Reuse / Prediction
  ↓
Storage Decisions
  ↓
SSD / RAM
  ↓
next execution
```

But even this should evolve from measurements.

The project should always be willing to discard an architecture idea if traces prove it unnecessary.

---

## 39. Core Rule

The defining rule of `magic-engine` is:

> Observe first. Place second. Optimize last.

More explicitly:

```text
Do not guess what should be hot.

Measure what is actually used.

Do not guess what should stay in RAM.

Measure reuse.

Do not guess what should be prefetched.

Measure predictability.

Do not build architecture first.

Let evidence force the architecture.
```

That is `magic-engine`.

````

Ab doc ka center finally **“LLM engine kaise banayein”** nahi hai.

Center hai:

```text
1 token
   ↓
exactly kya required tha?
   ↓
next token ke liye kya predict ho sakta tha?
````

Baaki engine, cache, SSD, model format, quantization sab isi experiment ko enable karne ke tools hain.
