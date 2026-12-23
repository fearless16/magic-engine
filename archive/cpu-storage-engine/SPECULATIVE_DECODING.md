# Magic Engine: Speculative Matrix-Matrix Architecture

## The Goal
The ultimate physical limitation of LLMs on consumer hardware is SSD I/O bandwidth. While we have maximized NVMe saturation (Queue Depth = 4, 4.25 GB/s, 8.5 tokens/sec), the fundamental autoregressive decoding loop wastes 99% of this bandwidth by reading the entire weight matrix $W$ to process a single token vector $x_t$.

To mathematically bypass this physical limit without introducing quantization bias or approximations, we must fold the temporal dimension into the spatial (batch) dimension using **Speculative Decoding**.

## The Mathematical Reformulation

Current `ops::matvec`:
$$ y = W \cdot x $$
- $W$: `[rows, columns]` (Streaming from SSD)
- $x$: `[columns]` (In RAM)
- Output: `[rows]`
- I/O Cost: 1 SSD read per generated token.

New `ops::matmat`:
$$ Y = W \cdot X $$
- $W$: `[rows, columns]` (Streaming from SSD)
- $X$: `[batch, columns]` (In RAM, containing $x_t, x_{t+1}, \dots, x_{t+K}$)
- Output: `[rows, batch]`
- I/O Cost: 1 SSD read per $K$ generated tokens!

## Implementation Plan (Zero-Bug Guarantee)

To transition the codebase without introducing bugs, we will implement this in three strict, mathematically verifiable phases.

### Phase 1: Tensor dimensionality upgrades
1. **Update `Tensor` struct**: Ensure shape tracking natively supports 2D inputs for activations.
2. **Implement `ops::matmat`**: Write a highly optimized, Rayon-parallel Matrix-Matrix multiplication routine.
   - **Testing strategy**: Generate random matrices of dimensions $W [M, N]$ and $X [B, N]$. Compute `matmat(W, X)`. Verify that iterating $B$ times over `ops::matvec(W, X[i])` produces the exact same bit-for-bit floating-point output.

### Phase 2: Layer & KV Cache Refactor
1. **Batched Attention**: `Attention::forward` must compute $Q, K, V$ for the entire speculative batch $[B, N]$.
2. **Causal Masking**: The Attention Softmax must strictly apply a causal mask so that speculative token $t+1$ does not attend to speculative token $t+2$.
3. **KV Cache Insertion**: The KV cache must accept contiguous chunks of $B$ tokens at once.

### Phase 3: The Speculative Evaluator (Draft-Free)
To avoid the complexity of training and managing a separate "draft" model, we will implement **Prompt Lookup Decoding**:
1. When generating a token, we search the most recent $N$-gram (e.g., last 3 tokens) against the KV Cache history.
2. If we find a match, we extract the subsequent $K$ tokens from the history.
3. We feed these $K$ tokens as a batch into the SSD engine.
4. **Rejection Sampling (Exact Match)**: If the engine's output logits for token $i$ match the speculated token $i+1$, we accept it. The moment a token diverges, we discard the remainder of the batch, insert the correct token, and resume.

## Hardware & Arithmetic Confluence
Once the Speculative Engine is online, we will have solved the memory bandwidth wall. The final frontier (eliminating multiplication) will involve supporting **BitNet (1.58b)** Q-formats natively in `gguf_disk_matvec.rs`, replacing the SIMD FMA (Fused Multiply-Add) loops with SIMD XNOR/POPCNT instructions.
