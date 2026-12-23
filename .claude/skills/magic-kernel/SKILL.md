---
name: magic-kernel
description: Write, change or speed up a GPU shader or the pass recording in magic-engine (src/bin/magic/shaders, gpu.rs, vk.rs). Use for slow passes, wrong output after a shader edit, or a new kernel.
---

# GPU kernels

Order of work:

1. `magic bench <model> profile` shows where a pass spends its time, at 0 and 1000 tokens of context. Work on the largest line, not on a guess.
2. Work out the floor: bytes read / 630 GB/s. If the step is already near it, a better kernel cannot help; read fewer bytes or get more tokens per pass.
3. Try the idea alone: `magic probe <file.spv> [q8|q4k|q5k|q6k|iq4] 1,2 2,2` times one shader and its splits on real matrix sizes, without a model.
4. Edit, then `bash src/bin/magic/shaders/build.sh` (needs `glslc`). It rebuilds every `.spv`. Source and `.spv` always go into the same commit.
5. Pass both gates in `magic-bench`: identical text and `magic check`.

## Rules that keep guessing lossless

- One row's result must not depend on how many rows share the pass. Sum blocks in int32, use `precise` and `fma`, and pick the split over subgroups per matrix, never per row count.
- A tree row sees the committed positions and its own ancestors, in position order.

## Rules that keep memory safe

- Kernels write full groups of 16 rows. Every buffer they touch is sized with `next_multiple_of(16)`.
- A kernel used in a new place: check each buffer it writes, with and without a drafter, for gated and plain models.
- Shared memory is 32 KB. Attention uses it for one score per position, which is why the context stops at 6900.
- Check feature numbers and struct layouts against `vulkan_core.h`, not from memory. `scalarBlockLayout` was off by two once.

## What made passes fast here

- 64 weight rows interleaved word by word, one per lane: 630 GB/s.
- Row batches are the fastest-moving dispatch index, so all batches of one weight group run together and share the cache.
- Small matrices need about 512 busy subgroups. Splitting columns over subgroups (`waves`) cut the 0.6B pass from 2.65 to 1.45 ms.
- One command buffer per row count, recorded once. Everything that changes goes through the `Pass` buffer.

## Matrix cores (`matmul_f16.comp`), measured on the R9700

- They reach 125 T mult/s in int8 and about 66 in f16; dot products stop near 23 for Q4_K.
- 16 rows cost the same as one, 32 rows 1.2x, 64 rows 1.8x on Glimmer. Passes are filled up to a multiple of 16.
- Store x in blocks of 16 rows by 16 columns. Row after row costs a third of the speed.
- Which lane holds which element is up to the driver. `owner.comp` checks it at start; without a match the engine uses the dot-product kernel. Keep that fallback working.

- The best split depends on the weight type and on how many matrices run side by side (`split` and `split_expert` in `qwen4.rs`). Use the probe, not a default.
- A matrix with few rows keeps only a few workgroups busy. Cut it by columns and add the parts up.
- Small plain matrices are limited by waiting, not by bandwidth: start 8 loads, then calculate.

## Anti-patterns

| Do not | Because |
|---|---|
| Pass per-block data through shared memory next to the matrix cores | Weights that way: 32 T. Results that way: 11 T. Unpack in registers and let the f32 sums stay in the matrix |
| Write a timestamp after the barrier | The time lands on the next step, and you optimise the wrong one |
| Pass a `uvec4` to a helper function in a kernel for 64 rows | The driver built one 3 times slower, only at 64 rows. Global arrays fixed it. Measure every row count after a rewrite |
| Mark a global array `precise` | `spirv-opt` fails on it. Use it on locals |
| Put `#version` into an included file | It must be the first line of each `.comp` |
| Ask for a matrix-core shape without its types | The driver lists several. We need f16 × f16 → f32 |
| Raise the work per pass without raising `N_QUERIES` | Timestamps run past the query pool |
