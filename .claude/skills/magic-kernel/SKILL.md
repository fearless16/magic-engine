---
name: magic-kernel
description: Write, change or speed up a GPU shader or the pass recording in magic-engine (src/bin/magic/shaders, src/bin/magic/gpu). Use for slow passes, wrong output after a shader edit, or a new kernel.
---

# GPU kernels

Order of work:

1. `magic bench <model> profile` shows where a pass spends its time, at 0 and 1000 tokens of context. Work on the largest line, not on a guess.
2. Work out the floor: bytes read / 630 GB/s. If the step is already near it, a better kernel cannot help; read fewer bytes or get more tokens per pass. The matrices are there since 2026-12-24 (table in `TODO.md`, section 6).
3. Try the idea alone: `magic probe <file.spv> <q8|q4k|q5k|q6k|iq4> 1 2 4` times one shader on real matrix sizes with the columns in 1, 2 and 4 parts, without a model.
4. Edit, then `bash src/bin/magic/shaders/build.sh` (needs `glslc`). It rebuilds every `.spv`. Source and `.spv` always go into the same commit. Then `cargo test --release --bin magic gpu::` compares the kernels with plain arithmetic; a time counts only after that. A new kernel or weight type gets its test in `gpu/tests.rs` first.
5. A shader that more than one model uses gets its pipeline in `gpu/pipes.rs` and one method on `Tape` (`gpu/tape.rs`), which is the only place that lists its arguments: addresses first, then 32-bit numbers. One that a single model uses is started with `Tape::go` in that model's folder.
6. Pass both gates in `magic-bench`: identical text and `magic check`.

## Rules that keep guessing lossless

- One row's result must not depend on how many rows share the pass. Sum blocks in int32, use `precise` and `fma`, and choose how many subgroups share the columns per matrix, never per row count.
- A tree row sees the committed positions and its own ancestors, in position order.

## Rules that keep memory safe

- Kernels write full groups of 16 rows. Every buffer they touch is sized with `next_multiple_of(16)`.
- A kernel used in a new place: check each buffer it writes, with and without a drafter, for gated and plain models.
- Shared memory is 32 KB. What grows with the context never goes there whole: `attn.comp` works through the text in stretches of 4096 positions, `index.comp` keeps its marks in registers.
- Check feature numbers and struct layouts against `vulkan_core.h`, not from memory. `scalarBlockLayout` was off by two once.

## What made passes fast here

- 64 weight rows interleaved word by word, one per lane: 630 GB/s.
- Row batches are the fastest-moving dispatch index, so all batches of one weight group run together and share the cache.
- Small matrices need about 512 busy subgroups. Splitting columns over subgroups (`waves` in `gpu/mat.rs`) cut the 0.6B pass from 2.65 to 1.45 ms. The same rule serves both matrix kernels and every weight type.
- A workgroup stays on one compute unit, however many subgroups it has. So few rows per workgroup: with 16 weight rows instead of 64 a matrix of 1024 rows reaches all 64 units, and its step went from 6.4 to 4.6 us, at 64 rows of x from 12.4 to 6.3.
- One command buffer per row count, recorded once. Everything that changes goes through the `Pass` buffer.

## Matrix cores (`matmul_f16.comp`), measured on the R9700

- They reach 125 T mult/s in int8 and about 66 in f16; dot products stop near 23 for Q4_K. Multiplications alone, without loads (E55): 174 and 87. int8 still loses on Q4_K, because every 32 columns need a scale outside the cores.
- 16 rows cost the same as one, 32 rows 1.2x, 64 rows 1.8x on Glimmer. Passes are filled up to a multiple of 16.
- Store x in blocks of 16 rows by 16 columns. Row after row costs a third of the speed.
- Which lane holds which element is up to the driver. `owner.comp` checks it at start; without a match the engine uses the dot-product kernel. Keep that fallback working.
- Measured on the R9700, 32 lanes, 16x16: of a left factor, lane `r + 16h` owns **row** `r`, columns `8h..8h+7`. Of a right factor and of a result it owns **column** `r`, rows `8h..8h+7`. The two are not the same; `owner.comp` checks all three.
- Attention over a long text (`far_score.comp`, then `far_sum.comp`) runs here too. Which positions go there depends only on the row's own position (`far.glsl`), so guessing cannot change a bit.
- An f32 product that becomes an f16 is rounded once or twice, as the driver likes, and pipelines with other row counts get other last bits. `precise` does not help. Multiply in f16 from the start (`far_sum.comp`).
- The order of the workgroups decides how fast memory is. A dispatch that walks through the whole text for one head first takes 128 to 512 bytes out of every 2 KB and keeps few memory channels busy. Heads belong in x and the text in y, so that all heads of a position run together: 3113 to 1607 us for one layer at 110,000 tokens (*measured*, `long_attention_speed`).
- After changing the size of a part (`SEG`): does a test still cross its border, and does a buffer sized for the old one still hold a model with 40 or 64 heads?
- Choose the factors so that what is worked on after the product lies in few lanes. With the keys left and the queries right, all scores of a query lie in two lanes, and its highest one needs one shuffle (E59).
- Load a right factor whose columns are far apart with the other layout: 16 bytes in a row per lane instead of 8 single values.
- Few rows: many small workgroups beat fewer large ones that share a load (3 blocks of queries one by one 520 us, together 880).
- Deal out parts of a text in turn, not in stretches. With stretches 2 of 8 subgroups did all the work of a short text.
- The driver crashes while it compiles a shader with two products if the loop around the second is unrolled, or if matrices live on across a barrier. Copy a matrix into plain floats right after its loop.
- No table lookups in the inner loop: the driver works them out lane by lane. The 16 values of IQ4 as a rounded curve on two packed f16 took its experts from 64 to 36 us (floor 32).
- Weights within the last 64 MB read come from the cache of the GPU at about 1900 GB/s, 3 times the memory. A pass never sees that, a careless stopwatch does.
- A matrix with few rows keeps only a few workgroups busy. Cut it by columns and add the parts up.
- Small plain matrices are limited by waiting, not by bandwidth: start 8 loads, then calculate.
- The same holds for attention. Eight loads at once in the key and value loops took the attention of 8 rows after 6000 tokens from 5.2 to 1.9 ms, and of 64 rows from 38.5 to 10.8 ms. Keep the order of the sums when you unroll, or the text changes.

## Anti-patterns

| Do not | Because |
|---|---|
| Round with `v + 1536 - 1536` in an expression that is not `precise` to its last step | The driver leaves the rounding out. The kernel was fast and IQ4 weights were off by one step |
| Assume a small slow kernel waits for loads | The delta nets do not: loading 8 rows ahead made 16 rows go from 1.75 to 3.04 ms. Their cost is 16 `subgroupAdd` per row. Take out the loads, then the sums, and time both before rewriting |
| Give a kernel that lives from many groups at once 20 KB of shared memory, or many more registers | Fewer groups fit on a compute unit. The same states of the delta nets, 32 rows of a chain: in shared memory +5.4 ms per pass, in registers +2.8, in GPU memory +0.3 (E58) |
| Set a limit from the large models only | An attention path that gained on RVN cost the 0.6B 7%, because its passes have one row and last 1.5 ms. Run the 0.6B, old against new, after every change to a kernel it uses |
| Load in small steps because the registers might run out | Waiting is most of the time of small passes. All values of 16 positions asked for at once: 4.6 to 2.0 ms (E62). Try the largest step first, then smaller ones |
| Spread a sum over 64 lanes when the row fits on four | Two sums over all lanes per token and row were half the time of a delta net (E60). One lane per row is too few: 256 registers, slower than before |
| Trust the pass time that `tune` measures for guessed passes | It knows no text and no tree. Stamp or time real passes by their number of rows: 30.4 ms became 31.7 |
| Read a list again for every winner you take from it | The first `choose.comp` did, and cost 1.0 ms per pass. Keep the few best of each lane while reading once (`best.glsl`): 0.05 ms |
| Pass per-block data through shared memory next to the matrix cores | Weights that way: 32 T. Results that way: 11 T. Unpack in registers and let the f32 sums stay in the matrix |
| Write a timestamp after the barrier | The time lands on the next step, and you optimise the wrong one |
| Pass a `uvec4` to a helper function in a kernel for 64 rows | The driver built one 3 times slower, only at 64 rows. Global arrays fixed it. Measure every row count after a rewrite |
| Mark a global array `precise` | `spirv-opt` fails on it. Use it on locals |
| Put `#version` into an included file | It must be the first line of each `.comp` |
| Ask for a matrix-core shape without its types | The driver lists several. We need f16 × f16 → f32 |
| Raise the work per pass without raising `N_QUERIES` | Timestamps run past the query pool |
