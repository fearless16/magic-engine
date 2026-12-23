# Plan to 5x

Update this file when a step is finished: tick it and write the measured number.

## Done (2026-12-23)

- [x] Baseline of every local model, at 1 to 512 rows per pass
- [x] `magic probe`: real limits of GPU, PCIe, RAM
- [x] GPU engine in Rust + Vulkan, no dependencies: 0.6B pass 1.45 ms, against 1.64 ms in llama.cpp
- [x] Tree checking on the GPU, same text 12/12, also with temperature
- [x] Training-free guesser on the CPU: 0.6B free chat 695 tok/s (1.1x llama.cpp), code edit 1265 tok/s (2.1x)
- [x] OpenAI-compatible server, prompt reuse, `magic` with zero setup

## 1. A real model on our engine: done (2026-12-23)

Muse Glimmer 1.5 30B Q4_K_XL with the DFlash file published for it. All *measured*:

| | llama.cpp | magic |
|---|---|---|
| Free chat | 38.0 tok/s | **71 tok/s (1.9x)**, 3.01 tokens per pass |
| Code edit | not measured | 178 tok/s, 8.53 tokens per pass |
| Plain, no guessing | 38.0 tok/s | 35 tok/s |

- [x] Same text with and without guessing 12/12, also at temperature 0.7
- [x] `magic check`: 98.9% same next token as llama.cpp on 1600 tokens, same prompt tokens 4/4
- [x] Code review: possible out-of-bounds GPU writes, a silent precision loss for BF16 models and dead code removed; the numbers above were measured afterwards. The mistakes are in the skill `magic-antipatterns`
- [x] f16 kernel on the matrix cores (`matmul_f16.comp`). It was the real bottleneck: 32 rows took 2x the time of one row

| Rows | dot-product kernel | matrix cores |
|---|---|---|
| 1 | 25.9 ms | 27.6 ms |
| 16 | 35.3 ms | 28.7 ms |
| 32 | 52.6 ms | 33.8 ms |
| 64 | 96.2 ms | 51.0 ms |

Missed: the target was 30 ms at 32 rows. The memory floor of a pass is about 24 ms, so a better kernel can give at most 1.3x more.

**What is left to 190 tok/s.** At 29 ms per pass plus 5 ms per drafter pass we would need 6.4 tokens per pass; free chat gives 2.8 (short answers) to 3.5 (thinking). So the missing factor is guess quality, or a pass that reads fewer bytes.

Tried on the way, all with `magic guess` (replays decoding from recorded guesses, about 25 s with loading):

| Idea | Result |
|---|---|
| Tree instead of one chain | 2.60 to 3.5 tokens per pass. Kept |
| Tell the drafter the next tokens and draft again | Top guess falls from 49% to about 10%. Closed: it only knows "pending token, then masks" |
| Mix the n-gram memory into the drafter's tree | Free chat +0, code edit 171 to 167, T=.7 170 to 145. Closed |
| Memory only after the drafter's 15 tokens | Code edit 171 to 175. Kept |

## 1b. Qwen4-35B-A3B on our engine: done (2026-12-23)

Mixture of experts, 4 streams, delta nets, an 11.5 GB n-gram table, and the MTP layer the model brings along as guesser (`qwen4.rs`). All *measured*:

| | llama.cpp | magic |
|---|---|---|
| Same 4 thinking prompts, 400 tokens each | 116.9 plain, **129.5** with MTP (its best setting) | **177.8 tok/s**, 2.26 tokens per pass |
| Free chat (`magic bench`) | not measured | 172 tok/s |
| Code edit (`magic bench`) | not measured | 203 tok/s, 3.13 tokens per pass |
| One row | about 8.4 ms | 7.7 ms |

That is 1.4x the best of llama.cpp and 0.30 of the goal of 599.

- [x] Same text with and without guessing 12/12
- [x] `magic check` 95.2%, prompt tokens 4/4. Under the usual gate of 97%, so llama.cpp was measured against itself on the same 1600 places: it leaves its own text at about 4.5% of them when it reads in batches (partly sampled), we at 4.75%. No sign of a bug, but no proof either
- [x] The n-gram table stays in system RAM: the CPU reads 16 rows per token there, the GPU never holds the 11.5 GB
- [ ] Context above 2048 tokens: the model then switches to sparse attention, which is not built

Time of a guessed pass: exact pass 10.9 ms (5.6 rows), about 3 MTP steps 2.1 ms, CPU 0.6 ms. What each step gave:

| Step | Effect |
|---|---|
| Router matrix with 8 loads on the way at once | 6.2 to 0.5 ms per pass |
| Split of the matrix cores chosen per weight type | stream matrices 4.8 to 2.3 ms |
| The 257-row stream matrix cut into one per stream | 2.3 to 1.1 ms |
| MTP tree instead of llama.cpp's chain | 2.3 tokens per pass against 1.73 |
| Table read into free RAM after loading | cold runs 136 to 154 tok/s |
| Fewer and only likely MTP steps | 171 to 181 tok/s |

**What is left to 599.** At 13.6 ms per pass we would need 8 tokens per pass; MTP gives 2.3. Wide passes are not free here, because every row brings its own experts: 16 rows cost 2.2x one row, against 1.04x on Glimmer.

## 2. Two tiers: the part that uses CPU and GPU together

A low-bit copy of the same weights runs on the GPU and guesses. The exact model checks many tokens at once. The copy is the *top bits* of the exact weights, so only the *rest* has to be stored, and it can stay in system RAM. While the GPU keeps guessing, the CPU (43 GB/s) and the GPU over PCIe (29 GB/s) work through the rest.

Budget for Qwen3.8-27B with a 13.5 GB copy (*projected* from measured E32 and probe numbers):

| Part | Cost per token |
|---|---|
| Copy pass, 13.5 GB at 630 GB/s | 21.4 ms / g |
| Rest, 9.4 GB at 71 GB/s, shared by 39.3 tokens | 3.4 ms, in parallel |

`g` is how many copy tokens one copy pass yields.

| g | tok/s | Gain |
|---|---|---|
| 1 (no guesser for the copy) | 47 | 1.8x |
| 1.5 (about today's guesser) | 70 | 2.6x |
| **2.85** | **133** | **5x** |

GPU memory used: about 14 GB plus context, instead of 23.

**The same idea for Glimmer** (*projected*, assumptions marked): a copy of about 8.5 GB fits next to the exact model (25.2 of 28.8 GB allowed). Copy pass 17.5 ms + drafter 5 ms for 3.3 tokens (*assumes the drafter works as well on the copy*) = 6.8 ms per token, plus one 34 ms exact pass per 24 tokens (*assumes agreement close to E32*) = 8.2 ms, so about 120 tok/s or 3.2x. Alone it does not reach 5x either.

**Tested on Glimmer (E34, *measured*, 1600 tokens): closed for 4-bit files.**

| Copy of the layers | Same next token as exact | Tokens per pass of the drafter on it |
|---|---|---|
| All 4 bits (control) | 98.8% | 3.52 (the exact model itself) |
| Top 3 bits | 75.4% | 3.18 |
| Top 3 bits, values refitted freely (best case, not nested) | 79.9% | not run |
| Top 2 bits | 36.6% | 2.17 |
| Top 2 bits, values refitted freely (best case, not nested) | 54.6% | not run |

The budget needed 20 or more tokens per exact check. At 75.4% the copy goes wrong after about 4 (*projected*, 1 / (1 - 0.754)). The missing 3.75 GB take 53 ms at 71 GB/s, so one path gives at most 4 / 53 ms = 77 tok/s, against 71 today. Even the best-case 3-bit copy (79.9%) goes wrong after about 5, at most 94 tok/s (*projected*). The 120 tok/s above are therefore void.

Why it can still work for Qwen3.8-27B: that file has 6 bits per weight, so the copy could keep 4 of them. Q4_K_M agrees with it 96.25% of the time (E21, *measured*, but a separately made file, not nested bits).

- [x] Drafter and agreement on 2-bit and 3-bit copies of Glimmer
- [ ] Top 4 bits of Qwen3.8-27B Q6_K: agreement with the exact file. Needs 95% or better. **This decides everything below.** Needs `qwen35` and Q6_K in the engine first (section 4)
- [ ] CPU kernel for the rest at 40 rows (E31 suggests about 12 ms per row in total, which may be too slow; if so the GPU takes more of it)
- [ ] CPU and GPU add their halves layer by layer, 32 us round trip each. Test the latency on 0.6B first
- [ ] Guessing continues while the check runs; roll back when the check disagrees

## 3. g from 1.5 to 2.85 without training

The CPU-only plan needed about 15 here. With the GPU it is about 3.

- [ ] Measure g on real free chat for the copy, with trees of 32 to 64 rows
- [ ] Use the free width: 64 rows hold many alternatives per position, not only one chain
- [ ] Guess from the copy's own second choices of the last pass
- [ ] Shared memory of earlier answers across chats (already in the server), measured over a day of real use

## 4. Every model

- [ ] Qwen3.8 (`qwen35`): state-space layers need a saved state per tree row
- [x] Qwen4 mixture of experts, all experts on the GPU (section 1b)
- [ ] Mixtures larger than GPU memory: hot experts on the GPU, cold ones on the CPU
- [ ] `llama`, `qwen2`, F16 weights
- [ ] Models larger than GPU memory, then larger than RAM (E31 streaming)

## 5. Server

- [ ] Several chats in one pass (width is free, so total throughput should grow almost linearly)
- [ ] `top_p`, `min_p`, tool calls, chat templates from the GGUF file
- [ ] Load and switch models by the `model` field
- [ ] Context above 6900 tokens (attention scores sit in 32 KB of shared memory today)

## Decided

A drafter file published for the model (DFlash, MTP) is used when it lies next to the model; the user asked for it on 2026-12-23. Models without one still have to get faster with the training-free guesser.
