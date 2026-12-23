# Plan to 5x

Update this file when a step is finished: tick it and write the measured number.

## Done (2026-12-23)

- [x] Baseline of every local model, at 1 to 512 rows per pass
- [x] `magic probe`: real limits of GPU, PCIe, RAM
- [x] GPU engine in Rust + Vulkan, no dependencies: 0.6B pass 1.45 ms, against 1.64 ms in llama.cpp
- [x] Tree checking on the GPU, same text 12/12, also with temperature
- [x] Training-free guesser on the CPU: 0.6B free chat 695 tok/s (1.1x llama.cpp), code edit 1265 tok/s (2.1x)
- [x] OpenAI-compatible server, prompt reuse, `magic` with zero setup
- [x] The engine in layers that a test checks ([DESIGN.md](DESIGN.md)), 8 bugs found on the way fixed, how many guesses to send decided by measured times only (E37). `magic bench` afterwards, *measured*, same text 18/18 on all three:

| Free chat / code edit, greedy, tok/s | plain | magic |
|---|---|---|
| Qwen3-0.6B | 662 / 593 | 774 / 1584 |
| Qwen4-35B-A3B | 118 / 117 | 177 / 214 |
| Glimmer 30B | 36 / 36 | **79** / 213 |

- [x] `magic.ini` and `magic chat`
- [x] Qwen4 sees pictures (section 6)
- [x] Small matrices near memory speed: Qwen4 free chat 187, code edit 230 tok/s, Glimmer free chat 80 (end of section 6)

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

## 1c. Long context: no limit of our own (2026-12-23)

`--ctx max` takes what the model knows and the GPU holds. Glimmer used to stop at 6900 tokens because of our own attention shader; the file always said 1,048,576.

| Model | Knows | `--ctx max`, *measured* | Default |
|---|---|---|---|
| Glimmer 30B | 1,048,576 | 747,264 (28.3 GB of GPU memory) | 32768 |
| Qwen3-0.6B | 40,960 | 40,960 (5.4 GB) | 32768 |

Going on with a text of code, 150 tokens, greedy, one text per length, all *measured*. This is not free chat: code is easier to guess, though little of it stands in the prompt word for word.

| Model, tokens before | llama.cpp | magic plain | magic | Same next token | Reading: llama.cpp / magic |
|---|---|---|---|---|---|
| Glimmer 30B, 11797 | 33.3 | 32.1 | **155.1** | 99.3% | 1210 / 1020 |
| Glimmer 30B, 30983 | 36.1 | 31.8 | **189.0** | 99.3% | 1177 / 920 |
| Qwen3-0.6B, 2896 | 350 | 353.6 | **513.8** | 98.7% | 14968 / 11953 |
| Qwen3-0.6B, 11826 | 247 | 213.3 | **333.1** | 99.3% | 15989 / 7974 |
| Qwen3-0.6B, 39000 | 110 | 71.1 | **118.8** | 98.0% | 7331 / 3543 |
| Qwen4-35B, 3379 | not measured | 100.1 | **173.8** | 97.0% | not measured / 653 (cold file cache) |
| Qwen4-35B, 11512 | not measured | 95.6 | **185.8** | 99.3% | not measured / 994 |

Guessing changed none of these texts. The older part of the text is read on the matrix cores (`attn_cm.comp`): 64 rows after 12000 tokens take 0.27 ms per layer instead of 2.2.

- [ ] Reading a prompt is still 1.2x (Glimmer) to 2.1x (0.6B) slower than llama.cpp. It reads 512 rows per pass, we read 64

## 1b. Qwen4-35B-A3B on our engine: done (2026-12-23)

Mixture of experts, 4 streams, delta nets, an 11.5 GB n-gram table, and the MTP layer the model brings along as guesser (`model/qwen4/`). All *measured*:

| | llama.cpp | magic |
|---|---|---|
| Same 4 thinking prompts, 400 tokens each | 116.9 plain, **129.5** with MTP (its best setting) | **177.8 tok/s**, 2.26 tokens per pass |
| Free chat (`magic bench`), greedy / as the makers ask (T=1, top 20, 0.95) | not measured | 187 / 188 tok/s |
| Code edit (`magic bench`), the same two | not measured | 230 / 228 tok/s, 3.1 tokens per pass |
| Coding job with tools (`coding_test.py`), per turn | not measured | 132 to 202 tok/s, passed |
| Reading a 6000-token prompt | not measured | 1403 tok/s |
| One row | about 8.4 ms | 7.5 ms |

That is 1.4x the best of llama.cpp and 0.30 of the goal of 599.

- [x] Same text with and without guessing 18/18, greedy and sampled
- [x] `magic check` 95.0%, prompt tokens 4/4. Under the usual gate of 97%, so an exact reference in plain arithmetic was built (`target/hybrid/qwen4_exact.py`) and asked at the same 1600 places:

| Same next token as | exact arithmetic | llama.cpp |
|---|---|---|
| magic | **97.3%** | 95.0% |
| llama.cpp | 95.9% | |
| exact, matrix inputs rounded to f16 | 97.4% | 95.6% |

So the difference is rounding, not a bug, and we are closer to exact than llama.cpp. The reference comes from the same reading of the model as the engine; that llama.cpp agrees with it at 95.9% covers this side
- [x] The n-gram table stays in system RAM: the CPU reads 16 rows per token there, the GPU never holds the 11.5 GB
- [x] Context above 2048 tokens (sparse attention over the best 512 blocks of 4): 32768 by default. `--ctx max` gives 138752 (28.88 GB of GPU memory, vision file included); 262144 starts too, with 6 of 11 layers' memory in system RAM (3.6 GB). Both *measured* with a short question only, not filled. 98.4% same next token as llama.cpp at 3.4k, 11.5k and 27k tokens
- [x] Sampling as the model's makers ask for it (temperature 1, top 20, 0.95) on the GPU, at 0.05 ms per pass

Time of a guessed pass: exact pass 10.9 ms (5.6 rows), about 3 MTP steps 2.1 ms, CPU 0.6 ms. What each step gave:

| Step | Effect |
|---|---|
| Router matrix with 8 loads on the way at once | 6.2 to 0.5 ms per pass |
| Split of the matrix cores chosen per weight type | stream matrices 4.8 to 2.3 ms |
| The 257-row stream matrix cut into one per stream | 2.3 to 1.1 ms |
| MTP tree instead of llama.cpp's chain | 2.3 tokens per pass against 1.73 |
| Table read into free RAM after loading | cold runs 136 to 154 tok/s |
| Fewer and only likely MTP steps | 171 to 181 tok/s |
| 16 instead of 64 weight rows per workgroup, IQ4 without a table | pass of 4 rows 10.8 to 10.3 ms |
| Attention with 8 loads on the way at once | 8 rows after 6000 tokens 16.9 to 13.7 ms; prompt reading 918 to 1403 tok/s |
| The same for the delta nets, 8 rows through shared memory | **Slower**: 16 rows 1.75 to 3.04 ms. Closed in that form: they wait for their 16 `subgroupAdd` per row, not for loads |

**What is left to 599.** At 13.6 ms per pass we would need 8 tokens per pass; MTP gives 2.3. Wide passes are not free here, because every row brings its own experts: 16 rows cost 2.2x one row with unrelated tokens and 1.9x on real text (*measured*), against 1.04x on Glimmer. Where that goes: "What more rows cost" below.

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
- [x] Repair the copy with 16 directions of its error (E36, *measured* on 0.6B only): worth almost one bit for 0.16 bits. Known method (EoRA), so it is a part, not our invention
- [ ] The same repair on a 27-30B model. A model larger than the GPU needs 5.6 or more tokens per exact check for 5x (*projected*); the 0.6B gives 5.8 at 3.16 bits, so there is no margin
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
- [x] `top_p`, `top_k`, `min_p`, sampling defaults from the file, tool calls, thoughts in `reasoning_content`. A coding job with tools passes (`target/hybrid/coding_test.py`)
- [x] Every thinking effort as the model's own template writes it, speeds by the names of llama.cpp, `reasoning_tokens`, live speeds, errors with OpenAI's codes. Checked with OpenAI's own client: `target/hybrid/openai_probe.py <model>`
- [ ] Tools for Glimmer and Qwen3: `chat.rs` writes and reads them for Qwen4 only
- [ ] `response_format`: JSON that is sure to fit a schema has to mask tokens where the GPU samples. Refused with 400 until then
- [ ] `tool_choice` that forces a call, `/v1/responses`
- [ ] Chat templates from the GGUF file. Today `chat.rs` knows three
- [ ] Load and switch models by the `model` field
- [x] Dense models: context as long as the model knows and the memory holds (section 1c)

## 6. Images

**Qwen4 sees** (2026-12-24): `image_url` with a `data:` address, any number of pictures in a chat, on the server and in `magic check`. The encoder (`qwen3vl_merger`, 27 layers) runs on the GPU in `vision/`; Qwen3.8 has the same one and lacks only its text model. A new vision file is a `Rule` in `vision/lens.rs`.

The same picture prompts, both engines on this PC (*measured*, one run each, encoder and prompt together):

| Picture | Prompt tokens, both | Ours, ms | llama.cpp, ms |
|---|---|---|---|
| 1024 x 768 | 797 | 652 | 561 |
| 2048 x 1536 | 2096 | 1850 | 1572 |

The encoder alone takes about 15 / 47 / 183 ms for 448, 1024 and 2048 pixels. The rest is reading the prompt, 64 rows per pass against 512 in llama.cpp. A picture that was there before costs nothing: 180 of 199 tokens known, 24 ms.

Quality and speed (*measured* 2026-12-24):

- `magic check` with pictures: same next token as llama.cpp at 782 of 800 places, 97.8%; prompt tokens equal. Text alone stays at 95.0% (section 1b says why)
- `magic bench`: identical text 24/24. Picture prompt 118 tok/s plain, 208 and 192 (T = 0.7) with guessing
- Vectors against exact arithmetic with the real weights: 0.16 / 0.21 / 0.29% off for 448, 1024 and 2048 pixels
- Two pictures in one prompt: our first word differs from llama.cpp's. Exact arithmetic (`target/hybrid/qwen4_exact.py`, which now reads pictures) picks ours, 0.45 ahead in log probability. Why llama.cpp picks the other is not known. Two causes were tested and are not it: its tanh in the merger, and its search for earlier tokens by position when a picture is cut into batches. The second moves the lead to between 0.10 and 1.21, so the place is a close call

- [x] One picture is opened at a time: six of 100 million pixels sent at once take 1.05 GB of RAM on top (*measured*)
- [x] PNG, JPEG, GIF, BMP, WebP; resizing equal to the reference bit for bit. The server fetches nothing from the web
- [x] Encoder for `qwen3vl_merger`
- [x] Picture vectors, 2D positions and the picture's key in `Model` and `Decoder`: two pictures with the same words are not taken for each other
- [ ] Read long prompts in wider passes. This is where we lose to llama.cpp, with pictures and without. Budget first
- [ ] Vision for `muse-glimmer-1.5`: 50 layers, windows of 32 x 32 patches, every 4th and the last see all, Q4_1/Q8_0/BF16 weights, 1.7 GB, Lanczos. Its text model takes ordinary positions between `<|image_start|>` and `<|image_end|>` and norms picture vectors as it norms tokens
- [ ] Load the vision file with the first picture only. Now it takes 1.2 GB from the start

**Second review** (2026-12-24: `gpu/`, shaders, `weights.rs`, `dflash.rs`, `guess/`). Fixed: `matf.comp` read columns twice or not at all for Qwen4 widths other than the one here; a temperature next to 0 took the token with the lowest number; heads over 512 values and passes past the end of the context are refused. Afterwards, *measured*: identical text 24/24 (Qwen4) and 18/18 (0.6B), `magic check` 95.0% text, 97.8% pictures, 97.0% at 3400 tokens, as before.

Where a Qwen4 pass of one row goes, 7.82 ms (*measured*, `magic bench qwen4 profile`): memory matmul 2.06, stream matmul 1.11, experts 1.49, output head 0.88, attention matmul 0.57, router scores 0.47, streams 0.35, the rest under 0.25 each. From the tensor sizes in the file one token reads about 3.2 GB (experts 0.65, memory 1.07, output head 0.54), so 5.1 ms at 630 GB/s (*projected*): a pass without any waiting is at most 1.5x faster. Furthest from their floor: router scores (0.14), stream matmul (0.58), experts (1.0).

**What more rows cost on Qwen4** (*measured* 2026-12-24 in a copy of the engine with stamps in every exact pass; four free chat prompts, run twice, same result; stamps add about 0.4 ms). Floor = bytes / 630 GB/s, *projected*; steps that read next to nothing count as 0. Bytes of one expert in all 40 layers: 78.7 MB, 0.125 ms.

| ms | 1 row | guessed pass as it really is, 4.2 rows | 16 rows of real text |
|---|---|---|---|
| Different experts per layer | 8 | 18.4 | 43.1 |
| Experts, both matrices: time / floor | 1.55 / 1.00 | 3.14 / 2.30 | 7.09 / 5.39 |
| Memory matmul | 2.17 / 1.70 | 2.25 / 1.70 | 2.26 / 1.70 |
| Stream matmul | 1.12 / 0.64 | 1.16 / 0.64 | 1.16 / 0.64 |
| Memory (the states) | 0.28 / 0.10 | 0.47 / 0.10 | 1.74 / 0.10 |
| Router scores | 0.49 / 0.17 | 0.51 / 0.17 | 0.50 / 0.17 |
| Streams + router plan | 0.48 / 0 | 0.52 / 0 | 0.65 / 0 |
| Output head | 0.88 / 0.86 | 0.87 / 0.86 | 0.87 / 0.86 |
| Everything | 8.24 / 5.14 | **10.25 / 6.45** | 15.66 / 9.53 |

- From 1 to 16 rows of real text costs 7.4 ms: 4.4 are bytes of other experts, 1.15 the experts' distance from full memory speed, 1.5 the states, 0.4 the rest. Everything but experts and states is free up to 16 rows.
- Experts cost 0.157 ms per different expert and pass, 1.25x their bytes, at any row count up to 16 (r2 0.998).
- A real pass has 2 to 7 rows, not 16. Always checking 15 guesses gives 2.47 tokens per pass instead of 2.16, but costs about 4.2 ms more: slower.
- `tune` measures with unrelated tokens (51 experts per layer at 16 rows, real text 43, a tree of guesses 38), so it believes a real guessed pass takes 10.7 ms where it takes 9.9. What a fairer price would gain is not measured.
- The cycle is about 12.0 ms: exact pass 9.9, MTP and CPU 2.1. With every step at its floor it would be 8.2 ms, 1.46x (*projected*). 599 tok/s would then still need 4.9 tokens per pass instead of 2.16, or fewer bytes.
- Largest distance from the floor in a real pass: experts 0.84, memory matmul 0.55, streams + router plan 0.52, stream matmul 0.51, states 0.37, router scores 0.34 ms. 2.15 of the 3.8 ms are in one shader, `matmul_f16.comp` (experts, memory, stream, attention, shared expert); the output head runs in the same shader at 98% of memory speed, the smaller matrices at 55 to 75%. All of it back would be 1.2x (*projected*). Why: next part. The table above is from before it.

**Why small matrices stayed below memory speed** (*measured* 2026-12-24, each matrix alone, 16 rows, weights that no cache holds)

1. A workgroup stays on one compute unit. It had 64 weight rows, so a matrix of 1024 rows used 16 of the 64 units. Now a workgroup has 16 weight rows, and one rule shares out the columns (`waves` in `gpu/mat.rs`); the splits picked by hand per weight type are gone.
2. IQ4 weights went through a table of 16 values, which the driver works out lane by lane. Now they come from a curve that is rounded to the same 16 whole numbers.

| us | before | now | floor |
|---|---|---|---|
| Expert, first matrix, IQ4 (18 of them) | 64.1 | 35.8 | 31.8 |
| Shared expert, first | 6.4 | 4.6 | 3.5 |
| Stream, down (4 side by side) / up | 6.4 / 5.0 | 5.8 / 4.6 | 4.4 / 3.5 |
| Memory in, with its gates | 48.1 | 44.3 | 42.7 |
| Shared expert, first, 64 rows | 12.4 | 6.3 | 3.5 |

Qwen4 pass, old and new engine in turn, two runs each: 1 row 7.84 to 7.56 ms, 4 rows 10.81 to 10.28, 8 rows 13.18 to 12.58, 16 rows 17.0 to 16.4, 32 rows 23.3 to 21.9, 64 rows 36.5 to 35.6.

`magic bench`, old / new / new engine: free chat 180 / 185 / 187 tok/s greedy and 176 / 187 / 188 as the makers ask, code edit 215 / 229 / 230 and 226 / 227 / 228, plain 119 / 122 / 123. Identical text 24/24. Glimmer and its free chat stay the same: 80 tok/s before and after, its matrices are large; `magic check` 98.9%, identical text 12/12. 0.6B: identical text 18/18.

`magic check qwen4`, old and new engine on the same files, guessing changed no text:

| Same next token as llama.cpp | before | now |
|---|---|---|
| Text | 1520/1600 | 1523/1600 |
| Pictures | 782/800 | 781/800 |
| 3379 tokens before | 291/300 | 289/300 |
| 11512 | 298/300 | 297/300 |
| 27030 | 297/300 | 297/300 |
| All | 3188/3300 | 3187/3300 |

The misses move in both directions: on the text 19 places became right and 16 wrong, on the pictures 6 and 7. The 7 are places where llama.cpp's own first two tokens lie close together (0.06 to 1.37 in log probability; the middle of all 800 places is 7.5). So this is rounding, not a lean to one side. The 3k file does not store how close they were, so its 5 new misses against 3 repaired ones are judged from the rest.

Speed on the long texts, 300 tokens, guessed / plain: 177.4 / 103.2 tok/s after 3379 tokens (old engine 171.5 / 100.3), 191.3 / 98.7 after 11512 (185.8 / 95.6), 184.8 / 92.2 after 27030 (176.9 / 89.3).

Open after this:
- [ ] Fewer bytes per token. The matrices are near memory speed, so this is where a pass can still get much shorter. Budget first
- [ ] A fairer price in `tune`: it believes a guessed Qwen4 pass takes 10.7 ms where it takes 9.9

Found on the way, not used yet:
- The GPU has a 64 MB cache that reads at about 1900 GB/s, 3 times its memory. A shader that touches one word per 256 bytes fills it. Reading ahead next to a step that leaves the memory idle got back about a third of the idle time (50.1 to 48.0 us per round, one step with one matrix), next to small matrices only 0.3 to 0.7 us.
- `magic probe` read small matrices from that cache, so its old numbers for them were too good. Fixed.

Numbers: `target/profile_qwen4_rows.txt` and `.csv`.

## Guessers the models bring along

What the files on this PC say (`nextn_predict_layers`), and what the engine does with it:

| Model | Own guesser | Used by us |
|---|---|---|
| Qwen4-35B-A3B | MTP layer inside the file (block 40) | yes |
| Glimmer 30B | none inside; DFlash as a file of its own | yes |
| Qwen3.8-27B, RVN (`qwen35`) | MTP layer inside the file (block 64) | not yet: the engine cannot run `qwen35` |
| Qwen3-0.6B, SmolLM2, qwen2.5 | none | our training-free guesser |

The guesser is the model maker's work. Ours is checking many guesses per pass without changing the text: with the same MTP layer llama.cpp gets 129.5 tok/s and we get 177.8 (1.37x).

## Decided

A drafter file published for the model (DFlash, MTP) is used when it lies next to the model; the user asked for it on 2026-12-23. Models without one still have to get faster with the training-free guesser.
