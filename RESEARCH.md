# Research log (E1–E71)

What was tried, what was measured, what is closed, and how to run it again.

| Experiments | About | What became of it |
|---|---|---|
| E1–E33 (until 2026-12-23) | 50 tok/s on the CPU alone, streaming from SSD | Not reached. Paused; the code is in `archive/` |
| E34–E37 | Low-bit copies and prices of guesses for the GPU engine | E37 is in the engine, the copies are closed |
| E38–E49 | Models larger than GPU memory or RAM, on recordings and on paper | The basis of E50 |
| E50, E51 | Experts used last on the GPU, the 125B, long chats | In the engine |
| E52–E62 | Qwen3.8-27B, attention and delta nets, prompts, DFlash 2, prices of guesses | Partly in the engine, see section 4 |
| E63 | What can guess well enough for 5x | No candidate found |
| E64–E70 | Learning from the chat, choosing better, a meter on every weight | The chooser (E66, E70) is in the engine, the rest is closed |
| E71 | Prompts in passes of 512 rows | In the engine |

Sections 1 to 3 are about the CPU work: run any GGUF model on the CPU, streaming from SSD where needed. Its target was 50 tok/s on a 27–30B dense model, with the text of plain greedy decoding and no training per model. The goal of the GPU engine is in [AGENTS.md](AGENTS.md).

**Test machine:** Ryzen 7 9700X (8C/16T), 64 GB DDR5-6000, WD SN7100 NVMe, Radeon AI PRO R9700 32 GB. For the CPU work the graphics card only made data and measurements.

Every number below was measured unless it is marked *projected*.

---

## 1. Where the CPU work stands

| Result | Number | Limits |
|---|---|---|
| Qwen3-0.6B, our engine + trained drafter | **204.7 tok/s** on familiar prompts, **173.5** on new ones. No drafter: 91.0 / 90.3. Output identical 12/12. | The drafter is trained for this one model |
| Same, against llama.cpp (88.8 tok/s) | about 2.3x / 1.95x | llama.cpp was measured separately, earlier |
| Qwen3.8-27B in llama.cpp, no tricks | 2.7 tok/s | Already at 91–94% of the memory-speed limit |
| Qwen3.8-27B, copying text from the prompt (llama.cpp n-gram drafting) | 11.1 tok/s quoting a document, 7.4 editing code, **2.7 in free chat** | No training needed, but no help when nothing can be copied |
| 23 GB model from SSD, matrix work only | 3.14 s per pass, for 1 to 256 rows, with 0.3 GB of RAM | One chat is therefore 0.3 tok/s |
| 27B exact model on SSD + small copy in RAM | 1.1–1.9 tok/s | *Projected*, no engine exists yet |

**Not reached:** 50 tok/s for a single free chat on a 27B model.

**Nothing of this table is in the main engine.** It lives in `archive/cpu-storage-engine/src/bin/research/` and `target/research/`.

---

## 2. The laws

Terms used throughout:

- **Pass:** one read of all the weights.
- **Row:** one token position computed in a pass. Several rows can share a pass.
- **E:** tokens accepted per pass.
- **Drafter:** something cheap that guesses the next tokens so that one pass can check many.
- **Agreement:** how often a drafter's next token equals the exact model's.

### Speed

```text
tok/s = E × memory speed / bytes read per pass
```

A 27B model at Q6_K is 22.9 GB, and the CPU reads RAM at about 55–63 GB/s. That is 2.7 passes per second, so 50 tok/s needs E ≈ 18.

### The two walls of the CPU (E47)

A pass over level i of a ladder (free guesser, then copies with more and more bits, then the exact model) reads `B_i` bytes, calculates `N_i` rows and yields `E_i` tokens. For 50 tok/s on this CPU both have to hold:

```text
memory :  sum B_i / E_i  <=  57 GB/s / 50  =  1.14 GB per token
compute:  sum N_i / E_i  <=  98 rows/s / 50 = 1.96 rows per token     (27B)
copies :  E_(i+1) = 1 / q(R_i),   q = share of wrong tokens of a copy with R bits
```

- (98 is now 111 to 119, see E49.) The compute wall is new: our best kernel calculated 98 rows of the 27B per second (E31, 512 rows, *measured*), so **wide trees are not free on the CPU**. More than half of all guesses have to be right, whatever the memory does.
- Check against measured speeds without guessing: 27B Q6 2.5 (llama.cpp 2.7), Qwen4 17.8 (16.3).
- **Copies do not get there.** The gains of E33, E36 and E41 were measured one at a time and do *not* add up (E47 in section 4), and below about 1.7 bits a copy falls apart. With the measured curve, moved to the 27B by the 1.6 bits that Q2_K shows (*assumed* to hold), a copy pays only while the free guesser yields fewer than about 5 tokens per pass (Q4 file).

*Projected*, dense 27B at Q4 (16.5 GB), best ladder for every guesser:

| Tokens per pass of the free guesser | 1 | 3 (today) | 6.7 (best published, DDTree) | 10 | **14.5** |
|---|---|---|---|---|---|
| tok/s | 8 | 13 | 23 | 34 | **49 to 50** |

So a dense 27B needs a guesser of well under 1 GB per token (E49: one that guesses whole blocks may be larger) that yields 14.5 tokens per pass with at most 2 guesses per token. As one chain that means about 95% right. Nothing we know does that on free text; the gap is 4.8x at E = 3 and 2.2x at the best published one. The assumption to break is the guesser, not the bits.

**In general: 50 tok/s on this CPU needs `active GB per token / E <= 1.14`.** Active GB allowed for E = 1 / 2.4 / 3.5 / 5: 1.1 / 2.7 / 4.0 / 5.7. That is the size of a mixture's active part, not of its file.

Qwen4-35B-A3B on the CPU alone, *projected* from the bytes per pass in `DONE.md` (rows of the new layer and 1.3 GB per pass for its guesses assumed; the second number with the output head proved from 4 bits, E40, and a 3-bit head for guessing): free chat 25 to 31 tok/s (E 2.36), code edits **52 to 63** (E 5.63). Free chat needs E = 4.5 for 50.

One more lever: the CPU cores get 57 GB/s, but the memory gave 71 GB/s when a second reader joined (*measured* with the graphics card). The small graphics unit inside the 9700X could be that second reader; it is not visible to Windows on this PC. At 71 GB/s Qwen4 needs E = 3.4 and the dense 27B 11.6 (*projected*; what that unit really reads is not known).

### Large models: CPU alone, and with the GPU (E48)

All *projected*, with Qwen4's curves for every mixture, rough sizes, and 1.5 rows per accepted token.

**CPU alone.** Different experts per token in a pass of 1 / 4 / 16 / 64 / 256 rows: 1 / 0.616 / 0.363 / 0.180 / 0.075 (*measured* on Qwen4), so guesses share the dense part but the experts only slowly. A 60 GB mixture gets 16 / 24 / 34 / 48 tok/s at E = 1 / 3 / 6.7 / 14.5: the same 14.5 as a dense 27B. 235B at 3 bits stays at 5 to 14 and 671B at 4 to 6 for any E up to 30.

**With the GPU**, missed experts calculated by CPU and GPU together (E46), 27 GB of GPU memory and 52 GB of RAM:

| Model | no guesses | E = 2.4 | E = 6.7 |
|---|---|---|---|
| Mixture, 60 GB | **122** | 151 | 209 |
| Mixture, 235B at 3 bits (87 GB) | 32 | 32 | 37 (50 if the SSD is never waited for) |
| Mixture, 235B at 4 bits (129 GB) | 12 | 10 | 11 (22) |
| Mixture, 671B at 2 bits (165 GB) | 13 | 11 | 11 (19) |

The 60 GB mixture is the one large case that does not hang on the curve: with no guesses 122 tok/s if the experts used last are held, 58 with popular ones, 46 if there is no pattern at all (39 if the CPU alone calculates the missed ones, without E46).

| Dense model at Q4 | E = 3, best with or without a copy on the GPU | E = 6.7 |
|---|---|---|
| 40B (24.5 GB, fits) | 77 | 172 |
| 70B (42.5 GB) | 19 (copy of 3 bits) | 26 (none) |
| 123B (75 GB) | 5 (copy of 1.7 bits) | 9 (none) |

### The equation checked again, with the model free (E49)

The user doubted the equation of E47. It holds, but three things put into it were wrong or too narrow:

1. **The choice of models was biased.** The CPU never sees the size of a file, only the **active GB per token**. E48 took large mixtures that read much per token (60 GB class: 3.4 GB, 235B: 8.9 GB) and left out those that read little (80B-A3B: about 2.4 GB of a 48.5 GB file).
2. **A guesser does not have to be under 1 GB.** That holds for one that reads its weights once per *token*. A block guesser (DFlash) reads them once per *pass*, so the law is `(B + G) / E <= 1.14 GB`.
3. **98 rows/s was the speed of our kernel for 8-bit weights** (Q6 file, fed from SSD). A new 4.5-bit kernel (AVX-512 VNNI, weights in the core's cache, control: 0 of 432 results differ from plain loops) reaches 3.0 to 3.2 T multiplications/s on 7 cores, **111 to 119 rows/s** of the 27B (*measured* as the best 1% of short windows, because a game was using the PC). So the wall is real and only 1.2x further away. RAM was not measured again for the same reason.

For exact text of a dense model there is no fourth lever: a weight that was not read could have changed the answer (E5, E30, E42 and A1 found nothing to skip). What is left is GB per pass, GB/s and tokens per pass.

All *projected* (`any.py`): chain of guesses, each right with chance p, best length chosen; 95% of the memory speed for dense models and 80% for mixtures; Qwen4's curve for shared experts; active GB of the 80B and 125B estimated from their config and file size. Controls, plain: Qwen4 14.0 (llama.cpp 16.3 *measured*), 27B at 81 GB/s 4.4 and 80B 27.5 (Janas-LLM reports 4.4 and 26.4 on its laptop).

| CPU alone, 57 GB/s | no guess | p = 0.78, best published guesser in chat | p = 0.88, same on maths | 50 tok/s needs p |
|---|---|---|---|---|
| Dense 27B, 4.9 bits (16.5 GB) | 3.3 | 13.5 | 24 | 0.955 |
| Dense 27B, 2.4 bits (8.2 GB) | 6.6 | 25 | 42 | 0.905 |
| 35B-A3B Q4 (Qwen4) | 14 | 32 | 48 | 0.89 |
| 80B-A3B Q4 (48.5 GB) | 19 | 33 | 47 | 0.895 |
| **80B-A3B at 3 bits (28.5 GB)** | 30 | **52** | 75 | **0.765** |
| 125B-A6B at 4 bits | 10 | 21 | 30 | 0.95 |

p comes from the tokens per pass that the authors of DFlash 2 report for Qwen3.8-27B (4.10 on MT-Bench, 5.46 on GSM8K, 8 rows) and Qwen3.8-Flash-Next (2.83, 4 rows). Nothing of it was run here; our own numbers in free chat are lower (2.98 on Glimmer with the first DFlash, 2.17 to 2.36 on Qwen4 with MTP). A file of fewer bits is another model with other answers: "same text" means the same as that file.

With the GPU (27 GB held, the rest in RAM, missed experts calculated by both, E46), **without guesses**, if experts used last / popular ones / no pattern holds:

| Mixture | tok/s |
|---|---|
| 80B-A3B Q4 (48.5 GB) | 148 / 93 / 74 |
| **125B-A6B at 4 bits (about 65 GB without its table)** | 82 / 50 / 42 |
| 125B-A6B at 3 bits (about 55 GB) | 96 / 63 / 53 |
| 120B-A5B (61 GB, the target of E48) | 97 / 47 / 36 |

**The 125B is Qwen3.8-Flash-Next** (125B with 6B active, plus an n-gram table of 51B that is only looked up). Its GGUF says `qwen4exp`, **the architecture this engine already runs**. What our loader refuses today: 512 experts (256), 10 used (8), experts 640 wide (a multiple of 256), low rank 320 (256). Its table (29 GB at 4 bits) no longer fits in RAM next to the experts and has to be read from SSD.

**Janas-LLM** (github.com/prabanta-dev/janas, C, GPL-3, so do not copy code) already holds experts used often in RAM, reads the rest from SSD and checks guesses with the same text. Its author reports Qwen3-Next-80B Q4 (48.4 GB) on a laptop with 32 GB of RAM: 24 to 26 tok/s plain, 37 with MTP, and 11 tok/s for the 125B at 2 bits (66.5 GB). Another user found 6x over llama.cpp on a PC with 16 GB, at 3.4 tok/s. So a cache of experts on CPU and SSD is **not new**; GPU, CPU and SSD on one matrix with the same bits still is, as far as we know.

### Streaming from SSD (E31)

```text
t(N) = max( streamed / S,  (all + streamed) / M,  N × MACs / F )
```

- `N` = rows in the pass, `S` = 7.2 GB/s SSD, `M` ≈ 57 GB/s RAM, `F` = CPU multiply rate.
- It matched the 0.6B model within about 4% at seven RAM/SSD splits.
- Streamed bytes cross the memory bus twice.
- SSD is as good as RAM only when many rows are known in advance: reading a prompt, serving many chats, or checking many accepted guesses.

| Share of 0.6B on SSD (single chat) | Slowdown |
|---|---|
| 5% | 2% |
| 11% | 8% |
| 16% | 21% |
| 50% | 4x |
| 100% | 7.9x |

### Two tiers from the same weights (E32)

The exact model on SSD checks; a low-bit copy of the same weights in RAM guesses.

```text
W parallel paths hold the exact text for at least log2(W) / h tokens
```

`h` is how surprised the copy is by the exact text, in bits per token. Measured on 27B over 11,848 newly generated tokens:

| Copy | Size | Agreement | h | E, one path | E, several paths |
|---|---|---|---|---|---|
| Q3_K_M | 13.5 GB | 0.942 | 0.22 | 16.9 | 39.3 (W=8) |
| Q2_K | 10.9 GB | 0.904 | 0.38 | 10.3 | 23.5 (W=16) |
| IQ2_XXS | 8.7 GB | 0.845 | 0.66 | 6.4 | 16.0 (W=16) |

### How many bits the weights need (E33)

```text
KL ≈ ½ · Σ λᵢ · μⱼ · δᵢⱼ²
```

`λ` is the energy of the input, `μ` its effect on the answer, `δ` the rounding error. The formula predicted the real loss well when the loss was small (0.0882 against 0.0919 bits). Above about 0.3 bits it is too optimistic.

### The budget for 50 tok/s

A single chat may read about 1.15 GB per token:

- one exact 22.9 GB pass shared by about 40 tokens, plus
- one 8.7 GB copy pass shared by about 15 tokens.

The first half is nearly there (E32). **The missing piece is an almost-free guesser for the copy that is right about 15 tokens in a row.** The training-free ones tried so far manage 1–3 tokens on new text.

---

## 3. The working drafter (0.6B)

How it works:

1. The checking pass already produces the model's final hidden state for free.
2. A small trained map turns that state plus the last token into a guess of the next hidden state, and so of the next tokens. A hash memory of earlier text is mixed in.
3. The best guesses are grown greedily into a small tree, best first.
4. One pass over the weights checks the whole tree. Only tokens that the plain model would have picked are kept.

| Part | Where |
|---|---|
| Tree drafter | [e10_hybrid.rs](archive/cpu-storage-engine/src/bin/research/e10_hybrid.rs) |
| Engine that checks a tree in one pass | [e8_engine.rs](archive/cpu-storage-engine/src/bin/research/e8_engine.rs) |
| Drafter training | [e11_ce.rs](archive/cpu-storage-engine/src/bin/research/e11_ce.rs) |
| Best trained drafter (40 MB) | `target/research-cache/e18_mlp_06b.bin` |

Results with tree size K = 9, 12 prompts × 128 tokens:

| Drafter file | Familiar prompts | New prompts |
|---|---|---|
| `e11_map_06b.bin` (first, the default) | 204.3 tok/s, E 2.65 | 161.5 tok/s, E 2.10 |
| `e18_lin_06b.bin` (10x more data) | 203.6, E 2.64 | 172.6, E 2.23 |
| `e18_mlp_06b.bin` (10x data, larger map) | **210.2, E 2.80** | **174.4, E 2.33** |

The last row was rerun on 2026-12-23: 204.7 and 173.5, with the same E.

What limits it:

- Bigger trees do not help. E levels off near 3.4 on familiar prompts and 2.5 on new ones, while each pass gets slower.
- 10x more training data added about 0.15 to E. Reaching 3x needs E ≈ 3.5 at K = 9.
- It has to be trained for each model, which breaks the "any model, no training" rule.

---

## 4. Every experiment

**Closed** means measured and not worth repeating in the same form. **Open** means it still has something to offer.

### Reading fewer weight bytes

| # | Idea | Result | Status |
|---|---|---|---|
| E1 | Skip inactive channels | Tokens use different channels, so a group of tokens needs nearly all of them | Closed (0.6B) |
| E2 | Guess with the top bits of the same weights | 1.27x at best | Closed (0.6B) |
| E3 | Replace multiplication with lookup tables | Needs at least 4 bits per input value, so nothing is saved | Closed (0.6B) |
| E4 | Early layers depend only on recent tokens | True for layers 0–2 only | Closed (0.6B) |
| E5 | Prove that groups of neurons are off | Proves only 0.3–26%, where 50–75% really are off | Closed (0.6B) |
| E6 | Store weights in fewer dimensions | Half the dimensions breaks the model (agreement 0.38) | Closed (0.6B) |
| E12 | Skip rows of the output head with a proof | Correct, but the bound is too loose to skip much | Closed (0.6B) |
| E21 | Use low precision only where the answer is clear | 2 top bits agree 0.05% of the time. Q4_K_M on 27B agrees 96.25%, worth about 1.26x | 3–7 bits not measured |
| M1 | Choose bits per token from its input | About 12% fewer bits, and worse than uniform once 8 tokens share a pass | Closed (0.6B) |
| E30 | Read only the important columns | 30B: 16% of columns gives 0.43 agreement, 32% gives 0.76. At most about 1.4x | Closed (0.6B and 30B) |
| E31 zip | Compress the weights losslessly | Saves 1–5% on Q4–Q8. F16 shrinks to 0.665, still 2.4x larger than Q4 | Closed as a replacement for quantization |
| E33 | Ideal weight coding | About 1 bit per weight better than llama.cpp in the body, but only with an entropy code. Fast fixed-width tiles save nothing | Closed for 50 tok/s; the output head is open |
| A1 (August 2026) | Skip blocks of 32 columns that add little to the result, ranked by size of the weights times size of the input | SmolLM2-135M Q8_0, 128 tokens. Share of all weight bytes that could be skipped: 0% at 0.1% error per matrix, 0.0006% at 0.5%, 0.002% at 1%. The gate was 5% at 0.1%. Even a perfect ranking, which has to read the weights first, reaches only 0.01% at 1% on the FFN down matrices | Closed (135M) |
| A2 (August 2026) | Keep the last token's result of a matrix and calculate only the blocks whose input changed (attention output matrix, one layer at a time) | SmolLM2-135M Q8_0, 128 tokens, same text for all 30 layers. Layer 18 skips 16% of its own bytes, the other 29 at most 0.2%. That is about 0.04% of the model (calculated, not measured). It is an approximation, so the same text is luck and not a proof | Closed (135M) |
| E39 | More bits for experts that are used often, fewer for rare ones, same mean size | Qwen4 routing, bits chosen on one half of the recording and judged on the other: 0.1 to 0.6 bits **worse** than the same bits for all. On paper, knowing the future, 0.62 better | Closed (Qwen4): which experts are popular changes with the text |
| E42 | The expert cache for dense models: low bits everywhere, all bits only for the neurons used last | 0.6B, 1152 tokens. 10% of the neurons hold this share of the energy of the next 32 tokens: random 0.099, popular 0.376, used last 0.440, both 0.451, knowing the future 0.597. Same next token, 2 bits plain 42.5%, with 10% exact neurons: popular 51.6, used last 51.8, both 54.2, future 57.1. 3 bits plain 71.5%: 75.8 / 75.7 / 76.1 / 78.1 | Closed (0.6B): dense neurons repeat far less in time than experts do, and the same bytes spent evenly do as well |
| E43 | Not all layers alike: some exact, the rest low-bit. Exact ones in front would find a wrong guess before the pass ends | 0.6B, 3 bits plain 71.5%. First 7 / 14 / 21 of 28 layers exact: 73.4 / 74.7 / 81.8; last 7 / 14 / 21 exact: 76.0 / 83.4 / 90.4. Even bits do better: 4 bits everywhere 83.9 at fewer bytes than 7 exact layers | Closed (0.6B): a quarter of a pass finds almost none of the wrong guesses |
| E40 | Prove the winner of the output head from a low-bit copy: weights rounded up or down at random with a seed of our own, so Hoeffding bounds the error of every row; the rows that are left are calculated exactly | Real head of Qwen4 (248,320 x 2048), 979 real states, greedy, bound for 1e9 tokens at 1e-12: no bound broken. Rows left, middle / 90th percentile: 2 bits all, 3 bits 385 / 28,504 (159 / 9,398 with 64 exact columns), 4 bits 4 / 43, 5 bits 1 / 6. Bytes against the Q8 head: 4 bits about 0.53, 3 bits about 0.45 (*calculated*). The worst-case bound of E12's kind needs 0.79 to 1.35 | **Works** offline, small: about 9% fewer bytes per token on Qwen4 for the CPU, 3 to 4% of a GPU cycle (*projected*). Not tested: 0.6B, sampling |

### More tokens per pass

| # | Idea | Result | Status |
|---|---|---|---|
| E7 | Guess from the model's own earlier text, no training | E 2.24 on familiar prompts at 64 guesses (0.6B) | Merged into E10 |
| E8, E14 | Engine that checks a tree in one pass | 16 rows cost 12–14 ms against 11 ms for one row | **Works** |
| E9–E11 | Trained drafter from the hidden state | See section 3 | **Works**, needs training |
| E13 | Much larger text memory | +0.05 E per doubling on familiar prompts, nothing on new ones | Closed |
| E15, E16 | Wider vocabulary, batched drafting | No gain | Closed |
| E17, E18 | Larger drafter, 10x data | Best 0.6B result; the data mattered more than the size | **Works** |
| E19 | 5x more data again | Stopped before training, no result | Not run |
| E20 | Time per pass of Qwen3.8-27B in llama.cpp | CPU: 1 row 382 ms, 4 rows 423, 8 rows 627, 64 rows 1491 | Reference |
| E22–E24 | Same approach on Qwen4-35B-A3B (mixture of experts) | About 25 tok/s modelled against 16 measured; first guess right 47% of the time | Set aside, the goal is dense models |
| E25 | Speed table for eight local models | See section 5 | Reference |
| E26 | Copying in real agent logs; trained DFlash drafter on 30B | Copying gives E 1.3–2.1. DFlash gives E 2.98 on new thinking text | Closed for 50 tok/s |
| E27 | Let spare rows write ahead, then copy from that | E 1.47–1.61 | Closed on thinking text |
| E28 | Think in parallel parts, then merge | E 2.86 on tasks that split. At most about 2.7 on real logs | Closed |
| E29 | A small model from another family as a text drafter | 0.6B for 30B: agreement 0.434, E 1.77. The 30B needs about 12.4 | Closed for 30B |
| E32 | Low-bit copy of the same weights | See section 2. In llama.cpp today: 2.48 tok/s against 2.49, no gain | **Open**, needs our own engine |
| E34 | Copy made of the top bits of 4-bit weights, on our GPU engine (Glimmer 30B Q4_K) | Same next token as the exact model: top 3 bits 75.4% (79.9% when refitted freely, the best case), top 2 bits 36.6% (54.6% refitted). Control with all 4 bits 98.8%. Drafter on the copy's state: 3.18 and 2.17 tokens per pass, against 3.52 on the exact one | Closed for 4-bit files. Open for Q6_K. The copy used its own memory of the text, see E41 |
| E35 | Guessing with the known draw: at temperature > 0 the noise that the exact model adds to each token is fixed by seed and position, so the drafter's candidates get the same noise | Glimmer 30B at T=1, top 20, 0.95, 4 prompts x 6 seeds: better on 6 of 6 seeds, 2.77 to 2.87 tokens per pass, 71.7 to 73.9 tok/s (+3%). Qwen4 with its MTP layer: about +4 to 6%. Nothing at temperature 0. Same text | **Works**, in the engine (`Lattice::new` and `chances` in `src/bin/magic/guess/`) |
| E36 | Repair the low-bit copy: (a) with the 16-256 strongest directions of its error, found on other chats, (b) by reusing `Wlo x`, which the exact check computes anyway, for new inputs that are mixes of old ones | 0.6B, 1152 tokens of new text, extra bytes counted as 8-bit. Wrong tokens: 2 bits 57.6%, 3 bits 28.5%, 4 bits 16.2%, 5 bits 8.6%, so **each bit cuts them by 1.8 to 2.0**. (a) rank 16 for 0.16 bits: 57.6 to 36.5% and 28.5 to 17.1%, as good as almost one more bit. Rank 64 and 256 add little. (b) no better than (a) at equal size (67.8 against 69.4% right at 2.63 bits, 85.1 against 83.9% at 3.63). *Projected* for a 60 GB dense model with 24 GB of it on the GPU, if it behaves like the 0.6B: 3.4x with the plain copy, 5.1x with (a) | (b) closed. (a) open for models larger than the GPU, but **not new**: BitNest (arXiv 2610.02800) splits the bits, EoRA (arXiv 2410.21271) does the repair |
| E37 | How many guesses to check. `old`: most tokens per ms, but by hand (1.35x the time, chance 0.02) without a drafter. `ratio`: most tokens per ms everywhere. `rate`: against the speed of the whole answer. `cal`: `ratio` with the guessers' chances corrected while running, because they are too sure of themselves (Qwen4 expects 2.57 tokens per pass and gets 2.20) | Replay (`magic guess`, modelled tok/s), old / ratio / rate / cal / rate and cal: Qwen4 181.8 / 181.7 / 178.0 / 184.7 / 184.0, Glimmer 97.0 / 97.1 / 97.7 / 98.7 / 99.2. Real `magic bench` on the 0.6B, three alternating rounds: ratio the same as old within 1.3%, cal 1 to 5% slower on greedy code edits, 3% on average | `ratio` is **in the engine**: same speed, no number chosen by hand. `rate` and `cal` closed in this form: at most 2% on replays, and the correction hurts copying |
| E41 | The low-bit copy reads the exact model's memory of the text (KV) instead of its own | 0.6B, 3 texts, control with all bits 100%. Same next token as exact, own memory, then exact memory renewed every 32 / 8 / 1 tokens: 2 bits 8.8%, then 42.5 / 48.3 / 57.1; 3 bits 59.6, then 71.5 / 74.6 / 77.3; 4 bits 79.7, then 83.9 / 85.0 / 86.5; 5 bits 88.8, then 91.4 / 92.3 / 93.5. Tokens in a row until the first mistake, checks of 32: 3 bits 2.31 to 3.78, 4 bits 3.67 to 5.08, 5 bits 6.14 to 8.42. No extra bytes read | **Works, open** for models larger than GPU memory. **Not new**: QSpec (arXiv 2410.11305), SubSpec (arXiv 2509.18344). E36 already did it; E34 did not, so its 75.4% is too low (about 83% *projected*). For Glimmer that changes nothing: it fits on the GPU, and about 83 tok/s *projected* is no gain over 80 |
| E45 | Mixture larger than its memory: guess with the model itself and leave out the experts that are not held; no second copy | Real Qwen4 weights in plain arithmetic, 384 tokens, experts as LRU left them at the last check (every 16 tokens), control 100%. Same next token: 30% held 77.3%, 20% held 66.7%, 10% held 44.8%; the best *held* experts instead of the missing ones 70.3% at 20%; 20% at random 26.6%. Right in a row 4.5 / 2.7 / 1.2 / 3.5 / 0.2 | Works, weak, **not new**: CCAMoE (arXiv 2611.28550). It cannot lower the bytes: see "The law of a mixture" below |
| E47 | All ways to improve a copy at once, at 1 to 3 bits: importance scaling with an ideal entropy code (E33, weighted without gradients), exact memory (E41), rank-16 repair (E36), repair fitted along the copy's own path | 0.6B, 1152 tokens, control 100%. Same next token without repair / rank 16 / rank 16 own path / rank 64 own path: 2.83 bits 78.8 / 79.5 / 77.1 / 78.1; 1.89 bits 46.7 / 53.2 / 54.0 / 57.1; 1.04 bits 5.1 / 15.6 / 25.8 / 31.6 (repair costs 0.16 or 0.63 bits more). The output head coded at 0.1 to 0.65 bits costs another 1 to 5 points. For comparison plain 3-bit blocks with rank 16: 82.9 | Closed (0.6B): the gains do not add up, no useful copy under 2 bits. The two walls above say what that means |
| E48 | Use what the exact model said *behind* a wrong guess (it is calculated and thrown away today) as the guess of the next pass | 0.6B, only 39 wrong chains per guesser. Tokens of the next pass, 3-bit guesser / 2-bit guesser: new guess 3.54 / 2.13; exact answers behind the wrong one 1.51 / 1.21; the old guess kept 1.56 / 1.28; best of all of them 3.77 / 2.33 | Closed (0.6B): 1.07 to 1.10x at most, more rows. After a wrong token the sentence goes another way |
| E49 | The equation of E47 checked again: kernel speed, size of the guesser, choice of the models | See "The equation checked again". Kernel 111 to 119 rows/s of a 27B instead of 98 (*measured*). *Projected*: 80B-A3B at 3 bits 52 tok/s on the CPU alone in chat with a guesser as good as the published ones; dense 27B 13.5 (Q4) to 25 (2.4 bits) | **Open, best lead**: Qwen3.8-Flash-Next (125B), same architecture as Qwen4 |
| E52a | Repair what the guessing layer (MTP) hands on to its own next step with a linear map, fitted on exact states while running | Qwen3.8-27B Q6_K, 24 free chats, 11,312 recorded exact states; the replay in plain arithmetic gives the engine's tokens per pass. **Perfect** states at every step would give 4.4 instead of 3.8 tokens per pass. Ridge maps judged on 8 other chats, first guess right: 80.3% without a map, at best 79.9% learned on 4 chats and 78.9% on 16; the state before and the token as further inputs change nothing | Closed: no map was better than none, and even perfect repair is worth 1.15x |
| E52b | Top bits of a 6-bit file as the guesser of its own exact model (E34 left this open) | Qwen3.8-27B Q6_K on our GPU engine, 1417 tokens. Same next token as the exact file: all bits 99.9% (control), top 5 bits 95.3%, top 4 bits 91.5%, top 3 bits 81.5%. The guessing layer works as well on the copy (3.32 tokens per pass on 4 bits, 3.21 on all) | 4 bits miss the 95% that the budget needed. *Projected* 83 tok/s against 68, so not alone; see "What 5x needs" |
| E52c | Read only the stretches of old keys that matter: a scout names the blocks of 64 keys a row needs, the others are skipped | Qwen3.8-27B Q6_K, 64,000 tokens of a real long text, the 16 full-attention layers. Even with a **perfect** scout, all but 1/1000 of the attention needs 73.3% of the blocks for 1 row, 93.7% for 8 rows, 99.5% for 64 rows (blocks of 16 keys: 64.6 / 89.8 / 99.0%). All but 1/100: 47.0 / 77.2 / 96.0% | Closed for this model: rows look at different places, so a wide pass needs nearly all of it |
| E52d | Fewer bits for the guessing layer itself, to make its steps cheaper | Qwen3.8-27B Q6_K, 12 free chats, 1870 tokens, tokens per pass: all bits 3.360, top 5 bits 3.330, 4 bits 3.220, 3 bits 2.773. All its steps together take 5.3 of the 51 ms per pass, so little can be saved | Closed: it loses more tokens than it saves time |
| E52e | The guesser is too modest: it says 0.597 on average for its first guess, the truth is 0.779. Its logits times 2 fit best (0.782) | Same chats in the engine, tokens per pass and tok/s: times 1 3.366 and 66.4, times 1.5 3.366 and 65.1, times 2 3.300 and 62.7; with other tree sizes at best 3.409 and 57.2 | Closed: honest chances make the tree deeper, not better, and the extra steps cost time |
| E52f | The guesser chooses its tokens without reading the output matrix: a copy with **one bit per weight** (its sign) and the input in 4 bits name 48 rows, and only those are multiplied exactly. Whole vocabulary instead of its first 65,536 tokens | Qwen3.8-27B Q6_K. On 1216 recorded states (plain arithmetic): 159 MB read instead of 1043, the true best token found every time, the best four 99.6%. In the engine, 12 free chats, 1870 tokens, same run: a step 1.23 to 1.05 ms, tokens per pass 3.397 to 3.532, **69.5 to 73.0 tok/s (+5%)** | **Works**, in the engine (`gpu/find.rs`). It only guesses, the exact model still reads its whole output matrix. With E52g in the engine, free chat greedy / T=.7 / T=1, *measured*, identical text 12/12: Qwen3.8-27B 68 / 68 / 66 to **74 / 76 / 71**, RVN 85 / 81 / 77 to 93 / 89 / 83, Qwen4 178 / 194 / 196 to 188 / 208 / 209; Glimmer (80 / 88 / 82) and the 0.6B (803) the same as before |
| E52g | Split the columns of a matrix over more subgroups: 2400 to keep busy instead of 512 | Qwen3.8-27B, ms of a pass with 1 / 16 / 32 / 64 rows: 39.9 / 41.9 / 46.5 / 62.8 to 38.2 / 40.7 / 45.3 / 57.9. RVN 29.5 / 32.9 / 37.2 / 55.1 to 28.8 / 32.1 / 36.4 / 53.6. Glimmer, Qwen4 and the 0.6B: nothing beyond the noise. 1200 and 5000 are no better | **Works**, in the engine (`BUSY` in `gpu/mat.rs`): 2 to 4% on two models |
| E52h | Larger tree for the guesser, after E52f made its steps cheaper | Same chats; rows per step, steps, chance to go on: tokens per pass, ms per pass, tok/s. 4, 8, 0.35: 3.532, 48.4, **73.0**. 8, 8, 0.20: 3.679, 51.2, 71.8. 8, 8, 0.15: 3.769, 52.9, 71.3. 6, 9, 0.15: 3.769, 53.3, 70.7. 8, 9, 0.06: 4.022, 57.9, 69.5 | Closed: more tokens, but every extra one costs more time than it brings. The size stays |
| E53 | Read a prompt in passes of 128, 256 or 512 rows instead of 64 | Kernel alone (`magic probe` in a copy, `matmul_f16.comp`, sizes of the 27B models, Q4_K and Q6_K nearly equal), us for 64 / 128 / 256 / 512 rows: ffn in 311 / 560 / 1085 / 2258 (floor of the memory 237), ffn out 151 / 302 / 580 / 1148 (119). At 64 rows it already does 55 T mult/s of the about 66 that f16 can do | Closed for the 27B models with f16: at most 1.15x on the matrices. The 1.6x that was *projected* before is wrong |
| E54 | Attention over a long text at the speed of the memory: load each key in pieces of 64 bytes, let four lanes swap values instead of loading them one by one | One layer alone, sizes of RVN, 110,000 positions, ms before and after: 1 row 1.59 and **0.91** (floor 0.72), 8 rows 1.64 and 1.25, 16 rows 1.70 and 1.69, 64 rows 3.47 and 3.25. With 64 rows the matrix cores need 2.87 with no loads at all, so memory is not the limit there. f16 queries, and workgroups that share queries, change little. A real chat, RVN, 71,650 tokens, 500 written: 58.5 and 59.1 tok/s before, 60.6 after, same text; reading 794 and 802 tokens/s | Kept, but worth only about 1.03x: a guessed pass holds more rows than one (how many was not counted), and with many rows arithmetic is the limit. Closed as a way to faster long chats with f16; the "2x" *projected* before is wrong |
| E55 | Read a prompt faster with another matrix kernel at 64 rows: int8 on the matrix cores, or one load of the inputs for 32 or 64 weight rows instead of 16 | Kernels alone (`magic probe`, Q4_K, sizes of the 27B models, 64 rows, best split, us): ffn in today 313, int8 582, shared by 32 rows 325 (986 with 64 rows at once), floor of the memory 237; ffn out 163, 359, 168, floor 119. Multiplications with no loads at all: f16 87 T/s, int8 174 T/s, so the 66 T noted before is not the limit of f16. int8 loses its lead because Q4_K has a scale every 32 columns and each partial sum has to be scaled outside the cores; splitting the scale into two int8 products costs as much as f16. One int8 version was tried | Closed in this form. At 64 rows no kernel can be more than 1.3x on the matrices, the memory stands there |
| E56 | Read a prompt without the work nobody asks for: output head only for the last pass, the rows of a chain folded into the memory at once instead of a second time with the next pass; and a pass of a new chat ends where its text leaves a known one, with a snapshot there | RVN, 9,000 tokens, *measured*: 1,055 to 1,078 tok/s with all answers, 1,160 to 1,185 without (1.08 to 1.12x). Answers, drafts, snapshots and going back to a snapshot are the same. A pass takes 52 to 54 ms on the GPU and 1.1 ms outside it, so queueing passes ahead is worth 2%. Server, RVN, three new chats with 13,680 shared tokens, one run each, old build against new, *measured*: first chat 16.1 and 14.2 s, second 9.0 and 8.2 s (it only shows where the texts part), third 8.8 and 3.1 s (8,403 against 2,850 tokens read) | Works, in the engine. The *projected* 1.2x was not reached |
| E57 | The published DFlash 2 drafters (block 8, 5 layers) for Qwen3.8-27B and Qwen4-35B-A3B in place of the layer that guesses inside the file; then both kinds of guesses joined in one tree | `magic bench free`, 6 prompts of 256 tokens, greedy / T=.7 / T=1, with E58 in both, *measured*, same text 12/12 each: RVN 100 / 88 / 92 tok/s (4.08 tokens per pass) against 96 / 92 / 85 (3.59) of the layer; Qwen3.8-27B 79 / 77 / 79 (4.10) against 76 / 79 / 74 (3.55); Qwen4 179 / 186 / 178 (2.43) against 185 / 205 / 206 (2.39). Joined, replay on two RVN texts: 63 guesses 4.30 tokens per pass for DFlash 2 alone, 4.47 for both, and the time of both guessers eats it. All 200 guesses of both together hold only 4.77 | Not in the engine: about 1.03x on two models, within the noise of 6 prompts, for 1.14 GB of GPU memory; worse on the third. The 4.10 tokens of its authors are right, and too few. More width brings nothing, what the guessers know is the limit. The code is in `target/research/e57/drafter.diff` |
| E58 | A delta net reads a tree of guesses without reading the start of each branch again: visit the rows depth first, keep the state where the tree branches | Found because real passes took 40 ms where the tuning, which only knows chains, said 35. RVN, ms per pass, chain / tree of halves, before: 24 rows 34.8 / 38.3, 32 rows 36.2 / 41.3, 64 rows 52.3 / 65.4. Kept in shared memory (20 KB per group): 32 rows 41.7 / 41.9, slower for chains. In registers: 39.1 / 39.0. In GPU memory: 24 rows 35.0 / **35.3**, 32 rows 36.5 / **37.0**, 64 rows 52.8 / **54.0**. All *measured* | Works, in the engine. Free chat with the layer inside the file, average of the three settings: RVN 88 to 91, Qwen3.8-27B 74 to 76 tok/s, one run each; Qwen4, with about as many tokens per pass, unchanged (202 and 199) |
| E59 | Attention on the matrix cores, second round: queries as f16 made once per pass, the result turned round so that all of a query lies in two lanes, weights loaded row by row; up to 8 blocks of queries go one by one instead of four together; the subgroups of the sum take parts of the text in turn; used from 512 tokens on instead of 1,024 (128 cost the 0.6B 7%: 4 us per layer in a pass of one row, 802 to 740 tok/s) | *Measured* on one layer of RVN, us before and after. 60,000 tokens: 1 row 503 / 514, 8 rows 667 / 524, 16 rows 927 / 685, 32 rows 1069 / 934, 64 rows 1856 / 1569. 1,500 tokens: 1 row 58 / 22, 8 rows 63 / 28, 16 rows 111 / 44, 32 rows 117 / 73, 64 rows 150 / 112. Whole pass of RVN after 1,000 tokens (together with E60): 16 rows 33.1 / 31.1 ms, 32 rows 40.3 / 35.6, 64 rows 58.2 / 50.7. Took apart what is left at 64 rows: products 340 us, loads and weights 290, start and end 336 | Works, in the engine. Same tokens as llama.cpp as before (RVN 596 of 600 at 12,000 tokens, Glimmer 149 of 150) |
| E60 | A delta net keeps each row of its state on four lanes instead of all 64, so most sums need no other lane; and the answer of a row comes from the state before it, so a guess that nothing follows changes nothing and needs no copy of the state | *Projected* 5x for one lane per row, *measured* slower: 64 rows 52.9 to 55.8 ms, too many registers. Four lanes, RVN, old, new, old, new: 16 rows 32.0 / 30.3 ms, 32 rows 36.5 / 34.3, 64 rows 52.9 / 48.7; the kernel alone about half the time from 8 rows on. A real pass of 16 guessed rows gained only 0.4 ms from both (32.1 / 31.7): it also reads a text and branches | Works, in the engine. Reading 9 to 14% faster on RVN; a guessed cycle about 3% |
| E61 | How likely a guess of the layer inside the file must be to be followed comes from what one more row costs, measured at the start (0.35 on dense models, 0.65 on Qwen4), instead of 0.35 everywhere; and the price of a pass is also measured one row past each block of 16 | Qwen4 free chat, one run each, greedy / T=.7 / T=1: 185 / 193 / 201 to 192 / 203 / 203 tok/s, tokens per pass 2.45 to 2.26; later runs of the same build 185 to 194 greedy. RVN 17 rows cost 32.2 ms where the old line said 30.9 | Works, in the engine, about 3% on Qwen4, nothing on dense models |
| E62 | Attention where every row looks at its own list of blocks (Qwen4 with its index), on the matrix cores: the 8 heads that share keys and values read them once together instead of each alone (`attn_cm.comp`) | *Measured* on Qwen4, 10 layers of full attention, ms per pass, before and after. After 6,000 tokens: 1 row 0.59 / 0.75, 4 rows 0.60 / 0.72, 8 rows 1.03 / 0.71, 16 rows 2.33 / 0.71, 64 rows 9.15 / 1.63; the whole pass of 64 rows 38.9 / 30.8. What made it fast: all loads of a part at once (64 rows 4.6 to 2.0 ms), and no exchange over 32 lanes where a broadcast does. 16 or 32 subgroups per group instead of 8 are slower. Reading a text of 4,000 to 22,000 tokens 1377-1407 to 1640-1702 tok/s | Works, in the engine. Reading about 20% faster; a guessed pass of 1 to 4 rows loses 0.15 ms, one of 8 rows gains 0.3. Agreement with llama.cpp 1533 of 1600, long texts 289, 299 and 299 of 300 |
| E63 | Where a 5x guesser could come from: half of the model itself, or a small model of the same or another family | See "What can guess well enough (E63)" in section 7. The middle of Glimmer does not know the end (0.26 the same next token at half depth, with a fitted map); a 4B model gives 2.6 to 4.6 tokens per pass; a low-bit copy as a middle step is worth nothing with today's guesser (*projected*) | **Closed** in these forms |
| E64 | A guesser that learns on the CPU while chatting: small corrections to what the DFlash 2 drafter of Glimmer offers, learned from the text the model writes. Tested offline, the exact model unchanged | See "A guesser that learns from the chat (E64)" in section 7. *Measured* on the later turns of 6 chats, tokens per pass: today 3.37, best learner 3.38, copy alone 1.41. Picking the true token whenever it is among the drafter's first 16 gives 4.32, among its first 64 gives 5.59 | **Closed** on Glimmer for corrections of its offers (the bar was 4.5). Not tested: training the whole drafter, other models |
| E65 | Best case of all free sources together on Glimmer: the drafter's 64 offers, the copy guesser and the model's own second choices of the pass before, with perfect choosing | See "All free sources together (E65)" in section 7. Tokens per pass, best case: drafter 5.59, with the copy guesser 6.24, with the first 4 choices of every row of the last pass 6.98 (204 tok/s calculated), with all 64 choices 9.85 (286). The same number of extra names from the drafter's own longer list gives nearly as much | Naming is **not** the limit, choosing is. Open: a chooser that gets part of this without knowing the truth |
| E66 | A better chooser on Glimmer: a small scorer over what the drafter, the copy guesser and the model's own last pass say about each candidate, fitted on 6 chats and run live on 6 others. The same without the drafter, and a budget of ways to 5x besides the drafter | See "Choosing better (E66)" in section 7. *Measured* live: 3.55 tokens per pass against 3.37, 101 tok/s calculated against 92 (goal 190). Without the drafter 1.93 and about 64 tok/s (1 ms of guessing assumed) | **Open** as a small gain (+10%), **closed** as the way to 5x in this form |
| E67 | Choosing by meaning on Glimmer, without a drafter: the scorer of E66 also gets the exact model's last state, through linear maps solved in closed form | See "Choosing by meaning, without a drafter (E67)" in section 7. *Counted* offline on recorded live rows, no live run: 2.02 tokens per pass against 1.93, 68 tok/s calculated against 64 (goal 190); about 66 with the *projected* cost of the maps | **Closed** as the way to 5x: a real gain, but 5% where 180% is missing |
| E68 | A meter on every weight (Qwen3-0.6B, Glimmer 30B): how much each one moves the final token, how few bits are enough if they are placed by that, and how much of every input is already known from earlier rows | See "What every weight does to the final token (E68)" in section 7. *Measured* offline: impacts cancel to 0.017% of their size and are spread over all weights; same winner with an ideal code: 3 bits .943, 2 bits .877, 1 bit .757; the last 64 rows save 0.4 to 0.5 bits. *Projected*: a copy reaches 62 tok/s alone, 103 with the drafter (goal 190) | **Closed** as the way to 5x: skipping weights, a low-bit copy with bits by impact, and the known span |
| E69 | A judge that learns from the exact passes of the running chat (Glimmer 30B, offline): a net with 5.8 million weights that gets the last exact state and says what the model will say 1 to 8 places ahead | See "A judge that learns from the running chat (E69)" in section 7. Tokens per pass on recorded live rows, without the drafter: no judge 2.090, standing still 2.140, learning 2.177 (72.3 tok/s *calculated*, without the time of the judge; needed about 5.4). With the drafter 3.566 becomes 3.586 (104.3). Four times the text for its start adds 0.02. Also corrects the scores of E64 to E67 | **Closed** as the way to 5x: what it learns is real but small |
| E70 | The chooser of E66 in the engine, fitted by itself on any model: linear weights, learned from the engine's own passes, first from six built-in questions when a model is loaded | See "The chooser in the engine (E70)" in section 7. *Measured* live, free chat, tok/s before and after: Glimmer 78.5 / 81.7, Glimmer without its drafter 38.5 / **56.3**, Qwen3-0.6B 806 / **940**, RVN 87.0 / 90.4, Qwen4 208.7 / 211.2, Qwen3.8-27B 76.5 / 77.4. Same text everywhere | **Works, in the engine.** Large without a drafter, small with a good one |
| E71 | Prompts read in passes of 512 rows instead of 64; experts get only the rows that chose them | See "Prompts in wide passes (E71)" in section 7. *Measured*, the first 8,000 tokens of a prompt, tok/s, llama.cpp / ours: Qwen3.8-27B 910 / **1,388**, RVN 1,210 / **1,453**, Glimmer 1,276 / **1,436**, Qwen4 3,723 / **4,025** (before 1,646; 9,510 tokens in one go, all experts on the GPU). The same bits as in passes of 64 rows | **Works, in the engine.** Behind llama.cpp still on the 0.6B (about 2x) |
| E32b | Guess several future positions at once | E 1.49 at 25 rows, 1.61 at 98 rows | Closed |

### Streaming

| # | Idea | Result | Status |
|---|---|---|---|
| E31 | Stream all weights from SSD | 0.6B output identical to RAM. One chat 11.4 against 89.8 tok/s; 256 chats together 1935 against 2249 | **Works** |
| E38 | Mixture of experts larger than its memory: hold the experts used **last** (LRU), not the most popular ones | Table below. Replayed on the recording of E22; run in the engine in E50 | **Works** |
| E50 | E38 in the engine: the GPU looks up, brings in and throws out experts inside the pass; and the sizes and weight types of the 125B | See "Experts used last, in the engine" | **Works** on Qwen4; the 125B itself not run |
| E51 | Long chats without getting slow; the real 125B; bugs of the whole engine | See "Long chats, and the real 125B" | **Works.** Qwen4 writes 87 tok/s plain at 128,000 tokens; the 125B runs at 64 to 77 tok/s |

**Experts used last against popular experts (E38).** Qwen4-35B-A3B, 5,983 recorded tokens, 40 layers, 8 of 256 experts per layer, judged on the second half. Share of the needed experts that are *not* held:

| Experts held | Most popular ones | Used last (LRU) | Same, order of the tokens shuffled (control) | Best possible, knowing the future |
|---|---|---|---|---|
| 5% | 0.896 | 0.510 | 0.938 | 0.296 |
| 10% | 0.808 | 0.338 | 0.829 | 0.177 |
| 20% | 0.658 | **0.177** | 0.659 | 0.084 |
| 30% | 0.529 | **0.101** | 0.506 | 0.046 |
| 50% | 0.316 | 0.038 | 0.256 | 0.017 |
| 70% | 0.151 | 0.015 | 0.083 | 0.005 |

- The control shows that the gain is order in **time**: 43.6% of the needed experts were used one token before, 71.4% within 8, 92.4% within 64. The note on E22 that put it down to popular experts was wrong.
- It is not copied text: 0.101 missed on new text and 0.107 on tokens that could be copied (30% held). It varies: 0.068 to 0.142 per 250 tokens, 0.375 in the worst 1% of the tokens.
- Cost of a miss is `bytes of the active experts x share missed / speed of the path`. Qwen4 with 6.2 GB of its 20.7 GB of experts on the GPU: 2.3 ms more per row over PCIe, twice that if the expert is read again to keep it (*projected*).
- *Projected* for models that do not fit, one row, no guessing, with **Qwen4's curve taken for all of them** and sizes that are rough: 60 GB (gpt-oss-120b class) about 105 tok/s, popular experts on the GPU and the rest on the CPU about 54; 235B-A22B at 3 bits (87 GB) about 24 against 8.5; at 4 bits (129 GB) about 8.7 against 2.5; 671B at 2 bits (165 GB) about 9.4 against 2.8.
- **The unknown is the curve of other models.** MoE-SpeQ (arXiv 2511.14102) reports only 29.2% hits with LRU on DeepSeek-V2-Lite. Qwen4 is the only mixture on this PC.
- Same text: an expert has to be calculated by the same GPU kernel wherever its weights lie. The CPU adds in another order, so its sums differ in the last bits.

**Experts used last, in the engine (E50, 2026-12-25).** Qwen4-35B-A3B, `magic bench free --ctx 32768`, all *measured*, identical text 12/12 in every row:

| Run | GPU memory | Plain | Guessed: greedy / T=0.7 / T=1 |
|---|---|---|---|
| Before | 25.7 GB | 122 | 185 / 185 / 187 |
| All experts on the GPU, new code | 25.7 GB | 122 | 185 / 185 / 188 |
| 77 of 256, copies of 77 in RAM | 11.6 GB | 94 | 117 / 121 / 120 |
| 77 of 256, copies of 40 | 11.6 GB | 88 | 111 / 114 / 112 |
| 77 of 256, copies of 16 | 11.6 GB | 83 | 104 / 105 / 105 |

- At the user's own setting (context 153,600) 248 of 256 experts fit: 118 plain, 177 / 187 / 188 guessed, 1.9 GB of system memory.
- Two answers of 700 tokens are the same byte for byte with 77 and with all 256 experts on the GPU; so are 5,453 tokens read again after going back, and texts that were parked.
- Nothing else got slower, free chat before and after: 0.6B 798 / 797, Glimmer 77 / 79 (87 / 89 at T=0.7; its pass of 64 rows went from 55.7 to 50.4 ms), RVN 84 / 85.
- Mostly 9 to 14% of the experts are missed (one text 33%); E38 said 10.1%. It costs 2.4 ms per token, E38 projected 2.3.
- One expert is a matrix at an address, so the kernel does not change when it moves, and neither do the bits.
- Throwing out an expert that has no copy in RAM means writing it back over the same PCIe. That is why copies pay: always writing back gave 81 plain.
- The price of a row has to be learned while writing: misses depend on the text. With the price measured at the start, guessing gave 107 to 111 instead of 117 to 121.

*The 125B without its file.* `target/research/e50/standin.py` writes 5 layers with the names, sizes and types of the published 2-bit file and random weights; llama.cpp and the engine then have to say the same. 158 of 160 next tokens agree. The first version of the file was worthless: its weights were not balanced around 0, so 160 prompts had 2 different answers, and 160 of 160 agreed for nothing.

**Long chats, and the real 125B (E51, 2026-12-25).**

*What a long text cost.* Qwen4 looks at 512 blocks of 4 tokens, chosen from the whole text. So its attention does not grow, but choosing did: 39.8 ms of a 64-row pass at 72,000 tokens. One workgroup went through all blocks of a head while the rest of the GPU stood still. Now the scoring is spread over the whole GPU and a second step picks. `magic bench qwen4 long <file>`, *measured*; the context set was not the same in both columns, see the brackets:

| Tokens in the chat | Reading, before (72k) | Reading, now | Plain writing, before | Plain writing, now |
|---|---|---|---|---|
| 2,000 | 1086 | 1233 (36k) | 106 | 102 |
| 16,000 | 1004 | 1324 (36k) | 85 | 101 |
| 32,000 | 851 | 1293 (36k) | 72 | 101 |
| 64,000 | 672 | 1198 (150k) | 53 | 92 |
| 128,000 | | 1081 (150k) | | 87 |
| 153,408 | | 972 (150k) | | 84 |

- *The CPU waited for the GPU and the GPU for the CPU.* The rows of the n-gram table for the next pass were looked up between two passes, 5 ms each. While a prompt is read the next tokens are known, so they are looked up while the GPU works (`Model::expect`): 0.1 to 0.6 ms.
- *Loads one after another.* The kernel of the attention asked for the place of every token of a block one by one. Eight at a time, once per query: 1.02 to 0.60 ms per token.
- Rendering and cutting a chat of 200 messages (about 190,000 tokens) into tokens went from 42 to 47 ms down to 3.3 to 4.6 ms per request: ASCII needs no Unicode tables, and messages are independent, so all threads take part.

*Attention over the whole text (RVN, Qwen3.8-27B, Glimmer, 0.6B).* A coding session of the user, through opencode with the old build, wrote 46 to 85 tok/s at 13,000 to 24,000 tokens and 20 to 45 at 55,000 to 112,000. Nothing old was read again there; every pass itself became dearer. The kernel read all keys and values 24 times per layer for 64 rows, once per group of rows. Now `far_score.comp` scores parts of 8,192 positions against all rows at once, `far_sum.comp` adds the values up, and memory is read once per part. `magic bench RVN long`, context 153,600, *measured* on a quiet machine, before and after:

| Tokens in the chat | Reading, tok/s | 64 rows, ms | Plain, tok/s | Guessed, tok/s |
|---|---|---|---|---|
| 2,000 | 956, 1005 | 57.4, 57.6 | 30, 31 | 129, 131 |
| 8,000 | 904, 1035 | 67.6, 58.0 | 29, 30 | 77, 84 |
| 32,000 | 611, 871 | 112.6, 72.9 | 27, 26 | 125, 142 |
| 64,000 | 429, 720 | 169.0, 92.3 | 23, 21 | 76, 98 |
| 128,000 | 272, 535 | 275.8, 131.7 | 14, 16 | 44, 66 |
| 153,408 | 204, 431 | 317.0, 146.3 | 14, 15 | 51, 78 |

*The last column is too high, before and after* (found 2026-12-26): the plain answer ran first and the copy guesser had learned it by the time the guessed one was timed. The other columns are not touched by that. `magic bench long` now starts both answers with the same memory.

- At 153,408 tokens attention takes 94.6 ms of a 64-row pass (261.3 before) and 35.2 ms of a 1-row pass (38.3 before).
- *What is left is an assumption, not a law:* that one row reads every old key and value once. With it, plain writing falls to half. E52c measured how many a row really needs: 73% of the blocks for 1 row and 99.5% for 64, so on Qwen3.8-27B the assumption holds. Only width helps: the same reading serves 64 rows. Or a choice of what to read, as Qwen4 has it; for a model that was not trained so that is an approximation, allowed as a guesser only.
- *Reading order matters more than arithmetic.* A version that took one head over the whole text first was slower: the parts of one head lie on few memory channels.

*A coding chat, turn after turn* (RVN, `longchat.py` through the server, context 153,600, one run each on a quiet machine, *measured*; the build after E50 and the one with E51 and E52):

| Tokens in the chat | Reading the new part, tok/s | Long answer after it | Tool call | Next answer | Short answer |
|---|---|---|---|---|---|
| 22,000 | 784, 986 | 77, 94 | 83, 98 | 86, 105 | 80, 97 |
| 59,000 | 467, 767 | 60, 84 | 77, 130 | 119, 166 | 79, 129 |
| 109,000 | 297, 575 | 50, 79 | 78, 152 | 96, 156 | 114, 172 |

A later turn reads only its own 17 to 46 tokens and waits 0.05 to 0.12 s for them. The answers repeat much of the text (4.7 to 15 tokens per pass), so these speeds are not free chat.

*The real 125B* (Qwen3.8-Flash-Next, `Q2_0`, 66.4 GB, checksums right), on the 32 GB GPU with 64 GB of RAM, all *measured*:

| | tok/s |
|---|---|
| llama.cpp, `--fit on`, 8 threads | 36.9 |
| Ours, plain | 64 to 67 |
| Ours, guessed, free chat | 73 to 77 |

- Identical text with and without guessing 12/12. The same next token as llama.cpp 1010 of 1024 (98.6%); every difference is a near tie.
- 324 to 335 of 512 experts per layer are on the GPU, 1.6 to 3.2% are brought in per token, 36.2 GB lie in system memory. Ready in 60 s, reads 357 to 454 tok/s.
- The file has no layer that guesses, so a pass gives only 1.07 to 1.13 tokens. That is what is missing, not bytes.
- The stand-in of E50 had missed two things: the real file does not list its layers that remember, and it packs two small matrices as `Q2_0`. A stand-in has the author's idea of a file, not the file.
- llama.cpp's own expert cache (`--moe-cache-fit`) could not start: it asked for one buffer of 9.2 GB. A smaller cache was not tried, so 36.9 may not be its best.
- Its list of probabilities leaves out a token when a character is cut in two (₹), and everything after it is off by one. Two gaps of 5.8 and 11.6 were that, not us.

**The law of a mixture larger than its memory (E44).** LRU already shares an expert between neighbouring tokens, so checking many rows in one pass saves almost nothing: 20% held, fetched per token 0.174 with 1 row, 0.166 with 4, 0.158 with 8, 0.145 with 16 (if all guesses are right). Wrong guesses add bytes. So on such a model **tok/s is bound by fetched bytes and not by guessing**; what is left is a better choice of what to hold, and a faster path.

| Experts held | LRU | Rule learned on the first half (age and use counts) | Next 4 / 16 / 64 tokens known | All known |
|---|---|---|---|---|
| 5% | 0.510 | 0.435 | 0.343 / 0.296 / 0.296 | 0.296 |
| 10% | 0.338 | 0.294 | 0.263 / 0.186 / 0.177 | 0.177 |
| 20% | 0.177 | 0.161 | 0.154 / 0.123 / 0.084 | 0.084 |
| 30% | 0.101 | 0.096 | 0.094 / 0.081 / 0.057 | 0.046 |

Who can tell the future? The guess of E45, if its tokens are right, names 68 to 71% of the missing experts (76% at 30% held), as well 15 tokens ahead as 1, with 0.3 to 0.4 named in vain per needed one. The state of an earlier layer is worse: 47% one layer ahead and 35% two ahead (top 8, 20% held, 1.2 and 1.8 in vain).

**CPU and GPU with the same bits (E46).** The CPU could calculate missed experts next to the GPU (71 GB/s together, 28.7 over PCIe alone), but its sums differ in the last bits. Whole numbers do not have that problem: their sum does not depend on the order. The weights of a GGUF block of 256 already are whole numbers; the inputs have to become so. *Measured* on the 0.6B, 1152 tokens, same next token as with the inputs as they are:

| Inputs | Same next token |
|---|---|
| f16 (the engine today) | 99.91% (1 wrong) |
| 16 bits, one step per row | 99.83% (2 wrong) |
| 12 / 10 / 8 bits, one step per row | 99.6 / 97.6 / 91.7% |
| 8 bits, one step per 256 / 32 values | 96.7 / 98.8% |

One matrix (0.6B, 64 real rows, weights as 8-bit whole numbers) added in two orders: whole numbers equal everywhere, f32 equal in 8% of the results; the largest sum needs 27 bits. **Open, the best lead next to E38. Not tested:** any CPU or GPU kernel, so neither its speed nor that both really give the same bits; the float sums over blocks of 256 need a fixed order. 16-bit inputs are two 8-bit pieces on the matrix cores, twice the multiplications. Same bits on CPU and GPU are **not new** (BitExact LLM, arXiv 2612.14014, is slow at 3 to 7 tok/s); we found nobody who uses them to share one matrix between the two.

*Projected* tok/s, one row, no guessing, Qwen4's curve and rough sizes as above:

| Model | LRU, misses over PCIe | and the CPU helps | and the SSD never waited for (upper bound) |
|---|---|---|---|
| 60 GB | 111 | 125 | 125 |
| 235B-A22B 3 bits, 87 GB | 25 | 34 | 38 |
| 235B-A22B 4 bits, 129 GB | 9.2 | 13 | 21 |
| 671B 2 bits, 165 GB | 10 | 14 | 26 |

The last column needs somebody who names all experts in time and costs nothing; E45 names about 70% and costs GPU time.

**Papers read for this (2026-12-24, numbers are the authors', not checked by us).** PagedMoE (arXiv 2611.03173) runs a 397B mixture from SSD at 8.89 tok/s, APRO-MoE (arXiv 2612.16084) holds low-bit experts and adds the missing bits from SSD, 2.1 to 2.6x; **both change the text**. We found nobody who holds low-bit experts and lets the exact model check them. DuoRate (arXiv 2610.13328) finds as E39 does that popularity drops out of the best bits. For guessing: a tree over DFlash gives 6.58 to 6.70 tokens per pass instead of 4.28 to 4.38 on MT-Bench (DDTree, arXiv 2604.12989); a drafter that learns while it runs goes from 2.9 to 4.5 on code (TTS, arXiv 2605.09329); about 13 tokens per pass at 16 guesses is the bound for 8B models (arXiv 2512.11718), so our 2 to 3.5 is a limit of the guessers and not of the mathematics. CCAMoE skips missing experts as E45 does: 46 tok/s on Qwen3-30B-A3B, 1.8 to 2.3x over other programs. Prefetch-Steered Routing (arXiv 2610.34721) counts 105 copied experts per token with exact guessing against 29 without, which fits the law above; it changes the text. SpecMD (arXiv 2602.03921) says other mixtures follow the order of the layers and not recency, the opposite of our curve: one more reason to measure a second mixture.

Body-only bits per weight against agreement for E33, on 2570 tokens of new text (0.6B):

| Method | Bits @ agreement |
|---|---|
| llama.cpp Q4_K_M / Q3_K_M / Q2_K / IQ2_XXS | 4.78 @ 0.895 / 3.87 @ 0.789 / 2.95 @ 0.650 / 2.11 @ 0.342 |
| Importance scaling + entropy code | 3.78 @ 0.891 / 2.80 @ 0.772 / 1.87 @ 0.472 |
| Full rotation + entropy code | 1.68 @ 0.553 / 0.62 @ 0.166 |
| Importance scaling, fast fixed-width tiles | 4.51 @ 0.873 / 3.21 @ 0.704 |

---

## 5. Real llama.cpp speeds on this CPU (E25)

128 tokens, greedy, tok/s. "Copy" is llama.cpp's n-gram drafting: no training and no second model.

| Model | Code edit: plain → copy | Document quote: plain → copy | Free chat: plain → copy |
|---|---|---|---|
| Qwen3-0.6B | 77.9 → 224.1 | 80.5 → 169.1 | 87.8 → 86.9 |
| Qwen4-35B-A3B | 15.7 → 30.7 | 16.3 → 25.7 | 16.3 → 16.1 |
| Ornith-1.5-35B | 19.8 → 28.2 | 20.5 → 26.5 | 20.5 → 20.4 |
| Qwen3.8-27B | 2.7 → 7.4 | 2.7 → 11.1 | 2.7 → 2.7 |
| Gemma 4 31B | 3.0 → 7.7 | 3.0 → 14.0 | 3.1 → 3.1 |

llama.cpp's drafting is not exactly equal to its own plain output: 3 of 27 runs differed at near-ties.

---

## 6. Greedy storage planner (archived engine, separate from the drafter)

[placement.rs](archive/cpu-storage-engine/src/storage/placement.rs) decides which weights stay in RAM and which stream. Each step pins the tensor that saves the most SSD reads.

- Its 8 tests pass on the last commit (`dac09a2`).
- Toy model, 4 tokens, same output: SSD bytes 264 → 168 at a 64-byte budget and 264 → 96 at 128 bytes, against a plain LRU cache.
- It is connected only to the toy model, never to the GGUF path.
- Bug: the final report leaves out the bytes loaded at the start.
- *Projected* for 27B with 16 GB of RAM: about 1.0 tok/s, against 0.3 with LRU.

---

## 7. What to try next

In the order I would take them:

0. **Tokens per pass for the 125B** (E51): it runs, at 1.1 tokens per pass, because its file has no layer that guesses. A pass of 64 rows costs 5 times one of 1 row, so there is width left.
1. **Connect the greedy planner to the GGUF path** and measure it on 0.6B at several RAM budgets. It needs no training and loses no quality. Fix the main build first (section 9).
2. **Build a two-tier engine (E32)** in which the copy is made of the top bits of the exact weights, so the SSD only sends the rest. llama.cpp showed no gain because its 6–12 row checks take 576–671 ms, against about 390 ms for one row.
3. **Find the free guesser for the copy.** This decides whether 50 tok/s is reachable. It has to be right about 15 tokens in a row without per-model training.
4. **Shrink the output head to 0.5–1.6 bits** (E33). It would save about 0.8 GB of a 10.9 GB 27B copy. Tested on 0.6B only.
5. **Add copy drafting to our own engine.** It is free and gave 2.7–4x on Qwen3.8-27B in llama.cpp when the answer repeats the prompt.

### What 5x needs (Qwen3.8-27B Q6_K, E52)

133 tok/s are 7.5 ms per token. *Measured* on free chat text: one row takes 38.4 ms, and a pass with its guesses 48.4 ms for 3.53 tokens, 73.0 tok/s.

- Even if width and guessing cost nothing, a pass has to bring 38.4 / 7.5 = **5.1 tokens**. At the present 48.4 ms it has to bring **6.4**.
- The layer that guesses does not get there: 4.0 tokens per pass with the largest tree tried (E52h), and *projected* 1.15x more if its states were perfect (E52a).
- Its chances, its bits and its tree size are used up (E52d, E52e, E52h). The kernels have a few percent left.

So one of two things has to change: a guesser that is right more often, or a pass that reads fewer bytes. What is known about both:

| Lever | Worth | How sure |
|---|---|---|
| A drafter file published for the model (DFlash 2) | 4.10 tokens per pass on our free chat, 79 tok/s | *measured* (E57); no real gain over the layer in the file |
| The top 4 bits of the same file as a second guesser | 91.5% the same next token; about 83 tok/s alone | agreement *measured*, speed *projected* |
| Both together | about 125 tok/s | *projected*, and still short of 133 |

Thought through again on 2026-12-25, on paper only, all speeds *projected*:

- DFlash 2 makes its guesses in one pass of about 3 ms, where the guessing layer takes 8 steps of 5.3 ms together. With the 4.10 tokens of its authors that is about 89 tok/s. If the guessing layer then judges its candidates in one wide step, about 100. **Tried in E57:** 79, because a pass with all its guesses takes about 52 ms, not 46, and joining both guessers brought nothing. The line "Both together" above rests on the 4-bit copy, whose own gain is not proven.
- A mixture model (Qwen4-35B-A3B) as the guesser of the 27B: about 15 ms per token, and both do not fit into the GPU. No.
- Passes that overlap in time: they read the same bytes, so nothing is won. No.

Not measured yet:

- how deep into a 27B model with state-space layers the final token is already settled (Glimmer: E63)
- skipping rows instead of columns
- E21 with 3–7 top bits
- decoding speed of an entropy code (only estimated)
- the E1–E6 ideas on a 27–30B model; they were closed on 0.6B only

The GPU engine runs the Qwen3.8-27B since 2026-12-25 (`DONE.md`, 21e); the archived CPU engine does not.

### What can guess well enough (E63)

Three sources, all *measured* greedy on recorded answers unless it says otherwise.

**1. The model's own first layers.** Glimmer 30B, 4 answers of 400 tokens, share of the same next token as the full pass (control: the true end states through the same path give 1.000):

| State taken after | As it is | With a fitted linear map | One path, up to 15 guesses |
|---|---|---|---|
| 13 of 52 layers | 0.002 | 0.260 | 1.35 |
| 26 | 0.005 | 0.260 | 1.35 |
| 39 | 0.131 | 0.396 | 1.65 |
| 49 | 0.435 | not fitted | 1.8 (as it is) |

The map was fitted on 15,088 states of answers to other questions; with half of them the share was at most 0.009 lower, so more text of this kind would hardly help. Leaving out every eighth layer between 8 and 43 costs more (0.779) than the 2-bit copy of E32 (0.845). Not tested: a map that is not linear or that sees earlier tokens.

**2. A small model of its own**, 4B at Q4_K_M. Agreement of the first choice, and tokens per pass of the best tree, calculated from the measured chances (12 answers, 197 to 400 tokens each):

| Small model | For | First choice | One path | 16 rows | 32 rows | 64 rows |
|---|---|---|---|---|---|---|
| Qwen3.5-4B (same family) | RVN | 0.622 | 3.0 | 4.0 | 4.6 | 5.2 |
| | Qwen4 | 0.566 | 2.8 | 3.7 | 4.1 | 4.5 |
| Gemma 4 E4B (another family) | RVN | 0.561 | 2.6 | 3.4 | 3.7 | |
| | Qwen4 | 0.469 | 2.2 | 2.7 | 3.0 | |
| | Glimmer | 0.455 | 2.0 | 2.6 | 2.8 | |

For RVN the layer inside the file reaches about the same (3.6 to 4.1) for far fewer bytes. For Qwen4 the small model of the same family knows more than the layer (2.2 to 2.7), but one guessed token reads its 2.7 GB, about 4.4 ms at full memory speed (*projected*), where the goal is 1.67 ms per token.

**3. A low-bit copy as a step between the free guesser and the exact model.** With `g` tokens per pass from the guesser, a copy that costs the share `s` of an exact pass, and even if the copy were always right, the gain over guessing for the exact model directly is at most `1/s`. *Projected* tok/s from the pass times and the agreements of E32 and E52b (the ones of the 27B taken for Glimmer too), best number of copy passes per check:

| Copy | g = 3.3 (today) | g = 6 | g = 10 | g = 15 |
|---|---|---|---|---|
| Glimmer, 0.904 at 57% of the bytes | 73 | 99 | 129 | 165 |
| Glimmer, 0.942 at 70% | 76 | 112 | 145 | 198 |
| Qwen3.8-27B, 0.904 at 48% | 60 | 82 | 104 | 131 |
| Qwen3.8-27B, 0.942 at 59% | 63 | 92 | 119 | 157 |

Today without a copy: 80 and 79. The copy checks one path here; several would help it a little.

**What follows.** A guesser that brings 10 tokens per exact pass needs no copy at all, so on the GPU a copy is not the missing part. Everything hangs on the first guesser. Glimmer needs about 7 tokens per pass at today's cycle, or 6 if guessing cost no GPU time.

### A guesser that learns from the chat (E64)

Glimmer 30B with its DFlash 2 drafter, temperature 1. Recorded: 12 chats of 5 turns and the 4 free texts of the bench, for every position the drafter's 64 best tokens in each of its 15 rows, and its states. The replay then counts tokens per pass for any changed offers. Controls: the text drawn again was the recorded one token for token, and the replay gives 3.05 on the bench prompts where the bench measured 3.02.

Turns 3 to 5 of chats 7 to 12 (18 texts). Tokens per pass *measured* in the replay, tok/s calculated from measured pass times, without the time for learning:

| Offers | Tokens per pass | tok/s | With all 63 guesses |
|---|---|---|---|
| Today | 3.37 | 92 | 3.64 |
| Copy guesser alone | 1.41 | 41 | |
| A few weights per row (scale, words and pairs seen in this chat), learned on chats 1 to 6 | 3.29 | 90 | 3.54 |
| A map on the drafter's state (6656 x 256), learned after every turn, all earlier chats | 3.38 | 93 | 3.64 |
| The same, learned from the same chat only | 3.36 | 92 | 3.60 |
| Best case: the true token first whenever it is among the first 16 | 4.32 | 122 | 4.34 |
| Best case: among the first 64 | 5.59 | 157 | 5.63 |

- **It memorises, it does not carry over.** Learned on half of the chats (102,614 rows), the map lowers the loss there from 1.306 to 1.276, and on the other half it stays at 1.412. The rates were tried on these same chats, so the numbers above are kind to the learner.
- **A lower loss is not more tokens.** The few weights lowered the held-out loss from 1.285 to 1.201 and lost tokens per pass.
- **The offers are the ceiling.** The true token is among the first 64 in 96% of the first rows, 87% of the second, 67% of the fifth and 48% of the fifteenth. The goal needs about 7.3 at today's cycle, so perfect choosing among these 64 is not enough by itself. E65 shows that a longer list lifts this ceiling.

What blocks is the assumption that this drafter names all candidates. E65 tested it.

### All free sources together (E65)

The recording of E64, turns 3 to 5 of chats 7 to 12 (18 texts, 6380 tokens), Glimmer 30B. Best case: the true token goes first whenever a source names it, as long as every step before it was named too. **Nobody can choose like this; the numbers say what the names are worth, not what the engine would do.** "Second choices" are the 64 likeliest tokens of every row of the pass before, wrong branches included, looked up at any place. Those runs drove the exact model with real passes.

Tokens per pass *measured*, tok/s calculated from measured pass times (a game ran, so nothing was timed):

| Names from | Tokens per pass | tok/s |
|---|---|---|
| Today, real choosing | 3.37 | 92 |
| Drafter's first 64 | 5.59 | 164 |
| + copy guesser | 6.24 | 182 |
| + first 4 second choices of every row (46 names) | 6.98 | **204** |
| + all 64 second choices (598 names) | 9.85 | **286** |

These use trees cut by price, about 19 rows. The goal is 190.

Are the second choices special, or does any longer list do it? Passes of 64 rows, all on top of drafter and copy guesser (6.20 by this count):

| Extra names | About 95 | About 300 | About 1000 |
|---|---|---|---|
| Second choices of the last pass | 7.81 | 9.69 | 13.16 |
| The drafter's own list, made longer | 7.44 | 8.93 | 10.98 |
| Last different tokens of the chat | 6.83 | 7.69 | 8.87 |
| Control: second choices of 40 passes before | 6.56 | 7.05 | 8.33 |

- **Controls.** The replay gives E64's 3.37, 4.32 and 5.59 again. Live passes without second choices give the same 6.25 as the replay, and the model draws the recorded token in 97.7% of the rows. The second table is counted from the passes of one live run; run live, its first column gave 7.89 (counted 7.81) and the control 6.50 (counted 6.56), its last one 13.39 (counted 13.16).
- **Part of the gain is only the length of the list.** A thousand old names lift 6.2 to 8.3. The gain of the last pass over that control is 1.3 tokens at 95 names and 4.8 at 1000.
- **They know the word, not the place.** Where drafter and copy guesser first fail, 78% of the missing tokens are somewhere in the last pass, but only 27% in a row that predicts that same place.
- **The names were never the limit.** Just reading the drafter's list to 160 instead of 64 gives a best case of 7.44, above the 7.3 the goal needs. Today's choosing gets 3.37 out of a possible 5.59, and more names make choosing harder.

What blocks now is the assumption that the drafter's score is the best way to choose. The cheapest test: on this recording, raise a candidate's score when the last pass named it (by its chance there and its distance), with a few weights fitted on chats 1 to 6, and count real tokens per pass on these 18 texts. The bar is 3.37.

### Choosing better (E66)

Glimmer 30B, the 18 late texts of E65. For every step of the tree the candidates of all sources go into one list, and a small scorer gives each a chance from 11 numbers: the drafter's score, the exact draw noise, the chance the last pass gave this token at the same place, after the same token (t1), after the same two tokens (t2), in any row, and what the copy guesser says. The weights are fitted on chats 1 to 6 (30 texts) and are not touched afterwards. The scorer is linear or a small net.

**Live passes of the exact model, trees cut by price.** Tokens per pass *measured*; tok/s calculated from measured pass times plus 5 ms for the drafter, or an *assumed* 1 ms without it:

| Chooser | Passes | Tokens per pass | Rows | tok/s |
|---|---|---|---|---|
| Today (control: 3.37 and 92 are known) | 1886 | 3.373 | 28 | 92.4 |
| Drafter, copy and last pass, small net | 1792 | **3.550** | 22 | **101.4** |
| The same without the drafter, linear | 3233 | 1.968 | 27 | 61.1 |
| Without the drafter, small net fitted again on its own passes | 3301 | 1.927 | 18 | **64.0** |

So +10% with the drafter. Without any drafter about 1.7 times llama.cpp's 38 tok/s, from the model's own last pass and the copy guesser alone. The goal is 190: 1.9 times more is missing.

- **What each source adds** (counted on the passes of today's chooser, cut trees, small net): drafter and copy 3.55, with the last pass at the same place 3.58, with t1 and t2 3.73, everything 3.75. The table "after this token the model named" is the useful part. Control: the last pass of another text gives 3.71 instead of 3.75 with the drafter, 2.12 instead of 2.49 without.
- **An honest chance does not help.** The scorers promise more than they get (3.83 against 3.55; 3.04 against 1.97). With a "none of these" answer the promise is right (3.36 against 3.48 with the drafter), but the speed on the same rows stays at 102 against 101 tok/s, and without the drafter 64.5 against 61.1.
- **Keeping the tables for the whole chat** instead of one answer: 3.549 against 3.550, without the drafter 1.99 against 1.97. Nothing.
- **Fitting again on the scorer's own live passes** (chats 1 to 6). With the drafter 3.48 tokens per pass and 102 tok/s against 101, *counted*, so no gain and no live run. Without it, run live, 1.93 tokens in 18 rows instead of 1.97 in 27: 64 tok/s against 61, and the promise is right (1.95).
- **A drafter that works beside the pass and is one pass old**, 0 ms of waiting *assumed*: today's score 54 tok/s, a scorer fitted for it 87. It loses to the fresh drafter.

**Best case without the drafter**, perfect choosing, up to 63 guesses, on the rows of the live run without it. Nobody can choose like this; it says what the names are worth:

| Names from | Tokens per pass | tok/s |
|---|---|---|
| Copy guesser | 1.68 | 60 |
| + last pass, same place | 3.28 | 116 |
| + named after this token | 5.40 | 188 |
| + named after these two tokens | 5.78 | 201 |
| + any row of the last pass | 11.57 | 389 |

So even without a drafter the names would do; the real chooser gets 1.9 to 2.0 of 5.78.

**Budget of the ways besides the drafter.** Tokens counted offline, prices of all rows but the first *projected*; live is about 5% lower with the drafter:

| tok/s if | Today's chooser | New chooser |
|---|---|---|
| as measured | 94 | 108 |
| guessing costs 0 ms | 110 | 126 |
| extra rows cost half | 99 | 113 |
| extra rows are free up to 256 | 122 | 150 |
| weights 1 bit smaller, lossless | 113 | 130 |
| 0 ms, half price and smaller weights together | 145 | 165 |

No line reaches 190. All three together with the new chooser come to 165 and would then need about 4.5 tokens per pass instead of 3.9.

What blocks now is the assumption that counts (who named it, where, how often) are enough to choose. They know nothing about what the text means. With the drafter this is not a new door: it reads the exact model's states already, and corrections fitted on its state gave nothing (E64). Without the drafter it is open: the exact model's own last state exists after every pass. E9 to E11 used it on the 0.6B to invent the next tokens (2.33 per pass on new prompts, 9 rows), not to choose among names the model has already given, and not on a 30B. The cheapest test: add that state as one more number per candidate, fitted on chats 1 to 6, and count tokens per pass on these texts. The bar is 64 tok/s; a way to 5x needs about 5.4 tokens per pass. Such a fit belongs to one model, as did the drafter of E11, so a win counts under rule 3 only if the engine can make the fit by itself while loading or chatting.

### Choosing by meaning, without a drafter (E67)

The same scorer without the drafter, on the same Glimmer texts, now also gets the exact model's last state. After a pass the final state of the newest exact row is known (6,656 numbers). A linear map, one per depth (1, 2, 3, 4, 6, 10), turns that state and the last two tokens of the path into a guess of the state further on; the output head then gives each candidate a score. The maps are solved in closed form (ridge) on 71,000 tokens of docs and 12,500 tokens of the model's own chats. Each fit text gets maps that never saw its own chat; the test chats are in no fit.

**Counted, not live.** The test program does not hand out states during a tree check, so every number below is a count on recorded live rows, with 1 ms of guessing *assumed*. The control passes: the scorer of E66 counted on its own rows gives its live number.

| Scorer without the drafter | Tokens per pass | tok/s |
|---|---|---|
| E66, no state (control: live 1.927 and 64.0) | 1.927 | 64.0 |
| With the state, linear | 2.001 | 66.9 |
| With the state, small net | **2.022** | **68.0** |
| Control: a state from another place in the text, linear | 1.921 | 64.0 |
| Control: the same, small net | 1.953 | 65.3 |

- **The state helps, a little.** +5% tokens per pass, of which about 3.5% comes from the state itself; the rest is the token part of the map and the new fit. The goal needs 5.4 tokens per pass.
- **It is not free.** The six maps hold 266 million weights: about 0.53 GB of GPU memory and 0.85 to 1 ms per pass, *projected* from the reading speed. That leaves about 66 of the 68 tok/s. Scoring itself is cheap: 1,660 candidates per pass, *measured*.
- **Why so little.** The map names the right token first in 15% of the cases one step ahead and in 10% from the second step on. From the sixth step the right state finds the missing tokens hardly better than the wrong one.
- **As a source of new names** it is better than as a judge: perfect choosing goes from 3.48 tokens per pass to 4.17 with its 16 best and 4.89 with its 64 best (up to 12 steps deep, on these rows; the wrong state gives 3.95 and 4.44). Below 5.4 even with perfect choosing.
- **What text the map learns from matters more than how much.** 12,500 tokens of the model's own chats are worth about as much as 71,000 tokens of docs (right token among the first 16, one step ahead: 38% and 36%; both together 48%).
- **More text does not lift it.** Maps with twice as much chat text (12,000 more tokens, from the five other test chats) and the same scorer weights give 2.030 instead of 2.022 tokens per pass, 68.3 tok/s; the linear scorer stays at 2.00. So an engine that collects states while chatting would not get further with this form.

What blocks now is the assumption that something small can judge what the text means. Counts cannot (E66), a linear look at the model's state cannot, and the trained drafter, which reads the same states, gets 3.4 to 3.6. The names are there (5.78), so what is missing is a judge that knows language about as well as the model.

### What every weight does to the final token (E68)

A meter on every weight, on Qwen3-0.6B and on Glimmer 30B (all 52 layers, 300 tokens in 3 chats). The impact of one weight is how much the lead of the winning token (its logit against all others together) moves if the weight is left out: `slope of the lead at the output × weight × input`. The question behind it: does every pass read weights it does not need?

Controls pass: rows run alone give the winner of the whole text every time, 10 bits per weight give 99.7% the same winner, and the text's own tokens get the chance they should.

**Impacts cancel.** Added up with their signs, all impacts come to 0.017% of the sum of their sizes on Glimmer (1.6% on the 0.6B, counted per neuron and head). Two things follow:

- **Leaving weights out fails**, because it breaks the cancelling. On the 0.6B, with 40% of the weight bytes kept, chosen with perfect knowledge of the impact for each token, the winner is the same in 38% of the cases; with 10% kept, in 11%.
- **Small random errors in all weights do little**, because they cancel too. So the honest use of an impact map is to give each weight as many bits as its impact asks for.

**Where the impact sits (Glimmer).** It is spread out: no small set carries it.

| Part | Share of the weights | Share of the impact |
|---|---|---|
| ffn_down | 27.5% | 33.3% |
| ffn_up | 27.5% | 31.4% |
| ffn_gate | 27.5% | 17.2% |
| attn_output | 5.6% | 10.4% |
| attn_q, attn_gate, attn_k, attn_v | 12.0% | 7.7% |
| Layers 0 to 12 | 25% | 6.6% |
| Layers 13 to 25 | 25% | 20.5% |
| Layers 26 to 38 | 25% | 38.5% |
| Layers 39 to 51 | 25% | 34.4% |

**How few bits are enough.** An ideal code (no real format reaches it), body only, output head exact, exact memory, one step ahead. "By impact" gives the bits by an impact map taken from three other chats. Share of tokens with the same winner:

| Bits per weight | 4 | 3 | 2 | 1.5 | 1 | 0.7 | 0.5 | 0.25 |
|---|---|---|---|---|---|---|---|---|
| Glimmer, the same bits everywhere | .920 | .893 | .803 | .747 | .563 | | | |
| Glimmer, by impact | | .943 | .877 | .827 | .757 | .637 | .443 | .057 |

The map saves about 0.5 to 1 bit per weight. At 1 bit 27% of the weights get none at all, mostly in the first 13 layers. On the 0.6B a map made for the very token being computed is no better than the fixed one, so there is nothing to gain from choosing weights per token.

**What it is worth.** Speeds are *projected*: 5.25 ms per bit for reading the body, 1.5 ms *assumed* for head and fixed work, the exact pass checks everything.

| Bits, by impact | Copy alone, tok/s | With the drafter in front (3.5 tokens per pass) |
|---|---|---|
| 3 | 46 | 98 |
| 2 | 52 | 91 |
| 1 | 57 | 80 |
| 0.5 | 46 | 52 |

The drafter alone is at about 92, with the chooser of E66 at 101. As a judge over the names of E65 the copy gets to 79 to 83 tok/s at best (3 bits, 64 to 96 rows); a judge that is always right and costs nothing would give 185 to 326. So the names are worth it and a judge made of the same weights is too dear: 3 bits still cost 17 ms.

**The part of the input that is already known.** The ideal code above treats every input as independent. But if a matrix has already been computed exactly for K directions, the part of a new input that lies in their span needs no weights: its output is a mix of stored outputs. Only the rest needs bits. The directions are either the K strongest of three other chats, or the last K exact rows of the same chat (a row that is among its own K leaves a rest of 0: control). All 52 layers, bits needed for the same error, and energy left in the rest:

| Known directions | Instead of 3 bits | Instead of 2 | Instead of 1 | Rest, attention inputs | Rest, attn_output | Rest, ffn_up and gate | Rest, ffn_down |
|---|---|---|---|---|---|---|---|
| 256 strongest, other chats | 2.85 | 1.86 | 0.89 | 40% | 29% | 65% | 76% |
| Last 16 rows | 2.63 | 1.65 | 0.71 | 39% | 25% | 52% | 61% |
| Last 64 rows | 2.52 | 1.55 | 0.64 | 31% | 19% | 43% | 53% |
| Last 256 rows | 2.47 | 1.51 | 0.60 | 25% | 14% | 38% | 50% |

The chat's own rows know far more than the strongest directions of other texts, but it is 0.4 to 0.5 bits where about 2.5 are needed. The stored rows have to be read too: *projected* 0.17 GB and 0.28 ms for 16, 2.64 GB and 4.4 ms for 256, so 16 to 64 is the best size. With them the *projected* speeds become at most 62 tok/s for the copy alone and 103 with the drafter.

**Verdict: closed as the way to 5x.** Even an ideal code, bits placed by impact and the known part left out stay at 62 of 190 tok/s without a drafter (a factor of 3.1) and 103 with it (1.8). The numbers are kind to the idea: no real format reaches the ideal code, the memory is exact, and only one step ahead is counted. Not covered: the 0.6B map per token was not repeated on Glimmer, and the texts are short (about 370 tokens each).

What blocks now is the assumption that the judge has to be made of the model's own weights. The names are there (E65) and 16 rows of the exact pass are nearly free, but every bit of these weights costs 5 ms and the answer is spread over most of them. A judge for 5x has to cost about 2 ms and still be right nearly as often as the model. What has not been tried is a judge that learns from the exact passes of the running chat, which give away the right answer for free.

### A judge that learns from the running chat (E69)

E68 left one kind of judge open: one that is not made of the model's weights and learns from the exact passes, which give away the right answers for free. The user allowed the test: offline, no engine code, Glimmer 30B.

**Budget.** Without a drafter 5x needs about 5.4 right tokens per pass (*projected*, judge at 2 ms). E66 had 1.93. A pass takes 27 ms (*measured*), in which 7 cores can do about 10 GFLOP (*projected*), enough for 2 to 3 learning steps of a judge with 5 million weights. The one unknown: how close to the model such a judge gets from so little text.

**The judge.** A net with 5.8 million weights. In: the last exact state of the model, the last four tokens, and how many places ahead the guess lies (1 to 8). Out: a direction; the score of a name is that direction times the name's row in the output head. It learns the model's 64 best scores at each place, not only the token that was drawn. Its start is trained on 43 documents and other chats of the same model in 40 s; rule 3 allows that only as an automatic step at load time. In the chat it takes 300 steps on the prompt and then 2 per pass. Its score is one more input of the chooser of E66, which is fitted on other chats.

**Result**, 18 chats, recorded live rows of E66, the model's right scores (see the correction below), small net as chooser. The time of the judge itself is *not* in the tok/s, so they are upper bounds:

| Judge | Tokens per pass | tok/s, *calculated* |
|---|---|---|
| None (E66) | 2.090 | 69.2 |
| Does not learn in the chat | 2.140 | 71.4 |
| Learns from the exact rows of the text | 2.163 | 71.9 |
| Learns from all rows, wrong branches too | **2.177** | **72.3** |
| Control: learns from another chat | 2.134 | 71.0 |
| Control: learns from the same chat, answers shuffled | 2.102 | 69.7 |

Learning in the chat is real but small: +0.036 tokens per pass over the judge that stands still (95% range 0.012 to 0.064 over the chats), better in 14 of 18 chats. It learns best where a chat repeats itself, and there copying already finds the same tokens: on four chats the learned judge names the model's best token about as often as a plain copy does (.11 to .51 against .08 to .57).

**With the drafter** the judge adds next to nothing. No judge: 3.566 tokens per pass, 103.8 tok/s. Standing still: 3.542, 103.3. Learning from all rows: 3.586, 104.3 (against standing still +0.041, 95% range 0.003 to 0.107, better in 11 of 18 chats).

**Cost**, *measured* on 7 threads: one learning step with 128 places takes 22 ms, scoring 63 rows 1.3 ms. So only one step fits into a pass, not the two used here.

**More text does not close the gap.** The judge that stands still, with its start trained on a part of the text:

| Text for the start | Tokens per pass | Loss of the chooser |
|---|---|---|
| A quarter (about 20,000 tokens) | 2.124 | 1.824 |
| Half | 2.146 | 1.809 |
| All (about 80,000) | 2.140 | 1.792 |

Four times the text brings 0.02 tokens per pass; 3.2 are missing.

**What 5x asks of a judge** (*calculated*, every step taken as equally hard). 2.18 tokens per pass means that a step is right with a chance of 54%; 5.4 needs 81%. Perfect choosing among the same names gives 5.78, or 83%, so the judge would have to be right in 98% of the steps in which the name is there. With names from any row (11.57, or 91%) it would be 89%. That is the quality of a 3-bit copy of the model (E68: 89 to 94%), not of a small net.

**Verdict: closed as the way to 5x.** 72 tok/s at most without a drafter, goal 190, a factor of 2.6. Not covered: long chats (these have about 200 passes each), a much larger judge, and a live run in which the judge picks the rows itself; the rows here were picked by the older chooser.

**A correction to E64 to E67.** The research scripts of these experiments used Glimmer's scores as the output head gives them. The model multiplies them by 0.196 and caps them softly at 20 before it draws (`logit_scale`, `final_logit_softcapping`), so the chances the scripts worked with were wrong. The engine does this correctly, and the order of the names is not touched, so the best cases with perfect choosing stand. The check that shows it: drawing again from the recorded scores with the recorded noise gives the token of the text in 97 to 98% of the places with scale and cap, in 77 to 82% without. Counted again on the same recorded rows (the wrong scores give the old numbers, control):

| Chooser, small net | Tokens per pass, wrong scores | Right scores | tok/s, right scores |
|---|---|---|---|
| Without the drafter (E66) | 1.928 | 2.090 | 69.2 |
| Without the drafter, with the last state (E67) | 2.022 | 2.149 | 71.7 |
| The same with a state from another place (control) | 1.953 | 2.121 | 70.4 |
| With the drafter (E66) | 3.473 | 3.566 | 103.8 |

With the right scores the last state adds only 1.3% over the control. The verdicts of E64 to E67 do not change.

### The chooser in the engine (E70)

E66 chose better on Glimmer with weights fitted by hand on Glimmer. Rule 3 forbids that for the engine, so the question was: can every model find its own weights, how fast, and does it help on all of them?

**What is learned.** Six sources speak about each candidate: the drafter, the memory of earlier text, and four kinds of rows of the exact model (the row of the last pass at the same place after the same token, the last row after the same two tokens, after the same token, and the best any row of the last pass gave the token there). 23 inputs per candidate, linear, softmax over the candidates and "none of them", solved by Newton's method. The right token of every step comes free with every pass.

**How much text it needs** (Glimmer, recorded rows, *counted* offline, tok/s *calculated*):

| Text to learn from | With the drafter | Without |
|---|---|---|
| None (the rule before) | 90.3 | 48.0 |
| 1 chat, about 400 steps | 97.3 | 64.0 |
| 3 chats, about 1,190 steps | 99.6 | 65.0 |
| 10 chats, about 3,550 steps | 100.5 | 66.3 |

Lists of 8, 16, 32 or 64 tokens per row give the same within 0.3 tok/s, so the GPU hands over 16. That costs 0.06 ms per pass on the 0.6B (1.45 to 1.51 ms for one row), *measured* old, new, old, new.

**Live**, `magic bench <model> free`, the usual sampling of each model, the middle of several rounds of one start, the chooser fitted only on the built-in questions, tok/s *measured*:

| Model | Drafter | Before | After | |
|---|---|---|---|---|
| Glimmer 30B, drafter file taken away | none | 38.5 | **56.3** | +46% |
| Qwen3-0.6B | none | 806 | **940** | +17% |
| Glimmer 30B | DFlash 2 | 78.5 | 81.7 | +4% |
| RVN Q4_K_M | layer in the file | 87.0 | 90.4 | +4% |
| Qwen4-35B-A3B | layer in the file | 208.7 | 211.2 | +1%, noise |
| Qwen3.8-27B | layer in the file | 76.5 | 77.4 | +1%, noise |

Other text, all four sets of the bench (long context is one prompt only):

| Set | Glimmer, before | After | Qwen3-0.6B, before | After |
|---|---|---|---|---|
| Thinking | 124.6 | 128.1 | 912.8 | 1059.1 |
| Long context | 118.8 | 146.1 | 535.0 | 636.0 |
| Code edit | 273.0 | 276.7 | 1897.8 | 2514.8 |

Plain passes of the 0.6B got slower, 691.8 to 662 tok/s, because every pass now hands over the lists. The same text with and without guessing in 48 of 48 comparisons on both models; `magic check glimmer` 98.9%, as before. Not tested: a model larger than the GPU.

**The live gain with a drafter is smaller than the count said** (+4% instead of +8 to 11%): other texts, and the six questions are little to learn from. With 1,600 steps Glimmer reached 83.8, but that practice takes 30 s. In use the chooser goes on learning from real answers.

**Three things that went wrong on the way**
- The first live number was 84.7 to 86.1 on Glimmer. The chooser had learned from the bench's own questions, which come several times. Now each run of the bench starts from the same weights, and the bench neither reads nor writes the kept ones.
- With questions that never copy anything, code edits on Glimmer fell from 273 to 253 tok/s, because the chooser had not seen that a copy can be trusted far. One of the six questions is now a small code edit.
- Glimmer without a drafter gave exactly the old speed at first. At 36 tok/s the practice ended after 215 steps, and 400 were asked for. 150 are enough.

**Verdict: works.** It gives most where it is needed most: models without a drafter. It is not the way to 5x by itself: Glimmer is at 43% of the goal.

### Prompts in wide passes (E71)

Reading a prompt needs no guesses and one answer, so nothing speaks against more rows per pass. llama.cpp takes 512, we took 64. E53 had measured at most 1.15x for wider matrices on the 27B models and left it there. That was the old kernel with more rows, not a kernel made for many rows.

**What changed.**
- A pass that only reads has up to 512 rows. Matrices, norms and gates take them together; attention, delta nets, n-grams and the index go through them in blocks of 64, each block with the ones before it as text.
- `matmul_wide.comp`: one subgroup takes all columns, 64 or 128 rows of x and 16 or 32 weight rows at once, and the address of a block of weights is worked out once instead of at every load.
- Experts: a pass of 64 rows calculates all rows for every expert that any row needs. With 512 rows nearly every expert is needed, so that would be 8 times the work for 8 times the rows, and more. Now the rows are gathered per expert in batches of 16.

**Speed**, *measured* 2026-12-26, llama-bench `-ub 512 -b 2048 -fa on` at 8,192 tokens against the first 8,000 tokens of a real text with `magic bench <model> long`, context 153,600:

| Model | llama.cpp | Before | After | After / llama.cpp |
|---|---|---|---|---|
| Qwen3.8-27B Q6_K | 910 | 1,092 | **1,388** | 1.53 |
| RVN 27B Q4_K_M | 1,210 | about 1,160 | **1,453** | 1.20 |
| Glimmer 30B | 1,276 | about 1,140 | **1,436** | 1.13 |
| Qwen4-35B-A3B, 245 of 256 experts on the GPU | **3,723** | 1,646 | 3,574 | 0.96 |
| Qwen4-35B-A3B, all experts, 9,510 tokens in one go, with the two repairs below | 3,723 | | **4,025** | 1.08 |
| The same with 244 of 256 experts on the GPU, context 153,600 | 3,723 | | **3,775** | 1.01 |
| Qwen3-0.6B | **25,298** (at 4,096) | 11,526 | 14,813 | about 0.5 |

"About": taken from another run, over 9,000 tokens. llama.cpp held all experts of Qwen4 on the GPU.

**The time that no profile shows** (Qwen4, context 16,384). The steps of a pass of 512 rows add up to 121 ms, the reading took 141 per 512 tokens. The guess was that the layer which guesses takes the difference. Stopwatches around the parts of the loop on the CPU said otherwise:

| Part | Before | After |
|---|---|---|
| Rows of the n-gram table, looked up before the first pass while the GPU waits (later passes have them looked up ahead) | 46 ms, once per reading | 19 |
| The layer that guesses is shown the last pass | 3.3 to 5.0 ms per pass, 8 times 64 rows | 2.7 to 2.9, once 512 rows |
| Embeddings and n-grams copied to the GPU | 1.3 ms per pass | 1.3 |

- *Reads that took turns.* 512 tokens need thousands of rows of the table, each a read of its own. All threads read through one file handle, and Windows lets such reads wait for each other, also when everything is in memory. Now every thread has the file open for itself. A pass of 64 rows, which looks its rows up itself, went from 36 to 32.4 ms with it.
- *The comparison was unfair to us.* `bench long` reads 8,000 tokens in three parts, each with a first pass that waits and a last one of 64 rows; llama-bench reads them at once. It now prints the speed in one go too. In parts, the first 8,000 tokens went from 3,663 to 3,850 tok/s.

**The same bits.** `a_prompt_read_without_answers_leaves_the_same` reads one text both ways and compares answers, drafts, states and snapshots: equal on all five models. With one line broken on purpose (every block takes the `Pass` of the first; the second batch of an expert gets another expert) the tests go red.

**Where a pass of 512 rows goes now** (*measured* after 8,400 to 9,500 tokens):
- Glimmer: matrices 244 ms, attention 120, the rest 37. 512 rows times 27.9 billion weights at the 66 T mult/s of the f16 cores are 216 ms, so the matrices are near their floor. Attention costs the same per row as with 64 rows, because it still goes block by block: that is the next thing to look at.
- 0.6B: attention 40 ms, matrices 11. Here the attention is nearly all.
- Qwen4: experts 33 ms, delta nets with their matrices 30, streams 19, attention 12, of about 121.

**One thing that went wrong on the way.** The test on Qwen4 found no snapshots, then the model did not load at all ("out of GPU memory") with 20 GB of RAM free. An idle `llama-server` had reserved 27.8 GB, and Windows had 29 GB left to promise, less than the model needs in GPU and system memory together. After it was unloaded, the same program passed. `mem::ram` asks only for free memory, not for what may still be promised.

---

## 8. Running it again

Use Git Bash, from the repository root. The code was moved to `archive/` on 2026-12-23 and builds there on its own:

```bash
CARGO_TARGET_DIR=target/research cargo build --release --bin research \
  --manifest-path archive/cpu-storage-engine/Cargo.toml
```

Drafter benchmark, about 1 minute:

```bash
E10_RIDGE=target/research-cache/e18_mlp_06b.bin E8_NEW=128 E10_ONLY=1 \
  target/research/release/research.exe e8 C:/Users/user/models/Qwen3-0.6B-Q8_0.gguf \
  target/research-cache/e7_06b_corpus.txt 0,9
```

SSD and RAM speed, then the RAM-against-SSD comparison:

```bash
target/research/release/research.exe e31 hw C:/Users/user/models/Qwen3.8-27B-Q6_K.gguf
bash target/research/e31/run.sh
```

Retraining the best drafter. Put together from the logs and notes, not rerun as one command:

```bash
E11_EXTRA=target/research-cache/e18_distill.txt E11_EPOCHS=4 E11_HID=1536 \
E11_LR_MLP=1e-4 E11_KEEP_LAST=1 E11_INIT=target/research-cache/e11_map_06b.bin \
E11_SAVE=target/research-cache/new_drafter.bin \
  target/research/release/research.exe e11 C:/Users/user/models/Qwen3-0.6B-Q8_0.gguf
```

| Experiment | Code | Logs and data |
|---|---|---|
| A1, A2 | Not kept: code for the first CPU engine, deleted on 2026-12-24 | Only the numbers in section 4 |
| E1–E24, M1, E31 | `archive/cpu-storage-engine/src/bin/research/` | `target/research/*.log`, `target/research/e31/` |
| E25 | `target/research/scoreboard/scoreboard.py` | `target/research/scoreboard/all.jsonl` |
| E26–E30 | `target/research/e26_agentic/src/` | `target/research/e26_agentic/` |
| E32 | `target/research/e26_agentic/src/bin/tier.rs` | `target/research/e32/` |
| E33 | `target/research/e33/rd.py`, `eig.py`, `gain.py` | `target/research/e33/*.log` |
| E34 | `target/research/e34/coarse.patch` (against `src/bin/magic`) | `target/research/e34/*.txt` |
| E36 | `target/research/e36/fair.py` (texts from `mk.py`) | `target/research/e36/f*.log` |
| E37 | `src/bin/magic/guess/price.rs`; the other rules were not kept | `target/framework-logs/g_*.log`, `r06_*.log` |
| E38, E39 | `target/research/e38/route.py`, `route2.py`, `route3.py` | Recording: `target/research-cache/e22_route_q4_*.bin` |
| E40 | `target/research/e38/head.py` | `target/research-cache/q4_head.f16`, `e23_q4_geval64.bin` |
| E41 | `target/research/e38/kv.py` | Texts: `target/research/e36/texts2.json` |
| E42, E43 | `target/research/e42/neuron.py n`, `depth.py d 2` and `d 3` | `neuron.log`, `depth2.log`, `depth3.log` there |
| E44 | `target/research/e42/route4.py`, `ladder.py` (the projected table), `ahead.py` (earlier layers) | The recording of E38; `.log` files there |
| E45 | `target/research/e42/holes.py`, `hint.py` (about 3 minutes each) | `target/hybrid/qwen4_plain.json` |
| E46 | `target/research/e42/whole.py` | `whole.log` there |
| E47 | `target/research/e47/stack.py <step>` (about 7 minutes with three at once), `law.py` (the equation) | Logs there; needs `target/research/e33/fwd.pt` |
| E48 | `target/research/e48/behind.py 3` and `2` (3 minutes), `bigmoe.py`, `together.py` (projected tables) | Logs there |
| E49 | `target/research/e49/peak.rs` and `walls.rs` (`rustc -O -C target-cpu=native`; `walls` needs an idle PC, `walls*.log` were taken while a game ran), `any.py` (projected tables), `bytes.py` | `peak.log`, `any.log` there |
| E50 | The engine; `target/research/e50/standin.py`, then `standin_ref.py <gguf> <json>` and `magic check`; `q27_ref.py 0` and `3` | Logs there |
| E51 | The engine; `target/research/e51/longchat.py`, `regress.sh`, `probes.sh`, `big3.sh` | Logs there; the text is `long.txt` |
| E52 | `target/research/e52/`: `engine/` (copy with hooks), `depth.py`, `first2.py`, `att.py`, `head.py` | `states.bin`, `top*.log` and the other logs there |
| E63 | `target/research/e63/depth.patch` (against `src/bin/magic/model/dense.rs`), `fit.py`, `score.py`, `ladder.py`, `sib/` | `target/research/e63/*.out`, `sib/*.json` |
| E64 | `target/research/e64/`: `engine/` (copy with `magic record` and `magic replay`), `base.py`, `few.py`, `fit.py`, `learn2.py` | `rec/raw.bin` (6.6 GB, the drafter's 64 offers and states), `rec/*.log`, `rec/r1` to `r7` |
| E65 | `target/research/e64/`: `joint.py`, `engine/src/bin/magic/e65.rs` (`magic joint`), `pools.py`, `names.py` | `live2.txt`, `live3.txt`, `rec/joint.off`, `rec/pools-63live-d64-copy.bin` |
| E66 | `target/research/e64/`: `choose.py`, `fitc.py`, `live.py` with `engine/src/bin/magic/e66.rs` (`magic pipe`), `honest.py`, `keep.py`, `refit.py`, `refit_count.py`, `stale.py`, `ceil.py`, `budget.py` | `rec/live1.log`, `rec/live2.log`, `rec/own-*.pkl`, `rec/w-*.pkl` |
| E67 | `target/research/e64/`: `maps.py`, `mapx.py`, `mean.py`, `ctl.py`, `more.py`, `newnames.py`, `curve.py`, `cost.py` | `mean.log`, `names.log` (state from another place), `names2.log`, `curve1.log`, `curve3.log`, `mapx.log`, `more.log` |
| E68 | `target/research/e68/`: `impact.py`, `units.py`, `bits.py` (0.6B), `gl.py`, `glimmer.py`, `where.py`, `span.py`, `budget.py`, `judge.py` | `units.log`, `bits*.log`, `glimmer.log`, `where.log`, `span.log`, `g/*.pt` |
| E69 | `target/research/e69/`: `judge.py` (net), `prior.py`, `prior_n.py` (its start), `fixed.py` (right scores), `online.py`, `full.py` (counts), `ridge.py`, `cost.py` | `p/full-*.txt`, `p/log-*.txt`, `p/prior*.pt` |
| E70 | `src/bin/magic/guess/choose.rs`, `Session::practise`; the counts: `target/research/e69/plain2.py` | `target/research/e69/p/plain-*.txt`, `few-*.txt`, `e70-live/` |
| E71 | `Pass::chain`, `Model::widest`, `matmul_wide.comp`, `crowd.comp`, `crowd_rows.comp` | `magic bench <model> long <file>`; no logs kept |

---

## 9. Before touching anything

- **`cargo clean` would delete the trained drafters, all logs, and the code for E25–E30, E32 and E33.** Git ignores everything under `target/`.
- **Editing `README.md`, `arch.md`, `src/ops/softmax.rs` or `src/ops/rope.rs` in `archive/cpu-storage-engine/` changes the test text** for E1–E6, E21 and M1, so their numbers would shift slightly.

Disk use is about 40 GB. On 2026-12-27 old builds, logs, model copies and traces (64 GB) were deleted.

What is there:

| Data | Size | If deleted |
|---|---|---|
| `target/research-cache/e11_map_06b.bin`, `e18_lin_06b.bin`, `e18_mlp_06b.bin` | 57 MB | **Keep.** Needs retraining |
| `target/research/` logs, scripts and code, without the recordings | under 1 GB | **Keep.** Cannot be regenerated as they are |
| `target/research-cache/` other files | about 4 GB | E38–E40 read `e22_route_q4_*`, `e23_q4_geval64.bin` and `q4_head.f16` |
| `target/research/e64/rec/` recordings of Glimmer | about 28 GB | `magic record` in the copy of the engine there makes them again. E64 to E67 and E69 read them |
| `target/research/e52/`, `e68/`, `e69/` recordings | about 8 GB | The scripts there make them again |
| `target/research/e57/` DFlash 2 files | 1.4 GB | A download; the engine does not use them |

What was deleted, and how to make it again:

| Data | Size | From |
|---|---|---|
| E32: Q3_K_M, Q2_K and IQ2_XXS copies of the 27B | 33 GB | `llama-quantize` with `target/research/e32/imat27.gguf`; the settings are in `quant_*.log` and `pquant_*.log` there. About 5.5 minutes each |
| E33: four copies of the 0.6B | 1.3 GB | The same with `target/research/e33/im.gguf`. Under a minute each |
| `e18_distill.trace.bin`, `e19_distill_s1`, `_s2` | 16 GB | E11 writes them again from the `.txt` of the same name (`E11_EXTRA`) |
| `e23_q4_ta00` to `ta07` | 15 GB | `research e23` with the texts in `target/research/e23_inputs/`; the command is in the README there |

---

## 10. Mistakes worth remembering

- **Compare body bits only.** The 0.6B output head is 26% of the model and llama.cpp stores it generously, so whole-model bits made our coding look far better than it was.
- **Always print a plain-copy baseline.** Long greedy text from a 0.6B model loops, and copying alone reached 0.65 agreement there.
- **Check what the test text is.** DFlash looked like E 12.8 because the model was restating the prompt. On new thinking text it was 2.98.
- **Start measuring well into the answer.** Glimmer repeats the prompt first: E32b showed 2.6–3.0 from token 0, but 1.25–1.61 from token 400.
- **More knowledge can never make a perfect rule worse.** In E44 the share missed rose with the look-ahead; the rule for throwing out was wrong, and the control (all known = the best possible of E38) proved the repair.
- **Gains measured one at a time do not add up.** Three tricks worth about one bit each were worth about one bit together (E47). Test the stack before using a sum in a budget.
- **Never pick a reference using the true answer.** That mistake briefly made E30 look like 0.74 agreement at 1% of the weights.
- **GPU text is fine for training, not as the exact reference.** On Qwen4 the GPU and CPU agreed on only 97% of tokens.
- **Do not choose the examples that fit the conclusion.** E48 called 50 tok/s on the CPU far away after trying only mixtures with many active bytes; the class with few was missing (E49).
- **A yardstick that always answers the same proves nothing.** Count the different answers before you count the equal ones (E50).
- **The time of one step in a profile can belong to its neighbour.** On the 27B "norm" showed 8.0 of 39.7 ms. Made faster it showed 0.1 ms, a matmul 6 ms more, and the pass 39.3. Only the whole pass counts (E50).
- **A stand-in file proves only what its author thought of.** The real 125B failed twice at loading: a missing list and two packed matrices (E51). Read the header of the real file first; it is the first few MB of the download.
- **Count a chooser on the passes it makes itself.** On rows recorded with better trees the chooser without the drafter looked like 2.50 tokens per pass; run live it got 1.97 (E66).
- **`Tape::mark` is a barrier too, not only a time stamp.** Taken out as "only for the profile", it left a pass that ran without an error and wrote nonsense. The control, 0.0 instead of about 1, showed it (E63).
- **Time on an idle machine.** A game running in the background doubled the pass time in E17.
