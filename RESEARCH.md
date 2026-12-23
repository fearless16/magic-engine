# CPU / SSD research log (E1–E37)

**Status: paused on 2026-12-23.** This file records what was tried, what was measured, what is still open, and how to pick it up again.

**Goal:** run any GGUF model on the CPU, streaming from SSD where needed, with no GPU at inference. Target: 50 tok/s raw on a 27–30B dense model, output identical to plain greedy decoding, no per-model training.

**Test machine:** Ryzen 7 9700X (8C/16T), 64 GB DDR5-6000, WD SN7100 NVMe. A Radeon AI PRO R9700 was used only offline, to generate data and take measurements.

Every number below was measured unless it is marked *projected*.

---

## 1. Where it stands

| Result | Number | Limits |
|---|---|---|
| Qwen3-0.6B, our engine + trained drafter | **204.7 tok/s** on familiar prompts, **173.5** on new ones. No drafter: 91.0 / 90.3. Output identical 12/12. | The drafter is trained for this one model |
| Same, against llama.cpp (88.8 tok/s) | about 2.3x / 1.95x | llama.cpp was measured separately, earlier |
| Qwen3.8-27B in llama.cpp, no tricks | 2.7 tok/s | Already at 91–94% of the memory-speed limit |
| Qwen3.8-27B, copying text from the prompt (llama.cpp n-gram drafting) | 11.1 tok/s quoting a document, 7.4 editing code, **2.7 in free chat** | No training needed, but no help when nothing can be copied |
| 23 GB model from SSD, matrix work only | 3.14 s per pass, for 1 to 256 rows, with 0.3 GB of RAM | One chat is therefore 0.3 tok/s |
| 27B exact model on SSD + small copy in RAM | 1.1–1.9 tok/s | *Projected*, no engine exists yet |

**Not reached:** 50 tok/s for a single free chat on a 27B model.

**None of this is in the main engine.** It all lives in `archive/cpu-storage-engine/src/bin/research/` and `target/research/`.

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
| E34 | Copy made of the top bits of 4-bit weights, on our GPU engine (Glimmer 30B Q4_K) | Same next token as the exact model: top 3 bits 75.4% (79.9% when refitted freely, the best case), top 2 bits 36.6% (54.6% refitted). Control with all 4 bits 98.8%. Drafter on the copy's state: 3.18 and 2.17 tokens per pass, against 3.52 on the exact one | Closed for 4-bit files. Open for Q6_K |
| E35 | Guessing with the known draw: at temperature > 0 the noise that the exact model adds to each token is fixed by seed and position, so the drafter's candidates get the same noise | Glimmer 30B at T=1, top 20, 0.95, 4 prompts x 6 seeds: better on 6 of 6 seeds, 2.77 to 2.87 tokens per pass, 71.7 to 73.9 tok/s (+3%). Qwen4 with its MTP layer: about +4 to 6%. Nothing at temperature 0. Same text | **Works**, in the engine (`Lattice::new` and `chances` in `src/bin/magic/guess/`) |
| E36 | Repair the low-bit copy: (a) with the 16-256 strongest directions of its error, found on other chats, (b) by reusing `Wlo x`, which the exact check computes anyway, for new inputs that are mixes of old ones | 0.6B, 1152 tokens of new text, extra bytes counted as 8-bit. Wrong tokens: 2 bits 57.6%, 3 bits 28.5%, 4 bits 16.2%, 5 bits 8.6%, so **each bit cuts them by 1.8 to 2.0**. (a) rank 16 for 0.16 bits: 57.6 to 36.5% and 28.5 to 17.1%, as good as almost one more bit. Rank 64 and 256 add little. (b) no better than (a) at equal size (67.8 against 69.4% right at 2.63 bits, 85.1 against 83.9% at 3.63). *Projected* for a 60 GB dense model with 24 GB of it on the GPU, if it behaves like the 0.6B: 3.4x with the plain copy, 5.1x with (a) | (b) closed. (a) open for models larger than the GPU, but **not new**: BitNest (arXiv 2610.02800) splits the bits, EoRA (arXiv 2410.21271) does the repair |
| E37 | How many guesses to check. `old`: most tokens per ms, but by hand (1.35x the time, chance 0.02) without a drafter. `ratio`: most tokens per ms everywhere. `rate`: against the speed of the whole answer. `cal`: `ratio` with the guessers' chances corrected while running, because they are too sure of themselves (Qwen4 expects 2.57 tokens per pass and gets 2.20) | Replay (`magic guess`, modelled tok/s), old / ratio / rate / cal / rate and cal: Qwen4 181.8 / 181.7 / 178.0 / 184.7 / 184.0, Glimmer 97.0 / 97.1 / 97.7 / 98.7 / 99.2. Real `magic bench` on the 0.6B, three alternating rounds: ratio the same as old within 1.3%, cal 1 to 5% slower on greedy code edits, 3% on average | `ratio` is **in the engine**: same speed, no number chosen by hand. `rate` and `cal` closed in this form: at most 2% on replays, and the correction hurts copying |
| E32b | Guess several future positions at once | E 1.49 at 25 rows, 1.61 at 98 rows | Closed |

### Streaming

| # | Idea | Result | Status |
|---|---|---|---|
| E31 | Stream all weights from SSD | 0.6B output identical to RAM. One chat 11.4 against 89.8 tok/s; 256 chats together 1935 against 2249 | **Works** |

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

1. **Connect the greedy planner to the GGUF path** and measure it on 0.6B at several RAM budgets. It needs no training and loses no quality. Fix the main build first (section 9).
2. **Build a two-tier engine (E32)** in which the copy is made of the top bits of the exact weights, so the SSD only sends the rest. llama.cpp showed no gain because its 6–12 row checks take 576–671 ms, against about 390 ms for one row.
3. **Find the free guesser for the copy.** This decides whether 50 tok/s is reachable. It has to be right about 15 tokens in a row without per-model training.
4. **Shrink the output head to 0.5–1.6 bits** (E33). It would save about 0.8 GB of a 10.9 GB 27B copy. Tested on 0.6B only.
5. **Add copy drafting to our own engine.** It is free and gave 2.7–4x on Qwen3.8-27B in llama.cpp when the answer repeats the prompt.

Not measured yet:

- how deep into a 27–30B model the final token is already settled
- skipping rows instead of columns
- E21 with 3–7 top bits
- decoding speed of an entropy code (only estimated)
- the E1–E6 ideas on a 27–30B model; they were closed on 0.6B only

Our engine cannot yet run the Qwen3.8-27B architecture, a hybrid of attention and state-space layers. Muse Glimmer 30B is the easier dense 30B target because it has no state-space layers.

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
| E1–E24, M1, E31 | `archive/cpu-storage-engine/src/bin/research/` | `target/research/*.log`, `target/research/e31/` |
| E25 | `target/research/scoreboard/scoreboard.py` | `target/research/scoreboard/all.jsonl` |
| E26–E30 | `target/research/e26_agentic/src/` | `target/research/e26_agentic/` |
| E32 | `target/research/e26_agentic/src/bin/tier.rs` | `target/research/e32/` |
| E37 | `src/bin/magic/guess/price.rs`; the other rules were not kept | `target/framework-logs/g_*.log`, `r06_*.log` |
| E36 | `target/research/e36/fair.py` (texts from `mk.py`) | `target/research/e36/f*.log` |
| E34 | `target/research/e34/coarse.patch` (against `src/bin/magic`) | `target/research/e34/*.txt` |
| E33 | `target/research/e33/rd.py`, `eig.py`, `gain.py` | `target/research/e33/*.log` |
| A1, A2 | Not kept: code for the first CPU engine, deleted on 2026-12-24 | Only the numbers in section 4 |

---

## 9. Before touching anything

- **`cargo clean` would delete the trained drafters, all logs, and the code for E25–E30, E32 and E33.** Git ignores everything under `target/`.
- **Editing `README.md`, `arch.md`, `src/ops/softmax.rs` or `src/ops/rope.rs` in `archive/cpu-storage-engine/` changes the test text** for E1–E6, E21 and M1, so their numbers would shift slightly.

Disk use is about 71 GB:

| Data | Size | If deleted |
|---|---|---|
| `target/research-cache/e11_map_06b.bin`, `e18_lin_06b.bin`, `e18_mlp_06b.bin` | 57 MB | **Keep.** Needs retraining |
| `target/research/` logs, scripts and code, without the model copies | under 0.2 GB | **Keep.** Cannot be regenerated as they are |
| `target/research-cache/` traces (`e18_*`, `e19_*`, `e23_*`) | about 33 GB | Can be regenerated, in minutes to hours |
| `target/research/e32/` 27B copies | about 33 GB | About 5.5 minutes each to rebuild |
| `target/research/e33/` 0.6B copies | about 1.3 GB | Under a minute each to rebuild |

---

## 10. Mistakes worth remembering

- **Compare body bits only.** The 0.6B output head is 26% of the model and llama.cpp stores it generously, so whole-model bits made our coding look far better than it was.
- **Always print a plain-copy baseline.** Long greedy text from a 0.6B model loops, and copying alone reached 0.65 agreement there.
- **Check what the test text is.** DFlash looked like E 12.8 because the model was restating the prompt. On new thinking text it was 2.98.
- **Start measuring well into the answer.** Glimmer repeats the prompt first: E32b showed 2.6–3.0 from token 0, but 1.25–1.61 from token 400.
- **Never pick a reference using the true answer.** That mistake briefly made E30 look like 0.74 agreement at 1% of the weights.
- **GPU text is fine for training, not as the exact reference.** On Qwen4 the GPU and CPU agreed on only 97% of tokens.
- **Time on an idle machine.** A game running in the background doubled the pass time in E17.
