---
name: magic-model
description: Add support for a new model architecture, weight type or vision file (Q6_K, F16, qwen35, llama, MoE, mmproj, a new drafter) to magic-engine. Use when `magic models` says "not yet".
---

# Adding a model

Works today: `qwen3` and `muse-glimmer` (`model/dense.rs`), and `qwen4exp` with its plain relative `qwen35` (`model/qwen4/`). Weight types on the matrix cores: Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL.

1. **Read the file first:** metadata and tensor list (`scan_gguf` in `src/loader/gguf.rs`). List what differs from `qwen3`: norms, gates, windows, rotation type, layers without rotation, tokenizer, tensor types.
2. **Read the reference code** for that architecture in the llama.cpp version that supports it. A local checkout may be too old. Do not fill gaps from memory.
3. **Keep it generic:** branch on metadata and on which tensors exist, not on model names. If the layers fit `dense.rs`, extend it. If not: a new file in `model/` with a `FAMILY` and an `impl Model`, and one line in `FAMILIES`. Write the layers with `Tape`, `Slots`, `Pass` and `Answers` of `gpu/`; never copy them. Nothing above `model/` changes.
4. **New weight type:** keep it packed on the GPU. Unpacking Q4 to int8 doubles the bytes read and halves the speed. Interleave 64 rows as `interleave` in `weights.rs` does. How the work is shared out needs nothing new: `waves` in `gpu/mat.rs` serves every type. First the test against plain arithmetic in `gpu/tests.rs`, then the unpacking.
5. **Speculative rows must be undoable.** Attention does this with KV slots; state-space layers need their own saved state per row.
6. **Pass every gate**, then allow it in `supports` of its engine, not earlier. Until then `magic models` must keep saying what is missing.
   - `magic check` at 97% or better on three prompts, prompt tokens equal. Below that see "The yardstick against itself"
   - `magic bench` with identical text n/n
   - Dense models above 10 GB: 16 rows within 1.1x of one row and 32 rows within 1.25x (Glimmer: 1.04x and 1.20x)
   - Loads with the default context inside the limit of `mem::check_vram`
7. **Chat template:** read `tokenizer.chat_template` in the file and add it to `Style` in `chat.rs`, tools and tool answers included. Compare the prompt token count with llama.cpp for a chat with tools. `magic check` cannot see a wrong template, because it uses the yardstick's prompts.
8. **Long context:** compare at several lengths up to the default context, not only on short prompts. Some models change their rule on the way (Qwen4 above 2048 tokens). `target/hybrid/qwen4_long.py` makes the texts, `magic check` reads them.
9. **Pictures:** a vision file is a `Rule` in `vision/lens.rs`, plus a step in `vision/steps.rs` only for what no earlier file needed. The text model says `sees` in its `FAMILY` and places the vectors. Compare the vectors with exact arithmetic (`target/hybrid/vision_exact.py`) before the answers.
10. Update "Works today" in `QUICKSTART.md` with the measured speed.

# When `magic check` is low

| Result | Look at |
|---|---|
| Prompt tokens DIFFERENT | Tokenizer or chat template. Fix this before anything else |
| Under 20% | Something basic. Glimmer had 6.2% with the wrong rotation type |
| 50 to 95% | A detail in some layers. Glimmer had 76.1% because its full-attention layers use no rotation |
| 97% and up | Rounding between engines |
| 95 to 97% | Not settled. Measure the yardstick against itself first |

# The yardstick against itself

Some models are so sensitive that llama.cpp does not repeat its own text when it reads it in batches (Qwen4: about 4.5%). Then 97% cannot be reached, and only this decides: compare three writers at the same places, llama.cpp token by token, llama.cpp in batches, and us. We pass if we are not further from either than they are from each other. Measure it for every model; never assume it. Tool for Qwen4: `target/hybrid/yardstick_self.py <output of magic check> <out.json> 6`.

# The judge: exact arithmetic

Two engines that differ do not say who is right. A slow reference in plain f32/f64 does: `target/hybrid/qwen4_exact.py` calculates Qwen4 on the CPU, `qwen4_judge.py` compares. A case may have pictures: `views` holds place, rows, columns and a file of vectors for each. At 1600 places the exact result agrees with us 97.3%, with llama.cpp 95.9%, and with itself after rounding only the matrix inputs to f16 97.4%. So the 95.0% between us and llama.cpp is rounding on both sides, and we are the closer one. The reference was written from the same reading of the model as our engine, so a shared misreading would not show there; the agreement with llama.cpp covers that side.

# Anti-patterns

- **Silent conversion.** `Kind::of` lists only types that are read exactly. Never add a lossy type there to make a file load. For drafters there is `guesser_matrix()`.
- **Trusting the file.** Block sizes, layer numbers and counts are checked before use, with a clear error.
- **A flag for one model.** If only one model needs the branch, find the metadata key behind it.
- **"It answers sensibly."** Fluent text is no proof. Only the gates count.
