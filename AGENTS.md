# magic-engine rules

## The goal

**5x the tokens per second of 2026-12-23, for one chat, on this machine, with CPU and GPU working together, in Rust, for any GGUF model as it is.**

| Model | Today (llama.cpp, all on GPU) | Goal |
|---|---|---|
| Muse Glimmer 1.5 30B Q4_K_XL | 38.0 tok/s | **190** |
| Qwen3.8-27B Q6_K | 26.6 tok/s | **133** |
| Qwen4-35B-A3B Q4_K_M (all experts on GPU) | 119.7 tok/s | **599** |
| Qwen3-0.6B Q8_0 (test model) | 608.8 tok/s | **3044** |

These numbers do not move. A result counts only on free chat text; copying text (code edits, quotes) is reported on its own line.

## The law

```text
tok/s = accepted tokens per pass / time per pass
```

The GPU reads its memory at 630 GB/s, and llama.cpp already uses about 95% of that on the 27-30B models. A faster kernel alone cannot give 5x. The free resource is **width**: on Glimmer 30B 16 rows cost the same as 1 (28.8 against 27.7 ms) and 32 rows 1.2x (33.2 ms). So every idea has to turn width, CPU time or PCIe time into more accepted tokens per pass.

## Rules

1. **Do not fill the GPU and stop there.** Keep max(10%, 2 GB) of GPU memory and one CPU core free. All limits live in `src/bin/magic/mem.rs`; nothing allocates around it.
2. **Same text.** Guessing must never change the output: `magic bench` has to say `identical text ... n/n`. An approximation is allowed only as a guesser that the exact model checks.
3. **Any model, zero work per model.** No training, no hand-made files per model. Automatic steps at load time are fine. A drafter file published for the model may be used when it is there (decided by the user 2026-12-23), but the engine has to be fast without one too.
4. **Rust only.** GPU kernels are GLSL compiled to committed `.spv` files, because the GPU needs them. No Python, no llama.cpp at run time. llama.cpp is only the yardstick.
5. **Numbers before code.** Write the budget first (skill `magic-idea`). Say *measured* or *projected* next to every number.
6. **Never answer "not possible".** Name the assumption that blocks the goal and the cheapest test that would break it. Equally, never present a projection as a result.
7. **Read `RESEARCH.md` and the closed ideas in `DONE.md` before proposing an idea.** 71 experiments are done; do not repeat a closed one in the same form.
8. **Easy to use.** `magic` with no arguments must start a working server. A new option needs a good default.
9. `archive/` holds older programs the engine does not use. Nothing in the engine may depend on it, and new work does not go there. Some of its files are test text for old experiments, so do not edit them casually.
10. Never run `cargo clean`: `target/` holds trained files, logs and code that exist nowhere else.
11. **Keep the layers of [DESIGN.md](DESIGN.md).** A module only uses the ones below it (a test checks this). One job has one place: extend it instead of writing a second one. Nothing outside `model/` asks which model it is; ask `facts()`.

## Skills: read before you act

| Before | Skill |
|---|---|
| A change to more than one file or behaviour, a brief for an agent, a request with several wishes | `magic-plan` |
| Any speed-up idea, before code | `magic-idea` |
| Any speed number | `magic-bench` |
| Touching a shader or `src/bin/magic/gpu/` | `magic-kernel` |
| A new model or weight type | `magic-model` |
| Writing engine code (its short list), saying "done", reviewing, deleting, or trusting a surprising result | `magic-antipatterns` |

A new mistake that cost time becomes a row in `magic-antipatterns` in the same session.

## Where things are

| Path | What |
|---|---|
| `src/bin/magic/` | **The engine.** New work goes here |
| `DESIGN.md` | Its layers, its contracts, where new things go, and the mathematics of guessing |
| `src/loader/gguf.rs`, `src/tokenizer.rs`, `src/tensor/` | GGUF reader and tokenizer, used by the engine |
| `archive/cpu-storage-engine/` | Older CPU engine and the experiments E1-E33, a package of its own ([archive/README.md](archive/README.md)) |
| `target/hybrid/` | Yardstick texts and test tools (not in git) |
| `TODO.md` | What is open, in order |
| `DONE.md` | What was built, with every measured number |
| `QUICKSTART.md` | Install, run, API |

Build and test:

```bash
cargo build --release --bin magic
cargo test --release --bin magic
./target/release/magic bench qwen3-0.6b
```

## Machine

Ryzen 7 9700X (8C/16T), 64 GB DDR5-6000, Radeon AI PRO R9700 32 GB, WD SN7100. Measured with `magic probe`:

| Path | Speed |
|---|---|
| GPU reading its own memory | 630 GB/s |
| GPU reading what its 64 MB cache holds | about 1900 GB/s |
| GPU reading system RAM over PCIe | 28.7 GB/s |
| CPU reading RAM (7 threads) | 57 GB/s |
| Both reading RAM at once | 42.6 + 28.7 = 71 GB/s |
| CPU to GPU and back | 32 us |
