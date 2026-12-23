---
name: magic-bench
description: Measure or compare tokens per second in magic-engine, check progress towards the 5x goal, or report any speed number. Use before claiming that a change made the engine faster.
---

# Measuring speed

Do these in order. A number from a run that skipped a step is not reported.

1. **GPU free?** Look for `llama-server`, `llama-swap`, `magic`, games. Do not stop a program you did not start; ask. Never run two GPU jobs at once.
2. **Fresh binary?** `cargo build --release --bin magic`. Do not set `CARGO_TARGET_DIR`. If the build fails because `magic.exe` is in use, a server is still running.
3. **Measure:** `./target/release/magic bench <model>`. About 15 seconds on the 0.6B and 2.5 minutes on Glimmer 30B, so run Glimmer in the background. `magic bench glimmer free` or `code` runs a part.
4. **Text gate:** it must end with `identical text ... n/n`. If not, there is no speed to report. Fix that first.
5. **Quality gate**, after any change to shaders, weights or model code:

   ```bash
   ./target/release/magic check glimmer target/hybrid/glimmer_plain.json
   ```

   Glimmer 98.9%. Below 97% is a bug, unless the yardstick differs as much from itself (skill `magic-model`); Qwen4 has 95.2% (`target/hybrid/qwen4_plain.json`). For another model: `magic check <model> <file> "<prompt>"` with greedy llama.cpp text for the same prompt, thinking off.
6. **Memory:** note the GPU memory from the `ready in` line. A speed gain that breaks the limits in `mem.rs` is no gain.

Other tools:

- Only the choice of guesses changed: `magic guess glimmer target/hybrid/glimmer_plain.json` compares policies in about 30 seconds. Its tok/s are modelled, so they are *projected*.
- `magic check` also prints our speed on the yardstick's own prompts. Use that line to compare engines, not two different prompt sets.
- Yardstick: `llama-bench -ngl 99 -dev Vulkan0 -fa on -p 1,8,32 -n 128`.

# Reporting

- Gain means: against the fixed table in `AGENTS.md`. The `gain` column of `magic bench` compares with our own plain mode, which is slower than llama.cpp. Never quote it as progress.
- Free chat and code edit go on separate lines. Only free chat counts for the goal.
- Say whether guessing was on, and whether the other engine had it too.
- Total throughput over many chats is not the speed of one chat. Never mix them.
- Mark each number *measured* or *projected*, and write measured ones into `TODO.md`.
- A difference under 3% is noise until three runs show it.
