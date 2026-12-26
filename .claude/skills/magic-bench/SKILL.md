---
name: magic-bench
description: Measure or compare tokens per second in magic-engine, check progress towards the 5x goal, or report any speed number. Use before claiming that a change made the engine faster.
---

# Measuring speed

Do these in order. A number from a run that skipped a step is not reported.

1. **GPU free?** Look for `llama-server`, `llama-swap`, `magic`, games. Do not stop a program you did not start; ask. Never run two GPU jobs at once.
2. **Fresh binary?** `cargo build --release --bin magic`. Do not set `CARGO_TARGET_DIR`. If the build fails because `magic.exe` is in use, a server is still running.
3. **Measure:** `./target/release/magic bench <model>`. It checks the text greedy, at T=0.7, at T=1 with top 20 and 0.95 and on one whole answer, then measures free chat (the four prompts every number since 2026-12-23 was measured on, thinking off; only these count for the goal), thinking (three other prompts, thinking on), a long context, code edit and pictures in rounds, plain and guessed in turns. It prints the middle of the rounds with the lowest and highest; `noise` means the difference is smaller than the spread. About 3 minutes after loading on a 30B model (*projected*), so run it in the background. `magic bench glimmer free`, `thinking`, `long`, `code` or `picture` runs a part.
   `magic bench <model> work` is what a user of opencode feels: 40,000 tokens of code, then long answers with much thinking. A single answer lies up to a fifth beside the average, so compare totals, never one answer.
4. **Text gate:** it must end with `identical text ... n/n`. If not, there is no speed to report. Fix that first.
5. **Quality gate**, after any change to shaders, weights or model code:

   ```bash
   ./target/release/magic check glimmer target/hybrid/glimmer_plain.json
   ```

   Glimmer 98.9%. Below 97% is a bug, unless the yardstick differs as much from itself (skill `magic-model`). Qwen4, all in `target/hybrid/`: 95.8% on text (`qwen4_plain.json`, 95.2% before 2026-12-27), settled as rounding by an exact reference; 97.6% with pictures (`vision/qwen4_llama.json`); 96.3, 99.0 and 99.0% on long texts (`qwen4_long_3k.json`, `_12k`, `_27k`). For another model: `magic check <model> <file> "<prompt>"` with greedy llama.cpp text for the same prompt, thinking off.
6. **Real use**, after any change to the server, `chat.rs` or sampling: `python -I target/hybrid/coding_test.py`. The model has to repair a small program with tools, and the line `CODING JOB PASSED` must come. Its speeds are those of real coding turns. Then `python -I target/hybrid/server_probe.py`: bad requests, hang-ups, many clients at once and awkward tool calls, and the line `SERVER PROBE PASSED` must come. Give both `qwen3-0.6b` as argument for a quick run; tools need Qwen4. For the server itself also `python -I target/hybrid/server_long.py` (what a server meets that runs for days) and `python -I target/hybrid/server_long.py qwen4 8140 agent`: both end with `LONG PROBE PASSED`.
7. **Memory:** note the GPU memory from the `ready in` line. A speed gain that breaks the limits in `mem.rs` is no gain.

# Comparing two versions of the engine

1. Copy `target/release/magic.exe` out of `target/` before the first change. Without the old program there is no before.
2. Run old, new, old, new on a quiet machine, with the same files.
3. Quality moved by a few places? Compare place by place, not the totals. Rounding makes some places right and others wrong in about equal numbers, and the wrong ones are where llama.cpp's own first two tokens lie close together. Only the picture file stores that distance (`gap`); for the others say that it is judged indirectly. Places that move in one direction only are a bug.

# Other tools

- Only the choice of guesses changed: `magic guess glimmer target/hybrid/glimmer_plain.json` compares policies in about 30 seconds. Its tok/s are modelled, so they are *projected*.
- Long texts: `bash target/hybrid/long_check.sh <model> <seconds> target/hybrid/<model>_long_*k.json` (`EXTRA="--ctx max"` for more context). One file per length keeps a run under a minute or so; the whole log goes to `target/hybrid/logs`. `long_ref.py` makes such files for another model. The verdict must also say `texts changed by guessing: 0`.
- `magic check` also prints our speed on the yardstick's own prompts. Use that line to compare engines, not two different prompt sets.
- Yardstick: `llama-bench -ngl 99 -dev Vulkan0 -fa on -p 1,8,32 -n 128`.

# Reporting

- Gain means: against the fixed table in `AGENTS.md`. The `x` number of `magic bench` compares with our own plain mode, which is slower than llama.cpp. Never quote it as progress.
- The last line of `magic bench` sets free chat against the goal.
- Free chat and code edit go on separate lines. Only free chat counts for the goal.
- Say whether guessing was on, and whether the other engine had it too.
- Total throughput over many chats is not the speed of one chat. Never mix them.
- Mark each number *measured* or *projected*, and write measured ones into `TODO.md`.
- A difference under 3% is noise until three runs show it.
