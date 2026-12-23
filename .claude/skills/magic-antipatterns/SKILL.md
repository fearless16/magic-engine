---
name: magic-antipatterns
description: Mistakes already made in magic-engine and the rule that prevents each one. Use before calling any engine work done, when reviewing or cleaning up code in src/bin/magic, when deleting files, and when a result looks surprisingly good or bad.
---

# Anti-patterns

Every table row happened here. Go through the tables that fit the change before you say "done". If a new mistake costs time, add a row: what happened, then the rule.

## Quality: the text must stay exact

| What went wrong | Rule |
|---|---|
| `Kind::of` accepted BF16 and turned it into int8, so a BF16 main model would have lost quality without a word | Only types we read exactly may load as the main model. Lossy conversion goes through `guesser_matrix()`, for drafters only |
| `identical text 12/12` was taken as proof of quality | It only proves that guessing changes nothing. Both sides can be wrong together. Compare with another engine too: `magic check` |
| Qwen4 used the general chat format. Its own one starts with a system message and keeps earlier thoughts. `magic check` could not see it | Read the chat template in the file for every new model |
| First Glimmer run: 6.2% same next token (wrong rotation type), then 76.1% (some layers have no rotation) | Below 97% is a bug in our code. Never explain it away as rounding: only a measurement of the yardstick against itself may settle it (skill `magic-model`) |

## Memory: no silent out-of-bounds

| What went wrong | Rule |
|---|---|
| Buffers sized for the real row count, while kernels write full groups of 16 rows | Size every row buffer with `next_multiple_of(16)` |
| `xh` was allocated for gated models only, but the drafter wrote to it as well | When a kernel gets a new user, check every buffer it writes, for every model type |
| Drafter block size and layer numbers were used straight from the file | Check every number from a file before it becomes a size or an index |
| `magic probe` ran a Q5_K kernel on a buffer of Q4_K size, read past its end and hung | A test tool sizes its buffers from the same type as the engine |
| The ready line added up our own estimates | Report `vram_used()`, which counts real allocations |

The GPU does not report these writes. Tests passed with the first two bugs in place, so read the sizes; do not rely on a green run.

## Experiments: do not fool yourself

| What went wrong | Rule |
|---|---|
| The low-bit copy test was started without a control | Run the new code path once with settings that must change nothing. It has to reproduce the known number before any other result counts |
| That test was checked on random weights only | Measure on the real model too. Random numbers do not behave like weights |
| Agreement measured on Qwen3.8-27B was put into the budget for Glimmer | A number belongs to its model, format and text. Moved to another one it is *projected* |
| Speeds printed for the copy were those of the full-size format | Say which printed numbers do not apply to the experiment |
| A background read ran while the engine measured its pass times. It believed 8 rows cost more than 16 and always sent 15 guesses: 144 instead of 171 tok/s | Nothing else runs during `tune`. Print the cost curve when a tuned choice looks odd |
| The first run after a restart read the n-gram table from disk: 136 instead of 154 tok/s | Say if the file cache was cold or warm, and compare like with like |
| `tail` and `grep` hid the verdict of long runs, twice | Write the full output to a file, then search it |
| An old binary was measured because `CARGO_TARGET_DIR` was set in one call only | Check the time stamp of the binary you run |

## Code

| What went wrong | Rule |
|---|---|
| Two tree builders and two pipeline maps did the same job | Search for an existing one first. Extend it, or replace it and delete the old one in the same change |
| Modes of closed experiments stayed in `bench.rs` | A closed idea leaves the engine the same day. Its number stays in `RESEARCH.md` |
| A connection counter was lowered by hand, so a panic would leak it | Anything that must be undone goes into a `Drop` guard |
| Shader modules were never freed | Every Vulkan `create` has its `destroy`, in the same change |

## Cleaning up

- Look inside a file before deleting it. Delete without asking only what you made, or what the user named.
- Unique code and anything untracked in git cannot come back: ask, and say what is in it.
- `target/` is not junk: `target/research`, `target/research-cache` and `target/hybrid` hold files that exist nowhere else. Never `cargo clean`.

## Working and reporting

- Experiments live in a copy of the source in the scratchpad, with their own target directory. The engine gets only what won.
- Do not block the chat with a long wait. Run it in the background and do something useful until it reports.
- One GPU job at a time; queue the next one behind it.
- Do not search the whole disk (`find /`). Name the folder.
- Python on this PC prints cp1252: call `sys.stdout.reconfigure(encoding="utf-8")` first, or an emoji looks like a server error.
- Never report a plan or a running test as a result. Not measured means *projected* or *still running*.

## Before "done"

1. `cargo test --release --bin magic` and `cargo clippy --release --bin magic` are clean.
2. `magic bench` ends with `identical text ... n/n`.
3. `magic check` is at 97% or better, if weights, shaders or model code changed.
4. No leftovers: `git status --short` shows nothing you cannot explain.
5. `TODO.md` holds the measured numbers.

Anything you skipped, say so.
