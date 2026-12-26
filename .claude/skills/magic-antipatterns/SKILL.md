---
name: magic-antipatterns
description: Mistakes already made in magic-engine and the rule that prevents each one. Use before calling any engine work done, when reviewing or cleaning up code in src/bin/magic, when deleting files, and when a result looks surprisingly good or bad.
---

# Anti-patterns

Every table row happened here. Go through the tables that fit the change before you say "done". If a new mistake costs time, add a row: what happened, then the rule.

## Before you write code: the short list

Whoever writes code (a person or an agent) reads this list first; whoever reviews checks the diff against it.

**Plan**
- More than one file or more than one behaviour: skill `magic-plan` first. Small chunks, one check each, never ten changes and one test at the end.
- Stay inside the task. Something else that is wrong goes into the report, not into the diff.
- The plan does not fit the code? Stop and say so. Do not work around it.

**Unwanted patterns**
- A limit of our own (`USUAL`, `LIMIT`, `MAX_...`) where only the model or the memory should decide
- A fallback that works for one way of asking only (a number, but not the default or `max`). All ways go through one function
- A value made smaller, dropped or replaced without a word. Do it, refuse it, or print it
- Long work that cannot be ended: every loop over a prompt asks `go_on`, repeats after a `truncate` too
- A store that is emptied as a whole when full, in the middle of the text that needs it. Drop the oldest part
- State for one chat only, where two clients in turn make each other start over
- `clone()`, `to_string()` or a `Vec` per item inside a loop over tokens, characters or rows; a scan of a whole list per character
- Threads for work that takes less than 1% of the time. Measure first, then use `rayon`
- `unwrap`, `expect` or an index on anything that came from a file or a client. `expect` only for what the code itself guarantees, and it says why
- An allocation next to `mem.rs`, a second function for a job that has one, a flag nobody needs, dead code, `#[allow]` to silence a warning
- A comment that tells what the line does. Say why, in one line
- A faster version without the slow one as its judge: keep the simple version in the test and compare on real and on random input

**Long texts**
- Started with `--ctx N` is not tested with N. Fill the text, then check: a fact far back is found, going back in the text works, speed at depth
- Every size that grows with the context is computed in `u64` and tested at the longest context a model knows

## Quality: the text must stay exact

| What went wrong | Rule |
|---|---|
| `Kind::of` accepted BF16 and turned it into int8, so a BF16 main model would have lost quality without a word | Only types we read exactly may load as the main model. Lossy conversion goes through `guesser_matrix()`, for drafters only |
| `identical text 12/12` was taken as proof of quality | It only proves that guessing changes nothing. Both sides can be wrong together. Compare with another engine too: `magic check` |
| Qwen4 used the general chat format. Its own one starts with a system message and keeps earlier thoughts. `magic check` could not see it | Read the chat template in the file for every new model |
| First Glimmer run: 6.2% same next token (wrong rotation type), then 76.1% (some layers have no rotation) | Below 97% is a bug in our code. Never explain it away as rounding: only a measurement of the yardstick against itself may settle it (skill `magic-model`) |
| llama.cpp uses the tanh form of GELU at a place where the model's own code uses the exact one. Our vectors "failed" against it by 1% | The yardstick can differ from the model too. When two engines differ by more than rounding, read the code of the model's makers |
| The user was told that a yardstick file stores how sure llama.cpp was. It does not | Open the file before you say what is in it |
| `magic check` printed "prompt tokens equal" for prompts with pictures after comparing them with themselves | A check compares with a value that came from somewhere else. Where there is none, it says so instead of "equal" |
| "Context 6900" was told to the user as if the model ended there. The file says 1,048,576; the limit was our own shared memory | Read `<arch>.context_length` of the file first. A limit of ours is a bug with a line in `TODO.md`, not a property of the model |
| A Glimmer file without its list of window layers was read as if no layer had a window, and stretched positions (`rope.scaling`) were ignored | What the engine does not understand in a file is an error with a name, never a silent default |
| Glimmer got "Reasoning strength: 512" for `low`, `medium` and `high`, and never saw its earlier thoughts again. Every test asked only whether the request worked | For each setting a client can send, check that the prompt changes the way the model's own template says. Render the template and compare |
| `matf.comp` shared the columns among its subgroups correctly only for the width of the one Qwen4 file here. Other widths that the loader allows were read twice or left out, and every gate was green | What the loader lets through is what a kernel is tested with: every size at the edges, against plain arithmetic. Or the loader refuses it (heads over 512 values) |
| The first test of that kernel worked out its own push constants, so it could agree with a mistake | A kernel test starts the kernel through the engine's own function (`Extra::loose`) |
| A temperature of 1e-45 passed `> 0`, 1/T became infinite, and the token with the lowest number won | A limit for "none" is one named place (`Sampling::draws`, `sharpness`), not a `> 0.0` at every use |
| `Tape::mark` was taken out of a pass as if it only took the time. It is a barrier too: the pass ran without an error and wrote nonsense | Every step that reads what the step before wrote ends the one before with a `mark` or a barrier. An experiment has a control whose result is known (here: 1.000) |

## Memory: no silent out-of-bounds

| What went wrong | Rule |
|---|---|
| Buffers sized for the real row count, while kernels write full groups of 16 rows | Size every row buffer with `next_multiple_of(16)` |
| `xh` was allocated for gated models only, but the drafter wrote to it as well | When a kernel gets a new user, check every buffer it writes, for every model type |
| Drafter block size and layer numbers were used straight from the file | Check every number from a file before it becomes a size or an index |
| `magic probe` ran a Q5_K kernel on a buffer of Q4_K size, read past its end and hung | A test tool sizes its buffers from the same type as the engine |
| `NOBODY` (0xffffffff) means "no token". A row whose numbers had got out of hand said it, and it was believed: the decoder wrote it as a token, the drafter used it as a line of a table, and in `choice.glsl` a missing expert became an index, so that row changed another one in passes of more than 64 rows | A value that means "nothing" is checked where it is first used as a number of something. The test fills one row with NaN and wants every other row unchanged, bit for bit |
| The ready line added up our own estimates | Report `vram_used()`, which counts real allocations |

The GPU does not report these writes. Tests passed with the first two bugs in place, so read the sizes; do not rely on a green run.

## Experiments: do not fool yourself

| What went wrong | Rule |
|---|---|
| The low-bit copy test was started without a control | Run the new code path once with settings that must change nothing. It has to reproduce the known number before any other result counts |
| A Python copy of the 0.6B had the wrong rotation. Its control said 100%, because it was compared with itself, and the "discovery" (99.5% with a 3-bit copy) was measured on text that repeated itself | A control inside one program proves nothing about the program. First match another engine (95% or more), then check that the text does not repeat, and let the script stop when either fails |
| An idea was presented to the user as new and untested. It stood in the plan (now `DONE.md`, section 2), half of it already measured (E34), and in a paper | Search `RESEARCH.md`, `DONE.md`, `TODO.md` and the web before the first sentence about an idea, also when the user only wants an answer |
| That test was checked on random weights only | Measure on the real model too. Random numbers do not behave like weights |
| Agreement measured on Qwen3.8-27B was put into the budget for Glimmer | A number belongs to its model, format and text. Moved to another one it is *projected* |
| 670 tok/s was reported as our speed on the 0.6B. It was the plain column of `magic bench` | The first number of `magic bench` is plain, the second is ours |
| Speeds printed for the copy were those of the full-size format | Say which printed numbers do not apply to the experiment |
| A background read ran while the engine measured its pass times. It believed 8 rows cost more than 16 and always sent 15 guesses: 144 instead of 171 tok/s | Nothing else runs during `tune`. Print the cost curve when a tuned choice looks odd |
| The first run after a restart read the n-gram table from disk: 136 instead of 154 tok/s | Say if the file cache was cold or warm, and compare like with like |
| `tail` and `grep` hid the verdict of long runs, twice | Write the full output to a file, then search it |
| An exact reference ran 3.5 minutes and then met a weight type it could not read | Check every tensor type and every input before a long run starts |
| Speeds of the coding test were taken while a reference ran on the CPU: 72-131 instead of 112-172 tok/s | The guesser and the server need the CPU. Measure on a quiet machine |
| Advice on Qwen4 came from the profile of a 1-row pass, then from the 16-row line of the cost curve. Real guessed passes have 4 rows, and the curve uses unrelated tokens, which need more experts than real text | Profile the passes that really happen, on real text, before saying what to speed up |
| E54 made the attention of one row 1.75x as fast and a real chat 1.03x: the go-ahead was given on the 1-row number, though guessed passes hold more rows | Decide on the row counts of real passes, weighted by their share of the pass, before a kernel goes into the engine |
| `magic probe` read four copies of a small matrix in turn. All fitted into the 64 MB cache of the GPU, so small matrices looked much faster than in a pass | A stopwatch reads as much memory between two visits as the real thing does |
| A new formula for weights gave the right speed in the stopwatch and wrong weights. Only the test against plain arithmetic saw it | A stopwatch never looks at results. Run the arithmetic test before believing a time |
| The baseline ran first, on a cold machine, so the new idea looked better than it was | Alternate: old, new, old, new |
| An old binary was measured because `CARGO_TARGET_DIR` was set in one call only | Check the time stamp of the binary you run |
| A test returned early when the GPU did not fit its needs. After a wrong change it "passed" in 0.08 s and the matrix cores were off for every model | A test may only skip when the hardware lacks the feature, and asserts that. Look at the time a test took |
| `magic bench <model> fre` matched no prompt and ended with `identical text ... 0/0` and exit code 0 | A gate that compared nothing has failed |
| A script that adds a test failed on its own assert, the next command ran anyway: `cargo test <name>` ended with `running 0 tests` and exit code 0, and was nearly taken for a pass | `set -e` before a chain of commands. Read `1 passed` in the output; exit code 0 says nothing |
| `bench long` gave the guessed side about 6 times its real speed on the 0.6B (4,700 tok/s): the plain side had just written the same answer and the copy guesser had learned it. `bench work` asked the same questions again with the memory and the chooser of the first round, and plain passes bent the price of the guessed ones | Every measured answer starts from the same state: all that learns (memory, chooser, price) is put back before it. One function does that, `Decoder::apart`. A test asks twice and wants the same number of passes |
| `magic bench qwen4` printed 116 ms for 32 rows, because the n-gram table was being read in the background | Print the curve that `tune` measured before the background work began |
| `tune` times chains on an empty text. A real tree of 27 rows took 40 ms where it said 35, for weeks, because the delta nets read the start of every branch again (E58) | Compare the time of real passes with the tuned curve, and time each kernel in the worst shape it can get, not only in the easiest |
| The AMD driver died inside `vkCreateComputePipelines`, twelve guesses at the cause were wrong | Halve the shader until the smallest failing piece is left (`long_attention_speed` with `SPV=a.spv,b.spv`, each in its own process). Causes and rules are in `magic-kernel` |
| A profile showed 8.0 of 39.7 ms for "norm". The shader was made faster, "norm" fell to 0.1 ms, a matmul grew by 6 and the pass took 39.3 | Neighbouring steps overlap, so a time in the profile can belong to another step. Only the time of the whole pass says if something got faster |
| A stand-in model with random weights agreed with llama.cpp on 160 of 160 tokens, and had 2 different answers in all | Count the different answers of a yardstick first. Random weights have to be balanced around 0, or the model says one thing whatever it reads |
| A test gave a shader a buffer for 1 row, but it reads 4 at a time: result 0, and the two tests after it died with `Vulkan error -9` | Buffers of a test are as large as those of the engine (`MAX_ROWS`). When several GPU tests fail in a row, look at the first only |
| Three `--ignored` tests that load a model ran in one process. The second and third died with "out of GPU memory" | GPU memory comes back only when the process ends. One such test per process, by name |
| `cargo build` ran in the wrong checkout, because an earlier command had left the shell in another folder | One absolute path per command when there is a worktree; check `pwd` before a build |
| A model did not load: "out of GPU memory (0.00 GB)", with 6 GB of GPU memory and enough system memory free. An idle `llama-server` had taken so much that Windows had nothing left to promise (its commit limit), which `mem::ram` does not look at | Before a large model is loaded, look at what other programs hold, commit too, not only at free memory. Ask before anything of the user's is unloaded |
| `a_kept_text_reads_the_same` loaded the model twice in one process. It was ticked as "written, never run" and could not have passed on any model it was made for. Run at last, it had two more mistakes of its own: it drafted where nothing had been read (`0/0 the same` counted as a pass), and compared `usize::MAX` with the `u32::MAX` it had written to a file | A test that was never run is not a test. Run it once on a real model before its line is ticked |
| The steps of a wide pass added up to 121 ms and the pass took 141. The profile sees one command buffer; what runs before it does not show | Time the whole loop from the CPU as well, part by part, and explain the difference before choosing what to speed up |
| A new kernel gave garbage; an hour went into the kernel. The test's own `f32_to_f16` turned every negative number into 65504 | Print inputs, parts and result next to the reference before you touch the kernel. A helper with a "only used for ..." comment gets fixed before it gets a second user |
| The new `magic bench` said 105 tok/s for Glimmer where 80 was known. The engine was the same; its new free-chat prompts (maths, a program, thinking on) are easier to guess | A speed belongs to its text. When the prompts change, run the old ones on the same day too, and keep the goal on the old ones |
| A correction of the drafter lowered its loss on unseen chats by 7% and gave fewer tokens per pass (3.29 for 3.37) | Loss is a hint only. Judge a guesser by tokens per pass in a replay, next to the best case its offers allow |
| A new research script was written over an old one of the same name that `RESEARCH.md` cites. `target/` is not in git; only the session log still had the text | Look whether the name is free before you write a file under `target/research/` |
| The research scripts of E64 to E67 used the scores of Glimmer as the output head gives them. The model multiplies them by 0.196 and caps them at 20 first, so every chance in the scripts was wrong. Nobody saw it, because each number was compared with others made the same way | Before recorded scores are used, draw the token again from them with the recorded noise. It has to be the token of the text (97 to 98% here, 77 to 82% with the raw scores). Read `logit_scale` and `final_logit_softcapping` from the file |
| The bench asks the same questions several times, and the chooser learned from them: 84.7 to 86.1 tok/s on Glimmer where 81.7 is right | What learns while it runs is put back to the same state before every run of a measurement, and a measurement neither reads nor writes what is kept on the disk |
| The practice questions held nothing to copy, so code edits fell from 273 to 253 tok/s while free chat rose. Free chat alone would have hidden it | After a change to guessing run all four sets of `magic bench`, not only the one that should gain |
| The chooser waited for 400 known steps. Without a drafter Glimmer got 215 in the time allowed, so the new code never ran and gave the old speed to the digit | Exactly the old number means: first prove that the new code ran. Try the slowest case, not only the fast test model |

## Code

| What went wrong | Rule |
|---|---|
| Pictures were decoded one at a time so that they could not fill the memory, but the lock ended with the decoder. The copies made after it, up to a gigabyte per picture, were free to pile up | A lock that limits memory is held until the memory is given back. Test it by counting how many run at once |
| Glimmer may think, answer and think again. The reader knew a thought at the start only, so the second one was part of the answer. Every test had one thought | A state that can come back gets a test where it comes back |
| A snapshot saved only the buffers that the plan named | List every buffer that is indexed by position or slot, and compare what is read after going back with the first read |
| A fixed limit of 64 MB became "a quarter of what is free". On a full machine that is 0, so every request would have been refused; on an empty one 200 MB of tiny JSON values took 4 GB | A limit that is worked out gets a smallest value, and it counts what the data takes in memory, not only its bytes on the wire. Test it at 0 and with the worst shape of data |
| A request could be given up while tokens were read, but not while its pictures were encoded | Every loop that holds the GPU for longer than a moment asks `go_on` |
| Two tree builders and two pipeline maps did the same job | Search for an existing one first. Extend it, or replace it and delete the old one in the same change |
| `magic bench` never ran the sampling that the server uses, so its same-text gate did not cover it | When a new path becomes the default, it joins the gate in the same change |
| A case of `choose` expected "nothing to resume" at 51,000 shared tokens, because the length of the text was remembered wrongly. The code was right and the test was red | The expected value is worked out by hand from the rule, with one case on the limit and one beside it (skill `magic-plan`, section 3) |
| The test of parked texts stayed green with the line removed that writes the table of slots back. Both of its texts were read from the start without a guess, so both had the same table | The two sides of a test differ in everything that could get mixed up. Remove each line the test is meant to guard, one at a time, and see it go red |
| A test used 0.3 of 20 equal values, an exact tie that f32 and f64 round apart | No ties in tests that compare two roundings |
| Modes of closed experiments stayed in `bench.rs` | A closed idea leaves the engine the same day. Its number stays in `RESEARCH.md` |
| A connection counter was lowered by hand, so a panic would leak it | Anything that must be undone goes into a `Drop` guard |
| A tool call ended at the first `</tool_call>`, even inside a file the model was writing. Such a file could never be written | Marks can also be content. Look for where the whole thing ends, and test with text that talks about the format itself |
| Optional texts (`anyOf` string or null) were read as JSON, so `12` or a JSON file became a number or an object | Test with the schemas that real clients send, not with the simplest one |
| JSON numbers went through f64: a long id lost its last digits, `1.0` became `1` | What only passes through stays as it was written |
| `top_p: 0` means "only the likeliest token" to a client and "no limit" to the engine, so the strictest request got the loosest draw | Where 0 or an empty value has a special meaning inside, translate it at the door (`server.rs`) |
| Qwen4 files without the layer that guesses were refused, although the engine can do without it | An optional part is asked for once, and everything after that uses the answer |
| Glimmer prompts turned `<|` into `< |` in the user's text, so code changed on its way to the model | Never edit what a person typed. Tokenize it as plain text (`Page::text`) |
| The memory check counted the first file only of a model in several files | Ask `Source`, which knows all files, never the path |
| A picture file that was cut off opened without an error, and the model described the missing part as a black bar | Decoders of the system are lenient. Check that a file is complete before it is opened, and test with half a file |
| Guesses that came true after the stop token stayed in the text of the model. The test of the decoder allowed for them (`n = min(..)`), so nobody saw that RVN then read whole answers of 3,000 tokens again | What is kept ends where the answer ends. When a test has to look away from something, ask first what it costs a model that cannot go back |
| `README.md` said the CPU guesses while the GPU works. The code guesses first and checks after that | Before a commit, hold every sentence of the docs that describes the engine against the code, not against the plan |
| `choose` took it for granted that a text can be cut back to any place. Qwen4 goes back to a snapshot only, so a sub-agent was not kept and read again | What a model can do is asked of the model (`Model::left`), and a GPU test compares its answer with what really happens |
| A test with 2,000 random steps stayed green in all four runs with a broken line: it looked at whether the text was right, not at whether anything was reused | A random test compares with the best possible result, worked out on its own, and counts how often the hard case came up |
| Shader modules were never freed | Every Vulkan `create` has its `destroy`, in the same change |
| `response_format`, `n` and `logprobs` were ignored, so the answer looked as if they had worked | What a request asks for is done or refused, never dropped (`MISSING` in `server.rs`) |
| `"temperature": "0.5"` was read with `as_f64()` and fell back to the usual value | `as_...()` with a default hides a wrong type. Read settings through `setting` in `server.rs` |
| `eprintln!` panics when the terminal is gone, and with `panic = "abort"` that ended the server | What runs for days logs with `log` in `server.rs`, and one request must not be able to end the others |
| 413 and 503 were sent, but the socket was closed with unread data, so clients saw a reset connection | Test a refusal from the client's side, with a client that is still sending |
| Every server test asked with short prompts and short answers. A big tool call was silent for 16 s and a long prompt could not be given up for 22 s | Test what an agent does: a whole file in one call, a long prompt, giving up in the middle of both |
| Control tokens were turned into letters and found again by searching the letters. An answer that wrote about `</think>` was cut there and its thought landed in `content` | Never turn what is certain into something that has to be guessed again. Marks are tokens, text is text |
| Stop texts were applied before thoughts were taken apart, so a stop of one line end gave an empty answer | For every setting, ask which part of the answer it belongs to, and test it with thoughts and tool calls |
| The 125B ran on a stand-in file with its names, sizes and types, and the real file failed twice at loading: no list of layers, and two packed matrices where the stand-in had plain ones | A stand-in proves only what its author knew. Dump the header of the real file (its first few MB) and compare every key and type before the download is called ready |
| `profile` runs a pass again whose inputs the first run has changed, so its times for the experts were a third too low | A step may be timed alone only if its inputs are restored. Compare the sum of the steps with the whole pass |
| `server_probe.py` had the path of the main build inside, so a build in a worktree would have been called tested without being run | A test tool takes the program as an argument and prints which one it ran |
| A shelf for 16 pictures and a client that sends 17 in the same order each time: not one was found again | A store that is read in a cycle and drops the longest unused is worth nothing when one too small. Limit it by bytes, test a cycle larger than it |
| A slow coding chat was put down to "keys and values lie in system memory" and written up as confirmed. All of them were on the GPU; the kernel read them 24 times per layer | "Confirmed" needs a number that would be different if the cause were another one. Time the steps of one pass at that length first |
| An f32 product turned into f16 was rounded once in one pipeline and twice in another, so the bits of a row depended on how many rows ran with it | Multiply in the type that is stored. The bits test runs every row count |
| Attention parts were raised from 2,048 to 8,192 positions. The bits test still ended below the new border, and a buffer sized for the old one was too small for more than 32 heads | After changing a constant, search for everything sized or tested by it, and let the test cross the new border |
| `types` followed the `$ref`s of a tool's schema by calling itself. A flat schema can chain thousands of them, past every limit on depth, and a full stack ends the whole server | What a client sends is walked with a list and a limit, not with calls |
| A second kind of drafter was added behind the first, and each family got whichever file was found | A file is chosen by what the model can use (`Family`), and a test puts both kinds next to every kind of model |
| 0.6B seemed 19% slower after a merge (671 to 546 tok/s) while its GPU pass took the same 1.6 ms. Another session was building with cargo; on a quiet CPU both builds gave 671 | Compare builds in turn, old, new, old, new, and only while nobody compiles. Same time per pass but fewer tokens per second means the CPU was busy, so look at who uses it before reading the diff |

## Cleaning up

- Look inside a file before deleting it. Delete without asking only what you made, or what the user named.
- Unique code and anything untracked in git cannot come back: ask, and say what is in it.
- Old programs that nobody runs go to `archive/` as a package that builds on its own, tests run before and after the move. Then search the docs and skills for the old paths.
- `target/` is not junk: `target/research`, `target/research-cache` and `target/hybrid` hold files that exist nowhere else. Never `cargo clean`.

## Working and reporting

- Experiments live in a copy of the source in the scratchpad, with their own target directory. The engine gets only what won.
- Do not block the chat with a long wait. Run it in the background and do something useful until it reports.
- One GPU job at a time; queue the next one behind it.
- Do not search the whole disk (`find /`). Name the folder.
- Python on this PC prints cp1252: call `sys.stdout.reconfigure(encoding="utf-8")` first, or an emoji looks like a server error.
- One brief held four behaviours in five files with all gates at the end, though this file already said "one step at a time". A rule only helps where the work starts: the todo list of `magic-plan` comes before the first brief.
- The deep test planted a fact at 95% and never asked for it. A check covers only what it asks.
- A size test "hung" for 72 s: its text fitted the context and the model was reading it. Know which path a test takes before you name a cause.
- A shell function set the variable of the loop around it, so eight test filters matched nothing and "0 passed, 0 failed" looked like success. Use `local`, and count the tests that ran, not the failures.
- Never report a plan or a running test as a result. Not measured means *projected* or *still running*.

## Before "done"

1. `cargo test --release --bin magic` and `cargo clippy --release --bin magic` are clean.
2. `magic bench` ends with `identical text ... n/n`.
3. `magic check` is at 97% or better, if weights, shaders or model code changed.
4. No leftovers: `git status --short` shows nothing you cannot explain.
5. `DONE.md` holds the measured numbers, and `TODO.md` only what is open.

Anything you skipped, say so.
