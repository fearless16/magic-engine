# Plan to 5x

Update this file when a step is finished: tick it and write the measured number.

Where it stands, 2026-12-26, *measured*, free chat greedy / T=.7 / T=1, tok/s against the goal:

| Model | Now | Goal |
|---|---|---|
| Glimmer 30B | 80 / 88 / 82; since E70 81.5 to 82.4 on free chat (78.5 before) | 190 |
| Qwen3.8-27B Q6_K | 79 / 80 / 77 | 133 |
| Qwen4-35B-A3B | 189 / 203 / 207 | 599 |
| Qwen3-0.6B | 803 / 772 / 707 | 3044 |
| RVN Q4_K_M (27B, no goal set) | 97 / 94 / 86 | |

`magic bench <model> work` against long answers in the real opencode: RVN 80 / 80.3, Qwen4 189 / 183.8, Qwen3.8 59 / 61.8 (two answers only; a third did not end within 560 s). Qwen4 and the 0.6B did more than one round then, and later rounds remembered the answers of the ones before. Fixed 2026-12-27, *measured* again: Qwen4 197 over three rounds (161 to 243 per answer, each round draws other texts), 0.6B 187, the same in all four rounds.

## Now: small chunks, in this order (skill `magic-plan`)

`magic bench` that one can trust quickly (branch experiment/bench), tested without the GPU:

- [x] B1. `Stats` splits a cycle into exact pass, guessing and rest, and sums what the price model expected. Check: unit test with a slow fake model
- [x] B2. Rounds in alternating order; median, lowest, highest; "noise". Check: pure functions with known numbers
- [x] B3. Gates fail when nothing was compared. Check: 0/0 and 2/3 fail, 3/3 passes
- [x] B4. Goal line for the four models of AGENTS.md. Check: known numbers; other names get none; zero passes
- [x] B5. Free chat like real use, a long context, copying on its own lines, about 3 minutes by default. Check: unit tests; the whole run on Glimmer 30B took 2 min 32 s (*measured* 2026-12-26: free chat 78.5 tok/s, 41% of the goal, identical text 48/48)
- [x] B6. The goal line stays on the four prompts of earlier numbers, thinking off; the other three prompts are a set "thinking" of their own; one line per prompt. Check: unit tests for the four prompts, one set per selector word and the cut of non-ASCII text; a run of the 0.6B

The API hands over exactly what the model said, whatever the size. Chunks 1-4 were written in one go before this list existed, so each is reviewed and checked on its own:

- [x] 1. Marks are tokens, not letters (voice.rs, chat.rs, talk.rs). Check: a thought that writes `</think>` stays whole, nothing of it in `content`. *Measured* on Qwen4 with `server_big.py exact`: passed, also for a file whose text holds the marks, and a stream says the same as a whole answer
- [x] 2. Stop texts cut only the visible text (server.rs). Check: stop "\n" with thoughts gives the whole thought and an answer. *Measured*: passed; a stop text cuts the text and leaves the thoughts
- [x] 3. Broken tool arguments in the history do not refuse the request (server.rs). Check: the four broken forms give 200. *Measured*: all four 200
- [x] 4. Pictures kept by bytes (album.rs, mem.rs). Check: 40 pictures asked twice are opened 40 times. Test `pictures_are_kept_by_their_bytes`: 40 opened
- [x] 5. Size of requests by free memory instead of 64 MB (server.rs, mem.rs). Check: 12 pictures, 123 MB, are taken; the count is 0 again after a broken request. *Measured*: 200 after 27.2 s with 4 of them known already (36.2 s with none), `/health` at worst 26 ms meanwhile. 32 times 12 MB at once: `/health` at worst 764 ms, memory 8.2 GB at its peak and 3.4 GB after. 200 MB of tiny JSON values: 413 after 0.5 s, 62 MB more memory (before: 4154 MB). A client that leaves during 12 pictures: the next chat waits 0.17 s (before: 3.31 s)
- [x] 6. All probes and a real opencode session on 1-5 together. Check: `server_big.py`, `openai_probe.py`, `server_probe.py`, `server_long.py` pass. *Measured*: all pass, `magic bench` 18/18. opencode with Qwen4: 3 turns, 19 requests, all 200 and all to `[DONE]`; it fixed 3 bugs, its tests passed, and a file made of nothing but marks was written exactly
- [x] 7. Where the 8.6 s of 4 pictures (41 MB) go: opening or model. Check: one number for each. *Measured*, `server_big.py look`: 4 pictures 8.73 s, of which 8.28 in the model (8,498 tokens) and 0.44 for sending, reading and opening. 12 pictures 36.2 s: 35.0 and 1.2. So the API is not what is slow here

A second chat or a sub-agent must not throw away what was read of a long one:

- [x] 8. The choice which text to keep, park or resume, a pure function (`choose` in decode.rs). Check: its table of cases, test `a_long_text_is_parked_before_it_is_lost_and_found_again`. Passed
- [x] 9. Park and resume for dense models (`model/park.rs`), not wired yet. A resumed copy stays parked, else a sub-agent that shares only its start would throw it away. Check: `a_parked_text_reads_the_same`; it fails when the copy, the table of slots or the last row is left out. *Measured*: Glimmer at 25,000 tokens 1.33 GB, 375 ms to park and 46 ms to resume, tokens and draft the same
- [x] 10. The same for Qwen4, with its state and snapshots. Check: as 9, also after going back in the text and after its snapshots were used again; it fails when the copy, the state, a shared snapshot or a table of slots is left out. *Measured*: 25,000 tokens 0.70 GB without snapshots, 269 ms to park and 30 ms to resume, 18,128 answers and the drafts the same. Found on the way: a snapshot taken right after a commit also saved rows that are not in the state yet
- [x] 11. Memory rules for parked texts. Check: 30 switches and memory does not grow. *Measured*, 30 texts of 3,000 tokens in turn with room for three, free memory after the 4th and after the 30th: 0.6B 55.01 and 55.02 GB, Glimmer 56.83 and 57.19, Qwen4 55.08 and 55.08. Parked texts take at most half of what would be free without them (`mem::parked`), the oldest go first, the wanted one never. It fails when a dropped text or its snapshots are not given back
- [x] 12. `Decoder::read` uses it. Check: a question in between, then the long chat reads fewer than 300 new tokens. *Measured* on Qwen4 with `server_deep.py`, a chat of 23,000 tokens that took 32 s to read: after a sub-agent 30 new tokens, 0.3 s
- [x] 12b. The model says how far a text can be cut back (`Model::left`). `choose` took it for granted that any text can be cut anywhere, so a sub-agent that starts like the long chat was not kept: 0 of 5,207 tokens known when it came back. Check: `server_deep.py`, and 2,000 random switches that compare what was reused with the most that was there. *Measured*: 5,184 of 5,207 known, 0.1 s
- [x] 12c. A long chat after a restart looked stuck: 108,000 tokens of RVN are read for about 155 s and nothing was shown. `progress = yes` tells a streaming client after 5 s how far it is, as a thought that is taken out again when the client sends it back (that of llama-swap too). *Measured* on the user's chat, replayed: the note after 5.3 s, 10% to 100%, closed before the answer; the next turn reads 18 tokens; after a client hung up at 45 s its 40,832 tokens stay known
- [x] 12d. The 8 snapshots crowded at the end of a long chat (`dispensable`). *Measured* on the same chat: back from 108,000 to 61,762 tokens now reads 29,058 tokens in 40.4 s, before all 61,841 in 75.4 s. Not solved for good: after some ten more turns the old places thin out again (simulated). More snapshots, or parts of them in RAM, would solve it
- [ ] 12e. Reading a chat, where the time goes (E53). RVN, a pass of 64 rows after 4,564 tokens, *measured*: 55.9 ms, of it matrices 38.9, memory 7.7, attention 4.9, output head 1.9; about 6 to 7 ms more pass between two passes (62 ms per 64 tokens at 1,029 tok/s). One layer of attention after 110,000 tokens takes 3.5 ms for 64 rows; the memory needs 0.7, the arithmetic in f16 1.3. In order of gain:
  - Keep a read chat on the SSD (`Parked` in a file: text, slots, snapshots, caches), written when idle, with a limit on the disk space, tied to model file and build. RVN has about 70 KB per token, so 108,000 tokens are about 7.5 GB: *projected* 1.5 s instead of 155 s after a restart. Also for the start that every opencode chat shares: 5 of 6 logged chats began with about 13,200 tokens read from nothing, 37% of all tokens read
    Being built since 2026-12-25 (user's pick: at most 30 GB, no change to a kernel). One folder per chat below `~/.magic/chats`: `head` (text, slots, list of snapshots, key of model file and program; written new and renamed, always last), `rows` (blocks of 1024 slots, in each all caches one after the other, so the file only grows and does not depend on the context), `<n>.snap`. Only rows that are new are written. A row that the head on the disk still names is never written over while that head is there. Texts with pictures are not kept: their keys are different in every run
    - [x] a. `Slots` as numbers and back, `mem::disk`, `model/kept.rs`: head and folder, without GPU. Check: any cut or changed byte of a head is refused; the oldest go first, never the wanted one
    - [x] b1. Rows to the files and back. Every slot of the file has a tag, the hash of the text up to its row, so one rule covers growing, cutting, windows and interruptions: a row is written if the tag differs. One file per set of slots. Check: GPU buffers against plain arrays through any order of growing, cutting, interrupting, and a copy of the folder at every point where the process could be killed
    - [x] b2. Snapshots, by the same tags. The same check
    - [x] c. Hybrid models. Check: g on both of them. The finer one, `a_kept_text_reads_the_same`, compares every answer and the drafts to the bit, each half in a process of its own. *Measured* 2026-12-26 on Qwen4 and RVN: all the same
    - [x] d. Dense models. Check: g on three of them
    - [x] e. `Decoder::read` takes a kept chat if that saves 1024 tokens more than any text in memory; a broken one costs a new reading, never an error. Both tests go red with that line broken
    - [x] f. The server keeps the present text 2 s after an answer and stops at once when a request comes; setting `keep` (GB, 30; 0: none)
    - [x] g. From outside, the way opencode uses it (server, `~/magic.ini`, thoughts on): one long chat per model, process killed, new process, the same question. *Measured* 2026-12-25, greedy; the answer after the restart was the same in all five:

      | Model | Tokens | First word, read anew | First word, from the SSD | Kept in | Writing | Next turn, sampled |
      |---|---|---|---|---|---|---|
      | RVN Q4_K_M | 64,157 | 78.2 s | 1.2 s | 13.1 s | 67 tok/s | 49 tok/s |
      | Qwen4-35B-A3B | 37,120 | 35.4 s | 0.5 s | 1.4 s | 198 tok/s | 160 tok/s |
      | Qwen3.8-27B Q6_K | 37,108 | 42.5 s | 0.8 s | 10.5 s | 64 tok/s | 46 tok/s |
      | Glimmer 30B | 34,148 | 34.4 s | 0.4 s | 4.3 s | 63 tok/s | 58 tok/s |
      | Qwen3-0.6B | 25,632 | 4.4 s | 0.5 s | 2.7 s | 107 tok/s | 104 tok/s |

      The model itself loads in 14 to 18 s on top. Writing is slower than in `magic bench` because every pass attends to the long text, and sampling takes fewer guesses
    - [ ] h. Later: a parked text that was never the present one for 2 s is not kept; one write over small gaps instead of several; a real power cut was never tried
  - Attention over a long text: tried in E54. 1 row 1.75x (0.91 ms, floor 0.72), but 64 rows 1.07x and a real chat after 71,650 tokens 1.03x, *measured*. Closed with f16: at many rows arithmetic is the limit
  - [x] Work a prompt does not need (E56): the output head only for the last pass, and the memory folds each row once instead of twice. *Measured* on RVN over 9,000 tokens: 1,075 to 1,160-1,185 tok/s (1.08-1.10x). The *projected* 1.2x was too high: a pass spends 52-54 ms on the GPU, and only about 1.1 ms outside it (guesser 1.0, preparing 0.1), so queueing passes ahead is worth 2% and is left alone
  - int8 on the matrix cores: tried in E55, 1.9 to 2.2x slower than today's kernel on Q4_K. Closed in this form
  - [x] A new chat that shares only its start with a known one, on models that cannot go back (RVN, Qwen4): the pass ends where the prompt leaves the known text, a snapshot is taken there and is not dropped first (E56). Server, RVN, three new chats with 13,680 shared tokens, one run each, old build against new, *measured*: first chat 16.1 and 14.2 s, second 9.0 and 8.2 s (it only shows where the texts part), third 8.8 and 3.1 s (8,403 against 2,850 tokens read)
  - [ ] A snapshot at the end of the system prompt of every chat, so that already the second chat starts there. *Projected* on the numbers above: second chat 8.2 to about 3 s
- [ ] 13. 190k tokens on Qwen4 and Glimmer. Check: `server_deep.py`, now with the question about the fact at 95%
- [ ] 14. Docs hold every measured number. Check: each sentence against the code

Found by holding the makers' page of Qwen4 against the engine (2026-12-24), each a chunk of its own, not started:

- [ ] 15. Thinking off uses the sampling for thinking (1.0, 0.95). The makers say 0.7, top p 0.8 and a presence penalty of 1.5; the GGUF holds only the first set
- [ ] 16. `presence_penalty` other than 0 is refused with 400, though the makers advise 1.5 without thoughts. Needs the penalty in the draw on the GPU, for guessed rows too
- [ ] 17. `preserve_thinking: false` is dropped without a word; thoughts always stay (the makers' default). Do it or refuse it
- [ ] 18. Pictures are cut to 2116 tokens (1472 x 1472 pixels), the makers allow 16,384: small print in large pictures gets lost. A setting, with the memory it takes
- [ ] 19. `response_format`; video. Both are refused with a clear message today
- [x] 20. The makers replaced the layer that guesses on 2026-12-07; our file is of 2026-12-04. Does the new one help? The layer alone lies in `~/models/qwen4-mtp/` (1.58 GB), read in place of the old one by a copy of the engine, our own text guesser on in both. *Measured*, old, new, old, new, both runs within 1%, same text 24/24 each time:

| tok/s (tokens per pass) | old layer | new layer |
|---|---|---|
| Free chat | 183 (2.17) | 181 (2.36) |
| Free chat, T=1 with limits | 186 (2.12) | 198 (2.44), +7% |
| 4 thinking prompts, 400 tokens each, one run | 183.3 (2.20) | 183.8 (2.46) |
| Picture | 204 (2.47) | 202 (2.85) |
| Code edit | 227 (3.21) | **324** (5.63), +43% |

  Agreement with llama.cpp is 95.2% in both. In greedy free chat 9 to 12% more tokens per pass are eaten up by a longer pass (12.0 to 13.4 ms on the thinking prompts): `FOLLOW`, `STEPS` and `FAN` in `mtp.rs` were set for the old layer
- [x] 20b. The engine finds such a file next to the model by itself, also one folder deeper, and does not list it as a model. *Measured* 2026-12-25 without any setting: found, agreement with llama.cpp 1530 of 1600, 202 tok/s on the 4 thinking prompts (2.71 tokens per pass)
- [x] 20c. `FOLLOW` measured again with the new layer: it now comes from the measured price of a row (E61), about 3% on Qwen4. `STEPS` and `FAN` stay
- [x] 20d. The DFlash 2 drafter for Qwen4 (0.24 GB): 178 to 186 tok/s against 185 to 206 with the newer layer, *measured* (E57). Not used
- [x] 20e. An answer is not read again because of guesses after its end (`generate` in `decode.rs`). Guesses that came true after the stop token went into the text of the model; when the chat went on differently, RVN and Qwen4 fell back to the snapshot before the answer. *Measured* on live RVN chats with the old build: 2 of the first 5 follow-up turns in opencode read an answer of 3,345 and 2,683 tokens again, and in a test chat 10 of 15 turns had 1 to 4 tokens after the end (all right there). With a stand-in model 17 of 25 answers were read again before, 0 after. With RVN in the new build, 2026-12-26: 11 of 11 answers of a 44 s tool chat came back whole and nothing after their end was kept (measured)

Qwen3.8-27B with the layer that guesses inside its file (wish of 2026-12-24). Both files here (Qwen3.8-27B Q6_K and RVN Q4_K_M, `qwen35`) hold it as block 64. Read from the files: 64 layers, 48 with delta nets and 16 with full attention, a dense net in each, no experts, no n-gram table, one stream. The kernels for the delta nets (`conv`, `delta`), Q6_K, the split of the tokenizer and the vision file are here already; the model file, the chat format and the guesser are not.

Budget, *projected*: 21.4 GB per pass at 630 GB/s are 34 ms, so about 29 tok/s plain (llama.cpp 26.6, *measured*). With 2.2 to 3 tokens per pass (2.17 is what Qwen4 gets in free chat, *measured* there only) and about 4 ms for guessing: 55 to 75 tok/s. Goal 133. Memory: 70 KB per token of text, so about 70,000 tokens fit next to the Q6_K file; 200,000 need 14 GB and part of it in system memory

RVN (Q4_K_M, 17.0 GB) comes first, by the user's wish. Its layers mix weight types (`attn_qkv` Q6_K beside `attn_gate` Q4_K, `attn_v` Q6_K beside Q4_K); the Q6_K file has `ssm_alpha` and `ssm_beta` as f32 instead. It shares state, snapshots, parking and the tree of guesses with Qwen4, so it is a second kind of layer in `model/qwen4/`, not a second copy of them.

RVN in llama.cpp, 4 chat prompts with thoughts, up to 400 tokens each, greedy, *measured* (`target/hybrid/rvn_ref.py`): plain **34.5 tok/s**; with its MTP 50.1 (1 guess), **56.9** (3 guesses, 2.46 tokens per pass), 48.6 (5 guesses, 2.70). Our budget, *projected*: a pass reads 15.9 GB, at least 25 ms, so at most 39 tok/s plain; with 2.5 tokens per pass and 5 ms for guessing about 80.

- [x] 21a. A step that adds the last result to the text and norms the sum (`quant.comp`). Check: against plain arithmetic at 1, 16, 17 and 64 rows. Passed, 1,003,520 values compared; it fails with the wrong stride
- [x] 21b. A tall matrix of parts with different weight types (`load.rs`). Check: against plain arithmetic; Qwen4 says the same tokens as before. Passed; Qwen4 agrees with llama.cpp on the same 1523 of 1600 tokens, 183 tok/s as before
- [x] 21c. RVN runs without guessing. Check: `magic check` 97% on four prompts against llama.cpp; below that the yardstick against itself first. Passed, *measured*: 1273 of 1285 (99.1%), plain 32.5 tok/s, with only our text guesser 35 in free chat (1.12 tokens per pass) and 81 to 88 in code edits, identical text 18/18
- [x] 21d. Texts beyond 4096 tokens on the matrix cores (`Far`). Check: `magic check` at 3k and 12k. Passed, *measured*: 599 of 600 and 596 of 600, no text changed by guessing. At 12,000 tokens with the default context 24.5 tok/s plain and 76.0 with guesses (4.18 per pass); with `--ctx 16000`, where nothing stays in system memory, 28.7 and 85.5. **Weak point: llama.cpp does 32.8 plain there.** With 1 row our long attention starts only 24 workgroups (24 heads over 4 key heads)
- [x] 21e. The Q6_K file of Qwen3.8-27B, with its f32 matrices. Passed, *measured* 2026-12-25: same next token as llama.cpp on 1416 of 1417 (99.9%). Free chat **68 tok/s** (T=0.7 67, T=1 65; 3.43 tokens per pass), plain 24, identical text 12/12. llama.cpp on the same file: 26.4 plain, 48.5 with its MTP (3 guesses). So 2.6x of the table in AGENTS.md; the goal of 133 needs 5.4 tokens per pass at today's 41 ms
- [ ] 22. Trees of rows and going back in the text. Check: a tree gives the bits of the same rows one by one; `Model::left` tells the truth after random cuts
- [x] 23. The chat format of the template in the file (`Style::Qwen35`). Check: same prompt as the template for a chat with thoughts, tools and tool answers. Passed: `the_qwen35_page_follows_its_template`; with the server `openai_probe.py` passes and opencode repairs a small program (28 s, 86 to 142 tok/s, *measured*)
- [x] 24. Block 64 guesses, together with our own text guesser, through the same code as Qwen4. Check: `identical text n/n`, tokens per pass with and without it. Passed, *measured*: `magic bench` free chat 84 tok/s (3.43 tokens per pass, 1.12 without it), code edit 171, plain 32, identical text 18/18. On the four prompts of the yardstick 75.8 tok/s (3.06 per pass) against 56.9 for llama.cpp with the same MTP; the settings of its guesses were tried after that (below)
- [x] 25. Parking and long text. Check: `a_parked_text_reads_the_same`, `server_deep.py` at 23,000 tokens. *Measured* 2026-12-24 with RVN: 3422 of 3422 answers the same after parking; `server_deep.py` passed at 21,000 tokens (reads 736 tok/s, writes 43). Qwen4 passed it too (752 and 131 at 21,251 tokens; going back inside the text read again for 9.0 s). Last bench: RVN 18/18, free chat 84; Qwen4 24/24, free chat 183. 42 odd requests over raw sockets and 12 clients at once on the 0.6B: all answered as they should. Beyond 21,000 tokens nothing is measured
- [ ] 26. Pictures with the vision file of Qwen3.8. Check: vectors against exact arithmetic

Settings of the guesses (`FAN`, `STEPS`, `FOLLOW` in `mtp.rs`), *measured*, one round each, free chat tok/s. **Closed: 4, 8, 0.35 stays.** No setting gains 3% on either model, and what helps Qwen4 a little costs RVN more:

| Fan, steps, follow | RVN | Qwen4 |
|---|---|---|
| 4, 8, 0.35 (in use; first and last run) | 84.1, 84.0 | 183.3, 183.3 |
| 4, 8, 0.5 | 81.5 | 186.5 |
| 4, 8, 0.65 | 79.3 | 188.5 |
| 4, 5, 0.35 | 84.5 | 183.4 |
| 2 or 6, 8, 0.35 | 84.0 | 183.3, 183.5 |
| 4, 8, 0.2 | 82.0 | not run |
| 8, 12, 0.06 | 71.6 | not run |

With the newer guessing layer (20b) Qwen4 likes a higher limit, *measured* 2026-12-25, two rounds that agree within 1 tok/s, identical text 12/12 each:

| Follow | greedy | T=0.7 | T=1 |
|---|---|---|---|
| 0.35 (in use) | 182 | 194 | 196 |
| 0.5 | 188 | 201 | 198 |
| 0.65 | **191** | **203** | 196 |

- [x] 20d2. Done with E61 (0.35 on dense models, 0.65 on Qwen4). A limit from measured times instead of a constant, because RVN loses 6% at 0.65. A guess with chance `p` is worth a step if `p * q > s * (d + r)`: `q` how often the layer is right, `s` tokens per ms now, `d` ms of the step, `r` ms of one more row in the check. Worth about 3% on Qwen4 (*projected*). Check: Qwen4 at least 188 greedy, RVN not below 84

Later, by the user's wish: model speed (index shader).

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

Against llama.cpp with its own guessing at its best setting, same prompts, free text, tok/s, *measured* (llama.cpp 2026-12-23 to 27, ours 2026-12-27):

| Model | llama.cpp plain | llama.cpp guessing | magic | same next token | against guessing |
|---|---|---|---|---|---|
| Glimmer 30B | 37.6 | 52.1 (DFlash, 4) | **92.4** | 98.9% | 1.8x |
| RVN | 34.5 | 56.8 (MTP, 3) | **91.2** | | 1.6x |
| Qwen3.8-27B | 26.4 | 48.5 (MTP, 3) | **78.2** | 99.9% | 1.6x |
| Qwen4-35B-A3B | 116.9 | 129.5 (MTP, 1) | **201.7** | 95.8% | 1.55x |

Texts changed by guessing: 0. On 2026-12-27 llama.cpp gave only 13 to 15 tok/s on Qwen3.8 and 61 to 68 on Qwen4; for Qwen4 a part of it was memory spilled to the system, for Qwen3.8 the cause is open, so the table keeps its better numbers of the days before.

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

| Model | Knows | `--ctx max`, *measured* | Default then (200,000 since 2026-12-24, or what the model knows) |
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

- [x] Reading a prompt in passes of 512 rows (E71). *Measured* over 8,000 tokens, llama.cpp / ours: Qwen3.8-27B 910 / 1,388, RVN 1,210 / 1,453, Glimmer 1,276 / 1,436, Qwen4 3,723 / 4,025 (all experts on the GPU, 9,510 tokens in one go)
- [ ] Still slower than llama.cpp at reading: the 0.6B (about 2x), where llama.cpp reads 25,298 tok/s. Qwen4 at a context of 153,600, with 244 of 256 experts on the GPU, is level with it: 3,775 against 3,723. Attention goes in blocks of 64 rows and costs as much per row as before: 120 of 400 ms on Glimmer, 40 of about 52 on the 0.6B
- [ ] Short prompts, such as the next turn of a chat: the last 64 rows or fewer have a pass of their own, because only it says an answer (32 ms on Qwen4, where 64 more rows in a wide pass cost about 14), and the first pass still waits 19 ms for the n-gram table, one read per row. Asking a wide pass for the answer of its last row, and mapping the file, would take most of both (*projected*)
- [x] Review of the whole engine (2026-12-26). Qwen4 once ended an answer with `token outside the vocabulary`, after six answers of `magic bench qwen4 work`: a row of a pass was full of NaN and the "nobody" it named was believed. Fixed, each with a test that is red without it: such a row cannot change other rows (`choice.glsl`), is never a token (`Decoder::generate` asks once more without guesses, then ends the answer with an error), and never a line of the drafter's table (`dflash.rs`)
- [ ] Where that NaN came from. 48 prompts and 5,000 random passes later it had not come again. If the server logs `the model named no token after`, keep the prompt. One suspect, not proven: values above 65,504 turned into f16 in `blend.comp`, `crowd_rows.comp` and `quant.comp`
- [ ] `mem::ram` does not see what Windows may still promise (commit limit). With another program holding much of it, Qwen4 loads without snapshots or not at all, instead of holding fewer experts (*measured*, E71)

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
- [x] The copy reads the exact model's memory of the text instead of its own (E41, *measured* on 0.6B only): 3 bits 59.6 to 71.5% right, 4 bits 79.7 to 83.9%, no extra bytes. Known method (QSpec, SubSpec). The copies of Glimmer above used their own memory, so 75.4% is too low; about 83 tok/s *projected* is still no gain over 80
- [ ] The same repair on a 27-30B model. A model larger than the GPU needs 5.6 or more tokens per exact check for 5x (*projected*); the 0.6B gives 5.8 at 3.16 bits, so there is no margin
- [x] Top 4 bits of Qwen3.8-27B Q6_K: agreement with the exact file. Needed 95% or better, *measured* 91.5% (E52b; 5 bits 95.3%). Not alone, so the points below only count together with a better drafter
- [x] Make the guesser of Qwen3.8-27B cheaper and let it use the whole vocabulary: one bit per weight finds its best tokens (E52f), and matrices are split finer (E52g). *Measured* in the engine, free chat: 68 to 74 tok/s, 0.55 of the goal. Larger trees bring nothing more (E52h)
- [x] The published DFlash 2 drafter for Qwen3.8-27B: 4.10 tokens per pass, 77 to 79 tok/s against 74 to 79 with the layer in the file, *measured* (E57). Not used
- [x] Trees cost a delta net no more than chains (E58): a pass of 32 rows on RVN 41.3 to 37.0 ms, *measured*
- [ ] For 133 tok/s Qwen3.8-27B needs about 6 tokens per pass and gets 3.6. Both guessers together know only 4.8 (RVN, 200 guesses, E57), so the missing part is a guesser that knows more, not a larger tree
- [ ] CPU kernel for the rest at 40 rows (E31 suggests about 12 ms per row in total, which may be too slow; if so the GPU takes more of it)
- [ ] CPU and GPU add their halves layer by layer, 32 us round trip each. Test the latency on 0.6B first
- [ ] Guessing continues while the check runs; roll back when the check disagrees

## 3. g from 1.5 to 2.85 without training

The CPU-only plan needed about 15 here. With the GPU it is about 3.

- [ ] Measure g on real free chat for the copy, with trees of 32 to 64 rows
- [ ] Use the free width: 64 rows hold many alternatives per position, not only one chain
- [ ] Guess from the copy's own second choices of the last pass
- [x] A wider tree over DFlash: DDTree (arXiv 2604.12989) reports 6.6 tokens per pass instead of 4.3 on its own test, we have 3.5. Replayed on our chat texts, *measured*: 15 guesses 3.30, 31 3.59, 47 3.74, 63 3.83 tokens per pass; another scale of the scores changes nothing. Closed
- [x] A guesser that learns on the idle CPU while chatting (the user agreed to the offline test on 2026-12-26). On Glimmer 3.38 tokens per pass against 3.37 today, *measured* offline (E64); the bar was 4.5. Closed for corrections of the drafter's offers
- [x] Budget for that test (E63): the free guesser has to go from about 3.3 to about 7 tokens per pass on Glimmer; a copy, a 4B model and the first half of the model itself do not get there. Cheapest test, offline and outside the engine: record what the drafter offers and what the model wrote on a few long chats, let a small correction learn from the first part, and count tokens per pass on the later part. Under 4.5 on Glimmer closes it
- [x] Best case of all free sources together on Glimmer (E65), perfect choosing: drafter's 64 offers 5.59 tokens per pass, with the copy guesser 6.24, with the model's own second choices 6.98 to 9.85 (204 to 286 tok/s calculated, goal 190). A longer list of the drafter does nearly the same. So names are not the limit, choosing is
- [x] Choose better with the second choices of the last pass (E66). Live passes on the 18 late texts, *measured*: 3.55 tokens per pass against 3.37, 101 tok/s calculated against 92. Without the drafter 1.93 and about 64 (1 ms of guessing assumed; llama.cpp 38). A gain of 10%; the goal needs 1.9 times more. In the engine since E70
- [x] The chooser of E66 in the engine, fitted by itself on any model (E70, `guess/choose.rs`). Free chat, tok/s *measured* before and after: Glimmer 78.5 / 81.7, without its drafter 38.5 / 56.3, Qwen3-0.6B 806 / 940, RVN 87.0 / 90.4, Qwen4 208.7 / 211.2, Qwen3.8-27B 76.5 / 77.4; same text everywhere
- [ ] Two checks of the probes are wrong for the 0.6B, with the engine before E70 too: `server_probe.py` sends it a tool call, and tools are refused for its chat format (400, by design); `server_long.py` allows 60 new handles, but about 260 come once and then no more (200 requests 545 to 802, 800 requests 544 to 801), so it is no leak
- [x] Choose by meaning, without a drafter (E67): the scorer of E66 plus the exact model's last state through a linear map. *Counted* offline, not live: 2.02 tokens per pass against 1.93, 68 tok/s calculated against 64, about 66 with the *projected* cost of the maps. The way to 5x needs 5.4. Closed for linear maps on the last state
- [x] A meter on every weight (E68, Qwen3-0.6B and Glimmer, offline). Impacts cancel and are spread over all weights, so none can be skipped. A copy with ideal code and bits placed by impact: 3 bits give the same winner in 94%, 1 bit in 76%. Leaving out what the last 64 rows already know saves 0.4 to 0.5 bits, about 2.5 are needed. *Projected* at best 62 tok/s alone and 103 with the drafter, goal 190. Closed as the way to 5x
- [x] A judge that learns from the exact passes of the running chat (E69, Glimmer, offline). Without the drafter 2.090 tokens per pass become 2.177 (72 tok/s *calculated* at most, about 5.4 tokens needed), with it 3.566 become 3.586 (104). More text for its start does not help. Closed as the way to 5x. The scores of E64 to E67 were taken without scale and cap; corrected there, the verdicts stand
- [ ] A small one for temperature > 0: accept a guess by the best joint draw of both chances instead of the same noise (E35). Same chances for every text, but not the same text as without guessing, so rule 2 would need a new check. **For the user to decide**; gain not known
- [ ] Shared memory of earlier answers across chats (already in the server), measured over a day of real use

## 4. Every model

- [ ] Qwen3.8 (`qwen35`): state-space layers need a saved state per tree row
- [x] Qwen4 mixture of experts, all experts on the GPU (section 1b)
- [ ] Mixtures larger than GPU memory: the experts used **last** on the GPU, the others read from RAM by the same GPU kernel (E38 in `RESEARCH.md`). Popular experts on the GPU and the rest on the CPU would miss 53% instead of 10% (30% held, *measured* on a recording of Qwen4), and the CPU's sums differ in the last bits. Guessing does not help such a model much: its speed is bound by fetched bytes (E44). Done up to c1 (E50):
  - [x] a. A table says where each expert lies, all still on the GPU. *Measured* (E50): 122 plain and 185 to 188 guessed, as before; identical text 12/12
  - [x] b, c. The experts used last on the GPU. The GPU itself moves them inside the pass (`hold.comp`, `swap.comp`), the CPU does nothing. *Measured* (E50) with 77 of 256 on the GPU: 94 tok/s plain, 117 to 121 guessed, 11.6 instead of 25.7 GB of GPU memory, 2.4 ms more per token, mostly 9 to 14% missed, identical text 12/12
  - [x] c1. The engine chooses how many by itself from the free memory (`mem::experts`; `--experts <n>` for tests)
  - [ ] c2. CPU and GPU give the same bits (E46), so that both calculate missed experts: 71 instead of 28.7 GB/s. First only one expert matrix, whole-number inputs of 16 bits, on both. Check: every bit equal, and the GPU kernel at most 10% slower than the one of today. If it is slower, stop here
  - [ ] d. The same curve for a second mixture of another maker, before anything is built for the SSD. Needs a download, so ask the user
  - [ ] e. Experts from the SSD, for models larger than RAM. Budget first, from the curve of d
- [ ] `llama`, `qwen2`, F16 weights
- [ ] Models larger than GPU memory, then larger than RAM (E31 streaming)

**First large target: Qwen3.8-Flash-Next** (125B, 6B active, plus a table of 51B; found 2026-12-25, E49), because its GGUF has the architecture `qwen4exp` that the engine already runs. *Projected* without guesses at 4 bits: 82 tok/s, 42 if its experts follow no pattern. The 60 GB class of gpt-oss-120b (97 / 36) needs a new architecture and comes later. Needed besides a, b, c and c2 above:

- [x] f. Sizes from the file, matrices the file keeps apart, and its weight types: 2-bit `Q2_0` and bf16 on the matrix cores, `Q4_0`, `Q5_0`, `IQ4_NL` and `Q3_K` turned into types we have without changing a value. *Measured* on a stand-in file with the names, sizes and types of the 125B (5 layers, random weights): 158 of 160 next tokens as llama.cpp says, 160 different answers; the same with 340 of 512 experts on the GPU. The real file runs since E51: see g
- [x] g. The real `Q2_0` file. *Measured* (E51): 66 to 68 tok/s plain, 72 to 77 guessed (llama.cpp 36.9), identical text 12/12, same next token 1012 of 1024
- [ ] h. More tokens per pass for it: 1.07 to 1.13 now, because its file has no layer that guesses. A pass of 1 row takes 12.4 ms and one of 64 rows 63 ms (*measured*). Budget first
- [ ] f2. `IQ3_S`, `IQ3_XXS`, `IQ2_S` for the 3-bit files, which answer better than the 2-bit one. Budget, *projected* for `IQ3_S` (54.8 GB of weights): their values come from small tables, so 3 and 4 bits per weight hold them exactly, but with that and the columns filled up to 768 the experts grow to about 66 GB. The GPU has room for 24 and system memory for about 45, so that is at the edge. Better: look the tables up in the shader and keep the file's bytes. By the makers' own table the 2-bit file reaches 89.1 on average, this one 93.3 and the full model 93.1
- [ ] g. The n-gram table (29 GB at 4 bits) read from SSD, row by row. Check: same text on Qwen4; at most 0.3 ms per pass
- [ ] h. The model itself. **The user has to say yes**: `Q2_0` of ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF is 66.4 GB in two files (295 GB are free) and the only one the engine can read today. *Projected* from the stand-in (0.29 ms per layer) and a miss as on Qwen4: 55 to 60 tok/s plain. That file has no layer that guesses

The user wants large mixtures and dense models before Qwen4 (2026-12-24).

## 4b. 50 tok/s on the CPU alone (wish of the user, 2026-12-24)

The equation is in `RESEARCH.md`, "The two walls of the CPU": active GB per token / tokens per pass has to be at most 1.14. The engine has no CPU path yet. Everything here is *projected*:

- Qwen4-35B-A3B comes first: code edits 52 to 63 tok/s, free chat 25 to 31
- **An 80B-A3B mixture** (Qwen3-Next, Qwen3-Coder-Next; not on this PC, `qwen3next` not in the engine) at 3 bits, 28.5 GB: 30 tok/s plain, 52 with a guesser as good as the published ones in chat; at Q4 (48.5 GB) 19 and 33 (E49)
- A dense 27B at Q4 gets 13 tok/s with today's guessers; 50 needs 14.5 tokens per pass. At 2.4 bits 25, and 42 on maths (E49)

- [ ] a. One expert matrix and one stream matrix of Qwen4 on the CPU, 1, 4 and 8 rows. Check: at least 50 GB/s of weights at 4 rows, else the budget is void
- [ ] b. One layer, then the whole model. Check: `magic check` like the GPU engine; plain at least 16 tok/s (llama.cpp 16.3)
- [ ] c. The MTP layer guesses. Check: `identical text n/n`, code edit 50 tok/s
- [ ] d. Free chat: E from 2.36 to 4.5. The guesser that learns on the idle CPU brought nothing on Glimmer (E64), so there is no known candidate

## 5. Server

- [ ] Several chats in one pass (width is free, so total throughput should grow almost linearly)
- [x] `top_p`, `top_k`, `min_p`, sampling defaults from the file, tool calls, thoughts in `reasoning_content`. A coding job with tools passes (`target/hybrid/coding_test.py`)
- [x] Every thinking effort as the model's own template writes it, speeds by the names of llama.cpp, `reasoning_tokens`, live speeds, errors with OpenAI's codes. Checked with OpenAI's own client: `target/hybrid/openai_probe.py <model>`
- [x] Long running, and conformity with OpenAI's API (2026-12-24, `target/hybrid/server_long.py`). *Measured*, before and after:
  - The server died with the first answer after its terminal was gone; now it goes on
  - Bodies in chunks (400 before) work. The answers 413 and 503 reach the client (connection reset before)
  - Ten settings of a wrong type were dropped without a word; now 400 with `param`
  - A stream waits 0.00 s for its first byte behind another answer (1.67 s before, without a limit)
  - Longest silence while Qwen4 writes a file of 600 lines in one call: 5.2 s instead of 15.9
  - A long prompt that nobody waits for any more frees the GPU after 0.2 s instead of 22-24
  - 200 requests in a row, 63 of them given up: memory 4851 to 4856 MB, handles 519 to 529
- [ ] Send the arguments of a tool call while they are written; now the call comes as a whole
- [x] Tools for Glimmer (2026-12-26), each call a message of its own. The prompt is that of the model's template, letter for letter. *Measured*: the coding job passes, results of tools read 49 to 195 tokens anew, two calls at once and `parallel_tool_calls: false` work. Without a thought the model ends a value that holds `"</tool_call>"` at the quote; llama.cpp writes the same letters for the same prompt
- [x] Names of tools from Glimmer (2026-12-27). Its template shows them as `tool.function`, so it calls `read` as `read.read`, and opencode refuses that. *Measured* over 45 s of tool questions: 41 of 159 calls had such a name before, 0 of 166 now. A name like `bash.exec` (1 of the 159), whose last part is no tool, stays as it is and the client says so
- [ ] A call of Qwen4 or `qwen35` that writes a file with a whole call in it ends at the end of the inner one, if that has two parameters. Its marks are the same, so the reader would have to wait for what follows
- [ ] Tools for Qwen3: `chat.rs` writes and reads them for Qwen4, `qwen35` and Glimmer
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
- [x] Read long prompts in wider passes: E71, section 1 above. Not measured with pictures in the prompt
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
- [ ] Output head from a 4-bit copy with a proof (E40): about 0.53 of its bytes, *projected* 3 to 4% of a cycle, so not urgent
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
