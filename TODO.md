# Plan to 5x

What is open, and nothing else. A finished step moves to [DONE.md](DONE.md) with its measured number; an experiment gets its row in [RESEARCH.md](RESEARCH.md).

## Where it stands

Free chat, one chat, tok/s, *measured* 2026-12-26 with `magic bench <model> free`:

| Model | Now | Goal | Share |
|---|---|---|---|
| Glimmer 30B Q4_K_XL, with its DFlash file | 82 | 190 | 43% |
| Qwen3.8-27B Q6_K | 77 | 133 | 58% |
| Qwen4-35B-A3B Q4_K_M | 211 | 599 | 35% |
| Qwen3-0.6B Q8_0 | 940 | 3044 | 31% |
| RVN 27B Q4_K_M (no goal set) | 90 | | |

Against llama.cpp with its own guessing, on the same prompts, the engine is 1.55x to 1.8x as fast (table in [DONE.md](DONE.md#done-2026-12-23)).

**What is missing.** Passes are near memory speed, so the rest has to come from more accepted tokens per pass. On Glimmer the right tokens are among the guesses often enough for the goal (E65); choosing them is what fails. The chooser of E66 and E70 gives 4% with a drafter and up to 46% without one, and no known source closes the gap.

## Now

One behaviour and one check per line (skill `magic-plan`).

- [ ] fp8 on the matrix cores: a stopwatch on this card, no engine code. One other engine reports 1.56x with it. In the main model it would change the text (rule 2), so it could only serve a guesser or a mode that is off by default
- [ ] The source of the NaN that once ended an answer of Qwen4. Such a row can do no harm any more. If the server logs `the model named no token after`, keep the prompt. One suspect, not proven: values above 65,504 turned into f16 in `blend.comp`, `crowd_rows.comp` and `quant.comp`
- [ ] Why llama.cpp gave only 13 to 15 tok/s on Qwen3.8-27B on 2026-12-27, half of what it gave on 2026-12-23

## More tokens per pass

- [ ] A guesser that knows more. Qwen3.8-27B needs about 6 tokens per pass and gets 3.6; both of its guessers together know only 4.8 (E57)
- [ ] More than 1.13 tokens per pass for the 125B, whose file has no layer that guesses. A pass of 64 rows costs 5 times one of 1 row, so there is width left. Budget first
- [ ] Use the free width: many alternatives per position, not one chain
- [ ] Memory of earlier answers across chats (already in the server), measured over a day of real use
- [ ] Two tiers from the same weights ([DONE.md](DONE.md#2-two-tiers-the-part-that-uses-cpu-and-gpu-together), section 2). The copy alone is not good enough (E34, E52b), so these wait for a better drafter: repair of the copy on a 27-30B model, a CPU kernel for the rest at 40 rows, CPU and GPU adding their halves layer by layer, guessing while the check runs

## Shorter passes

- [ ] Fewer bytes per token. Matrices are near memory speed, so this is where a pass can still get much shorter. Budget first
- [ ] A fairer price in `tune`: it believes a guessed Qwen4 pass takes 10.7 ms where it takes 9.9
- [ ] Output head from a 4-bit copy with a proof (E40): *projected* 3 to 4% of a cycle

## Reading a prompt, long chats

- [ ] Attention in blocks wider than 64 rows: 120 of 400 ms of a wide pass on Glimmer, 40 of about 52 on the 0.6B, which still reads at half the speed of llama.cpp (E71)
- [ ] The next turn of a chat: the last 64 rows have a pass of their own, and the first pass waits 19 ms for the n-gram table
- [ ] A snapshot at the end of the system prompt, so that already the second chat starts there. *Projected*: 8.2 to about 3 s on RVN
- [ ] Snapshots of old places thin out after some ten more turns. More of them, or parts of them in RAM
- [ ] 190,000 tokens on Qwen4 and Glimmer. Check: `server_deep.py`, with the question about the fact at 95%
- [ ] Kept chats: one write over small gaps instead of several; a real power cut was never tried

## More models

- [ ] `llama`, `qwen2`, F16 weights
- [ ] `IQ3_S`, `IQ3_XXS`, `IQ2_S`, for the 3-bit files of the 125B
- [ ] CPU and GPU give the same bits, so that both calculate missed experts: 71 instead of 28.7 GB/s (E46). First one matrix. Check: every bit equal, and the GPU kernel at most 10% slower
- [ ] Experts from the SSD, for models larger than RAM. First the curve of a second mixture
- [ ] `mem::ram` does not see how much memory Windows may still promise, so next to a program that holds much of it Qwen4 loads without snapshots or not at all
- [ ] 50 tok/s on the CPU alone ([DONE.md](DONE.md#4b-50-toks-on-the-cpu-alone-wish-of-the-user-2026-12-24), section 4b). First one expert matrix of Qwen4 on the CPU. Check: at least 50 GB/s of weights at 4 rows, else the budget is void

## Server

- [ ] Thinking off uses the sampling for thinking (1.0, 0.95). The makers of Qwen4 say 0.7, top p 0.8 and a presence penalty of 1.5
- [ ] `presence_penalty` other than 0 is refused. Needs the penalty in the draw on the GPU, for guessed rows too
- [ ] `preserve_thinking: false` is dropped without a word. Do it or refuse it
- [ ] `response_format`: JSON that is sure to fit a schema has to mask tokens where the GPU samples
- [ ] `tool_choice` that forces a call; `/v1/responses`
- [ ] Send the arguments of a tool call while they are written; now the call comes as a whole
- [ ] A call of Qwen4 or `qwen35` that writes a file with a whole call in it ends at the end of the inner one, if that has two parameters
- [ ] Tools for Qwen3
- [ ] Chat templates from the GGUF file
- [ ] Load and switch models by the `model` field
- [ ] Several chats in one pass
- [ ] Two checks of the probes are wrong for the 0.6B: `server_probe.py` sends it a tool call, `server_long.py` allows too few new handles

## Pictures

- [ ] Pictures for Qwen3.8 and RVN with the vision file of Qwen3.8. Check: vectors against exact arithmetic
- [ ] Vision for Glimmer
- [ ] Pictures above 2116 tokens; Qwen4 takes up to 16,384, and small print gets lost
- [ ] Load the vision file with the first picture only; it takes 1.2 GB from the start

## For the user to decide

- Temperature above 0: accept a guess by the best joint draw of both chances (E35). The same chances for every text, but not the same text as without guessing, so rule 2 would need a new check. Gain not known
- A second mixture of another maker, to see whether its experts follow a pattern too. Needs a download

## Decided

A drafter file published for the model (DFlash, MTP) is used when it lies next to the model (2026-12-23). Models without one still have to get faster without training.
