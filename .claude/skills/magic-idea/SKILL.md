---
name: magic-idea
description: Judge or test a new idea for making magic-engine faster (guessing, weight formats, CPU/GPU split, caching, streaming). Use before writing code for any speed-up, and whenever progress towards 5x stalls.
---

# From idea to verdict

No engine code before step 5.

1. **Look it up** in `RESEARCH.md` and in the tables of `DONE.md`. If it was closed, say what is different this time: another model size, the GPU's free width, or the CPU working in parallel. Nothing different means stop. Many closures were on the 0.6B only.
2. **Check it against the hard rules.** The output stays exactly the same, no work per model, GPU memory within `mem.rs`. An approximation may only guess, and the exact model checks it. Breaking one of these ends the idea, whatever the speed.
3. **Write the budget:**

   ```text
   ms per token = GPU ms / tokens it yields  +  RAM ms / tokens it yields
                  (parallel: the larger of the two instead of the sum)
   ```

   - Speeds come from the machine table in `AGENTS.md`. For 5x the total must be 5.3 ms on Glimmer 30B, 7.5 ms on Qwen3.8-27B and 1.67 ms on Qwen4-35B-A3B.
   - Kernels are near memory speed, so a shorter pass has to come from fewer bytes. For Qwen4 count experts per pass on real text (table "What more rows cost" in `DONE.md`).
   - Say what the CPU and the GPU each do during that time. If one of them waits, say why.
   - Mark each input *measured* (on this model) or *projected* (everything else).
4. **Name the one unknown** the idea depends on, and the value it needs. If even a perfect value misses the goal, say what it is worth and stop.
5. **Test only that unknown**, in about a minute, in a copy of the source in the scratchpad:
   - Control first: the new code path with settings that must change nothing has to give the known number.
   - Then the best case the idea could reach. If that fails, the rest is not needed.
   - Free chat text, with a plain copy guesser as the baseline. Start well into the answer, because models repeat the prompt first.
6. **Verdict**: works, closed, or open, with the number and the model. Add one row to `RESEARCH.md`, update `TODO.md`, remove the test code. Only a winner moves into `src/bin/magic/`.

A surprising result, good or bad, is a suspected bug until the control run has passed.

# When it falls short

Do not write "impossible" and do not round up. State the gap as a factor, list the assumptions behind it, and pick the cheapest one to break. Derive from what the computation actually does; papers are a shortcut, not a proof.
