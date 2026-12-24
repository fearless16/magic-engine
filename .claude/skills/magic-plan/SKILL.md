---
name: magic-plan
description: Split work on magic-engine into small chunks with a todo list, one behaviour and one check each. Use before any change that touches more than one file or more than one behaviour, before giving work to an agent, and when a request holds several wishes at once.
---

# Small chunks, each proven before the next

Big changes hide bugs: when a check fails after 800 new lines, any of them can be the cause, and a check that was never written fails nowhere. So the plan is a list of small steps, and no step starts before the one before it is proven.

A fix in one place with one test needs no plan. Just do it.

## 1. Before the list

- Write down what the user asked for, one line per wish. Each line ends up as a chunk, or under "Later" with the reason. None is dropped.
- Read the code that will change, and `magic-antipatterns` for the tables that fit. A plan made without reading is a guess.
- See the fault first. Write the probe or test that shows it, run it on the old code and keep the output. If it does not fail, the fault is not understood yet.

## 2. The list

It stands in `TODO.md` under "Now", so that it survives a lost conversation. One line per chunk:

```text
- [ ] 3. Stop texts cut only the visible text (server.rs). Check: stop "\n" in a thought leaves the answer whole
```

A chunk is right when all of this holds:

| | Limit |
|---|---|
| Behaviour | One. If its name needs an "and", split it |
| Size | About 150 changed lines without tests, 3 files. More means split, or say why it cannot be |
| Check | Thought through before the code (section 3), fails on the old code, takes about a minute |
| Afterwards | The engine builds, all tests pass, and it could be shipped as it is |

Order: first the chunk that could prove the plan wrong, then pure functions with their tests, then the wiring, then speed, then docs. Moving code and changing what it does are two chunks. New limits, buffers and settings each get their own.

Ask of every chunk, and write the answer down only when it is not "nothing":

- What else reads or writes what this changes? Search for every user. For a buffer: everything indexed by the same slot.
- What happens with empty, one, the largest, cut off, the same thing twice, two at once, a client that hangs up?
- Does it hold for Qwen4, Glimmer and a dense model, with pictures, streamed and not streamed?

## 3. The check gets the most thought

Code is written until its check is green. So a wrong check makes wrong code, and nobody notices. Think longer about the check than about the code, and write these five answers down before the first line of either:

1. **What must never happen?** Say the fault as the user would meet it ("the long chat is read again after a sub-agent"), not as the code does ("resume returns Some"). The check looks at that.
2. **Where does the expected value come from?** From something other than the code under test: arithmetic by hand with the steps in a comment, the model's own template, another engine, or the same text without the new feature. A value copied from the output of the new code proves nothing.
3. **Which wrong code would still pass?** Name three likely mistakes: one off at the limit, the wrong one of two, the new part never called. Each needs a case that catches it. Where none does, the check is too weak.
4. **Where are the edges?** For each limit three cases: one below, exactly on it, one above. Then empty, one, the largest, the same thing twice, and the order turned round.
5. **Did it really test something?** It counts what it compared and fails at zero. It prints what it measured. It never returns early without failing, except when the hardware lacks the feature.

Then prove the check itself, before you trust it:

- Red first: it fails on the old code, and for the reason you wrote down. Another reason means the check is wrong.
- Break the finished code on purpose in the one line that matters (leave out the copy, turn the `>=` into `>`). The check has to go red. Put the line back.
- When a check goes red later, first work the expected value out again from the rule, by hand. Then decide which of the two is wrong, and say which. Never change the expected value only because the code gives another one.
- One case, one reason to fail. The message names the case and shows both values.

A test of a small part is not proof of the whole. Each group of chunks also needs one check from outside, the way a client uses it: a real request to a running server, with the real model.

## 4. One chunk at a time

1. Write its check (section 3) and run it on the old code: it fails, for the reason you expected.
2. Write the chunk, nothing else. Something noticed on the way becomes a new line in the list, not a part of this change.
3. Run its check, `cargo test --release --bin magic` and clippy.
4. Read the whole diff of the chunk once, as if somebody else had written it.
5. Tick the line, with the measured number if there is one. Commit if the user has allowed commits. If not, save `git diff` to a file in the scratchpad, so that the last good state can be compared.
6. Then the next one.

The slow gates (`magic bench`, `magic check`, the server probes) run after each group of chunks that belong together, and after every chunk that touches a shader, the weights or the decoder.

When a check fails twice for reasons you did not expect, stop writing. The plan is wrong: find out why and change the list first.

## 5. Giving chunks to an agent

The planner reads the code and decides, a Sonnet agent writes. That saves tokens only if nothing has to be done twice.

- One chunk per message. Continue the same agent for the next one, because it already knows the code.
- The brief is at most 30 lines: the fault with its output, the behaviour wanted, the files it may touch, the check with its cases and where their expected values come from, the line to break on purpose, what not to touch. The planner designs the check, not the agent.
- Its report is at most 10 lines: what changed, the check as printed, what it said with the line broken, where the plan was wrong.
- Review the diff before you send the next chunk, the test first: would it catch the three mistakes? A report is not proof.
- Two agents never write to the same files.

## 6. Telling the user

Show the list before the work, in a few plain lines. After each group say what is proven, what is next and what is left. "Done" means every line is ticked or named as open.
