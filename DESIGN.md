# How the engine is built

One idea carries everything: **a pass checks a tree of guesses, and only what the exact model says itself is kept.** The engine is split so that guessing, checking and deciding how much to guess do not know each other.

```text
tok/s = accepted tokens per pass / time per pass
         guess/ makes this larger   gpu/ + model/ make this smaller
                    guess/price.rs weighs one against the other
```

## Layers

A module only uses the ones above it in this table. The order is the order of the `mod` lines in `main.rs`, and the test `modules_only_use_the_ones_below` fails when a line breaks it.

| Module | Knows about | Does not know |
|---|---|---|
| `rows` | Rows, trees of rows, how a token is drawn | |
| `json`, `mem`, `weights` | JSON; how much memory may be used; weight formats of GGUF files | GPU |
| `gpu/` | Driver (`vk`), matrices (`mat`), finding the best rows of a tall one without reading all of it (`find`), kernels (`pipes`), rows and cache slots of a pass (`pass`), recording a pass (`tape`) | Any model |
| `image/` | Picture files: bytes to pixels, resizing | Models, GPU |
| `vision/` | Pixels to vectors: what a vision file says (`lens`), one encoder for all of them on the GPU (`steps`), which picture stands where in a text (`album`) | Text models, chats |
| `guess/` | What may follow and how likely it is (`memory`, `lattice`), whom to believe (`choose`), the best tree of it (`grow`), how much of it to check (`price`) | GPU, models |
| `model/` | One file or folder per family: `dense` with its drafter `dflash`, `qwen4/` | Text, chats, decoding |
| `decode` | The loop: guess, check, keep | Which model it is, what a token means |
| `chat`, `voice`, `session` | Chat formats, tool calls, text from tokens | GPU |
| `settings` | Every setting once, for options, `magic.ini` and the help text | What a setting does |
| `models`, `server`, `talk`, `bench`, `probe` | Finding files, HTTP, the terminal, measuring | |

## The contracts

**`Model`** (`model/mod.rs`): `forward` tries a tree of rows and keeps nothing, `commit` says which rows become text, `truncate` goes back. What a row answers never depends on the other rows of its pass. This is all a decoder needs to guess without changing the text. `facts()` answers questions about a model, so nobody has to ask which one it is. `park` sets a copy of the text aside in system memory (`model/park.rs`), `resume` takes one up again and leaves the copy there. `keep` and `recall` do the same with the disk (below). Not every model can cut a text at any place: Qwen4 goes back to a snapshot of its state, layers with a window only as far as they still have the rows. `left` says what a cut would leave. `expect` says which tokens probably come next, so that a model can prepare them while the GPU still works; it may never change a result. `swallow` takes rows of a prompt as text without saying what follows them, for models that can leave work out then; afterwards everything has to be as after `forward` and `commit`. `hold` names the places where this text parts from others that are known: a model that needs snapshots to go back drops those last.

**`Guesser`** (`guess/mod.rs`): `after(guess)` says what may follow it, with chances. A drafter, a lattice, a finished tree and the memory of earlier text all fit. `grow` takes a list of them: where the first knows nothing more, the next goes on.

**`Chooser`** (`guess/choose.rs`): the guesser that asks all others. The drafter, the memory of earlier text and the 16 likeliest tokens of earlier rows of the exact model (`Model::list`) each say how likely a token is, and a weight for each of them turns that into one chance. The weights belong to the model, so none is written into the code: every pass tells which token was right, and `fit` works them out at the end of an answer, each time half as much again is known. It learns apart for greedy and for drawn answers. Until 150 tokens are known, the drafter and the memory guess one after the other as before. So that this is not the case for long, `Session::practise` answers up to six questions of its own, each in both ways, the first time a model is loaded, for at most 12 s. The weights lie in `~/.magic/guessing`, one small file for each model and build of magic, and hold no text. `magic bench`, `guess` and `check` neither read nor write them. Wrong weights cost time, never the text.

**`Tape`** (`gpu/tape.rs`): the only place that knows how a shared shader takes its arguments. A model writes its layers with `input`, `mul`, `split`, `attn`; kernels that only one model has go through `go`.

**`Slots` and `Pass`** (`gpu/pass.rs`): which cache slot holds which position, and what a row may look at. All families use the same ones.

**`Lens` and `Eyes`** (`vision/`): a vision file is a description, not a program. `Lens` turns what the file says into steps, `Eyes` runs any such list of steps. The text model gets vectors with a number of rows and columns and never learns who made them. In a text a picture counts as known only if its key, made from the file's bytes, is the same: all picture tokens have the same id, so ids alone would take one picture for another.

## One answer, from request to text

1. `server` or `talk` reads the messages. Every connection has a thread of its own, up to 64; pictures are opened there, one at a time.
2. `chat` writes the messages the way the model's own template does and turns them into tokens. That needs only `Words`, not the GPU. After it the GPU belongs to whoever holds the lock on the `Session`, so answers are made one after another. What a person typed is never read as a control token.
3. `Decoder::read` compares them with the text the model already knows and with the parked ones. `choose` takes the one that saves the most reading, and has the present text parked first if 1024 or more of its tokens would be lost. Then it cuts back to where they differ and reads the rest, up to 512 rows per pass ("Reading a prompt" below). How much may be parked says `mem::parked`. A chat on the disk is taken if it saves 1024 tokens more than any text in memory; one that turns out broken is deleted and its text read anew.
4. Then in turns: guess a tree, check it in one pass, keep the branch the model says itself. The token after that branch comes free, so every pass yields at least one.
5. `voice` turns tokens into text, thoughts and tool calls, and the caller sends them on. In the server a second thread per answer (`attend`) owns the connection: it writes, breaks a long silence and notices a client that is gone. The decoder asks between passes if anybody still waits.

Steps of one turn run after each other: first the guesses, then the pass. The CPU threads (`mem::threads`, one core stays free) work inside a step: loading and interleaving weights, resizing pictures, and looking up the n-gram table of Qwen4 for every row.

## Chats on the disk

`model/kept.rs` keeps long chats (2048 tokens or more, without pictures) in `~/.magic/chats`, so a new start does not read them again. The server writes 2 seconds after an answer if nobody waits, and stops after the write in progress when a request comes.

- **One folder per chat**: `head` with the text and which slot holds which position, `rows<n>` with the caches slot by slot, one file per set of slots, and `<n>.snap` with the state of delta nets.
- **Only what is new is written.** Every slot of a file has a tag, the hash of the text up to its row. A row is written if its tag differs. That one rule covers a text that grew, was cut, moved on in a window, or whose last save was broken off.
- **The head comes last.** It is written new, brought to the disk and renamed. Before a row that the old head names is written over, that head is removed. So a process that is killed leaves the old chat, the new one, or none, never a mixed one.
- **The key** is a hash of the context, of the program and of path, length and time of the model files. After a new build the old chats fit no more and are the first to go when room is needed (`mem::disk`, setting `keep`).

## Reading a prompt

A pass that only reads text has up to `WIDE_ROWS` (512) rows; one that checks guesses has at most `MAX_ROWS` (64). `Model::widest` says how many the next pass may have, and `feed_while` cuts the prompt.

- **A wide pass is a chain that stays.** No trees, no answers but the last: the rest of the prompt that fits into 64 rows is read by an ordinary pass, and that one has the output head.
- **Layer by layer, blocks of 64 rows.** Matrices, norms and gates take all rows at once. Whatever looks at the text (attention, delta nets, n-grams, the index) runs block after block, each with a `Pass` of its own that counts the blocks before it as text. So these kernels know nothing of wide passes.
- **The same bits.** A row says the same in a pass of 512 as in one of 64. `a_prompt_read_without_answers_leaves_the_same` compares answers, drafts and states.
- **Experts get only their rows** (`crowd.comp`). In a narrow pass every expert that is needed calculates all rows. With 512 rows nearly all experts are needed, so the rows are gathered per expert, in batches of 16, and each batch is one run of the matrix.

## Matrices on the GPU

Most of a pass is reading weights (63% of a guessed Qwen4 pass, measured before the last change to the kernels), so the best possible time of a matrix is its bytes / 630 GB/s. What it takes to get near that:

- **Weights stay packed** as they are in the file and are unpacked in registers. 64 rows are interleaved word by word, so each lane reads its own row (`interleave` in `weights.rs`).
- **Three kernels.** `matmul_f16.comp` runs on the matrix cores. `matmul_wide.comp` does the same for passes of more than 64 rows, bit for bit, with more rows per workgroup and the address of each block of weights worked out once. `matmul.glsl` uses dot products. It does Q8_0 of the dense models, and Q4_K on a GPU without matrix cores or with a driver that spreads matrices in another way; `owner.comp` asks the driver at start. The other weight types, and Qwen4 as a whole, need the matrix cores.
- **One rule shares out the work** (`waves` and `Mat::teams` in `gpu/mat.rs`), for every matrix and weight type. A workgroup never leaves its compute unit, so it takes only 16 weight rows, and a matrix with few rows still reaches all 64 units. If that keeps fewer than 2400 subgroups busy, the subgroups of a workgroup share the columns.
- **The rule looks at the matrix only**, never at the number of rows in a pass. Otherwise sums would be rounded differently with and without guesses, and guessing could change the text.

**Experts that do not fit** (`Held` in `model/qwen4/`). `mem::experts` decides how many experts per layer the GPU holds; all others lie in cells in system memory. In every pass `route.comp` lists the experts the rows need, `hold.comp` finds a slot for each that is missing (the one used longest ago goes), and `swap.comp` brings them in. `matmul_f16.comp` gets the address of every expert from that list, so it neither knows nor cares where one lies, and the bits stay the same. Spare cells hold copies of experts on the GPU: one with a copy is thrown out without being written back. If a pass needs more than there are slots, the rest is read straight from system memory.

The measured times are in [DONE.md](DONE.md), section 6; what else was learned about the driver is in the skill `magic-kernel`.

## Where new things go

| New | Where | What else changes |
|---|---|---|
| Model family | A file in `model/` with `FAMILY`, implements `Model` | One line in `FAMILIES` |
| Vision file | A `Rule` in `vision/lens.rs` | Only what no earlier file needed: a step in `vision/steps.rs`. A text model that can see says so with `sees` in its `FAMILY` |
| Way to guess | A source in `guess/choose.rs`: what it says about each candidate, in `Seen::step` | `SOURCES` and `INPUTS` there. If it also has to guess before the chooser knows enough: `Guesser`, and an entry in the list of `Decoder::guess` |
| Shared kernel | Shader, a pipeline in `gpu/pipes.rs`, a method on `Tape` | Nothing in the models that do not use it |
| Weight type | If a `Kind` we have can hold its values exactly: a line in `Form::of` in `weights.rs`. Else a new `Kind`, and how to unpack it in `matmul_f16.comp` | A test against plain arithmetic in `weights.rs` or `gpu/tests.rs` |
| Chat format | `Style` in `chat.rs` | Nothing |
| Setting | One line in `ALL` in `settings.rs` | Where it is used |

## The mathematics

**Which guesses.** Let `p(v)` be the chance that guess `v` is reached. A pass that checks the set `S` yields on average

```text
E(S) = 1 + sum of p(v) over v in S
```

because every guess adds exactly one token when it is reached. A guess is never likelier than its parent, so taking the likeliest guess again and again gives a tree, and no tree of the same size has a larger sum. `the_likeliest_guesses_are_the_best_tree` compares it with every possible tree.

**How many.** With `T(n)` the measured time of a pass of `n` rows, guessing included, a pass checks

```text
the n with the largest   E(n) / T(n)
```

`T` is measured when the model is loaded, so the rule has no constant chosen by hand. Only whole batches of the matrix cores count as sizes.

This is known mathematics, and others use the same kind of rule for guessing. In theory two things are better: to weigh a pass against the speed of the whole answer (`E(n) - s * T(n)`, renewal rewards), and to correct the chances of a guesser that is too sure of itself. Both were measured (E37 in [RESEARCH.md](RESEARCH.md)) and gave nothing beyond noise, so they are not in the engine.
