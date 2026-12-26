# magic-engine

Runs GGUF language models on one PC, with the GPU and the CPU working together. Plain Rust and Vulkan; no Python and no llama.cpp at run time.

The GPU runs the exact model. Before each pass the engine guesses what comes next, from a small drafter on the GPU or from earlier text on the CPU, and the pass checks all guesses at once. Only tokens that the exact model picks itself are kept, so guessing changes the speed and never the text.

```powershell
cargo install --path . --bin magic --locked
magic
```

That starts an OpenAI-compatible server at `http://127.0.0.1:8111/v1` with the first model it can run.

## How fast

One chat, free text, tok/s, measured on one PC (Radeon AI PRO R9700 32 GB, Ryzen 7 9700X, 64 GB of RAM) in December 2026. Both engines read the same files and prompts, and llama.cpp guesses too, at its best setting:

| Model | llama.cpp | llama.cpp, guessing | magic | |
|---|---|---|---|---|
| Muse Glimmer 1.5 30B Q4_K_XL | 37.6 | 52.1 | **92.4** | 1.8x |
| RVN 27B Q4_K_M | 34.5 | 56.8 | **91.2** | 1.6x |
| Qwen3.8-27B Q6_K | 26.4 | 48.5 | **78.2** | 1.6x |
| Qwen4-35B-A3B Q4_K_M | 116.9 | 129.5 | **201.7** | 1.55x |

Guessing changed none of these texts. The goal is 5x the speed of llama.cpp without guessing; so far it is 1.7x to 3x. [DONE.md](DONE.md) says how each number was measured.

Tested only on this PC, on Windows. Tools, pictures and what else each model can do are in [QUICKSTART.md](QUICKSTART.md).

## Where to read on

| Read | For |
|---|---|
| [QUICKSTART.md](QUICKSTART.md) | Install, coding with it, API, which models work and how fast |
| [DESIGN.md](DESIGN.md) | How the engine is built, where new things go, the mathematics |
| [AGENTS.md](AGENTS.md) | The goal, the rules, where things are |
| [TODO.md](TODO.md) | What is open |
| [DONE.md](DONE.md) | What was built, with every measured number |
| [RESEARCH.md](RESEARCH.md) | What was tried, what worked, what is closed |
| [archive/](archive/README.md) | Older programs that the engine does not use |
