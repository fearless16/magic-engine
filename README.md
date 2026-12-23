# magic-engine

Runs GGUF language models on one PC, with the GPU and the CPU working together. Plain Rust and Vulkan; no Python and no llama.cpp at run time.

The GPU runs the exact model. Before each pass the engine guesses what comes next, from a small drafter on the GPU or from earlier text on the CPU, and the pass checks all guesses at once. Only tokens that the exact model picks itself are kept, so guessing changes the speed and never the text.

```powershell
cargo install --path . --bin magic --locked
magic
```

That starts an OpenAI-compatible server at `http://127.0.0.1:8111/v1` with the first model it can run.

| Read | For |
|---|---|
| [QUICKSTART.md](QUICKSTART.md) | Install, coding with it, API, which models work and how fast |
| [DESIGN.md](DESIGN.md) | How the engine is built, where new things go, the mathematics |
| [AGENTS.md](AGENTS.md) | The goal, the rules, where things are |
| [TODO.md](TODO.md) | The plan, with every measured number |
| [RESEARCH.md](RESEARCH.md) | What was tried, what worked, what is closed |
| [archive/](archive/README.md) | Older programs that the engine does not use |
