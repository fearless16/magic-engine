# Archive

Programs the engine (`src/bin/magic`) does not use. They are kept whole and still build, but nobody develops them. New work does not go here.

## cpu-storage-engine (archived 2026-12-23)

A package of its own, with the same paths inside as it had in the main folder.

| Path | What |
|---|---|
| `src/main.rs`, `src/{inference,layers,loader,model,ops,storage,trace}` | The first engine: runs a model on the CPU and streams weights from the SSD |
| `src/bin/research/` | The CPU experiments E1 to E33. Results are in [RESEARCH.md](../RESEARCH.md) |
| `src/bin/gguf_probe.rs` | Prints what is in a GGUF file |
| `README.md`, `arch.md`, `SPECULATIVE_DECODING.md`, `scripts/`, `tests/` | Its documents, scripts and tests |

`src/loader/gguf.rs`, `src/tensor` and `src/tokenizer.rs` are copies from the day of the move, because the engine goes on changing its own.

Build and test, in Git Bash from the main folder:

```bash
cd archive/cpu-storage-engine && cargo test --release
```

The experiments read `target/research-cache` of the main folder, so start them from there:

```bash
CARGO_TARGET_DIR=target/research cargo build --release --bin research --manifest-path archive/cpu-storage-engine/Cargo.toml
```

`README.md`, `arch.md`, `src/ops/softmax.rs` and `src/ops/rope.rs` in that folder are the test text of E1 to E6, E21 and M1. Changing them shifts those numbers.
