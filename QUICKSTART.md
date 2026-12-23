# Quick start

Needs a 64-bit Windows PC, Rust, and a GPU with a current Vulkan 1.3 driver. Nothing else.

```powershell
cargo install --path . --bin magic --locked
```

Put `.gguf` files in `~/models`, then:

```powershell
magic
```

That picks the first model it can run and starts a server at `http://127.0.0.1:8111/v1`. Any OpenAI client works with that base URL and any API key.

```powershell
magic models
magic run qwen3-0.6b "Why is the sky blue?"
magic serve qwen3-0.6b --port 9000
magic bench qwen3-0.6b
```

## API

| Endpoint | Notes |
|---|---|
| `POST /v1/chat/completions` | `messages`, `stream`, `max_tokens`, `temperature`, `seed`, `stop` |
| `POST /v1/completions` | the same with `prompt` |
| `GET /v1/models`, `GET /health` | |

- `temperature` defaults to 0 (most likely token). `top_p`, `top_k` and tools are ignored for now.
- Turn thinking off with `"chat_template_kwargs": {"enable_thinking": false}`.
- Every answer carries `timings`: tokens per second and tokens per GPU pass.
- Requests run one after another. The unchanged start of a chat is reused.
- There is no password. The server listens on this PC only unless you pass `--host`.
- Thoughts of the model come as `<think>...</think>` before the answer.

## Works today

| Architecture | Weights | Speed for one chat (measured) |
|---|---|---|
| `qwen3` | Q8_0 | 0.6B: 706 tok/s |
| `qwen4exp` | Q4_K_M | Qwen4-35B-A3B: 172 tok/s free chat, 203 tok/s code edit, up to 2048 tokens of context |
| `muse-glimmer` | Q4_K | 30B: 71 tok/s free chat, 178 tok/s code edit, with its DFlash file |

Put a `dflash-*.gguf` file next to its model and it is used by itself. It changes the speed, never the text.

Qwen4 comes in two files; keep both in the same folder. Its n-gram table (11.5 GB) stays in system RAM that is free anyway.

`magic models` says what is missing for every other file.
