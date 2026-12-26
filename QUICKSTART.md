# Quick start

Needs a 64-bit Windows PC, Rust, and a GPU with a current Vulkan 1.3 driver. Nothing else. Qwen4 and its pictures also need a GPU with matrix cores (`VK_KHR_cooperative_matrix`, 16x16); measured so far on a Radeon AI PRO R9700 only.

```powershell
cargo install --path . --bin magic --locked
```

Put `.gguf` files in `~/models`, or in folders inside it, then:

```powershell
magic
```

That picks the first model it can run and starts a server at `http://127.0.0.1:8111/v1`. Any OpenAI client works with that base URL and any API key.

```powershell
magic models
magic chat qwen3-0.6b
magic run qwen3-0.6b "Why is the sky blue?"
magic serve qwen3-0.6b --port 9000
magic bench qwen3-0.6b
magic bench qwen3-0.6b work
magic bench qwen3-0.6b long book.txt
```

`magic bench` compares plain and guessed answers in several rounds, on free chat, on prompts with thinking, on a long context and on text that copies (`magic bench <model> free`, `thinking`, `long`, `code` or `picture` runs one of them). For the four models of the goal table it ends with how far free chat is from the goal.

`work` gives the speed a coding agent such as opencode sees: 40,000 tokens of code to read, then long answers with much thinking. The last one shows how reading and writing slow down as a chat gets longer.

In `magic chat` Enter sends, and Enter stops an answer that is being written. Several lines pasted at once are one message. `/new` starts over, `/bye` ends.

## Settings that stay

Every option can stand in a file `magic.ini`, so nobody has to type it again:

```ini
# lines like this one are remarks
model  = glimmer
models = D:\models
port   = 8111
ctx    = max
```

`magic help` lists all of them. `magic` uses the file in the current folder, otherwise the one in your home folder (`C:\Users\<you>\magic.ini`), and says which one it read. `--config <file>` names another. An option on the command line counts more than the file, and a mistake in the file is an error with its line number.

`temp`, `max` and `think` also hold for the server, for requests that do not say anything else. `think` is `no`, `low`, `medium`, `high`, `xhigh`, or `yes` for what the model's makers use.

`progress = yes` helps with clients that show nothing while a long prompt is read: after 5 seconds a stream then says how far the reading is, as a thought that is no part of the answer (`no`).

`keep` is how many GB of long chats the server keeps on the disk (`30`), so that a chat of yesterday goes on without being read again. They lie in `.magic\chats` in your home folder, **with their text in plain form, not encrypted**; the oldest go first when the room is used up. `keep = 0` keeps none and leaves those already there; delete the folder while magic is not running to be rid of them. Chats with pictures are not kept, and a new version of magic reads each chat once more.

The first time a model is loaded, magic answers a few questions of its own (up to 12 seconds) to learn how to guess that model, and it goes on learning while you use it. What it learns are a few hundred numbers in `.magic\guessing` in your home folder, no text. They change the speed, never the answers. Delete the folder and it learns anew.

## Coding with it

```powershell
magic serve qwen4
```

Give your editor or agent an "OpenAI compatible" provider with:

| Setting | Value |
|---|---|
| Base URL | `http://127.0.0.1:8111/v1` |
| API key | anything, e.g. `x` |
| Model | any name; the loaded model answers |
| Context | 200000 tokens, or what the model knows if that is less. What does not fit on the GPU stays in system RAM: 1.4 GB with Qwen4, 3.3 GB with RVN. A larger number, e.g. `--ctx 262144`, works too. `--ctx max` takes only what fits on the GPU, which is less for these two. Text quality was compared up to 27000 tokens with Qwen4 and 12000 with RVN |

Tools (function calling), streaming and thoughts work with Qwen4 and with `qwen35` models such as RVN. The other models answer 400 to a request with tools, so an agent cannot use them yet; name the model as above. Leave the temperature alone: the server uses what the model's makers wrote into the file.

### opencode

Its own instructions take about 8700 tokens. The usual context is enough:

```powershell
magic serve qwen4
```

In `~/.config/opencode/opencode.json` (tried with opencode 2.5.1):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "magic": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "magic",
      "options": { "baseURL": "http://127.0.0.1:8111/v1", "apiKey": "x" },
      "models": {
        "qwen4": {
          "name": "Qwen4",
          "reasoning": true,
          "tool_call": true,
          "attachment": true,
          "limit": { "context": 131072, "output": 16384 }
        }
      }
    }
  },
  "model": "magic/qwen4",
  "small_model": "magic/qwen4"
}
```

`context` must not be larger than the context the server prints when it starts. `small_model` lets opencode make its titles here as well.

## API

| Endpoint | Notes |
|---|---|
| `POST /v1/chat/completions` | `messages`, `tools`, `tool_choice` (`auto` or `none`), `stream`, `max_tokens`, `temperature`, `top_k`, `top_p`, `min_p`, `seed`, `stop`, `reasoning_effort`, `parallel_tool_calls`, `stream_options`, `timings_per_token` |
| `POST /v1/completions` | the same with `prompt` |
| `GET /v1/models`, `GET /health` | the model with its context length and its thinking efforts |
| `GET /metrics` | tokens, seconds, speeds and waiting requests for Prometheus, by the names of llama.cpp; answers while an answer is being written |

- Sampling defaults come from the model file (Qwen4: temperature 1, `top_k` 20, `top_p` 0.95). A file without them gets temperature 0, the most likely token.
- Describe your tools. Without a description the model may answer from memory instead of calling one.
- Requests run one after another. The unchanged start of a chat is reused. When another chat or a sub-agent comes in between, a long chat (1024 tokens or more) is set aside in system memory and taken up again later without reading it anew. The copies use at most half of the memory that is free; the oldest go first.
- A stream starts at once, also while another answer is being made. When there is nothing to send for 5 seconds (a queue, a long prompt, a whole file inside a tool call), it sends a comment line, which clients skip, so that nobody takes the connection for dead.
- A client that hangs up stops its answer, also while its prompt is being read.
- `GET /health` answers 200, or 503 when the last answer failed in the engine or the engine has crashed.
- There is no password. The server listens on this PC only unless you pass `--host`.
- What the engine cannot do yet is refused with status 400 instead of being ignored: `response_format` other than text, `n` above 1, `logprobs`, `logit_bias`, the penalties, and a `tool_choice` that forces a call. So is a value of the wrong type, such as `"temperature": "0.5"`; `param` in the error names the setting.
- A prompt that does not fit gets the error code `context_length_exceeded`, which many agents know: they then shorten the conversation.

### Pictures

Qwen4 can see. Its vision file (`*mmproj*.gguf`) goes into the same folder; `magic` finds it and says `it can see pictures`. Send pictures as OpenAI clients do, with the file inside the address:

```python
import base64
picture = base64.b64encode(open("invoice.png", "rb").read()).decode()
r = api.chat.completions.create(model="any", messages=[{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + picture}},
    {"type": "text", "text": "What is the total?"}]}])
```

- PNG, JPEG, GIF, BMP and WebP. A file that is cut off or is not a picture gets the error code `invalid_image`.
- Only `data:` addresses. The server fetches nothing from the web and opens no files.
- A picture takes one token for each 32 x 32 pixels, 8 to 2116 in all; larger ones are made smaller. A picture that was in the chat before is not read again.
- Pictures belong in messages of the user and in answers of tools. The other models cannot see yet and answer 400.

### How long the model thinks

`reasoning_effort` takes `none`, `minimal`, `low`, `medium`, `high`, `xhigh` and `max`. `"reasoning": {"effort": ...}` and `"chat_template_kwargs": {"enable_thinking": false}` work as well. Models know different steps, and a step they do not know becomes the next one up:

| Asked for | Glimmer | Qwen4 | `qwen35` | Qwen3 |
|---|---|---|---|---|
| `none`, `minimal` | no thoughts | no thoughts | no thoughts | no thoughts |
| `low` | strength 8 | low | low | thinks |
| `medium` | strength 32 | high | medium | thinks |
| `high` | strength 256 | high | xhigh | thinks |
| `xhigh`, `max` | strength 512 | xhigh | xhigh | thinks |
| nothing | strength 512 | high | xhigh | thinks |

The thoughts come in `reasoning_content`, apart from the answer in `content`. Send them back with the earlier messages: Glimmer, Qwen4 and `qwen35` want to see them, and the engine then has less to read again.

```python
from openai import OpenAI
api = OpenAI(base_url="http://127.0.0.1:8111/v1", api_key="x")
r = api.chat.completions.create(model="any", reasoning_effort="low",
                                messages=[{"role": "user", "content": "Why is the sky blue?"}])
print(r.choices[0].message.reasoning_content)
print(r.choices[0].message.content)
print(r.usage.completion_tokens_details.reasoning_tokens, r.timings["predicted_per_second"])
```

### Speeds

Every answer has `timings`, by the names llama.cpp uses. In a stream they come with the last event; with `"timings_per_token": true` every event has the speed so far.

| Field | Meaning |
|---|---|
| `predicted_per_second` | tokens per second of the answer, thoughts included |
| `prompt_per_second` | tokens per second of reading the prompt |
| `prompt_ms`, `predicted_ms` | time of both |
| `prompt_n`, `cache_n` | prompt tokens that were read, and those still known from before |
| `predicted_n` | tokens made |
| `tokens_per_pass` | tokens per GPU pass, only in this engine |

`usage` has the counts by OpenAI's names, with `cached_tokens` and `reasoning_tokens`. A stream sends it when `"stream_options": {"include_usage": true}` is set.

## Works today

| Architecture | Weights | Speed for one chat (measured) |
|---|---|---|
| `qwen3` | Q8_0 | 0.6B: 774 tok/s free chat, 1584 tok/s code edit |
| `qwen4exp` | Q4_K_M | Qwen4-35B-A3B: 187 tok/s free chat, 228 tok/s code edit. Reads a prompt at up to about 4000 tok/s. Still writes 87 tok/s without guesses at 128,000 tokens |
| `qwen4exp` | Q2_0 | Qwen3.8-Flash-Next 125B (66 GB, needs 64 GB of RAM): 73 to 77 tok/s free chat. No pictures |
| `qwen35` | Q4_K_M, Q6_K | RVN 27B (Q4_K_M): 85 tok/s free chat, 171 tok/s code edit, with the layer that guesses inside its file. Qwen3.8-27B (Q6_K): 68 tok/s free chat. They read a prompt at about 1400 tok/s. No pictures yet; a system message is allowed at the start only |
| `muse-glimmer` | Q4_K | 30B: 80 tok/s free chat, 213 tok/s code edit, with its DFlash file |

Put a `dflash-*.gguf` file next to its model and it is used by itself. It changes the speed, never the text.

Qwen4 comes in two files; keep both in the same folder. Its n-gram table (11.5 GB) stays in system RAM that is free anyway.

`magic models` says what is missing for every other file.
