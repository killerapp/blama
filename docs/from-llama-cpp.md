# Coming from llama.cpp

> **Alpha software, without any warranty.** llama.cpp is mature and runs far more models on far more computers. Keep it installed. See the [disclaimer](../DISCLAIMER.md).

If you run Muse Glimmer with llama-server, blama can take its place. It reads the same GGUF files, picture file, drafter and LoRA, and answers the same API. For [any other model](status.md#models), stay with llama.cpp.

## The same command

```sh
llama-server -m glimmer.gguf --mmproj mmproj.gguf -c 32768 --port 8000 -ngl 99 --jinja
blama        -m glimmer.gguf --mmproj mmproj.gguf -c 32768 --port 8000 --cuda  --jinja
```

Your apps keep their address and don't notice.

## Options

| llama-server | blama | |
|---|---|---|
| `-m`, `--mmproj`, `--lora`, `--image-max-tokens`, `--top-k`, `--top-p`, `--seed`, `--cache-ram` | the same | |
| `-c`, `--ctx-size` | the same, or `--ctx` | room for each conversation, which grows when it has to. llama-server may share it out among slots |
| `--port` | the same, or `--serve` | there is no usual port: without one, blama doesn't start a server |
| `--host` | only `127.0.0.1` | blama never answers other computers |
| `-ngl 99` | `--cuda`, or `--gpu` for Vulkan | `--cuda` puts the whole model on the card |
| `-np`, `--parallel` | the same, or `--at-once` | with `--cuda`, 1 unless you say otherwise |
| `-md`, `--spec-draft-model` | the same, or `--drafter` | Glimmer's DFlash 2 drafter, without `--spec-type` |
| `--spec-draft-n-max` | the same, or `--guesses` | |
| `--temp` | the same, or `-t` | |
| `-t`, `--threads` | none | **in blama, `-t` is the temperature.** Take it out of your command |
| `--jinja` | accepted, changes nothing | Glimmer's chat format and tool calls are built in |
| `-fa`, `-ctk`, `-ctv`, `-b`, `-ub`, `-a`, `--api-key`, `-hf` | none | blama stops and names the option it doesn't know |

## The API

Chats, plain completions, Anthropic's messages, tokenizing, `/health`, `/props`, `/slots` and `/metrics` have the shapes of llama-server's. [The API](api.md) lists every route. These differ:

- `min_p` and the penalties are ignored, and `top_k` stops at 64.
- Embeddings, reranking and the Responses API are missing.
- Thinking starts at the effort `low`, where Glimmer's own template starts at `xhigh`. Set `reasoning_effort` in a request or `--effort` at the start.
- Replies are worded differently, as between any two engines that round differently.

## Behind llama-swap

Change the `cmd` and keep the rest:

```yaml
models:
  glimmer:
    cmd: /path/to/blama -m /path/to/glimmer.gguf --port ${PORT} --cuda -c 32768
```

## What you gain, and what you give up

On one RTX 4090, blama read prompts 1.5 to 1.9 times as fast as llama.cpp build b13678 and wrote 5 to 15% faster. That is [one run each](status.md#speed), so try your own prompts. You give up everything a mature project has: other models, other cards, Macs, years of testing, and people who can help.

llama.cpp is MIT licensed. blama follows its file format, tokenizer rules and arithmetic, and wouldn't exist without it.
