# Coming from llama.cpp

> **Alpha software, without any warranty.** llama.cpp is mature and runs far more models on far more computers. Keep it installed. See the [disclaimer](../DISCLAIMER.md).

If you run Muse Glimmer with llama-server, blama can take its place. It reads the same GGUF files, picture file, drafter and LoRA, and answers the same API. For [any other model](status.md#models), and for cards [without Ichor](status.md#cards), stay with llama.cpp. The Vulkan engine named below isn't supported.

## The same command

Change the first word and keep the rest:

```sh
llama-server -m glimmer.gguf --mmproj mmproj.gguf -c 32768 --port 8000 -ngl 99 -fa on -b 2048 -t 8 --jinja
blama        -m glimmer.gguf --mmproj mmproj.gguf -c 32768 --port 8000 -ngl 99 -fa on -b 2048 -t 8 --jinja
```

Your apps keep their address and don't notice. When it starts, blama names the options that change nothing for it. It stops at an option that would change the replies, or who gets them, and that it can't do.

## Options

| llama-server | blama |
|---|---|
| `-m`, `--mmproj`, `--lora`, `--lora-scaled`, `--image-max-tokens`, `--cache-ram`, `--port` | the same. Without a port or a prompt, `-m` starts a server at 8080 |
| `--temp`, `--top-k`, `--top-p`, `--min-p`, `--seed`, `--repeat-penalty`, `--repeat-last-n`, `--presence-penalty`, `--frequency-penalty`, `-n` | the same: what counts where a request says nothing. Without them it is what the model's file says (`general.sampling.temp` and so on), and then llama-server's defaults, such as a temperature of 0.8 and another seed each time |
| `--alias`, `--api-key`, `--api-key-file`, `--reasoning-effort` | the same. Without the last, Glimmer thinks at `xhigh`, as in its own template |
| `-ngl 99`, `-ngl all`, `-ngl auto` | the card does everything: with Ichor where it can, else through Vulkan. Without a card, the processor does, and blama says so. `--cuda` and `--gpu` choose for yourself, and `--gpu-layers N` always means Vulkan |
| `-ngl 20`, fewer than the model has | that many layers go on the card, through Vulkan. `-ngl 0` is the processor |
| `-c`, `--ctx-size` | room for each conversation, which grows when it has to. llama-server may share it out among slots |
| `--host` | only `127.0.0.1`. blama never answers other computers |
| `-np`, `--parallel` | the same with `--cuda`, 1 unless you say otherwise |
| `-md`, `--spec-draft-n-max` | the same, for Glimmer's DFlash 2 drafter. `--spec-type` changes nothing |
| `-t 8`, `--threads` | changes nothing for a server: blama picks its threads itself. **With `-p`, or with a decimal point, `-t` is the temperature** |
| `--jinja`, `--chat-template-kwargs` | Glimmer's chat format and tool calls are built in. Of the second, `reasoning_effort` and `enable_thinking` count |
| `-fa`, `-ctk`, `-ctv`, `-b`, `-ub`, `--no-mmap`, `--mlock`, `--cache-reuse`, `--metrics`, `--slots`, `--no-webui`, the ones about logs and threads | accepted, and change nothing |
| `-hf`, `--chat-template`, `--samplers`, `--reasoning-budget`, `--ssl-key-file`, `--embeddings` and whatever else isn't here | blama stops and names it |

Without `-ngl`, `--gpu` or `--cuda`, blama uses the processor, where llama-server uses a card if there is one.

This was tried once on an RTX 4090, on 27 December 2026. blama got a command that had been running Muse Glimmer 1.5 with llama-server behind llama-swap, with a drafter, pictures and `-c 196608`. Only the program was changed, and a name, a key, `--metrics` and `--slots` were added. It started with Ichor and passed the same 18 checks as llama-server b13729: chats, streaming, tools, a JSON schema, Responses, Anthropic's messages, a picture, `logprobs` and more. blama used about 1 GB more of the card, 21.2 GB with other programs. That command kept llama-server's picture part off the card, and blama puts its own there. No long conversation was tried, so it isn't known whether one that fills such a context fits. [`tools/dropin.py`](../tools/dropin.py) repeats this with your own command.

### When nobody names a temperature or an effort

Both programs then do the same. Later on 27 December, build `a947221` and llama-server b13729 ran next to each other on that RTX 4090 with Glimmer 1.5, started with the same command:

- Both took a temperature of 1.0, `top_k` 64, `top_p` 0.95 and `min_p` 0.05, and laid out the prompt alike, with the thinking effort `xhigh`.
- Asked 400 times for the next word, they drew different ones as often as chance alone would have it: 6.7% apart, where two runs of one program would typically be 7.0% apart. At a temperature of 0.8 and of 1.5 it was the same.
- The same seed gave the same reply every time, and no seed gave another one each time.

Thinking longer costs time. These are the tokens and seconds of whole replies at temperature 0, one try each. All of the answers were right, at `low` too:

| Question | blama, `low` | blama, `xhigh` | llama-server, `low` | llama-server, `xhigh` |
|---|---|---|---|---|
| The capital of France | 20, 0.2 s | 324, 1.8 s | 20, 0.3 s | 388, 2.9 s |
| How long a train ride takes | 172, 0.7 s | 506, 2.4 s | 172, 0.9 s | 505, 3.3 s |
| Counting multiples of 3 or 5 | 420, 1.6 s | 923, 3.7 s | 401, 1.8 s | 988, 5.7 s |

For short, quick answers, start blama with `--reasoning-effort low`. [`tools/usual.py`](../tools/usual.py) repeats all of this.

## The API

Chats, OpenAI's Responses, plain completions, Anthropic's messages, tokenizing, `/health`, `/props`, `/slots` and `/metrics` have the shapes of llama-server's. So do `min_p`, the penalties and `logprobs`. [The API](api.md) lists every route. These differ:

- `top_k` stops at 64, also for 0, and the penalties look at the 64 likeliest tokens.
- `dry`, `xtc`, `typical_p`, `mirostat`, `logit_bias` and other ways to choose tokens are ignored.
- Embeddings, reranking, filling in code (`/infill`), the web page and loading other models are missing.
- Some fields are missing: the second list, `models`, in `/v1/models`, which apps made for Ollama read, and sizes in the first; `chat_template_caps` and many settings in `/props`; some counters in `/metrics`; and `system_fingerprint` in replies.
- `--no-mmproj-offload` changes nothing: with Ichor, the card looks at pictures.
- A broken request is refused with 400 too, but the reason is less exact.
- Replies are worded differently, as between any two engines that round differently.

## Behind llama-swap

Change the `cmd` and keep the rest:

```yaml
models:
  glimmer:
    cmd: /path/to/blama -m /path/to/glimmer.gguf --port ${PORT} -ngl 99 -c 32768
```

## What you gain, and what you give up

On one RTX 4090, blama read prompts 1.5 to 1.9 times as fast as llama.cpp build b13729 and wrote 1.2 to 1.5 times as fast at temperature 0, and 1.2 to 1.3 times at Glimmer's own 1.0. That is [a few runs on one computer](status.md#speed), so try your own prompts. You give up everything a mature project has: other models, other cards, Macs, years of testing, and people who can help.

llama.cpp is MIT licensed. blama follows its file format, tokenizer rules and arithmetic, and wouldn't exist without it.
