# What works

> **Alpha software, without any warranty.** Working here means that somebody saw it work, not that it always will. See the [disclaimer](../DISCLAIMER.md).

## Models

| Model | Status |
|---|---|
| Muse Glimmer 1.5, Meta's INT4 file | Works with Ichor. This is what blama is made for |
| The same with a LoRA on top, such as an uncensored one | Works with Ichor |
| Muse Glimmer 1.0 | Loads, tested far less |
| Small Llama-style models, such as SmolLM2 | Work on the processor and through Vulkan, not with Ichor |
| Everything else | Doesn't work: Llama 3.1 and later, mixture-of-experts models, and most families llama.cpp knows |

## Systems

| System | Status |
|---|---|
| Windows with an RTX 4090 | Where all measurements on a card were made |
| Linux | Builds and passes its tests. Ichor hasn't been tried on a real card there |
| Other NVIDIA cards, RTX 30 and newer | Should work, not tried |
| AMD and Intel cards | Through Vulkan only, not tried |
| Mac | Not supported. [Pull requests are welcome](../CONTRIBUTING.md#a-mac-version) |

## Abilities

All of these were seen on an RTX 4090 with Muse Glimmer 1.5 on 25 or 26 December 2026. "Checked without a card" means that tests on tiny random models cover it too, and anyone can [run those](testing.md).

| Ability | Checked without a card |
|---|---|
| Chatting, with thinking, streamed or whole | yes |
| Pictures (PNG there; JPEG, GIF, WebP and BMP are read too) | yes, PNG |
| Videos, without their sound | yes |
| Tool calls, several at once | yes |
| Replies in a JSON schema or a grammar | yes |
| Going back to an earlier chat without reading it again | yes |
| Several people at once: two gain speed, more don't yet | yes |
| Guessing ahead with Glimmer's drafter | yes |
| Requests as OpenAI and as Anthropic have them | yes |

These are newer. They are checked without a card, and nobody has tried them on one yet: OpenAI's Responses, `min_p` and the penalties, `logprobs`, `--api-key`, `--alias`, and starting blama with a whole llama-server command.

## Speed

Ichor writes its programs as PTX, NVIDIA's portable assembly, which the graphics driver turns into machine code. The layout of its main multiplication step follows [ninfer](https://github.com/JGamboa/ninfer-4090-windows) (Apache License 2.0, in [LICENSE-ninfer](../LICENSE-ninfer)).

Tokens a second on one RTX 4090 with Glimmer 1.5 and its drafter, one run each in one session on 25 December 2026. blama was build `d34d20c` with `--cuda`, llama.cpp was build b13678 with CUDA and the same drafter.

| Prompt | Reading, blama | Reading, llama.cpp | Writing, blama | Writing, llama.cpp |
|---|---|---|---|---|
| 790 tokens | 5,437 | 2,848 | 309 | 268 |
| 3,959 tokens | 5,592 | 3,456 | 130 | 113 |
| 11,694 tokens | 5,250 | 3,516 | 262 | 249 |

Read these with care. llama.cpp kept its conversation memory in 8 bits, and newer builds or other settings may be faster. The two word their replies differently, and some words are easier to guess, so writing speed is partly luck. Nobody else has repeated this.

## What doesn't work

- Sound. Glimmer has no part that hears.
- Pictures and videos that a request only links to. Send them inside the request.
- Embeddings and reranking are missing, and so are llama.cpp's rarer ways to choose tokens, such as `dry` and `xtc`.
- Conversations past about 64,000 tokens haven't been tried on a card.
- The model's own chat template isn't run. The one for Glimmer is built in.
