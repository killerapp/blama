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

All of these were seen on an RTX 4090 with Muse Glimmer 1.5 between 25 and 27 December 2026. "Checked without a card" means that tests on tiny random models cover it too, and anyone can [run those](testing.md).

| Ability | Checked without a card |
|---|---|
| Chatting, with thinking, streamed or whole | yes |
| Pictures (PNG there; JPEG, GIF, WebP and BMP are read too) | yes, PNG |
| Videos, without their sound | yes |
| Tool calls, several at once | yes |
| Replies in a JSON schema or a grammar | yes |
| Going back to an earlier chat without reading it again | yes |
| Several people at once, up to four tried | yes |
| Guessing ahead with Glimmer's drafter | yes |
| Requests as OpenAI and as Anthropic have them | yes |

These are newer. They are checked without a card, and were tried once on an RTX 4090, on 27 December 2026: OpenAI's Responses, `min_p` and the penalties, `logprobs`, `--api-key`, `--alias`, and [starting blama with a whole llama-server command](from-llama-cpp.md#options).

## Speed

Ichor writes its programs as PTX, NVIDIA's portable assembly, which the graphics driver turns into machine code. The layout of its main multiplication step follows [ninfer](https://github.com/JGamboa/ninfer-4090-windows) (Apache License 2.0, in [LICENSE-ninfer](../LICENSE-ninfer)).

Tokens a second on one RTX 4090 with Glimmer 1.5 and its drafter, from six runs on 27 December 2026 with nothing else at work: three with each engine going first, and the middle of the two medians. blama was build `72bc69a` with `--cuda`, llama.cpp was build b13729 with CUDA and the same drafter. llama.cpp kept its conversation memory in 16 bits.

| Reading a prompt | blama | llama.cpp |
|---|---|---|
| about 800 tokens | 5,202 | 2,759 |
| about 4,000 tokens | 5,375 | 3,382 |
| about 12,000 tokens | 5,280 | 3,498 |

| Writing | blama | llama.cpp |
|---|---|---|
| code | 180 | 133 |
| a story | 99 | 66 |
| an explanation | 129 | 91 |
| a table | 306 | 247 |

One person got 162 tokens a second here (llama.cpp 124), two asking at once got 173 together (llama.cpp 121), and four got 263 (llama.cpp 204). They asked different things, so these say nothing about how much a third and fourth person add.

Read these with care. llama.cpp kept 9 to 16 processor cores busy while reading, and its log doesn't say whether all of its work ran on the card, so it might be faster set up differently. Other builds or settings may be faster. The two word their replies differently, and some words are easier to guess, so writing speed is partly luck. Nobody else has repeated this. [`tools/sides/measured.csv`](../tools/sides/measured.csv) has every result with its range, also those where blama isn't ahead.

## What doesn't work

- Sound. Glimmer has no part that hears.
- Pictures and videos that a request only links to. Send them inside the request.
- Embeddings and reranking are missing, and so are llama.cpp's rarer ways to choose tokens, such as `dry` and `xtc`.
- Conversations past about 64,000 tokens haven't been tried on a card.
- The model's own chat template isn't run. The one for Glimmer is built in.
