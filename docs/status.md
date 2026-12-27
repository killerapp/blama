# What works

> **Alpha software, without any warranty.** Working here means that somebody saw it work, not that it always will. See the [disclaimer](../DISCLAIMER.md).

## Models

| Model | Status |
|---|---|
| Muse Glimmer 1.5, Meta's INT4 file | Works with Ichor. This is what blama is made for |
| The same with a LoRA on top, such as an uncensored one | Works with Ichor |
| Muse Glimmer 1.0 | Loads, tested far less |
| Small Llama-style models, such as SmolLM2 | Work on the processor, not with Ichor. Good for tests; to use such models, take llama.cpp |
| Everything else | Doesn't work: Llama 3.1 and later, mixture-of-experts models, and most families llama.cpp knows |

## One small model of each family

Tried on 27 December 2026 with build `4b2d9d1`, on four processor cores without a graphics card, each file in the form Docker publishes it (`ai/…` on Docker Hub).

| Model | Family | What happened |
|---|---|---|
| SmolLM2 135M, Q4_K_M | Llama | Runs on the processor, about 38 tokens a second. It got the capital of France right and a sum wrong. Not with Ichor |
| Llama 3.2 1B, Q8_0 | Llama | Refused: `text splitter llama-bpe` |
| Qwen3 0.6B, Q4_K_M | Qwen | Refused: `model family qwen3`. Qwen 4 is being built |
| Gemma 3 270M, F16 | Gemma | Refused: `model family gemma3` |
| Nemotron 3 Nano 4B | Nemotron | Not in blama yet. [A change that isn't merged](https://github.com/killerapp/blama/pull/45) (build `9cd560f`) ran it with Ichor on the RTX 4090: ten short questions right, writing about 90 tokens a second against llama.cpp's 220 |

Glimmer has no small model. Its 30B is the one measured below, on the card.

## Cards

blama supports NVIDIA cards through CUDA, and is to support Macs through [an engine like MLX](../CONTRIBUTING.md#a-mac-version). For other cards and other models, use [llama.cpp](https://github.com/ggml-org/llama.cpp).

Only the first row was tried. The others are what the code and NVIDIA's documents let us expect.

| Card | With Glimmer 1.5 |
|---|---|
| RTX 4090 (24 GB) | **Tested.** With the drafter and pictures, the whole card peaked at 18 to 20 GB |
| RTX 3090 and 3090 Ti (24 GB), RTX 5090 (32 GB) | Should work with Ichor. Speeds will differ |
| RTX A5000 and A6000, RTX 4500, 5000 and 6000 Ada, RTX PRO 4000 Blackwell and up (24 GB or more) | Should work with Ichor |
| RTX 30, 40 and 50 with 16 GB or less | Too small. Ichor needs the whole model on the card, and its file alone has 15.7 GB |
| RTX 20 and older | Not supported. Ichor needs a compute capability of 8.0 |
| AMD and Intel | Not supported |

blama's older Vulkan engine is still in the program, and steps in where Ichor can't run. It isn't supported: nobody promises that it works on your card, or that it stays.

On 27 December 2026, `ptxas` 13.5, NVIDIA's assembler, took all 150 programs that the tests write down, for RTX 30, 40 and 50 (`sm_86`, `sm_89` and `sm_120`). For the first two, 7 of them need a little more than the 255 registers a thread can have, on the tested RTX 4090 too. This doesn't show that the answers are right on those cards, or how fast they come. Every start of blama asks the card questions with known answers, and it uses Vulkan if one is wrong. [Trying another card](../CONTRIBUTING.md#try-another-card) takes one command.

## Systems

| System | Status |
|---|---|
| Windows | Where all measurements on a card were made |
| Linux | Builds and passes its tests. Ichor hasn't been tried on a real card there |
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

These are newer. They are checked without a card, and were tried once on an RTX 4090, on 27 December 2026: OpenAI's Responses, `min_p` and the penalties, `logprobs`, `--api-key`, `--alias`, and [starting blama with a whole llama-server command](from-llama-cpp.md#options). So was [what blama does when nobody names a temperature or an effort](from-llama-cpp.md#when-nobody-names-a-temperature-or-an-effort).

## Speed

Ichor writes its programs as PTX, NVIDIA's portable assembly, which the graphics driver turns into machine code. The layout of its main multiplication step follows [ninfer](https://github.com/JGamboa/ninfer-4090-windows) (Apache License 2.0, in [LICENSE-ninfer](../LICENSE-ninfer)).

Tokens a second on one RTX 4090 with Glimmer 1.5 and its drafter, at temperature 0, from six runs on 27 December 2026 with nothing else at work: three with each engine going first, and the middle of the two medians. blama was build `72bc69a` with `--cuda`, llama.cpp was build b13729 with CUDA and the same drafter. llama.cpp kept its conversation memory in 16 bits.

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

Read these with care. At Glimmer's own temperature of 1.0, which both servers use when an app names none, the lead in writing is smaller: 1.2 to 1.3 times instead of 1.2 to 1.5, from ten tries of each task. For code and tables single tries overlapped there. llama.cpp kept 8 to 16 processor cores busy while reading, though its log shows all layers on the card. Other builds or settings may be faster. The two word their replies differently, and some words are easier to guess, so writing speed is partly luck. These replies were written at the thinking effort `low`; a server starts at `xhigh`, which means more to write for each reply. The later build `a947221`, made with Blood 0.0.25, was as fast as `72bc69a` the same day. Nobody else has repeated this. [`tools/sides/measured.csv`](../tools/sides/measured.csv) has every result with its range, also those where blama isn't ahead.

## What doesn't work

- Sound. Glimmer has no part that hears.
- Pictures and videos that a request only links to. Send them inside the request.
- Embeddings and reranking are missing, and so are llama.cpp's rarer ways to choose tokens, such as `dry` and `xtc`.
- Conversations past about 64,000 tokens haven't been tried on a card.
- The model's own chat template isn't run. The one for Glimmer is built in.
