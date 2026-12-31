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

## Cards

blama supports NVIDIA cards through CUDA, and is to support Macs through [an engine like MLX](../CONTRIBUTING.md#a-mac-version). For other cards and other models, use [llama.cpp](https://github.com/ggml-org/llama.cpp).

The RTX 4090 and the A6000 were tried, each by one [tester](#first-testers). The others are what the code and NVIDIA's documents let us expect.

| Card | With Glimmer 1.5 |
|---|---|
| RTX 4090 (24 GB) | **Tested.** With the drafter and pictures, the whole card peaked at 18 to 20 GB |
| RTX 3090 and 3090 Ti (24 GB), RTX 5090 (32 GB) | Should work with Ichor. Speeds will differ |
| RTX A6000 (48 GB) | **Tested** on Linux. New pictures were slow there |
| RTX A5000, RTX 4500, 5000 and 6000 Ada, RTX PRO 4000 Blackwell and up (24 GB or more) | Should work with Ichor |
| RTX 30, 40 and 50 with 16 GB or less | Too small. Ichor needs the whole model on the card, and its file alone has 15.7 GB |
| RTX 20 and older | Not supported. Ichor needs a compute capability of 8.0 |
| AMD and Intel | Not supported |

Where Ichor can't run, blama says why and stops. Use llama.cpp on such a card, or the processor for a small model.

On 27 December 2026, `ptxas` 13.5, NVIDIA's assembler, took all 150 programs that the tests write down, for RTX 30, 40 and 50 (`sm_86`, `sm_89` and `sm_120`). For the first two, 7 of them need a little more than the 255 registers a thread can have, on the tested RTX 4090 too. This doesn't show that the answers are right on cards nobody has tried, or how fast they come. Every start of blama asks the card questions with known answers, and it stops if one is wrong. [Trying another card](../CONTRIBUTING.md#try-another-card) takes one command.

## Systems

| System | Status |
|---|---|
| Windows | Where the RTX 4090 was tested |
| Linux | Builds and passes its tests. The A6000 was tested there |
| Mac | Not supported. [Pull requests are welcome](../CONTRIBUTING.md#a-mac-version) |

## Abilities

All of these were seen on an RTX 4090 with Muse Glimmer 1.5 between 25 and 27 December 2026. Release 0.1.5 for Windows showed pictures, video, tool calls, JSON replies, a LoRA, several chats at once and saved chats working on the same card on 30 December. "Checked without a card" means that tests on tiny random models cover it too, and anyone can [run those](testing.md).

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

Read these with care. At Glimmer's own temperature of 1.0, which both servers use when an app names none, the lead in writing is smaller: 1.2 to 1.3 times instead of 1.2 to 1.5, from ten tries of each task. For code and tables single tries overlapped there. llama.cpp kept 8 to 16 processor cores busy while reading, though its log shows all layers on the card. Other builds or settings may be faster. The two word their replies differently, and some words are easier to guess, so writing speed is partly luck. These replies were written at the thinking effort `low`; a server starts at `xhigh`, which means more to write for each reply. The later build `a947221`, made with Blood 0.0.25, was as fast as `72bc69a` the same day. A second tester ran the same scenes [on another card](#rtx-a6000-on-linux).

The table and the comparison above are of the builds of 27 December. blama has changed since, and the newer builds haven't been compared with llama.cpp in this way. On 30 December the published Windows program of release 0.1.5, run by itself on the same card, wrote 134.2 tokens a second with the drafter at temperature 1 and read long prompts at about 6,000, as fast as 0.1.4. Those are other prompts and replies than in the table, so don't set the numbers side by side. All 236 programs of `--bench-cuda` gave the right answers.

## First testers

Two people have run blama next to llama.cpp build b13729 so far, each on their own computer. Both used Glimmer 1.5 in Meta's INT4 file with its drafter and pictures, at temperature 0 and the thinking effort `low`. The cards differ, so compare the two programs with each other, not the two tables. Seconds are the time to the first token.

### RTX 4090, on Windows

blama's own author, 27 December 2026. [Speed](#speed) says how this was measured.

| Scene | blama | llama.cpp | Faster |
|---|---|---|---|
| Read about 800 tokens | 5,202 tok/s | 2,759 | blama, 1.9× |
| Read about 4,000 | 5,375 | 3,382 | blama, 1.6× |
| Read about 12,000 | 5,280 | 3,498 | blama, 1.5× |
| Write code | 180 tok/s | 133 | blama, 1.4× |
| Write a story | 99 | 66 | blama, 1.5× |
| Write an explanation | 129 | 91 | blama, 1.4× |
| Write a table | 306 | 247 | blama, 1.2× |
| 1 / 2 / 4 people at once | 162 / 173 / 263 tok/s | 124 / 121 / 204 | blama, 1.3 to 1.4× |
| New picture, 224 / 448 / 896 pixels | 0.18 / 0.26 / 0.64 s | 0.22 / 0.28 / 0.69 | hardly any difference |

blama got 24 of 24 questions about small print right, llama.cpp 22 of 24.

### RTX A6000, on Linux

A second tester, 27 December 2026, three runs each. The numbers are the tester's own, and we haven't repeated them. We don't know which build of blama it was, or what else the computer was doing.

| Scene | blama | llama.cpp | Faster |
|---|---|---|---|
| Read 800 new tokens | 1,598 tok/s | 938 | blama, 1.7× |
| Read 4,000 | 1,921 | 1,193 | blama, 1.6× |
| Read 12,000 | 2,109 | 1,320 | blama, 1.6× |
| Write code | 139 tok/s | 86.9 | blama, 1.6× |
| Write a story | 74.2 | 44.1 | blama, 1.7× |
| Write an explanation | 96.2 | 61.7 | blama, 1.6× |
| Write a table | 241 | 155 | blama, 1.6× |
| Return to a 9,000-token chat | 0.86 s | 1.86 | blama, 2.2× |
| Second chat, same 9,000-token instructions | 0.15 s | 0.75 | blama, 4.9× |
| 1 / 2 / 4 people at once | 121 / 120 / 172 tok/s | 73 / 70 / 97 | blama, 1.7 to 1.8× |
| New picture, 224 / 448 / 896 pixels | 3.57 / 3.56 / 4.61 s | 0.49 / 0.76 / 2.25 | **llama.cpp, 2.1 to 7.3×** |
| Small print, first question | 5.43 s | 2.36 | **llama.cpp, 2.3×** |
| Small print, later questions | 0.14 s | 2.07 | blama, 15× |
| 20 s video, first question | 29.0 s | 36.6 | blama, 1.3× |
| 20 s video, second question | 0.09 s | 10.9 | blama, 116× |
| JSON with / without a schema | 157 / 171 tok/s | 98 / 109 | not clear |

All 170 of Ichor's programs gave the right answers on this card. Both engines got every question about lists, earlier chats, pictures and the video right. Of the questions about small print, blama got 12 of 12 and llama.cpp 10 of 12.

New pictures are the clear loss: blama took over 3.5 seconds for even the smallest. On the RTX 4090 the two were about level, and nobody has looked into why yet.

## Where blama isn't ahead

From the comparison on the RTX 4090 on 27 December 2026, unless another card is named.

- On an RTX A6000, llama.cpp was 2.1 to 7.3 times as fast with a new picture, and 2.3 times with the first question about a page of small print.

- On the RTX 4090, pictures are hardly faster than with llama.cpp. The first token for a new picture of 224, 448 and 896 pixels square came after 0.18, 0.26 and 0.64 s, against 0.22, 0.28 and 0.69. The middle one is too close to call.
- Small print shows no lead either way. blama answered 24 of 24 questions about a page of it and llama.cpp 22, but that was the same question missed twice.
- Without the drafter, llama.cpp wrote 7 to 12% faster on 29 December 2026 (about 48 tokens a second against 44; blama build `3101209`, llama.cpp b13678). blama 0.1.2 writes this way [5 to 6% faster than before](../CHANGELOG.md), and hasn't been compared with llama.cpp since.
- At Glimmer's own temperature of 1.0, single tries of writing code and tables overlapped.
- With four people asking at once, the wait for a first token was no shorter.
- blama runs far fewer models than llama.cpp, and Ichor only Glimmer in Q4_K.

## What doesn't work

- Sound. Glimmer has no part that hears.
- Pictures and videos that a request only links to. Send them inside the request.
- Embeddings and reranking are missing, and so are llama.cpp's rarer ways to choose tokens, such as `dry` and `xtc`.
- Conversations past about 64,000 tokens haven't been tried on a card.
- The model's own chat template isn't run. The one for Glimmer is built in.
