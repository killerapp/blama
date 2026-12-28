# blama

<p align="center"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/images/llama.svg"><img src="docs/images/llama.gif" width="420" alt="A llama whose golden veins run into a graphics card marked Ichor, with two spinning fans"></picture></p>

**Muse Glimmer on your NVIDIA card.** blama is a small language-model engine written in [Blood](https://github.com/anomalyco/blood). It reads the same GGUF files as llama.cpp, serves the same kind of API, and runs the model with **Ichor**, its own CUDA engine.

> [!WARNING]
> **Alpha software. No warranty, and not for production.** blama is new, and so is Blood, which calls itself early pre-alpha. Anything may break or change. Read the [disclaimer](DISCLAIMER.md) before you use it.

**Docs:** [Getting started](docs/getting-started.md) · [What works](docs/status.md) · [Coming from llama.cpp](docs/from-llama-cpp.md) · [API](docs/api.md) · [Reference](docs/reference.md) · [All docs](docs/README.md) · [Website](site/index.html) (not hosted yet: download it and open it in a browser)

**Video:** [blama: A New Engine for Local AI, Written in Blood](https://youtu.be/8-DCD6uKgf0) (2:37)

## Why blama

- **Made for one model.** Muse Glimmer 1.5, with pictures, videos, tool calls and saved chats.
- **No CUDA C++.** Ichor writes the card's programs in PTX, NVIDIA's assembly language, from Blood code while it starts. You need the graphics driver, not the CUDA toolkit.
- **Fast at text on both cards it was tested on.** On one RTX 4090 it read prompts 1.5 to 1.9 times as fast as llama.cpp build b13729, and wrote 1.2 to 1.5 times as fast at temperature 0 (1.2 to 1.3 times at Glimmer's own 1.0). Pictures are hardly faster. On a second tester's RTX A6000 it led by 1.6 to 1.7 times in both, but llama.cpp was 2 to 7 times as fast with new pictures. These are a few runs on two computers: see [how they were measured](docs/status.md#speed) and [where blama isn't ahead](docs/status.md#where-blama-isnt-ahead).
- **Takes llama-server's place** for the models it supports, with the common options under the same names. [What carries over and what differs](docs/from-llama-cpp.md).

![Tokens a second on one RTX 4090, blama next to llama.cpp: blama is higher in every row shown. The numbers are in docs/status.md](docs/images/speed.svg)

## Quick start

You need Windows or Linux on x86-64, and for Ichor an NVIDIA RTX 30 or newer with 24 GB or more.

**Download** the program from [release 0.1.0](https://github.com/killerapp/blama/releases/tag/v0.1.0) and unpack it:

- Windows: `blama-0.1.0-windows-x64.zip`. It needs the [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist).
- Linux: `blama-0.1.0-linux-x64.tar.gz`, for glibc 2.34 or later.

Or [build it yourself](docs/getting-started.md#build-it-on-linux) with Blood 0.0.25.

**Get the model** from [Meta's page on Hugging Face](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF):

- `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, the model
- `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, the drafter (1.9 GB), which makes writing much faster. The speeds above were measured with it
- `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`, for pictures and videos. Videos also need ffmpeg 5.1 or newer

```sh
# one reply
./blama Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --drafter dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf -p "Why is the sky blue?" --cuda

# a server for your apps, at http://127.0.0.1:8000/v1
./blama Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --drafter dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --cuda --ctx 32768 --serve 8000
```

On Windows, the program is `.\blama.exe`.

## What works

Seen on an RTX 4090 with Glimmer 1.5. [The full list](docs/status.md) says what was checked how, and what was tried only once.

- Chat with thinking, streamed or whole
- Pictures, and videos without their sound
- Tool calls, several at once
- Replies that fit a JSON schema or a grammar
- Returning to an earlier chat without reading it again
- Several people at once, up to four tried
- Guessing ahead with Glimmer's drafter
- Requests as OpenAI and as Anthropic have them
- A LoRA on top of the model

Small Llama-style models such as SmolLM2 run on the processor, which is good for trying blama without a big card.

## What's untested

- **Other cards.** Only the RTX 4090 and an A6000 were tried, by [one tester each](docs/status.md#first-testers), and new pictures were slow on the A6000. The RTX 3090, 5090 and other workstation cards with 24 GB of those generations [should work](docs/status.md#cards). `./blama --bench-cuda 0` checks Ichor on yours without a model, and [we'd like to hear what it says](CONTRIBUTING.md#try-another-card).
- **Linux with a card.** Ichor has run there on one RTX A6000, by one tester.
- **Very long conversations.** Past about 64,000 tokens, nothing was tried on a card.
- **Many computers.** Two people have measured it so far.

## What it doesn't do

- Models other than Muse Glimmer and small Llama-style ones: no Llama 3.1 or later, no mixture-of-experts.
- Ichor runs Glimmer only. Meta's Q4_K file is the one tried on a card; other weight formats have run on a simulated card only.
- Cards with less than 24 GB for Glimmer, and AMD or Intel cards. Use llama.cpp on those.
- Macs. An engine for them [is wanted](CONTRIBUTING.md#a-mac-version), and pull requests are welcome.
- Sound, embeddings and reranking. It answers only your own computer.

For these, use [llama.cpp](https://github.com/ggml-org/llama.cpp). blama is not a port of it: it is a much smaller program that follows its file format, tokenizer rules and arithmetic.

## Contributing

See [Contributing](CONTRIBUTING.md). Most of blama was written by coding agents; have yours read [Blood for agents](docs/blood.md) first. You can also [sponsor the project](https://github.com/sponsors/killerapp).

## License

blama is under the MIT License, in [`LICENSE`](LICENSE), with these exceptions:

- `cuda_read.blood` and `cuda_few.blood` follow ninfer's `fq4_gemm.cu`, rewritten as PTX and changed. What comes from ninfer stays under the Apache License 2.0, in `LICENSE-ninfer`. Both files say so at the top, and that notice has to stay there.
- The skill in `.claude/skills/blood-anything` has a license of its own next to it.

llama.cpp is MIT licensed. The number formats and Glimmer's structure were worked out from its source.
