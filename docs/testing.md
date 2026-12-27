# Testing

> **Alpha software, without any warranty.** Tests make mistakes rarer, they don't rule them out. See the [disclaimer](../DISCLAIMER.md).

## Without a graphics card

```sh
blood test --timeout 1500
```

runs the tests written in Blood, more than 300, which are in `tests/`. They compare the fast arithmetic with plain sums, follow whole passes of the CUDA engine on a card made of Blood code, and prove some rules for every order of events in a small conversation. Tests that need Vulkan pass without checking anything if there is none.

```sh
pip install gguf numpy pillow
python tools/works.py ./blama
```

uses the finished program the way people and apps do: the command line, chats, tool calls, JSON schemas, pictures, videos and long conversations. The models are tiny, with random weights, and it writes them itself, so nothing has to be downloaded except those packages. It needs ffmpeg and two to four minutes, and prints one line for each thing that works. With a software Vulkan driver, such as Mesa's, it also compares the Vulkan engine with the processor. It never uses a real card. With `--write docs/checked.md` it also writes [this page](checked.md).

```sh
python tools/docs.py
```

compares the documentation and the website with the program: every option in a command, every route, every link within the project, and the alpha notice on every page.

## With a graphics card

These use the whole card. Stop other programs that need it first.

| | |
|---|---|
| `./blama --bench-cuda 0` | asks the card questions with known answers for every CUDA program, and times each |
| `python tools/pictures.py ./blama --cuda` | compares pictures looked at on the card with the processor |
| `python tools/shapes.py 5 ./blama model.gguf --cuda` | checks JSON schemas with the real model |
| `python tools/dropin.py COMMAND.json OUT.json` | starts llama-server and blama with the same command, asks both what apps ask, and lists what differs |
| `python tools/usual.py COMMAND.json OUT.json` | starts the same two, and compares what they do when a request names no temperature and no effort: the settings, which words they draw, how long they think and how fast they write |
| `python tools/crowd.py PORT` | times several people at once, on a server started with `--at-once 4` |
| `./blama model.gguf --cuda --judge FILE` | says how much rounding to 8 bits changes what the model expects |

The [reference](reference.md#tests) describes the others in `tools/`.

## What isn't tested

- Ichor on Linux with a real card, and on any card but an RTX 4090.
- AMD and Intel cards, and Macs.
- How blama holds up over days, or against somebody who means harm.
- Whether what the model says is true.
