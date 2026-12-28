# Contributing

blama is alpha software without any warranty ([disclaimer](DISCLAIMER.md)), and pull requests are welcome.

## A Mac version

**Wanted: Ichor's sibling for Macs.** Ichor is for CUDA, and Macs don't have that. They need an engine of their own, written in Blood, that does for Apple silicon what [MLX](https://github.com/ml-explore/mlx) does, and that plugs into blama next to Ichor. If you are working on one, or on a part of it, please submit it, also half done. If nobody is, it is what we plan to build next.

There is no Mac build yet, and nobody has tried one. These are the steps, and there is [a longer plan](docs/mac-plan.md):

1. **Get it to build and pass on the processor.** Blood runs on macOS 15 and later on Apple silicon. blama's plain arithmetic already gives the right results on Arm: built for Linux on Arm and run under qemu, 16 small models gave the same scores as on x86-64. Its fast kernels are for x86-64 only, so ones for Arm in `quant.blood` would add speed. `dot_tests.blood` (in `tests/model`) compares each kernel with plain arithmetic.
2. **Then the graphics chip.** `cuda_pass.blood` shows what an engine has to offer the rest of blama. Ichor writes its programs as text in PTX (`ichor/ptx.blood`); on a Mac that would be Metal's own language, which the system compiles when a program starts. Open an issue first, so that two people don't build the same.

## What we don't take on

blama is for CUDA and, later, Macs. AMD, Intel and older NVIDIA cards, and other model families, are what llama.cpp is for. The Vulkan engine stays in the program for now, but isn't supported, so please ask before you work on it.

## Sponsor it

No time to write code? [Sponsor blama on GitHub](https://github.com/sponsors/killerapp). We have no Mac, so the first thing it would pay for is one to build and test on, rented or bought. After that come cards that nobody has tried. A sponsorship is support, not an order: it doesn't buy a feature or a date.

## Try another card

Ichor has only run on an RTX 4090 and an RTX A6000. If you have an RTX 30, 40 or 50, or a workstation card of those generations, this checks every program on it and needs no model:

```sh
./blama --bench-cuda 0
```

It uses the card for a few minutes, so save your work and stop other programs that need it. Open an issue with what it prints, the name of the card, its driver's version and your system. With 24 GB or more, tell us how Glimmer does too. [Which cards should work](docs/status.md#cards) says what we expect.

## Before you open a pull request

```sh
blood test --timeout 1500
python tools/works.py ./blama
```

[Testing](docs/testing.md) says what these need and what they show.

- Say what you ran, and on which system and card. "Not tried on a card" is a fine answer, a guess isn't.
- When you give a speed, give the card, the model, the options, the length of the prompt and the number of runs.
- After changing an option or a route, change the documentation too. `python tools/docs.py` finds what no longer matches.
- After changing a shader, run `shaders/build.sh`.
- blama is under the MIT License, and so is what you add to it. What follows ninfer in `ichor/read.blood` and `ichor/few.blood` stays under the Apache License 2.0 ([LICENSE-ninfer](LICENSE-ninfer)).

## With a coding agent

Most of blama was written by coding agents, and yours is welcome too. Blood is newer than what most models learned from, so have it read [Blood for agents](docs/blood.md) first.
