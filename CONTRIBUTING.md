# Contributing

blama is alpha software without any warranty ([disclaimer](DISCLAIMER.md)), and pull requests are welcome.

## A Mac version

blama supports Windows and Linux. Its fastest engine, Ichor, writes programs for NVIDIA cards, and Macs don't have those. There is no Mac build, and nobody has tried one. If you want to make it, please do:

1. **Get it to build and pass on the processor.** Blood runs on macOS 15 and later on Apple silicon. blama's fast kernels are for x86-64 processors, so `quant.blood` needs ones for Arm. `dot_tests.blood` compares each kernel with plain arithmetic.
2. **Then the graphics chip.** The Vulkan engine might work through MoltenVK, which nobody has tried. A Metal engine of its own would be a bigger project. Open an issue before you start on that.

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
- blama is under the MIT License, and so is what you add to it. What follows ninfer in `cuda_read.blood` and `cuda_few.blood` stays under the Apache License 2.0 ([LICENSE-ninfer](LICENSE-ninfer)).

## With a coding agent

Most of blama was written by coding agents, and yours is welcome too. Blood is newer than what most models learned from, so have it read [Blood for agents](docs/blood.md) first.
