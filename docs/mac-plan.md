# Plan: an engine for Macs

> **Alpha software, without any warranty.** This is a plan. blama has no Mac build, and nothing here has run on a Mac. See the [disclaimer](../DISCLAIMER.md).

Written 27 December 2026. The goal is an engine for Apple silicon, written in Blood, that plugs into blama next to Ichor and does for Macs what [MLX](https://github.com/ml-explore/mlx) does.

## The choice

**Write our own Metal engine.** Blood builds the text of each GPU program when blama starts, macOS compiles it, and Blood calls Metal to run it. That is how Ichor works with PTX and CUDA. Users need no extra library, and blama needs no C or Objective-C.

Not chosen:

- **Calling MLX through [mlx-c](https://github.com/ml-explore/mlx-c).** It would be quicker to start. But users would need a C++ library, it isn't written in Blood, and MLX has its own way of packing weights, so GGUF files would have to be converted.
- **The Vulkan engine on [MoltenVK](https://github.com/KhronosGroup/MoltenVK).** Nobody has tried it, and the Vulkan engine [isn't supported](../CONTRIBUTING.md#what-we-dont-take-on), so this would lean on code that is not kept up.

## What is known

Checked on Linux, first with Blood 0.0.22 and `main` at `5732121`, then again with Blood 0.0.25, which blama now uses, and `main` at `8b8ff98`. All but `tools/works.py` were repeated, with the same results:

| Check | Result |
|---|---|
| `blood build blama.main --target macos-arm64 --emit ir`, no source changes | Succeeds. All its pieces (161 with 0.0.25) then compile to Arm object files with clang 18. Nothing was linked, which needs Apple's SDK |
| A small program that makes Metal calls from Blood (`@objc`, a three-number size passed by value), same target | Blood emits the calls. Not linked or run |
| blama built for Linux on Arm, run with qemu: the logits of 16 small random models (both families, F32, F16, Q8_0, Q4_0, Q5_0, Q4_K, Q5_K, Q6_K), one short prompt each | Bit for bit the same as on x86-64 |
| `tools/works.py` with an Arm build, 0.0.22 only | The first six checks passed. The long conversation check stopped because an answer took over 60 seconds under emulation, so it and the later ones were not checked |

So the processor path probably needs little or no work to be correct on a Mac. Its speed there is another matter. `quant.blood` uses Blood's portable vector types, but on Arm the 8-bit dot product becomes several ordinary instructions, since Blood 0.0.25 has a special one only for x86-64. With the model on the graphics chip that should matter little.

Blood already has what an engine needs to call: [Objective-C calls](https://github.com/anomalyco/blood/blob/v0.0.25/docs/guide/ffi.md) and linking to Apple's frameworks. Its `pkg/shader` writes Metal programs, but only for drawing pictures. Its `pkg/gpu` has no Metal driver. We found no compute engine for Metal in Blood to start from.

## The model

[Meta's INT4 Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF), the files blama is made for:

| File | Size |
|---|---|
| Model, Q4_K | 15.7 GB |
| Drafter | 1.9 GB |
| Picture part | 1.7 GB |

macOS lets the graphics chip use [about three quarters of the memory](https://developer.apple.com/forums/thread/732035) (a developer's report, not checked). That suggests **32 GB or more**. A 24 GB Mac would be very tight or too small.

Processor and graphics chip share the memory, so blama may be able to give Metal the GGUF file as it lies (`newBufferWithBytesNoCopy`) and skip the upload. To be tried.

**Speed to expect.** Writing one token reads about all the weights once, so memory speed sets a limit. Dividing [Apple's figures](https://www.apple.com/ca/newsroom/2026/03/apple-debuts-m5-pro-and-m5-max-to-supercharge-the-most-demanding-pro-workflows) by 15.7 GB gives at most about 20 tokens a second on an M5 Pro (307 GB/s) and 39 on an M5 Max (614 GB/s), without the drafter. This is arithmetic, not a measurement, and real engines stay below it.

## The Apple GPU

- **Programs** are written in Metal Shading Language and compiled at start. Blood's own build needs Apple's command line tools.
- **M1 to M4** multiply small blocks of numbers with `simdgroup_matrix`, in 16 bits or 32.
- **M5** adds matrix units in every graphics core, reached through Metal 4's tensor operations on macOS 26. They mostly speed up reading prompts. The program must be compiled for language version 4.0, or [it quietly does without](https://github.com/ggml-org/llama.cpp/issues/27473).
- **Writing one token** is limited by memory speed on both, so it needs good ordinary kernels for Q4_K times one vector.
- **Ichor's shortcuts don't carry over as they are.** Its weight step is shaped for NVIDIA's 8-bit tensor cores. A Mac needs its own, with its own timings.

One project that writes its own Metal kernels, [BaseRT](https://arxiv.org/html/2607.19438v1), reports beating both MLX and llama.cpp on an M5 Pro, above all at reading prompts. We haven't checked that. llama.cpp and MLX on the same Mac are what we have to measure against.

## How it plugs in

Today `Memory` holds a Vulkan engine or a CUDA engine, and `guess.blood`, `judge.blood`, `eyes.blood` and others ask `if mem.cuda.len() > 0`. A third engine should not add a third branch in each place. First give the engines one shared shape (read tokens, guess, branch, keep, score, hold several conversations), and put Ichor behind it. The existing tests cover this without a card.

New files would start with `metal`: the driver calls, the program writer, the weight step, attention, the pass, the drafter. As with Ichor, the engine asks the chip questions with known answers at every start, and says why if it can't use it.

## Steps

| | Step | Needs a Mac |
|---|---|---|
| 1 | Shared shape for engines, with Ichor behind it | No |
| 2 | Build and test on the processor | Yes |
| 3 | Open the chip, compile one program, give it the model, one known answer | To run it |
| 4 | Glimmer on the chip: one token at a time, then reading prompts | To run and time it |
| 5 | Drafter and branching guesses | To time it |
| 6 | M5's matrix units | An M5 |
| 7 | Several conversations, saved conversations, pictures and videos | To run it |

Each step is done when its logits agree with the processor's on small models, and from step 4 when it has a speed next to llama.cpp's on the same Mac.

## What can't be checked without a Mac

- That blama links and runs on macOS at all.
- That any Metal program compiles. Apple offers [Metal tools for Windows](https://developer.apple.com/metal/tools/) that might do this on a PC. We haven't tried them.
- That any answer from the chip is right, and every speed.
- Whether the whole model and drafter fit.

A stand-in driver written in Blood could follow the order of the engine's work, as tests do for Ichor, but can't run Metal programs. GitHub's Mac machines have a virtual graphics chip with limits. It isn't known whether it can run these programs, and it would add to the GitHub Actions bill.

## Renting a Mac

Nobody working on this has a Mac, so one has to be rented. Prices as comparison pages listed them on 27 December 2026, not checked with the providers, and without tax:

| Mac | Price | Good for |
|---|---|---|
| M4 Pro, 48 GB, [on AWS](https://go.runs-on.com/instances/ec2/mac-m4pro) | $1.97 an hour, at least 24 hours ($47) | Short visits: steps 2 to 5 |
| M5 Pro, 48 GB, [by the month](https://fidenubi.com/blog/rent-mac-mini-m4-pro-m5-pro-cloud/) | about $320 a month | All steps, including M5's matrix units |

For now this is too expensive, so no Mac is rented. The steps that need one wait for somebody who has a Mac, or for [sponsors](https://github.com/sponsors/killerapp) to pay for one.
