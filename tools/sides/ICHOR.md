# How Ichor gets its speed

For whoever explains it to others, such as in a video. Everything here was checked against the code of `72bc69a` on 27 December 2026. Numbers say where they come from.

## In one breath

Most engines for NVIDIA cards are written in CUDA C++ and need NVIDIA's compiler to build. Ichor has none of that. While blama starts, code written in Blood writes the card's programs itself, instruction by instruction, in PTX, NVIDIA's assembly language. The graphics driver turns them into machine code, and they run. No C++, no CUDA toolkit, nothing to install but the driver.

## The same step, three times

What to put on the screen: one multiplication on the tensor cores, from Blood to the card.

1. Blood, in `cuda_read.blood`, inside a loop that runs while the program is being written:

   ```
   r.k.tensor(sums, a, [b[j % 2 * 2], b[j % 2 * 2 + 1]], was)
   ```
2. The PTX that comes out, one of 768 such lines in this program:

   ```
   mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r65, %r66, %r67, %r68}, {%r217, %r218, %r220, %r222}, {%r129, %r130}, {%r228, %r230, %r232, %r234};
   ```
3. What NVIDIA's assembler makes of it for an RTX 4090:

   ```
   IMMA.16832.S8.S8 R20, R24.ROW, R88.COL, R20 ;
   ```

That one instruction multiplies 16 rows by 8 columns, 32 numbers deep: 4,096 multiplications, shared by 32 threads.

The program these lines are from does the main multiplication for matrices 6,656 numbers wide. `cuda_read.blood` has 437 lines. The PTX has 7,449, and the machine code about 5,960 instructions. It uses 240 of the 255 registers a thread can have, and spills none. To see it, name a folder: `BLAMA_PTX=/tmp/ptx blood test -k "write the programs down"`. The machine code comes from NVIDIA's `ptxas` and `nvdisasm`.

All of Ichor is about 5,900 lines of Blood, without its tests.

## Why write assembly from a program?

- **It fits the model.** The width of the matrix is known when the program is written, so distances become plain numbers and loops over them can be unrolled (`ptx.blood`).
- **Every register counts.** At 240 of 255, the order in which sums start over decides whether it fits at all.
- **The waits are placed by hand.** See the next list.
- **It can be checked without a card.** `ptx_run_tests.blood` is an NVIDIA card made of Blood code: it runs the PTX and stops at what a real card would let pass in silence, such as memory that nobody wrote, or two threads in the same place without a wait. And every start asks the real card questions with known answers. If one is wrong, blama uses Vulkan instead.

## Do other projects do this?

Yes, in other ways, so don't call it a first:

| Project | How its programs for NVIDIA cards are made |
|---|---|
| [tinygrad](https://github.com/tinygrad/tinygrad/blob/master/tinygrad/renderer/ptx.py) | The closest. Its compiler can write PTX as text itself, for any model, from a general plan |
| [Triton](https://pytorch.org/blog/triton-kernel-compilation-stages/), used by PyTorch | From Python code through the LLVM compiler, which writes the PTX, while running |
| [CUTLASS](https://developer.nvidia.com/blog/advanced-nvidia-cuda-kernel-optimization-techniques-handwritten-ptx), by NVIDIA | C++ templates with PTX written by hand inside. NVIDIA advises most developers against writing it themselves |
| [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md#cuda) | CUDA C++, built with the CUDA toolkit |
| [TAIC](https://arxiv.org/abs/2609.36800), research | A language model rewrites Triton programs as PTX ahead of time: 0.83 to 3.34 times as fast as tuned Triton, depending on the program |

Ichor differs from tinygrad in that people and agents laid out each program for these matrices, and from the others in that no compiler stands between its code and the PTX.

## The tricks

| Trick | In plain words | Where | What it brought on an RTX 4090 |
|---|---|---|---|
| Load the next piece while multiplying this one | The card copies the next 256 columns in the background, with one wait for each 256 | `cuda_read.blood` | Not timed by itself |
| One scale for 256 numbers, with the odd one out kept apart | One number in most blocks is far larger than the rest and would spoil the rounding to 8 bits, so it is multiplied separately | `cuda_round.blood` | The same first choice of a word as in 16 bits 98.4% of the time. Costs about 10% of the step's time |
| Pad the rows | A few unused bytes keep eight rows from waiting for the same part of shared memory | `cuda_look.blood` | Not timed in Ichor. In the Vulkan engine, the same idea read 3,959 tokens at 3,711 a second instead of about 2,850 |
| Fetch the weights once for many tokens | Fetching takes most of a step's time, so 16 tokens take as long as one: 187 microseconds against 190 | `cuda_few.blood` | This is what makes guessing ahead worth it |
| Guess ahead, and let guesses branch | A small drafter guesses, the model checks 15 guesses at once, and unsure places get several | `draft.blood`, `cuda_draft.blood` | Without a drafter, llama.cpp wrote 46 to 47 tokens a second there. With one, both engines wrote 110 to 310 |
| One step instead of three | The feed-forward gate, the vote for the odd one out and the rounding run as one program for up to 64 tokens | `cuda_round.blood` | A round of guesses went from 32.0 to 30.1 ms, together with two other changes |
| Read 1,024 tokens at a time | Fewer cores are left without work | `cuda_pass.blood` | Part of 4,999 to 5,590 tokens a second at 3,959 tokens |
| Matrices that take the same input are one | Queries, keys, values and gate are multiplied in one go | `cuda_model.blood` | Not timed by itself |
| Put chats away instead of reading them again | An earlier chat is copied to the computer's memory and back | `cuda_attic.blood` | 0.05 seconds instead of 1.74 for about 9,500 tokens |
| Keep the beginning that chats share | An app's long instructions are read once | `cuda_attic.blood` | 0.75 seconds instead of 2.49 for 9,600 tokens |
| Forget what can't be seen | 39 of Glimmer's 52 layers only look back 2,048 tokens, so they keep no more than they need | `forget.blood` | At 32,768 tokens 1,222 MB instead of 3,328, by calculation |

## Whose ideas they are

blama's own part is doing this in Blood, and the rounding with a number kept apart. These came from others, and a video should say so:

- How the main multiplication is laid out follows [ninfer](https://github.com/JGamboa/ninfer-4090-windows) by JGamboa (Apache License 2.0, see `LICENSE-ninfer`): which number goes into which register, one wait for each block, copies between the multiplications. blama rewrote it as PTX and changed it.
- The drafter is Glimmer's own, of the DFlash 2 kind, and llama.cpp uses it too. Letting guesses branch is described in [Arbora](https://arxiv.org/abs/2611.38735).
- Padding rows is also done by llama.cpp. Keeping shared beginnings was taken from [llama.blood](https://github.com/Heman10x-NGU/llama.blood).

## Please don't say

- **"It bypasses CUDA" or "it writes machine code".** It writes PTX, and calls CUDA's driver library. The driver makes the machine code.
- **"Assembly is why it is faster than llama.cpp."** Nobody has measured that. llama.cpp's CUDA code uses the same tensor cores. blama waits less often and uses coarser scales, which probably explains the lead in reading.
- **"The fastest engine."** ninfer's authors report 7,729 tokens a second for a prompt of 3,500 tokens on an RTX 4090. blama's best at 3,959 is about 5,750. The two were never timed side by side.
- **"Twice as fast."** Reading was 1.5 to 1.9 times as fast and writing 1.2 to 1.5 times (1.2 to 1.3 at Glimmer's own temperature), on one RTX 4090, against the llama.cpp build of that day.
- **"For any model."** Ichor runs Glimmer in Q4_K, on RTX 30 cards or newer. It has only ever run on one RTX 4090.
