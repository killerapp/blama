# blama

> [!WARNING]
> **Alpha software. No warranty, and not for production.** blama is new, and so is the language it is written in, which calls itself early pre-alpha. Anything may break or change. Read the [disclaimer](DISCLAIMER.md) before you use it.

A small language-model engine written in [Blood](https://github.com/anomalyco/blood), a new programming language for people and coding agents. It reads the same GGUF files as llama.cpp and runs them on NVIDIA cards with Ichor, its own CUDA engine, or on the CPU. An engine for Macs [is wanted](CONTRIBUTING.md#a-mac-version). For other cards and other models, use llama.cpp.

It is made for Muse Glimmer 1.5, with pictures, videos, tool calls and saved chats. It was tested on an RTX 4090. An RTX 3090, a 5090 and workstation cards of those generations with 24 GB or more [should work too](docs/status.md#cards). It runs on **Windows and Linux**. For a Mac version, [pull requests are welcome](CONTRIBUTING.md#a-mac-version).

**Documentation:** [Getting started](docs/getting-started.md) · [Coming from llama.cpp](docs/from-llama-cpp.md) · [What works](docs/status.md) · [The API](docs/api.md) · [Blood for agents](docs/blood.md) · [Testing](docs/testing.md) · [Contributing](CONTRIBUTING.md)

For the models it supports, blama can take llama-server's place: same GGUF files, same API, and the common options have llama-server's names too. See [Coming from llama.cpp](docs/from-llama-cpp.md).

It is a new, much smaller program that follows llama.cpp's file format, tokenizer rules and arithmetic. It is not a full port.

## What works

| | |
|---|---|
| Model families | `llama` (Llama-style models such as SmolLM2), `muse-glimmer` (Muse Glimmer 1.0 and 1.5), `nemotron_h` (NVIDIA's hybrid Mamba-2 Nemotron; see below) |
| Pictures | with Muse Glimmer and its picture file (`--mmproj`), over the API and with `--image`: PNG, JPEG, GIF, WebP and BMP |
| Videos | with the same picture file, over the API and with `--video`: what ffmpeg reads, without the sound |
| Number formats | F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q4_K, Q5_K, Q6_K |
| Tokenizers | SentencePiece, GPT-2, SmolLM, and the o200k-style splitter Glimmer uses |
| Graphics cards | NVIDIA cards of the RTX 30 series or newer, with 24 GB or more for Glimmer ([list](docs/status.md#cards)). The older Vulkan engine (`--gpu`), for cards with Vulkan 1.1 and 16-bit storage, is still here but not supported |
| LoRA | one GGUF LoRA on top of the model, on the CPU or a card |
| Running | several threads, conversation memory, temperature / top-k / top-p / min-p, penalties for repeating |
| Serving | chats as OpenAI and as Anthropic have them, plain completions, all with or without streaming, counting tokens, and llama-server's pages about its state, on this machine only (see "The API") |
| Tool calls | with Muse Glimmer 1.5, several at once, in the shape llama-server returns them |
| Fixed forms | replies that keep to a JSON schema or a grammar (`response_format`, `json_schema`, `grammar`), asked for as with llama-server |

## What doesn't

Sound (Glimmer can't hear), pictures and videos that a request only links to, mixture-of-experts models, stretched context (rope scaling, so no Llama 3.1 or later), and most of the model families llama.cpp knows. Chat formatting is built in for Glimmer and ChatML; the model's own Jinja template is not run. For Glimmer 1.5 the result is the same as its template's.

## Hybrid Nemotron

Nemotron 3 Nano 4B is mostly Mamba-2 layers, with 4 that attend. blama runs it on an NVIDIA card with `--cuda` (Ichor, `cuda_hybrid.blood`) or on the processor. There is no Vulkan path.

What has been checked, all without a graphics card:

- The processor's maths against llama.cpp on small random models (`tools/nemotron.py`).
- Ichor's whole pass against the processor on the pretend card: 0.14% apart with unrounded weights, 1.5% with packed ones, where the processor rounds vectors to 8 bits and the card to 16.
- NVIDIA's assembler takes every program.
- The text splitter and chat format follow the model's own `tokenizer.json` and template.

On an RTX 4090 (2026-12-27, NVIDIA's Q4_K_M file) its answers were right on the same ten short questions as llama.cpp's. In tokens a second, blama beside llama.cpp: reading 786 tokens about 5,550 and 6,870, reading 3,834 tokens about 6,000 and 13,200, writing about 90 and 220. blama used about 4.4 GB of card memory at `--ctx 8192`, llama.cpp 3.1 GB. It has not been tuned for speed.

NVIDIA's file has Q5_0 and Q8_0 weights beside Q4_K; they cross to the card as small as they are, except Q6_K, which becomes 16 bits. The speeds above are from before writing got its own weight step, which has not been timed. Ichor checks its answers against the processor at every start and stops if they differ.

Not there yet: tools, guessing, several conversations at once, and going back in a conversation without reading it again (a Mamba state can't be turned back). Nemotron Nano 9B v2 has the same layers but is untried.

## Use

```sh
blood build blama.main -o blama
./blama model.gguf -p "Why is the sky blue?"
./blama model.gguf -p "Once upon a time" --raw -n 100 -t 0.8
./blama model.gguf --serve 8000
```

On a CPU with AVX-512 VNNI (Intel Ice Lake, AMD Zen 4, or newer), build with `BLOOD_CPU=icelake-server` for more speed. That build won't run on older CPUs.

### Pictures

```sh
./blama model.gguf --mmproj mmproj.gguf --image photo.jpg -p "What is this?" --gpu
./blama model.gguf --mmproj mmproj.gguf --serve 8000 --gpu
```

The part of Glimmer that sees comes in a file of its own, the one llama.cpp takes with `--mmproj`. For Meta's INT4 Glimmer 1.5 that is `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`. Chat requests then may hold `image_url` parts with the picture itself inside, as `data:image/png;base64,...`, which is how chat apps send them. blama doesn't fetch pictures from other addresses.

A picture is stretched to whole squares of 28 by 28 pixels, each of which becomes a token, and shrunk if there would be more than 1,024 of them. `--image-max-tokens N` changes that, up to 4,096: finer detail for more time. The sizes and the way of shrinking are llama.cpp's.

With `--gpu`, the card looks at pictures too. Their weights, 1.6 GB, stay in the computer's memory and cross to the card layer by layer for each picture, so that they take about 65 MB there instead of room for the conversation. Working on a picture takes the memory that is there for reading prompts; only with more than about 1,500 tokens for a picture does blama set aside more. On matrix hardware, blama compares its answers to a few questions with those of ordinary shaders at the start, and uses those if they differ. Without `--gpu` the processor does it, which is slow for Glimmer.

With `--image-exact N` and `--gpu`, a card with 8-bit matrix hardware looks in 16 bits for the first N layers only and in 8 for the others. The card makes bytes of a layer's weights when they arrive, 256 to a scale, and rounds the vectors as `--bulk fine` does (see below). That takes about 55 MB more. It is faster, but moves what the model gets, so all layers are in 16 bits unless you say otherwise. Measured once on an RTX 4090 with Meta's INT4 Glimmer 1.5 and a 20-second video:

| | Looking at the video | What the model gets, apart from 16 bits |
|---|---|---|
| 16 bits | 6.8 s | |
| `--image-exact 20` | 5.2 s | 12% |
| `--image-exact 10` | 4.7 s | 19% |
| `--image-exact 5` | 4.4 s | 23% |
| `--image-exact 0` | 4.2 s | 43% |

What it said about the video was right each time. Of 12 questions about a page of small print and numbers (`tools/hard`), it got all right in 16 bits, with 10 and with 0, as llama.cpp did, so that page is too easy to tell them apart. For more speed, 10 is a good start.

How much rounding moves was measured with Glimmer 1.0's picture file, whose picture part has the same shape, its weights brought to Q4_1 and Q8_0 with plain rounding, in an emulation on a processor. The numbers say how far the results are from those of unrounded vectors, as a share of their size:

| | Page of small print, 484 tokens | Frame of a video, almost empty, 252 tokens |
|---|---|---|
| All 50 layers in 8 bits | 5.0% | 17.1% |
| The first 10 in 16 bits | 2.7% | 6.6% |
| Rounded 32 numbers to a scale, as llama.cpp does with CUDA | 3.3% | 14.1% |

Empty areas move most. Their patches are all alike, so small differences probably decide which of them become the few heavy ones that such models make.

Measured once on an RTX 4090 with Meta's INT4 Glimmer, from asking about a new picture to the first token, in seconds. llama.cpp ran as `llama-server -ngl 99 -c 16384 -np 1 --jinja`, without a drafter, and with `--no-mmproj-offload` for the last column. That log doesn't name its build; the other comparisons of that day used b13678:

| Picture | blama, on the card | llama.cpp, on the card | llama.cpp, picture part on the processor |
|---|---|---|---|
| Shapes, up to 1,024 tokens | 2.03 (the first since the start) | 0.88 | 22.6 |
| Chart, up to 1,024 | 0.98 | 0.65 | 23.3 |
| Stock list, up to 1,024 | 0.98 | 0.67 | 22.9 |
| Shapes, up to 4,096 | 1.35 | 1.06 | |
| Chart, up to 4,096 | 1.14 | 0.85 | |
| Stock list, up to 4,096 (4,190 tokens in all) | 3.40 | 3.67 | |

The card's memory peaked at 19.4 GB for blama with its drafter and 19.3 for llama.cpp without one at 1,024 tokens, and at 19.8 and 20.3 at 4,096, about 1.9 of it other programs. blama answered all six questions right. llama.cpp's answers can't be compared: it was still thinking when it reached the 300 tokens it was given.

A picture that comes back in the next request, as in any longer chat, isn't looked at again. blama knows it by its contents and keeps the last 512 MB of what it saw.

### Videos

```sh
./blama model.gguf --mmproj mmproj.gguf --video clip.mp4 -p "What happens here?" --gpu
```

Chat requests may hold videos as `{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}`, or as `input_video` with a `url` or `data`, as llama-server takes them. ffmpeg 5.1 or newer has to be installed, with `ffmpeg` and `ffprobe` in the `PATH`. blama hands them the video in a folder for temporary files, which it removes afterwards, and lets them open files of common video formats only, no playlists.

What the model gets is what llama.cpp and Meta's own processor give it: two frames for every second, 600 at most and then further apart, in pairs with the time written before each. A pair takes up to 256 tokens with Glimmer 1.5, so a minute of widescreen video takes about 15,000, and `--ctx 32768` holds about two minutes. `--image-max-tokens` doesn't change that. If a file doesn't say how many frames it has, as most MKV and WebM files don't, blama counts them; llama.cpp picks slightly different frames then.

On a card, pairs are looked at together: eight at a time with the usual 1,024 tokens for a picture, and about 18 with `--image-max-tokens 4096`. The weights then cross to the card once for all of them. With `--video` and `--profile`, blama says how long unpacking and each step of looking took. A video that comes back in the next request isn't unpacked or looked at again, while what blama saw of it is among the 512 MB it keeps, about 20,000 tokens. The server answers nothing else while ffmpeg works, which took 2.4 seconds for a minute of 1080p on four processor cores. On an RTX 4090, Ichor looked at a 20-second video in 5.3 seconds and Vulkan in 6.7.

Audio isn't possible: Glimmer has no part that hears, and Meta's page for it says so. Requests with `input_audio` are refused.

### On a graphics card

```sh
./blama --gpus                              # what Vulkan offers
./blama model.gguf -p "Hello" --gpu         # as many layers as should fit
./blama model.gguf -p "Hello" --gpu-layers 20
./blama model.gguf -p "Hello" --cuda        # with Ichor, on NVIDIA cards
```

`--cuda` turns on Ichor, blama's own CUDA engine, written in Blood and named after the blood of the Greek gods. There is no CUDA C++ in it. While blama starts, Blood code writes the card's programs instruction by instruction in PTX, NVIDIA's assembly language (`ptx.blood`), and the graphics driver turns them into machine code. So the width of the model's matrices is written into the programs as plain numbers, and waits, copies and registers are placed by hand. It is new. It needs an RTX 30 or newer, the graphics driver and nothing else, and does Glimmer in Q4_K only, all of it on the card. Every start checks its programs against known answers. Where anything is missing or wrong, blama says so and uses Vulkan. Pictures and videos go through Ichor too (`cuda_gaze.blood`), from their pixels to what Glimmer reads: in 16 bits, but for the pixels, which get 32. That takes about 690 MB next to the model with `--image-max-tokens 4096` and about 440 with the usual 1,024, by calculation. The start checks these steps like the others, and tries the picture file's own weights next to plain sums. Where that fails, or a picture file has another shape, blama says so and Vulkan looks at pictures on the same card, or the processor where Vulkan can't either, which is slow. `--image-exact` changes nothing with `--cuda`. Measured on an RTX 4090 on 26 December 2026 with Glimmer 1.5 and `--image-max-tokens 4096`, next to Vulkan looking on the same card: 5.3 seconds instead of 6.7 for a 20-second video, 1.3 instead of 1.8 for a picture of 4,015 tokens, and 0.5 instead of 0.7 for one of 1,600. The card's memory reached 19,534 MiB at most, other programs included. What the model gets differs from Vulkan mostly in a few heavy tokens, which small differences in rounding move around. For one page of small print it was held against the processor with nothing rounded: Ichor was 6.5% off and Vulkan 16.3%, and both under 1% without the 20 tokens that differed most.

Timed on an RTX 4090 on 25 December 2026, with Glimmer 1.5 and its drafter. Tokens a second, one run each. The columns for Ichor and llama.cpp are from one session, with blama `d34d20c` and llama.cpp b13678 (CUDA, the same drafter, keys and values in `q8_0`). Those for Vulkan are from earlier that day, with two numbers where three starts differed:

| prompt | reading, `--cuda` | reading, llama.cpp | reading, `--gpu` | writing, `--cuda` | writing, llama.cpp | writing, `--gpu` |
|---|---|---|---|---|---|---|
| 790 tokens | 5,437 | 2,848 | 3,689 | 309 | 268 | 268 |
| 3,959 tokens | 5,592 | 3,456 | 3,782 | 130 | 113 | 139 |
| 11,694 tokens | 5,250 | 3,516 | 3,553 to 3,572 | 262 | 249 | 217 to 241 |

Replies are worded differently, and some words are easier to guess, so writing speeds are partly chance. The card's memory peaked at 18.2 GB with `--cuda` and 18.8 with llama.cpp, about 1.9 of it other programs. A later build (`6d0c288`) read the same prompts at 5,507, 5,753 and 5,450. On 27 December, `72bc69a` and the newer llama.cpp b13729, with 16-bit keys and values, read other prompts of about 800, 4,000 and 12,000 tokens at 5,202, 5,375 and 5,280 against 2,759, 3,382 and 3,498 (medians, three times in each order), and blama wrote 1.2 to 1.5 times as fast.

Three things made Ichor faster than its first version, which read at 4,474, 5,070 and 4,869. Rounding, voting for the columns to keep apart and the feed-forward gate are one step for up to 64 tokens instead of three. Tokens go to the card as rows of the file (4 bits a number) and are unpacked there. And prompts are read 1,024 tokens at a time instead of 512, where the card has room, because that leaves fewer of an RTX 4090's cores without work.

That first version read its very first prompt, of 195 tokens, at only 622 a second. blama now reads a batch of made-up tokens before the first prompt, as it does with `--gpu`, and read that prompt at 3,255 and 3,508 after two starts.

`--card N` picks a card from the list. `--ctx N` sets aside room for a conversation of N tokens when deciding how many layers fit; without it that is 2,048, and the room doubles when a conversation outgrows it. Keys and values are kept as 32-bit floats, so long conversations need a lot of memory; see "Long conversations" below.

The GPU multiplies by full-precision vectors, where the CPU first rounds them to 8 bits. Scores from the two therefore differ slightly for packed formats, and the GPU's are the closer ones.

NVIDIA cards with tensor cores (RTX 20 and later) read prompts of 5 tokens or more on those, through `VK_KHR_cooperative_matrix`. They round weights and vectors to 16-bit floats, as llama.cpp does. Other cards, and older drivers, use ordinary shaders; `--gpus` says "matrix hardware" where it is used.

On a GPU, blama guesses the next tokens when the text repeats something from earlier in the conversation, and checks up to 7 guesses in one go, or up to 15 with `--guesses 15`. More than 7 are only made where at least the last 8 tokens have come up before. Only guesses the model would have written itself are kept. `--no-guess` turns this off. With a temperature above 0, matrix hardware's rounding to 16 bits can very occasionally tip a choice the other way.

A shader can keep to every rule and still come out wrong on some driver, and which one is fastest depends on the card. So when blama starts on a real card, it asks the card questions with known answers, on the model's own weights: first the plain shaders, checked against the processor, and then every variant for one vector and for a round of guesses. Those that are right are timed, the fastest are timed again, and the winner has to answer every question before it is used. Matrices with many rows and with few get a winner each. A variant that gets anything wrong for one kind of matrix, or writes where it shouldn't, is never used for that kind.

The choice is written to `gpu-….txt` in `%LOCALAPPDATA%\blama`, `$XDG_CACHE_HOME/blama` or `~/.cache/blama`, for this card, driver, set of shaders and sizes of weights. Later starts skip the race, but still ask the winner every question. Each variant's name is written down before it is tried, so one that brings down the driver or the computer is left out the next time. That also happens to a variant that was being tried when blama was stopped by hand. `--try-again` forgets the notes and tries everything, also on a software driver, where blama otherwise doesn't. `--profile` prints how each variant did, and `--layout N` picks one for rounds of guesses by hand, by the numbers that `--bench N` lists. On an RTX 4090, trying everything for Glimmer and its drafter took about 10 seconds, and later starts 1 to 2.

One variant uses 8-bit matrix hardware without losing much: `split.comp` cuts every number of a vector into two halves of 8 bits, which keeps about 15, and `round.comp` multiplies both and adds them up. The weights, which take most of the time, are read once for both. It is used where it beats the 16-bit shaders.

Four shapes of `round.comp` for each of these two uses also come with four spare words after every row in shared memory, so that tile loads don't wait for each other, and so does attention for a round of guesses (`glimpse.comp`). That made reading prompts much faster on an RTX 4090. For rounds it does less, since those mostly wait for weights: with `--round auto`, a round took 31.9 ms instead of 32.8 after 3,959 tokens, and 32.8 instead of 34.4 after 11,694 (median of three starts). About two thirds of that is attention.

`--round auto` rounds vectors to 8 bits while checking guesses, as llama.cpp and blama do on the CPU, with the fastest shader the card gets right. It can word things slightly differently, so blama only does it by itself for a model that was trained that way (see below), and `--round off` turns it off there too. On an RTX 4090, `--round 6,8,2` made the drafter write code at 92.7 tokens a second instead of 33.5. `--round WAY,SUBGROUPS,TILES` picks a variant of `bytes.comp` by hand, and is ignored if the card gets it wrong: on an RTX 4090 only ways 4, 6 and 7 of the eight come out right. `round.comp` is a second version, which fetches the next weights while it multiplies the last ones, because the first one spent most of its time there waiting for memory. With it, the same card wrote code at 154 tokens a second, and at 144 without `--round`, in the same words as without a drafter. These steps, and the one with halves, only work for Q4_K weights where each block of 256 has a single scale and offset, as in all the blocks sampled from Meta's Glimmer file. The card looks through all blocks at the start (`even.comp`), and the others are done the usual way.

Meta trained the INT4 version of Glimmer 1.5 for 8-bit vectors. The table of quantized versions on [Meta's own page for the file](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) (read on 25 December 2026) gives the INT4 activations as "Dynamic per-token symmetric INT8 across all linear layers": one scale for a whole vector, where blama is finer and uses one for every 256 numbers. So with that file, `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, blama turns `--round auto` on by itself and says so when it starts.

- What it brings: on an RTX 4090 with the drafter, blama wrote 7 to 24% faster in four tests, such as 184 tokens a second instead of 151 for code.
- What it costs: some replies are worded differently than with 16 bits. Measured with `--judge` on that card and file, the model's surprise didn't change on code (+0.0003 nats a token) and rose by 0.002 on a Python tutorial, each give or take about 0.001. Meta's page also says the same weights can be served with 16-bit vectors, which is what `--round off` does while checking guesses.
- How blama knows the file: by its weights, not its name. It reads 3 KB of each matrix and compares a checksum (`origin.blood`). Versions from others, such as Unsloth's or uncensored ones, were not part of Meta's training and keep 16 bits unless you ask for `--round auto`. So does Meta's file with a `--lora`.
- The drafter is rounded too, though Meta trained that one with 16-bit vectors. This can't change a word, since the model checks every guess, but may cost a few guesses. The speeds above include that.

Two more steps read prompts faster on cards with 8-bit matrix hardware. blama uses both by itself where the card can and the model has Q4_K weights; `--bulk off` turns them off. An RTX 4090 with Glimmer read prompts of 790 and 3,959 tokens at about 3,000 a second with them, against 730 and 590 for an earlier build without.

- `--bulk` multiplies Q4_K weights by batches of 17 tokens or more. It needs the same kind of weights as `--round`. It picks a shape of workgroup by the size of each matrix and batch, out of nine that the card checks and times at the start, and shares the work evenly over all cores, so that none waits for the last few workgroups (`stream.comp` and `mend.comp`, known as Stream-K, which llama.cpp uses too). It also puts the feed-forward gate and the rounding after it in one step. Those shapes keep each row of a tile four words longer in the card's shared memory than it needs, so that the eight rows a tile load reads at once don't wait for the same memory banks (llama.cpp pads its rows for the same reason). `--together` does the same. On an RTX 4090 with Glimmer and its drafter that took a quarter off the weight steps and off attention: 3,959 tokens were read at 3,711 a second (2,807 to 2,904 before, llama.cpp 3,416) and 11,694 at 3,570 (2,698 to 2,772 before, llama.cpp 3,469), each the median of three runs; llama.cpp's options are below, with the table on branching guesses. The best shape multiplied 118 to 124 thousand billion weights a second with longer rows and 82 to 86 without. Shapes with plain rows are only tried where the longer ones don't fit. `stream.comp` can also part the two weights of a byte before loading a tile; on that card it paid in one shape, the fastest for batches of 128 tokens, and the others of that kind are left to `--bench-prompts`. That times every shape, and prints how the card deals a tile's numbers out to its invocations (`probe.comp`), which no driver tells.
- `--together` lets 32 or 64 tokens of a prompt look back at earlier ones in one go, on 16-bit matrix hardware, and does the same for rounds of guesses (`glimpse.comp`). With 64, half as much of what earlier tokens left has to be fetched, and fewer pieces are loaded for each multiplication, but small batches leave more of the card idle. blama checks and times three shapes at the start and picks one for each batch (`--profile` lists them). On that card, 512 tokens after 1,536 took 0.30 ms a layer with 64 and 0.37 to 0.39 with 32.

Vectors are rounded to 8 bits in one of two ways. With `--bulk fine`, the one blama uses by itself, the number that stands far out in most blocks of 256 is left out of the scale they share, and what it then lacks is multiplied by its weight separately. That takes a look-up for every result. So for what goes into attention and into the feed-forward step, two thirds of the weights, the same column is left out for all tokens of a batch, the one where most have their largest number (`vote.comp`), and one look-up serves a row, which made that card read 7 to 9% faster. All this stays closest to the 16-bit text (see below). `--bulk auto` leaves that out: it read 12 to 14% faster on that card, but its text strays a little more. `--bulk GROUP,ROWS,VECTORS` uses one fixed shape, such as `256,128,128`, with `auto`'s rounding. Asking for `--bulk` or `--together` by name turns on only what is asked for.

`--bench-prompts N` times both on card N next to the steps they replace, and says whether their answers are right. It times `--bulk` with each way to round (one scale, the largest number apart, one column apart for all), and the rounding itself. `stream_tests.blood`, `bulk_tests.blood` and `together_tests.blood` run the compiled shaders with the 4090's matrix sizes on the card made of Blood code.

With a drafter, the guesses of a round may branch. The drafter gives 16 likely tokens for each place and says how well they go after each other. blama turns that into chances and checks the 15 guesses that the text is most likely to reach, so where the drafter isn't sure, there are several for one place. The idea is described for DFlash 2 drafters in [Arbora](https://arxiv.org/abs/2611.38735), which also trains a part for it; blama uses the drafter as it is. Each guess only sees the ones it follows (`sight.glsl`), and what is remembered of those that come true is then moved side by side (`tidy.comp`). `--one-chain` turns it off.

On an RTX 4090 with `--round auto`, blama wrote this many tokens a second (median of three starts, or one start where marked). llama.cpp's figures are from the same morning: build b13678 with CUDA, `llama-server -ngl 999 -fa on -ctk q8_0 -ctv q8_0 --spec-type draft-dflash --spec-draft-n-max 15 -ngld 999`, its cache for prompts off, median of three requests to a server that was already warm. The log names no batch size.

| after a prompt of | branches | `--one-chain` | llama.cpp |
|---|---|---|---|
| 3,959 tokens | 132 | 99 | 112 |
| 11,694 tokens | 242 | 253 | 246 |
| 195 tokens, code (once) | 177 | 181 | 157 |
| 790 tokens (once) | 322 | 319 | 262 |

A round takes the same time either way. At 11,694 tokens the ranges overlap (241 to 259 and 242 to 254). The texts part after a few dozen tokens, since 8-bit rounding differs between batches, and other words are easier or harder to guess, so part of these differences is chance. On the same text, by `tools/guesses.py`, branches get 17% more tokens a round than one chain at 3,959 tokens, 6% at 11,694, 7% for code, and none at 790.

`--log-guesses FILE` notes what a drafter weighed for every token it writes: the 16 likeliest tokens at each place, their scores, and how well they go after each other. It checks no guesses meanwhile, so it is slow. `tools/guesses.py` plays rounds on such notes, to see what other ways of using the guesses would be worth.

`--judge FILE` measures what that rounding does to the text. It reads the file in 16 bits, then again with each 8-bit step that `--round`, `--bulk` and `--together` turn on, and compares how surprising the model finds every next token, how far apart the chances it gives are, and how often its first choice stays the same. That says more than two replies side by side, where one near tie can word the rest differently. The steps for prompts are read twice, 32 tokens at a time like the 16-bit reading and 512 at a time like a prompt, since a column kept apart is chosen once for a whole batch. Give it several times for several texts; `--ctx N` sets how many tokens of each to read, 2,048 unless you say otherwise.

CUDA always rounds to 8 bits, so with `--cuda` this compares its three ways to do that: a scale for every 256 numbers with two columns or one kept apart, and one scale a token. To compare them with 16 bits too, read the same texts through Vulkan first and keep that in a file:

```
blama MODEL.gguf --judge FILE --judge-save FILE.notes
blama MODEL.gguf --cuda --judge FILE --judge-with FILE.notes
```

The texts, `--ctx` and the model must be the same both times. The file has the tokens of the texts in it.

Each way is read twice: 32 tokens at a time, like the 16-bit reading, and in batches as large as a prompt's. A column is chosen once for a whole batch, so the second is what a prompt gets. The table below is from before that, 32 at a time only.

On an RTX 4090, 8,192 tokens came out like this against 16 bits, whose surprise was 1.0675 (each read once, 32 tokens at a time, or 16 for checking guesses):

| rounding | surprise | same first choice |
|---|---|---|
| CUDA, two columns apart | +0.0008, give or take 0.0007 | 98.6% |
| CUDA, one column apart | +0.0015, give or take 0.0009 | 98.6% |
| CUDA, one scale a token | +0.0363, give or take 0.0043 | 93.1% |
| Vulkan, reading prompts | +0.0016, give or take 0.0007 | 98.8% |
| Vulkan, checking guesses | +0.0025, give or take 0.0012 | 97.8% |

One scale a token is what Meta names for this file, and its weight steps are about 13% faster, but it costs some twenty times as much. So `--cuda` uses it only with `--round token`. `--round auto` and `--round off` change nothing there: CUDA rounds as in the second row either way.

What rounding costs was also measured without a card, by rounding the same way inside llama.cpp on a processor, with Glimmer 30B in Q4_K_XL and 3,328 tokens of a story, code, a README and a tutorial. The model's surprise is in nats a token, where lower is better:

| one scale for | surprise | chances apart (KL) | same first choice | sure choices changed, of 2,459 |
|---|---|---|---|---|
| 256 numbers (`--round auto`, `--bulk auto`) | +0.0040, give or take 0.0032 | 0.0087 | 97.3% | 24 |
| 32 numbers (llama.cpp's CUDA code) | +0.0010, give or take 0.0014 | 0.0019 | 98.6% | 13 |

"Give or take" is one standard error. The largest number of each block kept apart (`--bulk fine`) was measured on the first 1,024 tokens of the tutorial, the text where rounding shows most:

| rounding | surprise | chances apart (KL) | same first choice | sure choices changed, of 955 |
|---|---|---|---|---|
| one scale for 256 | +0.0122, give or take 0.0089 | 0.0166 | 96.0% | 18 |
| one scale for 32 | +0.0028, give or take 0.0035 | 0.0035 | 98.5% | 8 |
| one for 256, the largest apart | +0.0020, give or take 0.0038 | 0.0027 | 98.5% | 4 |
| the same, with a shared column where `--bulk fine` uses one | +0.0027, give or take 0.0039 | 0.0041 | not noted | 6 |

So none is clearly worse than 16 bits on these texts, but `--bulk fine` moves the model's choices about a quarter as far as `--bulk auto`. The file was Unsloth's, not Meta's.

With `--drafter FILE.gguf`, blama takes its guesses from Glimmer's DFlash 2 drafter instead, the file llama.cpp takes with `--spec-type draft-dflash`. It runs on the card next to the model, through CUDA too with `--cuda`, so the whole model has to fit there, and needs about 2 GB more. `--guesses N` sets how many tokens are guessed at once, up to 15, and with `--cuda` and a drafter up to 31. Unless you say otherwise, it is 15 with a drafter, and 7 without. The drafter still looks 15 places ahead, and blama takes more than 15 branching guesses only in rounds where the chances of the others add up to more than their time, taken as 8% of a round. That share is an estimate. On an RTX 4090, 31 guesses instead of 15 wrote eight kinds of text 1.7% faster on average, from 12% faster for a table to 9% slower for an explanation, timed twice each, so that isn't the default. `tools/guess_race.py` times it. On small random models its guesses are identical to llama.cpp's, except where llama.cpp rounds and two tokens are nearly tied (`tools/drafter.py` writes such models). Where the last 32 tokens have come up before in the same order, blama copies what followed then instead of asking the drafter, which saves the drafter's share of the round.

When it starts, blama reads a batch of made-up tokens, so that the card is awake and its shaders ready before the first prompt. While the card reads one batch of a long prompt, the processor prepares the next, and only the last batch gets scores.

`--bench N` times card N's matrix steps by themselves on random weights, for tuning the shaders. `--profile` times every step on the card's own clock while it answers a prompt, and prints where the time went.

### Long conversations

39 of Glimmer's 52 layers only look back 2,048 tokens. On a card, blama lets them forget the rest (`forget.blood`). They share a rolling memory of 5,120 tokens, whose last 2,048 move to the front when it is full. The other 13 layers remember everything, and so do layers on the CPU.

| tokens in the conversation | every layer remembers all | with forgetting |
|---|---|---|
| up to 4,096 | 416 MB | 416 MB |
| 8,192 | 832 MB | 598 MB |
| 32,768 | 3,328 MB | 1,222 MB |
| 131,072 | 13,312 MB | 3,718 MB |

These are calculated from the sizes of the buffers for keys and values. On an RTX 4090 with room for 16,384 tokens, forgetting saved 0.9 GB. Room is set aside in steps that double, so a conversation of 40,000 tokens takes as much as one of 65,536. Weights and working space come on top.

Forgetting itself changes no reply. `forget_tests.blood` compares the scores with and without it, bit for bit, and proves for a small conversation that no layer ever misses a token it looks at.

Still, two starts of blama on a real card can word a long reply differently, with or without forgetting. When it starts, blama times the shapes that `--bulk` can use, and goes by that when it picks one for each matrix and batch, so a near tie can go either way. Workgroups that stop inside a tile add the same numbers in another order. For a matrix of 6,656 rows by 4,096 columns and 426 tokens, results of up to 2.6 then differed by 0.0000007 at most between two shapes, on a software driver. Sooner or later that can tip the choice of a word. `--bulk 256,128,128` leaves nothing to the clock there, which makes two starts easier to compare. It rounds as `--bulk auto` does.

What forgetting costs:

- **Going back can mean rereading.** Up to 5,120 tokens, a conversation can be taken back to any point. A longer one only goes back to where the rolling memory last moved, or to the end of one of the last four prompts, and blama rereads what comes after that. So dropping the thoughts from the last reply, or asking for it again, stays quick. Changing something before those four prompts means reading everything again: at the speed above, about 40 seconds for 100,000 tokens.
- **The same long instructions in a new conversation** are read again the first time, if the last conversation outgrew the 5,120 tokens. The point where the two part then counts as the end of a prompt, so going back there is quick while it is among the last four.
- **Some of the computer's own memory.** What the layers saw at the end of a prompt is kept there once the card forgets it: 166 MB for each of up to four, and only in conversations of more than 5,120 tokens.
- **A short pause.** Every 2,500 tokens or so, 156 MB move within the card, and sometimes another 166 MB to the computer. While reading a prompt of 11,690 tokens on an RTX 4090, that made no measurable difference. A move while a reply is being written hasn't been timed there yet.

`--remember-all` turns it off. That suits conversations whose earlier parts change often, if the card has the memory.

### Going back to an earlier conversation

A card only has room for a few conversations, so when no place is free for it, a prompt from another chat, or an app that asks for a title in between, used to mean reading everything again on the way back. With `--serve` and `--cuda`, blama first copies the conversation to the computer's own memory, and copies it back when a prompt goes on with it (`cuda_attic.blood`). Of the layers with a window, only what they can see from the end of the last prompt and from the end of the conversation is kept, and the drafter's memory comes along.

- **What it takes:** about 14 MB for every 1,024 tokens, plus up to 190 MB for the layers with a window, plus what the drafter remembers. Without a drafter that makes roughly 270 MB for 11,700 tokens. `--cache-ram N` sets how many MB all of them may take together (4,096 unless you say otherwise, 0 for none, as with llama-server's option of that name). The memory is taken as it is needed, and is not given back before blama ends. The conversation unused for the longest goes first.
- **What it saves:** on an RTX 4090 with the drafter, a reply in a conversation of 9,500 tokens began after 38 and 45 ms instead of 1.8 seconds, and in one of 5,800 after 42 ms instead of 1.1 seconds. About 25 ms of that went into reading the 16 or so new tokens. The first time a conversation is put away took 33 ms more, probably because the memory is set aside then.
- **New chats:** chats of one app begin alike, with its instructions and tools. If those have 512 tokens or more, blama puts a copy of the system message away by itself once it has read it. A new chat with the same one, or another person's with `--at-once`, only reads what comes after. The idea is from [llama.blood](https://github.com/Heman10x-NGU/llama.blood), where up to 16 agents share the text they begin with. Without that, the card only finds such a beginning again by itself from the third chat on, and no longer once another app's chat came between. On an RTX 4090, the second chat with the same 9,600 tokens was read in 0.75 seconds instead of 2.49. Later ones took 0.68 to 0.73 seconds, 14 to 34 ms more than without. With two such apps taking turns, new chats were read in 0.69 to 0.72 seconds instead of 2.45 to 2.46. System messages that no other prompt has had yet are kept four at a time, so an app that writes the time into its instructions doesn't fill the memory with them.
- **What it doesn't do:** conversations of fewer than 512 tokens are read again. A conversation can be taken up at the end of its system message, at the end of its last prompt, or anywhere after that as far as the prompt is the same. If something between those was changed, all that follows the system message is read again, except in short conversations of up to about 2,000 tokens. `--gpu` without `--cuda` doesn't have this yet, and nothing outlasts blama itself.

Replies can be worded differently than after rereading, as with any two ways to cut a prompt into batches: the numbers of a batch are rounded together. In the test above, 4 of 9 were. Saving itself changes nothing. `cuda_attic_tests.blood` follows every copy on a card made of Blood code, through 180 prompts in up to four mixed conversations, and compares conversations that came back with ones that were never interrupted: what the model and the drafter remember and the scores of the next batch are the same to the bit.

### With a LoRA

```sh
./blama model.gguf --lora adapter.gguf -p "Hello" --gpu
```

`--lora-scale X` applies more or less of it. The LoRA is added while running, so the model file stays as it is. It must be a GGUF LoRA for the model's own family, and may adjust the attention and feed-forward matrices only; anything else is refused.

On a card, `lower.comp` does the first half of an adjustment, a few long rows whose columns are shared out, and `raise.comp` adds the second half right to the result. General matrix shaders share out rows, so with a LoRA of 2 rows most of the card had nothing to do: an RTX 4090 read a prompt of 195 tokens at 720 a second with such a LoRA and 2,014 without. With these two it reads that prompt at about 2,000 to 2,100 with the LoRA.

### Several people at once

A server with `--cuda --at-once 4` answers up to four conversations at the same time. Without `--at-once` they wait for each other. Each has a memory of its own on the card. All of their next tokens go through the weights in one batch: those have to be fetched from the card's memory once either way, which took an RTX 4090 190 microseconds for one token, 187 for 16 and 197 for 32. Only attention looks at each conversation by itself, so nobody sees anything of the others.

- **Speed.** Alone, nothing changes. Together, everybody's guesses share a batch of 64 tokens: 16 for each of four people, which is what one person's round has by default. The drafter still guesses for one after the other. Measured on an RTX 4090 with the drafter and 300 tokens each: one person got 141 tokens a second, two together 234 (124 each) and three together 232 (89 each), so more than two gained nothing there. On 27 December, in another test with a different question for everybody, two got 173 together and four got 263 (`tools/sides`). A fourth had to wait for memory at `--ctx 32768` with pictures on: 212 in all. `python tools/crowd.py PORT` measures it, on a server started with `--at-once 4`.
- **Memory.** A second conversation is only given memory when a request comes in while the others are busy, and keeps it from then on: about 0.45 GB with `--ctx 16384` and 0.7 GB with 32,768. If that would leave less than 768 MB of the card free, the request waits its turn instead, and blama says so with the numbers.
- **Long prompts.** While somebody else's reply is being written, a prompt is read 512 tokens at a time, in turns with it. So that reply goes on, but slowly, until the prompt is read. Of several prompts, the shortest goes first.
- **Wording.** blama rounds a batch's vectors to 8 bits, with one column of each block kept apart that the whole batch agrees on. So who else is being answered can change the last digits of a score, and now and then the wording of a reply, as it already does between a prompt read in one batch or in two. With `--round token` neighbours can't change a bit, but how many tokens a batch has still can. `blama MODEL.gguf --cuda --judge FILE --judge-together 4` compares what a conversation gets next to three others with what it gets alone, and with how much it changes alone when it is read in other batches. On an RTX 4090 with 3,068 tokens of this page, `--round token` gave every token the same scores to the bit with other neighbours. By default the likeliest token was the same as alone for 98.57% of the tokens, against 98.60% when read alone in smaller batches, and the text was as unsurprising as before (-0.0001, give or take 0.0010).

With `--gpu` or on the processor there is room for one conversation, and requests wait for each other.

### The API

`--serve PORT` answers these, in the shapes llama-server uses:

| | |
|---|---|
| `POST /v1/chat/completions` | OpenAI's chat |
| `POST /v1/responses` | OpenAI's Responses, which newer agents use, with thinking, tools, pictures and streaming |
| `POST /v1/messages` | Anthropic's messages, with thinking, tools, pictures and streaming |
| `POST /v1/completions` | text that goes on from a `prompt`: text, a list of tokens, or a list of both |
| `POST /completion` | the same as llama-server has it, with `n_predict` and `return_tokens` |
| `POST /v1/messages/count_tokens`, `/v1/chat/completions/input_tokens`, `/v1/responses/input_tokens` | how many tokens such a request has, without answering it |
| `POST /tokenize`, `/detokenize`, `/apply-template` | text to tokens and back, and the prompt a chat becomes |
| `GET /health`, `/v1/models`, `/props` | whether it is ready, and what the model is and can do |
| `GET /slots`, `/metrics` | what each conversation is doing, without its text, and the totals since the start, for Prometheus |

`/v1/health`, `/models`, `/chat/completions`, `/chat/completions/input_tokens`, `/responses`, `/responses/input_tokens` and `/completions` (for `/completion`) work too, as in llama-server.

- **Choosing tokens.** Every kind of request can set `temperature`, `top_k`, `top_p`, `min_p`, `seed`, `repeat_penalty` (or `repetition_penalty`), `repeat_last_n`, `presence_penalty` and `frequency_penalty`. They do what they do in llama.cpp, in its order: tokens that came up already lose first, then `top_k`, `top_p` and `min_p` leave tokens out, and the temperature comes last. What a request leaves out is as the server was started, with `--temp`, `--top-k`, `--top-p`, `--min-p`, `--seed`, `--repeat-penalty`, `--repeat-last-n`, `--presence-penalty`, `--frequency-penalty` and `-n`. Without those it is what the model's file says under `general.sampling`, and then as in llama-server: a temperature of 0.8, and another seed each time. A prompt in the command (`-p`) still gets the likeliest words unless `-t` says otherwise. `top_k` is 64 at most, also for 0, since the card picks out the 64 likeliest tokens, and the penalties look at those 64 only. Meta recommends 64 for Glimmer 1.5, with a `temperature` of 1.0 and a `top_p` of 0.95, which is `--temp 1 --top-k 64`.
- **Likelihoods.** `logprobs` and `top_logprobs` in a chat, `logprobs` in a completion and `n_probs` in llama-server's own say how likely each token of the answer was, and up to 64 others in its place. They count before anything is left out, as in llama-server, and don't cover thoughts. A chat with them is slower, since every score has to come back from the card.
- **Responses.** `input` as text or as items (messages, `reasoning`, `function_call`, `function_call_output`), `instructions`, function `tools`, `tool_choice`, `reasoning.effort`, `text.format`, `max_output_tokens` and llama-server's `extra_params` are used. This server keeps no replies, so `previous_response_id` is refused, and clients have to send the whole conversation. Tools of other kinds, such as OpenAI's web search, are left out, as in llama-server.

- **Messages.** `system`, `tools`, `tool_choice`, `stop_sequences`, and `max_tokens` (4,096 unless set) are used. `output_config` can set the `effort`, where `max` means `xhigh`, and a JSON schema as the `format`. `thinking` only counts when it is `disabled`, which means the least effort: Glimmer always thinks a little, and a `budget_tokens` is ignored. Tools that Anthropic runs itself, such as its web search, are refused. A reply that a stop text ended says `stop_sequence`, as Anthropic's does; llama-server says `end_turn`.
- **Completions.** One prompt and one answer in a request. `echo`, `suffix`, and `n` or `best_of` above 1 are refused. The prompt goes to the model as it is, without its chat format.
- **State.** `n_ctx` is what `--ctx` says, or without it the length the model was trained for, since the room grows as needed. `/metrics` has those of llama-server's numbers that blama knows, and both pages are there without an option.

- **Keys.** With `--api-key KEY`, or `--api-key-file FILE` with one on each line, a request must bring a key as `Authorization: Bearer KEY` or `X-Api-Key: KEY`. `/health` and `/v1/models` answer without, as in llama-server. blama answers only this computer either way. A key on the command line can be seen by other programs, so a file is better.

There are no embeddings and no reranking yet.

### Behind llama-swap

```yaml
models:
  glimmer:
    cmd: C:\path\to\blama.exe C:\path\to\model.gguf --serve ${PORT} --gpu
```

A `cmd` written for llama-server works too, with only the program changed: see [Coming from llama.cpp](docs/from-llama-cpp.md). `/health` answers once the model is loaded, which is what llama-swap waits for. Replies are written one after the other, or up to N at the same time with `--cuda --at-once N` (see "Several people at once"). A request that starts like an earlier one that is still remembered only reads the part that differs. Fields that blama doesn't know are ignored.

### Tool calls

Send `tools`, and optionally `tool_choice` and `parallel_tool_calls`, to `/v1/chat/completions`, then send each result back as a `tool` message. The model can only address tools that were offered. Its arguments are not forced to fit their schema, so check them as you would any input. A streamed call arrives whole, in one event. If the model writes a call that can't be read, its text is returned as the answer.

### Replies in a fixed form

Send one of these to `/v1/chat/completions`, as you would to llama-server:

- `response_format`: `{"type": "json_schema", "json_schema": {"schema": ...}}` for JSON that fits a schema, or `{"type": "json_object"}` for any object, with or without a `schema` beside it
- `json_schema`: the schema itself
- `grammar`: rules in llama.cpp's GBNF

Tokens that don't fit are never chosen, so a reply that ends with `stop` fits, as far as the rules below go. One that ends with `length` was cut off. Glimmer still thinks first, freely, and guessing ahead goes on. The model isn't told about the schema, so say in a message what you want.

Members come in the order of the schema. As in llama.cpp, `minimum` and `maximum` count only for whole numbers, `multipleOf`, `uniqueItems` and `not` are ignored, and a date only looks like one (February 31 passes). A `pattern` that can't be turned into rules allows any text. None of this goes together with `tools`.

Measured on an RTX 4090 with the drafter, seven requests for JSON, with the same requests, once each, to llama.cpp's CUDA build (b13678, with the drafter and keys and values in `q8_0`) for comparison: the six replies that ended all fit, and the seventh, a story, ran into its limit of 1,500 tokens. Without the story, blama wrote 235 tokens a second without a schema and 237 with one; llama.cpp wrote 184 and 166. With it, that was 209 and 215 against 165 and 138. A round took 29.2 ms without and 28.8 with a schema. Without a schema, none of the replies had the shape that was wanted. `python tools/shapes.py MINUTES ./blama model.gguf --cuda` measures it, and with `URL` in place of the program and what follows, on a server that runs already.

### Thinking

Glimmer thinks before it answers. `--effort low`, `medium`, `high` or `xhigh` sets how much, and a request can choose for itself with `reasoning_effort`, where `minimal` and `none` also mean `low`. Without either, a server lets it think at `xhigh`, as Glimmer 1.5's own template and llama-server do, and a prompt in the command (`-p`) at `low`. A reply ends after 8,192 tokens unless the request sets `max_tokens` or the server was started with `-n`.

## Windows

`.github/workflows/windows.yml` builds and tests `blama.exe` on GitHub. It only runs when started by hand (Actions, Windows, Run workflow), and keeps the program for 3 days. To build it yourself, see Blood's [Windows guide](https://github.com/anomalyco/blood/blob/HEAD/docs/windows-bootstrap.md).

## Tests

```sh
blood test --timeout 150
```

`python tools/works.py ./blama` checks the finished program without a card or a real model and says what works, and `python tools/docs.py` compares the documentation with the program. [Testing](docs/testing.md) is the short version of this section.

`dot_tests.blood` fills weight rows with random bytes and checks each fast kernel against plain unpacking and multiplying. `gpu_tests.blood` does the same on the first card Vulkan offers, and passes without checking anything when there is none.

`race_tests.blood` proves the choice between variants: `verify` walks through every course a race between three of them can take, where each may be right, wrong at once, wrong only for some weights, or bring the computer down, with restarts in between. Only a right one is ever used, and a right one is found if there is any. `trial_tests.blood` plants shaders that leave out half the rows on the first card Vulkan offers, and checks that they lose although they are the fastest.

`bytes_tests.blood`, `round_tests.blood` and `split_tests.blood` run the compiled 8-bit shaders on a card made of Blood code, with the 4090's matrix sizes and unknown weights, and prove them right for the sizes they try. That says nothing about the driver: all eight ways of `bytes.comp` pass there, and five of them are wrong on the real card. Hence the check at the start.

`order_tests.blood` proves that the GPU may start and finish the steps of a token in any order its waits allow without changing what a step reads, and that no wait can go. It runs the real code for all of Muse Glimmer on a device that only takes notes, so it needs no card, and lets Blood's `verify` package try every order. The proof rests on a table of what each shader reads and writes, which a last test checks on a card. The same is proved for rounds of 1 to 15 guesses with Glimmer's drafter.

`rollback_tests.blood` proves that wrong guesses leave no trace in a small conversation: `verify` walks through every order of rounds, right and wrong guesses, and edits to earlier text, with memories of a few tokens. Another test runs the shaders on a small random model after different wrong guesses, and wants the same bits as without any.

Mesa's software driver has matrix hardware too, in 8 by 8 tiles (checked with 26.3), so that shader can be checked without a card.

`tools/compare.py` writes small random models in every format, then compares whole-model scores with the same weights unpacked, and a LoRA with the same LoRA already added to the weights: `pip install gguf numpy`, then `python tools/compare.py ./blama --card 0`.

`tools/pictures.py` writes small random models with Glimmer's picture part, and compares what the processor and a card make of pictures and videos: `python tools/pictures.py ./blama --card 0`. With `--llama FOLDER`, it also compares both that and whole replies with a build of llama.cpp. It needs `pillow` and ffmpeg too.

`tools/forget.py` holds a long conversation with a small random model through the server, changes earlier parts of it, and wants the replies of a server that has just started.

`tools/back.py` times going back to an earlier conversation through the server, and compares the replies with those of a server that keeps none: `python tools/back.py OUT.txt 10 ./blama model.gguf --cuda`.

`tools/begin.py` times new chats that share a long system message, with and without `--cache-ram`: `python tools/begin.py ./blama model.gguf --cuda --ctx 16384`.

`tools/calls.py` makes tiny models that each recite a fixed reply, and checks what the server makes of it: thinking, tool calls, streaming, JSON schemas, refusals, and the other ways to ask, such as Anthropic's messages. With `--template`, it also compares blama's prompts with those of Glimmer's template (needs `jinja2`).

## Files

The program is in `src/`, its tests are in `tests/` with the same folders, and `package.blood` at the top is where a build starts.

### `src/`

- `main.blood`: the command line

### `src/server/`: what apps talk to

- `serve.blood`: the server with OpenAI's chat
- `api.blood`: the other ways to ask it, such as Anthropic's messages and plain completions, and the pages about its state
- `responses.blood`: OpenAI's Responses, which newer agents use
- `chat.blood`: conversation formats
- `grammar.blood`, `schema.blood`: rules that a reply has to keep to, and making them from a JSON schema
- `tools.blood`: read-only file tools a model may call, not connected to anything yet
- `stand_in.blood`: llama-server's options that are passed over

### `src/model/`: the model on the processor, and what every engine shares

- `quant.blood`: number formats and matrix multiplication
- `tokenizer.blood`, `unicode_table.blood`: text to tokens and back
- `model.blood`: loading, the transformer itself, choosing tokens
- `forget.blood`: what layers that only look back so far may forget, and going back to earlier text
- `guess.blood`: guessing tokens ahead
- `origin.blood`: recognising Meta's INT4 Glimmer by its weights
- `judge.blood`: comparing 8-bit readings of a text with 16-bit ones

### `src/vision/`: pictures and videos

- `eyes.blood`: loading Glimmer's picture part, preparing pictures, and looking at them on the processor
- `gaze.blood`: looking at them on a graphics card
- `film.blood`: taking videos apart with ffmpeg

### `src/cuda/`: Ichor, the CUDA engine (only used with `--cuda`)

- `ptx.blood`, `cuda.blood`: the base: writing programs for NVIDIA cards in PTX, and calling CUDA's driver
- `cuda_model.blood`, `cuda_pass.blood`: a Glimmer's weights and working numbers on such a card, and a whole pass through it
- `cuda_read.blood`, `cuda_few.blood`, `cuda_round.blood`, `cuda_plan.blood`, `cuda_weigh.blood`: multiplying by its weights there, for many tokens and for a few, rounding vectors to 8 bits for that, and choosing between them. The first two follow ninfer's `fq4_gemm.cu` ([JGamboa/ninfer-4090-windows](https://github.com/JGamboa/ninfer-4090-windows), Apache License 2.0, in `LICENSE-ninfer`), rewritten as PTX and changed
- `cuda_look.blood`, `cuda_steps.blood`, `cuda_past.blood`, `cuda_bend.blood`: attention there, the small steps between, what is remembered, and LoRAs
- `cuda_talk.blood`, `cuda_attic.blood`: all that belongs to one conversation there, and conversations put away in the computer's memory
- `cuda_draft.blood`, `cuda_half.blood`: the drafter there, and multiplying by its weights in 16 bits
- `cuda_gaze.blood`: pictures and videos there
- `cuda_bench.blood`, `cuda_*_cases.blood`: questions with known answers that a card is checked with

### `src/vulkan/`: the older engine, not supported

- `vulkan.blood`: calling the Vulkan driver
- `gpu.blood`: the transformer on a graphics card
- `draft.blood`: Glimmer's drafter, on the GPU
- `recall.blood`, `prompt.blood`: attention for a few new tokens, and reading a prompt many tokens at once
- `layout.blood`, `round.blood`: the variants of the matrix steps for one vector and for a few, and the shapes of the 8-bit step
- `trial.blood`: asking the card questions with known answers, and timing the variants
- `race.blood`: choosing between them, and the notes that later starts read
- `bench.blood`, `recall_bench.blood`, `prompt_bench.blood`: timing those steps
- `spirv.blood`: the compiled shaders

### Elsewhere

- `shaders/`: the Vulkan engine's GPU programs. After changing one, run `shaders/build.sh` to remake `spirv.blood`
- `tools/`: checks and measurements written in Python
- `docs/`: [the documentation](docs/README.md)
- `site/`: the website

## License

blama is under the MIT License, in `LICENSE`, with these exceptions:

- `cuda_read.blood` and `cuda_few.blood` follow ninfer's `fq4_gemm.cu`, rewritten as PTX and changed. What comes from ninfer stays under the Apache License 2.0, in `LICENSE-ninfer`. Both files say so at the top, and that notice has to stay there.
- The skill in `.claude/skills/blood-anything` has a license of its own next to it.

llama.cpp is MIT licensed. The number formats and Glimmer's structure were worked out from its source.
