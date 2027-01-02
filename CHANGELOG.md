# Changelog

> **Alpha software, without any warranty.** Read the [disclaimer](DISCLAIMER.md).

Speeds here were measured on one RTX 4090 with Muse Glimmer 1.5, each on the build named. They are comparisons of blama with an earlier blama, not with llama.cpp.

## Not released yet

- Building blama now takes Blood 0.0.30. Two lines in the server changed since 0.0.28. It has not been run on a graphics card.

### Changed

- **Copying from earlier text starts sooner and goes further.** With a drafter, blama copies what followed an earlier passage once 16 tokens match instead of 32, up to 31 tokens at a time instead of 15, and asks for a longer match after a copy that goes wrong. Meant for replies that repeat long passages, such as a file rewritten with a few changes. The idea and numbers are [Ember](https://github.com/Kryzern/ember-engine)'s. It has not been tested, timed or run on a graphics card.

### Added

- **`--both`, experimental: each feed-forward step on two NVIDIA cards.** Brad Bouldin's idea and first code, moved to today's engine. The first card keeps only its half of those weights, `--judge` works with it, and every start with it checks the split step before using it. It has not been run on two real cards.

## 0.1.5, 30 December 2026

Brings blama closer to llama.cpp's behaviour and builds with Blood 0.0.28. No speeds were measured. **The exact 0.1.5 files have not been run on a graphics card.**

### Changed

- **`-t` is now the number of threads, as in llama.cpp, and no longer the temperature.** It changes nothing, and blama says so. A command that used `-t 0.8` for the temperature needs `--temp 0.8`. A `-t` that isn't a number is an error.

### Fixed

- Every chat completion has an id of its own, instead of all being `chatcmpl-blama`.
- A video or picture that turns out bad partway through a prompt fails only that request, with llama-server's `server_error`. It was reported as a failure of the graphics card, and the conversation was forgotten.
- A picture or video that can't be opened gets 500, as from llama-server, and not 400. One that was sent before is opened again before the answer begins.

## 0.1.4, 30 December 2026

Timed on 30 December 2026 on build `325e1bf` against `5ef0a52` (0.1.3), in one session with the builds taking turns. `325e1bf` also had a trial that only `--bench-cuda` used, which has been taken out since. **The exact 0.1.4 files have not been run on a graphics card.**

### Faster

- Writing with the drafter at temperature 1, Glimmer's own setting: 131 tokens a second instead of 119, or 10% faster (give or take 1.7), over eight kinds of text with four seeds each. blama now trusts the drafter's later guesses less.
- Writing without the drafter: 48.5 tokens a second instead of 45.9 after a short prompt, and 48.1 instead of 45.6 after 3,959 tokens. The step for one token loads only that token, the next weights are asked for early, a block's scale and offset take 4 bytes instead of 8, and one step uses 13 warps instead of 4.
- Reading with the drafter: about 6% faster at 3,959, 11,694 and 60,063 tokens (6,029 instead of 5,673 a second at 3,959), 5% at 790, and 21% at 195, which used to be read in groups meant for few tokens.
- Starting and writing one token takes 6.5 s instead of 8.6 (median of three runs of the whole program). All of the processor's threads now check the weights.

It also takes less of the card's memory: at most 19,717 MiB instead of 20,086 with 60,063 tokens.

### Changed

- **Replies can be worded differently from 0.1.3, even at temperature 0**, because some sums are taken in another order. After the short prompt they were the same; after 3,959 and 11,694 tokens they were not. On 100 GSM8K questions 99 were answered right, and 97 by 0.1.3.
- With other words, the drafter also guesses better or worse. At temperature 0 and with the drafter, blama wrote 7% slower than 0.1.3 after the prompt of 3,959 tokens, and 30% faster after the one of 11,694.

## 0.1.3, 30 December 2026

Timed on the build just before the version number changed (`74cffdd`) against `cbbdf66`, the code of 0.1.2. **The exact 0.1.3 files have not been run on a graphics card.**

### Faster

- Starting with Glimmer, the drafter and the picture file takes 7.7 s instead of 9.3 (median of 5 starts, with the model file already read once). Weights now go to the card in larger pieces that overlap with reading them.
- A request that sends a picture again doesn't prepare it again: in a short chat, about 45 to 50 ms instead of 61 to 74.
- Finding special tokens takes one pass through the text, not one for each token. On the processor alone, 130 KB of text with 1,921 special tokens went from 97 ms to 0.4 ms.
- Very long unbroken runs of text are cut into tokens far sooner: 20,000 of one letter went from 1.7 s to 7 ms on the processor.

Replies at temperature 0 were identical in 33 requests, with pictures among them, and reading and writing speed were unchanged.

## 0.1.2, 30 December 2026

**The exact 0.1.2 build has not been run or timed on a graphics card.**

### Faster

- Writing one token at a time starts 10 programs a layer instead of 14, and its largest step uses 16 warps for each 16 rows instead of 8. On build `850e536`, writing was 5 to 6% faster without the drafter and 1.6 to 1.8% with it. That build also had a change to the same step that showed no clear gain and is not in 0.1.2.
- Reading long prompts: the drafter no longer goes through text it will never look back at. On build `ec0fefd`, reading was about 2% faster at 4,000 tokens and 5 to 6% at 12,000 and 23,000, and no different at 800.

### Changed

- **Without the drafter, replies can be worded differently from 0.1.1**, even at temperature 0, because sums are now taken in another order. On build `850e536`, most long replies differed, and 19 of 20 GSM8K questions were answered right. With the drafter, replies were the same as before, with 98 of 100 right.
- On a long prompt, if a later request goes back to well before the end of an earlier one in the same conversation, the drafter may guess worse for a while.

### Inside

- Ichor, the CUDA engine, is now a package of its own, in `ichor/`.
- `--bench-cuda` also times other shapes of the one-token step.

## 0.1.1, 29 December 2026

- The Vulkan engine is removed. A graphics card is used only through Ichor, for NVIDIA cards.
- Where Ichor can't run, blama says why and stops.

## 0.1.0, 28 December 2026

The first alpha release.
