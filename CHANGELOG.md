# Changelog

> **Alpha software, without any warranty.** Read the [disclaimer](DISCLAIMER.md).

Speeds here were measured on one RTX 4090 with Muse Glimmer 1.5, each on the build named. They are comparisons of blama with an earlier blama, not with llama.cpp.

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
