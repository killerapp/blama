# Changelog

> **Alpha software, without any warranty.** Read the [disclaimer](DISCLAIMER.md).

Speeds here were measured on one RTX 4090 with Muse Glimmer 1.5, each on the build named. They are comparisons of blama with an earlier blama, not with llama.cpp.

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
