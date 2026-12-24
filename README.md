# blama

A small language-model engine written in [Blood](https://github.com/anomalyco/blood). It reads the same GGUF files as llama.cpp and runs them on the CPU.

It is a new, much smaller program that follows llama.cpp's file format, tokenizer rules and arithmetic. It is not a full port.

## What works

| | |
|---|---|
| Model families | `llama` (Llama-style models such as SmolLM2), `muse-glimmer` (Muse Glimmer 1.0 and 1.5, text only) |
| Number formats | F32, F16, Q8_0, Q4_0, Q5_0, Q4_K, Q5_K, Q6_K |
| Tokenizers | SentencePiece, GPT-2, SmolLM, and the o200k-style splitter Glimmer uses |
| Running | several threads, conversation memory, temperature / top-k / top-p |
| Serving | `GET /v1/models` and `POST /v1/chat/completions`, on this machine only |

## What doesn't

GPUs, images and video, streaming replies, speculative decoding (Glimmer's DFlash drafter), tool calls, mixture-of-experts models, stretched context (rope scaling, so no Llama 3.1 or later), and most of the model families llama.cpp knows. Chat formatting is built in for Glimmer and ChatML; the model's own Jinja template is not read.

## Use

```sh
blood build blama.main -o blama
./blama model.gguf -p "Why is the sky blue?"
./blama model.gguf -p "Once upon a time" --raw -n 100 -t 0.8
./blama model.gguf --serve 8000
```

On a CPU with AVX-512 VNNI (Intel Ice Lake, AMD Zen 4, or newer), build with `BLOOD_CPU=icelake-server` for more speed. That build won't run on older CPUs.

## Tests

```sh
blood test
```

`dot_tests.blood` fills weight rows with random bytes and checks each fast kernel against plain unpacking and multiplying.

## Files

- `quant.blood`: number formats and matrix multiplication
- `tokenizer.blood`, `unicode_table.blood`: text to tokens and back
- `model.blood`: loading, the transformer itself, choosing tokens
- `chat.blood`: conversation formats
- `serve.blood`, `main.blood`: the API and the command line

llama.cpp is MIT licensed. The number formats and Glimmer's structure were worked out from its source.
