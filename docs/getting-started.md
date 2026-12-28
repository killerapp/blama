# Getting started

> **Alpha software, without any warranty.** See the [disclaimer](../DISCLAIMER.md).

## What you need

- Windows 10 or 11, or Linux with glibc 2.34 or later (Ubuntu 22.04, Debian 12, RHEL 9 or newer), on an x86-64 processor (Intel Haswell, AMD Zen, or newer). Macs aren't supported; [pull requests are welcome](../CONTRIBUTING.md#a-mac-version).
- [Blood](https://github.com/anomalyco/blood) 0.0.25, the version blama is built and tested with. Another one may not compile it.
- For Muse Glimmer 1.5 with Ichor, blama's CUDA engine: an NVIDIA card of the RTX 30 series or newer and its driver. The CUDA toolkit isn't needed. The model has to fit on the card with room for the conversation. On the 24 GB of an RTX 4090, the whole card peaked at 18 to 20 GB. [Which cards should work](status.md#cards) has a list.
- For videos: ffmpeg 5.1 or newer.

Blood's support for Windows is experimental. blama has been run on a real card on Windows, with an RTX 4090, and on Linux, with an RTX A6000, by [one tester each](status.md#first-testers).

## Download it

[Release 0.1.0](https://github.com/killerapp/blama/releases/tag/v0.1.0) has the program ready to run:

| File | What it needs |
|---|---|
| `blama-0.1.0-windows-x64.zip` | Windows 10 or 11 and the [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist) |
| `blama-0.1.0-linux-x64.tar.gz` | Linux with glibc 2.34 or later |

Check your download against `SHA256SUMS`, unpack it, and go on to [Get a model](#get-a-model). The programs aren't signed, so Windows may warn before it runs blama. To build it yourself instead, read on.

## Build it on Linux

You need Clang 16 or newer.

```sh
curl -fsSLO https://raw.githubusercontent.com/anomalyco/blood/v0.0.25/tools/install/install.sh
sh install.sh --version 0.0.25
export PATH="$HOME/.blood/bin:$PATH"

git clone https://github.com/killerapp/blama && cd blama
blood pkg fetch
blood build blama.main -o blama
```

`./blama --version` says which version you have.

## Build it on Windows

Install LLVM and Visual Studio's C++ build tools first, as Blood's [Windows guide](https://github.com/anomalyco/blood/blob/HEAD/docs/windows-bootstrap.md) says. Then, in a PowerShell where those tools are set up:

```powershell
Invoke-WebRequest https://raw.githubusercontent.com/anomalyco/blood/v0.0.25/tools/install/install.ps1 -OutFile install.ps1
.\install.ps1 -Version 0.0.25
$env:PATH = "$env:LOCALAPPDATA\Programs\Blood\bin;$env:PATH"

git clone https://github.com/killerapp/blama; cd blama
blood pkg fetch
blood build blama.main -o blama.exe
```

## Get a model

blama reads GGUF files. The one it is made for is Meta's INT4 version of Muse Glimmer 1.5, `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, from [Meta's page on Hugging Face](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF). For pictures and videos, also get `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`.

Get the drafter too, `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (1.9 GB), from the same page, and add `--drafter dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` to the commands below. It guesses words ahead, which makes writing much faster, and blama's measured speeds are with it.

To try blama without a big card, a small Llama-style model such as SmolLM2 runs on the processor.

## A first reply

```sh
./blama model.gguf --drafter drafter.gguf -p "Why is the sky blue?" --cuda
```

`model.gguf`, `drafter.gguf` and `mmproj.gguf` stand for the files above. Leave out `--drafter` for a model that isn't Glimmer. On Windows the program is `.\blama.exe`. Leave out `--cuda` to use the processor, which is slow. If CUDA can't be used, blama says why and tries its older Vulkan engine, which isn't supported. For cards that Ichor can't use, take llama.cpp.

The first start takes longer, because blama asks the card questions with known answers before it trusts it.

## A server for your apps

```sh
./blama model.gguf --drafter drafter.gguf --mmproj mmproj.gguf --cuda --ctx 32768 --serve 8000
```

Then give your app the address `http://127.0.0.1:8000/v1`. Any API key will do, unless you start blama with `--api-key`. [The API](api.md) has examples.

## If something goes wrong

| What you see | What it means |
|---|---|
| `no CUDA, so Vulkan: ...` | Ichor can't run here, and the reason follows. Often the driver is missing or too old |
| `no graphics card found (see --gpus)` | Vulkan doesn't offer a real card. Leave out `--cuda` and `--gpu` to use the processor |
| `can't run this model: model family ...` | blama only knows Muse Glimmer and Llama-style models |
| `can't run this model: stretched context` | Llama 3.1 and later need this, and blama doesn't have it |
| an empty reply that ends with `length` | Glimmer was still thinking. Allow more tokens, or ask with less `reasoning_effort`, such as `low`. A server starts at `xhigh`, the most |
