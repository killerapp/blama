# Checked

> Alpha software, without any warranty. See the [disclaimer](../DISCLAIMER.md).

`python tools/works.py ./blama --write docs/checked.md` wrote this page on 2026-12-27, on Linux (x86_64), without a graphics card. The program's code was last changed in `3c84c14`. The models were tiny and random, so this shows that blama computes and answers as it should, and says nothing about speed or about what a real model writes. What was seen on a real card is in [What works](status.md).

- [x] Bad files, unknown models and wrong options are refused with a reason
- [x] Llama-style and Glimmer-style models write text, and the same seed writes the same
- [x] The server answers this computer only, and refuses sound
- [x] A whole command for llama-server starts blama too, and requests made for llama-server work
- [x] Chats, tool calls, JSON schemas, stop texts, penalties, likelihoods, keys and streaming, as OpenAI, Anthropic and llama-server have them
- [x] Eight of the ten number formats run (not tried here: BF16 and Q4_1), with and without a LoRA, and the Vulkan engine on a software card agrees with the processor
- [x] Long conversations: going on, going back and changing earlier text gives the replies of a fresh start
- [x] Pictures and videos, on the command line and over the API
- [x] The documentation and the website match the program
