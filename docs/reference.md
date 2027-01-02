# Reference

> **Alpha software, without any warranty.** See the [disclaimer](../DISCLAIMER.md).

Every feature and option, how each was measured, the tests and the layout of the code. For a shorter start, see the [README](../README.md) and [Getting started](getting-started.md).

## What works

| | |
|---|---|
| Model families | `llama` (Llama-style models such as SmolLM2), `muse-glimmer` (Muse Glimmer 1.0 and 1.5) |
| Pictures | with Muse Glimmer and its picture file (`--mmproj`), over the API and with `--image`: PNG, JPEG, GIF, WebP and BMP |
| Videos | with the same picture file, over the API and with `--video`: what ffmpeg reads, without the sound |
| Number formats | F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q4_K, Q5_K, Q6_K |
| Tokenizers | SentencePiece, GPT-2, SmolLM, and the o200k-style splitter Glimmer uses |
| Graphics cards | NVIDIA cards of the RTX 30 series or newer, with 24 GB or more for Glimmer ([list](status.md#cards)). |
| LoRA | one GGUF LoRA on top of the model, on the CPU or a card |
| Running | several threads, conversation memory, temperature / top-k / top-p / min-p, penalties for repeating |
| Serving | chats as OpenAI and as Anthropic have them, plain completions, all with or without streaming, counting tokens, and llama-server's pages about its state, on this machine only (see "The API") |
| Tool calls | with Muse Glimmer 1.5, several at once, in the shape llama-server returns them |
| Fixed forms | replies that keep to a JSON schema or a grammar (`response_format`, `json_schema`, `grammar`), asked for as with llama-server |

## What doesn't

Sound (Glimmer can't hear), pictures and videos that a request only links to, mixture-of-experts models, stretched context (rope scaling, so no Llama 3.1 or later), and most of the model families llama.cpp knows. Chat formatting is built in for Glimmer and ChatML; the model's own Jinja template is not run. For Glimmer 1.5 the result is the same as its template's.

## Use

```sh
blood build blama.main -o blama
./blama model.gguf -p "Why is the sky blue?"
./blama model.gguf -p "Once upon a time" --raw -n 100 --temp 0.8
./blama model.gguf --serve 8000
```

On a CPU with AVX-512 VNNI (Intel Ice Lake, AMD Zen 4, or newer), build with `BLOOD_CPU=icelake-server` for more speed. That build won't run on older CPUs.

### Pictures

```sh
./blama model.gguf --mmproj mmproj.gguf --image photo.jpg -p "What is this?" --cuda
./blama model.gguf --mmproj mmproj.gguf --serve 8000 --cuda
```

The part of Glimmer that sees comes in a file of its own, the one llama.cpp takes with `--mmproj`. For Meta's INT4 Glimmer 1.5 that is `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`. Chat requests then may hold `image_url` parts with the picture itself inside, as `data:image/png;base64,...`, which is how chat apps send them. blama doesn't fetch pictures from other addresses.

A picture is stretched to whole squares of 28 by 28 pixels, each of which becomes a token, and shrunk if there would be more than 1,024 of them. `--image-max-tokens N` changes that, up to 4,096: finer detail for more time. The sizes and the way of shrinking are llama.cpp's.

With `--cuda`, Ichor looks at pictures and videos too (see "On a graphics card"). Without it the processor does it, which is slow for Glimmer.

A picture that comes back in the next request, as in any longer chat, isn't looked at again. blama knows it by its contents and keeps the last 512 MB of what it saw.

### Videos

```sh
./blama model.gguf --mmproj mmproj.gguf --video clip.mp4 -p "What happens here?" --cuda
```

Chat requests may hold videos as `{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}`, or as `input_video` with a `url` or `data`, as llama-server takes them. ffmpeg 5.1 or newer has to be installed, with `ffmpeg` and `ffprobe` in the `PATH`. blama hands them the video in a folder for temporary files, which it removes afterwards, and lets them open files of common video formats only, no playlists.

What the model gets is what llama.cpp and Meta's own processor give it: two frames for every second, 600 at most and then further apart, in pairs with the time written before each. A pair takes up to 256 tokens with Glimmer 1.5, so a minute of widescreen video takes about 15,000, and `--ctx 32768` holds about two minutes. `--image-max-tokens` doesn't change that. If a file doesn't say how many frames it has, as most MKV and WebM files don't, blama counts them; llama.cpp picks slightly different frames then.

On a card, pairs are looked at together: eight at a time with the usual 1,024 tokens for a picture, and about 18 with `--image-max-tokens 4096`. The weights then cross to the card once for all of them. With `--video` and `--profile`, blama says how long unpacking and each step of looking took. A video that comes back in the next request isn't unpacked or looked at again, while what blama saw of it is among the 512 MB it keeps, about 20,000 tokens. The server answers nothing else while ffmpeg works, which took 2.4 seconds for a minute of 1080p on four processor cores. On an RTX 4090, Ichor looked at a 20-second video in 5.3 seconds.

Audio isn't possible: Glimmer has no part that hears, and Meta's page for it says so. Requests with `input_audio` are refused.

### On a graphics card

```sh
./blama model.gguf -p "Hello" --cuda        # with Ichor, on NVIDIA cards
```

`--cuda` turns on Ichor, blama's own CUDA engine, written in Blood and named after the blood of the Greek gods. There is no CUDA C++ in it. While blama starts, Blood code writes the card's programs instruction by instruction in PTX, NVIDIA's assembly language (`ichor/ptx.blood`), and the graphics driver turns them into machine code. So the width of the model's matrices is written into the programs as plain numbers, and waits, copies and registers are placed by hand. It is new. It needs an RTX 30 or newer, the graphics driver and nothing else, and does Glimmer in Q4_K only, all of it on the card. Every start checks its programs against known answers. Where anything is missing or wrong, blama says so and stops. Pictures and videos go through Ichor too (`cuda_gaze.blood`), from their pixels to what Glimmer reads: in 16 bits, but for the pixels, which get 32. That takes about 690 MB next to the model with `--image-max-tokens 4096` and about 440 with the usual 1,024, by calculation. The start checks these steps like the others, and tries the picture file's own weights next to plain sums. Where that fails, or a picture file has another shape, blama says so and stops; leave out `--mmproj` for text alone. Measured on an RTX 4090 on 26 December 2026 with Glimmer 1.5 and `--image-max-tokens 4096`: 5.3 seconds for a 20-second video, 1.3 for a picture of 4,015 tokens, and 0.5 for one of 1,600. The card's memory reached 19,534 MiB at most, other programs included. For one page of small print, what the model gets was held against the processor with nothing rounded: Ichor was 6.5% off, and under 1% without the 20 tokens that differed most.

Timed on an RTX 4090 on 25 December 2026, with Glimmer 1.5 and its drafter. Tokens a second, one run each. The columns for Ichor and llama.cpp are from one session, with blama `d34d20c` and llama.cpp b13678 (CUDA, the same drafter, keys and values in `q8_0`).:

| prompt | reading, `--cuda` | reading, llama.cpp | writing, `--cuda` | writing, llama.cpp |
|---|---|---|---|---|
| 790 tokens | 5,437 | 2,848 | 309 | 268 |
| 3,959 tokens | 5,592 | 3,456 | 130 | 113 |
| 11,694 tokens | 5,250 | 3,516 | 262 | 249 |

Replies are worded differently, and some words are easier to guess, so writing speeds are partly chance. The card's memory peaked at 18.2 GB with `--cuda` and 18.8 with llama.cpp, about 1.9 of it other programs. A later build (`6d0c288`) read the same prompts at 5,507, 5,753 and 5,450. On 27 December, `72bc69a` and the newer llama.cpp b13729, with 16-bit keys and values, read other prompts of about 800, 4,000 and 12,000 tokens at 5,202, 5,375 and 5,280 against 2,759, 3,382 and 3,498 (medians, three times in each order), and blama wrote 1.2 to 1.5 times as fast.

Three things made Ichor faster than its first version, which read at 4,474, 5,070 and 4,869. Rounding, voting for the columns to keep apart and the feed-forward gate are one step for up to 64 tokens instead of three. Tokens go to the card as rows of the file (4 bits a number) and are unpacked there. And prompts are read 1,024 tokens at a time instead of 512, where the card has room, because that leaves fewer of an RTX 4090's cores without work.

That first version read its very first prompt, of 195 tokens, at only 622 a second. blama now reads a batch of made-up tokens before the first prompt, and read that prompt at 3,255 and 3,508 after two starts.

`--card N` picks an NVIDIA card, counted from 0. `--ctx N` sets aside room for a conversation of N tokens; the room doubles when a conversation outgrows it.

`--both` splits each layer's feed-forward step between two NVIDIA cards: the one `--card` names (0 unless you say otherwise) and card 1, or card 0 if you named another. It means `--cuda`. The first card keeps attention, the drafter and everything that is remembered, and half of the feed-forward step's weights. The second holds the other half. The idea and the first code are Brad Bouldin's. **This version has not been run on two real cards**, so take it as experimental: it is checked on two cards made of Blood code, which shows the arithmetic and the order of the steps, not the driver's part. Both cards need to be an RTX 30 or newer and able to read each other's memory. Where that or the room is missing, or there is a LoRA, blama says why and uses one card. Every start with it checks the split step against the processor first.

blama guesses the next tokens when the text repeats something from earlier in the conversation, and checks up to 7 guesses in one go, or up to 15 with `--guesses 15`. More than 7 are only made where at least the last 8 tokens have come up before. Only guesses the model would have written itself are kept. `--no-guess` turns this off.

With a drafter, the guesses of a round may branch. The drafter gives 16 likely tokens for each place and says how well they go after each other. blama turns that into chances and checks the 15 guesses that the text is most likely to reach, so where the drafter isn't sure, there are several for one place. The idea is described for DFlash 2 drafters in [Arbora](https://arxiv.org/abs/2611.38735), which also trains a part for it; blama uses the drafter as it is, but divides its scores by 1.35 first, because it is too sure of its later guesses. With 15 guesses on an RTX 4090, that made writing 3.7% faster at temperature 1, give or take 0.6%, over eight kinds of text with six seeds each. At temperature 0 there was no clear difference. Each guess only sees the ones it follows, and what is remembered of those that come true is then moved side by side. `--one-chain` turns it off.

`--log-guesses FILE` notes what a drafter weighed for every token it writes: the 16 likeliest tokens at each place, their scores, and how well they go after each other. It checks no guesses meanwhile, so it is slow. `tools/guesses.py` plays rounds on such notes, to see what other ways of using the guesses would be worth.

`--judge FILE` with `--cuda` measures what rounding to 8 bits does to the text. It reads the file with each of Ichor's three ways to round: a scale for every 256 numbers with two columns or one kept apart, and one scale a token. It compares how surprising the model finds every next token, how far apart the chances it gives are, and how often its first choice stays the same. That says more than two replies side by side, where one near tie can word the rest differently. Give it several times for several texts; `--ctx N` sets how many tokens of each to read, 2,048 unless you say otherwise.

Each way is read twice: 32 tokens at a time, and in batches as large as a prompt's. A column is chosen once for a whole batch, so the second is what a prompt gets. The table below is from before that, 32 at a time only, against readings in 16 bits from the engine blama had before.

On an RTX 4090, 8,192 tokens came out like this against 16 bits, whose surprise was 1.0675 (each read once, 32 tokens at a time, or 16 for checking guesses):

| rounding | surprise | same first choice |
|---|---|---|
| CUDA, two columns apart | +0.0008, give or take 0.0007 | 98.6% |
| CUDA, one column apart | +0.0015, give or take 0.0009 | 98.6% |
| CUDA, one scale a token | +0.0363, give or take 0.0043 | 93.1% |

One scale a token is what Meta names for this file, and its weight steps are about 13% faster, but it costs some twenty times as much. So `--cuda` uses it only with `--round token`. `--round auto`, the default, rounds as in the second row.

What rounding costs was also measured without a card, by rounding the same way inside llama.cpp on a processor, with Glimmer 30B in Q4_K_XL and 3,328 tokens of a story, code, a README and a tutorial. The model's surprise is in nats a token, where lower is better:

| one scale for | surprise | chances apart (KL) | same first choice | sure choices changed, of 2,459 |
|---|---|---|---|---|
| 256 numbers | +0.0040, give or take 0.0032 | 0.0087 | 97.3% | 24 |
| 32 numbers (llama.cpp's CUDA code) | +0.0010, give or take 0.0014 | 0.0019 | 98.6% | 13 |

"Give or take" is one standard error. The largest number of each block kept apart was measured on the first 1,024 tokens of the tutorial, the text where rounding shows most:

| rounding | surprise | chances apart (KL) | same first choice | sure choices changed, of 955 |
|---|---|---|---|---|
| one scale for 256 | +0.0122, give or take 0.0089 | 0.0166 | 96.0% | 18 |
| one scale for 32 | +0.0028, give or take 0.0035 | 0.0035 | 98.5% | 8 |
| one for 256, the largest apart | +0.0020, give or take 0.0038 | 0.0027 | 98.5% | 4 |
| the same, with a column shared by a whole batch | +0.0027, give or take 0.0039 | 0.0041 | not noted | 6 |

So none is clearly worse than 16 bits on these texts, but keeping the largest apart moves the model's choices about a quarter as far. The file was Unsloth's, not Meta's.

With `--drafter FILE.gguf`, blama takes its guesses from Glimmer's DFlash 2 drafter instead, the file llama.cpp takes with `--spec-type draft-dflash`. It needs `--cuda`, runs on the card next to the model, and takes about 2 GB more. `--guesses N` sets how many tokens are guessed at once, up to 15, and with a drafter up to 31. Unless you say otherwise, it is 15 with a drafter, and 7 without. The drafter still looks 15 places ahead, and blama takes more than 15 branching guesses only in rounds where the chances of the others add up to more than their time, taken as 8% of a round. That share is an estimate. On an RTX 4090, 31 guesses instead of 15 wrote eight kinds of text 1.7% faster on average, from 12% faster for a table to 9% slower for an explanation, timed twice each, so that isn't the default. `tools/guess_race.py` times it. On small random models its guesses are identical to llama.cpp's, except where llama.cpp rounds and two tokens are nearly tied (`tools/drafter.py` writes such models). Where the last 16 tokens have come up before in the same order, blama copies what followed then instead of asking the drafter, which saves the drafter's share of the round. A copy is up to 31 tokens long, unless `--guesses` asks for fewer than 15; then it is no longer than that. After a copy of which fewer than 13 tokens came true, or not all if it was shorter than that, blama asks for twice as long a match, up to 96, until a copy does well again. That is the copy mode of [Ember](https://github.com/Kryzern/ember-engine), with its numbers. It should help where a reply repeats long passages, such as a file written again with a few changes. It has not been timed or run on a graphics card.

When it starts, blama reads a batch of made-up tokens, so that the card is awake and its programs ready before the first prompt. While the card reads one batch of a long prompt, the processor prepares the next, and only the last batch gets scores.

`--profile` times every step on the card's own clock while it answers a prompt, and prints where the time went.

### Long conversations

39 of Glimmer's 52 layers only look back 2,048 tokens. On a card, blama lets them forget the rest (`forget.blood`). They share a rolling memory of 5,120 tokens, whose last 2,048 move to the front when it is full. The other 13 layers remember everything, and so do layers on the CPU.

| tokens in the conversation | every layer remembers all | with forgetting |
|---|---|---|
| up to 4,096 | 416 MB | 416 MB |
| 8,192 | 832 MB | 598 MB |
| 32,768 | 3,328 MB | 1,222 MB |
| 131,072 | 13,312 MB | 3,718 MB |

These are calculated from the sizes of the buffers for keys and values in 32 bits, as the processor keeps them. Ichor keeps them in 16, and its own sizes haven't been worked out here. On an RTX 4090 with room for 16,384 tokens, forgetting saved 0.9 GB. Room is set aside in steps that double, so a conversation of 40,000 tokens takes as much as one of 65,536. Weights and working space come on top.

Forgetting itself changes no reply. `forget_tests.blood` proves for a small conversation that no layer ever misses a token it looks at.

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
- **What it doesn't do:** conversations of fewer than 512 tokens are read again. A conversation can be taken up at the end of its system message, at the end of its last prompt, or anywhere after that as far as the prompt is the same. If something between those was changed, all that follows the system message is read again, except in short conversations of up to about 2,000 tokens. Nothing outlasts blama itself.

Replies can be worded differently than after rereading, as with any two ways to cut a prompt into batches: the numbers of a batch are rounded together. In the test above, 4 of 9 were. Saving itself changes nothing. `cuda_attic_tests.blood` follows every copy on a card made of Blood code, through 180 prompts in up to four mixed conversations, and compares conversations that came back with ones that were never interrupted: what the model and the drafter remember and the scores of the next batch are the same to the bit.

### With a LoRA

```sh
./blama model.gguf --lora adapter.gguf -p "Hello" --cuda
```

`--lora-scale X` applies more or less of it. The LoRA is added while running, so the model file stays as it is. It must be a GGUF LoRA for the model's own family, and may adjust the attention and feed-forward matrices only; anything else is refused.

### Several people at once

A server with `--cuda --at-once 4` answers up to four conversations at the same time. Without `--at-once` they wait for each other. Each has a memory of its own on the card. All of their next tokens go through the weights in one batch: those have to be fetched from the card's memory once either way, which took an RTX 4090 190 microseconds for one token, 187 for 16 and 197 for 32. Only attention looks at each conversation by itself, so nobody sees anything of the others.

- **Speed.** Alone, nothing changes. Together, everybody's guesses share a batch of 64 tokens: 16 for each of four people, which is what one person's round has by default. The drafter still guesses for one after the other. Measured on an RTX 4090 with the drafter and 300 tokens each: one person got 141 tokens a second, two together 234 (124 each) and three together 232 (89 each), so more than two gained nothing there. On 27 December, in another test with a different question for everybody, two got 173 together and four got 263 (`tools/sides`). A fourth had to wait for memory at `--ctx 32768` with pictures on: 212 in all. `python tools/crowd.py PORT` measures it, on a server started with `--at-once 4`.
- **Memory.** A second conversation is only given memory when a request comes in while the others are busy, and keeps it from then on: about 0.45 GB with `--ctx 16384` and 0.7 GB with 32,768. If that would leave less than 768 MB of the card free, the request waits its turn instead, and blama says so with the numbers.
- **Long prompts.** While somebody else's reply is being written, a prompt is read 512 tokens at a time, in turns with it. So that reply goes on, but slowly, until the prompt is read. Of several prompts, the shortest goes first.
- **Wording.** blama rounds a batch's vectors to 8 bits, with one column of each block kept apart that the whole batch agrees on. So who else is being answered can change the last digits of a score, and now and then the wording of a reply, as it already does between a prompt read in one batch or in two. With `--round token` neighbours can't change a bit, but how many tokens a batch has still can. `blama MODEL.gguf --cuda --judge FILE --judge-together 4` compares what a conversation gets next to three others with what it gets alone, and with how much it changes alone when it is read in other batches. On an RTX 4090 with 3,068 tokens of this page, `--round token` gave every token the same scores to the bit with other neighbours. By default the likeliest token was the same as alone for 98.57% of the tokens, against 98.60% when read alone in smaller batches, and the text was as unsurprising as before (-0.0001, give or take 0.0010).

On the processor there is room for one conversation, and requests wait for each other.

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
    cmd: C:\path\to\blama.exe C:\path\to\model.gguf --serve ${PORT} --cuda
```

A `cmd` written for llama-server works too, with only the program changed: see [Coming from llama.cpp](from-llama-cpp.md). `/health` answers once the model is loaded, which is what llama-swap waits for. Replies are written one after the other, or up to N at the same time with `--cuda --at-once N` (see "Several people at once"). A request that starts like an earlier one that is still remembered only reads the part that differs. Fields that blama doesn't know are ignored.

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

`python tools/works.py ./blama` checks the finished program without a card or a real model and says what works, and `python tools/docs.py` compares the documentation with the program. [Testing](testing.md) is the short version of this section.

`dot_tests.blood` fills weight rows with random bytes and checks each fast kernel against plain unpacking and multiplying.

`rollback_tests.blood` proves that wrong guesses leave no trace in a small conversation: `verify` walks through every order of rounds, right and wrong guesses, and edits to earlier text, with memories of a few tokens.

`tools/compare.py` writes small random models in every format, then compares whole-model scores with the same weights unpacked, and a LoRA with the same LoRA already added to the weights: `pip install gguf numpy`, then `python tools/compare.py ./blama`.

`tools/pictures.py` writes small random models with Glimmer's picture part, and compares what the processor and a card make of pictures and videos: `python tools/pictures.py ./blama --cuda`. With `--llama FOLDER`, it also compares both that and whole replies with a build of llama.cpp. It needs `pillow` and ffmpeg too.

`tools/forget.py` holds a long conversation with a small random model through the server, changes earlier parts of it, and wants the replies of a server that has just started.

`tools/back.py` times going back to an earlier conversation through the server, and compares the replies with those of a server that keeps none: `python tools/back.py OUT.txt 10 ./blama model.gguf --cuda`.

`tools/begin.py` times new chats that share a long system message, with and without `--cache-ram`: `python tools/begin.py ./blama model.gguf --cuda --ctx 16384`.

`tools/calls.py` makes tiny models that each recite a fixed reply, and checks what the server makes of it: thinking, tool calls, streaming, JSON schemas, refusals, and the other ways to ask, such as Anthropic's messages. With `--template`, it also compares blama's prompts with those of Glimmer's template (needs `jinja2`).

## Files

The program is in `src/`, its engine for NVIDIA cards in `ichor/`, its tests in `tests/` with the same folders as `src/`, and `package.blood` at the top is where a build starts. `workspace.blood` ties the two packages together.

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

- `card.blood`: sizes and small sums that the model and Ichor share
- `draft.blood`: Glimmer's drafter, but for what runs on the card
- `quant.blood`: number formats and matrix multiplication
- `tokenizer.blood`, `unicode_table.blood`: text to tokens and back
- `model.blood`: loading, the transformer itself, choosing tokens
- `forget.blood`: what layers that only look back so far may forget, and going back to earlier text
- `guess.blood`: guessing tokens ahead
- `origin.blood`: recognising Meta's INT4 Glimmer by its weights
- `judge.blood`: comparing 8-bit readings of a text with 16-bit ones

### `src/vision/`: pictures and videos

- `eyes.blood`: loading Glimmer's picture part, preparing pictures, and looking at them on the processor
- `sheaf.blood`: which pictures are looked at in one go
- `film.blood`: taking videos apart with ffmpeg

### `ichor/`: Ichor, the engine for NVIDIA cards

A package of its own, which blama depends on. It knows nothing of blama: no model, tokenizer or server. The compiler holds it to that, so a change that reaches from it into `src/` doesn't build.

- `driver.blood`: the card: memory, copies, programs and starting them, through CUDA's driver
- `native.blood`: what calling a driver needs from the computer
- `ptx.blood`: writing programs for NVIDIA cards in PTX
- `read.blood`, `few.blood`, `plan.blood`, `weigh.blood`, `round.blood`: multiplying by 4-bit weights, for many tokens and for a few, choosing between them, and rounding vectors to 8 bits for that. The first two follow ninfer's `fq4_gemm.cu` ([JGamboa/ninfer-4090-windows](https://github.com/JGamboa/ninfer-4090-windows), Apache License 2.0, in `LICENSE-ninfer`), rewritten as PTX and changed
- `look.blood`, `steps.blood`, `half.blood`: attention, the small steps between, and multiplying by weights in 16 bits
- `weights.blood`, `joined.blood`: the weight formats it takes, and matrices joined into one on the card
- `shape.blood`: the shape of a branching batch, and how what is remembered is cut up

### `src/cuda/`: a Glimmer on Ichor (only used with `--cuda`)

- `cuda_model.blood`, `cuda_pass.blood`: a Glimmer's weights and working numbers on the card, and a whole pass through it
- `cuda_both.blood`: the feed-forward step on two cards, for `--both`
- `cuda_past.blood`, `cuda_bend.blood`: what is remembered, and LoRAs
- `cuda_talk.blood`, `cuda_attic.blood`: all that belongs to one conversation there, and conversations put away in the computer's memory
- `cuda_draft.blood`: the drafter there
- `cuda_gaze.blood`: pictures and videos there
- `cuda_plan.blood`, `cuda_bench.blood`, `cuda_*_cases.blood`: questions with known answers that a card is checked with

### Elsewhere

- `tools/`: checks and measurements written in Python
- `docs/`: [the documentation](README.md), with this reference
- `site/`: the [website](https://killerapp.github.io/blama/). To put a change online, start the workflow by hand (Actions, Website, Run workflow)
