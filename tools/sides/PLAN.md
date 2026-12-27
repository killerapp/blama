# blama next to llama.cpp: the good and the bad

For people who run models on their own card and count tokens. `sides.py` puts both engines through the same scenes, one after the other, with the same model file, drafter, questions and room for the conversation. Each scene can be filmed by itself, and the numbers come out as a table and a CSV.

- `sides.py`: the scenes. `example.json`: how each engine is started.
- `measured.csv`: the results side by side, with builds, dates, ranges and what to be careful about. `2026-12-27.csv`: the medians and ranges of the same runs, each order by itself.
- `ICHOR.md`: how blama's CUDA engine gets its speed, for the video's script.

## The scenes

Measured on 27 December 2026 on one RTX 4090: blama `72bc69a` with Ichor against llama.cpp b13729. Everything was played three times with blama first and three times with llama.cpp first. The figures are the middle of the two medians, blama first.

| Scene | What it shows | Better | Result |
|---|---|---|---|
| `reading` | new prompts of about 800, 4,000 and 12,000 tokens | blama | 5,202, 5,375 and 5,280 tokens a second against 2,759, 3,382 and 3,498 |
| `writing` | code, a story, an explanation, a table | blama | 180, 99, 129 and 306 tokens a second against 133, 66, 91 and 247 |
| `back` | returning to a chat of 9,000 tokens after another one | blama | first token after 0.13 s against 0.28. Both keep the chat |
| `newchat` | a second chat with the same long instructions | blama | 0.09 s against 0.16. Both keep the instructions |
| `people` | 1, 2 and 4 people at once | blama | 162, 173 and 263 tokens a second together against 124, 121 and 204. With 4, the longest wait for a first token is not clear: 0.29 s against 0.28 |
| `pictures` | new pictures of 64, 256 and 1,024 tokens | blama, a little | 0.18, 0.26 and 0.64 s against 0.22, 0.28 and 0.69. The middle one is not clear |
| `print` | 12 questions about one page of small print | blama for the later questions | first question 0.64 s against 0.70, played once in each order. Later ones 0.07 against 0.70. llama.cpp missed the same one of the 12 each time, which is too little to rank them |
| `video` | a video of 20 seconds, then a second question | blama | 6.7 s against 8.0, then 0.06 against 1.25 |
| `json` | replies that have to fit a schema | not clear | 222 tokens a second against 153, but seven different requests spread so widely that the ranges overlap |
| `long` | 8 questions about a list of 14,000 tokens | same | all right |
| `gaps` | embeddings, the Responses API, several answers, chances of tokens, sound | llama.cpp | blama refused all five. llama.cpp took three, and can do embeddings with a flag of its own |
| `families` | which model files each engine takes | llama.cpp | not run. blama only takes Glimmer and plain Llama models |

A first go that morning ran while a narration was being recorded on the same computer, so it was repeated with nothing else going on. The processor was 4 to 7% in use before each start. The repeat is what counts here. Most rows moved by less than 5% and some got faster, for both engines. `sides.py` now notes the processor's load before each engine starts and during each scene, and says so if it was busy.

llama.cpp's log, from one more start with `-lv 4`, says that all 53 layers of the model and all 6 of the drafter were on the card, as were the memory of the conversation, in 16 bits, and the picture part, with flash attention on. Only 721 MiB of the model stayed with the processor, which is the size of its table of tokens. llama.cpp still used 8 to 16 processor cores while it read prompts. The log doesn't say what for. Threads that wait for the card would look like that, but nobody has checked.

### At other temperatures, and with more thinking

All of the above was asked at temperature 0 and with little thinking (`low`), the same for both engines. The same day, a build of the main branch with Blood 0.0.25 (`aacefd7`) played `writing` and `people` ten times at two more temperatures, half with each engine first. That build is as fast as `72bc69a`: writing, five times in both orders, was within about 4% for every task.

| Tokens a second, blama and llama.cpp | temperature 0.8 | 1.0, Glimmer's own |
|---|---|---|
| code | 168 and 133 | 163 and 128 |
| a story | 90 and 67 | 85 and 64 |
| an explanation | 117 and 87 | 114 and 90 |
| a table | 288 and 241 | 284 and 237 |
| 4 people together | 234 and 196 | 234 and 193 |

So with the temperature that apps get when they name none, blama wrote 1.2 to 1.3 times as fast. In every order its median was ahead, but at 1.0 single tries of code and tables overlapped. With 4 people, the longest wait for a first token was no shorter than llama.cpp's.

`thinking` asks four short questions with known answers. Both engines had all of them right at `low` and at `xhigh`. Until the answer began, blama took 0.2 to 0.7 s at `low` and 0.9 to 1.7 s at `xhigh`, and llama.cpp 0.4 to 0.5 s and 1.7 to 2.4 s. Each was played only twice, and the questions are too easy to show what more thinking is good for.

The rows of `people` ask different things: one person asks for code, the second for a story, which is slower for both engines. So compare the engines within a row, not one row with the next. By the speeds in `writing`, blama would have needed about 1.8 times as long to answer the four one after the other, and llama.cpp 1.9 times. So llama.cpp gains a little more from sharing, from a lower start.

Every scene asks for something with a known answer where it can, so speed bought with mistakes shows up.

## What to say about the bad side

- **Models.** blama runs Muse Glimmer 1.0 and 1.5 and plain Llama models, and only Glimmer in Q4_K gets the fast engine. Qwen, Inkling and NVIDIA's small models (Nemotron, Minitron) don't run. llama.cpp runs a great many.
- **Pictures** are hardly faster than with llama.cpp.
- **Missing answers.** The build that was measured refuses OpenAI's Responses API, several answers to one question and `logprobs`. The main branch has Responses and `logprobs` since the same day, and both worked on the card in `tools/dropin.py`.
- **Long chats.** On the same card, llama.cpp is set up for 196,608 tokens, with its memory in 8 bits. blama's chat model is set up for 32,768, and its memory takes more room for each token. Past 65,536 it is untested on the card.
- **Pictures in 8 bits** are faster but move what the model sees by up to 43%. That is off unless asked for, and only exists in the Vulkan engine. So it isn't something people run into, and there is no scene for it.
- **Several people.** Four can write at once, but the longest wait for a first token was no shorter than with llama.cpp.
- **No sound.** That is Glimmer's limit: llama.cpp can't do it with this model either.
- **Alpha.** One author's project in a new language, tried on one RTX 4090.

## Fair play

- llama.cpp was its newest CUDA build of that day, b13729. It got batches of 1,024 like blama, its memory in 16 bits (its default, no option was given), its picture part on the card, and its drafter. It was started without `--swa-full`, and its log says that prompts aren't shared between its four places without that. Older comparisons gave it 8-bit memory and the build b13678.
- The reading prompts really had 819 to 834, 3,979 to 4,054 and 11,877 to 12,067 tokens, without the chat template.
- Prompts are new each time, so no cache helps, except in the scenes about caches. The one thing kept is the chat template's opening, about 150 tokens. blama kept it at all three sizes and llama.cpp only at 800, which is worth about 0.04 seconds of the wait. The script stops a reading scene if more was kept.
- Writing was 5 to 15% faster in the comparison of 25 December and 24 to 49% in this one. The prompts, the builds and llama.cpp's settings all differ between the two, so nobody knows which of these made the difference.
- Three times each, with the median and the range. If the ranges overlap, the table says "not clear".
- Both have room for 16,384 tokens. In `people`, llama.cpp's four share those, while each of blama's gets its own, as long as the card has memory.
- An engine that left less than 500 MB of the card free is marked, since that made llama.cpp ten times slower once.
- How long an engine took to start is noted but not compared: the second one finds the model in memory already.
- Numbers from `--show` runs are for the film, not for the table.

## Running it

```sh
python tools/sides/sides.py run my.json numbers.json                     # everything, both engines
python tools/sides/sides.py run my.json film.json reading --show --times 1   # one scene, for the camera
python tools/sides/sides.py families my.json models.json a.gguf b.gguf   # on the processor
python tools/sides/sides.py table numbers.json models.json --csv numbers.csv
```

Copy `example.json` to `my.json` and put in the paths. Python 3.11 or newer is enough. `video` needs ffmpeg, and both programs have to be in the `PATH`.

## Runs that need Vaskin's yes

Each needs its own, typed, naming the run. A and B were made on 27 December 2026, and again on the quiet computer: 9 and 7 minutes for both orders. C was made that day too, with a break while another job had the card. D hasn't been made.

| Run | Card | What |
|---|---|---|
| A | up to 14 minutes | numbers: `reading writing back newchat people long` |
| B | up to 14 minutes | numbers: `pictures print video json gaps` |
| C | up to 14 minutes | film: `reading`, `back`, `people`, `print` and `video`, with `--show --times 1`. Each scene is its own command and loads both models again |
| D | none, but the processor and memory for some minutes | `families` with the Qwen and Inkling files that are there already |

llama.cpp's build is in a folder of its own. llama-swap's settings stay as they are.

**When somebody else needs the card.** With `llama_swap` set in the config, nothing starts while llama-swap has a model loaded. If llama-swap asks for a key, put it in `LLAMA_SWAP_API_KEY`. Models stay loaded for a while after their last use, so an idle one can hold a run up. During a run, the script looks twice a second. As soon as llama-swap is asked for any model, it stops its own server and gives the card back. The other person may still wait a moment longer for their model, or have to ask again. `turn_folder` names the folder by which other jobs on that computer take turns. If it exists, nothing starts.

## What was tried without a card

The scenes ran against blama and llama.cpp (`3c13a6e`, both on the processor) with tiny random models, which answer nonsense at any speed. So that shows that requests, timings and tables work, and says nothing about either engine. Right answers were tried with a stand-in that knows them, for the scenes that ask about lists. Giving way to llama-swap, a taken turn folder and stopping by hand were tried with stand-ins too. After that, the runs on a real card, under Windows, showed three faults, which are fixed: the wait for an engine could connect to itself, the reading scene took the template's opening for a cache at work, and llama-swap can ask for a key.
