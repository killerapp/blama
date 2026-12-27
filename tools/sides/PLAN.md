# blama next to llama.cpp: the good and the bad

For people who run models on their own card and count tokens. `sides.py` puts both engines through the same scenes, one after the other, with the same model file, drafter, questions and room for the conversation. Each scene can be filmed by itself, and the numbers come out as a table and a CSV.

- `sides.py`: the scenes. `example.json`: how each engine is started.
- `measured.csv`: what is known already, with builds, dates and what to be careful about. It can be used today.
- `ICHOR.md`: how blama's CUDA engine gets its speed, for the video's script.

## The scenes

| Scene | What it shows | Expected | Known so far |
|---|---|---|---|
| `reading` | new prompts of 800, 4,000 and 12,000 tokens | good | 1.5 to 1.9 times as fast |
| `writing` | code, a story, an explanation, a table | a little good | 5 to 15% faster |
| `back` | returning to a chat of 9,000 tokens after another one | open | blama 0.05 s; llama.cpp has a cache for this too, never timed |
| `newchat` | a second chat with the same long instructions | open | blama 0.75 s; llama.cpp never timed |
| `people` | 1, 2 and 4 people at once | open, probably bad for 4 | blama gains nothing after two; llama.cpp never timed |
| `pictures` | new pictures of 64, 256 and 1,024 tokens | bad or even | llama.cpp was 1.5 times as fast up to 1,024 tokens. blama looks through Ichor since then, which wasn't compared |
| `print` | 12 questions about one page of small print | good for the later questions | 0.08 s against 1.1. Newer llama.cpp builds sometimes keep the picture too |
| `video` | a video of 20 seconds, then a second question | open | 6.7 s against 8.1, on different days |
| `json` | replies that have to fit a schema | good | 237 tokens a second against 166 |
| `long` | 8 questions about a list of 14,000 tokens | even | right answers, not speed |
| `gaps` | embeddings, the Responses API, several answers, chances of tokens, sound | bad | blama refuses all five |
| `families` | which model files each engine takes | very bad | blama only takes Glimmer and plain Llama models |

Every scene asks for something with a known answer where it can, so speed bought with mistakes shows up.

## What to say about the bad side

- **Models.** blama runs Muse Glimmer 1.0 and 1.5 and plain Llama models, and only Glimmer in Q4_K gets the fast engine. Qwen, Inkling and NVIDIA's small models (Nemotron, Minitron) don't run. llama.cpp runs a great many.
- **Writing** is only 5 to 15% faster, and that is what one waits for most.
- **Small pictures** were slower than with llama.cpp.
- **Long chats.** On the same card, llama.cpp is set up for 196,608 tokens, with its memory in 8 bits. blama's chat model is set up for 32,768, and its memory takes more room for each token. Past 65,536 it is untested on the card.
- **Pictures in 8 bits** are faster but move what the model sees by up to 43%. That is off unless asked for, and only exists in the Vulkan engine. So it isn't something people run into, and there is no scene for it.
- **More than two people at once** gain nothing.
- **No sound.** That is Glimmer's limit: llama.cpp can't do it with this model either.
- **Alpha.** One author's project in a new language, tried on one RTX 4090.

## Fair play

- llama.cpp should be its newest CUDA build, not the b13678 that the known numbers are from. It gets batches of 1,024 like blama, its memory in 16 bits, its picture part on the card, and its drafter. That comparison has never been made.
- Prompts are new each time, so no cache helps, except in the scenes about caches. The script stops a reading scene if one did.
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

Each needs its own, typed, naming the run. None has been made. The times are estimates.

| Run | Card | What |
|---|---|---|
| A | up to 14 minutes | numbers: `reading writing back newchat people long` |
| B | up to 14 minutes | numbers: `pictures print video json gaps` |
| C | up to 14 minutes | film: `reading`, `back`, `people`, `print` and `video`, with `--show --times 1`. Each scene is its own command and loads both models again |
| D | none, but the processor and memory for some minutes | `families` with the Qwen and Inkling files that are there already |

Before A, a new llama.cpp build has to be put in a folder of its own. llama-swap's settings stay as they are.

**When somebody else needs the card.** With `llama_swap` set in the config, nothing starts while llama-swap has a model loaded. Models stay loaded for a while after their last use, so an idle one can hold a run up. During a run, the script looks twice a second. As soon as llama-swap is asked for any model, it stops its own server and gives the card back. The other person may still wait a moment longer for their model, or have to ask again. `turn_folder` names the folder by which other jobs on that computer take turns. If it exists, nothing starts.

## What was tried without a card

The scenes ran against blama and llama.cpp (`3c13a6e`, both on the processor) with tiny random models, which answer nonsense at any speed. So that shows that requests, timings and tables work, and says nothing about either engine. Right answers were tried with a stand-in that knows them, for the scenes that ask about lists. Giving way to llama-swap, a taken turn folder and stopping by hand were tried with stand-ins too. Nothing was tried on Windows or on a real card.
