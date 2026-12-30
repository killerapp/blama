#!/usr/bin/env python3
"""Times how fast blama writes several kinds of text with different --guesses, to see which number to use.
It starts blama's server once for each number, asks it for the same replies, and stops it again.

usage: python tools/guess_race.py BLAMA MODEL.gguf DRAFTER.gguf [--guesses 15,31] [--tokens 500] [--times 2] [--temperature 0] [--seed 1] [--save FILE] [-- more options for blama]

Without more options, blama gets --cuda --ctx 16384. Every reply is the likeliest one, unless --temperature says to draw lots. Each time then gets
its own seed, the same one for every number of guesses, and texts vary more, so ask for more --times. Rounding to 8 bits depends on what is read
together, so the words can still differ from one number of guesses to the other, and from one time to the next. Some of
the difference in speed is then luck, which is why there are several texts. --save writes all of them to a file.
"""
import argparse, json, math, pathlib, subprocess, sys, tempfile, time, urllib.error, urllib.request

HERE = pathlib.Path(__file__).resolve().parent


def asks():
    guide = (HERE.parent / 'docs' / 'reference.md').read_text(encoding='utf-8')
    tool = (HERE / 'ptx.py').read_text(encoding='utf-8')
    return {
        'new code': 'Write a Python module with a class for an LRU cache with expiry times, and unit tests for it.',
        'changed code': f'Rewrite this program so that it can also write its results as JSON with a --json option. Answer with the whole program.\n\n{tool}',
        'story': 'Write a short story about a lighthouse keeper who finds a letter addressed to them in a bottle.',
        'table': 'Make a Markdown table of the 20 largest countries by area, with capital, continent, population and official languages.',
        'summary': f'Summarize this document for someone who has never run a language model, in six paragraphs.\n\n{guide[:24000]}',
        'chat': "I keep waking up at 4 in the morning and can't get back to sleep. What could I try, and when should I see a doctor?",
        'explanation': 'Explain how a refrigerator moves heat from cold to warm, and why that does not break the laws of physics.',
        'translation': f'Translate this into German.\n\n{guide[1500:4500]}',
    }


def ask(port, text, tokens, temperature=0, seed=1):
    body = {'model': 'blama', 'messages': [{'role': 'user', 'content': text}], 'max_tokens': tokens, 'temperature': temperature, 'seed': seed, 'reasoning_effort': 'low'}
    request = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=900) as r:
        answer = json.load(r)
    said = answer['choices'][0]['message']
    return (said.get('reasoning_content') or '') + '\n\n' + (said.get('content') or ''), answer['timings']


def wait(port, server, log):
    for _ in range(600):
        if server.poll() is not None:
            break
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2).close()
            return
        except (urllib.error.URLError, OSError):
            time.sleep(0.5)
    sys.exit(f'blama did not start:\n{pathlib.Path(log).read_text(encoding="utf-8", errors="replace")}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('blama'), p.add_argument('model'), p.add_argument('drafter')
    p.add_argument('--guesses', default='15,31'), p.add_argument('--tokens', type=int, default=500), p.add_argument('--times', type=int, default=2)
    p.add_argument('--port', type=int, default=18231), p.add_argument('--save')
    p.add_argument('--temperature', type=float, default=0), p.add_argument('--seed', type=int, default=1, help='of the first time; the next has the next')
    mine, more = sys.argv[1:], ['--cuda', '--ctx', '16384']
    if '--' in mine:
        mine, more = mine[:mine.index('--')], mine[mine.index('--') + 1:]
    a = p.parse_args(mine)
    rates, saved = {}, []
    for guesses in a.guesses.split(','):
        with tempfile.TemporaryDirectory() as folder:
            log = f'{folder}/log.txt'
            with open(log, 'wb') as out:
                server = subprocess.Popen([a.blama, a.model, '--serve', str(a.port), '--drafter', a.drafter, '--guesses', guesses, *more], stdout=out, stderr=out)
            try:
                wait(a.port, server, log)
                print(f'--guesses {guesses}\n' + '\n'.join(line for line in pathlib.Path(log).read_text(encoding='utf-8', errors='replace').splitlines() if 'blama:' in line), flush=True)
                # The first request of all is slow, so it doesn't count.
                ask(a.port, 'Say hello.', 16)
                for turn in range(a.times):
                    for kind, text in asks().items():
                        reply, t = ask(a.port, text, a.tokens, a.temperature, a.seed + turn)
                        # Every round writes one sure token and the guesses that came true.
                        rounds = max(t['predicted_n'] - t['draft_n_accepted'], 1)
                        rates.setdefault(kind, {}).setdefault(guesses, []).append((t['predicted_n'], t['predicted_ms']))
                        print(f"  {kind:13} {t['predicted_n']:4} tokens, {t['predicted_per_second']:6.1f} tok/s, {t['predicted_ms'] / rounds:5.1f} ms a round, "
                              f"{t['predicted_n'] / rounds:4.1f} tokens a round, {t['draft_n_accepted']} of {t['draft_n']} guesses right", flush=True)
                        saved.append(f'===== {kind}, --guesses {guesses}, time {turn + 1}\n{reply}\n')
                        if a.save:
                            pathlib.Path(a.save).write_text('\n'.join(saved), encoding='utf-8')
            finally:
                server.terminate()
                server.wait()
    first, *others = a.guesses.split(',')
    speed = lambda kind, g: 1000 * sum(n for n, _ in rates[kind][g]) / max(sum(ms for _, ms in rates[kind][g]), 1e-9)
    for g in others:
        gains = {kind: speed(kind, g) / max(speed(kind, first), 1e-9) for kind in rates}
        print(f'--guesses {g} against {first}: ' + ', '.join(f'{kind} {100 * (x - 1):+.0f}%' for kind, x in gains.items()))
        print(f'on average {100 * (math.exp(sum(map(math.log, gains.values())) / len(gains)) - 1):+.1f}%')


main()
