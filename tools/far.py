"""Fills a chat almost to its limit with a long list, asks about entries all through it, and times it. Standard library only.

usage: python tools/far.py MINUTES TOKENS URL                       a server that runs already, llama-server's too
       python tools/far.py MINUTES TOKENS BLAMA MODEL [OPTIONS]     starts blama --serve --ctx TOKENS by itself, and stops only that
"""
import json, random, socket, subprocess, sys, time, urllib.error, urllib.request

end, limit, where = time.time() + 60 * float(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
SPARE = 6000 # for the questions, the replies and the thoughts
dice = random.Random(5)
WHAT = 'brass hinges,copper nails,glass beads,wool socks,tin whistles,oak pegs,paper kites,clay cups,steel springs,silk ribbons'.split(',')
WHO = 'Mara,Tobin,Ilse,Quentin,Priya,Oskar,Junia,Felix,Noor,Bram'.split(',')

def post(path, body, wait=None):
    r = urllib.request.Request(url + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(r, timeout=wait or max(5, end - time.time())))

def ledger(tokens):
    """Entries of about `tokens` tokens, by the server's own count, and what is in each."""
    facts, lines, names = [], [], set()
    def more(n):
        for _ in range(n):
            code = ''
            while not code or code in names: code = ''.join(dice.choice('BCDFGHJKLMNPQRSTVWXZ') for _ in range(2)) + str(dice.randrange(100, 1000))
            names.add(code); facts.append((code, dice.randrange(100, 10000), dice.choice(WHAT), dice.choice(WHO)))
            lines.append('Crate %s holds %d %s and was checked by %s.' % facts[-1])
    more(100); each = len(post('/tokenize', {'content': '\n'.join(lines)})['tokens']) / 100
    more(int(tokens / each) - 100)
    return facts, '\n'.join(lines)

run = None
if where.startswith('http'): url = where.rstrip('/')
else:
    with socket.socket() as s: s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]
    url, run = f'http://127.0.0.1:{port}', subprocess.Popen([*sys.argv[3:], '--serve', str(port), '--ctx', str(limit)])
try:
    start = time.time()
    while True:
        try: urllib.request.urlopen(url + '/health', timeout=2); break
        except OSError:
            if (run and run.poll() is not None) or time.time() > end: sys.exit('the server is not ready')
            time.sleep(0.5)
    if run: print(f'ready after {time.time() - start:.1f} s')
    facts, text = ledger(limit - SPARE)
    talk, right, asked, sums = [], 0, 0, [0, 0.0, 0, 0]
    def ask(question, room):
        talk.append({'role': 'user', 'content': question})
        r = post('/v1/chat/completions', {'model': 'x', 'messages': talk, 'max_tokens': room, 'temperature': 0, 'reasoning_effort': 'low', 'chat_template_kwargs': {'reasoning_effort': 'low'}})
        c, t = r['choices'][0], r.get('timings') or {}; said = c['message'].get('content') or ''
        talk.append({'role': 'assistant', 'content': said})
        for i, k in enumerate(('predicted_n', 'predicted_ms', 'draft_n', 'draft_n_accepted')): sums[i] += t.get(k, 0)
        return said, c['finish_reason'], f"{t.get('cache_n', 0)} kept, {t.get('prompt_n', 0)} read in {t.get('prompt_ms', 0) / 1000:.2f} s ({t.get('prompt_per_second', 0):.0f}/s), {t.get('predicted_n', 0)} written at {t.get('predicted_per_second', 0):.1f}/s, guesses {t.get('draft_n_accepted', 0)} of {t.get('draft_n', 0)}"
    for i, part in enumerate((0.02, 0.5, 0.98, 0.25, 0.75, 0.1, 0.9, 0.4)):
        if time.time() > end: print('out of time'); break
        code, count, what, who = facts[int(part * len(facts))]
        want = (str(count), who) if i % 2 == 0 else (what,)
        q = f'How many things are in crate {code}, and who checked it? Answer with the number and the name only.' if i % 2 == 0 else f'What does crate {code} hold? Answer with the thing only, without the number.'
        said, why, note = ask(('This is the list of a warehouse.\n\n' + text + '\n\n' if i == 0 else '') + q, 500)
        good = all(w.lower() in said.lower().replace(',', '') for w in want); right += good; asked += 1
        print(f"{'right' if good else 'WRONG'} at {part * 100:.0f}% of the list: {said.strip()[:80]!r}{'' if good else f', wanted {want}, ended {why}'}; {note}", flush=True)
    for q in ('Write a Python class for such a warehouse, with methods to add a crate, find it by its code, and count the things by kind. Code only.', 'Explain to a new clerk in about 200 words how the list is made and how to look something up.'):
        if time.time() > end: print('out of time'); break
        said, why, note = ask(q, 700); print(f"wrote, ended {why}: {said.strip()[:90]!r}; {note}", flush=True)
    n, ms, tried, good = sums
    print(f'\n{limit} tokens: {right} of {asked} right; {n} written at {n / ms * 1000 if ms else 0:.1f}/s in all, guesses {good} of {tried}')
finally:
    if run: run.kill(); run.wait()
