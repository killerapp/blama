"""Workers of a factory at the same moment, each in a long chat of its own with tools' results and now and then a picture. Standard library only.

usage: python tools/workers.py MINUTES WORKERS TOKENS THOUGHTS.txt URL                       a server that runs already, llama-server's too
       python tools/workers.py MINUTES WORKERS TOKENS THOUGHTS.txt BLAMA MODEL [OPTIONS]     starts blama --serve by itself, and stops only that

TOKENS is how full each chat is at first. Every reply goes to THOUGHTS.txt whole, with what the model thought before it.
"""
import base64, json, os, random, socket, subprocess, sys, threading, time, urllib.error, urllib.request

here = os.path.dirname(os.path.abspath(__file__))
end, workers, tokens, notes, where = time.time() + 60 * float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), open(sys.argv[4], 'w', encoding='utf-8'), sys.argv[5]
WHAT = 'brass hinges,copper nails,glass beads,wool socks,tin whistles,oak pegs,paper kites,clay cups,steel springs,silk ribbons'.split(',')
WHO = 'Mara,Tobin,Ilse,Quentin,Priya,Oskar,Junia,Felix,Noor,Bram'.split(',')
IMAGE = 'data:image/png;base64,' + base64.b64encode(open(os.path.join(here, 'hard', 'hard.png'), 'rb').read()).decode()
SEEN = json.load(open(os.path.join(here, 'hard', 'hard.json')))
lock, wrong, asked, writing = threading.Lock(), [], [0], []

def post(path, body):
    r = urllib.request.Request(url + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(r, timeout=max(5, end - time.time())))

def ledger(dice, prefix):
    facts, lines = [], []
    def more(n):
        for _ in range(n):
            facts.append((f'{prefix}{len(facts):05d}', dice.randrange(100, 10000), dice.choice(WHAT), dice.choice(WHO)))
            lines.append('Crate %s holds %d %s and was checked by %s.' % facts[-1])
    more(100); each = len(post('/tokenize', {'content': '\n'.join(lines)})['tokens']) / 100
    more(max(0, int(tokens / each) - 100)); return facts, '\n'.join(lines)

def work(k):
    name = f'worker {k + 1}'; facts, text = ledger(random.Random(100 + k), 'KLMNPQRS'[k]); talk = []
    def ask(what, said, wants, room=3000):
        if time.time() > end: return
        talk.append({'role': 'user', 'content': said}); start = time.time(); more = 0
        try: r = post('/v1/chat/completions', {'model': 'x', 'messages': talk, 'max_tokens': room, 'temperature': 0, 'reasoning_effort': 'low', 'chat_template_kwargs': {'reasoning_effort': 'low'}})
        except Exception as e:
            why = e.read().decode(errors='replace')[:300] if isinstance(e, urllib.error.HTTPError) else ''
            with lock: wrong.append(f'{name}, {what}'); asked[0] += 1; print(f'WRONG  {name}, {what}: {type(e).__name__} {e} {why}', flush=True)
            talk.pop(); return
        c, t = r['choices'][0], r.get('timings') or {}; answer, thought = c['message'].get('content') or '', c['message'].get('reasoning_content') or ''
        talk.append({'role': 'assistant', 'content': answer}); good = bool(answer.strip()) and all(w.lower() in answer.lower().replace(',', '') for w in wants)
        with lock:
            asked[0] += 1
            if not good: wrong.append(f'{name}, {what}')
            writing.append((t.get('predicted_n', 0), t.get('predicted_ms', 0.0)))
            notes.write(f'=== {name}, {what}, ended {c["finish_reason"]}\n--- thought\n{thought}\n--- said\n{answer}\n\n'); notes.flush()
            print(f"{'right ' if good else 'WRONG '} {name}, {what}: {answer.strip()[:60]!r}{'' if good else f', wanted {wants}'}, ended {c['finish_reason']} after {time.time() - start:.2f} s; {t.get('cache_n', 0)} kept, {t.get('prompt_n', 0)} read in {t.get('prompt_ms', 0) / 1000:.2f} s, {t.get('predicted_n', 0)} written at {t.get('predicted_per_second', 0):.0f}/s, {len(thought)} letters of thought", flush=True)
    def crate(i): return facts[i][0]
    def about(i, first=''): f = facts[i]; ask(f'crate at {100 * i // len(facts)}%', first + f'How many things are in crate {f[0]}, and who checked it? Answer with the number and the name only.', (str(f[1]), f[3]))
    n = len(facts)
    about(n // 50, 'This is the list of a warehouse.\n\n' + text + '\n\n'); about(n // 2)
    see = SEEN[k % len(SEEN)]; ask('new picture', [{'type': 'image_url', 'image_url': {'url': IMAGE}}, {'type': 'text', 'text': see['ask']}], (see['answer'],))
    about(n * 9 // 10)
    ask('code', 'Write a Python class for such a warehouse, with methods to add a crate, find it by its code, and count the things by kind. Code only.', ('class', 'def'))
    log = '\n'.join(f'{i:04d} moved {crate((i * 37) % n)} to bay {(i * 7 + k) % 90}' for i in range(400))
    ask("a tool's long result", 'This is what the tool said:\n' + log + f'\n\nTo which bay did line 0123 move its crate? The number only.', (str((123 * 7 + k) % 90),))
    ask('explain', 'Explain to a new clerk in about 200 words how the list is made and how to look something up.', ('crate',))
    about(n // 4)

run = None
if where.startswith('http'): url = where.rstrip('/')
else:
    with socket.socket() as s: s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]
    url, run = f'http://127.0.0.1:{port}', subprocess.Popen([*sys.argv[5:], '--serve', str(port)])
try:
    while True:
        try: urllib.request.urlopen(url + '/health', timeout=2); break
        except OSError:
            if (run and run.poll() is not None) or time.time() > end: sys.exit('the server is not ready')
            time.sleep(0.5)
    start = time.time(); ts = [threading.Thread(target=work, args=(k,)) for k in range(workers)]
    for t in ts: t.start()
    for t in ts: t.join()
    n, took = sum(w[0] for w in writing), time.time() - start
    print(f"\n{workers} at once, chats of {tokens} tokens: {asked[0] - len(wrong)} of {asked[0]} right, {n} written, all done in {took:.1f} s{'; WRONG: ' + ', '.join(wrong) if wrong else ''}{'; out of time' if time.time() > end else ''}")
finally:
    if run: run.kill(); run.wait()
