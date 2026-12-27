"""Times going back to an earlier conversation in blama, with and without the attic (--cache-ram).

usage: python back.py OUT.txt MINUTES BLAMA.exe MODEL.gguf [blama options, such as --cuda --drafter FILE --ctx 16384]

Two long chats, about blama's reference and a source file, take turns through the server, with a short question between, as an app
that asks for a title does. Everything goes to OUT.txt. A file called stop next to this one ends it.
"""
import json, os, socket, subprocess, sys, time, urllib.request

here = os.path.dirname(os.path.abspath(__file__))
out, minutes, blama, model, options = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5:]
end = time.time() + minutes * 60
log = open(out, 'w', encoding='utf-8')
def say(s): print(s, flush=True); log.write(s + '\n'); log.flush()
def text(name, size): return open(os.path.join(here, '..', name), encoding='utf-8', errors='replace').read()[:size]

def chat(port, turns, most=400):
    if time.time() > end or os.path.exists(os.path.join(here, 'stop')): raise SystemExit('stopped')
    body = json.dumps({'messages': turns, 'max_tokens': most, 'temperature': 0, 'reasoning_effort': 'low'}).encode()
    r = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', body, {'Content-Type': 'application/json'})
    a = json.loads(urllib.request.urlopen(r, timeout=600).read())
    m = a['choices'][0]['message']
    return (m.get('content') or ''), (m.get('reasoning_content') or ''), a['timings']

def ask(s): return {'role': 'user', 'content': s}
def run(extra):
    with socket.socket() as s: s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]
    say(f"\n== {' '.join(options + extra)}")
    errors = open(out + '.err', 'a', encoding='utf-8')
    p = subprocess.Popen([blama, model, '--serve', str(port), *options, *extra], stderr=errors)
    said = []
    try:
        for _ in range(1200):
            if p.poll() is not None: raise SystemExit(f'blama ended with {p.returncode}, see {out}.err')
            try: urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=5); break
            except OSError: time.sleep(0.25)
        a = [ask('Summarize this in one sentence.\n\n' + text('docs/reference.md', 36000))]
        b = [ask('What does this code do? One sentence.\n\n' + text('src/server/serve.blood', 20000))]
        title = [ask('Write a title of three words for a chat about cooking rice.')]
        for name, turns, more in [
            ('A, new', a, None), ('B, new', b, None), ('a title', title, None), ('back to A', a, 'And in five words?'), ('back to B', b, 'And in five words?'),
            ('B goes on', b, 'Which language is it?'), ('back to A', a, 'Name one detail.'), ('A, the same again', a, ''), ('back to B', b, 'Name one function.'),
        ]:
            if more: turns.append(ask(more))
            words, thoughts, t = chat(port, turns)
            say(f"{name}: {t['cache_n']} of {t['cache_n'] + t['prompt_n']} tokens were there, ready after {t['prompt_ms']:.1f} ms, wrote {t['predicted_n']} at {t['predicted_per_second']:.0f} tok/s")
            said.append((name, thoughts, words))
            if more != '': turns.append({'role': 'assistant', 'content': words or 'Yes.'})
    finally:
        p.kill(); p.wait()
    return said

with_, without = run([]), run(['--cache-ram', '0'])
say('')
for (name, t1, w1), (_, t2, w2) in zip(with_, without):
    say(f"{name}: {'the same reply' if (t1, w1) == (t2, w2) else 'ANOTHER reply'}")
    if (t1, w1) != (t2, w2): say(f'  with:    {(t1 + " | " + w1)!r}\n  without: {(t2 + " | " + w2)!r}')
say('done')
