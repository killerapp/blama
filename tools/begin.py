"""Times the first token of new chats that share a long system message, as an app's chats do, on a blama with --cuda.

usage: python begin.py BLAMA.exe MODEL.gguf [blama options, such as --cuda --drafter FILE --ctx 16384]

Two apps, A and B, have a system message of about 9,600 tokens each. First A opens three chats, then B and A take turns. Every chat is new.
It does so with --cache-ram as it is and with --cache-ram 0. blama says how many tokens it didn't have to read.
"""
import json, os, socket, subprocess, sys, time, urllib.request

here = os.path.dirname(os.path.abspath(__file__))
blama, model, options = sys.argv[1], sys.argv[2], sys.argv[3:]
rules = open(os.path.join(here, '..', 'docs', 'reference.md'), encoding='utf-8').read()[:36000]

def chat(port, system, question):
    body = json.dumps({'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': question}], 'max_tokens': 40, 'temperature': 0, 'reasoning_effort': 'low'}).encode()
    r = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', body, {'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(r, timeout=600).read())['timings']

for extra in ([], ['--cache-ram', '0']):
    with socket.socket() as s: s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]
    print(f"\n== {' '.join(options + extra)}")
    p = subprocess.Popen([blama, model, '--serve', str(port), *options, *extra])
    try:
        for _ in range(600):
            try: urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2); break
            except OSError:
                if p.poll() is not None: sys.exit('blama ended')
                time.sleep(0.5)
        for i, app in enumerate('AAABABAB'):
            # A long question, so that what the layers with a window saw at the system message's end is gone from the card.
            question = f'Question {i}. ' + rules[i * 1500:i * 1500 + 12000] + '\nWhat is this text about?'
            t = chat(port, f'Rules of {app}. {rules}', question)
            print(f"chat {i + 1}, app {app}: {t['cache_n']} tokens were there, {t['prompt_n']} read, {t['prompt_ms']:.0f} ms", flush=True)
    finally: p.kill(); p.wait()
