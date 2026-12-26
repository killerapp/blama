"""Asks blama the questions in hard.json about hard.png with several settings. Standard library only.
usage: python ask.py MINUTES BLAMA MODEL MMPROJ "" "--image-exact 10" ... -- OPTIONS FOR ALL
Prints how long each question took to its first token, too: the first one, then the range of the others, for which
blama remembers the picture. What the server says goes to stderr. Stops by itself after MINUTES, and stops only the servers it starts."""
import base64, json, os, socket, subprocess, sys, time, urllib.request
here = os.path.dirname(os.path.abspath(__file__))
end = time.time() + float(sys.argv[1]) * 60
blama, model, eyes = sys.argv[2:5]
cut = sys.argv.index('--') if '--' in sys.argv else len(sys.argv)
settings, common = sys.argv[5:cut] or [''], sys.argv[cut + 1:]
asks = json.load(open(os.path.join(here, 'hard.json')))
def reply(port, body):
    # Seconds to the first token, thoughts included, and the reply.
    r = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', json.dumps(body | {'stream': True}).encode(), {'Content-Type': 'application/json'})
    start, first, said = time.time(), None, ''
    with urllib.request.urlopen(r, timeout=max(5, end - time.time())) as lines:
        for line in lines:
            if not line.startswith(b'data: {'): continue
            for c in json.loads(line[6:]).get('choices') or []:
                d = c.get('delta') or {}
                if first is None and (d.get('content') or d.get('reasoning_content')): first = time.time() - start
                said += d.get('content') or ''
    return first or time.time() - start, said.strip()
url = 'data:image/png;base64,' + base64.b64encode(open(os.path.join(here, 'hard.png'), 'rb').read()).decode()
for s in settings:
    if time.time() > end: print('SKIPPED', s or '(16 bits)'); continue
    with socket.socket() as k: k.bind(('127.0.0.1', 0)); port = k.getsockname()[1]
    p = subprocess.Popen([blama, model, '--mmproj', eyes, *common, *s.split(), '--serve', str(port)], stdout=subprocess.DEVNULL)
    try:
        while True:
            try: urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2); break
            except Exception:
                if p.poll() is not None or time.time() > end: sys.exit(f'{s}: the server did not start')
                time.sleep(0.5)
        right, waits = 0, []
        for a in asks:
            body = {'messages': [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': url}}, {'type': 'text', 'text': a['ask']}]}], 'max_tokens': 600, 'temperature': 0, 'reasoning_effort': 'low'}
            first, said = reply(port, body); waits.append(first)
            good = a['answer'] in said.replace(',', '').split() or said.replace(',', '').strip('.* ') == a['answer']; right += good
            if not good: print(f"  wrong: {a['ask']} said {said[:80]!r}, right is {a['answer']}")
        print(f"{s or '(16 bits)'}: {right} of {len(asks)} right, first token after {waits[0]:.2f} s, then {min(waits[1:]):.2f} to {max(waits[1:]):.2f}", flush=True)
    finally: p.kill(); p.wait()
