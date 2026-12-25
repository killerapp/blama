"""Tests long conversations through the server, with a small random Glimmer-style model whose window is short.
Requests go on, drop part of a reply, change earlier text and start anew. Each must be answered as by a server
that has just started and forgets nothing. The same goes for a Llama-style model, which has no window, and on a card
for Glimmer with only its last layer there, which has none either. Those must remember all that two requests share.

usage: python tools/forget.py BLAMA [blama options, such as --card 0]
"""
import json, random, sys, tempfile, os
from gguf import GGMLQuantizationType as T
import calls
from compare import write

WINDOW = 100  # so the rolling memory has room for 1,224 tokens

class Server(calls.Server):
    def __init__(self, blama, model, options):
        run = calls.subprocess.Popen
        calls.subprocess.Popen = lambda args, **k: run(args + options, **k)
        try: super().__init__(blama, model)
        finally: calls.subprocess.Popen = run

def ask(server, text):
    # Every letter is a token, and so is each of the chat labels around the text.
    code, body = server.post('/v1/chat/completions', {'messages': [{'role': 'user', 'content': text}], 'max_tokens': 24})
    assert code == 200, body
    a = json.loads(body)
    return a['choices'][0]['message']['content'], a['timings']['cache_n'], a['usage']['prompt_tokens']

if __name__ == '__main__':
    blama, options = sys.argv[1], sys.argv[2:]
    rng = random.Random(4)
    more = lambda n: ''.join(rng.choice('abcdefghijklmnopqrstuvwxyz') for _ in range(n))
    rules = more(1500)
    first = rules + more(700)
    second = first + more(900)
    third = second + more(1300)
    # What is asked, and the least and the most of the text that may still be remembered. What comes before
    # the text counts too, but not here.
    asks = [
        ('a long prompt', first, 0, 0),
        ('the same again', first, 2200, 2200),
        ('more', second, 2200, 2200),
        ('and more', third, 3100, 3100),
        ('dropping two prompts', second + more(40), 3100, 3100),
        ('changing the last prompt', first + more(500), 2200, 2200),
        ('changing the instructions', more(1) + first[1:], 0, 0),
        ('new instructions', rules + more(300), 0, 0),
        ('another conversation with them', rules + more(1400), 0, 1500),
        ('and one more', rules + more(200), 1500, 1500),
    ]
    # Something to guess from.
    asks.append(('text that repeats', 'abc' * 100, 0, 0))
    ways = [('muse-glimmer', options, not {'--remember-all'} & {*options}), ('llama', options, False)]
    if options: ways.append(('muse-glimmer', [*options, '--gpu-layers', '1'], False))
    with tempfile.TemporaryDirectory() as folder:
        for family, with_, forgets in ways:
            print(' '.join([family, *with_]))
            model = os.path.join(folder, 'm.gguf')
            write(model, family, T.F32, False, 128, 128, 4, 2, 32, 4, window=WINDOW)
            before = ''
            with Server(blama, model, with_) as s:
                for name, text, least, most in asks:
                    said, kept, size = ask(s, text)
                    with Server(blama, model, [*with_, '--remember-all']) as fresh: right, none, _ = ask(fresh, text)
                    assert none == 0
                    print(f"  {name}: {kept} of {size} tokens remembered{'' if said == right else ', and a DIFFERENT reply'}")
                    around = size - len(text)
                    if not forgets: least = len(os.path.commonprefix([before, text])) - 1; most = least + 1
                    if said != right or not least <= kept <= most + around: sys.exit('that is wrong')
                    before = text
    print('all replies are those of a fresh start')
