"""Times a running blama server, or any other with the same API, while 1, 2 and 4 people ask it something at once.
Everyone gets a prompt of their own and the likeliest reply. Prints how fast all of them together and each one alone are answered,
how long the first word takes, and whether a reply has the same words as when nobody else asks.

Start blama with --at-once 4 for this, since it answers one after the other by default.

usage: python tools/crowd.py PORT [--model NAME] [--tokens 300] [--words 600] [--people 1,2,4] [--save FILE]

Replies may part from those written alone, because blama rounds a batch's vectors together. How far they are the same is told in
letters. --save writes all of them to a file, to see whether they make sense. Even with blama's
`--round token` they part, because a card adds up in another order for another number of tokens, and near ties then fall the other way. Whether
blama keeps conversations apart is for `--judge FILE --judge-together N` to tell.
"""
import argparse, json, threading, time, urllib.request

SUBJECTS = ['a harbour town', 'a night train', 'an orchard in winter', 'a clock repair shop', 'a lighthouse keeper', 'a desert road', 'a violin maker', 'a flooded library']
ASKS = ['Write a Python class for a priority queue with tests.', 'Explain step by step how a refrigerator works.', 'Write a short story that takes place there.',
        'Write a JavaScript function that parses CSV, and explain it.', 'List the causes of the First World War and discuss each.', 'Write a C function that sorts a linked list.',
        'Explain how a violin makes sound.', 'Plan a week of meals with recipes.']

def prompt(i, words):
    about = SUBJECTS[i % len(SUBJECTS)]
    lines = [f'Note {n} about {about}: item {n * 7 + i} was seen {n % 5 + 1} times near place {n * 13 % 97}.' for n in range(words // 15)]
    return '\n'.join([*lines, ASKS[i % len(ASKS)]])

def ask(a, i, out):
    body = {'model': a.model, 'messages': [{'role': 'user', 'content': prompt(i, a.words)}], 'max_tokens': a.tokens, 'temperature': 0, 'reasoning_effort': 'low', 'stream': True}
    r = urllib.request.Request(f'http://127.0.0.1:{a.port}/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    start, first, text, timings = time.time(), None, '', {}
    for line in urllib.request.urlopen(r, timeout=600):
        if not line.startswith(b'data: {'): continue
        e = json.loads(line[6:])
        if 'error' in e: raise SystemExit(e)
        for c in e['choices']:
            new = (c['delta'].get('reasoning_content') or '') + (c['delta'].get('content') or '')
            if new and first is None: first = time.time()
            text += new
        timings = e.get('timings') or timings
    out[i] = {'start': start, 'first': first or time.time(), 'end': time.time(), 'text': text, 'made': timings.get('predicted_n', 0), 'rate': timings.get('predicted_per_second', 0)}

def alike(a, b): return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('port', type=int); p.add_argument('--model', default='blama'); p.add_argument('--tokens', type=int, default=300)
    p.add_argument('--words', type=int, default=600); p.add_argument('--people', default='1,2,4'); p.add_argument('--save')
    a = p.parse_args()
    alone, saved = {}, []
    for people in map(int, a.people.split(',')):
        out = {}
        if people == 1:
            # The first request of all is slow, so it doesn't count. Then everybody on their own.
            ask(argparse.Namespace(**{**vars(a), 'tokens': 8}), 7, {})
            for i in range(max(map(int, a.people.split(',')))): ask(a, i, alone)
            made, took = sum(o['made'] for o in alone.values()), sum(o['end'] - o['first'] for o in alone.values())
            out = alone
            # Whether one person's reply is even the same twice.
            again = {}; ask(a, 0, again)
            print(f"the first reply again, alone: {'the same' if again[0]['text'] == alone[0]['text'] else 'different after %d letters' % alike(again[0]['text'], alone[0]['text'])}")
        else:
            crowd = [threading.Thread(target=ask, args=(a, i, out)) for i in range(people)]
            for t in crowd: t.start()
            for t in crowd: t.join()
            if len(out) < people: raise SystemExit('a request failed')
            made, took = sum(o['made'] for o in out.values()), max(o['end'] for o in out.values()) - min(o['first'] for o in out.values())
        each = sum(o['rate'] for o in out.values()) / len(out)
        wait = max(o['first'] - o['start'] for o in out.values())
        same = f", {sum(out[i]['text'] == alone[i]['text'] for i in out)} of {people} replies as when alone, the same for {[alike(out[i]['text'], alone[i]['text']) for i in sorted(out)]} of {[len(alone[i]['text']) for i in sorted(out)]} letters" if people > 1 and alone else ''
        print(f'{people} at once: {made / max(took, 1e-9):.1f} tok/s together, {each:.1f} each, first word after {wait:.2f} s at most{same}')
        saved += [f'===== {people} at once, person {i}: {ASKS[i % len(ASKS)]}\n{out[i]["text"]}\n' for i in sorted(out)]
        if a.save: open(a.save, 'w', encoding='utf-8').write('\n'.join(saved))
