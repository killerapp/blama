"""Compares what blama and llama-server do when a request leaves out how to choose words and how long to think.

usage: python tools/usual.py COMMAND.json OUT.json [NAME ...] [--no-card] [--minutes 15] [--quick]

COMMAND.json is the one of tools/dropin.py. Its options must not set a temperature, a seed or an effort, or that is what gets
compared. Each program gets the same requests, one program after the other. Exits with 1 if a check fails. The speeds and
the lengths of thoughts are there to read, not to pass. With --quick only a few words are drawn and nothing is timed.
"""
import argparse, collections, json, os, statistics, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sides'))
import sides
from dropin import Client

SETTINGS = 'temperature', 'top_k', 'top_p', 'min_p', 'repeat_penalty', 'repeat_last_n', 'presence_penalty', 'frequency_penalty'
OPEN = 'My favourite colour has always been'
QUESTIONS = {'easy': 'What is the capital of France?', 'middle': 'A train leaves at 9:40 and arrives at 13:05. How long does it take?',
             'hard': 'How many positive whole numbers below 1000 are divisible by 3 or 5, but not by 15?'}
WRITING = {'code': 'Write a Python class for a bank account with deposits, withdrawals and a history. Only the code.',
           'story': 'Write a story of about 250 words about a lighthouse keeper who finds a letter.'}

def apart(a, b):
    """The part of the draws that would have to change to make two counts alike, from 0 to 1."""
    n, m = sum(a.values()), sum(b.values())
    return sum(abs(a[k] / n - b[k] / m) for k in {*a, *b}) / 2

def look(client, engine, quick, note):
    client.usual = client.get('/props')['default_generation_settings']['params']
    out = {'settings': {k: round(client.usual[k], 4) for k in SETTINGS}}; note('starts with', out['settings'])
    out['prompt'] = client.get('/apply-template', {'messages': [sides.user('Hello')]})['prompt']
    draw = lambda **more: client.get('/completion', {'prompt': OPEN, 'n_predict': 1, 'cache_prompt': True, **more})['content']
    times = 40 if quick else 400
    out['draws'] = {}
    for name, more in (('unasked', {}), ('at 0.8', {'temperature': 0.8}), ('at 1.5', {'temperature': 1.5}), ('at 0', {'temperature': 0})):
        n = times if name != 'at 0' else 5
        out['draws'][name] = dict(collections.Counter(draw(**more) for _ in range(n)).most_common())
        note(f'first words {name}', dict(list(out['draws'][name].items())[:6]))
    # 8 tokens each: with the same seed the same, without one not.
    few = lambda **more: client.get('/completion', {'prompt': OPEN, 'n_predict': 8, 'temperature': 1.5, **more})['content']
    out['seeded'] = len({few(seed=7) for _ in range(4)}); out['unseeded'] = len({few() for _ in range(6)}); note('different replies with one seed, and without', (out['seeded'], out['unseeded']))
    if quick: return out
    out['speeds'] = {}
    for what, ask in WRITING.items():
        for heat in (0, None, 1.0):
            got = [engine.chat([sides.user(ask)], 500, quiet=True, temperature=heat, **({'seed': n + 1} if heat != 0 else {})) for n in range(3)]
            out['speeds'][f'{what}, {"unasked" if heat is None else heat}'] = [round(g['predicted_per_second'], 1) for g in got]
        note(f'{what}, tokens a second', {k.split(', ')[1]: v for k, v in out['speeds'].items() if k.startswith(what)})
    out['thinking'] = {}
    for what, ask in QUESTIONS.items():
        for effort in ('low', None):
            more = {'chat_template_kwargs': {'reasoning_effort': effort}, 'reasoning_effort': effort} if effort else {'chat_template_kwargs': {}, 'reasoning_effort': None}
            got = engine.chat([sides.user(ask)], 8000, quiet=True, temperature=0, **more)
            out['thinking'][f'{what}, {effort or "unasked"}'] = {'tokens': got['predicted_n'], 'seconds': round(got['all'], 1), 'why': got['why'], 'answer': got['text'][-200:]}
            note(f'{what}, thinking {effort or "unasked"}', f"{got['predicted_n']} tokens, {got['all']:.1f} s, {got['why']}: {got['text'][-80:]!r}")
    return out

def main():
    p = argparse.ArgumentParser(usage=__doc__); p.add_argument('config'); p.add_argument('out'); p.add_argument('names', nargs='*')
    p.add_argument('--no-card', action='store_true'); p.add_argument('--quick', action='store_true'); p.add_argument('--minutes', type=float, default=15); a = p.parse_args()
    with open(a.config, encoding='utf-8') as f: config = json.load(f)
    for o in ('--temp', '--temperature', '--seed', '-s', '--top-k', '--top-p', '--min-p', '--reasoning-effort', '--chat-template-kwargs'):
        if o in config['options']: sys.exit(f'{o} is in the options, so this would only compare that')
    seen, bad = {}, []
    watch = sides.Watch(config, a.minutes, not a.no_card and sides.smi('total') is not None)
    try:
        for name, program in config['programs'].items():
            if a.names and name not in a.names: continue
            print(f'\n== {name}', flush=True)
            with sides.Served(name, [program, *config['options']], watch, False, f'{a.out}.{name}.log') as e:
                e.key = config.get('api_key')
                seen[name] = look(Client(e.url, e.key, watch), e, a.quick, lambda what, v: print(f'  {what}: {v}', flush=True))
                seen[name]['peak'] = watch.peak
            sides.save(a.out, seen)
    except sides.Stop as x: bad.append(f'STOPPED: {x}')
    finally: watch.close()
    for name, s in seen.items():
        if len(s['draws']['at 0']) != 1: bad.append(f'{name}: at temperature 0 the first word changes')
        if len(s['draws']['unasked']) < 2: bad.append(f'{name}: unasked, it always starts with the same word')
        if s['unseeded'] < 2: bad.append(f'{name}: without a seed the replies are all the same')
        if s['seeded'] != 1: print(f"{name}: one seed gave {s['seeded']} different replies, as it can where rounding differs")
    if len(seen) > 1:
        (one, x), (two, y) = list(seen.items())[:2]
        if x['settings'] != y['settings']: bad.append(f"the settings differ: {x['settings']} and {y['settings']}")
        if x['prompt'] != y['prompt']: bad.append(f"the prompts differ: {x['prompt']!r} and {y['prompt']!r}")
        for how in ('unasked', 'at 0.8', 'at 1.5'):
            a_, b = (collections.Counter(s['draws'][how]) for s in (x, y))
            # What chance alone does: both draw from the two together, many times over.
            both, dice, n, m = list((a_ + b).elements()), sides.random.Random(1), sum(a_.values()), sum(b.values()); far = []
            for _ in range(1000): dice.shuffle(both); far.append(apart(collections.Counter(both[:n]), collections.Counter(both[n:])))
            limit = sorted(far)[990]; d = apart(a_, b)
            print(f'{how}: {one} and {two} differ in {d:.1%} of the first words. Chance alone gives {statistics.median(far):.1%}, and {limit:.1%} once in a hundred times')
            if d > limit: bad.append(f'{how}: the first words differ more than by chance')
    print('\n'.join(['', *bad]) if bad else '\nboth do the same' if len(seen) > 1 else '\nas it should be'); return bool(bad)

if __name__ == '__main__': sys.exit(main())
