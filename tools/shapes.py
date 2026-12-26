"""Asks for JSON with and without a schema: does each reply fit, and what does it cost. Standard library only.

usage: python tools/shapes.py MINUTES URL                       a server that runs already, llama-server's too
       python tools/shapes.py MINUTES BLAMA MODEL [OPTIONS]     starts blama --serve by itself, and stops only that
"""
import json, socket, subprocess, sys, time, urllib.error, urllib.request

def thing(**fields): return {'type': 'object', 'properties': fields, 'required': list(fields), 'additionalProperties': False}
def some(items, least, most): return {'type': 'array', 'items': items, 'minItems': least, 'maxItems': most}
TEXT, NUMBER, WHOLE, BOOL = ({'type': t} for t in ('string', 'number', 'integer', 'boolean'))
ASKS = [ # name, question, schema, more of the request
    ('capitals', 'List five European capitals with country and population in millions, as JSON.', thing(capitals=some(thing(city=TEXT, country=TEXT, millions=NUMBER), 5, 5)), {}),
    ('review', 'Judge this review as JSON: "The kettle boils fast, but the lid broke after a week and nobody answers my mails."', thing(mood={'enum': ['good', 'mixed', 'bad']}, stars={'type': 'integer', 'minimum': 1, 'maximum': 5}, reasons=some(TEXT, 1, 3), recommend=BOOL), {}),
    ('long text', 'Write a story of about 250 words about a lighthouse keeper, as JSON with title, story and a list of the characters.', thing(title=TEXT, story=TEXT, characters=some(thing(name=TEXT, role=TEXT), 1, 5)), {}),
    ('nested', 'Plan a two-day trip to Kyoto as JSON: for each day its number and three stops with time as HH:MM, place and cost in yen, or null where it is free.', thing(days=some(thing(day=WHOLE, stops=some(thing(time={'type': 'string', 'pattern': '^[0-2][0-9]:[0-5][0-9]$'}, place=TEXT, yen={'anyOf': [WHOLE, {'type': 'null'}]}), 3, 3)), 2, 2)), {}),
    ('table', 'Give the first twelve chemical elements as JSON, with number, symbol, name and atomic mass.', thing(elements=some(thing(number=WHOLE, symbol=TEXT, name=TEXT, mass=NUMBER), 12, 12)), {}),
    ('warm', 'Invent three board games as JSON, with name, players from and to, and one sentence about each.', thing(games=some(thing(name=TEXT, least=WHOLE, most=WHOLE, about=TEXT), 3, 3)), {'temperature': 0.7, 'seed': 7}),
    ('streamed', 'Name four rivers with their length in kilometres and the sea they reach, as JSON.', thing(rivers=some(thing(name=TEXT, km=NUMBER, sea=TEXT), 4, 4)), {'stream': True}),
]

def misfit(v, s, at='it'):
    """Says where a value breaks its schema, or nothing."""
    import re
    if 'anyOf' in s: return None if any(misfit(v, o) is None for o in s['anyOf']) else f'{at} fits no choice'
    if 'enum' in s: return None if v in s['enum'] else f'{at} is {v!r}'
    kind, number = s['type'], isinstance(v, (int, float)) and not isinstance(v, bool)
    right = {'string': isinstance(v, str), 'number': number, 'integer': number and v == int(v), 'boolean': isinstance(v, bool), 'null': v is None, 'array': isinstance(v, list), 'object': isinstance(v, dict)}[kind]
    if not right: return f'{at} is no {kind}: {str(v)[:40]!r}'
    if number and not s.get('minimum', v) <= v <= s.get('maximum', v): return f'{at} is {v}'
    if 'pattern' in s and not re.search(s['pattern'], v): return f'{at} is {v!r}'
    if kind == 'array':
        if not s['minItems'] <= len(v) <= s['maxItems']: return f'{at} has {len(v)} items'
        return next((m for i, x in enumerate(v) if (m := misfit(x, s['items'], f'{at}[{i}]'))), None)
    if kind == 'object':
        if set(v) != set(s['properties']): return f'{at} has the names {sorted(v)}'
        return next((m for k, x in v.items() if (m := misfit(x, s['properties'][k], f'{at}.{k}'))), None)

def judge(text, schema):
    try: return misfit(json.loads(text), schema)
    except ValueError as e: return f'no JSON: {e}'

def ask(url, question, more, left):
    """The answer, why it ended, its timings and the seconds to the first letter of the answer (streamed only)."""
    body = {'messages': [{'role': 'user', 'content': question}], 'max_tokens': 1500, 'temperature': 0, 'reasoning_effort': 'low', **more}
    r = urllib.request.Request(url + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(r, timeout=max(5, left)) as f:
        if not more.get('stream'):
            whole = json.load(f); c = whole['choices'][0]
            return c['message']['content'] or '', c['finish_reason'], whole.get('timings') or {}
        text, end, times = '', None, {}
        for line in f:
            line = line.decode().strip()
            if not line.startswith('data:') or line == 'data: [DONE]': continue
            part = json.loads(line[5:]); times = part.get('timings') or times
            for c in part.get('choices', []): text += c['delta'].get('content') or ''; end = c.get('finish_reason') or end
        return text, end, times

def main():
    end = time.time() + float(sys.argv[1]) * 60; url, run = sys.argv[2].rstrip('/'), None
    if not url.startswith('http'):
        with socket.socket() as s: s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]
        url, run = f'http://127.0.0.1:{port}', subprocess.Popen([*sys.argv[2:], '--serve', str(port)])
    try:
        while True:
            try: urllib.request.urlopen(url + '/health', timeout=2); break
            except OSError:
                if (run and run.poll() is not None) or time.time() > end: sys.exit('the server is not ready')
                time.sleep(0.5)
        fits = ended = 0; sums = {False: [0, 0.0, 0, 0], True: [0, 0.0, 0, 0]}
        ask(url, 'Say hello.', {}, end - time.time())
        for name, question, schema, more in ASKS:
            for held in (False, True):
                if time.time() > end: print('out of time', flush=True); return
                form = {'response_format': {'type': 'json_schema', 'json_schema': {'name': 'reply', 'schema': schema, 'strict': True}}} if held else {}
                try: text, why, t = ask(url, question, {**more, **form}, end - time.time())
                except urllib.error.HTTPError as e: print(f'{name}, schema {held}: refused, {e.code} {e.read().decode()[:300]}', flush=True); ended += held; continue
                wrong = judge(text, schema)
                if held and why == 'stop': ended += 1; fits += wrong is None
                n, ms = t.get('predicted_n', 0), t.get('predicted_ms', 0.0); tried, right = t.get('draft_n', 0), t.get('draft_n_accepted', 0)
                for i, x in enumerate((n, ms, tried, right)): sums[held][i] += x
                print(f"{name:10} {'schema' if held else 'free':6} ended {why}, {n} tokens at {t.get('predicted_per_second', 0):.1f}/s, guesses {right} of {tried}, {'fits' if wrong is None else wrong}", flush=True)
                if held: print('   ' + text[:220].replace('\n', ' '), flush=True)
        for held in (False, True):
            n, ms, tried, right = sums[held]
            print(f"{'with a schema' if held else 'free'}: {n} tokens at {n / ms * 1000 if ms else 0:.1f}/s, guesses {right} of {tried}")
        print(f'with a schema, {fits} of {ended} that ended by themselves fit')
    finally:
        if run: run.kill(); run.wait()

if __name__ == '__main__': main()
