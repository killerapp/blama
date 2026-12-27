"""Starts blama with a command made for llama-server, only the program changed, and asks it what apps ask.

usage: python tools/dropin.py COMMAND.json OUT.json [NAME ...] [--no-card] [--minutes 10]

COMMAND.json has the programs, and the rest of the command, which all of them get word for word:
  {"programs": {"llama-server": "/path/to/llama-server", "blama": "/path/to/blama"}, "options": ["-m", "glimmer.gguf", "--port", "{port}", ...],
   "api_key": "what follows --api-key, if that is there", "llama_swap": "http://127.0.0.1:8100" or null, "turn_folder": "...", "free_mib": 20500}
With NAME, only those programs are started. Without llama_swap's address this never asks whether somebody needs the card; see sides/PLAN.md.

Every program gets the same requests, one program after the other. Each check says what a client would see: whether the
request was taken, whether the answer is right where that can be known, and which fields it has. In the end, fields that the
first program sends and another doesn't are listed, since a client may miss those. Speed isn't looked at.
"""
import argparse, json, os, sys, time, urllib.error, urllib.request
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sides'))
import sides

WEATHER = {'name': 'get_weather', 'description': 'The weather in a city now.', 'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}
SHAPE = {'type': 'object', 'properties': {'city': {'type': 'string'}, 'country': {'type': 'string'}}, 'required': ['city', 'country'], 'additionalProperties': False}
ASK = 'What is the capital of France? Answer with one word.'

def fields(v, at=''):
    """The names of all fields in an answer, without their values. Lists count as one entry each."""
    if isinstance(v, dict): return set().union(*({f'{at}.{k}'.lstrip('.')} | fields(x, f'{at}.{k}') for k, x in v.items()))
    if isinstance(v, list): return set().union(*(fields(x, at + '[]') for x in v))
    return set()

class Client:
    def __init__(self, url, key, watch): self.url, self.key, self.watch = url, key, watch
    def open(self, path, body=None, key=True):
        self.watch.check()
        head = {'Content-Type': 'application/json'} | ({'Authorization': f'Bearer {self.key}'} if self.key and key else {})
        r = urllib.request.Request(self.url + path, None if body is None else json.dumps(body).encode(), head)
        return urllib.request.urlopen(r, timeout=max(5, self.watch.end - time.time()))
    def get(self, path, body=None):
        with self.open(path, body) as f: return json.load(f)
    def events(self, path, body):
        with self.open(path, {**body, 'stream': True}) as f:
            assert f.headers.get_content_type() == 'text/event-stream', f.headers.get_content_type()
            lines = f.read().decode().splitlines()
        return [json.loads(x[6:]) for x in lines if x.startswith('data: {')], lines

def chat(**more): return {'model': 'any', 'messages': [sides.user(ASK)], 'max_tokens': 600, 'temperature': 0, 'reasoning_effort': 'low', **more}
def told(answer): return answer['choices'][0]['message'].get('content') or ''

# Each check gives what came back, for its fields, and whether that is right: True, False, or None where nobody can know.

def models(c, _): v = c.get('/v1/models'); return v, len(v['data']) > 0
def props(c, _): v = c.get('/props'); return v, 'default_generation_settings' in v
def slots(c, _): return c.get('/slots'), None
def metrics(c, _):
    with c.open('/metrics') as f: names = {x.split()[2] for x in f.read().decode().splitlines() if x.startswith('# TYPE')}
    return dict.fromkeys(names, 0), len(names) > 0
def tokens(c, _): v = c.get('/tokenize', {'content': 'Hello, world.'}); return v, c.get('/detokenize', {'tokens': v['tokens']})['content'].strip() == 'Hello, world.'
def key(c, _):
    if not c.key: return {}, None
    try: c.open('/v1/chat/completions', chat(), key=False).close(); return {}, False
    except urllib.error.HTTPError as x: return json.load(x), x.code == 401
def whole(c, _): v = c.get('/v1/chat/completions', chat()); return v, 'Paris' in told(v)
def streamed(c, _):
    v, lines = c.events('/v1/chat/completions', chat(stream_options={'include_usage': True}))
    said = ''.join(d['delta'].get('content') or '' for e in v for d in e.get('choices') or [])
    return v, 'Paris' in said and lines[-2 if not lines[-1] else -1] == 'data: [DONE]' and any(e.get('usage') for e in v)
def chances(c, _):
    v = c.get('/v1/chat/completions', chat(logprobs=True, top_logprobs=3)); all_ = v['choices'][0]['logprobs']['content']
    return v, 'Paris' in told(v) and len(all_) > 0 and all(len(t['top_logprobs']) == 3 and t['logprob'] <= 0 for t in all_)
def choosing(c, _): v = c.get('/v1/chat/completions', chat(temperature=0.7, min_p=0.1, top_p=0.95, top_k=40, seed=7, repeat_penalty=1.05, presence_penalty=0.1, frequency_penalty=0.1)); return v, 'Paris' in told(v)
def schema(c, _):
    v = c.get('/v1/chat/completions', chat(messages=[sides.user('Give the city and country of the Eiffel Tower as JSON.')], response_format={'type': 'json_schema', 'json_schema': {'name': 'place', 'strict': True, 'schema': SHAPE}}))
    got = json.loads(told(v)); return v, set(got) == {'city', 'country'} and got['city'] == 'Paris'
def tool(c, _):
    turns, tools = [sides.user('What is the weather in Oslo now? Use the tool.')], [{'type': 'function', 'function': WEATHER}]
    first = c.get('/v1/chat/completions', chat(messages=turns, tools=tools)); m = first['choices'][0]['message']; call = m['tool_calls'][0]
    ok = first['choices'][0]['finish_reason'] == 'tool_calls' and call['function']['name'] == 'get_weather' and json.loads(call['function']['arguments'])['city'].startswith('Oslo')
    then = c.get('/v1/chat/completions', chat(messages=[*turns, m, {'role': 'tool', 'tool_call_id': call['id'], 'content': 'Snow, 4 degrees below zero.'}], tools=tools))
    return [first, then], ok and 'snow' in told(then).lower()
def said_in(items): return ''.join(p.get('text') or '' for i in items if i['type'] == 'message' for p in i['content'])
def responses(c, _): v = c.get('/v1/responses', {'model': 'any', 'input': ASK, 'max_output_tokens': 600, 'reasoning': {'effort': 'low'}}); return v, 'Paris' in said_in(v['output'])
def responses_streamed(c, _):
    v, _ = c.events('/v1/responses', {'model': 'any', 'input': ASK, 'max_output_tokens': 600, 'reasoning': {'effort': 'low'}})
    return {'events': dict.fromkeys(e['type'] for e in v)}, v[-1]['type'] == 'response.completed' and 'Paris' in said_in(v[-1]['response']['output'])
def responses_tool(c, _):
    v = c.get('/v1/responses', {'model': 'any', 'input': 'What is the weather in Oslo now? Use the tool.', 'tools': [{'type': 'function', **WEATHER}], 'max_output_tokens': 600, 'reasoning': {'effort': 'low'}})
    return v, any(i['type'] == 'function_call' and i['name'] == 'get_weather' and json.loads(i['arguments'])['city'].startswith('Oslo') for i in v['output'])
def anthropic(c, _): v = c.get('/v1/messages', {'model': 'any', 'messages': [sides.user(ASK)], 'max_tokens': 8000}); return v, 'Paris' in ''.join(b.get('text') or '' for b in v['content'])
def completion(c, _): v = c.get('/v1/completions', {'model': 'any', 'prompt': 'One, two, three, four,', 'max_tokens': 8, 'temperature': 0}); return v, 'five' in v['choices'][0]['text']
def picture(c, options):
    if '--mmproj' not in options and '-mm' not in options: return {}, None
    data, colour, n = sides.png(448, sides.random.Random(5)); v = c.get('/v1/chat/completions', chat(messages=[sides.user(f'How many {colour} squares are there? Answer with the number only.', sides.image(data))]))
    return v, str(n) in sides.numbers(told(v))
def wrong(c, _):
    """A broken request gets a reason and not a dropped connection."""
    try: c.get('/v1/chat/completions', {'messages': 'nonsense'}); return {}, False
    except urllib.error.HTTPError as x: return json.load(x), 400 <= x.code < 500

CHECKS = [('names its model', models), ('/props', props), ('/slots', slots), ('/metrics', metrics), ('counts tokens', tokens), ('refuses without the key', key), ('a chat', whole), ('a chat, streamed', streamed),
          ('chances of tokens (logprobs)', chances), ('min_p and penalties', choosing), ('a JSON schema', schema), ('a tool, and its answer', tool), ("OpenAI's Responses", responses), ("OpenAI's Responses, streamed", responses_streamed),
          ("OpenAI's Responses with a tool", responses_tool), ("Anthropic's messages", anthropic), ('a plain completion', completion), ('a picture', picture), ('explains a broken request', wrong)]

def main():
    p = argparse.ArgumentParser(usage=__doc__); p.add_argument('config'); p.add_argument('out'); p.add_argument('names', nargs='*'); p.add_argument('--no-card', action='store_true'); p.add_argument('--minutes', type=float, default=10); a = p.parse_args()
    with open(a.config, encoding='utf-8') as f: config = json.load(f)
    programs = {k: v for k, v in config['programs'].items() if not a.names or k in a.names}; options = config['options']; seen, bad = {}, 0
    watch = sides.Watch(config, a.minutes, not a.no_card and sides.smi('total') is not None)
    try:
        for name, program in programs.items():
            log = f'{a.out}.{name}.log'; open(log, 'w').close(); print(f'\n== {name}', flush=True); seen[name] = {}
            served = sides.Served(name, [program, *options], watch, False, log)
            try:
                with served as e:
                    print(f'  ready after {served.ready:.1f} s'); c = Client(e.url, config.get('api_key'), watch)
                    for what, check in CHECKS:
                        try: back, right = check(c, options); seen[name][what] = {'taken': True, 'right': right, 'fields': sorted(fields(back)), 'answer': back}
                        except sides.Stop: raise
                        except Exception as x:
                            why = f'{x.code} {x.read().decode(errors="replace")[:300]}' if isinstance(x, urllib.error.HTTPError) else f'{type(x).__name__}: {x}'
                            seen[name][what] = {'taken': False, 'right': False, 'fields': [], 'why': why}
                        got = seen[name][what]; print(f"  {'ok ' if got['right'] else '-- ' if got['right'] is None and got['taken'] else 'BAD'} {what}{': ' + got['why'] if not got['taken'] else ''}", flush=True)
                    if watch.peak: print(f'  most of the card in use, other programs too: {watch.peak} MiB'); seen[name]['peak'] = watch.peak
            except RuntimeError as x: bad += 1; print(f'  BAD {x}'); seen[name]['failed'] = str(x)
            with open(log, encoding='utf-8', errors='replace') as f: words = f.read()
            if 'blama:' in words: print('  it said: ' + '\n           '.join(x for x in words.splitlines() if x.startswith('blama:'))[:3000])
            sides.save(a.out, seen)
    except sides.Stop as x: bad += 1; print(f'\nSTOPPED: {x}')
    finally: watch.close()
    first, *others = seen
    for other in others:
        print(f'\n== fields that {first} sends and {other} does not')
        for what, _ in CHECKS:
            x, y = seen[first].get(what), seen[other].get(what)
            if x and y and x['taken'] and y['taken']:
                less = [f for f in x['fields'] if f not in y['fields']]
                if less: print(f"  {what}: {', '.join(less)}")
    bad += sum(isinstance(g, dict) and g['right'] is False for v in seen.values() for g in v.values()); print(f'\n{bad} not as hoped'); return bad > 0

if __name__ == '__main__': sys.exit(main())
