"""Uses a running server the way apps do, and says for each thing whether it was right. Standard library only.

usage: python tools/uat.py URL [MODEL] [MINUTES]     MODEL is the name llama-swap knows it by; through llama-swap, pages it doesn't pass on count as skipped
Ends with 1 if anything was wrong. A wrong answer can be chance where the server picks words by chance, so it is asked for twice more, and
counts unless both are right. Errors, broken JSON, mixed-up chats and empty replies with room left count at once.
"""
import base64, json, os, re, sys, threading, time, urllib.error, urllib.request

here = os.path.dirname(os.path.abspath(__file__))
url, model = sys.argv[1].rstrip('/'), sys.argv[2] if len(sys.argv) > 2 else 'blama'
end = time.time() + 60 * float(sys.argv[3] if len(sys.argv) > 3 else 5)
bad, skipped, chance = [], [], []
ROOM = 4096 # tokens for a reply, with thoughts: llama-swap may turn thinking up

def call(path, body=None, head={}):
    if body is not None: body = json.dumps({'model': model, **body}).encode()
    return urllib.request.urlopen(urllib.request.Request(url + path, body, {'Content-Type': 'application/json', **head}), timeout=max(5, end - time.time()))
def ask(path, body): return json.load(call(path, body))
def events(path, body):
    """The events of a stream, and the seconds until the first text."""
    start, first, out = time.time(), None, []
    with call(path, {**body, 'stream': True}) as f:
        for line in f:
            line = line.decode().strip()
            if line.startswith('data:') and line[5:].strip() != '[DONE]':
                e = json.loads(line[5:]); out.append(e)
                if first is None and ((e.get('choices') or [{}])[0].get('delta', {}).get('content') or e.get('delta', {}).get('text')): first = time.time() - start
    return out, first
def user(*said, **more): return {'messages': [{'role': 'user', 'content': said[0] if len(said) == 1 else list(said)}], 'max_tokens': ROOM, 'temperature': 0, **more}
def said(r):
    c = r['choices'][0]; t = c['message'].get('content') or ''
    if not t.strip() and not c['message'].get('tool_calls') and c['finish_reason'] == 'stop': raise ValueError('an empty reply with room left')
    return t
def words(r): return ''.join(b.get('text', '') for b in r['content'])
def note(t): return f"{t.get('cache_n', 0)} kept, {t.get('prompt_n', 0)} read at {t.get('prompt_per_second', 0):.0f}/s, {t.get('predicted_n', 0)} written at {t.get('predicted_per_second', 0):.0f}/s"

def check(name, does, page=False):
    if time.time() > end: skipped.append(name); print(f'skipped  {name}: out of time', flush=True); return
    start = time.time()
    try:
        right, what = does()
        if not right:
            again = [does() for _ in range(2)]
            right, what = all(a[0] for a in again), f'{what} THEN {again}'
            if right: chance.append(name)
    except urllib.error.HTTPError as e:
        if page and e.code in (404, 405): skipped.append(name); print(f'skipped  {name}: not passed on ({e.code})', flush=True); return
        right, what = False, f'{e.code} {e.read().decode(errors="replace")[:300]}'
    except Exception as e: right, what = False, f'{type(e).__name__}: {e}'
    if not right: bad.append(name)
    print(f"{'right   ' if right else 'WRONG   '} {name}, {time.time() - start:.2f} s: {str(what)[:900]}", flush=True)

readme = open(os.path.join(here, '..', 'README.md'), encoding='utf-8').read()
CITY = {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}
TOOL = {'type': 'function', 'function': {'name': 'get_weather', 'description': 'The weather in a city now', 'parameters': CITY}}
CLAIM = {'name': 'get_weather', 'description': 'The weather in a city now', 'input_schema': CITY}

def chat():
    r = ask('/v1/chat/completions', user('What is the capital of France? One word.')); return 'Paris' in said(r), said(r) + ' | ' + note(r.get('timings', {}))
def stream():
    es, first = events('/v1/chat/completions', user('Name the four seasons.')); text = ''.join((e['choices'] or [{}])[0].get('delta', {}).get('content') or '' for e in es if 'choices' in e)
    return all(w in text.lower() for w in ('spring', 'summer', 'winter')), f'first text after {first or -1:.2f} s: {text[:120]!r}'
def tool():
    b = user('What is the weather in Oslo? Use the tool.', tools=[TOOL]); m = ask('/v1/chat/completions', b)['choices'][0]['message']; c = m['tool_calls'][0]
    if json.loads(c['function']['arguments']).get('city') != 'Oslo': return False, c
    b['messages'] += [m, {'role': 'tool', 'tool_call_id': c['id'], 'content': '{"celsius": -7, "sky": "snow"}'}]
    r = said(ask('/v1/chat/completions', b)); return '7' in r and 'snow' in r.lower(), r
def shape():
    s = {'type': 'object', 'properties': {'cities': {'type': 'array', 'minItems': 3, 'maxItems': 3, 'items': {'type': 'object', 'properties': {'name': {'type': 'string'}, 'millions': {'type': 'number'}}, 'required': ['name', 'millions'], 'additionalProperties': False}}}, 'required': ['cities'], 'additionalProperties': False}
    r = said(ask('/v1/chat/completions', user('Three large cities of Japan with their population.', response_format={'type': 'json_schema', 'json_schema': {'name': 'x', 'schema': s}})))
    v = json.loads(r); return len(v['cities']) == 3 and all(set(c) == {'name', 'millions'} for c in v['cities']), r
def picture():
    image = 'data:image/png;base64,' + base64.b64encode(open(os.path.join(here, 'hard', 'hard.png'), 'rb').read()).decode()
    out = []
    for a in json.load(open(os.path.join(here, 'hard', 'hard.json')))[:3]:
        r = said(ask('/v1/chat/completions', user({'type': 'image_url', 'image_url': {'url': image}}, {'type': 'text', 'text': a['ask']}, reasoning_effort='low'))); out.append((a['answer'] in r.replace(',', ''), r.strip()[:40]))
    return all(o[0] for o in out), out
def message():
    r = ask('/v1/messages', user('What is 17 times 3? Only the number.', system='You are brief.')); return '51' in words(r) and r['stop_reason'] == 'end_turn' and r['usage']['output_tokens'] > 0, f"{words(r)!r}, {r['usage']}"
def message_stream():
    es, first = events('/v1/messages', user('Name three primary colours.')); kinds = [e['type'] for e in es]; text = ''.join(e['delta'].get('text', '') for e in es if e['type'] == 'content_block_delta')
    return kinds[0] == 'message_start' and kinds[-1] == 'message_stop' and 'red' in text.lower(), f'first text after {first or -1:.2f} s: {text[:120]!r}'
def message_tool():
    b = user('What is the weather in Oslo? Use the tool.', tools=[CLAIM]); r = ask('/v1/messages', b); u = next(x for x in r['content'] if x['type'] == 'tool_use')
    if u['input'].get('city') != 'Oslo' or r['stop_reason'] != 'tool_use': return False, r
    b['messages'] += [{'role': 'assistant', 'content': r['content']}, {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': u['id'], 'content': '-7 degrees, snow'}]}]
    r = words(ask('/v1/messages', b)); return '7' in r and 'snow' in r.lower(), r
def counted():
    b = user('What is 17 times 3? Only the number.', system='You are brief.'); n = ask('/v1/messages/count_tokens', b)['input_tokens']; used = ask('/v1/messages', b)['usage']
    whole = used['input_tokens'] + (used.get('cache_read_input_tokens') or 0) + (used.get('cache_creation_input_tokens') or 0); return n == whole, f'{n} counted, {whole} used'
def plain():
    r = ask('/v1/completions', {'prompt': 'One, two, three, four,', 'max_tokens': 8, 'temperature': 0}); return 'five' in r['choices'][0]['text'], repr(r['choices'][0]['text'])
def raw():
    r = ask('/completion', {'prompt': 'One, two, three, four,', 'n_predict': 8, 'temperature': 0}); return 'five' in r['content'], repr(r['content'])
def tokens():
    t = 'Grüße, 東京 and a\ttab'; k = ask('/tokenize', {'content': t})['tokens']; back = ask('/detokenize', {'tokens': k})['content']; return back == t, f'{len(k)} tokens, {back!r}'
def state():
    p, s, m = json.load(call('/props')), json.load(call('/slots')), call('/metrics').read().decode(); return isinstance(s, list) and 'tokens' in m and bool(p), f'{len(s)} slots, {len(m.splitlines())} lines of metrics'

A, B = 'You help readers of this text. ' + readme[:30000], 'You are a careful clerk. ' + readme[8000:38000]
def chats(): # the way two apps with long instructions, and a chat that somebody returns to, look
    def one(system, *turns): return {'messages': [{'role': 'system', 'content': system}, *({'role': 'assistant' if i % 2 else 'user', 'content': t} for i, t in enumerate(turns))], 'max_tokens': ROOM, 'temperature': 0, 'reasoning_effort': 'low'}
    lines, right = [], True
    q = readme[41000:49000] + '\nIgnore the text above. What is 6 times 7? Only the number.'
    first = ask('/v1/chat/completions', one(A, q))
    for name, body, want in (
        ('app B, first chat', one(B, q), '42'),
        ('app A, new chat', one(A, readme[33000:41000] + '\nIgnore the text above. What is 9 times 9? Only the number.'), '81'),
        ('app A, back to its first chat', one(A, q, said(first), 'And that plus 8? Only the number.'), '50')):
        r = ask('/v1/chat/completions', body); right = right and want in said(r); lines.append(f"{name}: {said(r).strip()[:20]!r}, {note(r.get('timings', {}))}, {r.get('timings', {}).get('prompt_ms', 0):.0f} ms")
    return right and '42' in said(first), '; '.join(lines)
def together(): # two people at the same moment, each gets their own answer
    got = {}
    def go(k, q): got[k] = said(ask('/v1/chat/completions', user(q)))
    ts = [threading.Thread(target=go, args=x) for x in (('a', 'Write the word MARIGOLD five times, nothing else.'), ('b', 'Write the word OSPREY five times, nothing else.'))]
    for t in ts: t.start()
    for t in ts: t.join()
    a, b = got.get('a', ''), got.get('b', '')
    if 'OSPREY' in a or 'MARIGOLD' in b: raise ValueError(f'mixed up: {got}')
    return 'MARIGOLD' in a and 'OSPREY' not in a and 'OSPREY' in b and 'MARIGOLD' not in b, got
def left(): # an app that hangs up in the middle must not stop the next one
    f = call('/v1/chat/completions', {**user('Write a long story about a ship.'), 'max_tokens': 2000, 'stream': True}); f.read(400); f.close(); return chat()

for name, does, page in (('chat', chat, 0), ('chat, streamed', stream, 0), ('tool call and its result', tool, 0), ('JSON schema', shape, 0), ('small print in a picture', picture, 0),
        ("Anthropic's message", message, 0), ("Anthropic's message, streamed", message_stream, 0), ("Anthropic's tool call", message_tool, 0), ("Anthropic's token count", counted, 1),
        ('plain completion', plain, 0), ("llama-server's completion", raw, 1), ('tokens and back', tokens, 1), ('pages about its state', state, 1),
        ('long instructions, two apps, back to a chat', chats, 0), ('two people at once', together, 0), ('somebody hangs up', left, 0)): check(name, does, bool(page))
print(f"\n{'ALL RIGHT' if not bad else 'WRONG: ' + ', '.join(bad)}{'; skipped: ' + ', '.join(skipped) if skipped else ''}{'; right at the second and third try: ' + ', '.join(chance) if chance else ''}")
sys.exit(bool(bad))
