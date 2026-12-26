"""Tests chat and tool calls through the server, with tiny models that each recite one fixed reply.

usage: python tools/calls.py BLAMA [--template muse-glimmer-1.5.jinja]

With --template (llama.cpp has the file in models/templates), blama's prompts are also compared with
what that chat template makes. Needs: pip install gguf numpy jinja2
"""
import json, os, re, socket, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request
import numpy as np
from gguf import GGUFWriter

START, MESSAGE, EOM, EOT = '<|start|>', '<|message|>', '<|eom|>', '<|eot|>'
BYTES = {b: chr(b) for b in [*range(33, 127), *range(161, 173), *range(174, 256)]}
for b in range(256): BYTES.setdefault(b, chr(256 + len([k for k, v in BYTES.items() if ord(v) >= 256])))

def recite(path, reply, second={}):
    """Writes a model whose every token leads to the next one of `reply`. Where `second` has the
    token's place, that token is its next best choice."""
    special = [START, MESSAGE, EOM, EOT]
    names = [BYTES[b] for b in range(256)] + special
    kinds = [1] * 256 + [3] * 4
    first = len(names)
    for t in reply: names.append(t if t in special else ''.join(BYTES[b] for b in t.encode())); kinds.append(3 if t in special else 1)
    V = len(names); W = V + V % 2
    w = GGUFWriter(path, 'muse-glimmer')
    w.add_block_count(1); w.add_embedding_length(W); w.add_feed_forward_length(8); w.add_head_count(2); w.add_head_count_kv(1); w.add_key_length(4)
    w.add_layer_norm_rms_eps(1e-5); w.add_context_length(8192); w.add_rope_freq_base(10000.0); w.add_sliding_window(16)
    w.add_float32('muse-glimmer.logit_scale', 1.0); w.add_float32('muse-glimmer.final_logit_softcapping', 100.0)
    w.add_tokenizer_model('gpt2'); w.add_tokenizer_pre('gpt-4o'); w.add_token_list(names); w.add_token_types(kinds); w.add_token_merges(['a b'])
    w.add_chat_template('reasoning_effort_map')
    leads = np.zeros((V, W), np.float32)
    chain = [ord('t'), *range(first, V)] # the prompt ends in "assistant"
    for a, b in zip(chain, chain[1:]): leads[b, a] = 1
    for place, other in second.items(): leads[first + other, chain[place]] = 0.5
    w.add_tensor('token_embd.weight', np.eye(V, W, dtype=np.float32)); w.add_tensor('output.weight', leads); w.add_tensor('output_norm.weight', np.ones(W, np.float32))
    for name, rows, cols in (('attn_q', 8, W), ('attn_k', 4, W), ('attn_v', 4, W), ('attn_output', W, 8), ('attn_gate', 8, W), ('ffn_up', 8, W), ('ffn_gate', 8, W), ('ffn_down', W, 8)):
        w.add_tensor(f'blk.0.{name}.weight', np.zeros((rows, cols), np.float32))
    for name, k in (('attn_norm', W), ('ffn_norm', W), ('post_attention_norm', W), ('post_ffw_norm', W), ('attn_q_norm', 4), ('attn_k_norm', 4)):
        w.add_tensor(f'blk.0.{name}.weight', np.ones(k, np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

class Server:
    def __init__(self, blama, model):
        with socket.socket() as s: s.bind(('127.0.0.1', 0)); self.port = s.getsockname()[1]
        self.run = subprocess.Popen([blama, model, '--serve', str(self.port)], stderr=subprocess.DEVNULL)
        for _ in range(200):
            try: urllib.request.urlopen(f'http://127.0.0.1:{self.port}/health', timeout=5); return
            except OSError: time.sleep(0.05)
        raise SystemExit('the server never became ready')
    def __enter__(self): return self
    def __exit__(self, *_): self.run.kill(); self.run.wait()
    def post(self, path, body):
        r = urllib.request.Request(f'http://127.0.0.1:{self.port}{path}', json.dumps(body).encode(), {'Content-Type': 'application/json'})
        try: return 200, urllib.request.urlopen(r, timeout=60).read().decode()
        except urllib.error.HTTPError as e: return e.code, e.read().decode()
    def chat(self, **body):
        """The reply, after checking that streaming gives the same one."""
        body = {'messages': [{'role': 'user', 'content': 'hi'}], **body}
        code, text = self.post('/v1/chat/completions', body)
        assert code == 200, text
        choice = json.loads(text)['choices'][0]
        code, text = self.post('/v1/chat/completions', {**body, 'stream': True})
        assert code == 200 and text.endswith('data: [DONE]\n\n'), text
        said, thought, calls, why = '', '', [], None
        for line in text.split('\n\n')[:-2]:
            c = json.loads(line.removeprefix('data: '))['choices'][0]
            said += c['delta'].get('content') or ''; thought += c['delta'].get('reasoning_content') or ''; why = c['finish_reason'] or why
            for call in c['delta'].get('tool_calls', []): assert call.pop('index') == len(calls); calls.append(call)
        whole = choice['message']
        shape = lambda calls: [(c['type'], c['function']['name'], json.loads(c['function']['arguments'])) for c in calls]
        assert (said, thought, shape(calls), why) == (whole['content'] or '', whole['reasoning_content'], shape(whole.get('tool_calls', [])), choice['finish_reason']), (text, choice)
        ids = [c['id'] for c in calls + whole.get('tool_calls', [])]
        assert len(set(ids)) == len(ids) and all(ids)
        return said, thought, [c[1:] for c in shape(calls)], why

def tool(name, **properties): return {'type': 'function', 'function': {'name': name, 'description': f'Does "{name}" & more <b>', 'parameters': {'type': 'object', 'properties': properties, 'required': []}}}
def call(name, *arguments):
    return ['<atem:function', '_calls>\n<atem:invoke name="', name, '">\n', *(t for k, v in arguments for t in (f'<atem:parameter name="{k}">', v, '</atem:', 'parameter>\n')), '</atem:invoke>\n', '</atem:function_calls>']
def message(to, *text, first=False): return [*([] if first else [START, 'assistant']), ' to', '=', *([to] if len(to) < 5 else [to[:4], to[4:]]), MESSAGE, *text]

WEATHER = tool('get_weather', city={'type': 'string'}, days={'type': 'integer'}, parts={'type': 'array', 'items': {'type': 'string'}}, unit={'$ref': '#/$defs/u'}, near={'anyOf': [{'type': 'number'}, {'type': 'null'}]})
WEATHER['function']['parameters']['$defs'] = {'u': {'enum': ['c', 'f']}}
TIME = tool('get_time')

def main(blama, template):
    with tempfile.TemporaryDirectory() as folder:
        model = os.path.join(folder, 'recite.gguf')

        args = [('city', '12'), ('days', '3'), ('parts', '["wind", "é \\" }"]'), ('unit', 'c'), ('near', 'null')]
        want = [('get_weather', {'city': '12', 'days': 3, 'parts': ['wind', 'é " }'], 'unit': 'c', 'near': None}), ('get_time', {})]
        recite(model, [*message('self', 'I need', ' both.', first=True), EOM, *message('commentary', 'Let me', ' look.'), EOM,
                       *message('get_weather', *call('get_weather', *args)), EOM, *message('get_time', *call('get_time')), EOT])
        with Server(blama, model) as s:
            assert s.chat(tools=[WEATHER, TIME]) == ('Let me look.', 'I need both.', want, 'tool_calls')
            assert s.chat(tools=[WEATHER, TIME], parallel_tool_calls=False) == ('Let me look.', 'I need both.', want[:1], 'tool_calls')
            said, _, calls, why = s.chat(tools=[WEATHER, TIME], max_tokens=30)
            assert calls == [] and why == 'length' and said == 'Let me look.'
            for bad in ({'tool_choice': 'required'}, {'tools': [TIME], 'tool_choice': {'type': 'function', 'function': {'name': 'x'}}}, {'reasoning_effort': 'huge'}, {'messages': []},
                        {'messages': [{'role': 'tool', 'content': 'x'}]}, {'messages': [{'role': 'assistant', 'tool_calls': [{'id': 'a', 'type': 'function', 'function': {'name': 'f', 'arguments': '{'}}]}]}):
                code, text = s.post('/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'hi'}], **bad})
                assert code == 400 and 'invalid_request' in text, (bad, code, text)
            if template: prompts(s, template)
            print('calls: thinking, commentary and two calls, whole and streamed')

        broken = ['<atem:function_calls>', ' oh no']
        recite(model, [*message('get_time', *broken, first=True), EOT])
        with Server(blama, model) as s: assert s.chat(tools=[TIME]) == (''.join(broken), '', [], 'stop')
        print('calls: an unreadable call comes back as text')

        recite(model, [*message('user', 'one', ' two', ' three', first=True), EOT])
        with Server(blama, model) as s:
            for stop, said, why in ((' three', 'one two', 'stop'), (['x', 'o t'], 'one tw', 'stop'), (['two!', 'threes'], 'one two three', 'stop'), (None, 'one two three', 'stop')):
                assert s.chat(stop=stop) == (said, '', [], why), stop
            # What llama-server's clients send for "no limit", "any seed" and "every token".
            assert s.chat(max_tokens=-1, seed=-1, top_k=0, temperature=0, reasoning_effort='none')[0] == 'one two three'
            code, text = s.post('/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'hi'}], 'stop': [1]})
            assert code == 400 and json.loads(text)['error']['message'], text
        print('calls: stop texts end a reply')

        # Its likeliest words are no JSON, but the second likeliest are, and the form asks for nothing after the last bracket.
        kind = {'type': 'object', 'properties': {'ok': {'type': 'boolean'}, 'n': {'type': 'integer', 'maximum': 9}}, 'required': ['ok', 'n']}
        thinks = [*message('self', 'Hm', ' {', first=True), EOM]
        recite(model, [*thinks, *message('user', '{"ok":', ' maybe', ', "n":', ' 7', '}', ' Bye.'), EOT, 'true'], {len(thinks) + 7: len(thinks) + 13})
        with Server(blama, model) as s:
            assert s.chat() == ('{"ok": maybe, "n": 7} Bye.', 'Hm {', [], 'stop')
            for form in ({'response_format': {'type': 'json_schema', 'json_schema': {'name': 'x', 'strict': True, 'schema': kind}}}, {'response_format': {'type': 'json_object', 'schema': kind}}, {'json_schema': kind}):
                said, thought, calls, why = s.chat(**form)
                v = json.loads(said)
                assert thought == 'Hm {' and why == 'stop' and type(v['ok']) is bool and type(v['n']) is int and v['n'] <= 9, (form, said)
            assert s.chat(grammar='root ::= "no" | "nor"', max_tokens=40)[0] in ('no', 'nor')
            # It never ends a text that may go on, so only the start can be checked.
            assert s.chat(response_format={'type': 'json_object'}, max_tokens=40)[0].startswith('{')
            for bad, why in (({'response_format': {'type': 'xml'}}, 'xml'), ({'grammar': 'root ::= "a'}, 'grammar'), ({'json_schema': {'$ref': '#/nowhere'}}, 'nowhere'), ({'json_schema': kind, 'tools': [TIME]}, 'tools')):
                code, text = s.post('/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'hi'}], **bad})
                assert code == 400 and why in json.loads(text)['error']['message'], (bad, code, text)
        print('calls: replies keep to a JSON schema or a grammar')

        # A streamed reply that waits behind another one with a long prompt.
        with Server(blama, model) as s:
            ask = lambda text: s.post('/v1/chat/completions', {'messages': [{'role': 'user', 'content': text}], 'stream': True})[1]
            before = threading.Thread(target=ask, args=('long ' * 12000,))
            before.start()
            time.sleep(0.1)
            start = time.time()
            events = [json.loads(line.removeprefix('data: ')) for line in ask('hi').split('\n\n')[:-2]]
            waited = (time.time() - start) * 1000
            before.join()
            read = events[-1]['timings']['prompt_ms']
            assert waited > 300, f'the first reply took only {waited:.0f} ms, too short to prove anything'
            assert read < waited / 4, f'{read:.0f} ms of reading reported, of {waited:.0f} that were mostly waiting'
        print('calls: waiting for another reply does not count as reading')

        # It would rather write to a tool that doesn't exist: place 2 is after " to=".
        reply = [' to', '=', 'get_mail', MESSAGE, 'x', EOT, 'user', MESSAGE, 'Hello!', EOT, 'get_', 'time', MESSAGE, *call('get_time'), EOT]
        recite(model, reply, {2: 6})
        with Server(blama, model) as s:
            assert s.chat() == ('Hello!', '', [], 'stop')
            assert s.chat(tools=[TIME]) == ('Hello!', '', [], 'stop')
        recite(model, reply, {2: 10})
        with Server(blama, model) as s: assert s.chat(tools=[WEATHER, TIME], tool_choice='required') == ('', '', [('get_time', {})], 'tool_calls')
        reply[2] = 'user'
        recite(model, reply, {2: 10})
        with Server(blama, model) as s:
            assert s.chat(tools=[TIME])[0] == 'x'
            assert s.chat(tools=[TIME], tool_choice='none')[0] == 'x'
            assert s.chat(tools=[WEATHER, TIME], tool_choice={'type': 'function', 'function': {'name': 'get_time'}})[2] == [('get_time', {})]
        print('calls: only offered tools, and required ones, are called')

def prompts(s, template):
    import datetime, jinja2
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    env.filters['tojson'] = lambda v: json.dumps(v, ensure_ascii=False)
    text = re.sub(r'\{%- (end)?generation %\}', '', open(template, encoding='utf-8').read())
    layout = env.from_string(text)
    user = {'role': 'user', 'content': 'What <|eot|> now?\nA & "B" é <image>'}
    asked = {'role': 'assistant', 'content': 'Looking.', 'reasoning_content': 'Hm <|x', 'tool_calls': [
        {'id': 'a1', 'type': 'function', 'function': {'name': 'get_weather', 'arguments': {'city': 'Zoë <b>', 'days': 3, 'x&"y': 1.50, 'ok': True, 'no': None, 'parts': ['a', {'b': [1, 2]}], 'o': {}}}},
        {'id': 'a2', 'type': 'function', 'function': {'name': 'get_time', 'arguments': {}}}]}
    results = [{'role': 'tool', 'tool_call_id': 'a1', 'content': '{"t": 3}'}, {'role': 'tool', 'tool_call_id': 'a2', 'content': 'noon'}]
    bare = {'type': 'function', 'function': {'name': 'bare'}}
    closed = {'type': 'function', 'function': {'name': 'closed', 'description': 'é\t"x"', 'parameters': {'type': 'object', 'additionalProperties': True, 'properties': {}}}}
    cases = [
        ({}, [user]),
        ({'tools': [WEATHER, TIME, bare, closed]}, [{'role': 'system', 'content': 'Be brief. Reasoning effort matters.'}, user]),
        ({'tools': [WEATHER], 'reasoning_effort': 'high'}, [{'role': 'developer', 'content': 'Reasoning effort: 5'}, user, asked, *results]),
        ({'reasoning_effort': 'xhigh'}, [user, {'role': 'assistant', 'content': 'One.'}, {'role': 'assistant', 'content': 'Two.', 'reasoning_content': 'more'}, {'role': 'system', 'content': 'Late.'}, user]),
        ({'tools': [TIME], 'reasoning_effort': 'medium'}, [user, {**asked, 'content': None}, asked, *results, {'role': 'assistant', 'content': ''}, user]),
    ]
    for extra, messages in cases:
        today = datetime.date.today().isoformat()
        want = layout.render(messages=messages, add_generation_prompt=True, bos_token='', current_date=today, **{'reasoning_effort': 'low', **extra})
        sent = json.loads(json.dumps(messages))
        for m in sent:
            for c in m.get('tool_calls', []): c['function']['arguments'] = json.dumps(c['function']['arguments'])
        code, text = s.post('/apply-template', {'messages': sent, **extra})
        assert code == 200, text
        got = json.loads(text)['prompt']
        if got != want:
            at = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
            raise SystemExit(f'prompts differ at {at}:\n  blama    {got[at-60:at+80]!r}\n  template {want[at-60:at+80]!r}')
    print(f'prompts: {len(cases)} conversations laid out exactly as the template does')

if __name__ == '__main__':
    if len(sys.argv) not in (2, 4): sys.exit(__doc__)
    main(sys.argv[1], sys.argv[3] if len(sys.argv) == 4 else None)
