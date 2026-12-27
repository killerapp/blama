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

def recite(path, reply, second={}, **sampling):
    """Writes a model whose every token leads to the next one of `reply`. Where `second` has the
    token's place, that token is its next best choice. `sampling` is what the file says about choosing tokens."""
    special = [START, MESSAGE, EOM, EOT]
    names = [BYTES[b] for b in range(256)] + special
    kinds = [1] * 256 + [3] * 4
    first = len(names)
    for t in reply: names.append(t if t in special else ''.join(BYTES[b] for b in t.encode())); kinds.append(3 if t in special else 1)
    V = len(names); W = V + V % 2
    w = GGUFWriter(path, 'muse-glimmer')
    w.add_block_count(1); w.add_embedding_length(W); w.add_feed_forward_length(8); w.add_head_count(2); w.add_head_count_kv(1); w.add_key_length(4); w.add_value_length(4)
    w.add_layer_norm_rms_eps(1e-5); w.add_context_length(8192); w.add_rope_freq_base(10000.0); w.add_sliding_window(16)
    w.add_float32('muse-glimmer.logit_scale', 1.0); w.add_float32('muse-glimmer.final_logit_softcapping', 100.0)
    w.add_tokenizer_model('gpt2'); w.add_tokenizer_pre('gpt-4o'); w.add_token_list(names); w.add_token_types(kinds); w.add_token_merges(['a b'])
    for name, n in sampling.items(): getattr(w, f'add_sampling_{name}')(n)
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
    def __init__(self, blama, model, *options, cold=True):
        """With `cold`, requests that set no temperature get the likeliest tokens."""
        with socket.socket() as s: s.bind(('127.0.0.1', 0)); self.port = s.getsockname()[1]
        self.run = subprocess.Popen([blama, model, '--serve', str(self.port), *(['--temp', '0'] if cold else []), *options], stderr=subprocess.DEVNULL)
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
    def ask(self, path, body):
        code, text = self.post(path, body)
        assert code == 200, text
        return json.loads(text)
    def read(self, path): return urllib.request.urlopen(f'http://127.0.0.1:{self.port}{path}', timeout=60).read().decode()
    def text(self, path, **body):
        """A plain completion and why it ended, after checking that streaming gives the same."""
        choice = self.ask(path, body)['choices'][0]
        code, text = self.post(path, {**body, 'stream': True})
        assert code == 200 and text.endswith('data: [DONE]\n\n'), text
        parts = [json.loads(line.removeprefix('data: ')) for line in text.split('\n\n')[:-2]]
        assert ''.join(p['choices'][0]['text'] for p in parts) == choice['text'] and parts[-1]['choices'][0]['finish_reason'] == choice['finish_reason'] and 'usage' in parts[-1], (text, choice)
        return choice['text'], choice['finish_reason']
    def letter(self, **body):
        """The blocks of an answer to Anthropic's messages and why it ended, after checking that streaming gives the same."""
        body = {'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 500, **body}
        whole = self.ask('/v1/messages', body)
        code, text = self.post('/v1/messages?beta=true', {**body, 'stream': True})
        assert code == 200, text
        blocks, open_, names = [], False, []
        for part in text.split('\n\n')[:-1]:
            name, data = part.split('\n')
            e = json.loads(data.removeprefix('data: '))
            assert name == f'event: {e["type"]}'
            names.append(e['type'])
            if e['type'] == 'content_block_start': assert not open_ and e['index'] == len(blocks); blocks.append(e['content_block']); open_, said = True, ''
            if e['type'] == 'content_block_delta':
                assert open_ and e['index'] == len(blocks) - 1
                for k, v in e['delta'].items():
                    if k == 'partial_json': said += v
                    elif k != 'type': blocks[-1][k] += v
            if e['type'] == 'content_block_stop':
                assert open_ and e['index'] == len(blocks) - 1
                if blocks[-1]['type'] == 'tool_use': blocks[-1]['input'] = json.loads(said)
                open_ = False
            if e['type'] == 'message_delta': end = e
        assert names[0] == 'message_start' and names[-2:] == ['message_delta', 'message_stop'] and not open_, names
        bare = lambda bs: [{k: v for k, v in b.items() if k != 'id'} for b in bs]
        assert bare(blocks) == bare(whole['content']) and (end['delta']['stop_reason'], end['delta']['stop_sequence']) == (whole['stop_reason'], whole['stop_sequence']), (text, whole)
        assert end['usage']['output_tokens'] == whole['usage']['output_tokens']
        return blocks, (whole['stop_reason'], whole['stop_sequence'])
    def response(self, **body):
        """The items of an answer to OpenAI's Responses, without their ids, and the whole answer, after checking that streaming gives the same."""
        body = {'input': 'hi', **body}
        whole = self.ask('/v1/responses', body)
        code, text = self.post('/responses', {**body, 'stream': True})
        assert code == 200, text
        items, parts, events = [], {}, []
        for n, part in enumerate(text.split('\n\n')[:-1]):
            name, data = part.split('\n')
            e = json.loads(data.removeprefix('data: '))
            kind = e['type'].removeprefix('response.')
            assert name == f'event: {e["type"]}' and e['sequence_number'] == n, part
            events.append(kind)
            if kind == 'output_item.added': assert e['output_index'] == len(items) and e['item']['status'] == 'in_progress'; now, said = e['item'], ''
            elif kind.endswith('.delta'): assert e['item_id'] == now['id'] and e['output_index'] == len(items); said += e['delta']
            elif kind in ('output_text.done', 'reasoning_text.done'): assert e['text'] == said
            elif kind == 'function_call_arguments.done': assert e['arguments'] == said
            elif kind == 'output_item.done':
                i = e['item']
                assert i['id'] == now['id'] and i['type'] == now['type'] and said == (i['arguments'] if i['type'] == 'function_call' else i['content'][0]['text'])
                items.append(i)
        last = e['response']
        assert events[:2] == ['created', 'in_progress'] and events[-1] == last['status'] == whole['status'] and last['output'] == items, (events, last)
        bare = lambda items: [{k: v for k, v in i.items() if k not in ('id', 'call_id')} for i in items]
        assert bare(items) == bare(whole['output']) and last['usage']['output_tokens'] == whole['usage']['output_tokens'], (items, whole)
        ids = [i[k] for i in items + whole['output'] for k in ('id', 'call_id') if k in i]
        assert len(set(ids)) == len(ids)
        return bare(items), whole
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

        others(blama, model)
        responses(blama, model)
        settings(blama, model)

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

def others(blama, model):
    """What isn't OpenAI's chat: Anthropic's messages, plain completions, tokens, and the pages about the server."""
    recite(model, [*message('self', 'I need', ' both.', first=True), EOM, *message('commentary', 'Let me', ' look.'), EOM,
                   *message('get_weather', *call('get_weather', ('city', '12'), ('days', '3'))), EOM, *message('get_time', *call('get_time')), EOT])
    offered = [{'name': t['function']['name'], 'description': 'x', 'input_schema': t['function']['parameters']} for t in (WEATHER, TIME)]
    with Server(blama, model) as s:
        blocks, end = s.letter(tools=offered)
        ids = [b.pop('id') for b in blocks if b['type'] == 'tool_use']
        assert len(set(ids)) == 2 and all(ids), ids
        assert blocks == [{'type': 'thinking', 'thinking': 'I need both.', 'signature': ''}, {'type': 'text', 'text': 'Let me look.'},
                          {'type': 'tool_use', 'name': 'get_weather', 'input': {'city': '12', 'days': 3}}, {'type': 'tool_use', 'name': 'get_time', 'input': {}}], blocks
        assert end == ('tool_use', None)
        blocks, _ = s.letter(tools=offered, tool_choice={'type': 'auto', 'disable_parallel_tool_use': True})
        assert [b['type'] for b in blocks] == ['thinking', 'text', 'tool_use']
        assert s.letter(tools=offered, max_tokens=30)[1] == ('max_tokens', None)
        assert s.letter(tools=offered, stop_sequences=['me l'])[1] == ('stop_sequence', 'me l')

        # The same conversation in both forms is laid out the same, so it has as many tokens.
        picked = [{'type': 'tool_use', 'id': 'a1', 'name': 'get_weather', 'input': {'city': 'X'}}, {'type': 'tool_use', 'id': 'a2', 'name': 'get_time', 'input': {}}]
        letter = {'system': [{'type': 'text', 'text': 'Be '}, {'type': 'text', 'text': 'brief.'}], 'tools': offered, 'messages': [{'role': 'user', 'content': 'Now?'},
            {'role': 'assistant', 'content': [{'type': 'thinking', 'thinking': 'Hm', 'signature': 'x'}, {'type': 'text', 'text': 'Looking.'}, *picked]},
            {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'a1', 'content': [{'type': 'text', 'text': 'rain'}]}, {'type': 'tool_result', 'tool_use_id': 'a2', 'content': 'noon'}, {'type': 'text', 'text': 'Go on.'}]}]}
        chat = {'tools': [{'type': 'function', 'function': {'name': o['name'], 'description': 'x', 'parameters': o['input_schema']}} for o in offered], 'messages': [{'role': 'system', 'content': 'Be brief.'}, {'role': 'user', 'content': 'Now?'},
            {'role': 'assistant', 'content': 'Looking.', 'reasoning_content': 'Hm', 'tool_calls': [{'id': c['id'], 'type': 'function', 'function': {'name': c['name'], 'arguments': json.dumps(c['input'])}} for c in picked]},
            {'role': 'tool', 'tool_call_id': 'a1', 'content': 'rain'}, {'role': 'tool', 'tool_call_id': 'a2', 'content': 'noon'}, {'role': 'user', 'content': 'Go on.'}]}
        laid = s.ask('/apply-template', chat)['prompt']
        n = len(s.ask('/tokenize', {'content': laid})['tokens'])
        assert s.ask('/v1/messages/count_tokens?beta=true', letter) == {'input_tokens': n}
        assert s.ask('/v1/chat/completions/input_tokens', chat) == {'object': 'response.input_tokens', 'input_tokens': n}
        first, again = (s.ask('/v1/messages', {**letter, 'max_tokens': 2})['usage'] for _ in range(2))
        assert first['input_tokens'] + first['cache_read_input_tokens'] == n and again['input_tokens'] == 1 and again['cache_read_input_tokens'] == n - 1, (first, again)
        # Claude Code's number at the start of its instructions changes, and the rest is still remembered.
        for cch in ('0a1b2', 'ffff0'): used = s.ask('/v1/messages', {'system': f'x-anthropic-billing-header: cc_version=2; cch={cch}; Be brief.', 'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 1})['usage']
        assert used['input_tokens'] == 1, used
        for bad, why in (({'messages': []}, 'message'), ({'tools': [{'type': 'web_search_20250305', 'name': 'web_search'}]}, 'web_search'), ({'messages': [{'role': 'user', 'content': [{'type': 'audio'}]}]}, 'text'), ({'tool_choice': {'type': 'any'}}, 'tool_choice')):
            code, text = s.post('/v1/messages', {'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 5, **bad})
            v = json.loads(text)
            assert code == 400 and v['type'] == 'error' and v['error']['type'] == 'invalid_request_error' and why in v['error']['message'], (bad, code, text)
    print('calls: messages as Anthropic has them, whole and streamed, with thinking, tools and counts')

    recite(model, ['one', ' two', '\nthr', 'ee', EOT, 'x'])
    with Server(blama, model) as s:
        text = lambda **more: s.text('/v1/completions', prompt='At', **more)
        assert text() == ('one two\nthree', 'stop') and text(stop='\nth') == ('one two', 'stop') and text(max_tokens=2) == ('one two', 'length')
        assert s.text('/v1/completions', prompt=['At']) == s.text('/v1/completions', prompt=[ord('A'), ord('t')]) == s.text('/v1/completions', prompt=[ord('A'), 't']) == ('one two\nthree', 'stop')
        assert text(grammar='root ::= "yes"', max_tokens=9)[0] == 'yes'
        for bad, why in (({'prompt': None}, 'prompt'), ({'prompt': ['a', 'b']}, 'one prompt'), ({'prompt': [999999]}, '999999'), ({'echo': True}, 'echo'), ({'n': 2}, 'n and best_of'), ({'logprobs': 'many'}, 'logprobs'), ({'post_sampling_probs': True}, 'post_sampling_probs'), ({'repeat_penalty': 0}, 'repeat_penalty'), ({'prompt': ''}, 'empty')):
            code, answer = s.post('/v1/completions', {'prompt': 'At', **bad})
            assert code == 400 and why in json.loads(answer)['error']['message'], (bad, code, answer)
        whole = s.ask('/completion', {'prompt': 'At', 'return_tokens': True})
        first = 260
        assert (whole['content'], whole['stop_type'], whole['stopping_word'], whole['tokens'], whole['has_new_line'], whole['prompt'], whole['tokens_evaluated']) == ('one two\nthree', 'eos', '', [first, first + 1, first + 2, first + 3], True, 'At', 2), whole
        assert s.ask('/completion', {'prompt': 'At', 'stop': [' two']})['stopping_word'] == ' two' and s.ask('/completion', {'prompt': 'At', 'n_predict': 1, 'max_tokens': 3})['stop_type'] == 'limit'
        events = [json.loads(line.removeprefix('data: ')) for line in s.post('/completion', {'prompt': 'At', 'stream': True})[1].split('\n\n')[:-1]]
        assert ''.join(e['content'] for e in events) == whole['content'] and [t for e in events for t in e['tokens']] == whole['tokens'] and [e['stop'] for e in events] == [False] * (len(events) - 1) + [True], events

        mixed = f'é{EOT}one'
        ids = s.ask('/tokenize', {'content': mixed})['tokens']
        assert ids[2] == 259 and s.ask('/detokenize', {'tokens': ids}) == {'content': mixed}
        assert len(s.ask('/tokenize', {'content': mixed, 'parse_special': False})['tokens']) == len(mixed.encode()) and s.ask('/tokenize', {})['tokens'] == []
        pieces = s.ask('/tokenize', {'content': mixed, 'with_pieces': True})['tokens']
        assert [p['piece'] for p in pieces[:3]] == [[0xc3], [0xa9], EOT] and [p['id'] for p in pieces] == ids
        assert s.post('/detokenize', {'tokens': [999999]})[0] == 400

        for path in ('/v1/health', '/v1/models', '/models'): s.read(path)
        props, slots = (json.loads(s.read(p)) for p in ('/props', '/slots'))
        assert props['model_path'] == model and props['chat_template'] == 'reasoning_effort_map' and props['total_slots'] == len(slots) == 1 and props['eos_token'] in (EOT, EOM) and props['default_generation_settings']['n_ctx'] == 8192, props
        assert slots[0]['is_processing'] is False
        numbers = lambda: {l.split()[0].removeprefix('llamacpp:'): float(l.split()[1]) for l in s.read('/metrics').splitlines() if l[0] != '#'}
        before = numbers()
        done = s.ask('/completion', {'prompt': 'And at'})
        after = numbers()
        grew = lambda name: after[name] - before[name]
        assert grew('tokens_predicted_total') == done['tokens_predicted'] and grew('prompt_tokens_total') + grew('prompt_tokens_cached_total') == 6 and after['requests_processing'] == 0 and grew('prompt_seconds_total') > 0, (before, after)
        # The pages answer while a reply is being written, and count it.
        waiting = threading.Thread(target=s.ask, args=('/completion', {'prompt': 'long ' * 8000, 'n_predict': 1}))
        waiting.start(); time.sleep(0.15)
        busy, now = json.loads(s.read('/slots'))[0], numbers()
        waiting.join()
        assert busy['is_processing'] and 0 < busy['n_prompt_tokens_processed'] < busy['n_prompt_tokens'] == 40000 and now['requests_processing'] == 1 and now['prompt_tokens_total'] > after['prompt_tokens_total'], (busy, now)
    print('calls: plain completions, tokens, and the pages about the server')

def responses(blama, model):
    """OpenAI's Responses."""
    recite(model, [*message('self', 'I need', ' both.', first=True), EOM, *message('commentary', 'Let me', ' look.'), EOM,
                   *message('get_weather', *call('get_weather', ('city', '12'), ('days', '3'))), EOM, *message('get_time', *call('get_time')), EOT])
    offered = [{'type': 'function', **t['function'], 'strict': False} for t in (WEATHER, TIME)]
    words = lambda t, status='completed': {'type': 'message', 'role': 'assistant', 'status': status, 'content': [{'type': 'output_text', 'annotations': [], 'logprobs': [], 'text': t}]}
    with Server(blama, model) as s:
        # A tool that OpenAI runs is left out.
        items, whole = s.response(tools=[*offered, {'type': 'web_search'}])
        assert [i.pop('arguments') and i['name'] if i['type'] == 'function_call' else i for i in items] == [
            {'type': 'reasoning', 'summary': [], 'content': [{'type': 'reasoning_text', 'text': 'I need both.'}], 'encrypted_content': '', 'status': 'completed'}, words('Let me look.'), 'get_weather', 'get_time'], items
        assert json.loads(whole['output'][2]['arguments']) == {'city': '12', 'days': 3} and whole['usage']['output_tokens_details']['reasoning_tokens'] == 2, whole
        items, whole = s.response(tools=offered, max_output_tokens=whole['usage']['output_tokens'] - 1)
        assert whole['incomplete_details'] == {'reason': 'max_output_tokens'}, whole
        items, whole = s.response(max_output_tokens=9)
        assert items[-1]['status'] == whole['status'] == 'incomplete', items

        # The same conversation as in a chat is laid out the same.
        called = [('a1', 'get_weather', '{"city":"X"}'), ('a2', 'get_time', '{}')]
        asked = {'instructions': 'Be brief.', 'tools': offered, 'input': [{'role': 'user', 'content': [{'type': 'input_text', 'text': 'Now?'}]}, {'type': 'reasoning', 'summary': [], 'content': [{'type': 'reasoning_text', 'text': 'Hm'}]},
            {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'Looking.'}]}, *({'type': 'function_call', 'call_id': i, 'name': n, 'arguments': a} for i, n, a in called),
            {'type': 'function_call_output', 'call_id': 'a1', 'output': 'rain'}, {'type': 'function_call_output', 'call_id': 'a2', 'output': [{'type': 'input_text', 'text': 'noon'}]}, {'type': 'message', 'role': 'user', 'content': 'Go on.'}]}
        chat = {'tools': [WEATHER, TIME], 'messages': [{'role': 'system', 'content': 'Be brief.'}, {'role': 'user', 'content': 'Now?'},
            {'role': 'assistant', 'content': 'Looking.', 'reasoning_content': 'Hm', 'tool_calls': [{'id': i, 'type': 'function', 'function': {'name': n, 'arguments': a}} for i, n, a in called]},
            {'role': 'tool', 'tool_call_id': 'a1', 'content': 'rain'}, {'role': 'tool', 'tool_call_id': 'a2', 'content': 'noon'}, {'role': 'user', 'content': 'Go on.'}]}
        n = s.ask('/v1/chat/completions/input_tokens', chat)
        assert s.ask('/v1/responses/input_tokens', asked) == n
        s.ask('/v1/chat/completions', {**chat, 'max_tokens': 1})
        used = s.ask('/v1/responses', {**asked, 'max_output_tokens': 1})['usage']
        assert used['input_tokens'] == n['input_tokens'] and used['input_tokens_details']['cached_tokens'] == n['input_tokens'] - 1, used
        for bad, why in (({'input': []}, 'input'), ({'previous_response_id': 'resp_1'}, 'previous_response_id'), ({'input': [{'type': 'item_reference', 'id': 'x'}]}, 'item_reference'), ({'input': [{'type': 'function_call', 'name': 'f', 'call_id': 'a', 'arguments': '{'}]}, 'JSON'),
                         ({'tool_choice': {'type': 'function', 'name': 'x'}, 'tools': offered}, 'tool_choice'), ({'extra_params': {'seed': 'x'}}, 'seed'), ({'reasoning': {'effort': 'huge'}}, 'huge')):
            code, text = s.post('/v1/responses', {'input': 'hi', **bad})
            assert code == 400 and why in json.loads(text)['error']['message'], (bad, code, text)
        items, _ = s.response(tools=offered, tool_choice={'type': 'function', 'name': 'get_time'}, max_output_tokens=60)
        assert {i.get('name') for i in items} <= {None, 'get_time'}, items
    recite(model, [*message('user', 'x', first=True), EOT])
    with Server(blama, model) as s:
        form = {'format': {'type': 'json_schema', 'name': 'x', 'schema': {'enum': ['yes']}}}
        assert s.response(text=form)[0] == [words('"yes"')]
    print("calls: OpenAI's Responses, whole and streamed, with thinking, tools and a form")

def settings(blama, model):
    """How tokens are chosen, how likely they were, and what the server is started with."""
    first = 260
    recite(model, ['one', ' two', ' three', EOT, ' deux'], {1: 4})
    likely, other = 'one two three', 'one deux'
    with Server(blama, model) as s:
        write = lambda **more: s.ask('/completion', {'prompt': [first + 1, *b'At'], 'n_predict': 9, **more})['content']
        assert write() == likely
        for lost in ({'presence_penalty': 99}, {'frequency_penalty': 99}, {'repeat_penalty': 99}, {'repetition_penalty': 99}, {'presence_penalty': 99, 'repeat_last_n': -1}, {'presence_penalty': 99, 'temperature': 0.01}):
            assert write(**lost).startswith(other), (lost, write(**lost))
        # The token that loses is the fourth from the end by then.
        assert write(presence_penalty=99, repeat_last_n=3) == write(presence_penalty=99, repeat_last_n=0) == likely
        wild = {'temperature': 20, 'top_p': 1, 'top_k': 0}
        assert len({write(**wild, min_p=0, seed=n) for n in range(6)}) > 1 and {write(**wild, min_p=0.9, seed=n) for n in range(6)} == {likely}
        # Heat comes last, so it doesn't bring back what the others have left out.
        assert {write(temperature=20, top_p=0.5, min_p=0, seed=n) for n in range(6)} == {likely}

        e = lambda x: 2.718281828 ** x
        whole = s.ask('/completion', {'prompt': 'At', 'n_probs': 3})['completion_probabilities']
        assert [t['token'] for t in whole] == ['one', ' two', ' three'] and all(t['bytes'] == list(t['token'].encode()) and len(t['top_logprobs']) == 3 and t['top_logprobs'][0] == {k: v for k, v in t.items() if k != 'top_logprobs'} for t in whole), whole
        assert whole[1]['top_logprobs'][1]['token'] == ' deux' and all(0 < sum(e(o['logprob']) for o in t['top_logprobs']) <= 1.0001 for t in whole), whole
        parts = [json.loads(l.removeprefix('data: ')) for l in s.post('/completion', {'prompt': 'At', 'n_probs': 3, 'stream': True})[1].split('\n\n')[:-1]]
        assert [t for p in parts for t in p.get('completion_probabilities', [])] == whole, parts
        # A stop text cuts through the second token, and nobody hears of the third.
        assert [t['token'] for t in s.ask('/completion', {'prompt': 'At', 'n_probs': 1, 'stop': 'two', 'temperature': 0.5})['completion_probabilities']] == ['one', ' two']
        old = s.ask('/v1/completions', {'prompt': 'At', 'logprobs': 2})['choices'][0]['logprobs']
        assert old['tokens'] == ['one', ' two', ' three'] and old['token_logprobs'] == [t['logprob'] for t in whole] and list(old['top_logprobs'][1]) == [' two', ' deux'] and len(old['content']) == 3, old
    # Where nobody says anything it is as in llama-server, but what the file says comes before that, then the command, then the request.
    usual = lambda s: [json.loads(s.read('/props'))['default_generation_settings']['params'][k] for k in ('temperature', 'top_k', 'top_p', 'min_p', 'repeat_penalty', 'repeat_last_n')]
    near = lambda a, b: all(abs(x - y) < 1e-6 for x, y in zip(a, b, strict=True))
    with Server(blama, model, cold=False) as s:
        assert near(usual(s), [0.8, 40, 0.95, 0.05, 1, 64]), usual(s)
        made = [s.ask('/completion', {'prompt': 'At', **more})['generation_settings'] for more in ({}, {}, {'temperature': 0, 'seed': 5})]
        assert near([made[0]['temperature'], made[2]['temperature']], [0.8, 0]) and made[0]['seed'] != made[1]['seed'] and made[2]['seed'] == 5, made
    recite(model, ['one', ' two', EOT], temp=1.0, top_k=64, top_p=0.9, min_p=0.0, penalty_repeat=1.25, penalty_last_n=-1)
    with Server(blama, model, cold=False) as s: assert near(usual(s), [1, 64, 0.9, 0, 1.25, -1]), usual(s)
    with Server(blama, model, '--top-k', '9', '--seed', '3') as s:
        assert near(usual(s), [0, 9, 0.9, 0, 1.25, -1]), usual(s)
        assert s.ask('/completion', {'prompt': 'At'})['generation_settings']['seed'] == 3
        # Glimmer's template lets it think the most.
        laid = lambda **more: s.ask('/apply-template', {'messages': [{'role': 'user', 'content': 'hi'}], **more})['prompt']
        assert laid() == laid(reasoning_effort='xhigh') != laid(reasoning_effort='low')
    recite(model, [*message('self', 'Hm', first=True), EOM, *message('user', 'one', ' two'), EOT])
    with Server(blama, model, '--alias', 'glim,other', '--api-key', 'k1,k2', '--temp', '0.25', '--top-k', '7', '--min-p', '0.5', '--repeat-penalty', '1.5', '--repeat-last-n', '-1', '--presence-penalty', '0.5', '--frequency-penalty', '0.125', '--seed', '-1', '-n', '9',
                '--chat-template-kwargs', '{"reasoning_effort": "high"}') as s:
        def knock(path, body=None, **headers):
            r = urllib.request.Request(f'http://127.0.0.1:{s.port}{path}', None if body is None else json.dumps(body).encode(), headers)
            try: return 200, urllib.request.urlopen(r, timeout=60).read().decode()
            except urllib.error.HTTPError as e: return e.code, e.read().decode()
        assert knock('/health')[0] == 200 and json.loads(knock('/v1/models')[1])['data'][0]['id'] == 'glim'
        ask = {'messages': [{'role': 'user', 'content': 'hi'}], 'logprobs': True, 'top_logprobs': 2, 'max_tokens': 99, 'temperature': 0, 'repeat_penalty': 1, 'presence_penalty': 0, 'frequency_penalty': 0}
        for path, body in (('/props', None), ('/slots', None), ('/metrics', None), ('/nowhere', None), ('/tokenize', {}), ('/v1/chat/completions', ask), ('/v1/messages', ask), ('/v1/responses', {'input': 'x'})):
            for headers in ({}, {'Authorization': 'Bearer k'}, {'Authorization': 'k1'}, {'X-Api-Key': 'k1,k2'}, {'Authorization': 'Bearer '}):
                code, text = knock(path, body, **headers)
                assert code == 401 and json.loads(text)['error']['type'] == 'authentication_error', (path, headers, code, text)
        got = json.loads(knock('/v1/chat/completions', ask, Authorization='Bearer k2')[1])
        assert got['model'] == 'glim' and got['choices'][0]['message']['content'] == 'one two', got
        whole = got['choices'][0]['logprobs']['content']
        assert [t['token'] for t in whole] == ['one', ' two'] and len(whole[0]['top_logprobs']) == 2, whole
        parts = [json.loads(l.removeprefix('data: '))['choices'][0] for l in knock('/v1/chat/completions', {**ask, 'stream': True}, **{'X-Api-Key': 'k1'})[1].split('\n\n')[:-2]]
        assert [t for p in parts for t in p.get('logprobs', {'content': []})['content']] == whole, parts
        assert knock('/v1/chat/completions', {**ask, 'logprobs': False}, Authorization='Bearer k1')[0] == 400
        usual = json.loads(knock('/props', Authorization='Bearer k1')[1])
        p = usual['default_generation_settings']['params']
        assert usual['model_alias'] == 'glim' and [p[k] for k in ('temperature', 'top_k', 'min_p', 'repeat_penalty', 'repeat_last_n', 'presence_penalty', 'frequency_penalty', 'n_predict')] == [0.25, 7, 0.5, 1.5, -1, 0.5, 0.125, 9], p
        made = [json.loads(knock('/completion', {'prompt': 'At'}, Authorization='Bearer k1')[1])['generation_settings'] for _ in range(2)]
        assert made[0]['n_predict'] == 9 and made[0]['temperature'] == 0.25 and made[0]['seed'] != made[1]['seed'], made
        laid = lambda **more: json.loads(knock('/apply-template', {'messages': ask['messages'], **more}, Authorization='Bearer k1')[1])['prompt']
        assert laid() == laid(reasoning_effort='high') != laid(chat_template_kwargs={'enable_thinking': False}) == laid(reasoning_effort='low')
    print('calls: what is usual when nobody says, penalties, min_p, how likely tokens were, a key, a name, and what the server is started with')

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
