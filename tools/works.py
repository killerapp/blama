"""Checks everything blama can show without a graphics card or a real model, and says what works.

usage: python tools/works.py BLAMA [--write docs/checked.md]

Runs the checks below next to those of calls.py, compare.py, forget.py and pictures.py, on tiny models with random
weights that they write themselves. That takes two to four minutes. It shows that blama computes and answers as it
should. It says nothing about speed, or about what a real model writes.
Needs: pip install gguf numpy pillow, and ffmpeg.
"""
import concurrent.futures, datetime, json, os, platform, socket, subprocess, sys, tempfile, time
from gguf import GGMLQuantizationType as T
import calls
from compare import write

HERE = os.path.dirname(os.path.abspath(__file__))
SHAPE = (256, 512, 4, 2, 64, 3)

def run(blama, *options):
    r = subprocess.run([blama, *options], capture_output=True, timeout=120)
    return r.returncode, r.stdout, r.stderr.decode(errors='replace')

def refuses(blama, folder):
    """Bad input ends with a reason, never with a crash."""
    junk, other = os.path.join(folder, 'junk.gguf'), os.path.join(folder, 'other.gguf')
    with open(junk, 'wb') as f: f.write(bytes(range(256)))
    write(other, 'gemma', T.F32, False, *SHAPE)
    for options, code, why in (([os.path.join(folder, 'missing.gguf'), '-p', 'hi'], 1, "can't read"), ([junk, '-p', 'hi'], 1, 'damaged or incomplete'),
                               ([other, '-p', 'hi'], 1, 'model family gemma'), ([junk, '--no-such-option', '1'], 2, 'unknown option --no-such-option'), ([junk], 2, 'a model and a prompt are needed')):
        got, out, said = run(blama, *options)
        assert (got, out) == (code, b'') and why in said, (options, got, said)
    # A card that Ichor can't use ends with the reason, and no other engine steps in. CUDA is kept from seeing any card.
    small = os.path.join(folder, 'small.gguf')
    write(small, 'llama', T.Q4_K, False, *SHAPE)
    seen = os.environ.get('CUDA_VISIBLE_DEVICES')
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    try:
        for options in (['--cuda'], ['-ngl', '99']):
            got, out, said = run(blama, small, '-p', 'hi', *options)
            assert (got, out) == (1, b'') and "Ichor can't run this here" in said, (options, got, said)
    finally:
        if seen is None: del os.environ['CUDA_VISIBLE_DEVICES']
        else: os.environ['CUDA_VISIBLE_DEVICES'] = seen
    for option in ('--help', '-h'):
        got, out, said = run(blama, option)
        assert got == 0 and out.startswith(b'usage: blama') and not said, (option, got, said)

def writes(blama, folder):
    """The same start gives the same text, on the processor, for both model families."""
    for family in ('llama', 'muse-glimmer'):
        model = os.path.join(folder, f'{family}.gguf')
        write(model, family, T.Q4_K, False, *SHAPE)
        for options in (['--temp', '0'], ['--temp', '0.9', '--seed', '7']):
            first, again = (run(blama, model, '-p', 'hello', '--raw', '-n', '24', *options) for _ in range(2))
            assert first[0] == again[0] == 0 and first[1] == again[1] and first[1].strip(), (family, options, first, again)
        seeds = {run(blama, model, '-p', 'hello', '--raw', '-n', '24', '--temp', '1.5', '--seed', str(n))[1] for n in range(4)}
        assert len(seeds) > 1, 'the seed changes nothing'

def serves(blama, folder):
    """The server answers this computer only, and refuses what it can't do."""
    model = os.path.join(folder, 'served.gguf')
    write(model, 'muse-glimmer', T.Q4_K, False, *SHAPE)
    with calls.Server(blama, model) as s:
        assert json.loads(s.read('/health')) == {'status': 'ok'}
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as u:
            # Sends nothing: this only asks which address the computer has towards others.
            try: u.connect(('192.0.2.1', 9)); own = u.getsockname()[0]
            except OSError: own = '127.0.0.1'
        if not own.startswith('127.'):
            try: socket.create_connection((own, s.port), timeout=3).close()
            except OSError: pass
            else: raise AssertionError(f'the server also answers at {own}')
        sound = [{'type': 'input_audio', 'input_audio': {'data': 'AA', 'format': 'wav'}}]
        code, text = s.post('/v1/chat/completions', {'messages': [{'role': 'user', 'content': sound}]})
        assert code == 400 and "can't hear" in text, (code, text)
        assert s.post('/v1/embeddings', {'input': 'x'})[0] == 404

def drops_in(blama, folder):
    """A whole command for llama-server works, and a request made for it gets the same kind of answer."""
    model = os.path.join(folder, 'dropped.gguf')
    write(model, 'muse-glimmer', T.Q4_K, False, *SHAPE)
    with socket.socket() as s: s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]
    # -ngl 0, so that no real card is used.
    command = ['-m', model, '--host', '127.0.0.1', '--port', str(port), '-c', '4096', '-ngl', '0', '-t', '8', '-tb', '8', '-fa', 'on', '-ctk', 'q8_0', '-ctv', 'q8_0', '-b', '2048', '-ub', '512', '-np', '1', '--no-mmap', '--mlock', '--no-webui',
               '--metrics', '--slots', '--jinja', '--reasoning-format', 'auto', '--temp', '0', '-s', '1', '--top-k', '64', '--min-p', '0.0', '--alias', 'glimmer', '--log-file', os.path.join(folder, 'no.log')]
    with subprocess.Popen([blama, *command], stderr=subprocess.PIPE, text=True) as server:
        try:
            s = calls.Server.__new__(calls.Server); s.port = port
            for _ in range(200):
                try: s.read('/health'); break
                except OSError: time.sleep(0.05)
            assert json.loads(s.read('/props'))['default_generation_settings']['n_ctx'] == 4096
            r = s.ask('/completion', {'prompt': 'hello', 'n_predict': 4, 'cache_prompt': True, 'temperature': 0})
            assert json.loads(s.read('/v1/models'))['data'][0]['id'] == 'glimmer'
            assert r['tokens_predicted'] == 4 and {'content', 'stop', 'stop_type', 'timings', 'tokens_evaluated'} <= set(r), r
        finally: server.kill()
        said = server.stderr.read()
        assert 'change nothing here' in said and all(o in said for o in ('-t 8 (threads', '-fa', '-ctk', '--mlock', '--log-file')) and '--top-k' not in said and not os.path.exists(os.path.join(folder, 'no.log')), said
    # What would change replies, or who gets them, is refused and not passed over.
    for options, why in ((['--host', '0.0.0.0'], 'only answers this computer'), (['--chat-template', 'chatml'], '--chat-template'), (['--ssl-key-file', 'x'], '--ssl-key-file'), (['--samplers', 'top_k'], '--samplers'), (['--embeddings', '-c', '1'], '--embeddings'),
                         (['--reasoning-budget', '0'], '--reasoning-budget'), (['--reasoning-format', 'none'], '--reasoning-format'), (['--ignore-eos', '-c', '1'], '--ignore-eos'), (['--api-key', ' '], '--api-key')):
        code, _, said = run(blama, '-m', model, '--port', str(port), *options)
        assert code == 2 and why in said.split('\n')[0], (options, code, said)

OWN = [('Bad files, unknown models and wrong options are refused with a reason', refuses),
       ('Llama-style and Glimmer-style models write text, and the same seed writes the same', writes),
       ('The server answers this computer only, and refuses sound', serves),
       ("A whole command for llama-server starts blama too, and requests made for llama-server work", drops_in)]
TOOLS = [('Chats, tool calls, JSON schemas, stop texts, penalties, likelihoods, keys and streaming, as OpenAI, Anthropic and llama-server have them', 'calls.py'),
         ('Eight of the ten number formats run (not tried here: BF16 and Q4_1), with and without a LoRA', 'compare.py'),
         ('Long conversations: going on, going back and changing earlier text gives the replies of a fresh start', 'forget.py'),
         ('Pictures and videos, on the command line and over the API', 'pictures.py'),
         ('The documentation and the website match the program', 'docs.py')]

def own(blama, check):
    with tempfile.TemporaryDirectory() as folder: check(blama, folder)
def tool(blama, name):
    r = subprocess.run([sys.executable, os.path.join(HERE, name), *([blama] if name != 'docs.py' else [])], capture_output=True, text=True, timeout=900)
    if r.returncode: raise AssertionError((r.stdout + r.stderr)[-2000:])

def main(blama, page):
    jobs, bad, lines = [(what, own, c) for what, c in OWN] + [(what, tool, n) for what, n in TOOLS], 0, []
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        def timed(does, x):
            start = time.time()
            try: does(blama, x); why = ''
            except Exception as e: why = f'{type(e).__name__}: {e}'
            return why, time.time() - start
        # The slow ones first, so that they don't wait for a place.
        waiting = {what: pool.submit(timed, does, x) for what, does, x in reversed(jobs)}
        for what, _, _ in jobs:
            why, took = waiting[what].result()
            bad += why != ''
            lines.append((what, not why))
            print(f'{"works" if not why else "WRONG"}  {what} ({took:.0f} s)' + (f'\n{why}' if why else ''), flush=True)
    print(f'{len(jobs) - bad} of {len(jobs)} work')
    if page and not bad:
        commit = subprocess.run(['git', '-C', os.path.dirname(HERE), 'log', '-1', '--format=%h', '--', '*.blood', 'package.lock'], capture_output=True, text=True).stdout.strip()
        with open(page, 'w', encoding='utf-8', newline='\n') as f:
            f.write(f'# Checked\n\n> Alpha software, without any warranty. See the [disclaimer](../DISCLAIMER.md).\n\n`python tools/works.py ./blama --write docs/checked.md` wrote this page on {datetime.date.today()}, on {platform.system()} ({platform.machine()}), without a graphics card. '
                    f"The program's code was last changed in `{commit}`. The models were tiny and random, so this shows that blama computes and answers as it should, and says nothing about speed or about what a real model writes. "
                    'What was seen on a real card is in [What works](status.md).\n\n' + ''.join(f'- [x] {what}\n' for what, _ in lines))
    return bad > 0

if __name__ == '__main__':
    if len(sys.argv) not in (2, 4) or (len(sys.argv) == 4 and sys.argv[2] != '--write'): sys.exit(__doc__)
    sys.exit(main(os.path.abspath(sys.argv[1]), sys.argv[3] if len(sys.argv) == 4 else None))
