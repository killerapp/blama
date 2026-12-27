"""Puts blama and llama.cpp through the same scenes, one after the other, and says where each is better. Standard library only.

usage: python tools/sides/sides.py run CONFIG.json OUT.json [SCENE ...] [--engine NAME] [--times 3] [--minutes 14] [--show] [--no-card] [--temperature 0] [--effort low]
       python tools/sides/sides.py families CONFIG.json OUT.json MODEL.gguf ...
       python tools/sides/sides.py table OUT.json ... [--csv FILE]

SCENE is any of: reading writing back newchat people pictures print video json long gaps. All of them, unless named.
run starts each engine once, waits until it is ready, plays the scenes and stops it. It adds to OUT.json, so scenes can be recorded one
by one. --show writes replies to the screen as they come, for filming. families asks which model files an engine takes, on the processor.
table makes a Markdown table of one or more such files, and rows for a chart with --csv.

On a computer with an NVIDIA card, CONFIG.json has to name llama-swap (or say "llama_swap": null), so that nobody's model is pushed out:
nothing starts while a model is loaded there, and the run ends at once when one is asked for. --no-card is for tests on the processor.
PLAN.md says what each scene shows, and what has to be agreed before a run.
"""
import argparse, base64, csv, ctypes, http.client, json, os, random, shutil, signal, socket, statistics, struct, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request, zlib

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..'))
import shapes  # the questions and schemas of tools/shapes.py

QUIET = {'creationflags': 0x08000000} if os.name == 'nt' else {}
WHAT = 'brass hinges,copper nails,glass beads,wool socks,tin whistles,oak pegs,paper kites,clay cups,steel springs,silk ribbons'.split(',')
WHO = 'Mara,Tobin,Ilse,Quentin,Priya,Oskar,Junia,Felix,Noor,Bram'.split(',')
COLOURS = {'red': (220, 30, 30), 'blue': (30, 60, 220), 'green': (20, 150, 50), 'yellow': (245, 210, 20), 'black': (15, 15, 15), 'white': (250, 250, 250)}
ASKS = [('code', 'Write a Python class for a priority queue, with tests.'), ('story', 'Write a short story about a lighthouse keeper who finds a letter.'),
        ('explaining', 'Explain step by step how a refrigerator works.'), ('table', 'List the first twenty chemical elements as a Markdown table with number, symbol, name and mass.')]

class Stop(Exception): pass

# ---- the card, and the others who use it

def smi(what):
    """A number of the first card, in MiB, or nothing where there is none."""
    try: return int(subprocess.run(['nvidia-smi', f'--query-gpu=memory.{what}', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10, **QUIET).stdout.split()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired): return None

def processor():
    """How long all of the processor's threads were idle, and how long they were there, since the computer started. Nothing where that can't be asked."""
    if os.name == 'nt':
        idle, kernel, own = (ctypes.c_uint64() for _ in range(3))
        if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(own)): return None
        return idle.value, kernel.value + own.value # the kernel's time has the idle time in it
    try:
        with open('/proc/stat', encoding='ascii') as f: n = [int(x) for x in f.readline().split()[1:9]]
        return n[3] + n[4], sum(n)
    except (OSError, ValueError, IndexError): return None

def in_use(before, after):
    """The share of the processor that all programs used between two looks, in %."""
    return None if not before or not after or after[1] == before[1] else 100 * (1 - (after[0] - before[0]) / (after[1] - before[1]))

class Watch:
    """Holds the turn for the card, notes the most memory used, and ends the server as soon as somebody else wants the card."""
    def __init__(self, config, minutes, card):
        self.end, self.why, self.server, self.peak, self.live = time.time() + 60 * minutes, None, None, 0, True
        self.card, self.swap, self.turn, self.note, self.blind = card, None, None, None, 0
        if card:
            if 'llama_swap' not in config: raise SystemExit('CONFIG has to say where llama-swap is, or "llama_swap": null if there is none')
            self.swap = config['llama_swap']
            if self.busy(): raise SystemExit(f'NOT STARTED: llama-swap has a model loaded ({self.busy()}), so somebody used it within the last hour or so')
            free, need = smi('free'), config.get('free_mib', 20500)
            if free is not None and free < need: raise SystemExit(f'NOT STARTED: only {free} MiB of the card are free, {need} are needed')
            if config.get('turn_folder'):
                try: os.mkdir(config['turn_folder'])
                except FileExistsError: raise SystemExit(f"NOT STARTED: {config['turn_folder']} exists, so another job has the card")
                self.turn, self.note = config['turn_folder'], f'blama and llama.cpp side by side, pid {os.getpid()}, start {time.ctime()}, max {minutes:g} min'
                with open(os.path.join(self.turn, 'owner.txt'), 'w', encoding='utf-8') as f: f.write(self.note)
        self.thread = threading.Thread(target=self.look, daemon=True); self.thread.start()
    def busy(self):
        if not self.swap: return ''
        key = os.environ.get('LLAMA_SWAP_API_KEY') # for a llama-swap that asks for one
        ask = urllib.request.Request(self.swap.rstrip('/') + '/running', headers={'Authorization': 'Bearer ' + key} if key else {})
        with urllib.request.urlopen(ask, timeout=5) as r: return ', '.join(m['model'] for m in json.load(r)['running'])
    def look(self):
        while self.live:
            if time.time() > self.end: self.why = self.why or 'the time was up'
            if self.card:
                try:
                    who = self.busy(); self.blind = 0
                    if who: self.why = self.why or f'llama-swap was asked for {who}'
                except (OSError, ValueError, KeyError):
                    self.blind += 1
                    if self.blind > 10: self.why = self.why or 'llama-swap could not be watched any more'
                used = smi('used')
                if used is not None and self.server: self.peak = max(self.peak, used)
            if self.why and self.server and self.server.poll() is None: self.server.kill()
            time.sleep(0.5)
    def check(self):
        if self.why: raise Stop(self.why)
    def close(self):
        self.live = False; self.thread.join()
        if self.turn:
            own = os.path.join(self.turn, 'owner.txt')
            try:
                with open(own, encoding='utf-8') as f: mine = f.read() == self.note
                if mine: os.remove(own); os.rmdir(self.turn)
            except OSError as e: print(f'the turn folder {self.turn} could not be given back: {e}')

# ---- talking to an engine

# What every request says, the same for all engines, so that none falls back on its own defaults.
ASKED = {'temperature': 0, 'effort': 'low'}
# Above 0, the rest is what Glimmer's file asks for.
def choosing(): return {'temperature': ASKED['temperature']} | ({'top_k': 64, 'top_p': 0.95, 'min_p': 0.05} if ASKED['temperature'] else {})

class Engine:
    def __init__(self, name, url, watch, show, key=None): self.name, self.url, self.watch, self.show, self.key = name, url, watch, show, key
    def head(self): return {'Content-Type': 'application/json', **({'Authorization': 'Bearer ' + self.key} if self.key else {})}
    def post(self, path, body):
        self.watch.check()
        r = urllib.request.Request(self.url + path, json.dumps(body).encode(), self.head())
        try:
            with urllib.request.urlopen(r, timeout=max(5, self.watch.end - time.time())) as f: return json.load(f)
        except (OSError, ValueError):
            time.sleep(1); self.watch.check(); raise
    def chat(self, turns, room=1500, quiet=False, effort=None, **more):
        """Streams a reply. Gives its text, the seconds to the first token (thoughts count) and to the end, and the engine's own timings."""
        self.watch.check()
        body = {'model': self.name, 'messages': turns, 'max_tokens': room, **choosing(), 'stream': True, 'reasoning_effort': effort or ASKED['effort'], 'chat_template_kwargs': {'reasoning_effort': effort or ASKED['effort']}, **more}
        r = urllib.request.Request(self.url + '/v1/chat/completions', json.dumps(body).encode(), self.head())
        start, first, spoke, said, times, why, thinking = time.time(), None, None, '', {}, None, False
        try:
            with urllib.request.urlopen(r, timeout=max(5, self.watch.end - time.time())) as f:
                for line in f:
                    if not line.startswith(b'data: {'): continue
                    e = json.loads(line[6:])
                    if 'error' in e: raise RuntimeError(e['error'])
                    times = e.get('timings') or times
                    for c in e.get('choices') or []:
                        d = c.get('delta') or {}; thought, text = d.get('reasoning_content') or '', d.get('content') or ''
                        if first is None and (thought or text): first = time.time() - start
                        if spoke is None and text: spoke = time.time() - start
                        said += text; why = c.get('finish_reason') or why
                        if self.show and not quiet:
                            if thinking and text: print('\n  -> ', end='')
                            thinking = bool(thought) if thought or text else thinking
                            print(thought + text, end='', flush=True)
        except urllib.error.HTTPError: raise
        except OSError: time.sleep(1); self.watch.check(); raise
        self.watch.check() # a stream that was cut short is no result
        if why is None: raise RuntimeError('the reply broke off')
        if self.show and not quiet: print()
        return {'text': said.strip(), 'first': first if first is not None else time.time() - start, 'spoke': spoke, 'all': time.time() - start, 'why': why, **{k: times.get(k, 0) for k in ('cache_n', 'prompt_n', 'prompt_ms', 'prompt_per_second', 'predicted_n', 'predicted_ms', 'predicted_per_second')}}

def user(text, *parts): return {'role': 'user', 'content': [*parts, {'type': 'text', 'text': text}] if parts else text}
def bot(text): return {'role': 'assistant', 'content': text or 'Yes.'}

def ledger(engine, tokens, seed):
    """A list of about that many tokens, by the engine's own count, and what is in it. Other seeds have nothing in common, so no engine can reuse them."""
    dice, facts, lines = random.Random(seed), [], []
    def more(n):
        for _ in range(n):
            facts.append((f'{dice.choice("BCDFGHJKLMNPQRSTVWXZ")}{seed % 1000:03d}{len(facts):04d}', dice.randrange(100, 10000), dice.choice(WHAT), dice.choice(WHO)))
            lines.append('Crate %s holds %d %s and was checked by %s.' % facts[-1])
    more(20); each = len(engine.post('/tokenize', {'content': '\n'.join(lines)})['tokens']) / 20
    more(max(0, round(tokens / each) - 20)); return facts, f'List {seed} of a warehouse.\n\n' + '\n'.join(lines)

# ---- pictures and videos, drawn here so that the answer is known and no engine has seen them before

def png(size, dice):
    """A picture with squares of two colours on a grid of 6 by 6. Gives the file and how many there are of the first colour."""
    a, b = dice.sample(['red', 'blue', 'green', 'black'], 2); n, m = dice.randint(3, 9), dice.randint(3, 9)
    cells = dice.sample(range(36), n + m); paint = {c: COLOURS[a if i < n else b] for i, c in enumerate(cells)}
    cell, plain, rows = size // 6, bytes(COLOURS['white']), []
    for y in range(size):
        row = b''
        for x in range(6):
            c = paint.get(min(5, y // cell) * 6 + x); edge = cell // 5; inside = c and edge <= y % cell < cell - edge
            row += plain * edge + (bytes(c) if inside else plain) * (cell - 2 * edge) + plain * edge
        rows.append(b'\0' + row + plain * (size - 6 * cell))
    def chunk(kind, data): return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', size, size, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(b''.join(rows), 6)) + chunk(b'IEND', b''), a, n

def film(seconds, dice):
    """A video of 1280 by 720 with four colours after each other. Gives the file and the colours."""
    order = dice.sample(sorted(COLOURS), 4); each = seconds / 4
    # A moving box in every part, so that frames differ and no two clips are the same.
    parts = [x for c in order for x in ('-f', 'lavfi', '-i', f"color=c=0x{bytes(COLOURS[c]).hex()}:s=1280x720:r=25:d={each}")]
    speed = dice.randint(40, 200)
    joined = ''.join(f'[{i}:v]' for i in range(4)) + f"concat=n=4:v=1[a];color=c=gray:s=60x60:r=25:d={seconds}[b];[a][b]overlay=x='mod(t*{speed},1220)':y=600:shortest=1"
    with tempfile.TemporaryDirectory() as folder:
        out = os.path.join(folder, 'clip.mp4')
        subprocess.run(['ffmpeg', '-v', 'error', *parts, '-filter_complex', joined, '-pix_fmt', 'yuv420p', out], check=True, **QUIET)
        with open(out, 'rb') as f: return f.read(), order

def image(data): return {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(data).decode()}}
def video(data): return {'type': 'input_video', 'input_video': {'data': base64.b64encode(data).decode()}}

# ---- the scenes: each notes (what, unit, value), and whether answers were right

def numbers(text): return text.replace(',', '').replace('.', ' ').replace('*', ' ').split()

def reading(e, note, times):
    # The chat template's own opening, about 150 tokens for Glimmer, is the same each time and both engines keep it. More than that is a cache at work.
    for size in (800, 4000, 12000):
        for i in range(times):
            facts, text = ledger(e, size, 1000 * i + size // 100); f = facts[len(facts) // 2]
            r = e.chat([user(f'{text}\n\nHow many things are in crate {f[0]}? Answer with the number only.')])
            if r['cache_n'] > 200: raise RuntimeError(f"{r['cache_n']} tokens came from a cache, so this times nothing")
            note(f'reading {size:,} new tokens', 'tokens/s', r['prompt_per_second']); note(f'first token after {size:,} new tokens', 's', r['first']); note(f'tokens really read of {size:,}', 'tokens', r['prompt_n'])
            note('right about a list just read', 'right', str(f[1]) in numbers(r['text']))

def writing(e, note, times):
    for name, ask in ASKS:
        for i in range(times):
            r = e.chat([user(f'{ask} (Request {i + 1})')], 400); note(f'writing: {name}', 'tokens/s', r['predicted_per_second'])

def back(e, note, times):
    for i in range(times):
        chats = []
        for k, size in enumerate((9000, 5000)):
            facts, text = ledger(e, size, 7000 + 10 * i + k); f = facts[len(facts) // 3]
            chats.append((facts, [user(f'{text}\n\nHow many things are in crate {f[0]}? Answer with the number only.')]))
            chats[k][1].append(bot(e.chat(chats[k][1])['text']))
        facts, turns = chats[0]; f = facts[len(facts) * 2 // 3]
        r = e.chat([*turns, user(f'And in crate {f[0]}? The number only.')])
        note('first token, back in a chat of 9,000 tokens', 's', r['first']); note('tokens read again there', 'tokens', r['prompt_n']); note('right after coming back', 'right', str(f[1]) in numbers(r['text']))

def newchat(e, note, times):
    for i in range(times):
        facts, text = ledger(e, 9000, 8000 + i)
        for chat in range(2):
            f = facts[len(facts) * (chat + 1) // 3]
            r = e.chat([{'role': 'system', 'content': 'You answer questions about this list.\n' + text}, user(f'How many things are in crate {f[0]}? Answer with the number only.')])
            note(f"first token, {'first' if chat == 0 else 'second'} chat with the same instructions of 9,000 tokens", 's', r['first'])

def people(e, note, times):
    for i in range(times):
        for n in (1, 2, 4):
            out, bad = [], []
            def go(k):
                try: out.append((time.time(), e.chat([user(f'{ASKS[k][1]} (Person {k + 1}, turn {i + 1} of {n})')], 300, quiet=True)))
                except Exception as x: bad.append(x)
            crowd, start = [threading.Thread(target=go, args=(k,)) for k in range(n)], time.time()
            for t in crowd: t.start()
            for t in crowd: t.join()
            if bad: raise bad[0]
            note(f'{n} at once, all together', 'tokens/s', sum(r['predicted_n'] for _, r in out) / (time.time() - start)); note(f'{n} at once, longest wait for a first token', 's', max(r['first'] for _, r in out))

def pictures(e, note, times):
    e.chat([user('What colour is this?', image(png(224, random.Random(1))[0]))], 20) # the first look since the start is slow everywhere
    for size in (224, 448, 896):
        for i in range(times):
            data, colour, n = png(size, random.Random(size + i))
            ask = user(f'How many {colour} squares are there? Answer with the number only.', image(data)); r = e.chat([ask])
            note(f'first token, new picture of {size} by {size}', 's', r['first']); note('right about how many squares', 'right', str(n) in numbers(r['text']))

def small_print(e, note, times):
    with open(os.path.join(here, '..', 'hard', 'hard.png'), 'rb') as f: page = f.read()
    with open(os.path.join(here, '..', 'hard', 'hard.json'), encoding='utf-8') as f: asks = json.load(f)
    for i, a in enumerate(asks):
        r = e.chat([user(a['ask'], image(page))]); note('first token, page of small print' + (', new' if i == 0 else ', another question'), 's', r['first'])
        note('right about small print', 'right', a['answer'] in numbers(r['text']))

def videos(e, note, times):
    if not (shutil.which('ffmpeg') and shutil.which('ffprobe')): raise RuntimeError('ffmpeg and ffprobe must be in the PATH')
    for i in range(times):
        data, order = film(20, random.Random(90 + i)); clip = video(data)
        for what, ask, want in (('new', 'Which colours fill the background, in order? Answer with the four words only.', order), ('another question', 'Which colour fills the background at the end? One word.', order[-1:])):
            r = e.chat([user(ask, clip)]); said = [w for w in r['text'].lower().replace(',', ' ').replace('.', ' ').replace('*', ' ').split() if w in COLOURS]
            note(f'first token, video of 20 s, {what}', 's', r['first']); note('right about a video', 'right', said == want)

def forms(e, note, times):
    for name, ask, schema, _ in shapes.ASKS:
        for held in (False, True):
            r = e.chat([user(ask)], 1500, **({'response_format': {'type': 'json_schema', 'json_schema': {'name': 'reply', 'schema': schema, 'strict': True}}} if held else {}))
            note('writing JSON' + (' with a schema' if held else ' without a schema'), 'tokens/s', r['predicted_per_second'])
            if held and r['why'] == 'stop': note('JSON fits its schema', 'right', shapes.judge(r['text'], schema) is None)

def long(e, note, times):
    facts, text = ledger(e, 14000, 555); turns = []
    for i, part in enumerate((0.02, 0.5, 0.98, 0.25, 0.75, 0.1, 0.9, 0.4)):
        f = facts[int(part * len(facts))]; turns.append(user((text + '\n\n' if i == 0 else '') + f'How many things are in crate {f[0]}, and who checked it? The number and the name only.'))
        r = e.chat(turns, 400); turns.append(bot(r['text'])); note('right about a list of 14,000 tokens', 'right', str(f[1]) in numbers(r['text']) and f[3] in r['text'])

def gaps(e, note, times):
    hi = [user('Say hello.')]; sound = base64.b64encode(b'RIFF$\0\0\0WAVEfmt \x10\0\0\0\1\0\1\0@\x1f\0\0\x80>\0\0\2\0\x10\0data\0\0\0\0').decode()
    for what, path, body in (
        ('embeddings', '/v1/embeddings', {'input': 'hello'}), ("OpenAI's Responses API", '/v1/responses', {'input': 'Say hello.', 'max_output_tokens': 20}),
        ('two answers to one question (n)', '/v1/completions', {'prompt': 'One, two,', 'n': 2, 'max_tokens': 4}), ('chances of tokens (logprobs)', '/v1/completions', {'prompt': 'One, two,', 'logprobs': 2, 'max_tokens': 4}),
        ('sound', '/v1/chat/completions', {'messages': [user('What do you hear?', {'type': 'input_audio', 'input_audio': {'data': sound, 'format': 'wav'}})], 'max_tokens': 20}),
        ("Anthropic's messages", '/v1/messages', {'messages': hi, 'max_tokens': 20})):
        try: e.post(path, {'model': e.name, **body}); taken = True
        except urllib.error.HTTPError as x: taken = False; print(f'    {what}: {x.code} {x.read().decode(errors="replace")[:160]}')
        note(f'takes: {what}', 'yes', taken)

PUZZLES = [('What is 17 times 23, minus 48? Answer with the number only.', '343'), ('A train leaves at 9:40 and arrives at 13:05. How many minutes does it take? Answer with the number only.', '205'),
           ('Anna is twice as old as Ben. In 6 years they will be 48 together. How old is Anna now? Answer with the number only.', '24'), ('How many whole numbers from 1 to 100 can be divided by 3 or by 5? Answer with the number only.', '47')]
def thinking(e, note, times):
    """How long an answer takes at the least and the most effort, thoughts included."""
    for effort in ('low', 'xhigh'):
        for i in range(times):
            for k, (ask, right) in enumerate(PUZZLES):
                r = e.chat([user(f'{ask} (Request {i + 1})')], 6000, effort=effort); done = r['why'] == 'stop' and r['spoke'] is not None
                note(f'answered within 6,000 tokens, effort {effort}', 'yes', done); note(f'right, effort {effort}', 'right', right in numbers(r['text']))
                if done: note(f'question {k + 1}, seconds until the answer begins, effort {effort}', 's', r['spoke'])
                note(f'question {k + 1}, tokens written, effort {effort}', 'tokens', r['predicted_n']); note(f'writing with thoughts, effort {effort}', 'tokens/s', r['predicted_per_second'])

SCENES = {'reading': reading, 'writing': writing, 'back': back, 'newchat': newchat, 'people': people, 'pictures': pictures, 'print': small_print, 'video': videos, 'json': forms, 'long': long, 'gaps': gaps, 'thinking': thinking}

# ---- running them

def fill(words, config): return [w.format(**{k: v for k, v in config.items() if isinstance(v, str)}, port='{port}') for w in words]

def free_port():
    # Not one the system would pick: asking such a port whether the engine is up can connect the question to itself, which takes the port from the engine.
    for port in random.sample(range(20000, 30000), 50):
        with socket.socket() as s:
            try: s.bind(('127.0.0.1', port)); return port
            except OSError: pass
    raise RuntimeError('No free port between 20000 and 30000')

class Served:
    """An engine that was started here, or that runs already where its entry has a url."""
    def __init__(self, name, command, watch, show, log, key=None): self.name, self.command, self.watch, self.show, self.log, self.key = name, command, watch, show, log, key
    def __enter__(self):
        port = free_port()
        self.watch.check(); self.watch.peak = 0; start = time.time()
        self.errors = open(self.log, 'ab')
        self.watch.server = self.run = subprocess.Popen([w.replace('{port}', str(port)) for w in self.command], stdout=self.errors, stderr=self.errors, stdin=subprocess.DEVNULL, **QUIET)
        try:
            while True:
                self.watch.check()
                if self.run.poll() is not None: raise RuntimeError(f'{self.name} ended with {self.run.returncode}, see {self.log}')
                try: urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2).close(); break
                except (OSError, http.client.HTTPException): time.sleep(0.1)
        except BaseException: self.__exit__(); raise
        self.ready = time.time() - start
        return Engine(self.name, f'http://127.0.0.1:{port}', self.watch, self.show, self.key)
    def __exit__(self, *_): self.run.kill(); self.run.wait(); self.watch.server = None; self.errors.close()

def load(path):
    if not os.path.exists(path): return []
    with open(path, encoding='utf-8') as f: return json.load(f)
def save(path, rows):
    with open(path + '.new', 'w', encoding='utf-8') as f: json.dump(rows, f, indent=1)
    os.replace(path + '.new', path)

def noter(rows, engine, scene):
    how = '' if ASKED == {'temperature': 0, 'effort': 'low'} or scene in ('start', 'gaps', 'families') else f", temperature {ASKED['temperature']:g}" + ('' if scene == 'thinking' else f", effort {ASKED['effort']}")
    def note(what, unit, value):
        rows.append({'engine': engine, 'scene': scene, 'what': what + how, 'unit': unit, 'value': value, 'at': time.strftime('%Y-%m-%d %H:%M')})
        print(f"  {engine}, {what}: {('yes' if value else 'NO') if isinstance(value, bool) else f'{value:,.2f} {unit}'}", flush=True)
    return note

def run(a):
    ASKED.update(temperature=a.temperature or 0, effort=a.effort)
    with open(a.config, encoding='utf-8') as f: config = json.load(f)
    unknown = [s for s in a.names if s not in SCENES]
    if unknown: raise SystemExit(f"no such scene: {', '.join(unknown)}. There are {', '.join(SCENES)}")
    engines = {k: v for k, v in config['engines'].items() if a.engine in (None, k)}
    if not engines: raise SystemExit(f'no engine called {a.engine} in {a.config}')
    rows, watch, failed = load(a.out), Watch(config, a.minutes, not a.no_card and smi('total') is not None), []
    try:
        for name, command in engines.items():
            print(f'\n== {name}', flush=True)
            try:
                before = processor(); time.sleep(3); busy = in_use(before, processor())
                if busy is not None:
                    noter(rows, name, 'start')('processor in use before the start', '%', busy)
                    if busy > 10: failed.append(f'{name}, processor busy before the start'); print('  OTHER PROGRAMS USE THE PROCESSOR: that can slow an engine down, so play this again when it is quiet', flush=True)
                served = Served(name, fill(command, config), watch, a.show, f'{a.out}.{name}.log')
                with served as e:
                    noter(rows, name, 'start')('ready after', 's', served.ready); e.chat([user('Say hello.')], 20, quiet=True)
                    for scene in a.names or [s for s in SCENES if s != 'thinking']:
                        print(f' {scene}', flush=True); some, before, began = [], processor(), time.time()
                        # A scene that broke off leaves no rows, since half of one would compare badly.
                        try: SCENES[scene](e, noter(some, name, scene), a.times); rows += some
                        except Stop: raise
                        except Exception as x: failed.append(f'{name}, {scene}'); print(f"  FAILED: {type(x).__name__}: {x} {x.read().decode(errors='replace')[:300] if isinstance(x, urllib.error.HTTPError) else ''}", flush=True)
                        share = in_use(before, processor())
                        if share is not None: noter(rows, name, 'start')(f'processor in use during {scene}, all programs', '%', share)
                        print(f"  {time.strftime('%H:%M:%S', time.localtime(began))} to {time.strftime('%H:%M:%S')}", flush=True); save(a.out, rows)
                        if served.run.poll() is not None: raise RuntimeError(f'{name} ended with {served.run.returncode}, see {served.log}')
                    if watch.peak:
                        noter(rows, name, 'start')('most of the card in use, other programs too', 'MiB', watch.peak)
                        least = (smi('total') or 0) - watch.peak
                        if least < 500: failed.append(f'{name}, card nearly full'); print(f'  ONLY {least} MiB WERE LEFT: this makes an engine many times slower, so do not use its speeds')
            except Stop: raise
            except Exception as x: failed.append(name); print(f'  FAILED: {type(x).__name__}: {x}', flush=True)
            save(a.out, rows)
    except Stop as x: failed.append('the rest'); print(f'\nSTOPPED: {x}. The scenes finished before that are kept.', flush=True)
    except KeyboardInterrupt: failed.append('the rest'); print('\nSTOPPED by hand. The scenes finished before that are kept.', flush=True)
    finally: watch.close()
    print(f"\n{'all scenes played' if not failed else 'NOT DONE: ' + '; '.join(failed)}"); return bool(failed)

def families(a):
    with open(a.config, encoding='utf-8') as f: config = json.load(f)
    rows, watch = load(a.out), Watch({}, a.minutes, False)
    try:
        for model in a.names:
            for name, command in config['families'].items():
                served = Served(name, fill(command, {**config, 'model': model}), watch, False, f'{a.out}.{name}.log')
                try:
                    with served as e: taken = e.post('/v1/completions', {'model': name, 'prompt': 'Hello', 'max_tokens': 1})['choices'][0] is not None
                except Stop as x: print(f'STOPPED: {x}'); return 1
                except (RuntimeError, OSError) as x: taken = False; print(f'    {x}')
                noter(rows, name, 'families')(f'runs {os.path.basename(model)}', 'yes', taken); save(a.out, rows)
    finally: watch.close()
    return 0

# ---- the table

def table(a):
    rows = [r for path in a.files for r in load(path)]; engines = list(dict.fromkeys(r['engine'] for r in rows)); found = {}
    for r in rows: found.setdefault((r['scene'], r['what'], r['unit']), {}).setdefault(r['engine'], []).append(r['value'])
    lines, out = [], []
    def middle(v): return statistics.median(v)
    for (scene, what, unit), by in found.items():
        cells = []
        for e in engines:
            v = by.get(e)
            if not v: cells.append('not played'); continue
            if unit in ('right', 'yes'): cells.append(f'{sum(v)} of {len(v)}' if unit == 'right' else 'yes' if all(v) else 'no'); out.append([scene, what, unit, e, sum(v) / len(v), min(v) * 1, max(v) * 1, len(v)]); continue
            m = middle(v); d = 0 if m >= 100 else 1 if m >= 10 else 2
            cells.append(f'{m:,.{d}f}' + (f' ({min(v):,.{d}f} to {max(v):,.{d}f})' if len(v) > 1 else '')); out.append([scene, what, unit, e, round(m, 4), round(min(v), 4), round(max(v), 4), len(v)])
        better = ''
        # The second engine to start finds the model file in memory already, so how long that took can't be compared.
        if len(engines) == 2 and all(by.get(e) for e in engines) and what != 'ready after' and unit != '%' and not what.startswith('tokens really read') and 'tokens written' not in what:
            x, y = (by[e] for e in engines)
            if unit in ('right', 'yes'): p, q = sum(x) / len(x), sum(y) / len(y); better = 'same' if p == q else engines[p < q]
            else:
                p, q = middle(x), middle(y)
                if unit != 'tokens/s': p, q = q, p # fewer seconds, MiB and tokens are better
                apart = max(p, q) / max(min(p, q), 1e-9)
                # Ranges that overlap, or 5% and less, don't show which one is better.
                apart_ranges = min(x) > max(y) or min(y) > max(x)
                better = 'same' if apart < 1.05 else 'not clear' if not apart_ranges else f'{engines[p < q]}, ' + (f'{apart:.1f} times' if apart >= 2 else f'{(apart - 1) * 100:.0f}%') + (' (played once)' if min(len(x), len(y)) == 1 else '')
        lines.append(f"| {what}{'' if unit in ('right', 'yes') else f', {unit}'} | {' | '.join(cells)} | {better} |")
    print('\n'.join([f"| | {' | '.join(engines)} | better |", '|---' * (len(engines) + 2) + '|', *lines]))
    print('\nMedian (lowest to highest). "Not clear": the ranges overlap. "Same": 5% apart or less.')
    if a.csv:
        with open(a.csv, 'w', newline='', encoding='utf-8') as f: csv.writer(f).writerows([['scene', 'what', 'unit', 'engine', 'median', 'lowest', 'highest', 'times'], *out])
    return 0

if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(errors='replace') # Windows consoles lack many letters
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = p.add_subparsers(dest='do', required=True)
    for name in ('run', 'families'):
        s = sub.add_parser(name); s.add_argument('config'); s.add_argument('out'); s.add_argument('names', nargs='*' if name == 'run' else '+'); s.add_argument('--minutes', type=float, default=14)
        if name == 'run': s.add_argument('--engine'); s.add_argument('--times', type=int, default=3); s.add_argument('--show', action='store_true'); s.add_argument('--no-card', action='store_true'); s.add_argument('--temperature', type=float, default=0); s.add_argument('--effort', default='low')
    s = sub.add_parser('table'); s.add_argument('files', nargs='+'); s.add_argument('--csv')
    def ended(*_): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, ended) # so that the server and the turn for the card are given up then too
    a = p.parse_args(); sys.exit({'run': run, 'families': families, 'table': table}[a.do](a))
