"""What tools/dropin.py and tools/usual.py share: starting a server, asking it, and giving the card back. Not run by itself. Standard library only.

On a computer with an NVIDIA card, the config has to name llama-swap (or say "llama_swap": null), so that nobody's model is pushed out:
nothing starts while a model is loaded there, and the run ends at once when one is asked for. If llama-swap asks for a key, put it in
LLAMA_SWAP_API_KEY. Where "turn_folder" names the folder by which other jobs on that computer take turns, nothing starts while it exists.
"""
import base64, http.client, json, os, random, socket, struct, subprocess, threading, time, urllib.error, urllib.request, zlib

QUIET = {'creationflags': 0x08000000} if os.name == 'nt' else {}
COLOURS = {'red': (220, 30, 30), 'blue': (30, 60, 220), 'green': (20, 150, 50), 'yellow': (245, 210, 20), 'black': (15, 15, 15), 'white': (250, 250, 250)}

class Stop(Exception): pass

# ---- the card, and the others who use it

def smi(what):
    """A number of the first card, in MiB, or nothing where there is none."""
    try: return int(subprocess.run(['nvidia-smi', f'--query-gpu=memory.{what}', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10, **QUIET).stdout.split()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired): return None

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

def image(data): return {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(data).decode()}}
def numbers(text): return text.replace(',', '').replace('.', ' ').replace('*', ' ').split()

# ---- running them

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

def save(path, rows):
    with open(path + '.new', 'w', encoding='utf-8') as f: json.dump(rows, f, indent=1)
    os.replace(path + '.new', path)
