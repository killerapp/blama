#!/usr/bin/env python3
"""Checks blama d873cd3's two options on a card, quality before speed: --round body and --light-drafter.

usage: python check_ideas.py BLAMA.exe MODEL.gguf DRAFTER.gguf REPO TEXTS OUT GSM8K.jsonl [STEP ...]

REPO is a checkout of d873cd3 (for tools/guess_race.py), TEXTS a folder with code.txt, doc.txt, readme.txt and reference.md, GSM8K.jsonl lines with
"question" and "answer". Steps, in this order unless some are named: judge, replies, gsm, reading, drafter. Each writes OUT/STEP*.txt, and a finished
one is skipped if it is started again. A file OUT/STOP ends it before the next blama. If a chat arrives, end this and the blama it started.
"""
import json, pathlib, re, subprocess, sys, time, urllib.request, urllib.error

blama, model, drafter, repo, texts, out, gsm, *steps = sys.argv[1:]
repo, texts, out = pathlib.Path(repo), pathlib.Path(texts), pathlib.Path(out)
out.mkdir(parents=True, exist_ok=True)
PORT = 18241


def go():
    if (out / 'STOP').exists():
        sys.exit('stopped, because of the STOP file')


def command(name, args):
    """Runs a program once and keeps all it prints."""
    file = out / f'{name}.txt'
    if file.exists():
        return file.read_text(encoding='utf-8')
    go()
    r = subprocess.run(args, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if r.returncode:
        sys.exit(f'{name} failed ({r.returncode}):\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}')
    file.write_text(r.stdout + '\n' + r.stderr, encoding='utf-8')
    return r.stdout + '\n' + r.stderr


class Server:
    def __init__(self, name, *more):
        go()
        self.log = open(out / f'server-{name}.log', 'wb')
        self.p = subprocess.Popen([blama, model, '--serve', str(PORT), '--cuda', '--ctx', '16384', *more], stdout=self.log, stderr=self.log)
        for _ in range(600):
            if self.p.poll() is not None:
                sys.exit(f'server {name} did not start, see its log')
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=2).close()
                return
            except (urllib.error.URLError, OSError):
                time.sleep(0.5)
        sys.exit(f'server {name} did not answer')

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.p.terminate()
        self.p.wait()
        self.log.close()

    def ask(self, text, tokens):
        body = {'model': 'blama', 'messages': [{'role': 'user', 'content': text}], 'max_tokens': tokens, 'temperature': 0, 'seed': 1, 'reasoning_effort': 'low'}
        q = urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
        with urllib.request.urlopen(q, timeout=900) as r:
            a = json.load(r)
        return a['choices'][0]['message'].get('content') or '', a['timings']


# (name, options): plain, the coarser body, and the lighter drafter.
WAYS = {'auto': ['--drafter', drafter], 'body': ['--drafter', drafter, '--round', 'body'], 'light': ['--drafter', drafter, '--light-drafter', 'whole,blends']}


def long_asks():
    """Prompts longer than one batch of 1,024 tokens, so that --round body has something to do."""
    doc, code, guide = [(texts / f).read_text(encoding='utf-8') for f in ('doc.txt', 'code.txt', 'reference.md')]
    return [
        f'{guide[:14000]}\n\nAccording to this text, which options change how blama rounds, and what does each cost?', f'{code[:14000]}\n\nExplain what this code does, function by function.',
        f'{doc[:16000]}\n\nSummarize this in five sentences.', f'{doc[8000:26000]}\n\nList the ten most important facts in this text.',
        f'{guide[10000:30000]}\n\nWrite a table of every number of milliseconds in this text and what it measures.', f'{code[6000:20000]}\n\nFind possible bugs in this code and suggest fixes.',
        f'{guide[4000:12000]}\n\nTranslate the first three paragraphs into German.', f'{doc[:9000]}\n\nWhat would a careful reader criticize about this text?',
    ]


def judge():
    args = [blama, model, '--cuda', '--ctx', '8192', '--round', 'body']
    for f in ('code.txt', 'doc.txt', 'readme.txt', 'reference.md'):
        args += ['--judge', str(texts / f)]
    print(command('judge', args), flush=True)


def replies():
    """Temperature 0: how many replies are the same to the letter. Different words aren't wrong by themselves."""
    said = {}
    for way in ('auto', 'body', 'light', 'auto again'):
        file = out / f'replies-{way.replace(" ", "-")}.json'
        if not file.exists():
            with Server(f'replies-{way.replace(" ", "-")}', *WAYS[way.split()[0]]) as s:
                s.ask('Say hello.', 16)
                file.write_text(json.dumps([s.ask(q, 300) for q in long_asks()], indent=1), encoding='utf-8')
        said[way] = json.loads(file.read_text(encoding='utf-8'))
    for way in ('auto again', 'body', 'light'):
        same = sum(a[0] == b[0] for a, b in zip(said['auto'], said[way]))
        print(f'replies: {way}: {same} of {len(said["auto"])} the same as auto', flush=True)


def number(text):
    found = re.findall(r'-?\d[\d,]*(?:\.\d+)?', text)
    return float(found[-1].replace(',', '')) if found else None


def gsm8k():
    """100 questions after some 2,300 tokens of other text: a short prompt has no body that --round body could change."""
    rows = [json.loads(x) for x in pathlib.Path(gsm).read_text(encoding='utf-8').splitlines() if x.strip()][:100]
    before = (texts / 'doc.txt').read_text(encoding='utf-8')
    right = {}
    for way in ('auto', 'body', 'light'):
        file = out / f'gsm-{way}.json'
        if not file.exists():
            got = []
            with Server(f'gsm-{way}', *WAYS[way]) as s:
                for i, r in enumerate(rows):
                    # Another beginning each time, or the server would only read the first one's body.
                    start = i * 97
                    reply, _ = s.ask(f'{before[start:start + 10000]}\n\nThat text has nothing to do with this question. {r["question"]}\n\nThink it through, and end with the number alone on the last line.', 1500)
                    got.append((number(reply), number(str(r['answer']).split('####')[-1]), reply))
            file.write_text(json.dumps(got, indent=1), encoding='utf-8')
        right[way] = [a is not None and abs(a - b) < 1e-6 for a, b, _ in json.loads(file.read_text(encoding='utf-8'))]
    for way, r in right.items():
        lost = sum(a and not b for a, b in zip(right['auto'], r))
        won = sum(b and not a for a, b in zip(right['auto'], r))
        print(f'gsm8k after a long text: {way}: {sum(r)} of {len(r)} right (against auto: {lost} lost, {won} won)', flush=True)


def reading():
    """Reading speed, by the server's own clock. Each prompt begins elsewhere, so that nothing of it was read before."""
    words = ((texts / 'reference.md').read_text(encoding='utf-8') + (texts / 'doc.txt').read_text(encoding='utf-8')) * 2
    took = {}
    for turn in range(3):
        for way in ('auto', 'body') if turn % 2 == 0 else ('body', 'auto'):
            file = out / f'reading-{way}-{turn}.json'
            if not file.exists():
                with Server(f'reading-{way}-{turn}', *WAYS[way]) as s:
                    s.ask(words[50:9000], 4)
                    got = []
                    for size, chars in (('4k', 15500), ('12k', 46000)):
                        for n in range(4):
                            t = s.ask(words[(1000 if size == '4k' else 1900) + n * 1777:][:chars], 1)[1]
                            got.append((f'{size} {n}', t['prompt_n'], t['prompt_ms']))
                file.write_text(json.dumps(got), encoding='utf-8')
            for what, n, ms in json.loads(file.read_text(encoding='utf-8')):
                took.setdefault((what, n), {}).setdefault(way, []).append(ms)
    for (what, n), t in took.items():
        a, b = (sorted(t[w])[len(t[w]) // 2] for w in ('auto', 'body'))
        print(f'reading {what}, {n} tokens: auto {a:.0f} ms, body {b:.0f} ms, {100 * (a / b - 1):+.1f}% speed; all {t}', flush=True)


def lighter():
    race = [sys.executable, str(repo / 'tools' / 'guess_race.py'), blama, model, drafter, '--guesses', '15', '--times', '1']
    for turn in range(2):
        ways = {'none': [], 'whole': ['--light-drafter', 'whole'], 'both': ['--light-drafter', 'whole,blends']}
        for way in list(ways) if turn == 0 else list(ways)[::-1]:
            print(f'--- drafter {way} {turn}\n' + command(f'drafter-{way}-{turn}', [*race, '--save', str(out / f'drafter-{way}-{turn}-said.txt'), '--', '--cuda', '--ctx', '16384', *ways[way]]), flush=True)


ALL = {'judge': judge, 'replies': replies, 'gsm': gsm8k, 'reading': reading, 'drafter': lighter}
for step in steps or ALL:
    ALL[step]()
