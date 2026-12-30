#!/usr/bin/env python3
"""Times several builds of blama with a drafter, using guess_race.py from claude/drafter-shared-draw, and compares them with the first.

usage: python time_drafters.py GUESS_RACE.py MODEL.gguf DRAFTER.gguf OUTFOLDER main=main.exe draw=draw.exe less=less.exe both=both.exe

Part 1, temperature 0: every build with 15 and up to 31 guesses, in order and then in the reverse order; replies are compared with main's.
Part 2, temperature 1: the same with other seeds each pass. Texts differ from build to build there, so tokens a round is the steadier number.
Stops if the file OUTFOLDER/STOP appears (looked for between servers). Finished servers are kept and skipped if it is started again.
"""
import json, math, pathlib, re, statistics, subprocess, sys

race, model, drafter, out, *builds = sys.argv[1:]
out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
builds = dict(b.split('=', 1) for b in builds)
LINE = re.compile(r'^\s+(\S.*?)\s+(\d+) tokens,\s+([\d.]+) tok/s,\s+([\d.]+) ms a round,\s+([\d.]+) tokens a round, (\d+) of (\d+) guesses')


def run(name, guesses, heat, turns, number):
    log, text = out / f'{name}-{guesses}-t{heat}-{number}.log', out / f'{name}-{guesses}-t{heat}-{number}.txt'
    if not (log.exists() and 'finished' in log.read_text(encoding='utf-8')):
        if (out / 'STOP').exists():
            sys.exit('stopped, because of the STOP file')
        r = subprocess.run([sys.executable, race, builds[name], model, drafter, '--guesses', guesses, '--temperature', str(heat), '--times', str(turns),
                            '--seed', str(1 + number * turns), '--save', str(text)], capture_output=True, text=True, encoding='utf-8')
        if r.returncode:
            sys.exit(f'{name} failed:\n{r.stdout}\n{r.stderr}')
        log.write_text(r.stdout + 'finished\n', encoding='utf-8')
    rows = []
    for line in log.read_text(encoding='utf-8').splitlines():
        if m := LINE.match(line):
            n, right = int(m[2]), int(m[6])
            rows.append((m[1], n, n / float(m[3]), max(n - right, 1)))
    return rows, text.read_text(encoding='utf-8')


def replies(text):
    parts = re.split(r'^===== (.*?), --guesses \S+, time (\d+)\n', text, flags=re.M)
    return {(parts[i], parts[i + 1]): parts[i + 2].strip() for i in range(1, len(parts), 3)}


for heat, turns in ((0, 1), (1.0, 3)):
    ways = [(b, g) for b in builds for g in ('15', '31')]
    got, said = {w: [] for w in ways}, {}
    for number, order in enumerate((ways, ways[::-1])):
        for w in order:
            rows, text = run(*w, heat, turns, number)
            got[w] += rows
            said.setdefault(w, []).append(replies(text))
            print(f'temperature {heat}, pass {number + 1}: {w[0]} with {w[1]} done', flush=True)
    first = ways[0]
    print(f'\ntemperature {heat}, against {first[0]} with {first[1]} guesses (mean over kinds of text, give or take one standard error over them)')
    kinds = sorted({r[0] for r in got[first]})

    def rate(w, kind, what):
        rows = [r for r in got[w] if r[0] == kind]
        return sum(r[1] for r in rows) / sum(r[what] for r in rows)
    for w in ways:
        cells = []
        for what in (2, 3):
            d = [math.log(rate(w, k, what) / rate(first, k, what)) for k in kinds]
            cells.append(f'{100 * (math.exp(statistics.mean(d)) - 1):+5.1f}% ({100 * statistics.stdev(d) / math.sqrt(len(d)):.1f})')
        speed, per = [math.exp(statistics.mean(math.log(rate(w, k, what)) for k in kinds)) for what in (2, 3)]
        same = ''
        if heat == 0:
            pairs = [(a[k], b[k]) for a, b in zip(said[w], said[first]) for k in a]
            same = f', {sum(a == b for a, b in pairs)} of {len(pairs)} replies the same'
        print(f'  {w[0]:6} {w[1]}: {speed:6.1f} tok/s {cells[0]}, {per:5.2f} tokens a round {cells[1]}{same}')
    print(flush=True)
