#!/usr/bin/env python3
"""What the drafter's guesses would be worth if they were used in other ways.

  blama MODEL.gguf --drafter FILE.gguf --log-guesses LOG --temp 0 ...   notes what was weighed for every token
  python3 tools/guesses.py LOG...                                   plays rounds on those notes

A chain is what blama checks now: one guess for each place. A tree checks as many tokens, but spends some on
second choices where the drafter isn't sure. Both keep the longest path that the model really wrote.
"""
import heapq, math, struct, sys

TOP = 16


def load(path):
    data = open(path, "rb").read()
    words = struct.unpack(f"<{len(data) // 4}I", data)
    floats = struct.unpack(f"<{len(data) // 4}f", data)
    total, made = words[:2]
    ids, at, rounds = list(words[2 : 2 + total]), 2 + total, {}
    while at < len(words):
        start, last, n = words[at : at + 3]
        at += 3
        chosen, at = words[at : at + n], at + n
        places = []
        for i in range(n):
            likely, scores, at = words[at : at + TOP], floats[at + TOP : at + 2 * TOP], at + 2 * TOP
            rows = []
            for _ in range(TOP if i else 1):
                rows.append([s + p for s, p in zip(scores, floats[at : at + TOP])])
                at += TOP
            places.append((likely, rows))
        assert ids[start] == last, "a round doesn't belong to this text"
        path, row = [], 0
        for likely, rows in places:
            row = max(range(TOP), key=lambda c: rows[row][c])
            path.append(likely[row])
        assert sum(a != b for a, b in zip(path, chosen)) == 0, "these scores don't lead to blama's choice"
        rounds[start] = places
    return ids, made, rounds


def shares(row, heat):
    top = max(row)
    e = [math.exp((v - top) / heat) for v in row]
    return [v / sum(e) for v in e]


def chain(places, truth, size):
    row, right = 0, 0
    for likely, rows in places[:size]:
        row = max(range(TOP), key=lambda c: rows[row][c])
        if right >= len(truth) or likely[row] != truth[right]:
            break
        right += 1
    return right


def tree(places, truth, size, heat, ways=TOP):
    """Takes the `size` tokens that are most likely to be reached, by the drafter's own chances."""
    heap, tick, taken = [], 0, set()

    def offer(depth, row, chance, path):
        nonlocal tick
        if depth < len(places):
            p = shares(places[depth][1][row], heat)
            for c in sorted(range(TOP), key=lambda c: -p[c])[:ways]:
                tick += 1
                heapq.heappush(heap, (-chance * p[c], tick, depth, c, path + (places[depth][0][c],)))

    offer(0, 0, 1.0, ())
    while heap and len(taken) < size:
        less, _, depth, c, path = heapq.heappop(heap)
        taken.add(path)
        offer(depth + 1, c, -less, path)
    right = 0
    while right < len(truth) and tuple(truth[: right + 1]) in taken:
        right += 1
    return right


def play(ids, made, rounds, way):
    at, count, last = len(ids) - made, 0, len(ids) - 1
    first = at
    while at < last and at in rounds:
        at += way(rounds[at], ids[at + 1 :]) + 1
        count += 1
    return (min(at, last) - first) / max(count, 1), count


def main():
    logs = [(p, *load(p)) for p in sys.argv[1:]]
    if not logs:
        sys.exit(__doc__)
    ways = [(f"chain of {n}", lambda p, t, n=n: chain(p, t, n)) for n in (7, 15)]
    for heat in (0.7, 1.0, 1.5, 2.0):
        ways.append((f"tree of 15, heat {heat}", lambda p, t, h=heat: tree(p, t, 15, h)))
    ways.append(("tree of 15, 2 ways each", lambda p, t: tree(p, t, 15, 1.0, 2)))
    ways.append(("tree of 31, heat 1.0", lambda p, t: tree(p, t, 31, 1.0)))
    for path, ids, made, rounds in logs:
        print(f"{path}: {len(ids)} tokens, {made} written, {len(rounds)} noted")
        for name, way in ways:
            each, count = play(ids, made, rounds, way)
            print(f"  {name:26} {each:5.2f} tokens a round, {count} rounds")
        # Where the chain goes wrong, which choice would have been right.
        ranks = {}
        for at, places in rounds.items():
            truth = ids[at + 1 :]
            right = chain(places, truth, 15)
            if right >= min(len(places), len(truth)):
                continue
            likely, rows = places[right]
            row = places[right - 1][0].index(truth[right - 1]) if right else 0
            order = sorted(range(TOP), key=lambda c: -rows[row][c])
            rank = next((i + 1 for i, c in enumerate(order) if likely[c] == truth[right]), 0)
            ranks[rank] = ranks.get(rank, 0) + 1
        all_ = max(sum(ranks.values()), 1)
        print("  right choice where the chain fails: " + ", ".join(f"{'none of 16' if r == 0 else 'number ' + str(r)} {n * 100 // all_}%" for r, n in sorted(ranks.items(), key=lambda x: -x[1])[:6]))


main()
