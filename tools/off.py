"""How far two files written with --dump are apart: python off.py A.bin B.bin WIDTH, with WIDTH numbers a token (6656 for Glimmer). Standard library only."""
import array, math, sys
a, b = array.array('f'), array.array('f')
for x, f in ((a, sys.argv[1]), (b, sys.argv[2])): x.frombytes(open(f, 'rb').read())
w = int(sys.argv[3]); assert len(a) == len(b) and len(a) % w == 0, (len(a), len(b))
cos, sizes, offs = [], 0.0, 0.0
for t in range(0, len(a), w):
    x, y = a[t:t + w], b[t:t + w]
    xx, yy, xy = sum(p * p for p in x), sum(p * p for p in y), sum(p * q for p, q in zip(x, y))
    cos.append(xy / math.sqrt(xx * yy)); sizes += xx; offs += xx + yy - 2 * xy
cos.sort()
print(f'{len(cos)} tokens; difference {math.sqrt(offs / sizes) * 100:.2f}% of their size; likeness (1 is the same) least {cos[0]:.5f}, a hundredth of them below {cos[len(cos) // 100]:.5f}, half below {cos[len(cos) // 2]:.5f}')
