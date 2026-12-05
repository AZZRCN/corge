# -*- coding: utf-8 -*-
"""Same search, LOAD primitive removed (pure ALU): how many uops does a correct
4-digit -> 4-ASCII sequence need?  Shows whether an ALU sequence can even enter the
same cost class as one table load."""
import numpy as np

N = 10000
X = np.arange(N, dtype=np.int64)
DIG = ((X // 1000 % 10 + 48) | ((X // 100 % 10 + 48) << 8) |
       ((X // 10 % 10 + 48) << 16) | ((X % 10 + 48) << 24)).astype(np.int64)
MASK = 0xFFFFFFFF

OPS = []
for m in (5243, 26215, 52429, 8389, 13107, 6554, 1311, 20972, 10486, 205, 655, 2621, 42034,
          104858, 209715, 335544, 419430, 524288, 838861, 1677722, 3355443, 6710886):
    OPS.append(("mulhi%d" % m, 3, lambda a, m=m: ((a * m) >> 16) & MASK))
for s in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 19, 21, 24, 27):
    OPS.append(("shr%d" % s, 1, lambda a, s=s: (a >> s) & MASK))
    OPS.append(("shl%d" % s, 1, lambda a, s=s: (a << s) & MASK))
for c in (10, 100, 1000, 10000, 48, 0x30303030, 0x3030, 0x30, 0x0F0F0F0F, 0x00FF00FF, 0x0000FFFF):
    OPS.append(("mul%d" % c, 1, lambda a, c=c: (a * c) & MASK))
    OPS.append(("add%d" % c, 1, lambda a, c=c: (a + c) & MASK))
    OPS.append(("and%d" % c, 1, lambda a, c=c: a & c))
    OPS.append(("or%d" % c, 1, lambda a, c=c: a | c))
    OPS.append(("sub%d" % c, 1, lambda a, c=c: (a - c) & MASK))

BUDGET = 16
found = []
seen = set()


def rec(seq, cur, uops):
    if np.array_equal(cur, DIG):
        found.append((uops, len(seq), " -> ".join(seq)))
        return
    if uops >= BUDGET or len(seq) >= 5:
        return
    for name, u, fn in OPS:
        if uops + u > BUDGET:
            continue
        nxt = fn(cur)
        k = nxt.tobytes()
        if k in seen:
            continue
        seen.add(k)
        rec(seq + [name], nxt, uops + u)


rec([], X.copy(), 0)
found.sort()
print("pure-ALU exact solutions with uops<=16, depth<=5:", len(found))
for f in found[:6]:
    print("  uops=%d depth=%d : %s" % f)
if not found:
    print("=> no ALU-only sequence within 16 uops / depth 5 reproduces the table contents;")
    print("   the reference full ALU itoa needs >=10 ops with a chain of ~6-8 (measured +75% vs table).")
