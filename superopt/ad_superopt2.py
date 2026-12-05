# -*- coding: utf-8 -*-
"""Bounded superoptimizer (structural Pareto, cross-arch) for
"4-digit group (0..9999) -> 4 ASCII bytes" packed in a u32.

Metrics per candidate (NO absolute Zen3 claims -- VM is Intel, judge is Zen3):
  uops     : structural count
  chain    : dependency-chain length (serial ops on the critical path)
  shuffles : number of shuffle-class ops (shuffle port is a bottleneck on both)

Instruction set includes a table LOAD (1 uop, class 'load') -- the current implementation.
Exhaustive to depth 3 with numpy vectorisation, full-domain validation over all 10000 inputs.
"""
import numpy as np

N = 10000
X = np.arange(N, dtype=np.int64)
DIG = ((X // 1000 % 10 + 48) | ((X // 100 % 10 + 48) << 8) |
       ((X // 10 % 10 + 48) << 16) | ((X % 10 + 48) << 24)).astype(np.int64)
MASK = 0xFFFFFFFF

# (name, uops, chain, shuffles, fn(array) -> array)
OPS = []
# table load of 4 ASCII bytes for one 4-digit group (what the current code does)
OPS.append(("load4", 1, 4, 0, lambda a: DIG[a]))            # latency 4, but 1 uop
for m in (5243, 26215, 52429, 8389, 13107, 6554, 1311, 20972, 10486, 205, 655, 2621, 42034,
          104858, 209715, 335544, 419430, 524288, 838861, 1677722, 3355443, 6710886):
    OPS.append(("mulhi%d" % m, 3, 3, 0, lambda a, m=m: ((a * m) >> 16) & MASK))
for s in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 19, 21, 24, 27):
    OPS.append(("shr%d" % s, 1, 1, 0, lambda a, s=s: (a >> s) & MASK))
    OPS.append(("shl%d" % s, 1, 1, 0, lambda a, s=s: (a << s) & MASK))
for c in (10, 100, 1000, 10000, 48, 0x30303030, 0x3030, 0x30, 0x0F0F0F0F, 0x00FF00FF, 0x0000FFFF):
    OPS.append(("mul%d" % c, 1, 3, 0, lambda a, c=c: (a * c) & MASK))
    OPS.append(("add%d" % c, 1, 1, 0, lambda a, c=c: (a + c) & MASK))
    OPS.append(("and%d" % c, 1, 1, 0, lambda a, c=c: a & c))
    OPS.append(("or%d" % c, 1, 1, 0, lambda a, c=c: a | c))
    OPS.append(("sub%d" % c, 1, 1, 0, lambda a, c=c: (a - c) & MASK))

BUDGET_UOPS = 10
MAXDEPTH = 3

found = []


def rec(seq, cur, uops, chain, shuf):
    if np.array_equal(cur, DIG):
        found.append((uops, chain, shuf, len(seq), " -> ".join(seq)))
        return
    if len(seq) >= MAXDEPTH or uops > BUDGET_UOPS:
        return
    for name, u, ch, sh, fn in OPS:
        if uops + u > BUDGET_UOPS:
            continue
        try:
            nxt = fn(cur)
        except Exception:
            continue
        rec(seq + [name], nxt, uops + u, chain + ch, shuf + sh)


rec([], X.copy(), 0, 0, 0)
found.sort()
print("exact solutions found:", len(found))
for f in found[:12]:
    print("  uops=%2d chain=%2d shuf=%d depth=%d : %s" % f)
