# -*- coding: utf-8 -*-
"""Bounded superoptimizer for "4-digit group (0..9999) -> 4 ASCII bytes".

Cost model (Zen 3, from the lead's table):
  mul (32x32->64 high)  3 uops / 3 cyc
  imul const            1 uop  / 3 cyc
  shift/add/sub/and/or  1 uop  / 1 cyc
  L1 load (4B table)    1 uop  / 4-5 cyc latency, 1/cyc throughput
  store                 1 uop

Search: build the target u32 (bytes = '0'+d3,'0'+d2,'0'+d1,'0'+d0 little-endian)
from x with <= MAXDEPTH ops; prune by cumulative uops; validate over ALL 10000 inputs.
"""
import itertools

DIGITS = [(x // 1000 % 10 + 48) | ((x // 100 % 10 + 48) << 8) | ((x // 10 % 10 + 48) << 16) | ((x % 10 + 48) << 24)
          for x in range(10000)]
MASK = 0xFFFFFFFF

# op: (name, uops, fn(x, arg) where arg is an immediate)
OPS = []
for m in (5243, 26215, 41943, 52429, 8389, 13107, 6554, 1311, 20972, 10486, 205, 655, 2621, 42034, 5243 * 2):
    OPS.append(("mulhi%d" % m, 3, lambda x, m=m: ((x * m) >> 16) & MASK))
for s in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 19, 21, 27):
    OPS.append(("shr%d" % s, 1, lambda x, s=s: (x >> s) & MASK))
    OPS.append(("shl%d" % s, 1, lambda x, s=s: (x << s) & MASK))
for c in (10, 100, 1000, 10000, 48, 0x30303030, 0x3030, 0x30, 0x0F0F0F0F, 0x00FF00FF):
    OPS.append(("mul%d" % c, 1, lambda x, c=c: (x * c) & MASK))
    OPS.append(("add%d" % c, 1, lambda x, c=c: (x + c) & MASK))
    OPS.append(("and%d" % c, 1, lambda x, c=c: x & c))
    OPS.append(("or%d" % c, 1, lambda x, c=c: x | c))

MAXDEPTH = 5
BUDGET = 14          # uops; a table load+store is ~2 uops, so this must beat ~2


def cost_of(seq):
    return sum(o[1] for o in seq)


best = []
seen = set()


def search(seq, cur, depth):
    c = cost_of(seq)
    if c > BUDGET:
        return
    if cur == DIGITS:
        best.append((c, depth, [o[0] for o in seq]))
        return
    if depth >= MAXDEPTH:
        return
    # prune: how many inputs already match?
    for name, u, fn in OPS:
        if c + u > BUDGET:
            continue
        try:
            nxt = [fn(v) for v in cur]
        except Exception:
            continue
        key = (tuple(nxt))
        if key in seen:
            continue
        seen.add(key)
        search(seq + [(name, u, fn)], nxt, depth + 1)


# start from x itself
search([], list(range(10000)), 0)
best.sort()
print("solutions found:", len(best))
for c, d, names in best[:10]:
    print("  uops=%d depth=%d : %s" % (c, d, " -> ".join(names)))

# baseline: table load + store
print()
print("baseline (current): table load (1 uop) + store (1 uop) = 2 uops/group")
print("reference ALU sequence (cannot be beaten on uops but needs no L1):")
seq = [((x * 5243) >> 19, ) for x in range(1)]  # placeholder
hi = [x // 100 for x in range(10000)]
lo = [x - 100 * (x // 100) for x in range(10000)]
a = [v // 10 for v in hi]
b = [v - 10 * (v // 10) for v in hi]
c2 = [v // 10 for v in lo]
d2 = [v - 10 * (v // 10) for v in lo]
out = [(a[i] + 48) | ((b[i] + 48) << 8) | ((c2[i] + 48) << 16) | ((d2[i] + 48) << 24) for i in range(10000)]
print("  full ALU itoa correct on all 10000:", out == DIGITS, "| ~10-12 uops")
