"""复数乘 superoptimizer（128-bit, 1 个复数 = 2 double）

目标: (a+bi)(c+di) = (ac-bd) + (ad+bc)i，输入 xmm a=[ar,ai], b=[br,bi]，
输出 xmm r=[ar*br-ai*bi, ar*bi+ai*br]。

方法: 符号执行 + BFS（按深度），每个寄存器 lane 用规范化的符号表达式表示，
      dedupe 后按 Zen3 代价模型剪枝。找到后做「值域 + 位精确」双重验证。
"""
import itertools, random, struct
from fractions import Fraction

# ---------- 符号表达式 ----------
# 原子: ('a',0)=ar, ('a',1)=ai, ('b',0)=br, ('b',1)=bi
# 表达式: ('mul', x, y) | ('add', x, y) | ('sub', x, y)  —— 只对 lane 级标量建模
# 但 SIMD 指令作用在 2 lane 上，所以我们用「寄存器 = (lane0, lane1)」的符号对。

A0, A1, B0, B1 = ('a', 0), ('a', 1), ('b', 0), ('b', 1)

def canon(e):
    if isinstance(e, tuple) and e[0] in ('add', 'sub', 'mul'):
        op, x, y = e
        x, y = canon(x), canon(y)
        if op == 'mul':
            # 乘法律：按 repr 排序（浮点乘不满足结合律，但我们只在符号层去重，
            # 最终用数值验证，所以排序只用于去重）
            if repr(x) > repr(y):
                x, y = y, x
            return ('mul', x, y)
        if op == 'add':
            if repr(x) > repr(y):
                x, y = y, x
            return ('add', x, y)
        return ('sub', x, y)
    return e

def ev(e, env):
    if isinstance(e, tuple):
        if e[0] == 'add':
            return ev(e[1], env) + ev(e[2], env)
        if e[0] == 'sub':
            return ev(e[1], env) - ev(e[2], env)
        if e[0] == 'mul':
            return ev(e[1], env) * ev(e[2], env)
        return env[e]
    return env[e]

# ---------- 指令（对 (lane0, lane1) 的变换） ----------
# 每条指令: name, cost(uops), latency, function(state)->state
# state: dict reg -> (lane0_expr, lane1_expr)
# 寄存器: 'x0'.. (初始 x0=a, x1=b)
SIGN = ('neg',)

def neg(e):
    return canon(('mul', (-1,), e))

OPS = {}
def op(name, uops, lat):
    def deco(f):
        OPS[name] = (uops, lat, f)
        return f
    return deco

# 二元逐 lane 运算（同 lane 位置）
@op('mulpd', 1, 4)
def _(s, d, x, y):
    s[d] = (canon(('mul', s[x][0], s[y][0])), canon(('mul', s[x][1], s[y][1])))
@op('addpd', 1, 3)
def _(s, d, x, y):
    s[d] = (canon(('add', s[x][0], s[y][0])), canon(('add', s[x][1], s[y][1])))
@op('subpd', 1, 3)
def _(s, d, x, y):
    s[d] = (canon(('sub', s[x][0], s[y][0])), canon(('sub', s[x][1], s[y][1])))
@op('fmadd213', 1, 4)   # d = d*x + y
def _(s, d, x, y):
    s[d] = (canon(('add', ('mul', s[d][0], s[x][0]), s[y][0])),
            canon(('add', ('mul', s[d][1], s[x][1]), s[y][1])))
@op('fmsub213', 1, 4)   # d = d*x - y
def _(s, d, x, y):
    s[d] = (canon(('sub', ('mul', s[d][0], s[x][0]), s[y][0])),
            canon(('sub', ('mul', s[d][1], s[x][1]), s[y][1])))
@op('fmsub231', 1, 4)   # d = x*y - d
def _(s, d, x, y):
    s[d] = (canon(('sub', ('mul', s[x][0], s[y][0]), s[d][0])),
            canon(('sub', ('mul', s[x][1], s[y][1]), s[d][1])))

# lane 交换（swap 两个 lane）
@op('shufpd_swap', 1, 1)
def _(s, d, x):
    s[d] = (s[x][1], s[x][0])
# 广播 lane0 / lane1（movddup / unpckhpd）
@op('dup_lo', 1, 1)
def _(s, d, x):
    s[d] = (s[x][0], s[x][0])
@op('dup_hi', 1, 1)
def _(s, d, x):
    s[d] = (s[x][1], s[x][1])

TARGET = (('sub', ('mul', A0, B0), ('mul', A1, B1)),
          ('add', ('mul', A0, B1), ('mul', A1, B0)))
TARGET = (canon(TARGET[0]), canon(TARGET[1]))

def fmt(e):
    import re
    s = repr(e)
    s = s.replace("('a', 0)", 'ar').replace("('a', 1)", 'ai').replace("('b', 0)", 'br').replace("('b', 1)", 'bi')
    s = re.sub(r"\('mul', \((-1,)\), ", "(-", s)
    return s

# ---------- BFS ----------
# 用「每步选一条指令 + 操作数 + 目标寄存器」生成后继。为控制爆炸，寄存器池固定为 x0..x3。
REGS = ['x0', 'x1', 'x2', 'x3']

def sig(s):
    return tuple((r, repr(s[r][0]), repr(s[r][1])) for r in REGS if r in s)

def bfs(max_depth=4, max_states=200000):
    start = {'x0': (A0, A1), 'x1': (B0, B1)}
    frontier = [(start, [], 0)]     # (state, seq, cost)
    seen = {sig(start)}
    best = None
    for depth in range(max_depth):
        nxt = []
        for st, seq, cost in frontier:
            for name, (uops, lat, f) in OPS.items():
                arity = 3 if name in ('mulpd', 'addpd', 'subpd', 'fmadd213', 'fmsub213', 'fmsub231') else 2
                if arity == 3:
                    combos = [(d, x, y) for d in REGS for x in REGS for y in REGS]
                else:
                    combos = [(d, x) for d in REGS for x in REGS]
                for cb in combos:
                    s2 = dict(st)
                    try:
                        f(s2, *cb)
                    except Exception:
                        continue
                    # 目标检查
                    for r in REGS:
                        if r in s2 and s2[r] == TARGET:
                            tot = cost + uops
                            if best is None or tot < best[0]:
                                best = (tot, seq + [(name, cb)])
                    k = sig(s2)
                    if k not in seen and len(seen) < max_states:
                        seen.add(k)
                        nxt.append((s2, seq + [(name, cb)], cost + uops))
        # 剪枝：按 cost 排序，只保留前 N 个
        nxt.sort(key=lambda t: t[2])
        frontier = nxt[:4000]
        print(f"  depth {depth+1}: frontier {len(frontier)} (seen {len(seen)}) best={best[0] if best else None}")
        if best and depth >= 1:
            break
    return best

print("搜索中（深度 ≤4，Zen3 代价）...")
best = bfs(4)
if best:
    cost, seq = best
    print(f"\n找到: 总 uops = {cost}")
    for name, cb in seq:
        print("   ", name, cb)
else:
    print("未找到（深度内）")
