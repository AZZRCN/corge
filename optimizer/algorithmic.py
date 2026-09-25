# optimizer/algorithmic.py
#
# 算法级识别与替换框架 —— 2026-09-25 用户扩展指令
#
# 定位（与 mutators.py 的差别）：
#   mutator  = 微架构级变换（文本局部、语义显然等价、闸门兜底即可）
#   algo rule= 算法级替换（语义模板：模式识别 -> 已知等价的更优算法形态）
#
# 诚实边界（回答用户"SAM go 数组能否由等待链推出"）：
#   等待链(wait_chain)能**诊断**"fail 指针遍历是 mem_carried 串行链、向量化非法、
#   每迭代付全延迟"——但它只能告诉你"这里慢、是串行链"，不能**推出** go 数组
#   这个等价构造。go[q][c]=沿 fail 链的第一个转移 是领域知识（Aho-Corasick/SAM
#   的确定性化），属于语义模板层。本框架把这类登记为 TEMPLATE（建议级，需人工
#   确认前提），而把可机械验证的等价（重复减法除法→硬件除、恒等查表→直索引、
#   逐位计数→POPCNT）登记为 AUTO（自动替换 + 闸门验证）。
#
# 用法：
#   report = suggest(src)          # 诊断报告：AUTO 命中(可直接换) / TEMPLATE 提示
#   new_src, desc = apply(src, rule_name)   # 仅 AUTO 规则；bytecmp 闸门在外层兜底

from __future__ import annotations
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple


@dataclass
class AlgoRule:
    name: str
    level: str                 # AUTO | TEMPLATE
    detect: Callable[[str], List[dict]]     # -> [ {hit 描述, span 等} ]
    rewrite: Optional[Callable[[str, dict], Tuple[str, str]]] = None  # 仅 AUTO
    note: str = ""
    gain_hint: str = ""        # 预期收益量级说明


RULES: List[AlgoRule] = []


def _rule(name, level, gain_hint="", note=""):
    def deco(fn_detect):
        def wrapper_detect(src):
            try:
                return fn_detect(src) or []
            except Exception:
                return []
        r = AlgoRule(name=name, level=level, detect=wrapper_detect, note=note,
                     gain_hint=gain_hint)
        RULES.append(r)
        return fn_detect
    return deco


def _rewrite_for(name):
    def deco(fn):
        for r in RULES:
            if r.name == name:
                r.rewrite = fn
        return fn
    return deco


# ---------------------------------------------------------------------------
# AUTO 规则 1：重复减法除法 → 硬件除
# while (a >= b) { a -= b; ++q; }   等价于   q = a / b; a = a % b
# 等待链视角：这是 O(quotient) 的串行 alu 链（每次迭代依赖上次的 a），
# 硬件除一条指令 15~19cy 封顶；当商大时收益无上限。
# ---------------------------------------------------------------------------
_SUBDIV_RE = re.compile(
    r"\bwhile\s*\(\s*([A-Za-z_]\w*)\s*>=\s*([A-Za-z_]\w*(?:\[[^\]]*\])?)\s*\)\s*\{"
    r"([^{}]*?\b\1\s*-=\s*\2\s*;[^{}]*?)(?:\b([A-Za-z_]\w*)\s*\+\+\s*;|\+\+\s*([A-Za-z_]\w*)\s*;)"
    r"[^{}]*?\}")


@_rule("sub_div", "AUTO", gain_hint="商为 q 时省 ~q 次迭代；下限 = 硬件除 15-19cy",
       note="重复减法除法 → a/b 与 a%b；需闸门验证（b=0 语义不同，被除数为 0 时两版均 q=0/r=0 等价）")
def _detect_subdiv(src: str) -> List[dict]:
    hits = []
    for m in _SUBDIV_RE.finditer(src):
        if "__deopt" in m.group(0) or "avx2_opt" in m.group(0):
            continue
        hits.append({"span": m.span(), "x": m.group(1), "y": m.group(2),
                     "q": m.group(4) or m.group(5), "text": m.group(0)[:80]})
    return hits


@_rewrite_for("sub_div")
def _rw_subdiv(src: str, hit: dict) -> Tuple[str, str]:
    s, e = hit["span"]
    x, y, q = hit["x"], hit["y"], hit["q"]
    repl = f"{q} = {x} / {y}; {x} %= {y};"
    return src[:s] + repl + src[e:], f"sub_div({x}/{y} -> 硬件除)"


# ---------------------------------------------------------------------------
# AUTO 规则 2：恒等查表 → 直索引（与 mutators.m_dealias_identity 同源，
# 这里是"用户自己写出恒等表"的场景；唯一化入口，避免双算子打架）
# pi = malloc(n); for q: pi[q]=q;  ...  a[pi[i]] ...   →  a[i]
# ---------------------------------------------------------------------------
_IDT_BUILD_RE = re.compile(
    r"for\s*\([^;]*?([A-Za-z_]\w*)\s*=\s*0\s*;[^;]*?;\s*[^)]*?\)\s*\{?\s*\1\s*\[\s*\1\s*\]\s*=\s*\1\s*;?\s*\}?")


@_rule("identity_table", "AUTO", gain_hint="省 1 load/次访问；恢复向量化的地址流",
       note="建表 0..n-1 且只读 → 直索引；只读性检查与 m_dealias_identity 一致")
def _detect_idt(src: str) -> List[dict]:
    hits = []
    for m in _IDT_BUILD_RE.finditer(src):
        var = m.group(1)
        if "__deopt" in var:
            continue
        # 只读检查
        rest = src[:m.start()] + src[m.end():]
        if re.search(r"\b" + var + r"\s*\[[^\]]*\]\s*=[^=]", rest):
            continue
        n_use = len(re.findall(r"\b" + var + r"\s*\[\s*(\w+)\s*\]", rest))
        if n_use:
            hits.append({"span": m.span(), "var": var, "n_use": n_use})
    return hits


@_rewrite_for("identity_table")
def _rw_idt(src: str, hit: dict) -> Tuple[str, str]:
    var = hit["var"]
    s, e = hit["span"]
    body = src[:s] + src[e:]
    body = re.sub(r"\b" + var + r"\s*\[\s*(\w+)\s*\]", r"\1", body)
    return body, f"identity_table({var}, {hit['n_use']} 处直索引)"


# ---------------------------------------------------------------------------
# AUTO 规则 3：逐位计数 → POPCNT（与 mutators.popcount_loop 同源，登记到
# 算法层是为了 suggest() 报告统一出口；rewrite 复用 mutator）
# ---------------------------------------------------------------------------
_BITCNT_RE = re.compile(
    r"while\s*\(\s*([A-Za-z_]\w*)\s*\)\s*\{[^{}]*?\b([A-Za-z_]\w*)\s*(?:\+=|=\s*\2\s*\+)\s*\1\s*&\s*1[^{}]*?\1\s*>>=?\s*1[^{}]*?\}")


@_rule("bit_count_loop", "AUTO", gain_hint="O(bits) 串行链 → 1 条 POPCNT（1cy）",
       note="while(x){c+=x&1;x>>=1;} → popcountll")
def _detect_bitcnt(src: str) -> List[dict]:
    return [{"span": m.span(), "x": m.group(1), "c": m.group(2)}
            for m in _BITCNT_RE.finditer(src)
            if "__deopt" not in m.group(0)]


@_rewrite_for("bit_count_loop")
def _rw_bitcnt(src: str, hit: dict) -> Tuple[str, str]:
    s, e = hit["span"]
    repl = f"{hit['c']} = __builtin_popcountll({hit['x']});"
    return src[:s] + repl + src[e:], f"bit_count_loop({hit['c']} += popcount({hit['x']}))"


# ---------------------------------------------------------------------------
# AUTO 规则 5：进位传播链 → carry-select（推测双算 + 选择）
# 形态：t = a[i] + b[i] + carry;  [X[i] = t % BASE;]  carry = t / BASE;
# （十进制大整数加法内核，BEST DEC 三题的 mem_carried 根源）
# 原理：进位加法中 carry_out ∈ {0,1}（limb<BASE 时 a+b+1 < 2*BASE），
#   预计算 carry=0 / carry=1 两路归一化（无链依赖，乱序并行），
#   链上只剩一次 cmov 选择：每迭代串行链 add(1)+mulhi(3)+shr(1)+add(1)≈6cy
#   → 1cy。正确性由 bytecmp 闸门实证兜底（若实际 carry>1 即对拍失败拒绝）。
# ---------------------------------------------------------------------------
_CARRY_SUM_RE = re.compile(
    r"\b([A-Za-z_]\w*)\s*=\s*([A-Za-z_]\w*)\s*\[\s*([A-Za-z_]\w*)\s*\]\s*\+\s*"
    r"([A-Za-z_]\w*)\s*\[\s*\3\s*\]\s*\+\s*([A-Za-z_]\w*)\s*;")


@_rule("carry_select01", "AUTO",
       gain_hint="进位链每迭代 ~8cy（加+常数除乘移）→ ~2cy（and+add）；VM 实测 1.08x（0.5x 变体已否决见 SKILL）",
       note="t=a[i]+b[i]+carry 且 carry=t/BASE：inc 形态（代数已最简，gcc 无法折叠/分支化）；bytecmp 兜底")
def _detect_carry01(src: str) -> List[dict]:
    hits = []
    for m in _CARRY_SUM_RE.finditer(src):
        t, an, iv, bn, cv = m.groups()
        if "__deopt" in t or "__cs" in t or "__cs" in cv:
            continue
        win = src[m.end():m.end() + 400]
        md = re.search(r"\b" + re.escape(cv) + r"\s*=\s*" + re.escape(t)
                       + r"\s*/\s*(\d+)(?:ULL|UL|u|ll|LL|l)?\s*;", win)
        if not md:
            continue
        base = md.group(1)
        # sum 与 div 之间只允许（可选）一个 X[i] = t % BASE; 存数语句
        between = win[:md.start()]
        ms = re.search(r"\b([A-Za-z_]\w*)\s*\[\s*" + re.escape(iv)
                       + r"\s*\]\s*=\s*" + re.escape(t) + r"\s*%\s*"
                       + re.escape(base) + r"(?:ULL|UL|u|ll|LL|l)?\s*;", between)
        if between.strip() and not (ms and ms.group(0).strip() == between.strip()):
            continue
        dst = ms.group(1) if ms else None
        s0 = m.start()
        pre = re.search(r"(?:const\s+)?(?:unsigned\s+|signed\s+)?"
                        r"(?:uint64_t|uint32_t|uint16_t|unsigned\s+long\s+long|"
                        r"unsigned|int|long\s+long|long|size_t)\s*$", src[:s0])
        if pre:
            s0 = pre.start()
        end = m.end() + md.end()
        hits.append({"span": (s0, end), "t": t, "a": an, "i": iv,
                     "b": bn, "carry": cv, "base": base, "dst": dst,
                     "text": m.group(0)[:60]})
    return hits


@_rewrite_for("carry_select01")
def _rw_carry01(src: str, hit: dict) -> Tuple[str, str]:
    s, e = hit["span"]
    an, bn, iv, cv, base = hit["a"], hit["b"], hit["i"], hit["carry"], hit["base"]
    # 铁律（2026-09-25 VM 实测×2 的教训）：
    # 1) 除法表达式内联进三目 -> gcc 编成分支，随机 carry 率 ~50% 预测炸裂（慢 2x）。
    # 2) 提升具名变量 + 三目纯值选择 -> gcc 仍会代数折叠回 t+=carry 串行除法链
    #    （反汇编证实：test/je/inc + 原链，慢 2x）。
    # 3) 唯一稳的是 inc 形态（代数已最简、无处可折叠）：
    #    carry_out = q0 + (carry & (r0==BASE-1))；链上只有 and+add = 2cy。
    lines = [
        f"{{ uint64_t __t0 = (uint64_t){an}[{iv}] + (uint64_t){bn}[{iv}];",
        f"  uint64_t __q0 = __t0 / {base};",
        f"  uint64_t __r0 = __t0 - __q0 * {base};",
        f"  uint64_t __inc = (uint64_t)(__r0 == {base} - 1);",
    ]
    if hit["dst"]:
        lines.append(f"  {hit['dst']}[{iv}] = __r0 + {cv} - (__inc & {cv}) * {base};")
    lines.append(f"  {cv} = __q0 + (__inc & {cv}); }}")
    repl = "\n  ".join(lines)
    return src[:s] + repl + src[e:], f"carry_select01({cv}∈{{0,1}} inc形态 2cy链, base={base})"



# ---------------------------------------------------------------------------
# AUTO 规则 4：前缀和串行扫描 → Hillis-Steele 分步并行扫描
# `for (iv=1; iv<n; ++iv) A[iv] += A[iv-1];`（mem_carried 串行链，每迭代付
# load+use 全延迟）→ log2(n) 轮，每轮 `A[i] += A[i-d]`（轮内无依赖、
# 反向序免双缓冲、gcc -O3 自动向量化）。
# 等价性：加法可交换可结合（u64 wrap 环安全），Hillis-Steele 是标准前缀扫描。
# 收益预判：n=4096 时串行 ~4096×5cy 依赖链 → 12 轮×向量化流 ~3-6x。
# ---------------------------------------------------------------------------
_PREFIX_RE = re.compile(
    r"for\s*\(\s*(?:size_t|int|long|unsigned\s+\w+|uint64_t)?\s*([A-Za-z_]\w*)\s*=\s*1\s*;\s*"
    r"\1\s*<\s*([A-Za-z_]\w*)\s*;\s*[^)]*?(?:\+\+\s*\1|\1\s*\+\+|\1\s*\+=\s*1|\1\s*=\s*\1\s*\+\s*1)\s*\)\s*"
    r"(?:\{\s*)?([A-Za-z_]\w*)\s*\[\s*\1\s*\]\s*\+=\s*\3\s*\[\s*\1\s*-\s*1\s*\]\s*;?")


@_rule("prefix_scan_hillis", "TEMPLATE",
       gain_hint="纸面 3-6x；VM 实测 0.11s vs 0.04s（n=4M 慢 2.75x，后期轮 stride 巨大访存失配）——仅 L1 内分块场景考虑",
       note="Hillis-Steele 并行扫描；VM 墙钟否决为 AUTO，降级 TEMPLATE（2026-09-25 实测）")
def _detect_prefix(src: str) -> List[dict]:
    hits = []
    for m in _PREFIX_RE.finditer(src):
        if "__deopt" in m.group(0) or "__hs" in m.group(0):
            continue
        hits.append({"span": m.span(), "iv": m.group(1), "ub": m.group(2),
                     "arr": m.group(3), "text": m.group(0)[:80]})
    return hits


@_rewrite_for("prefix_scan_hillis")
def _rw_prefix(src: str, hit: dict) -> Tuple[str, str]:
    s, e = hit["span"]
    arr, ub = hit["arr"], hit["ub"]
    new_loop = (
        f"for (size_t __d = 1; __d < ({ub}); __d <<= 1) {{\n"
        f"    for (size_t __i = ({ub}); __i-- > __d;) {arr}[__i] += {arr}[__i - __d];\n"
        f"  }}"
    )
    return src[:s] + new_loop + src[e:], f"prefix_scan_hillis({arr}, {ub})"


# 形态 2：`for (iv=1; iv<U; ++iv) A[iv] = A[iv-1] + EXPR;`（EXPR 不引用 A 自身）
# → 物化增量 pass + Hillis-Steele。等价性：加法可交换可结合；EXPR 只读其它数组。
_PREFIX_EXPR_RE = re.compile(
    r"for\s*\(\s*(?:size_t|int|long|unsigned\s+\w+|uint64_t)?\s*([A-Za-z_]\w*)\s*=\s*1\s*;\s*"
    r"\1\s*<\s*([A-Za-z_]\w*)\s*;\s*[^)]*?(?:\+\+\s*\1|\1\s*\+\+|\1\s*\+=\s*1|\1\s*=\s*\1\s*\+\s*1)\s*\)\s*"
    r"(?:\{\s*)?([A-Za-z_]\w*)\s*\[\s*\1\s*\]\s*=\s*\3\s*\[\s*\1\s*-\s*1\s*\]\s*\+\s*"
    r"([^;\n]+)\s*;?")


@_rule("prefix_scan_expr", "TEMPLATE",
       gain_hint="同 prefix_scan_hillis：VM 实测否决（n=4M 慢 2.75x）",
       note="A[i]=A[i-1]+E(i) → 物化增量 + Hillis-Steele；降级 TEMPLATE 待分块变体验证")
def _detect_prefix_expr(src: str) -> List[dict]:
    hits = []
    for m in _PREFIX_EXPR_RE.finditer(src):
        if "__deopt" in m.group(0) or "__d" in m.group(4) or "__i" in m.group(4):
            continue
        arr = m.group(3)
        expr = m.group(4)
        # 安全子集：EXPR 不得引用输出数组自身（引用自身需临时数组，暂不支持）
        if re.search(r"\b" + re.escape(arr) + r"\s*\[", expr):
            continue
        hits.append({"span": m.span(), "iv": m.group(1), "ub": m.group(2),
                     "arr": arr, "expr": expr, "text": m.group(0)[:80]})
    return hits


@_rewrite_for("prefix_scan_expr")
def _rw_prefix_expr(src: str, hit: dict) -> Tuple[str, str]:
    s, e = hit["span"]
    arr, ub, iv, expr = hit["arr"], hit["ub"], hit["iv"], hit["expr"]
    new_loop = (
        f"for (size_t {iv} = 1; {iv} < ({ub}); ++{iv}) {arr}[{iv}] = {expr};\n"
        f"  for (size_t __d = 1; __d < ({ub}); __d <<= 1) {{\n"
        f"    for (size_t __i = ({ub}); __i-- > __d;) {arr}[__i] += {arr}[__i - __d];\n"
        f"  }}"
    )
    return src[:s] + new_loop + src[e:], f"prefix_scan_expr({arr} = incl-prefix of {expr.strip()[:24]})"

# ---------------------------------------------------------------------------
# TEMPLATE 规则（建议级，不自动改写）登记
# ---------------------------------------------------------------------------
# 1. fail 指针链（SAM / AC 自动机）：等待链报告 mem_carried(p = fail[p]) +
#    load_use(p = go[p][c]) 时提示"可确定性化为 go 数组（牺牲内存换每步 1 load）"
# 2. 网格 DP（P1004 方格取数类）：双串行 DP 可滚动数组/对角线并行化 —— 需要领域
#    模板，等待链只能标出"dp[i][j] 依赖 dp[i-1][j-1] 的 mem_carried 链"。
TEMPLATE_SUGGESTIONS: List[dict] = [
    {"name": "eager_transition_table",
     "when": "wait_chain 出现 fail/go 指针追链（mem_carried + load_use 同名数组）",
     "action": "建议把 lazy fail 链确定性化为 go 数组：go[q][c] = go[fail[q]][c] 预计算；"
               "每查询从 O(fail 链长 × 延迟) 降为 1 load。内存 ×|Σ|，需领域确认后人工套用",
     "example": "SAM/AC 自动机（如洛谷 P3808/P3796 类模板题）"},
    {"name": "grid_dp_rolling",
     "when": "wait_chain 出现 dp[i][j] <- dp[i-1][*] 的 mem_carried",
     "action": "建议滚动数组/对角线分块：把二维存储携带链改写为按对角线无依赖批处理",
     "example": "洛谷 P1004 方格取数：双路径 DP 可按对角线层并行（对角线上格子互不依赖）"},
]




# ---------------------------------------------------------------------------
# TEMPLATE 检测器（detect-only，不改写）：给建议层提供真实结构识别
# ---------------------------------------------------------------------------
_FAIL_CHAIN_RE = re.compile(
    r"\b([A-Za-z_]\w*)\s*=\s*(?:fail|link|suflink|suf_link|nxt\w*)\s*\[\s*\1\s*\]")
_GRID_DP_RE = re.compile(
    r"\b(dp|f|g)\s*\[\s*(\w+)\s*\]\s*\[\s*(\w+)\s*\]")
_GRID_DP_PREV_RE = re.compile(
    r"\b(dp|f|g)\s*\[\s*(\w+)\s*-\s*1\s*\]")


def detect_fail_chain(src: str) -> List[dict]:
    """SAM/AC 自动机 fail 指针追链：p = fail[p] 形态（mem_carried 串行链）。"""
    return [{"var": m.group(1), "span": m.span(), "text": m.group(0)[:50]}
            for m in _FAIL_CHAIN_RE.finditer(src)
            if "__deopt" not in m.group(0)]


def detect_grid_dp(src: str) -> List[dict]:
    """网格 DP：dp[i][j] 且引用 dp[i-1]/dp[j-1]（存储携带，对角线可并行）。"""
    if not _GRID_DP_RE.search(src):
        return []
    return [{"arr": m.group(1), "span": m.span()}
            for m in _GRID_DP_PREV_RE.finditer(src)
            if "__deopt" not in m.group(0)]


# ---------------------------------------------------------------------------
# 对外出口
# ---------------------------------------------------------------------------
def suggest(src: str, wait_chain_report=None) -> dict:
    """诊断报告（不改源码）。AUTO 命中可直接 apply；TEMPLATE 是人工层提示。"""
    autos, templates = [], []
    for r in RULES:
        hits = r.detect(src)
        if hits:
            if r.level == "AUTO":
                autos.append({"rule": r.name, "n": len(hits), "gain": r.gain_hint,
                              "first": hits[0].get("text", "")[:60]})
            else:
                # TEMPLATE 级规则自带结构检测（如 VM 实测否决的降级规则）
                templates.append({"name": r.name, "action": r.gain_hint,
                                  "example": hits[0].get("text", "")[:50]})
    # TEMPLATE 提示：真实结构检测器 + 等待链交叉确认
    fail_hits = detect_fail_chain(src)
    grid_hits = detect_grid_dp(src)
    blocked = (wait_chain_report is None) or wait_chain_report.vec_blocked
    for t in TEMPLATE_SUGGESTIONS:
        if t["name"] == "eager_transition_table" and fail_hits:
            tt = dict(t)
            tt["evidence"] = f"fail 链 {fail_hits[0]['text']}（{len(fail_hits)} 处）"
            templates.append(tt)
        elif t["name"] == "grid_dp_rolling" and grid_hits:
            tt = dict(t)
            tt["evidence"] = f"{grid_hits[0]['arr']}[i-1] 携带（{len(grid_hits)} 处引用）"
            templates.append(tt)
    return {"auto": autos, "template": templates}


def apply(src: str, rule_name: str) -> Tuple[str, str]:
    """应用单条 AUTO 规则（第一处命中）。等价性由外层 bytecmp 闸门兜底。"""
    for r in RULES:
        if r.name == rule_name and r.rewrite:
            hits = r.detect(src)
            if hits:
                return r.rewrite(src, hits[0])
    return src, f"(rule {rule_name} 无命中)"


def apply_all(src: str, max_rounds: int = 4) -> Tuple[str, List[str]]:
    """迭代应用所有 AUTO 规则直到不动点（规则间可能级联）。"""
    descs = []
    for _ in range(max_rounds):
        changed = False
        for r in RULES:
            if not r.rewrite or r.level != "AUTO":
                # TEMPLATE 级规则（含 VM 实测否决后降级的规则）仅提示、不自动改写
                continue
            hits = r.detect(src)
            if hits:
                src, d = r.rewrite(src, hits[0])
                descs.append(d)
                changed = True
                break
        if not changed:
            break
    return src, descs


if __name__ == "__main__":
    demo = r'''
#include <cstdio>
#include <cstdint>
typedef uint64_t u64;
u64 slow_div(u64 a, u64 b) {
    u64 q = 0;
    while (a >= b) { a -= b; ++q; }
    return q * 10 + a;
}
u64 pop_slow(u64 x) {
    u64 c = 0;
    while (x) { c += x & 1; x >>= 1; }
    return c;
}
int main() {
    printf("%llu %llu\n", (unsigned long long)slow_div(1000003, 7),
           (unsigned long long)pop_slow(0xDEADBEEFCAFEBABEull));
    return 0;
}
'''
    rep = suggest(demo)
    print("AUTO 命中:", rep["auto"])
    fixed, descs = apply_all(demo)
    print("改写:", descs)
    # 编译+对拍
    import subprocess
    open(r"D:/avx2_opt/_algo_orig.cpp", "w", encoding="utf-8").write(demo)
    open(r"D:/avx2_opt/_algo_new.cpp", "w", encoding="utf-8").write(fixed)
    for tag, p in (("orig", r"D:/avx2_opt/_algo_orig.cpp"), ("new", r"D:/avx2_opt/_algo_new.cpp")):
        r = subprocess.run(["g++", "-O2", "-std=c++20", "-o", p[:-4] + ".exe", p],
                           capture_output=True, text=True)
        if r.returncode:
            print(tag, "编译FAIL", r.stderr[-200:])
        else:
            o = subprocess.run([p[:-4] + ".exe"], capture_output=True, text=True)
            print(tag, "输出:", o.stdout.strip())
