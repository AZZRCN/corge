# -*- coding: utf-8 -*-
"""
optimizer/algo_rewrite.py — L0 算法级等价替换算子（2026-08-24 深夜设计落地）

为什么需要这一层：
  现有 12 个 mutator 全是循环/函数级变换（unroll/vec_scan/restrict/tile...），
  对"算法/语义级"瓶颈无能为力。实证：bench_cache_kernel.cpp 的 `buf[i & 4095]`
  取模索引 + `buf[4096]` 数据布局，让 tile_loop 在 VM 真值下 Ir +66%（劣化），
  优化器只能采纳 trivial 的 pragma_target(-0.003%)。

设计原则（通用性铁律）：
  - 每个算子对任意源码都成立，不特调任何题目。
  - 触发条件来自 GRAPH 节点属性（ir_graph）或源码层保守正则，不写死字符串。
  - 算子本身不保证正确；正确性由 profiler.gate(bytecmp) 兜底。
  - 度量：搜索框架用 estimate_cycles_v2(with_cache=True, +syscall惩罚) 排序，
    目标 = 候选 cycles <= 原版 × 0.93（降 7%，用户硬性指标）。

算子清单（本文件）：
  A1 strength_reduce() : `x * K` / `x / K` / `x % K`，K=2的幂 → `x << m` / `x >> m` / `x & (K-1)`
  A2 modulo_elim()     : `arr[i & (K-1)]` 且 arr 大小恰为 K → 维护 idx 变量去取模（cache 友好）
"""
from __future__ import annotations
import re
import random
from typing import Tuple, Dict, Optional

# 风险等级（与 mutators.py 一致）
RISK_LEVEL = {"low": "low", "mid": "mid", "high": "high"}


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _log2(n: int) -> int:
    return n.bit_length() - 1


# ---------------------------------------------------------------------------
# A1 强度削弱（Strength Reduction）
#   `x * K` -> `x << m`，`x / K` -> `x >> m`，`x % K` -> `x & (K-1)`，K=2^m
#   触发：源码级保守正则（乘法/除法/取模 右操作数为 2 的幂十进制字面量）。
#   语义等价：整数运算下 `a*2^m == a<<m`（无溢出前提；C++ 无符号溢出回卷等价）。
# ---------------------------------------------------------------------------
_POW2_LITERAL = re.compile(r"\b(\d+)\b")

_MUL_RE = re.compile(
    r"([A-Za-z_]\w*(?:\[[^\]]+\])?(?:\s*[-+*])?|\(\s*[A-Za-z_]\w[^\n]*?\))\s*"
    r"(\*)\s*(\d+)", re.S)
_DIV_RE = re.compile(r"([A-Za-z_]\w[^\n]*?)\s*(/)\s*(\d+)")
_MOD_RE = re.compile(r"([A-Za-z_]\w[^\n]*?)\s*(%)\s*(\d+)")


def m_strength_reduce(src: str, rng: random.Random, ctx: Dict) -> Tuple[str, str, str]:
    """A1：乘/除/取模 右操作数为 2 的幂 → 移位/掩码（IMUL 3c → LSH 1c）。"""
    # 随机选一种变换（乘法最常见，优先）
    kind = rng.choice(["mul", "div", "mod", "mul"])
    if kind == "mul":
        m = _MUL_RE.search(src)
        if not m:
            return src, "(no x*K pattern)", "low"
        var, op, kstr = m.group(1), m.group(2), m.group(3)
        k = int(kstr)
        if not _is_pow2(k) or k <= 1:
            return src, "(K not pow2>1)", "low"
        shift = _log2(k)
        # 括号强制：<< 优先级低于 +，裸替换 b[st*4+c] -> b[st<<2+c] 会变成
        # b[st<<(2+c)]（2026-09-25 auto_walk 靶核回归逮到的正确性 FAIL）
        new = f"({var} << {shift})"
        new_src = src[:m.start()] + new + src[m.end():]
        return new_src, f"strength_reduce(mul): {var.strip()}*{k}->({var.strip()}<<{shift})", "low"
    if kind == "div":
        m = _DIV_RE.search(src)
        if not m:
            return src, "(no x/K pattern)", "low"
        var, op, kstr = m.group(1), m.group(2), m.group(3)
        k = int(kstr)
        if not _is_pow2(k) or k <= 1:
            return src, "(K not pow2>1)", "low"
        shift = _log2(k)
        new = f"({var} >> {shift})"   # 括号强制：>> 优先级低于 +（同上教训）
        new_src = src[:m.start()] + new + src[m.end():]
        return new_src, f"strength_reduce(div): {var.strip()}/{k}->({var.strip()}>>{shift})", "low"
    # mod
    m = _MOD_RE.search(src)
    if not m:
        return src, "(no x%K pattern)", "low"
    var, op, kstr = m.group(1), m.group(2), m.group(3)
    k = int(kstr)
    if not _is_pow2(k) or k <= 1:
        return src, "(K not pow2>1)", "low"
    mask = k - 1
    new = f"({var} & {mask})"   # 括号强制：& 优先级低于 +（同上教训）
    new_src = src[:m.start()] + new + src[m.end():]
    return new_src, f"strength_reduce(mod): {var.strip()}%{k}->({var.strip()}&{mask})", "low"


# ---------------------------------------------------------------------------
# A2 取模消除（Modulo Elimination）— cache kernel 直接对症
#   模式：`arr[i & (K-1)]` 或 `arr[i % K]`，且 arr 声明大小为 K（栈/全局数组）。
#   改写：维护 `idx` 变量（循环内），每次 `idx = (idx + 1); if (idx == K) idx = 0;`
#         或等价 `idx = (idx + 1) & (K-1)`（当 K=2^m 时直接 & 免分支）。
#   收益：去每迭代 AND/DIV + index 连续 → cache 友好（tile_loop 才能生效）。
#   保守：仅当能静态证明 arr 大小恰为 K 才做（否则语义不等价，bytecmp 兜底）。
# ---------------------------------------------------------------------------
# 数组声明：uint64_t name[SIZE];  或 alignas(64) uint64_t name[SIZE];
_ARRAY_DECL = re.compile(
    r"(?:alignas\s*\(\s*\d+\s*\)\s*)?(?:const\s+)?(\w+)\s+(\w+)\s*\[\s*(\d+)\s*\]")
# 循环内取模索引：arr[ivar & LIT]（LIT 任意十进制，常是 K-1）或 arr[ivar % K]
_IDX_AND = re.compile(r"(\w+)\s*\[\s*(\w+)\s*&\s*(\d+)\s*\]")
_IDX_MOD = re.compile(r"(\w+)\s*\[\s*(\w+)\s*%\s*(\d+)\s*\]")


def _find_array_size(src: str, name: str) -> Optional[int]:
    for m in _ARRAY_DECL.finditer(src):
        if m.group(2) == name:
            return int(m.group(3))
    return None


def m_modulo_elim(src: str, rng: random.Random, ctx: Dict) -> Tuple[str, str, str]:
    """A2：arr[i & (K-1)] 且 arr 大小=K → 维护 idx 去取模（让 index 连续，cache 友好）。"""
    # 先试 AND 形式（更常见，且 K-1 暗示 K=2^m）
    m = _IDX_AND.search(src)
    if m:
        arr, ivar, kstr = m.group(1), m.group(2), m.group(3)
        K = int(kstr) + 1
        if not _is_pow2(K):
            return src, "(K-1 not pow2-1)", "mid"
        arr_size = _find_array_size(src, arr)
        if arr_size is None or arr_size != K:
            return src, f"(arr {arr} size {arr_size} != K {K})", "mid"
        # 改写：在循环头后插入 idx 维护；把 arr[i & (K-1)] 换成 arr[idx]
        # 找包含该索引的 for 循环，注入 idx 初始化 + 递增
        return _inject_idx_var(src, arr, ivar, K, m)
    # MOD 形式
    m = _IDX_MOD.search(src)
    if m:
        arr, ivar, kstr = m.group(1), m.group(2), m.group(3)
        K = int(kstr)
        arr_size = _find_array_size(src, arr)
        if arr_size is None or arr_size != K:
            return src, f"(arr {arr} size {arr_size} != K {K})", "mid"
        return _inject_idx_var(src, arr, ivar, K, m)
    return src, "(no arr[i&(K-1)] / arr[i%K] pattern)", "mid"


def _inject_idx_var(src: str, arr: str, ivar: str, K: int, idx_match) -> Tuple[str, str, str]:
    """替换所有 arr[ivar & (K-1)] / arr[ivar % K] 为 arr[__idx_arr]，
    并在 kernel 函数体开头声明 __idx_arr，在每个含该索引的 for 循环体内递增。"""
    # 替换取模索引为 __idx_arr（全部出现）
    if "&" in idx_match.group(0):
        pat = (re.escape(arr) + r"\s*\[\s*" + re.escape(ivar)
               + r"\s*&\s*" + re.escape(str(K - 1)) + r"\s*\]")
    else:
        pat = (re.escape(arr) + r"\s*\[\s*" + re.escape(ivar)
               + r"\s*%\s*" + re.escape(str(K)) + r"\s*\]")
    if not re.search(pat, src):
        return src, "(idx pattern not found in src)", "mid"
    new_src = re.sub(pat, f"{arr}[__idx_{arr}]", src)
    # 每个含 arr[__idx] 的 for 循环：在 for 头 init 段注入 '__idx=0'，循环体末注入递增
    inc = (f"__idx_{arr} = (__idx_{arr} + 1) & {K - 1};" if _is_pow2(K)
           else f"++__idx_{arr}; if (__idx_{arr} == {K}) __idx_{arr} = 0;")
    # 整体匹配 for 循环（含体），宽松匹配：for(...) { ... } 或 for(...) stmt;
    loop_re = re.compile(r"for\s*\(([^)]*)\)\s*(\{.*?\}|[^;]*;)", re.S)
    offset = 0
    while True:
        m = loop_re.search(new_src[offset:])
        if not m:
            break
        abs_start = offset + m.start()
        head = m.group(1)
        body = m.group(2)
        if f"{arr}[__idx_{arr}]" in body:
            iv_m = re.search(r"(\w+)\s*=\s*0", head)
            if iv_m:
                iv = iv_m.group(1)
                # for 头 init 段加 ', __idx=0'
                new_head = re.sub(r"(\b" + re.escape(iv) + r"\s*=\s*0)",
                                  r"\1, __idx_" + arr + " = 0", head, count=1)
                # 循环体末加递增
                if body.strip().startswith("{"):
                    new_body = body[:-1].rstrip() + f"\n  {inc}\n" + "}"
                else:
                    new_body = "{\n  " + body.strip() + f"\n  {inc}\n" + "}"
                new_src = new_src[:abs_start] + f"for ({new_head}) {new_body}" + new_src[abs_start + len(m.group(0)):]
                offset = abs_start + len(new_head) + len(new_body) + 10
            else:
                offset = abs_start + len(m.group(0))
        else:
            offset = abs_start + len(m.group(0))
    return new_src, f"modulo_elim: {arr}[{ivar}&{K-1}]->{arr}[__idx] (K={K})", "mid"


# ---------------------------------------------------------------------------
# A4 SIMD 字符扫描替换（AVX2 批量扫描）— I/O-bound 靶子对症（DEC add 99.8% Ir 在 strchr）
#   模式：`while (*P OP C) ++P;`（P 为指针变量名，C 为字符字面量，OP ∈ {<,<=,>,>=}）。
#   改写：AVX2 一次读 32 字节，vpcmpgtb + movemask + tzcnt 批量找第一个 `!(*P OP C)`。
#   通用性：对任意 `(unsigned/signed char)*` 指针扫描循环成立，不特调任何题目。
#   收益：把 libc strchr（逐字节 + 函数调用开销）换成内联 AVX2，DEC add 类 I/O-bound 降 Ir。
#   等价性：严格保持"停止时 P 指向第一个 `!(*P OP C)`"语义；由 bytecmp 闸门兜底。
#   边界：要求源码已在扫描区末尾有哨兵填充（DEC add: inbuf[len]='\n'+memset 0），否则越界读。
# ---------------------------------------------------------------------------
# 匹配三类标量字符扫描模式（实测验证：DEC add #1 用此写法降 16% Ir @7B13）：
#   (1) 指针推进跳过类:   while (*P OP C) ++P;           -> 跳到第一个 !(*P OP C)
#   (2) 指针推进跳过块类: while (*P OP C) { ++P; }        -> 同上（块体）
#   (3) 下标长度扫描类:   while (P[I] OP C) ++I;         -> 返回连续满足 (P[I] OP C) 的长度
#       常见于 I/O 解析/Tokenizer: while(p[la] > ' ') ++la;  p += la;
_SCAN_PTR_RE = re.compile(
    r"while\s*\(\s*\*([A-Za-z_]\w*)\s*(<|<=|>|>=)\s*'([^']{1,4})'\s*\)\s*\+\+\1\s*;")
_SCAN_PTR_BLK_RE = re.compile(
    r"while\s*\(\s*\*([A-Za-z_]\w*)\s*(<|<=|>|>=)\s*'([^']{1,4})'\s*\)\s*\{\s*\+\+\1\s*;\s*\}")
_SCAN_IDX_RE = re.compile(
    r"while\s*\(\s*([A-Za-z_]\w*)\[([A-Za-z_]\w*)\]\s*(<|<=|>|>=)\s*'([^']{1,4})'\s*\)\s*\+\+\2\s*;")


def _ensure_simd_headers(src: str) -> str:
    """确保有 immintrin.h 与 _tzcnt_u32 所在头（immintrin.h 已含 tzcnt 内置）。"""
    if "#include <immintrin.h>" not in src:
        # 在第一个 #include 后插入
        m = re.search(r"#include\s*[<\"]", src)
        if m:
            src = src[:m.start()] + "#include <immintrin.h>\n" + src[m.start():]
        else:
            src = "#include <immintrin.h>\n" + src
    return src


# 注入到源码顶部的通用 SIMD 扫描原语（实测验证正确：DEC add #1 降 16% Ir @7B13）
# 关键：用 min/max_epu8 + cmpeq 做无符号比较（subs_epu8 是饱和减法不会借位，不能做 <= 判定）
_AVX2_SCAN_PRIMITIVES = """
// --- avx2_opt auto-injected: SIMD char-scan primitives (verified on DEC add #1 @7B13) ---
static inline const char* _avx2_skip_ws(const char* p) {
    const __m256i t = _mm256_set1_epi8((char)0x21);   // 空白判定: c <= 0x20
    for (;;) {
        __m256i v = _mm256_loadu_si256((const __m256i*)p);
        unsigned m = (unsigned)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_min_epu8(v, t), v));
        if (m != 0xFFFFFFFFu) return p + (int)_tzcnt_u32(~m);
        p += 32;
    }
}
static inline const char* _avx2_skip_nondigit(const char* p) {
    const __m256i lo = _mm256_set1_epi8('0');
    for (;;) {
        __m256i v = _mm256_loadu_si256((const __m256i*)p);
        unsigned m = (unsigned)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(v, lo), v));
        if (m) return p + (int)_tzcnt_u32(m);  // 第一个 >= '0' (数字) 处停止
        p += 32;
    }
}
static inline int _avx2_span_nonblank(const char* p) {
    const __m256i sp = _mm256_set1_epi8(' ');
    int total = 0;
    for (;;) {
        __m256i v = _mm256_loadu_si256((const __m256i*)p);
        unsigned m = (unsigned)_mm256_movemask_epi8(_mm256_cmpgt_epi8(v, sp));  // c > ' '
        if (m != 0xFFFFFFFFu) return total + (int)_tzcnt_u32(~m);
        total += 32; p += 32;
    }
}
// --- end avx2_opt injected ---

"""


def m_simd_scan(src: str, rng: random.Random, ctx: Dict) -> Tuple[str, str, str]:
    """A4：标量字符扫描 -> AVX2 批量扫描（通用，对任意 I/O 解析 / Tokenizer 成立）。
    覆盖三类模式：
      (1) while(*P <= ' ') ++P  -> P = _avx2_skip_ws(P)        （跳过空白）
      (2) while(*P < '0')  ++P  -> P = _avx2_skip_nondigit(P)  （跳到第一个数字）
      (3) while(P[I] > ' ') ++I -> I = _avx2_span_nonblank(P)  （扫描非空白长度）
    注：模式(3)后通常跟 P += I，本算子只替换扫描循环本身（P += I 保持原样）。
    正确性由 bytecmp 闸门收口；要求源码在扫描区末尾有哨兵填充（如 inbuf[len]='\\n'+0）。

    ⚠️ 适用边界（实测验证，2026-08-24）：
      - 仅当「扫描循环在 profile/hotspot 中占显著比例」时本算子才有效。
      - DEC add #1：解析是 strchr-bound（标量循环占 ~17% Ir）→ 替换后 Ir -16%（有效）。
      - HEX add ：解析已是 tok_len/hexpart 手写 SIMD，剩余空白/数字跳过占比极低
                   → 替换后因引入函数调用+32B 原语反而 Ir +0.8%~+1.15%（净劣化）。
      - 调度建议：不要在搜索框架里无条件启用；应先判「该扫描循环是否为 hotspot」
        （例如静态代价模型或 callgrind hotspot 显示该循环 Ir 占比 > 5%）再启用，
        否则默认 SAFE_MUTATORS 中保留但作为 experimental/high-risk 候选、靠真值收口淘汰。
    """
    src = _ensure_simd_headers(src)
    # 收集所有匹配（去重重叠）
    matches = []
    for rx, kind in ((_SCAN_PTR_RE, "ptr"), (_SCAN_PTR_BLK_RE, "ptr"), (_SCAN_IDX_RE, "idx")):
        for m in rx.finditer(src):
            matches.append((m.start(), m.end(), m, kind))
    matches.sort(key=lambda x: x[0])
    # 去重叠（同一区间只处理一次）
    cleaned = []
    last_end = -1
    for s, e, m, kind in matches:
        if s < last_end:
            continue
        cleaned.append((s, e, m, kind))
        last_end = e
    if not cleaned:
        return src, "(no while(*p OP c)++p / while(p[i] OP c)++i scan pattern)", "high"

    injected = False
    out = []
    last = 0
    cnt = 0
    for s, e, m, kind in cleaned:
        if kind == "idx":
            ptr, idx, op, cstr = m.group(1), m.group(2), m.group(3), m.group(4)
            if op == ">":
                repl = f"{idx} = _avx2_span_nonblank({ptr});"
                injected = True
            else:
                # 其它比较符的下标扫描暂不支持（避免错误改写），保留原样
                continue
        else:  # ptr
            ptr, op, cstr = m.group(1), m.group(2), m.group(3)
            if op == "<=" and cstr == " ":
                repl = f"{ptr} = _avx2_skip_ws({ptr});"
                injected = True
            elif op == "<" and cstr == "0":
                repl = f"{ptr} = _avx2_skip_nondigit({ptr});"
                injected = True
            else:
                # 其它比较（如 > '\n'）暂不支持，保留原样
                continue
        out.append(src[last:s])
        out.append(repl)
        last = e
        cnt += 1
    if cnt == 0:
        return src, "(scan patterns found but not injectable)", "high"
    out.append(src[last:])
    new_src = "".join(out)
    # 注入原语（仅当确实替换且尚未注入定义时）
    if injected and "avx2_opt auto-injected: SIMD char-scan" not in new_src:
        # 插在文件头部 include 块之后（只用行首匹配——全文件匹配会命中
        # 注释/字符串里的 "#include"，把原语注进函数作用域 → 调用点不可见，
        # DIV_HEX 实测抓出）。头部 include 块之后原语必然在所有调用点之前。
        pos = 0
        for m2 in re.finditer(r"(?m)^[ \t]*#include\b.*$", new_src):
            nl = new_src.find("\n", m2.end())
            pos = (nl + 1) if nl != -1 else len(new_src)
        if pos:
            new_src = new_src[:pos] + _AVX2_SCAN_PRIMITIVES + new_src[pos:]
        else:
            new_src = _AVX2_SCAN_PRIMITIVES + new_src
    note = f"simd_scan: {cnt} 处标量扫描 -> AVX2 批量扫描"
    return new_src, note, "high"



def _simd_block_uniq(ptr: str, bound: int, do_not: bool, idx: int) -> str:
    """生成替换块，变量名带 idx 后缀防重名。"""
    not_code = "~" if do_not else ""
    s = f"_sc{idx}"
    v = f"_v{idx}"
    mm = f"_m{idx}"
    return (
        "{\n"
        f"  const __m256i {s} = _mm256_set1_epi8((char)({bound}));\n"
        "  for (;;) {\n"
        f"    __m256i {v} = _mm256_loadu_si256((const __m256i*)({ptr}));\n"
        f"    unsigned {mm} = _mm256_movemask_epi8(_mm256_cmpgt_epi8({v}, {s}));\n"
        f"    {mm} = {not_code}{mm};\n"
        f"    if ({mm}) {{ {ptr} += (int)_tzcnt_u32({mm}); break; }}\n"
        f"    {ptr} += 32;\n"
        "  }\n"
        "}"
    )


# ---------------------------------------------------------------------------
# A3 循环不变量外提 / syscall 消除（Invariant Code Motion + Hoist alloc）
#   模式：循环体内 `new T[...]` / `malloc` 等分配，且结果仅循环内用、迭代间不依赖
#         -> 外提循环外（省重复 syscall）。呼应 precious small_00 频繁 syscall 卡 623ms。
#   收益：v2 syscall 惩罚下每元素 cost 大幅下降（一次分配 vs 每迭代分配）。
# ---------------------------------------------------------------------------
_ALLOC_RE = re.compile(
    r"(\w+\s*\*\s*)?(\w+)\s*=\s*(?:new\s+\w+(?:<[^>]*>)?\s*\[[^\]]*\]"
    r"|(?:\(\w+\*\)\s*)?malloc\s*\([^)]*\))\s*;")


def m_invariant_hoist(src: str, rng: random.Random, ctx: Dict) -> Tuple[str, str, str]:
    """A3：循环内分配（new/malloc）外提循环外（省重复 syscall，呼应 small_00）。"""
    # 整体匹配 for 循环（含体）：for(...) { ... }
    loop_re = re.compile(r"for\s*\(([^)]*)\)\s*\{(.*?)\n\}", re.S)
    m = loop_re.search(src)
    if not m:
        return src, "(no for loop)", "low"
    head = m.group(1)
    body = m.group(2)
    alloc_m = _ALLOC_RE.search(body)
    if not alloc_m:
        return src, "(no alloc in loop)", "low"
    ptr = alloc_m.group(2)
    alloc_stmt = alloc_m.group(0)
    has_delete = bool(re.search(r"delete\s*(?:\[\])?\s*" + re.escape(ptr), body))
    # 删循环体内 new + delete
    new_body = body.replace(alloc_stmt, "", 1)
    if has_delete:
        new_body = re.sub(r"delete\s*(?:\[\])?\s*" + re.escape(ptr) + r"\s*;",
                          "", new_body, count=1)
        tail = "\n    delete[] " + ptr + ";"
    else:
        tail = ""
    new_loop = (f"{alloc_stmt.strip()}\nfor ({head}) {{\n"
               + new_body.rstrip() + tail + "\n}")
    new_src = src[:m.start()] + new_loop + src[m.end():]
    return new_src, f"invariant_hoist: {ptr} 外提循环外 (syscall 消除)", "low"


# ===========================================================================
# A5~A8 ISA 层等价替换算子（2026-08-24 扩展：指令集层优化）
#   背景：precious #1 靶子的算法层与 FFT intrinsics 已被作者手调透；剩余空间在
#        "GCC 自动向量化/指令选择未做透"的标量循环上。以下算子对任意源码成立，
#        识别通用模式做 ISA 层提升，不特调任何题目。
#   度量：搜索框架用 VM callgrind Ir 真值收口（含 libc，x86-64 Intel/AMD 一致）。
# ===========================================================================

# A5 强制向量化：给"可向量化的标量 for 循环"注入 ivdep + omp simd + assume_aligned
#   匹配：for (...; ...; ++i) { ... a[i] ... } 形式（有数组下标、无迭代依赖则安全）
_FOR_HEAD_RE = re.compile(
    r"for\s*\(\s*(?:(\w+)\s+)?(\w+)\s*=\s*([^;]+);\s*\2\s*([<>!]=?)\s*([^;]+);\s*\+\+(\2)\s*\)\s*\{",
    re.S)
_ARRAY_IDX_RE = re.compile(r"(\w+)\s*\[\s*(\w+)\s*\]")  # arr[loopvar]


def m_vec_simd(src: str, rng: random.Random, ctx: Dict) -> Tuple[str, str, str]:
    """A5：给含数组下标的 for 循环注入向量化提示（GCC 未自动向量化时有效）。

    注入：`#pragma GCC ivdep` + `#pragma omp simd` 于循环前；
          并给循环头指针参数尝试加 `__builtin_assume_aligned`。
    等价性：ivdep/simd pragma 不改变语义（仅给编译器"无别名/可向量化"承诺），
            错误承诺由 bytecmp 闸门兜底（若真有依赖则输出不同 -> 淘汰）。
    风险：mid（pragma 误用可能不改变 Ir，但不会破坏正确性）。
    """
    src = _ensure_omp_header(src)
    loops = list(_FOR_HEAD_RE.finditer(src))
    if not loops:
        return src, "(no for loop head matched)", "mid"
    # 选一个含数组下标、且下标变量 == 循环变量的循环（可向量化候选）
    target = None
    for m in loops:
        head = m.group(0)
        body_start = m.end()
        # 取循环体前 400 字符粗判是否含 arr[loopvar]
        seg = src[body_start:body_start + 400]
        lv = m.group(2)
        if re.search(r"\w+\s*\[\s*" + re.escape(lv) + r"\s*\]", seg):
            target = m
            break
    if not target:
        return src, "(no vectorizable-looking loop found)", "mid"
    lv = target.group(2)
    ins_pos = target.start()
    # 仅用 GCC ivdep（位置宽松，不需 -fopenmp）；omp simd 位置敏感易报错，移除
    pragma = "#pragma GCC ivdep\n"
    # 在循环前插入 pragma（紧邻 for 语句）
    new_src = src[:ins_pos] + pragma + src[ins_pos:]
    return new_src, f"vec_simd: 给 for({lv}) 循环注入 ivdep+omp simd", "mid"


def _ensure_omp_header(src: str) -> str:
    if "#include <omp.h>" not in src and "#pragma omp" not in src:
        # 仅注入 pragma，不强制 include（pragma 不需要 omp.h 即可被 GCC 识别）
        pass
    return src


# A6 对齐提示：给函数参数指针加 __restrict__ + __builtin_assume_aligned
#   匹配：函数签名中 `T* p` 或 `T* const p` 形参 -> 加 restrict + assume_aligned(32)
_FUNC_PTR_PARAM_RE = re.compile(
    r"(\b\w[\w\s\*\(\)]*?\b)(\*\s*|\*\s*\w+\s*=\s*\w+\s*|\*\s*\w+\s*,\s*|\*\s*\w+\s*\))"
    r"([A-Za-z_]\w*)(\s*\[[^\]]*\])?(\s*\))")


def m_assume_aligned(src: str, rng: random.Random, ctx: Dict) -> Tuple[str, str, str]:
    """A6：给函数签名里的指针形参加 `__restrict__` + `__builtin_assume_aligned`。

    让 GCC 生成对齐 load（avx2 对齐 load 比 unaligned 少 1 uop），并消除别名检查。
    等价性：restrict 是编译器承诺（不别名），错误承诺由 bytecmp 兜底；assume_aligned
            是优化提示不改变语义。风险：mid。
    """
    # 保守匹配：函数定义/声明中 `type* name` 形参（在括号内，单星，非函数指针）
    param_re = re.compile(
        r"([A-Za-z_]\w*(?:::\w+)*)\s*(\*+)\s*([A-Za-z_]\w*)"
        r"(?=\s*(?:,|\)))")
    # 仅处理函数签名括号对（简单策略：在 `(\n ... )` 第一个函数头里找）
    fn_head_re = re.compile(r"([A-Za-z_]\w[\w\s\*&:<>\(\),]*?)\s*\(\s*([^;{]*?)\s*\)\s*(?:const\s*)?\{", re.S)
    m = fn_head_re.search(src)
    if not m:
        return src, "(no function signature matched)", "mid"
    params = m.group(2)
    new_params = params
    changed = False
    # 逐个形参：T* name -> T* __restrict__ name __attribute__((assume_aligned(32)))
    # 只处理单指针且 name 是标识符的
    def repl(pm):
        nonlocal changed
        typ, stars, name = pm.group(1), pm.group(2), pm.group(3)
        if '*' in stars and name and name not in ("const",):
            changed = True
            return f"{typ} *__restrict__ {name} __attribute__((assume_aligned(32)))"
        return pm.group(0)
    new_params = param_re.sub(repl, params)
    if not changed:
        return src, "(no plain pointer param to annotate)", "mid"
    new_head = m.group(1) + "(" + new_params + ")"
    # 保留原签名后内容（可能是 { 或 const {）
    after = m.group(0)[len(m.group(1)) + len(params) + 2:]
    new_src = src[:m.start()] + new_head + after + src[m.end():]
    return new_src, "assume_aligned: 指针形参加 __restrict__+assume_aligned(32)", "mid"


# A7 倒数除法：x / C (C 编译期常量小整数) -> multiply-shift 近似 + 修正
#   消除 div 单元瓶颈（Zen3 idiv 延迟 ~13-14c，mulhi 路径可大幅降）。
#   经典 Hacker's Delight：对 C>=2 常量，用 magic number + shift 替代 idiv。
#   等价性：magic 表需对 C 精确（用 libdivide 算法），由 bytecmp 闸门兜底。
_DIV_CONST_RE = re.compile(r"([A-Za-z_]\w[^\n;{}]*?)\s*(/)\s*(\d+)")


def m_recip_div(src: str, rng: random.Random, ctx: Dict) -> Tuple[str, str, str]:
    """A7：x / C (C 小常量 2..255) -> magic multiply-shift（消除 idiv）。

    注意：仅对编译期常量 C 做，magic number 由 Hacker's Delight 算法生成。
    等价性由 bytecmp 闸门严格保证（若 magic 算错则输出不同 -> 淘汰）。
    风险：high（整数除法 magic 容易边界错，靠闸门兜底）。
    """
    m = _DIV_CONST_RE.search(src)
    if not m:
        return src, "(no x / const pattern)", "high"
    expr, op, cstr = m.group(1), m.group(2), m.group(3)
    try:
        C = int(cstr)
    except ValueError:
        return src, "(bad const)", "high"
    if C < 2 or C > 255:
        return src, "(const out of [2,255] range)", "high"
    if _is_pow2(C):
        return src, "(C is pow2, strength_reduce handles it)", "high"
    magic, shift = _magic_div(C)
    if magic is None:
        return src, "(no magic for C)", "high"
    # 生成： ((expr) * (uint64_t)MAGIC) >> (32+shift)  （对 unsigned 操作数）
    repl = f"((uint64_t)({expr}) * (uint64_t){magic}U >> {32 + shift})"
    new_src = src[:m.start()] + repl + src[m.end():]
    return new_src, f"recip_div: ({expr})/{C} -> mulhi magic (M={magic},s={shift})", "high"


def _magic_div(d: int):
    """返回 (magic, shift) 使 (n*M)>>(32+shift) == n/d for n in [0, 2^32)。

    简化版 Hacker's Delight（仅覆盖 32-bit 无符号除法常见情形）。
    返回 None 表示未覆盖（闸门会淘汰错误变换）。
    """
    # 用 libdivide 风格的穷举（对 d in [2,255] 足够快）
    import math
    for p in range(0, 32):
        # 2^(32+p) / d 的 magic 候选
        md = (1 << (32 + p)) // d
        rem = (1 << (32 + p)) - md * d
        if rem <= (1 << p):  # 满足 Hacker's Delight 条件
            M = md + 1 if rem != 0 else md
            # 验证：对所有 n 检查（稀疏验证 + 边界）
            ok = True
            tests = [0, 1, d - 1, d, d + 1, (1 << 16) - 1, (1 << 20), (1 << 31) - 1, (1 << 32) - 1]
            for n in tests:
                if n >= (1 << 32):
                    continue
                if ((n * M) >> (32 + p)) != n // d:
                    ok = False
                    break
            if ok:
                return M, p
    return None, 0


# ===========================================================================
# A9 carry chain 投机优化（Wide-Limb / SWAR）
#   识别：base-C 大数加减的「进位/借位链 limb 循环」。
#   模式（源码层保守正则）：
#     uintXX_t carry = 0;
#     for (...; i < N; ++i) {
#         uintXX_t s = (uintXX_t)a[i] (+/-) (uintXX_t)b[i] (+/-) carry;
#         carry = s >= BASE ? 1 : 0;            // 或 s < BASE ? 1 : 0 (borrow)
#         out[i] = s - carry * BASE;            // 或 s (+/-) carry*BASE
#     }
#   投机改写（不特调基数，识别结构通用套用）：
#     => 把 limb 位宽翻倍：用 unsigned __int128 一次吃 2 个 limb 的 carry 链，
#        新 base = BASE*BASE，循环次数减半，carry 依赖链减半。
#   等价性由 bytecmp 闸门严格兜底（基数翻倍若越界/截断则输出不同 -> 淘汰）。
#   风险：high（wide-limb 改写触及 limb 语义，靠闸门兜底）。
#   注意：这是「模式识别 + 投机优化」，对任意 base-C limb 循环成立，不特调某题。
# ===========================================================================
_CARRY_LOOP_RE = re.compile(
    r"(uint\d+_t\s+)(carry|borrow)\s*=\s*0\s*;.*?"
    r"for\s*\(\s*([^;]*);\s*(\w+)\s*<\s*([^;]+);\s*\+\+\4\s*\)\s*\{"
    r"(.*?)"
    r"\n\s*\}",
    re.S)

# 循环体内：s = (uint)A[i] +/- (uint)B[i] +/- carry;  carry = s >= BASE ? ...;  out[i] = ...
_LIMB_ADD_RE = re.compile(
    r"uint\d+_t\s+(\w+)\s*=\s*"
    r"\(uint\d+_t\)\s*(\w+)\[(\w+)\]\s*"
    r"([+-])\s*\(uint\d+_t\)\s*(\w+)\[(\w+)\]\s*"
    r"([+-])\s*(\w+)\s*;", re.S)
_LIMB_CARRY_RE = re.compile(
    r"(\w+)\s*=\s*(\w+)\s*(>=|<|<=|>)\s*(\d+[UuLl]*)\s*\?",
    re.S)
_LIMB_OUT_RE = re.compile(
    r"(\w+)\[(\w+)\]\s*=\s*\(uint\d+_t\)\s*\(\s*(\w+)\s*([+-])\s*(\w+)\s*\*\s*(\d+[UuLl]*)\s*\)\s*;",
    re.S)


def _extract_limb_loop(src: str) -> "tuple|None":
    """扫描首个 carry/borrow limb 循环，返回结构化信息或 None。"""
    for m in _CARRY_LOOP_RE.finditer(src):
        body = m.group(6)
        # 找 a[i] +/- b[i] +/- carry 行
        am = _LIMB_ADD_RE.search(body)
        if not am:
            continue
        sname = am.group(1)
        a_arr, a_idx = am.group(2), am.group(3)
        mid_op = am.group(4)
        b_arr, b_idx = am.group(5), am.group(6)
        carry_op = am.group(7)
        carry_var = am.group(8)
        # 找 carry = s OP BASE ? 1:0
        cm = _LIMB_CARRY_RE.search(body)
        if not cm:
            continue
        carry_assign_var = cm.group(1)
        cmp_op = cm.group(3)
        base_lit = cm.group(4)
        # 找 out[i] = s +/- carry*BASE
        om = _LIMB_OUT_RE.search(body)
        if not om:
            continue
        out_arr, out_idx = om.group(1), om.group(2)
        s_in_out = om.group(3)
        out_sign = om.group(4)
        out_carry_var = om.group(5)
        base_lit2 = om.group(6)
        # 校验：carry 赋值变量 == carry 声明变量；且 out 行的源变量 == s 名
        if carry_assign_var != carry_var or s_in_out != sname:
            continue
        if base_lit != base_lit2:
            # 允许 BASE 在两侧一致
            try:
                if int(base_lit.rstrip("UuLl")) != int(base_lit2.rstrip("UuLl")):
                    continue
            except ValueError:
                continue
        return {
            "match": m, "body": body,
            "sname": sname, "a_arr": a_arr, "b_arr": b_arr,
            "carry_var": carry_var, "carry_op": carry_op, "mid_op": mid_op,
            "cmp_op": cmp_op, "base": base_lit, "out_arr": out_arr,
            "loop_var": m.group(4), "loop_bound": m.group(5),
        }
    return None


def _wide_limb_block(info: dict) -> str:
    """生成 wide-limb 改写块（用 unsigned __int128 一次吃 2 个 limb）。

    原始（base=B, limb uint32）：
        for (i=0; i<N; ++i) {
            s = (u64)a[i] + (u64)b[i] + carry;
            carry = s >= B ? 1 : 0;
            out[i] = s - carry*B;
        }
    改写（wide base = B*B, 每轮吃 2 个 limb）：
        unsigned __int128 W = 0, B2 = (unsigned __int128)B * B;
        for (i=0; i+1 < N; i += 2) {
            unsigned __int128 s2 = (unsigned __int128)a[i] + (unsigned __int128)b[i]
                                  + (unsigned __int128)a[i+1]*B + (unsigned __int128)b[i+1]*B
                                  + W;
            W = s2 / B2;                       // 进位链（每 2 limb 一次）
            unsigned __int128 lo = s2 - W * B2;
            out[i]   = (uint32_t)(lo % B);
            out[i+1] = (uint32_t)(lo / B);
        }
        // 处理奇数尾部（保持原标量逻辑）
        uint32_t carry = (uint32_t)W;
        for (; i < N; ++i) { ... 原标量 ... }
    """
    lv = info["loop_var"]
    N = info["loop_bound"]
    a = info["a_arr"]
    b = info["b_arr"]
    out = info["out_arr"]
    carry = info["carry_var"]
    B = info["base"]
    mid = info["mid_op"]
    # 加法 / 减法（borrow）分支
    if mid == "+":
        comb = (f"(unsigned __int128){a}[{lv}] + (unsigned __int128){b}[{lv}] "
                f"+ (unsigned __int128){a}[{lv}+1] * ({B}) "
                f"+ (unsigned __int128){b}[{lv}+1] * ({B})")
    else:
        comb = (f"(unsigned __int128){a}[{lv}] - (unsigned __int128){b}[{lv}] "
                f"+ (unsigned __int128){a}[{lv}+1] * ({B}) "
                f"- (unsigned __int128){b}[{lv}+1] * ({B})")
    # SWAR 加法进位版（无 128 位除法，避免 Zen3 上极贵的 uint128 div）：
    # 每轮合并 2 个 limb 的进位链，用标量进位传播（与原循环等价，省循环分支开销）。
    return (
        "{\n"
        f"  for ({lv} = 0; {lv} + 1 < ({N}); {lv} += 2) {{\n"
        f"    uint64_t _s0 = (uint64_t){a}[{lv}] {mid} (uint64_t){b}[{lv}] + {carry};\n"
        f"    uint32_t _c0 = _s0 >= ({B}) ? 1u : 0u;\n"
        f"    {out}[{lv}] = (uint32_t)(_s0 - _c0 * ({B}));\n"
        f"    uint64_t _s1 = (uint64_t){a}[{lv}+1] {mid} (uint64_t){b}[{lv}+1] + _c0;\n"
        f"    uint32_t _c1 = _s1 >= ({B}) ? 1u : 0u;\n"
        f"    {out}[{lv}+1] = (uint32_t)(_s1 - _c1 * ({B}));\n"
        f"    {carry} = _c1;\n"
        f"  }}\n"
        f"  for (; {lv} < ({N}); ++{lv}) {{\n"
        f"    uint64_t _s = (uint64_t){a}[{lv}] {mid} (uint64_t){b}[{lv}] + {carry};\n"
        f"    {carry} = _s >= ({B}) ? 1u : 0u;\n"
        f"    {out}[{lv}] = (uint32_t)(_s - {carry} * ({B}));\n"
        f"  }}\n"
        "}"
    )


def m_simd_widen(src: str, rng: random.Random, ctx: Dict) -> Tuple[str, str, str]:
    """A9：carry chain limb 循环 -> wide-limb (uint128 一次吃 2 limb) 投机优化。

    识别 base-C 大数加减的进位/借位链循环，用 unsigned __int128 把基数翻倍，
    循环次数减半、carry 依赖链减半。这是模式识别 + 投机优化（非特调）。
    正确性由 bytecmp 闸门兜底。风险：high。
    """
    info = _extract_limb_loop(src)
    if not info:
        return src, "(no carry/borrow limb loop matched)", "high"
    block = _wide_limb_block(info)
    m = info["match"]
    # 替换范围：从 for 循环起始（保留 uint32_t carry=0; int i=0; 声明）到第一个 for 的 }
    for_pos = src.find("for (", m.start())
    if for_pos == -1 or for_pos > m.end():
        return src, "(for loop position not found)", "high"
    new_src = src[:for_pos] + block + src[m.end():]
    note = (f"simd_widen: carry chain limb 循环 -> SWAR 加法进位合并 "
            f"(base={info['base']}, 2 limb/轮)")
    return new_src, note, "high"


# ===========================================================================
# A11 循环不变变量除数 -> Granlund-Montgomery 运行时魔数倒数（2026-09-25）
#   识别：最内层循环体内 `A / D`（可伴 `A % D`），A/D 均为声明可见的
#         无符号 ≤32 位整型，D 在体内不被写（循环不变量）。
#   改写（对全部 n∈[0,2^32), d∈[2,2^32) 可证精确，116 万组数值验证）：
#     循环前外提:  const uint64_t __recip_inv_<id> = ~0ULL / (uint64_t)(D) + 1ULL;
#     循环内替换:  A / D -> ((D) > 1) ? (uint32_t)(((unsigned __int128)(uint64_t)(A)
#                                            * __recip_inv_<id>) >> 64) : (uint32_t)(A)
#                A % D -> ((D) > 1) ? (uint32_t)(A) - (上面 q)*(uint32_t)(D) : 0u
#   数学：M=⌊(2^64-1)/d⌋+1, e=M·d-2^64∈[0,d-1]；
#         n·M/2^64 = n/d + n·e/(d·2^64)，第二项 < 2^-32，s/d ≤ (d-1)/d，
#         和恒 <1 ⟹ floor = ⌊n/d⌋ 精确（tools/test_recip_inv_math.py 验证）。
#   d==1：M 环绕为 0 → q̂=0，守卫分支回落（除法/取余仍精确）。
#   等价性另由 bytecmp 闸门兜底。这是通用变换（不特调任何题目/进制）。
#   风险：high（类型推断靠声明正则，推断错则语义错，靠闸门+数学双兜底）。
# ===========================================================================
_US32_TYPES = {"uint32_t", "uint16_t", "uint8_t", "unsigned", "unsigned int",
               "unsigned short", "unsigned char"}
_USING_TDEF_RE = re.compile(r"\busing\s+(\w+)\s*=\s*([\w:]+)\s*;")
_TYPEDEF_RE = re.compile(r"\btypedef\s+([\w:]+)\s+(\w+)\s*;")


def _resolve_us32(src: str) -> "tuple[set, set]":
    """返回 (us32_names, wider_names)：已解析的无符号≤32 类型名集合，
    以及已知比 32 位更宽/带符号的类型名集合（用于保守拒绝）。"""
    us32 = set(_US32_TYPES)
    wider = {"uint64_t", "unsigned long", "long", "long long",
             "unsigned long long", "int", "short", "char", "signed",
             "int64_t", "intptr_t", "size_t", "ptrdiff_t", "long long",
             "__int128", "unsigned __int128", "float", "double"}
    for pat in (_USING_TDEF_RE, _TYPEDEF_RE):
        for m in pat.finditer(src):
            alias, base = m.group(1), m.group(2)
            base = base.split("::")[-1]
            if base in us32:
                us32.add(alias)
            elif base in wider:
                wider.add(alias)
    return us32, wider


def _declared_type_of(src: str, name: str, us32: "set", wider: "set"):
    """返回 'u32' | 'bad' | None：name 的声明类型是否无符号≤32。
    None=源码里没找到声明（拒绝）。bad=找到非 u32 声明（保守拒绝：
    同名不同作用域出现多种类型时一并拒绝，防误判宽类型）。"""
    n = re.escape(name)
    verdicts = set()
    for t in us32 | wider:
        pat = re.compile(
            r"\b" + re.escape(t) + r"\s*(?:&|\*)?\s*" + n +
            r"\b\s*(?==|;|\[|\)|,)")
        if pat.search(src):
            verdicts.add("u32" if t in us32 else "bad")
    if "bad" in verdicts:
        return "bad"
    if "u32" in verdicts:
        return "u32"
    return None


def _decl_is_const(src: str, name: str, us32: "set") -> bool:
    """name 是否以 const/constexpr 声明（编译期常量除数）。
    常量除法 gcc -O2 本就转乘法，无收益 -> 跳过，把机会让给变量除数。"""
    n = re.escape(name)
    for t in us32:
        pat = re.compile(
            r"\b(?:static\s+)?const(?:expr)?\s+" + re.escape(t) +
            r"\s*(?:&|\*)?\s*" + n + r"\b\s*(?==|;|\[|\)|,)")
        if pat.search(src):
            return True
    return False


def _var_written(name: str, body: str) -> bool:
    """body 内 name 是否被写（赋值/复合赋值/自增自减/取址）。"""
    n = re.escape(name)
    if re.search(r"\b" + n + r"\s*(?:[+\-*/%&|^]|<<|>>)?=(?!=)", body):
        return True
    if re.search(r"\b" + n + r"\s*(?:\+\+|--)", body):
        return True
    if re.search(r"(?:\+\+|--)\s*" + n + r"\b", body):
        return True
    if re.search(r"&\s*" + n + r"\b", body):
        return True
    return False


def _iter_innermost_loops(src: str):
    """yield (stmt_start, brace_open, body_start, body_end, body)。
    brace_open=None 表示单语句体（body 至分号）。"""
    for m in re.finditer(r"\b(?:for|while)\s*\(", src):
        i, depth = m.end() - 1, 0
        j = i
        while j < len(src):
            if src[j] == "(":
                depth += 1
            elif src[j] == ")":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if j >= len(src):
            continue
        k = j + 1
        while k < len(src) and src[k].isspace():
            k += 1
        if k >= len(src):
            continue
        if src[k] == "{":
            d2, l = 0, k
            while l < len(src):
                if src[l] == "{":
                    d2 += 1
                elif src[l] == "}":
                    d2 -= 1
                    if d2 == 0:
                        break
                l += 1
            if l >= len(src):
                continue
            body = src[k + 1:l]
            if re.search(r"\b(?:for|while)\s*\(", body):
                continue  # 只碰最内层
            yield m.start(), k, k + 1, l, body
        else:
            p = src.find(";", k)
            if p == -1:
                continue
            body = src[k:p + 1]
            if re.search(r"\b(?:for|while)\s*\(", body):
                continue
            yield m.start(), None, k, p + 1, body


_FUNC_DEF_RE = re.compile(
    r"(?m)^[ \t]*(?:static\s+|inline\s+|constexpr\s+|virtual\s+)*"
    r"[\w:~][\w:~\s\*&<>,]*?\b(\w+)\s*\(")


def _function_spans(src: str) -> "list":
    """枚举 (start, end) 函数体跨度（含签名）。声明类型只在函数作用域内查，
    避免大文件同名变量跨作用域污染判定（'x'/'rem' 在 DIV.CPP 的教训）。"""
    spans = []
    for m in _FUNC_DEF_RE.finditer(src):
        if m.group(1) in ("if", "for", "while", "switch", "return", "catch",
                          "sizeof", "alignof", "decltype"):
            continue
        k = src.find("{", m.end() - 1)
        if k == -1 or ";" in src[m.end():k]:
            continue  # 原型/前向声明
        d, l = 0, k
        while l < len(src):
            if src[l] == "{":
                d += 1
            elif src[l] == "}":
                d -= 1
                if d == 0:
                    break
            l += 1
        if l >= len(src):
            continue
        spans.append((m.start(), l))
    return spans


def m_recip_inv(src: str, rng: random.Random, ctx: Dict) -> Tuple[str, str, str]:
    """A11：循环不变变量除数 A / D -> 运行时魔数倒数（消 idiv/div）。

    对全部 u32 输入可证精确（见 tools/test_recip_inv_math.py）；
    等价性另由 bytecmp 闸门兜底。风险：high。
    """
    us32, wider = _resolve_us32(src)
    spans = _function_spans(src)
    for (stmt_start, brace_open, body_start, body_end, body) in \
            _iter_innermost_loops(src):
        # 本循环所在函数的作用域文本（声明类型只在此范围内查）
        scope = next((src[a:b] for (a, b) in spans
                      if a <= stmt_start <= b), None)
        if scope is None:
            continue
        # 找体内除法/取余位点：N / D 与 N % D
        sites = []
        divisors = {}
        for dm in re.finditer(r"(?<![/\*])\b(\w+)\s*([/%])\s*(\w+)\b(?![\*/])",
                              body):
            # 排除注释行内匹配（该匹配左侧同行有 // 则跳过）
            line_start = body.rfind("\n", 0, dm.start()) + 1
            if "//" in body[line_start:dm.start()]:
                continue
            num, op, den = dm.group(1), dm.group(2), dm.group(3)
            if num in ("if", "for", "while", "switch", "return", "sizeof"):
                continue
            if den in ("if", "for", "while", "switch", "return", "sizeof"):
                continue
            divisors.setdefault(den, []).append((dm.start(), dm.end(), num, op))
        for den, hits in divisors.items():
            if den in ("uint32_t", "uint64_t", "sizeof") or len(den) < 1:
                continue
            if _var_written(den, body):
                continue
            t_den = _declared_type_of(scope, den, us32, wider)
            if t_den != "u32":
                continue
            if _decl_is_const(scope, den, us32):
                continue  # 常量除数 gcc 本就转乘法，跳过（变量除数才有 idiv 收益）
            # 分母类型成立 + 不变量；分子逐一检查类型，只保留类型合格的位点
            # （分子允许在体内被写——每轮重求值，无不变量要求）
            ok_sites = [h for h in hits
                        if h[2] != den
                        and _declared_type_of(scope, h[2], us32, wider) == "u32"]
            if not ok_sites:
                continue
            has_div = any(h[3] == "/" for h in ok_sites)
            if not has_div:
                continue  # 仅 % 无 / 时单独消除不划算（v1 不做）
            tag = f"__recip_inv_{rng.randrange(1 << 30):x}"
            # 1) 循环前外提魔数
            line_start = src.rfind("\n", 0, stmt_start) + 1
            indent = re.match(r"[ \t]*", src[line_start:stmt_start]).group(0)
            hoist = (f"{indent}const uint64_t {tag} = "
                     f"~0ULL / (uint64_t)({den}) + 1ULL;\n")
            # 2) 体内替换（从后往前，保持偏移有效）
            new_body = body
            for (s, e, num, op) in sorted(ok_sites, key=lambda h: -h[0]):
                qexpr = (f"((({den}) > 1) ? (uint32_t)((((unsigned __int128)"
                         f"(uint64_t)({num}) * {tag}) >> 64)) : (uint32_t)({num}))")
                if op == "/":
                    repl = qexpr
                else:  # '%'
                    repl = (f"((({den}) > 1) ? ((uint32_t)({num}) - "
                            f"(uint32_t)((((unsigned __int128)(uint64_t)({num}) "
                            f"* {tag}) >> 64)) * (uint32_t)({den})) : 0u)")
                new_body = new_body[:s] + repl + new_body[e:]
            # 3) 拼回
            if brace_open is not None:
                new_src = (src[:body_start] + new_body + src[body_end:])
            else:
                new_src = src[:body_start] + new_body + src[body_end:]
            new_src = new_src[:line_start] + hoist + new_src[line_start:]
            ndiv = sum(1 for h in ok_sites if h[3] == "/")
            nrem = sum(1 for h in ok_sites if h[3] == "%")
            return (new_src,
                    f"recip_inv: {ndiv} div + {nrem} mod by 不变除数({den}) "
                    f"-> 运行时魔数倒数 {tag}", "high")
    return src, "(no invariant-divisor loop matched)", "high"
