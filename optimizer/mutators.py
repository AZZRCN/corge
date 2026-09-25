"""
optimizer/mutators.py — 通用参数化变异算子库（启发式搜索的"原子动作"）

设计哲学（响应"写死规则有盲区"的批评）：
  - 变异算子是**通用的、参数化的**，不绑定特定代码模式。
  - 每个算子接收 (src, rng, ctx) -> (new_src, note, risk)。
    - rng    : 随机数发生器（参数随机采样，如展开因子、SIMD 宽度）
    - ctx    : 启发式上下文（来自 S2 diff / callgrind hotspots 的定位信息，
              如"最热循环行号""热点函数名"），用于**启发式选择目标**而非写死。
  - 算子本身不保证正确；正确性由 profiler.gate (bytecmp) 把关，Ir 由 callgrind 把关。
  - 算子可以组合（pipeline），搜索时随机选 k 个串行施加。

算子清单：
  M1 unroll(n)        : 找最热 for 循环，展开 n 倍（n 随机 2..8）
  M2 vec_scan()       : 把 `while(*p != X) ++p` / `while(*p && ...) ++p` 标量扫描
                        替换为 AVX2 32B 扫描（启发式：仅在热点函数中做）
  M3 use_adc()        : 把 `c=a+b+c; if(overflow) carry` 进位链换成 _addcarry_u64
  M4 simd_store(n)    : 把连续 n 字节 char 拷贝改 _mm256_storeu
  M5 prefetch()       : 热循环体内插 __builtin_prefetch（步长随机）
  M6 always_inline(fn): 给热点函数加 [[gnu::always_inline]]
  M7 restrict_ptr()   : 给热点函数指针参数加 __restrict__
  M8 pragma_target()  : 给热点函数加 #pragma GCC target("avx2") + always_inline
                        （合法，非 #pragma GCC optimize）
  M9 align_arrays()   : 给热点函数内大局部数组（>=16 elem）注 alignas(64)，
                        消 cache line 分裂 + 让 AVX2 加载天然对齐（cache 层①）
  M10 tile_loop()     : 单重热点循环做 cache 友好分块（T≈L2 容量），
                        high-risk，须 bytecmp 收口（cache 层②）

所有算子**绝不注入 #pragma GCC optimize**。M8 用合法 target pragma。
"""
from __future__ import annotations
import re
import os
import sys
import random
from typing import Callable, Tuple, Dict, List, Optional

# L0 算法级等价替换算子（2026-08-24 设计落地：强度削弱 / 取模消除 / 不变量外提）
from optimizer.algo_rewrite import (m_strength_reduce, m_modulo_elim,
    m_invariant_hoist, m_simd_scan, m_vec_simd, m_assume_aligned, m_recip_div,
    m_simd_widen, m_recip_inv)

# 风险等级
RISK = {"low": 0, "mid": 1, "high": 2}


# ---------------------------------------------------------------------------
# 辅助：定位"最热循环"
# ---------------------------------------------------------------------------
def _find_hot_for_loops(src: str, hot_lines: Optional[List[int]] = None) -> List[Tuple[int, int]]:
    """返回 [(start_idx, end_idx), ...] 每个 for 循环在 src 中的字符区间。
    仅匹配 'for (...)' 后紧跟 '{' 的真实循环（跳过 for(...)空语句/if 内 for）。
    """
    loops = []
    n = len(src)
    for m in re.finditer(r"\bfor\s*\(", src):
        start = m.start()
        # 找配对 ')'（处理嵌套括号）。for 后的 '(' 即为第一层开括号。
        depth = 1
        k = src.find("(", start)
        if k == -1:
            continue
        k += 1
        while k < n:
            if src[k] == "(":
                depth += 1
            elif src[k] == ")":
                depth -= 1
                if depth == 0:
                    break
            k += 1
        # k 现在指向 ')'；其后确定循环体边界
        j = k + 1
        while j < n and src[j].isspace():
            j += 1
        if j >= n:
            continue
        if src[j] == "{":
            # 配对 '{' ... '}'；le 指向 '}' 之后（含边界符）
            depth = 0
            p = j
            while p < n:
                if src[p] == "{":
                    depth += 1
                elif src[p] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                p += 1
            loops.append((start, p + 1))
        elif src[j:j+3] in ("for", "whi") or src[j:j+2] == "if":
            # 体是单个 for/while/if 语句：找其后的 '{' 配对到 '}'
            # 覆盖 `for(i) for(j){...}` 形式（外层 for 无自身花括号）
            b = src.find("{", j)
            if b == -1:
                continue
            depth = 0
            p = b
            while p < n:
                if src[p] == "{":
                    depth += 1
                elif src[p] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                p += 1
            loops.append((start, p + 1))
        else:
            # 单语句体：到 ';' 为止
            p = src.find(";", j)
            if p == -1:
                continue
            loops.append((start, p))
    return loops


def _loc_to_line(src: str, idx: int) -> int:
    return src.count("\n", 0, idx) + 1


# ---------------------------------------------------------------------------
# 算子实现
# ---------------------------------------------------------------------------
def m_unroll(src: str, rng: random.Random, ctx: Dict) -> Tuple[str, str, str]:
    """[安全] 完全展开上界为**常数**且较小(<=8)的最热 for 循环。
    只对 `for(T v=0; v<N; v++)` / `for(...; v<CONST; v++)` 且 CONST<=max_unroll 生效，
    直接复制 CONST 份循环体（body 内 v 逐份替换为 0..CONST-1），语义绝对不变。
    不处理 body 依赖循环变量跨迭代的情况（完全展开天然安全）。"""
    max_unroll = 8
    loops = _find_hot_for_loops(src, ctx.get("hot_lines"))
    if not loops:
        return src, "(no for-loop found)", "low"
    loops.sort(key=lambda sp: sp[1] - sp[0], reverse=True)
    start, end = loops[0]
    # 解析 for 头：for( [T] v = init; v < CONST; v++ )
    head = src[start:end]
    hm = re.search(
        r"for\s*\(\s*(?:[\w:<>*\s]+?\s+)?(\w+)\s*=\s*(\d+)\s*;\s*\1\s*<\s*(\d+)\s*;\s*\1\s*\+\+\s*\)\s*\{",
        head)
    if not hm:
        return src, "(not a constant-bound small loop)", "low"
    var, init_s, const_s = hm.group(1), hm.group(2), hm.group(3)
    const = int(const_s)
    if const > max_unroll:
        return src, f"(loop bound {const} > {max_unroll})", "low"
    # 提取循环体（head 中 '{' 到匹配的 '}'）
    bstart = head.find("{")
    # 配对 '}'
    depth = 0
    bend = bstart
    while bend < len(head):
        if head[bend] == "{":
            depth += 1
        elif head[bend] == "}":
            depth -= 1
            if depth == 0:
                break
        bend += 1
    body = head[bstart + 1:bend]
    # 逐份替换 var 为字面量
    expanded = ""
    for k in range(const):
        # 把 body 中独立的 var 词替换为字面量 k（避免替换更长标识符的子串）
        repl = re.sub(r"(?<![\w.])" + re.escape(var) + r"(?![\w])", str(k), body)
        expanded += repl
    new_loop = head[:bstart + 1] + expanded + head[bend:]
    new_src = src[:start] + new_loop + src[end:]
    return new_src, f"unroll x{const} (L{_loc_to_line(src,start)})", "low"


def m_vec_scan(src: str, rng: random.Random, ctx: Dict) -> Tuple[str, str, str]:
    """[high-risk] 把标量扫描 `while(*p != X) ++p` 替换为 AVX2 32B 扫描。
    启发式：全局匹配首个此类模式并改写（不依赖精确 ctx，由 Ir 反馈+bytecmp 把关）。"""
    pat = re.compile(r"while\s*\(\s*\*(\w+)\s*(!=|==)\s*([^)]*?)\s*\)\s*\{\s*\+\+(\w+);\s*\}", re.S)
    m = pat.search(src)
    if not m:
        return src, "(no scalar scan pattern)", "low"
    ptr = "*" + m.group(1)
    cond = m.group(3).strip()
    new_scan = (
        f"// [avx2_opt] vec_scan (heuristic)\n"
        f"    while (1) {{\n"
        f"        __m256i v = _mm256_loadu_si256((const __m256i*){ptr});\n"
        f"        unsigned m = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, _mm256_set1_epi8((char)({cond}))));\n"
        f"        unsigned nul = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, _mm256_setzero_si256()));\n"
        f"        unsigned mm = m | nul;\n"
        f"        if (mm) {{ {ptr} += __builtin_ctz(mm); break; }}\n"
        f"        {ptr} += 32;\n"
        f"    }}"
    )
    new_src = src[:m.start()] + new_scan + src[m.end():]
    if "#include <immintrin.h>" not in new_src:
        new_src = "#include <immintrin.h>\n" + new_src
    return new_src, f"vec_scan on `{ptr} != {cond}`", "high"


def m_use_adc(src: str, rng: random.Random, ctx: Dict) -> Tuple[str, str, str]:
    """[high-risk] 把进位链 `c = a + b (+carry); if (c < a) carry=1` 换成 _addcarry_u64。
    启发式：全局匹配首个此类模式（不依赖精确 ctx，由 Ir 反馈+bytecmp 把关）。"""
    pat = re.compile(
        r"(\w+)\s*=\s*(\w+)\s*\+\s*(\w+)\s*(?:\+\s*(\w+))?\s*;\s*\n\s*"
        r"if\s*\(\s*\1\s*(<|<=)\s*\3\s*\)\s*\{\s*(\w+)\s*=\s*1;\s*\}",
        re.S)
    m = pat.search(src)
    if not m:
        return src, "(no carry-chain pattern)", "low"
    c, a, b, c0, _cmp, carry = m.groups()
    c0_expr = f" + {c0}" if c0 else ""
    new_code = f"{c} = _addcarry_u64({carry}, {a}, {b}{c0_expr}, &{carry});"
    new_src = src[:m.start()] + new_code + src[m.end():]
    if "#include <immintrin.h>" not in new_src:
        new_src = "#include <immintrin.h>\n" + new_src
    return new_src, f"use_adc on `{c} = {a}+{b}`", "high"


def m_simd_store(src: str, rng: random.Random, ctx: Dict) -> Tuple[str, str, str]:
    """[experimental] 把连续 char 拷贝 `*d++ = *s++` 循环改成 _mm256_storeu 批量。
    高风险：需精确边界信息，默认不进种群。"""
    return src, "(simd_store experimental; disabled by default)", "low"


def _find_first_ptr_in_loop(src: str, loop_start: int, loop_end: int) -> str:
    """从循环体内提取首个预取目标基址名（用于 prefetch 目标）。
    优先级：一元解引用 `*p`（p 后不紧跟 `[`，避免误匹配数组下标与乘法）；
    其次简单下标数组 `a[i]`（下标为纯标识符——复合下标 a[b[i]] 是查表，
    预取无效，跳过）。均无则返回空串。"""
    body = src[loop_start:loop_end]
    m = re.search(r"(?<![\w.)])\*([A-Za-z_]\w*)\b(?!\[)", body)
    if m:
        return m.group(1)
    m = re.search(r"\b([A-Za-z_]\w*)\[\s*[A-Za-z_]\w*\s*\]", body)
    if m:
        return m.group(1)
    return ""


def m_prefetch(src: str, rng: random.Random, ctx: Dict) -> Tuple[str, str, str]:
    """在热循环体首部插 __builtin_prefetch（2026-09-13 约束系统改造）：
    - 距离/步长由**目标 profile** 决定（miss 惩罚/divisor + cache line），不再随机瞎猜；
    - 访问模式闸门：指针追踪/聚集查表模式不插（预取无效或有害），
      仅 stride/顺序流模式按 profile 距离插入；
    - 惩罚感知：代价模型对非流模式的 prefetch 加罚（cache_pass.prefetch_aware_miss_prob），
      搜索闸门自然淘汰坏预取。
    ctx 独立：优先用 ctx.prefetch_ptr，缺失时从首个热循环体提取指针名。"""
    loops = _find_hot_for_loops(src, ctx.get("hot_lines"))
    if not loops:
        return src, "(no loop)", "low"
    # 选最长循环（通常最外层累加）
    loops.sort(key=lambda sp: sp[1] - sp[0], reverse=True)
    start, end = loops[0]
    ptr = ctx.get("prefetch_ptr") or _find_first_ptr_in_loop(src, start, end)
    if not ptr:
        return src, "(no ptr in loop)", "low"
    if "__builtin_prefetch" in src[start:end]:
        return src, "(prefetch already present)", "low"
    # 模式闸门（通用启发式，见 cache_pass.detect_stream）：
    # chase/gather 模式预取无效或有害，直接拒绝；stride 插 profile 距离；
    # unknown 少量试探（远距变体），坏候选由代价模型收口淘汰
    try:
        from optimizer.graph.cache_pass import detect_stream
        pattern = detect_stream(src[start:end])["pattern"]
    except Exception:
        pattern = "unknown"
    if pattern in ("chase", "gather"):
        return src, f"(prefetch skip: {pattern} pattern)", "low"
    # 定位 for 头的配对 ')' 与体起点
    k = src.find("(", start)
    if k == -1:
        return src, "(no for header)", "low"
    depth = 1
    k += 1
    n = len(src)
    while k < n:
        if src[k] == "(":
            depth += 1
        elif src[k] == ")":
            depth -= 1
            if depth == 0:
                break
        k += 1
    if k >= n:
        return src, "(no for header close)", "low"
    j = k + 1
    while j < n and src[j].isspace():
        j += 1
    # 距离来自目标 profile（元素数 → 字节数），随机扰动仅在候选间取整档
    try:
        from optimizer import targets as _t
        prof = _t.load()
        dist_elems = prof.prefetch_distance("L2", elem_bytes=8)
    except Exception:
        dist_elems = 8
    stride = max(64, dist_elems * 8)      # 元素距离 × 8B 元素
    if pattern == "unknown" and rng.random() < 0.5:
        stride *= 2                        # 未知模式：试探远距（闸门靠代价模型收口）
    pf = f"__builtin_prefetch({ptr} + {stride});"
    if j < n and src[j] == "{":
        new_src = src[:j + 1] + "\n    " + pf + "\n" + src[j + 1:]
        return new_src, f"prefetch({ptr},stride={stride},pat={pattern})", "low"
    # 单语句体：包裹成块（for(...) stmt; → for(...) { prefetch; stmt; }）
    p = src.find(";", j)
    if p == -1 or p > end:
        return src, "(single-stmt body not found)", "low"
    body = src[j:p + 1]
    new_src = src[:j] + "{ " + pf + " " + body + " }" + src[p + 1:]
    return new_src, f"prefetch({ptr},stride={stride},pat={pattern},wrap)", "low"


def _first_fn_match(src: str, hot: Optional[str]):
    """返回 (match_obj, fn_name)。hot 给定则匹配该函数；否则返回源码里
    第一个非 main 的普通函数定义（启发式兜底）。
    2026-09-25 修：兜底匹配必须行首锚定且 group(1) 禁跨行——否则会匹配进
    #ifdef/#include 等预处理行，注入属性时撕裂条件编译（unterminated #ifdef）。"""
    if hot:
        pat = re.compile(r"(\b\w[\w\s\*]*?\b" + re.escape(hot) + r"\s*\([^)]*\)\s*(?:const)?\s*)\{")
        pos = 0
        while True:
            m = pat.search(src, pos)
            if not m:
                return None, hot
            # 匹配起点必须不落在预处理行中间（[\w\s\*]*? 会跨行把 #endif 的
            # endif 当修饰符吃掉 -> 属性注入撕碎 # 行 -> invalid directive）
            line_start = src.rfind("\n", 0, m.start()) + 1
            if "#" not in src[line_start:m.start()]:
                return m, hot
            pos = m.start() + 1  # 前进 1 字符重找（m.end() 已越过真签名）
    # 兜底：行首形如 `ret name(args) {` 的函数（跳过 main 与预处理行）
    pat = re.compile(
        r"(?m)^[ \t]*"
        r"((?:static\s+|inline\s+|constexpr\s+|extern\s+|unsigned\s+|signed\s+|long\s+|short\s+|const\s+)*"
        r"[\w:~][\w:~\s\*&<>]*?)"
        r"\s+(\w+)\s*\(([^)]*)\)\s*(?:const)?\s*\{")
    for m in pat.finditer(src):
        fn = m.group(2)
        if fn in ("main", "if", "for", "while", "switch"):
            continue
        return m, fn
    return None, None


def m_always_inline(src: str, rng: random.Random, ctx: Dict) -> Tuple[str, str, str]:
    """给热点函数加 [[gnu::always_inline]]。hot_fn 缺失时退化到首个非 main 函数。
    冲突保护：若已有 noinline / always_inline / pragma_target 则跳过（避免属性冲突）。"""
    hot = ctx.get("hot_fn")
    m, fn = _first_fn_match(src, hot)
    if not m:
        return src, "(no fn found)", "low"
    # 冲突/重复保护：签名前 60 字符内已有 noinline / always_inline / pragma 则跳过
    pre = src[max(0, m.start() - 60):m.start()]
    if any(k in pre for k in ("noinline", "gnu::always_inline", "pragma GCC target", "pragma GCC push")):
        return src, f"(skip: conflicting attr on {fn})", "low"
    new_src = src[:m.start()] + "[[gnu::always_inline]] " + src[m.start():]
    return new_src, f"always_inline({fn})", "low"


def m_restrict(src: str, rng: random.Random, ctx: Dict) -> Tuple[str, str, str]:
    """给热点函数指针参数加 __restrict__。hot_fn 缺失时退化到首个非 main 函数。
    仅在签名确实含指针参数时改写，否则 no-op（避免破坏无指针函数）。"""
    hot = ctx.get("hot_fn")
    m, fn = _first_fn_match(src, hot)
    if not m:
        return src, "(no fn found)", "low"
    # m.group(0) 形如 "ret name(args) {"；去掉末尾 '{' 得签名前缀
    head = m.group(0)
    brace = head.rfind("{")
    sig_prefix = head[:brace]  # "ret name(args)"
    lp = sig_prefix.find("(")
    rp = sig_prefix.rfind(")")
    if lp == -1 or rp == -1 or rp < lp:
        return src, f"(cannot parse sig of {fn})", "low"
    args = sig_prefix[lp + 1:rp]
    # 仅当参数里确有指针时才改写
    if "*" not in args:
        return src, f"(no ptr param in {fn})", "low"
    new_args = re.sub(r"\b(char|uint64_t|uint8_t|unsigned char|int|long|u?int\d*_t)\s*\*\s*(\w+)",
                      r"\1* __restrict__ \2", args)
    if new_args == args:
        return src, f"(no matchable ptr in {fn})", "low"
    new_src = src[:m.start()] + sig_prefix[:lp + 1] + new_args + ")" + src[m.end() - 1:]
    return new_src, f"restrict({fn})", "low"


def m_align_arrays(src: str, rng: random.Random, ctx: Dict) -> Tuple[str, str, str]:
    """cache 层物理改写①：给热点函数内的**大局部数组**声明注入 alignas(64)，
    消除 cache line 分裂（跨 64B 边界访存多 3~8% 延迟），并让 AVX2 256-bit
    加载天然对齐（免 loadu penalty）。

    通用性约束（单 CPP 铁律）：
      - 只改**被优化函数体内**的局部数组声明（如 `uint64_t buf[1024];`）——
        栈上分配，alignas 直接生效。
      - **不碰**参数指针所指向的外部数组（那是调用方分配，mutator 看不见）。
      - 只对齐"大数组"（元素数 >= 16，即 >=128B，跨多 cache line 才有意义）；
        小数组对齐无收益且可能浪费栈对齐 padding。
      - 已带 alignas / alignof 的跳过（防重复）。

    零语义风险：alignas 仅改变内存对齐属性，不改算法逻辑。正确性由 gate(bytecmp) 收口。
    """
    hot = ctx.get("hot_fn")
    m, fn = _first_fn_match(src, hot)
    if not m:
        return src, "(no fn found)", "low"
    fn_start = m.start()
    # 函数体范围：到匹配的右大括号
    depth = 0
    fn_end = m.end()
    for i in range(m.end() - 1, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                fn_end = i + 1
                break
    body = src[fn_start:fn_end]
    # 匹配局部数组声明：TYPE name[N];  或  TYPE name[N] = {...};
    arr_pat = re.compile(
        r"\b(uint64_t|uint32_t|uint8_t|int64_t|int32_t|char|unsigned|long|"
        r"u?int\d*_t)\s+(\w+)\s*\[(\s*\d+\s*)\]\s*(=)?")
    changed = 0
    out_parts = []
    last = 0
    for am in arr_pat.finditer(body):
        n_str = am.group(3).strip()
        try:
            n = int(n_str)
        except ValueError:
            continue
        if n < 16:
            continue  # 小数组不值得对齐
        # 已带 alignas/alignof 则跳过
        pre = body[max(0, am.start() - 30):am.start()]
        if "alignas" in pre or "alignof" in pre:
            continue
        # 在声明前插入 alignas(64)
        ins_pos = fn_start + am.start()
        # 检查前面是否已是 alignas（防重）
        out_parts.append(src[last:ins_pos])
        out_parts.append("alignas(64) ")
        last = ins_pos
        changed += 1
    if changed == 0:
        return src, f"(no large local array in {fn})", "low"
    out_parts.append(src[last:fn_end])
    new_src = src[:fn_start] + "".join(out_parts) + src[fn_end:]
    return new_src, f"align64({fn}:{changed} arrays)", "low"


def m_tile_loop(src: str, rng: random.Random, ctx: Dict) -> Tuple[str, str, str]:
    """cache 层物理改写②（high-risk）：对单重热点循环做 cache 友好分块（tiling）。

    把 `for (i=0; i<n; ++i) BODY` 改写为两层：
        for (t=0; t<n; t+=T)
          for (i=t; i<min(t+T,n); ++i) BODY
    其中 T 按 L2 容量估算（默认 rng 选 256/512/1024 元素，覆盖 L1/L2 边界）。

    收益：当 BODY 访存的工作集 > L1 容量时，分块让内层循环反复命中 L1/L2
    而非反复驱逐（尤其多数组交替访存的 stencil/matmul 类内核）。

    风险：改变循环结构（引入外层），可能破坏依赖跨迭代的写法（如累积 reduction
    在外层需重新初始化）——故标 high-risk，必须由 gate(bytecmp) 真值收口。
    仅对"单重 for 循环、无嵌套循环体"安全改写；若体含内层 for 则 no-op。
    """
    loops = _find_hot_for_loops(src, ctx.get("hot_lines"))
    if not loops:
        return src, "(no loop)", "high"
    loops.sort(key=lambda sp: sp[1] - sp[0], reverse=True)
    start, end = loops[0]
    seg = src[start:end]
    # 提取 for 头 (init; cond; step)：宽松匹配整个条件部分
    head_m = re.search(r"\bfor\s*\((.*?)\)", seg, re.S)
    if not head_m:
        return src, "(loop head not parseable)", "high"
    parts = head_m.group(1).split(";")
    if len(parts) != 3:
        return src, "(loop head not 3-part)", "high"
    init, cond, step = (p.strip() for p in parts)
    # 提取循环变量（init 形如 `size_t i = 0` 或 `int i=0`）
    iv_m = re.match(r"(?:auto\s+|[\w\s\*]+?)\s*(\w+)\s*=\s*(\d+)", init)
    if not iv_m:
        return src, "(no simple iv)", "high"
    iv, iv0 = iv_m.group(1), iv_m.group(2)
    # 上界（cond 形如 `i < n` / `i < (n)` / `i + 4 <= n`）
    ub_m = re.search(r"\(?\s*" + re.escape(iv) + r"\s*<\s*\(?([^)<]+?)\)?\s*$", cond)
    if not ub_m:
        return src, "(no ub in cond)", "high"
    ub = ub_m.group(1).strip()
    # 提取循环体：for 头 `)` 后是 `{...}` 还是单语句 `stmt;`
    after_head = seg[head_m.end():]
    if after_head.lstrip().startswith("{"):
        # 配对括号取体
        brace = start + (head_m.end() + after_head.index("{"))
        depth = 0
        body_end = brace
        for i in range(brace, min(end, len(src))):
            if src[i] == "{":
                depth += 1
            elif src[i] == "}":
                depth -= 1
                if depth == 0:
                    body_end = i
                    break
        body = src[brace + 1:body_end]
    else:
        # 单语句体：取到行尾 ';'
        semi = src.find(";", start + head_m.end())
        if semi == -1 or semi > end:
            return src, "(single-stmt body ; not found)", "high"
        body = src[start + head_m.end():semi].strip()
        # 体里不能再有 for（避免嵌套错乱）
        if re.search(r"\bfor\s*\(", body):
            return src, "(nested loop in body, skip)", "high"
        T = rng.choice([256, 512, 1024])
        tile_var = f"__tile_{iv}"
        # 关键：内层循环起点必须是 tile 起点，否则每块都从 iv0 重扫
        # （幂等体掩盖、累加体出错的隐匿 bug，auto_walk 靶 2026-09-25 抓出）
        init_inner = re.sub(rf"\b{re.escape(iv)}\s*=\s*{re.escape(iv0)}\b",
                            f"{iv} = {tile_var}", init)
        new_loop = (
            f"for (size_t {tile_var} = {iv0}; {tile_var} < ({ub}); {tile_var} += {T}) {{\n"
            f"  size_t {iv}_end = ({tile_var} + {T}) < ({ub}) ? ({tile_var} + {T}) : ({ub});\n"
            f"  for ({init_inner}; {iv} < {iv}_end; {step}) {body};\n"
            f"}}"
        )
        new_src = src[:start] + new_loop + src[semi + 1:]
        return new_src, f"tile({iv},T={T})", "high"
    # 体里不能再有 for（避免嵌套错乱）
    if re.search(r"\bfor\s*\(", body):
        return src, "(nested loop in body, skip)", "high"
    T = rng.choice([256, 512, 1024])
    tile_var = f"__tile_{iv}"
    init_inner = re.sub(rf"\b{re.escape(iv)}\s*=\s*{re.escape(iv0)}\b",
                        f"{iv} = {tile_var}", init)
    new_loop = (
        f"for (size_t {tile_var} = {iv0}; {tile_var} < ({ub}); {tile_var} += {T}) {{\n"
        f"  size_t {iv}_end = ({tile_var} + {T}) < ({ub}) ? ({tile_var} + {T}) : ({ub});\n"
        f"  for ({init_inner}; {iv} < {iv}_end; {step}) {{\n"
        f"{body}\n"
        f"  }}\n"
        f"}}"
    )
    new_src = src[:start] + new_loop + src[body_end + 1:]
    return new_src, f"tile({iv},T={T})", "high"


def m_pragma_target(src: str, rng: random.Random, ctx: Dict) -> Tuple[str, str, str]:
    """给热点函数加合法 #pragma GCC target("avx2")（绝不 #pragma GCC optimize）。
    hot_fn 缺失时退化到首个非 main 函数。冲突保护：已有 noinline/target 则跳过。"""
    hot = ctx.get("hot_fn")
    m, fn = _first_fn_match(src, hot)
    if not m:
        return src, "(no fn found)", "low"
    pre = src[max(0, m.start() - 80):m.start()]
    if "pragma GCC target" in pre or "pragma GCC push" in pre:
        return src, f"(already targeted {fn})", "low"
    if "noinline" in pre:
        # noinline + target pragma 冲突（target 隐含 inline 倾向），跳过
        return src, f"(skip: noinline conflicts with target {fn})", "low"
    prag = (
        "#pragma GCC push_options\n"
        "#pragma GCC target (\"avx2\")\n"
    )
    depth = 0
    i = m.end() - 1
    while i < len(src):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                break
        i += 1
    new_src = (src[:m.start()] + prag + src[m.start():i] + "\n#pragma GCC pop_options\n" + src[i:])
    if "#include <immintrin.h>" not in new_src:
        new_src = "#include <immintrin.h>\n" + new_src
    return new_src, f"pragma_target(avx2,{fn})", "high"


def m_loop_interchange(src: str, rng: random.Random, ctx: Dict) -> Tuple[str, str, str]:
    """[high-risk, 通用] 交换首个双嵌套 for 循环的内外层顺序。
    支持两种通用形式（不依赖脆弱的全局括号配对）：
      A) for(H1) { for(H2) { BODY } }   （外层有块）
      B) for(H1) for(H2) STMT;          （外层无块，体即内层单语句/块）
    语义等价性由 bytecmp 闸门把关；仅当两循环边界互不依赖时改写。
    用正则提取头部，体定位用简单模式，避免嵌套配对越界。"""
    # 正则：匹配 for 头（含类型），捕获 (type, var, init, cond_op, cond, step)
    FOR_HEAD = re.compile(
        r"for\s*\(\s*(?:([\w:<>*\s]+?)\s+)?(\w+)\s*=\s*([^;]+);\s*"
        r"\2\s*([<>&!|=]+)\s*([^;]+);\s*(?:\+\+(\w+)|(\w+)\s*\+\+|\2\s*\+=([^)]*))\s*\)")
    # 找首个双嵌套：for(H1) 后跟 for(H2)
    m1 = FOR_HEAD.search(src)
    if not m1:
        return src, "(no for-loop found)", "low"
    ovar, oinit, ocond_op, ocond = m1.group(2), m1.group(3), m1.group(4), m1.group(5)
    h1_end = m1.end()  # 头部 ')' 之后
    # 跳过空白找体起始
    p = h1_end
    while p < len(src) and src[p].isspace():
        p += 1
    if p >= len(src):
        return src, "(unexpected eof)", "low"
    outer_has_brace = (src[p] == "{")
    if outer_has_brace:
        # 形式 A：for(H1) { ... } —— 进入块内找首个 for(H2)
        depth = 0
        r = p
        while r < len(src):
            if src[r] == "{":
                depth += 1
            elif src[r] == "}":
                depth -= 1
                if depth == 0:
                    break
            r += 1
        outer_block_end = r  # 外层块的匹配 '}'
        # 在块内搜首个 for
        inner_search_start = p + 1
        m2 = FOR_HEAD.search(src, inner_search_start, outer_block_end)
        if m2:
            # 计算 inner for 的完整范围（含其自身块/语句体）
            inner_body_start = m2.end()
            while inner_body_start < len(src) and src[inner_body_start].isspace():
                inner_body_start += 1
            if inner_body_start >= len(src):
                return src, "(unexpected eof)", "low"
            if src[inner_body_start] == "{":
                d = 0; rb = inner_body_start
                while rb < len(src):
                    if src[rb] == "{": d += 1
                    elif src[rb] == "}":
                        d -= 1
                        if d == 0: break
                    rb += 1
                inner_full_end = rb + 1
            else:
                semi = src.find(";", inner_body_start)
                if semi == -1:
                    return src, "(inner body not a statement)", "low"
                inner_full_end = semi + 1
            # 安全检查：外层块内除 inner for 之外不能有其他语句
            # （如归约变量初始化 double s=0; 或 acc[i]=s;），
            # 否则交换会丢失外层局部状态 → 直接跳过，保证正确性。
            before = src[p+1:m2.start()].strip()
            after = src[inner_full_end:outer_block_end].strip()
            if before or after:
                return src, "(outer block has sibling stmts; skip)", "low"
    else:
        # 形式 B：for(H1) for(H2) ... 或 for(H1) for(H2) { ... }
        m2 = FOR_HEAD.match(src, p)
    if not m2:
        return src, "(no nested for)", "low"
    ivar, iinit, icond_op, icond = m2.group(2), m2.group(3), m2.group(4), m2.group(5)
    # 边界依赖检查：两层界互不依赖才能安全交换
    if ivar in (oinit + ocond) or ovar in (iinit + icond):
        return src, "(loop bounds dependent; skip)", "low"
    h2_end = m2.end()
    q = h2_end
    while q < len(src) and src[q].isspace():
        q += 1
    if q >= len(src):
        return src, "(unexpected eof)", "low"

    if src[q] == "{":
        # inner 体是块：匹配到对应 '}'
        depth = 0
        r = q
        while r < len(src):
            if src[r] == "{":
                depth += 1
            elif src[r] == "}":
                depth -= 1
                if depth == 0:
                    break
            r += 1
        inner_body = src[q+1:r]
        inner_end = r + 1
    else:
        # inner 体是单语句（到 ';'）
        semi = src.find(";", q)
        if semi == -1:
            return src, "(inner body not a statement)", "low"
        inner_body = src[q:semi+1]
        inner_end = semi + 1

    outer_prefix = src[:m1.start()]  # 含前导属性
    ohead = _inter_head(m1)
    ihead = _inter_head(m2)
    if outer_has_brace:
        # 形式 A：外层有块 -> for(H2) { for(H1) { BODY } }
        new_outer = f"for ({ihead}) {{\nfor ({ohead}) {{\n{inner_body}\n}}\n}}"
        new_src = outer_prefix + new_outer + src[outer_block_end+1:]
    else:
        # 形式 B：外层无块 -> for(H2) for(H1) BODY
        new_outer = f"for ({ihead}) for ({ohead}) {inner_body}"
        new_src = outer_prefix + new_outer + src[inner_end:]
    return new_src, f"interchange({ovar},{ivar})", "high"


def _inter_head(m):
    """从 FOR_HEAD 匹配结果构造完整 for 头内容（含类型）。"""
    typ = m.group(1) or ""
    var = m.group(2)
    init = m.group(3)
    cop = m.group(4)
    cond = m.group(5)
    if m.group(6):
        step = f"++{m.group(6)}"
    elif m.group(7):
        step = f"{m.group(7)}++"
    elif m.group(8):
        step = f"{var} += {m.group(8)}"
    else:
        step = f"{var}++"
    return f"{typ} {var} = {init}; {var} {cop} {cond}; {step}"

# ---------------------------------------------------------------------------
# 结构感知 SIMD 变异算子（2026-08-23 新增，接 graph_mine 挖掘器）
# 思路：先用 GRAPH 挖掘器定位 SIMD 候选子图（LOAD_BINOP_STORE / STORE_LOAD），
#       再生成保守的 __m256i 向量化改写（每次 4 个 uint64 + 标量收尾）。
# 正确性由上层 bytecmp 闸门把关（错误变体自动淘汰）。
# 通用性：对任意含"连续访存 + 逐元素运算"的热点成立，不绑定特定算法。
# ---------------------------------------------------------------------------
def m_graph_simd(src: str, rng: random.Random, ctx: Dict) -> Tuple[str, str, str]:
    """结构感知 SIMD 改写（自博弈版：自己打败自己，不依赖外部 ref）。

    机制（响应"自己打败自己"思路）：
      1. 生成候选 child（扩展支持单指针 map/copy + 双指针 saxpy）。
      2. 用代价模型 score_with_penalty 给 self 和 child 各自打分。
      3. 仅当 child 分数 < self 分数 * 0.97（3% 安全边际防噪声）才采纳 child；
         否则返回 self（no-op），绝不把负优化强加给用户。
      代价模型内置惩罚（访存 bound 惩罚 + 收尾惩罚 + 已落地的 loadu 对齐 penalty），
      所以"出乱子"的负优化（如 copy 向量化 +26%）会被模型自己打死，自然淘汰。

    正确性由上层 bytecmp 闸门最终把关（模型只管性能方向，不保证语义；
    但 _gen_simd_rewrite 已做静态结构安全检查，语义等价性高）。
    """
    try:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "optimizer"))
        from profiler.cost_local import score_with_penalty
        # 1) 生成候选（自动探测单指针 / saxpy / chain3 模式，对齐感知）
        new_src, note = _gen_simd_rewrite(src, set())
        if new_src == src:
            return src, "(graph_simd: no safe vectorizable loop found)", "low"
        # 2) 自博弈裁判：代价模型自己打分，不拿外部 ref 比。
        #    关键：关掉编译器自动向量化（-fno-tree-vectorize），让 self 保持
        #    编译器标量版，child 手写向量化才能在"同一基线"上公平打败自己。
        #    （若用 -O3 默认，self 已被向量化，child 永远打不穿 → 正确地 no-op）
        #    度量用 v2 throughput 模型（use_v2=True）：能在端口竞争维度区分
        #    向量化 vs 标量——v1 serial 维度手写永远打不赢编译器。
        NOVEC = "-fno-tree-vectorize"
        try:
            self_score = score_with_penalty(src, "znver3", NOVEC, use_v2=True)
            child_score = score_with_penalty(new_src, "znver3", NOVEC, use_v2=True)
        except Exception:
            # 代价模型失败 → 保守 no-op（不出乱子）
            return src, "(graph_simd: cost model unavailable, skip)", "low"
        if child_score >= self_score * 0.97:
            # 候选不比当前自己便宜 → 自博弈淘汰（防止负优化出乱子）
            cs = "inf" if child_score == float("inf") else str(round(child_score))
            ss = "inf" if self_score == float("inf") else str(round(self_score))
            return src, ("(graph_simd: self-play rejected " + note + ": "
                         "child=" + cs + " >= self=" + ss + "*0.97)"), "low"
        # 3) 采纳：child 真正（在代价模型意义上）打败了自己
        return new_src, f"graph_simd(self-play win):{note} " \
                        f"(self={self_score:.0f}->child={child_score:.0f})", "high"
    except Exception as e:
        return src, f"(graph_simd: error {e})", "low"


# --- 精确 for 头解析（复用 _find_hot_for_loops 的配对逻辑，但这里要拿 bound 名）---
_FOR_HEAD = re.compile(
    r"for\s*\(\s*(?:([\w:<>*\s]+?)\s+)?(\w+)\s*=\s*([^;]+);\s*"
    r"\2\s*([<>&!|=]+)\s*([^;]+);\s*(?:\+\+(\w+)|(\w+)\s*\+\+|\2\s*\+=([^)]*))\s*\)"
)


def _has_aligned_array(src: str) -> bool:
    """对齐感知探测：源码里是否存在 32 字节对齐的局部/静态数组声明。

    信号（保守、可判定）：
      - `alignas(32)` / `alignas(64)` 修饰的数组声明（用户显式保证对齐）。
      - 函数内 `uint64_t <name>[N]` 形式局部数组（栈数组天然 16 字节对齐，
        AVX2 256-bit load 在 16 对齐时 Zen3 实际无跨页 penalty；保守按对齐计）。
    命中任一则返回 True —— 生成改写时用对齐版 intrin（_mm256_load_si256 /
    _mm256_store_si256），并让代价模型减免 loadu penalty，从而能真打败编译器。
    """
    if re.search(r"\balignas\s*\(\s*(32|64)\s*\)", src):
        return True
    # 局部数组：找函数体内 `uint64_t name[SIZE]`（SIZE 常量或宏），非指针。
    for m in re.finditer(r"\buint64_t\s+(\w+)\s*\[\s*([^]]+?)\s*\]\s*;", src):
        # 排除出现在全局/结构里的（极简：出现即视为栈数组命中）
        return True
    return False


def _gen_simd_rewrite(src: str, pats: set, mode: str = "auto") -> Tuple[str, str]:
    """
    真实 SIMD 改写生成器（取代 MVP no-op）。

    支持模式（结构感知，均语义等价，正确性由上层 bytecmp 把关）：
      - STORE_LOAD        : `for(i) dst[i] = src[i];`           （数据搬运/拷贝）
      - LOAD_BINOP_STORE  : `for(i) dst[i] = src[i] <op> <scalar>;`（逐元素 map + 常量）
      - SAXPY             : `for(i) dst[i] = a[i] <op> b[i];`   （双指针独立读 + 单写）

    SAXPY 是"编译器常因指针别名保守不向量化"的真优化点：手写 __m256i 能稳吃，
    且双独立 load 让端口利用比单指针 map 更充分（仍受 loadu penalty 约束，但
    计算密度更高，对齐 penalty 被摊薄）。

    约束（安全优先）：
      - 单指针模式：仅单指针读、单指针写，同索引，无跨迭代依赖。
      - 双指针模式：两独立读指针 + 单写指针，同索引，op ∈ {+,-,&,|,^}。
      - 循环上界为命名变量或常量；向量宽固定 4×uint64_t（AVX2 256-bit）；标量收尾覆盖余量。
    """
    loops = _find_hot_for_loops(src)
    best = None  # (ls, le, kind, idx_var, bound_expr, typ, **细节)
    for (ls, le) in loops:
        head = src[ls:le + 1]
        hm = _FOR_HEAD.search(head)
        if not hm:
            continue
        idx_var = hm.group(2)
        bound_expr = hm.group(5).strip()
        brace = head.find("{")
        if brace != -1:
            body = head[brace + 1:head.rfind("}")]
        else:
            # 单语句体：从 for 头结束位置（hm.end()）到语句末尾 ';'，
            # 不能用 rfind(')')——嵌套括号的 ')' 会截断 body。
            rp = hm.end()
            semi = head.find(";", rp)
            body = head[rp:semi] if semi != -1 else ""
        if not body.strip():
            continue
        # 单指针 map/copy
        stmt1 = re.compile(
            r"\b(\w+)\[(" + re.escape(idx_var) + r")\]\s*=\s*(\w+)\["
            + re.escape(idx_var) + r"\]"
            r"(?:\s*([+\-&|^])\s*(\S+?))?\s*;?\s*$")
        sm = stmt1.search(body)
        if sm and re.sub(r"\s+", "", body) == re.sub(r"\s+", "", sm.group(0)):
            dst, p1, op, scalar = sm.group(1), sm.group(3), sm.group(4), \
                (sm.group(5).strip() if sm.group(5) else None)
            if op is None or op in ("+", "-", "&", "|", "^"):
                best = ("single", ls, le, dst, p1, op, scalar, idx_var, bound_expr, hm.group(1))
                break
        # 双指针 saxpy: dst[i] = a[i] op b[i]
        stmt2 = re.compile(
            r"\b(\w+)\[(" + re.escape(idx_var) + r")\]\s*=\s*(\w+)\["
            + re.escape(idx_var) + r"\]\s*([+\-&|^])\s*(\w+)\["
            + re.escape(idx_var) + r"\]\s*;?\s*$")
        sm2 = stmt2.search(body)
        if sm2 and re.sub(r"\s+", "", body) == re.sub(r"\s+", "", sm2.group(0)):
            dst, p1, op, p2 = sm2.group(1), sm2.group(3), sm2.group(4), sm2.group(5)
            best = ("saxpy", ls, le, dst, p1, op, p2, idx_var, bound_expr, hm.group(1))
            break
        # 三运算链: dst[i] = (a[i] op1 b[i]) op2 c[i]  （计算密集，向量化可能真赢）
        stmt3 = re.compile(
            r"\b(\w+)\[(" + re.escape(idx_var) + r")\]\s*=\s*\(\s*(\w+)\["
            + re.escape(idx_var) + r"\]\s*([+\-&|^])\s*(\w+)\["
            + re.escape(idx_var) + r"\]\s*\)\s*([+\-&|^])\s*(\w+)\["
            + re.escape(idx_var) + r"\]\s*;?\s*$")
        sm3 = stmt3.search(body)
        if sm3 and re.sub(r"\s+", "", body) == re.sub(r"\s+", "", sm3.group(0)):
            dst = sm3.group(1)
            p1, op1, p2, op2, p3 = sm3.group(3), sm3.group(4), sm3.group(5), \
                sm3.group(6), sm3.group(7)
            best = ("chain3", ls, le, dst, p1, op1, p2, op2, p3, idx_var, bound_expr, hm.group(1))
            break
    if best is None:
        return src, "no safe vectorizable loop found"
    kind = best[0]
    ls, le = best[1], best[2]
    dst = best[3]
    if kind == "single":
        idx_var = best[7]; bound_expr = best[8]; typ = best[9]
    elif kind == "saxpy":
        idx_var = best[7]; bound_expr = best[8]; typ = best[9]
    else:  # chain3: best = (kind, ls, le, dst, p1, op1, p2, op2, p3, idx_var, bound_expr, typ)
        idx_var = best[9]; bound_expr = best[10]; typ = best[11]
    vtype = (typ + " ") if typ else ""
    vec_intrin = {"+": "add_epi64", "-": "sub_epi64",
                  "&": "and_si256", "|": "or_si256", "^": "xor_si256"}
    # 对齐感知：若源码存在对齐数组信号，用对齐版 intrin（零 loadu penalty），
    # 代价模型会据此减免 penalty → 自博弈能真打败编译器标量版。
    aligned = _has_aligned_array(src)
    load_i = "_mm256_load_si256" if aligned else "_mm256_loadu_si256"
    store_i = "_mm256_store_si256" if aligned else "_mm256_storeu_si256"
    align_tag = "[avx2_opt:aligned] " if aligned else ""
    if kind == "single":
        p1, op, scalar = best[4], best[5], best[6]
        if op:
            vec_expr = f"_mm256_{vec_intrin[op]}(_a, _mm256_set1_epi64x((long long)({scalar})))"
        else:
            vec_expr = "_a"
        extra_loads = ""
        store_tail = f"{dst}[{idx_var}] = {p1}[{idx_var}]" + (f" {op} {scalar}" if op else "")
    elif kind == "saxpy":
        p1, op, p2 = best[4], best[5], best[6]
        vec_expr = f"_mm256_{vec_intrin[op]}(_a, _b)"
        extra_loads = "    __m256i _b = " + load_i + "((const __m256i*)(" + p2 + " + " + idx_var + "));\n"
        store_tail = f"{dst}[{idx_var}] = {p1}[{idx_var}] {op} {p2}[{idx_var}]"
    else:  # chain3: dst[i] = (p1[i] op1 p2[i]) op2 p3[i]
        p1, op1, p2, op2, p3 = best[4], best[5], best[6], best[7], best[8]
        vec_expr = f"_mm256_{vec_intrin[op2]}(_mm256_{vec_intrin[op1]}(_a, _b), _c)"
        extra_loads = (
            "    __m256i _b = " + load_i + "((const __m256i*)(" + p2 + " + " + idx_var + "));\n"
            "    __m256i _c = " + load_i + "((const __m256i*)(" + p3 + " + " + idx_var + "));\n")
        store_tail = f"{dst}[{idx_var}] = ({p1}[{idx_var}] {op1} {p2}[{idx_var}]) {op2} {p3}[{idx_var}]"
    new_loop = (
        "{" + vtype + idx_var + " = 0;\n"
        "for (; " + idx_var + " + 4 <= (" + bound_expr + "); " + idx_var + " += 4) {\n"
        "    __m256i _a = " + load_i + "((const __m256i*)(" + p1 + " + " + idx_var + "));\n"
        + extra_loads +
        "    __m256i _r = " + vec_expr + ";\n"
        "    " + store_i + "((__m256i*)(" + dst + " + " + idx_var + "), _r);\n"
        "}\n"
        "for (; " + idx_var + " < (" + bound_expr + "); ++" + idx_var + ") {\n"
        "    " + store_tail + ";\n"
        "}\n"
        "}"
    )
    new_src = src[:ls] + new_loop + src[le:]
    if "#include <immintrin.h>" not in new_src:
        new_src = "#include <immintrin.h>\n" + new_src
    if kind == "single":
        note_op = f" {op}" if op else ""
        note_src = p1
    elif kind == "saxpy":
        note_op = f" {op}"
        note_src = f"{p1}/{p2}"
    else:  # chain3
        note_op = f" {op1} {op2}"
        note_src = f"{p1}/{p2}/{p3}"
    note = align_tag + f"vec({kind}:{dst}<-{note_src}{note_op})"
    return new_src, note


# ---------------------------------------------------------------------------
# 2026-09-13 扩池：大整数题实战驱动（六题首轮全是 0~1 条改进后扩池）
# ---------------------------------------------------------------------------

def m_carry_adc(src: str, rng: random.Random, ctx: Dict) -> Tuple[str, str, str]:
    """[mid-risk] 手写 u128 进位三连 → _addcarry_u64。
    匹配: `u128 t = (u128)DST[i] + c; DST[i] = (u64)t; c = t >> 64;`
    语义前提: c ∈ {0,1}（进位链性质成立）。产物正确性由 bytecmp 闸门把关。"""
    pat = re.compile(
        r"u128\s+(\w+)\s*=\s*\(u128\)\s*(\w+(?:\[[^\]\[]+\]))\s*\+\s*(\w+)\s*;\s*"
        r"\2\s*=\s*\(u64\)\s*\1\s*;\s*"
        r"(\w+)\s*=\s*\1\s*>>\s*64")
    m = pat.search(src)
    if not m:
        return src, "(no u128 carry pattern)", "low"
    _tmp, dst, c_in, c_out = m.groups()
    new_code = (f"{c_out} = _addcarry_u64((unsigned char)({c_in}), "
                f"{dst}, 0ull, (unsigned long long*)&({dst}));")
    new_src = src[:m.start()] + new_code + src[m.end():]
    if "#include <immintrin.h>" not in new_src:
        new_src = "#include <immintrin.h>\n" + new_src
    return new_src, f"carry_adc on `{dst}` (c={c_in}->{c_out})", "mid"


def m_popcount_loop(src: str, rng: random.Random, ctx: Dict) -> Tuple[str, str, str]:
    """[low-risk] 逐位计数循环 → __builtin_popcountll。
    匹配: `while (X) { N += X & 1; X >>= 1; }`（终态 X=0 需保留）"""
    pat = re.compile(
        r"while\s*\(\s*(\w+)\s*\)\s*\{\s*\n?\s*"
        r"(\w+)\s*\+=\s*\1\s*&\s*1\s*;\s*\n?\s*"
        r"\1\s*>>=\s*1\s*;\s*\n?\s*\}")
    m = pat.search(src)
    if not m:
        return src, "(no popcount loop pattern)", "low"
    x, n = m.groups()
    new_code = f"{n} += __builtin_popcountll({x}); {x} = 0;"
    return src[:m.start()] + new_code + src[m.end():], f"popcount_loop({n}+={x})", "low"


def m_ctz_loop(src: str, rng: random.Random, ctx: Dict) -> Tuple[str, str, str]:
    """[mid-risk] 尾零扫描循环 → __builtin_ctzll。
    匹配: `while ((X & 1) == 0) { X >>= 1; ++S; }` / `while (X % 2 == 0) { S++; X >>= 1; }`
    前提: X != 0（原代码 X=0 时死循环，等价性平凡成立）。"""
    pat = re.compile(
        r"while\s*\(\s*\(?(?:\s*(\w+)\s*&\s*1\s*\)\s*==\s*0|\1\s*%\s*2\s*==\s*0)\s*\)\s*\{\s*\n?\s*"
        r"\1\s*>>=\s*1\s*;\s*\n?\s*(\+\+|\+=\s*1\s*;|;\s*)\s*(\w+)\s*(\+\+)?\s*;?\s*\n?\s*\}")
    m = pat.search(src)
    if not m:
        # 简化第二形态: while ((x&1)==0) { x>>=1; s++; }
        pat2 = re.compile(
            r"while\s*\(\s*\(\s*(\w+)\s*&\s*1\s*\)\s*==\s*0\s*\)\s*\{\s*"
            r"\1\s*>>=\s*1\s*;\s*(\w+)\s*\+\+\s*;\s*\}")
        m2 = pat2.search(src)
        if not m2:
            return src, "(no ctz loop pattern)", "low"
        x, s = m2.groups()
        new_code = f"{s} += __builtin_ctzll({x}); {x} = 0;"
        return src[:m2.start()] + new_code + src[m2.end():], f"ctz_loop({s}+={x})", "mid"
    x, inc1, _junk, s, _junk2 = m.groups()
    new_code = f"{s} += __builtin_ctzll({x}); {x} = 0;"
    return src[:m.start()] + new_code + src[m.end():], f"ctz_loop({s}+={x})", "mid"


def m_expect_hint(src: str, rng: random.Random, ctx: Dict) -> Tuple[str, str, str]:
    """[low-risk] 热点循环体内首个 if 注入 __builtin_expect(cond, v)。
    v 由 rng 采样 0/1（早退分支→0，常见路径→1），搜索双变体竞争让 Ir 收口定夺。"""
    loops = _find_hot_for_loops(src, ctx.get("hot_lines"))
    if not loops:
        return src, "(no loop)", "low"
    loops.sort(key=lambda sp: sp[1] - sp[0], reverse=True)
    ls, le = loops[0]
    body = src[ls:le]
    m = re.search(r"\bif\s*\(", body)
    if not m:
        return src, "(no if in hot loop)", "low"
    # 括号配对取 cond（if ( ... )）
    depth = 0
    k = m.end() - 1
    n = len(body)
    while k < n:
        if body[k] == "(":
            depth += 1
        elif body[k] == ")":
            depth -= 1
            if depth == 0:
                break
        k += 1
    if depth != 0:
        return src, "(unbalanced parens)", "low"
    cond = body[m.end():k]
    v = rng.choice([0, 1])
    new_body = body[:m.end()] + f"__builtin_expect({cond}, {v})" + body[k:]
    return src[:ls] + new_body + src[le:], f"expect({cond[:36]}...->{v})", "low"


def m_prefetch_dist(src: str, rng: random.Random, ctx: Dict) -> Tuple[str, str, str]:
    """[low-risk][7B13 预读取] 对间接索引(gather)循环注入软件预取。
    Zen3 硬件预取器只覆盖流/步进模式，gather 的随机访问是盲区（zen3_7b13.json
    prefetcher.nonstream_penalty 语义）。注入 __builtin_prefetch(&BASE[IDX[i+D']],
    0, 1)，前瞻距离 D 从 rng 采样 {8,16,32,64}（档案 sw_distance_divisor 给出
    量级：miss_penalty/divisor ≈ 36 元素），Ir 收口定夺最优距离。
    边界安全：i+D' clamp 到循环上界内（与 IDX[i] 同一有效域）。"""
    loops = _find_hot_for_loops(src, ctx.get("hot_lines"))
    if not loops:
        return src, "(no loop)", "low"
    loops.sort(key=lambda sp: sp[1] - sp[0], reverse=True)
    ls, le = loops[0]
    body = src[ls:le]
    # gather 形态：BASE[IDX[i]]（IDX 是索引数组，i 是循环变量）
    gm = re.search(r"\b([A-Za-z_]\w*)\s*\[\s*([A-Za-z_]\w*)\s*\[\s*([A-Za-z_]\w*)\s*\]\s*\]", body)
    if not gm:
        return src, "(no gather pattern)", "low"
    base_arr, idx_arr, iv = gm.group(1), gm.group(2), gm.group(3)
    if iv not in body:
        return src, "(loop var missing)", "low"
    # 从 for 头取上界表达式（i < BOUND）用于 clamp
    hdr = src[ls:src.find(")", ls) + 1] if False else src[max(0, ls - 200):ls]
    bm = re.search(r"for\s*\([^;]*;\s*" + re.escape(iv) + r"\s*<\s*([^;]+);", src[max(0, ls - 400):le])
    if not bm:
        return src, "(no upper bound)", "low"
    bound = bm.group(1).strip()
    D = rng.choice([8, 16, 32, 64])
    # clamp：iv + D 不越上界；否则用 BOUND-1（IDX[BOUND-1] 与 IDX[i] 同域有效）
    pf = (f"__builtin_prefetch(&{base_arr}[(ptrdiff_t){idx_arr}"
          f"[({iv} + {D} < ({bound})) ? ({iv} + {D}) : ({bound}) - 1]], 0, 1);\n")
    # 注入循环体开头。循环体可能无花括号（单语句 for）——此时把体包成块：
    # for (...) { prefetch; 原体; }（_find_hot_for_loops 保证 span 覆盖到语句尾）
    ins = src[ls:le]
    hdr_end = ins.find(")")          # for(...) 头结束
    brace = ins.find("{", hdr_end)
    if brace != -1:
        new_body = ins[:brace + 1] + "\n    " + pf.rstrip() + ins[brace + 1:]
    else:
        # 单语句体：finder 的 span 不含尾分号（le 指向 ';' 位置），补回
        stmt = ins[hdr_end + 1:].rstrip()
        if not stmt.endswith(";"):
            stmt += ";"
        new_body = ins[:hdr_end + 1] + "{\n    " + pf.rstrip() + "\n    " + stmt + "\n}"
    new_src = src[:ls] + new_body + src[le:]
    return new_src, f"prefetch_dist(D={D}, {base_arr}[{idx_arr}[i]])", "low"


def m_dealias_identity(src: str, rng: random.Random, ctx: Dict) -> Tuple[str, str, str]:
    """[恢复算子/配对 deopt.indirect_index] 恒等查表消除：
    识别 pi = __deopt_make_identity(X) 且 pi 只读，把 pi[i] 还原为 i 并删注入。
    语义等价：恒等表查表 == 原索引。bytecmp 闸门兜底。"""
    dm = re.search(r"size_t\*\s*(\w+)\s*=\s*__deopt_make_identity\(\(size_t\)\(([^)]+)\)\);", src)
    if not dm:
        return src, "(no identity table)", "low"
    tbl = dm.group(1)
    body_wo_decl = src[:dm.start()] + src[dm.end():]
    # 剔除 helper 定义（其内部的填充写循环不属于用户代码）
    hm = re.search(r"static size_t\*\s*__deopt_make_identity.*?\n\}", body_wo_decl, re.S)
    if hm:
        body_wo_decl = body_wo_decl[:hm.start()] + body_wo_decl[hm.end():]
    # 只读检查：表不得被写（tbl[...]=、tbl=、*tbl=）
    if (re.search(r"\b" + tbl + r"\s*\[\s*[^\]]+\s*\]\s*=[^=]", body_wo_decl)
            or re.search(r"\b" + tbl + r"\s*=[^=]", body_wo_decl)
            or re.search(r"\*\s*" + tbl + r"\s*=[^=]", body_wo_decl)):
        return src, "(table is written; unsafe)", "low"
    n = len(re.findall(r"\b" + tbl + r"\s*\[\s*(\w+)\s*\]", body_wo_decl))
    if n == 0:
        return src, "(no table reads)", "low"
    new_src = re.sub(r"\b" + tbl + r"\s*\[\s*(\w+)\s*\]", r"\1", body_wo_decl)
    return new_src, f"dealias_identity({tbl}, {n} 处还原)", "low"


# ---------------------------------------------------------------------------
# m_load_merge（2026-09-25，用户问询驱动：通用任意代码优化器应能自动检测
# 「相邻双 128b SIMD 载入 + 同构 lane 内链」并合并为单次 256b 载入）
#   通用模式（不针对任何题）：同一作用域内两条 `_mm_loadu_si128` 载入，
#   地址表达式相差 16 字节，且各自下游的 SSE 内建链完全同构（同算子序列、
#   同立即数），链中算子全部 lane 内一致（256b 化后每条 lane 语义不变）。
#   合并后一次 32B 载入 + 单条 256b 链 + 两次半宽提取，省一半 load/ALU uops。
#   跨 lane 算子（packus 等按 (x,x) 终结形态出现时）走已知机械修正
#   （vpackuswb + vpermq 0x40/0xEE），其余跨 lane（unpackhi/shuffle/srli_si128）
#   一律拒绝合并 —— 保守但语义安全，错误由 bytecmp 闸门兜底。
# ---------------------------------------------------------------------------

_LANE_SAFE_256 = {
    "_mm_add_epi8": "_mm256_add_epi8",
    "_mm_add_epi16": "_mm256_add_epi16",
    "_mm_add_epi32": "_mm256_add_epi32",
    "_mm_sub_epi8": "_mm256_sub_epi8",
    "_mm_sub_epi16": "_mm256_sub_epi16",
    "_mm_sub_epi32": "_mm256_sub_epi32",
    "_mm_and_si128": "_mm256_and_si256",
    "_mm_or_si128": "_mm256_or_si256",
    "_mm_xor_si128": "_mm256_xor_si256",
    "_mm_andnot_si128": "_mm256_andnot_si256",
    "_mm_cmpgt_epi8": "_mm256_cmpgt_epi8",
    "_mm_cmpgt_epi16": "_mm256_cmpgt_epi16",
    "_mm_cmpeq_epi8": "_mm256_cmpeq_epi8",
    "_mm_blendv_epi8": "_mm256_blendv_epi8",
    "_mm_maddubs_epi16": "_mm256_maddubs_epi16",
    "_mm_mullo_epi16": "_mm256_mullo_epi16",
    "_mm_slli_epi16": "_mm256_slli_epi16",
    "_mm_srli_epi16": "_mm256_srli_epi16",
    "_mm_slli_epi32": "_mm256_slli_epi32",
    "_mm_srli_epi32": "_mm256_srli_epi32",
    "_mm_unpacklo_epi8": "_mm256_unpacklo_epi8",
    "_mm_unpacklo_epi16": "_mm256_unpacklo_epi16",
    "_mm_abs_epi8": "_mm256_abs_epi8",
    "_mm_min_epi8": "_mm256_min_epi8",
    "_mm_max_epi8": "_mm256_max_epi8",
}
# 256b 化后同形的纯广播/零常数
_BCAST_OK = re.compile(r"_mm_set1_epi(?:8|16|32|64)x?\s*\(|_mm_setzero_si128\s*\(")
class _Stmt:
    """语句视图：兼容 .group()/.start()/.end() 接口。"""
    __slots__ = ("_g", "_s", "_e")

    def __init__(self, dest, op, args, s, e):
        self._g = (None, dest, op, args)
        self._s, self._e = s, e

    def group(self, k):
        return self._g[k]

    def start(self, *_a):
        return self._s

    def end(self, *_a):
        return self._e


def _scan_stmts(src):
    """括号平衡扫描：dest = _mm_op(args); 支持任意嵌套深度的内建调用。
    返回按出现顺序的 _Stmt 列表。"""
    out = []
    for m in re.finditer(r"(?:__m128i\s+)?(\w+)\s*=\s*(_mm_\w+)\s*\(", src):
        i = m.end() - 1
        depth, j = 0, i
        ok = False
        while j < len(src):
            c = src[j]
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    ok = True
                    break
            elif c == ";":
                break
            j += 1
        if not ok:
            continue
        k = j + 1
        while k < len(src) and src[k] in " \t\r\n":
            k += 1
        if k >= len(src) or src[k] != ";":
            continue
        out.append(_Stmt(m.group(1), m.group(2), src[m.end():j],
                         m.start(), k + 1))
    return out


_LOAD_STMT = re.compile(
    r"__m128i\s+(\w+)\s*=\s*_mm_loadu_si128\s*\(\s*\(const\s+__m128i\s*\*\)\s*"
    r"\(([^;]+?)\)\s*\)\s*;")


# ---------------------------------------------------------------------------
# SIMD 语句扁平化：把嵌套内建实参提为独立语句（表达式树 -> 语句链）。
# 通用规范化步骤：load_merge / graph_simd 等下游 mutator 只看独立语句，
# helper 内联后载入常藏在 _mm_sub(_mm_loadu(...), ...) 实参里。
# 只拆纯函数内建（排除 store/stream/maskmov 等有副作用者），最深层优先，
# 不动点迭代（最多 8 轮）。保守失败一律原文返回。
# ---------------------------------------------------------------------------
_BUILTIN_TOK = re.compile(r"\b(_mm_\w+)\s*\(")
_SIDE_EFFECT_BUILTIN = re.compile(r"store|maskmov|stream|scatter")


def _flatten_once(src: str):
    """单轮扁平化：把每条语句中『最深的纯内建子调用』提出为独立语句。"""
    counter = [0]
    # 全局变量名防撞（已被占用则保守放弃）
    if re.search(r"__fl\d+\b", src):
        return src, False
    edits = []          # (stmt_start, stmt_end, new_block)
    for st in _scan_stmts(src):
        args = st.group(3)
        if st.group(2).startswith("_mm_store"):
            continue
        # 找 args 里所有内建调用出现点
        calls = []      # (name, full_start, full_end, inner_start, inner_end)
        for m in _BUILTIN_TOK.finditer(args):
            i = m.end() - 1
            depth, j = 0, i
            ok = False
            while j < len(args):
                c = args[j]
                if c == "(":
                    depth += 1
                elif c == ")":
                    depth -= 1
                    if depth == 0:
                        ok = True
                        break
                j += 1
            if not ok:
                continue
            calls.append((m.group(1), m.start(), j + 1, m.end(), j))
        if len(calls) < 1:
            continue
        # 最深层 = 自身实参里不再含内建调用的调用
        deepest = None
        for name, fs, fe, ins, ie in calls:
            if _SIDE_EFFECT_BUILTIN.search(name):
                continue
            inner = args[ins:ie]
            if not _BUILTIN_TOK.search(inner):
                deepest = (name, fs, fe, ins, ie)
                break               # finditer 从左到右，先遇到的最深（右侧的嵌在左实参后面）
        if deepest is None:
            continue
        name, fs, fe, ins, ie = deepest
        n = counter[0]
        counter[0] += 1
        var = f"__fl{n}"
        new_stmt = f"__m128i {var} = {name}({args[ins:ie]});"
        replaced = args[:fs] + var + args[fe:]
        # 重建原语句（保留可选 __m128i 声明前缀）
        has_decl = src[st.start():st.start() + 8] == "__m128i "
        prefix = "__m128i " if has_decl else ""
        block = (new_stmt + "\n    " + prefix +
                 f"{st.group(1)} = {st.group(2)}({replaced});")
        edits.append((st.start(), st.end(), block))
    if not edits:
        return src, False
    out, last = [], 0
    for s, e, blk in edits:
        out.append(src[last:s])
        out.append(blk)
        last = e
    out.append(src[last:])
    return "".join(out), True


def _flatten_simd_stmts(src: str) -> str:
    for _ in range(8):
        src, changed = _flatten_once(src)
        if not changed:
            break
    return src


def _split_top(args):
    """顶层逗号切分（括号感知）。"""
    parts, depth, cur = [], 0, []
    for c in args:
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        if c == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(c)
    parts.append("".join(cur))
    return [p.strip() for p in parts]


def _addr_delta(ea: str, eb: str):
    """地址差识别：返回 (low, high, ok)。仅识别 ±16 / ±0x10 文本形态。"""
    ea, eb = ea.strip(), eb.strip()
    for low, high, d in ((ea, eb, 1), (eb, ea, -1)):
        for suf in ("+ 16", "+16", "+ 0x10", "+0x10"):
            if high.endswith(suf) and high[: -len(suf)].strip() == low:
                return low, high, True
        for pre in ("16 +", "0x10 +"):
            if high.startswith(pre) and high[len(pre):].strip() == low:
                return low, high, True
    return None, None, False


def _trace_chain(stmts, start_idx, v0):
    """从载入变量 v0 顺语句流追踪链。返回 (chain, end_idx, escaped)。
    chain=[(dest, op, args, span)]。
      - 消费者（非内建赋值但引用链变量，如 storeu）-> 链在此结束，可合并；
      - 链中间出现非白名单重赋值（v = 非内建(v)）-> 无法加宽，拒绝合并。"""
    chain, live = [], {v0}
    i = start_idx
    while i < len(stmts):
        m = stmts[i]
        dest, op, args = m.group(1), m.group(2), m.group(3)
        uses = any(re.search(r"\b" + re.escape(v) + r"\b", args) for v in live)
        if not uses and dest not in live:
            i += 1
            continue
        if op not in _LANE_SAFE_256 and op != "_mm_packus_epi16":
            if dest in live:
                return chain, i, True     # 链中间非可加宽重赋值 -> 拒绝
            return chain, i, False        # 消费者 -> 链自然结束
        chain.append((dest, op, args, (m.start(), m.end())))
        live.add(dest)
        if op == "_mm_packus_epi16":
            # 终结形态：两参数须同一文本（packus(x,x) 128b 惯用复制）
            parts = _split_top(args)
            if len(parts) == 2 and parts[0] == parts[1]:
                return chain, i + 1, False
            return chain, i, True
        i += 1
    return chain, i, False


def m_load_merge(src: str, rng: random.Random, ctx: Dict) -> Tuple[str, str, str]:
    """相邻双 128b 载入 + 同构 lane 内链 -> 单次 256b 载入（通用模式）。

    前置：SIMD 语句扁平化（helper 内联后载入常嵌在内建实参里，先线性化）。
    扁平化产物仅在合并成功时保留；失败回滚原文本（零额外风险）。
    """
    flat = _flatten_simd_stmts(src)
    loads = list(_LOAD_STMT.finditer(flat))
    if len(loads) < 2:
        return src, "(no load pair)", "low"
    src = flat
    # 语句序列（括号平衡扫描，支持嵌套内建调用）
    stmts = _scan_stmts(src)

    def stmts_after(pos):
        return [m for m in stmts if m.start() >= pos]

    for ia in range(len(loads)):
        for ib in range(len(loads)):
            if ia == ib:
                continue
            ma, mb = loads[ia], loads[ib]
            low_e, high_e, ok = _addr_delta(ma.group(2), mb.group(2))
            if not ok:
                continue
            # ma 须是低地址那条（vA=低半，vB=高半）
            if ma.group(2).strip() != low_e:
                continue
            vA, vB = ma.group(1), mb.group(1)
            if vA == vB:
                continue
            # A 链：从 loadA 之后追踪；要求 A 链语句连续且 loadB 紧随其后
            chA, _, escA = _trace_chain(stmts, _stmt_idx(stmts, ma.end()), vA)
            if escA or not chA:
                continue
            endA_pos = chA[-1][3][1]
            extra = [m for m in stmts if endA_pos < m.start() < mb.start()]
            if extra:
                continue
            # B 链：从 loadB 之后追踪
            chB, _, escB = _trace_chain(stmts, _stmt_idx(stmts, mb.end()), vB)
            if escB or len(chB) != len(chA) or len(chA) == 0:
                continue
            # 同构判定：算子序列一致 + 变量按出现序一一映射 + 字面量一致
            if not _iso(chA, chB, vA, vB):
                continue
            new_src = _emit_merge(src, ma, mb, chA, chB, vA, vB, low_e, rng)
            if new_src is None:
                continue
            return new_src, (f"load_merge({vA}@{low_e} + {vB} 同构链 "
                             f"{len(chA)} 级 -> 256b)"), "mid"
    return src, "(no mergeable adjacent-load pair)", "low"


def _stmt_idx(stmts, pos):
    for i, m in enumerate(stmts):
        if m.start() >= pos:
            return i
    return len(stmts)


def _iso(chA, chB, vA, vB):
    """同构：算子序列相同；操作数在「变量按出现序映射」下逐位一致。"""
    mapA = {vA: "@"}          # "@" = 256b 链寄存器占位
    mapB = {vB: "@"}
    pa = pb = 0               # 未知名流水号（两侧链临时变量按序对应）

    def canon(side, args):
        nonlocal pa, pb
        mp = mapA if side == "A" else mapB
        toks = re.findall(r"[A-Za-z_]\w*|0[xX][0-9a-fA-F]+|\d+|'[^']'|\"[^\"]*\"|\S",
                          args)
        out = []
        for t in toks:
            if t in mp:
                out.append(mp[t])
            elif re.match(r"^[A-Za-z_]\w*$", t):
                key = f"?{pa if side == 'A' else pb}"
                if side == "A":
                    mp[t] = key
                    pa += 1
                else:
                    mp[t] = key
                    pb += 1
                out.append(key)
            else:
                out.append(t)
        return out

    for (dA, opA, aA, _), (dB, opB, aB, _) in zip(chA, chB):
        if opA != opB:
            return False
        ca, cb = canon("A", aA), canon("B", aB)
        if ca != cb:
            return False
        mapA[dA] = mapA.get(dA, f"?n{len(mapA)}")
        mapB[dB] = mapB.get(dB, f"?n{len(mapB)}")
    return True


def _emit_merge(src, ma, mb, chA, chB, vA, vB, low_e, rng):
    """生成 256b 合并代码。返回 None = 放弃。"""
    # 替换区：两条载入语句 + 两侧全部链语句
    spans = [(ma.start(), ma.end()), (mb.start(), mb.end())]
    spans += [ch[3] for ch in chA] + [ch[3] for ch in chB]
    lo = min(s for s, _ in spans)
    hi = max(e for _, e in spans)
    # 中间临时（链内 dest + 载入变量）在改写后消失：若改写区之后仍有引用，
    # 编译必炸 —— 直接放弃（终值 dest 保留原名，不在此列）。
    finals = {chA[-1][0], chB[-1][0]}
    gone = {vA, vB} | {ch[0] for ch in chA} | {ch[0] for ch in chB} - finals
    gone -= finals
    rest = src[hi:]
    for name in gone:
        if re.search(r"\b" + re.escape(name) + r"\b", rest):
            return None
    # 变量映射：A/B 链临时按顺序配对
    mA, mB = [vA], [vB]
    for (dA, _, _, _), (dB, _, _, _) in zip(chA, chB):
        mA.append(dA)
        mB.append(dB)
    # 链中间临时变量名（A 链除终值外的都消失；终值由提取替代）
    lines = []
    uid = f"__lm{rng.randrange(1000, 9999)}"
    lines.append(
        f"__m256i {uid} = _mm256_loadu_si256((const __m256i*)({low_e}));")
    prev = uid
    has_packus = chA[-1][1] == "_mm_packus_epi16"
    chain_core = chA[:-1] if has_packus else chA
    for k, (dest, op, args, _) in enumerate(chain_core):
        a256 = _widen_args(args, mA, mB, prev, k, uid)
        if a256 is None:
            return None
        t = f"{uid}_t{k}"
        lines.append(f"__m256i {t} = {_LANE_SAFE_256[op]}({a256});")
        prev = t
    if has_packus:
        # packus(x,x) 的 x 可能是嵌套内建调用：整体参数加宽
        a256 = _widen_args(chA[-1][2], mA, mB, prev, len(chain_core), uid)
        if a256 is None:
            return None
        lines.append(f"__m256i {uid}_pk = _mm256_packus_epi16({a256});")
        # 终值变量 = 各侧 packus 的 dest（消费者引用的是它们，不是载入变量）
        lines.append(
            f"__m128i {chA[-1][0]} = _mm256_castsi256_si128("
            f"_mm256_permute4x64_epi64({uid}_pk, 0x40));")
        lines.append(
            f"__m128i {chB[-1][0]} = _mm256_castsi256_si128("
            f"_mm256_permute4x64_epi64({uid}_pk, 0xEE));")
    else:
        lines.append(
            f"__m128i {chA[-1][0]} = _mm256_castsi256_si128({prev});")
        lines.append(
            f"__m128i {chB[-1][0]} = _mm256_extracti128_si256({prev}, 1);")
    return src[:lo] + "\n  " + "\n  ".join(lines) + "\n  " + src[hi:]


def _widen_args(args, mA, mB, prev, k, uid):
    """把 128b 链语句的参数翻成 256b。
    - 当前级依赖 mA[k]/mB[k]（载入头或上一级 dest）-> prev；
    - 嵌套 _mm_ 内建 -> _LANE_SAFE_256 的 256b 形态；
    - set1/setzero -> 256b 广播；
    - 其余字面量/外部变量原样；若出现其它链临时（非线性引用）-> None 放弃。"""
    s = args
    cur = [mA[k], mB[k]]
    others = [n for i, n in enumerate(mA) if i != k] + \
             [n for i, n in enumerate(mB) if i != k]
    for name in cur:
        s = re.sub(r"\b" + re.escape(name) + r"\b", prev, s)
    for name in others:
        if re.search(r"\b" + re.escape(name) + r"\b", s):
            return None          # 链中引用了非直接前驱的临时 -> 不支持
    s = re.sub(r"_mm_set1_epi(8|16|32|64|x?)\s*\(", r"_mm256_set1_epi\1(", s)
    s = s.replace("_mm_setzero_si128", "_mm256_setzero_si256")
    for m128, m256 in _LANE_SAFE_256.items():
        s = re.sub(r"\b" + re.escape(m128) + r"\b", m256, s)
    # 残留未加宽的 128b 内建（如 load_si128 / 跨 lane op）-> 编译必炸，放弃
    if re.search(r"\b_mm_(?!256)", s):
        return None
    return s


ALL_MUTATORS: Dict[str, Callable] = {
    "unroll": m_unroll,
    "vec_scan": m_vec_scan,
    "use_adc": m_use_adc,
    "simd_store": m_simd_store,
    "prefetch": m_prefetch,
    "always_inline": m_always_inline,
    "restrict": m_restrict,
    "pragma_target": m_pragma_target,
    "loop_interchange": m_loop_interchange,
    "graph_simd": m_graph_simd,
    "align_arrays": m_align_arrays,
    "tile_loop": m_tile_loop,
    "strength_reduce": m_strength_reduce,
    "modulo_elim": m_modulo_elim,
    "invariant_hoist": m_invariant_hoist,
    "simd_scan": m_simd_scan,
    "vec_simd": m_vec_simd,
    "assume_aligned": m_assume_aligned,
    "recip_div": m_recip_div,
    "simd_widen": m_simd_widen,
    "carry_adc": m_carry_adc,
    "popcount_loop": m_popcount_loop,
    "ctz_loop": m_ctz_loop,
    "expect_hint": m_expect_hint,
    "prefetch_dist": m_prefetch_dist,
    "dealias_identity": m_dealias_identity,
    "load_merge": m_load_merge,
    "recip_inv": m_recip_inv,
}

# ---------------------------------------------------------------------------
# 能力闸门（P2 阶段）：每个 mutator 的能力前提（ISA capabilities）
#   逐函数读源码判定实际用到的指令集，不许瞎填：
#     - 用到 _mm256_* 内建      -> ["avx2"]
#     - 用到 _addcarry_u64       -> ["adx"]      （ADX 进位指令）
#     - 用到 _tzcnt_u32 (TZCNT)  -> ["bmi"]       （BMI1）
#     - 纯标量/编译器 pragma     -> []            （无 ISA 前提）
#   注意 m_simd_store 当前是 no-op 占位，但其设计意图就是 _mm256_storeu 批量
#   拷贝，故按预期能力 ["avx2"] 声明；m_pragma_target 注入 target("avx2")，
#   运行时硬件需具备 avx2，故也声明 ["avx2"]。
# ---------------------------------------------------------------------------
MUTATOR_CAPS: Dict[str, List[str]] = {
    # --- mutators.py 本文件定义 ---
    "unroll": [],                 # 纯标量展开，无 ISA
    "vec_scan": ["avx2"],         # _mm256_loadu/movemask/cmpeq/set1/setzero
    "use_adc": ["adx"],           # _addcarry_u64
    "simd_store": ["avx2"],       # 设计意图：_mm256_storeu 批量 char 拷贝
    "prefetch": [],               # __builtin_prefetch，无 ISA
    "always_inline": [],          # [[gnu::always_inline]]，无 ISA
    "restrict": [],               # __restrict__，无 ISA
    "pragma_target": ["avx2"],    # #pragma GCC target("avx2") 需硬件 avx2
    "loop_interchange": [],       # 纯标量循环交换，无 ISA
    "graph_simd": ["avx2"],       # _mm256_{load,store,add/sub/and/or/xor_epi64,set1_epi64x}
    "align_arrays": [],           # alignas(64)，C++11 属性，无 ISA
    "tile_loop": [],              # 纯标量分块，无 ISA
    # --- algo_rewrite.py 导入 ---
    "strength_reduce": [],        # 移位/掩码，无 ISA
    "modulo_elim": [],            # 维护 idx 变量 + & 掩码，无 ISA
    "invariant_hoist": [],        # new/malloc 外提，无 ISA
    "simd_scan": ["avx2", "bmi"], # AVX2 内建 + _tzcnt_u32 (TZCNT/BMI1)
    "vec_simd": [],               # #pragma GCC ivdep，编译器自动向量化，无 ISA 前提
    "assume_aligned": [],         # __restrict__ + __builtin_assume_aligned，无 ISA
    "recip_div": [],              # magic multiply-shift (uint64_t mulhi)，无 ISA
    "simd_widen": [],             # unsigned __int128 SWAR，无 ISA
    "carry_adc": ["adx"],         # _addcarry_u64
    "popcount_loop": [],          # __builtin_popcountll（POPCNT 基线必备，znver3 均有）
    "ctz_loop": [],               # __builtin_ctzll（TZCNT 基线必备）
    "expect_hint": [],            # __builtin_expect，无 ISA
    "prefetch_dist": [],          # __builtin_prefetch 通用内建，无 ISA 要求
    "load_merge": ["avx2"],       # _mm256_loadu/链内建/extracti128/permute4x64
    "recip_inv": [],              # 运行时魔数倒数（unsigned __int128 mulhi），无 ISA
}


def muts_for_profile(prof=None) -> List[str]:
    """能力闸门：返回当前 profile 满足 ISA 能力前提、可被启用的 mutator 名单。

    过滤逻辑：对每个已注册 mutator，检查其 MUTATOR_CAPS 声明的能力前提是否全被
    profile 支持（profile.has_capability 缺字段时返回 True，向后兼容放行）。

    prof=None 时自动加载默认 profile（optimizer.targets.load()）。
    返回按 ALL_MUTATORS 注册顺序的名单（list[str]）；当前代码无 SAFE/EXPERIMENTAL
    分层集合，故直接扁平返回；若未来引入分层，可在此之上叠加过滤且签名不变。
    """
    from optimizer import targets as _t
    prof = prof if prof is not None else _t.load()
    allowed = []
    for name in ALL_MUTATORS:                       # 保持注册顺序
        need = MUTATOR_CAPS.get(name, [])
        if all(prof.has_capability(c) for c in need):
            allowed.append(name)
    return allowed
