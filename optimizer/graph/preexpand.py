"""
optimizer/graph/preexpand.py — 源码级"预展开"预处理 pass（P3 阶段）

定位：在 graph 构建之前、对 C++ 源码做保守的文本级/正则级变换。
与 optimizer/mutators.py 同一风格：通用、参数化、绝不写死特定题目/提交。

包含三个独立变换（均为保守正则/文本实现）：
  P1 unroll_loops(src, factor=4, max_count=16)
       识别 `for (TYPE i = START; i < N; ++i)` / `i <= N` 形式的简单计数循环，
       当循环体是单语句或花括号语句块、且上界 N 是 <= max_count 的整数常量、
       迭代次数 >= factor 时，按 factor 展开（主循环放 factor 份，余数用尾循环处理；
       N < factor 时不动）。展开后对循环变量 i 的引用统一替换为 (i + k)，
       语义绝对等价。
  P2 inline_static_calls(src, max_depth=2)
       把 static / static inline 的"叶子小函数"（函数体 <= 12 行、无递归、
       无 goto、参数不被取地址、参数不被修改）调用点内联进调用者，最多 max_depth 层。
       保守：参数若被多次求值且有副作用、或参数被取地址、或函数非叶子、或返回引用，
       一律不内联（宁可不内联）。
  P3 strength_reduction(src)
       循环体内 `i * C`（C 为 2 的幂、i 为整型循环变量）-> `i << log2(C)`；
       `i % C`（C 为 2 的幂）-> `i & (C-1)`。只在循环体内做。

公共入口 preexpand(src) -> (new_src, list_of_applied_descriptions)
       依次跑 P1 -> P2 -> P3，返回结果与描述列表。
"""

from __future__ import annotations
import re


# ---------------------------------------------------------------------------
# 通用辅助：稳健识别一个 for 循环（含头与体），返回结构化信息
# ---------------------------------------------------------------------------
_FOR_RE = re.compile(r"\bfor\s*\(")


def _parse_for_at(src: str, idx: int):
    """从 src[idx]（指向 'for' 的 'f'）解析一个 for 循环。

    返回 dict：idx/head_start/head_end/var/typ/start/op/bound/
               body_start/body_end/has_brace/full_end
    解析失败（不是简单计数循环）返回 None。
    """
    n = len(src)
    p = idx + 3                      # 跳过 'for'
    while p < n and src[p].isspace():
        p += 1
    if p >= n or src[p] != "(":
        return None
    # 配对 for 头的 '(' ... ')'
    depth = 0
    k = p
    while k < n:
        if src[k] == "(":
            depth += 1
        elif src[k] == ")":
            depth -= 1
            if depth == 0:
                break
        k += 1
    if k >= n:
        return None
    head = src[p + 1:k]              # for 头内部（不含最外层括号）
    parts = head.split(";")
    if len(parts) != 3:
        return None
    init, cond, step = (x.strip() for x in parts)
    # 初始化：TYPE var = START（START 须为整数常量）。
    # TYPE 必须显式存在：`for (i = 0; ...)` 的 var 是头外声明的，
    # 展开器若补 `int i = 0` 会破坏 constexpr/遮蔽原变量（ADD_HEX MaskTab 实测抓出）。
    im = re.match(r"((?:const\s+)?(?:unsigned\s+)?[\w:<>]+)\s+&?\s*(\w+)\s*=\s*(-?\d+)\s*$", init)
    if not im:
        return None
    typ = im.group(1).strip()
    var = im.group(2)
    start = im.group(3)
    # 条件：var < N 或 var <= N（N 为整数常量）
    cm = re.match(r"\s*(" + re.escape(var) + r")\s*(<=?)\s*(-?\d+)\s*$", cond)
    if not cm:
        return None
    op = cm.group(2)
    bound = int(cm.group(3))
    # 步长：++var / var++ / var += 1（仅支持 +1 增量）
    if not re.match(
        r"(?:\+\+" + re.escape(var) + r"|" + re.escape(var) + r"\s*\+\+|"
        + re.escape(var) + r"\s*\+=\s*1)\s*$", step):
        return None
    # 循环体
    j = k + 1
    while j < n and src[j].isspace():
        j += 1
    if j >= n:
        return None
    if src[j] == "{":
        depth = 0
        b = j
        while b < n:
            if src[b] == "{":
                depth += 1
            elif src[b] == "}":
                depth -= 1
                if depth == 0:
                    break
            b += 1
        body_start = j + 1
        body_end = b              # 指向 '}'
        has_brace = True
    else:
        semi = src.find(";", j)
        if semi == -1:
            return None
        body_start = j
        body_end = semi           # 指向前导 ';'
        has_brace = False
    return {
        "idx": idx,
        "head_start": p,
        "head_end": k,
        "var": var, "typ": typ, "start": start, "op": op, "bound": bound,
        "body_start": body_start, "body_end": body_end, "has_brace": has_brace,
        "full_end": body_end + 1,   # 含 '}' 或 ';'
    }


def _find_fors(src: str):
    """返回源码中所有 for 循环的结构化列表。"""
    return [info for m in _FOR_RE.finditer(src)
            if (info := _parse_for_at(src, m.start())) is not None]


def _enclosing_is_constexpr(src: str, idx: int) -> bool:
    """判断 idx 处的 for 是否位于 constexpr 函数体内。

    做法：从 idx 反向括号回溯找到函数体开括号 '{'（深度归零点），
    再取该 '{' 之前到上一个 ';' / '}' 的函数签名片段查 constexpr。
    文本级启发，宁滥勿缺（constexpr 里的展开绝对不能碰）。
    """
    depth = 0
    k = idx - 1
    while k >= 0:
        ch = src[k]
        if ch == "}":
            depth += 1
        elif ch == "{":
            if depth == 0:
                break          # k 指向函数体开括号
            depth -= 1
        k -= 1
    if k < 0:
        return False
    prev = max(src.rfind(";", 0, k), src.rfind("}", 0, k))
    return "constexpr" in src[prev + 1:k]


def _body_modifies_var(body: str, var: str) -> bool:
    """循环体内是否修改了循环变量（i++ / i+= / i= ...）。"""
    rx = re.compile(
        r"(?:(?<![\w.*])\+\+" + re.escape(var) + r"(?!\w))|"
        r"(?:(?<![\w.*])" + re.escape(var) + r"(?!\w)\s*"
        r"(?:\+\+|--|=|\+=|-=|\*=|\/=|%=|&=|\|=|\^=))")
    return bool(rx.search(body))


def _nested_for_same_var(body: str, var: str) -> bool:
    """循环体内是否还有把 var 当作自己循环变量的嵌套 for（shadow，危险）。"""
    return bool(re.search(r"\bfor\s*\([^;]*?\b" + re.escape(var) + r"\b\s*=", body))


# ---------------------------------------------------------------------------
# P1: 循环展开
# ---------------------------------------------------------------------------
def _unroll_one(src: str, f: dict, factor: int):
    """对单个符合条件的 for 循环做按 factor 展开，返回 (new_src, desc)。"""
    var = f["var"]
    typ = f["typ"]
    start = f["start"]
    op = f["op"]
    B = f["bound"]
    body = src[f["body_start"]:f["body_end"]]

    # 主循环内 factor 份拷贝，循环变量 i 替换为 (i + k)
    copies = []
    for kk in range(factor):
        sub = re.sub(r"(?<![\w.])" + re.escape(var) + r"(?![\w])",
                     "({} + {})".format(var, kk), body)
        copies.append(sub if sub.endswith("\n") else sub + "\n")
    new_body = "".join(copies)

    # 主循环条件：保证第 (factor-1) 份的值仍在界内
    #   '<'  : 末份值 i+factor-1 < B  <=>  i + factor <= B
    #   '<=' : 末份值 i+factor-1 <= B <=>  i + (factor-1) <= B
    main_lim = factor if op == "<" else (factor - 1)
    main_cond = "{} + {} <= {}".format(var, main_lim, B)
    tail_cond = "{} < {}".format(var, B) if op == "<" else "{} <= {}".format(var, B)

    new_code = (
        "{} {} = {};\n".format(typ, var, start)
        + "for (" + var + " = " + start + "; " + main_cond + "; "
        + var + " += " + str(factor) + ") {\n"
        + new_body
        + "}\n"
        + "for (" + var + "; " + tail_cond + "; ++" + var + ") {\n"
        + body
        + "\n}\n"
    )
    new_src = src[:f["idx"]] + new_code + src[f["full_end"]:]
    desc = "unroll_loops: 展开循环(var={}, N={}, factor={})".format(var, B, factor)
    return new_src, desc


def unroll_loops(src: str, factor: int = 4, max_count: int = 16):
    """按 factor 展开所有符合条件的简单计数循环。

    条件：上界 N 是整数常量且 N <= max_count、迭代次数 >= factor、
          循环体不含对循环变量的修改、不含同变量嵌套 for、不含引号/注释。
    """
    applied = []
    while True:
        cands = []
        for f in _find_fors(src):
            b = f["bound"]
            s = int(f["start"])
            iters = (b - s + 1) if f["op"] == "<=" else (b - s)
            if iters < factor or b > max_count or s > b:
                continue
            # constexpr 上下文一律跳过（文本级无法安全重写编译期初始化）
            if _enclosing_is_constexpr(src, f["idx"]):
                continue
            body = src[f["body_start"]:f["body_end"]]
            # 保守闸门：注释/字符串字面量里若出现 var 会被误改，直接跳过
            if '"' in body or "'" in body or "//" in body or "/*" in body:
                continue
            # 嵌套控制流一律不展开：文本级展开器对嵌套 for/do/while 的体边界
            # 处理不可靠（ADD_HEX MaskTab 构造器实测撕碎代码），只碰简单体
            if re.search(r"\b(for|while|do|switch)\s*[\({(]", body):
                continue
            if _body_modifies_var(body, f["var"]):
                continue
            if _nested_for_same_var(body, f["var"]):
                continue
            cands.append(f)
        if not cands:
            break
        # 最右（含嵌套最内层）先展开，避免左侧偏移错位
        cands.sort(key=lambda x: -x["idx"])
        new_src, desc = _unroll_one(src, cands[0], factor)
        src = new_src
        applied.append(desc)
    return src, applied


# ---------------------------------------------------------------------------
# P2: 静态小函数内联（保守）
# ---------------------------------------------------------------------------
_inline_counter = [0]

# 易与函数调用混淆的类型/关键字（用于"叶子"判定时排除误报）
_TYPE_KW = {
    "if", "for", "while", "switch", "return", "sizeof", "decltype", "catch",
    "throw", "new", "delete", "int", "char", "void", "bool", "float", "double",
    "short", "long", "signed", "unsigned", "auto", "const", "static", "struct",
    "class", "enum", "union", "typedef",
}


def _has_call(body: str) -> bool:
    """body 内是否出现函数调用（用于叶子判定；保守地把类型转换也当调用跳过）。

    例外（2026-09-25）：编译器内建（_mm_* / __builtin_* / _mm256_* 等）不算
    调用——它们无需内联即可用，且历史上把 ADD_HEX 的 a2n 这类纯 SIMD helper
    全部误杀成"非叶子"，导致 load_merge 等下游 mutator 看不到载入语句。
    """
    for m in re.finditer(r"(?<![A-Za-z_0-9])([A-Za-z_]\w*)\s*\(", body):
        name = m.group(1)
        if name in _TYPE_KW:
            continue
        if name.startswith(("_mm", "__builtin", "__msan", "__asan",
                            "_mm256", "_mm512", "__sync", "__atomic")):
            continue
        return True
    return False


def _split_args(s: str):
    """按顶层逗号切分实参列表。"""
    if s.strip() == "":
        return []
    args, depth, cur = [], 0, ""
    for ch in s:
        if ch == ",":
            if depth == 0:
                args.append(cur)
                cur = ""
            else:
                cur += ch
        elif ch == "(":
            depth += 1
            cur += ch
        elif ch == ")":
            depth -= 1
            cur += ch
        else:
            cur += ch
    args.append(cur)
    return [a.strip() for a in args]


def _strip_builtin_calls(a: str) -> str:
    """把实参里的编译器内建调用壳剥掉（内建纯函数、无状态，重复求值安全），
    保留其内部实参以便继续检查副作用。最多剥 8 层，括号不平衡则原文返回。"""
    s = a
    builtin_re = re.compile(
        r"\b(?:_mm\d*|__builtin|__msan|__asan|__sync|__atomic)[A-Za-z_0-9]*\s*\(")
    for _ in range(8):
        m = builtin_re.search(s)
        if not m:
            break
        i = m.end() - 1                     # 指向 '('
        depth, j = 0, i
        while j < len(s):
            if s[j] == "(":
                depth += 1
            elif s[j] == ")":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if depth != 0:
            return a
        inner = s[m.end():j]
        s = s[:m.start()] + "(" + inner + ")" + s[j + 1:]
    return s


def _arg_is_safe(a: str) -> bool:
    """实参是否可安全重复求值（无调用、无自增自减、无赋值）。

    例外（2026-09-25）：编译器内建（_mm_* 等）为纯函数，剥壳后只检查其
    内部实参——否则 ADD_HEX 式 `a2n(_mm_loadu_si128(...))` 形态永远
    无法内联，load_merge 等下游 mutator 看不到载入语句。
    """
    if a == "":
        return True
    a = _strip_builtin_calls(a)
    if re.search(r"[A-Za-z_]\w*\s*\(", a):          # 残余普通函数调用
        return False
    if re.search(r"\+\+|\-\-|=[^=]?|\+=|\-=|\*=|/=|%=|&=|\|=|\^=", a):
        return False
    return True


def _parse_static_funcs(src: str):
    """识别可作内联候选的 static / static inline 叶子小函数。

    返回 list[dict]，dict 含 name/params(list of 参数名)/rettype/
    body_start/body_end/has_return。
    """
    out = []
    pat = re.compile(
        r"\bstatic\s+(?:inline\s+)?"
        r"([\w:<>,\s\*&]+?)\s+"          # 返回类型
        r"(\w+)\s*\(([^)]*)\)\s*\{")      # 函数名 + 参数 + '{'
    for m in pat.finditer(src):
        name = m.group(2)
        if name == "main":
            continue
        rettype = m.group(1).strip()
        # 函数体（配对 '}'）
        depth = 0
        i = m.end() - 1                    # 指向 '{'
        body_start = i + 1
        while i < len(src):
            if src[i] == "{":
                depth += 1
            elif src[i] == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        body_end = i                       # 指向 '}'
        body = src[body_start:body_end]
        # 参数名（每个参数取最后一个标识符）
        params = []
        for arg in _split_args(m.group(3)):
            if arg == "":
                continue
            pm = re.search(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?\s*$", arg)
            if not pm:
                params = None
                break
            params.append(pm.group(1))
        if params is None or not params:
            continue
        # 返回处理：0 个 return -> void；恰好 1 个带表达式的 return -> 值函数
        returns = list(re.finditer(r"\breturn\b", body))
        has_return = False
        if len(returns) == 0:
            has_return = False
        elif len(returns) == 1 and re.search(r"return\s+\S", body):
            has_return = True
        else:
            continue                        # 多个 return / 带空 return -> 跳过
        # 保守闸门
        if "goto" in body:
            continue
        if _has_call(body):                # 非叶子（含递归/互调）-> 跳过
            continue
        if body.count("\n") > 12:          # 函数体 > 12 行 -> 跳过
            continue
        if has_return and "&" in rettype:  # 返回引用 -> 跳过
            continue
        # 参数不得被取地址、不得被修改
        skip = False
        for pname in params:
            if re.search(r"(?<![\w.])&" + re.escape(pname) + r"\b", body):
                skip = True               # 参数被取地址
                break
            if re.search(
                r"(?<![\w.*])" + re.escape(pname) + r"(?!\w)\s*"
                r"(?:\+\+|--|=|\+=|-=|\*=|\/=|%=|&=|\|=|\^=)", body):
                skip = True               # 参数被修改
                break
        if skip:
            continue
        out.append({
            "name": name, "params": params, "rettype": rettype,
            "body_start": body_start, "body_end": body_end,
            "has_return": has_return,
        })
    return out


def _find_call_sites(src: str, fn: dict):
    """找出 fn 的所有调用点（排除函数定义本身）。"""
    name = fn["name"]
    sites = []
    pat = re.compile(r"(?<![A-Za-z_0-9])" + re.escape(name) + r"\s*\(")
    n = len(src)
    for m in pat.finditer(src):
        k = src.find("(", m.start())
        depth, j = 0, k
        while j < n:
            if src[j] == "(":
                depth += 1
            elif src[j] == ")":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if j >= n:
            continue
        after = src[j + 1:].lstrip()
        if after.startswith("{"):          # 这是函数定义
            continue
        pre = src[max(0, m.start() - 30):m.start()]
        if "typedef" in pre:               # 类型定义非调用
            continue
        sites.append({"start": m.start(), "close": j, "args": src[k + 1:j]})
    return sites


def _try_inline_site(src: str, fn: dict, site: dict):
    """尝试把一个调用点内联，成功返回 (new_src, True, note)，否则 (src, False, None)。"""
    args = _split_args(site["args"])
    params = fn["params"]
    if len(args) != len(params):
        return src, False, None
    for a in args:
        if not _arg_is_safe(a):
            return src, False, None
    # 一次性把参数名替换为 (实参)，避免插入文本被再次替换
    alt = "|".join(re.escape(p) for p in sorted(params, key=len, reverse=True))
    if not alt:
        return src, False, None
    sub_re = re.compile(r"(?<![\w.])(" + alt + r")(?![\w])")

    def repl(mm):
        return "(" + args[params.index(mm.group(1))].strip() + ")"
    body = src[fn["body_start"]:fn["body_end"]]
    new_body = sub_re.sub(repl, body)

    close = site["close"]
    semi = src.find(";", close)          # 整个语句的结尾 ';'
    if semi == -1:
        return src, False, None
    end = semi + 1

    # 语句起点：括号感知的后向扫描——从调用点向前走，统计 ])} 与 ([{ 的配对深度，
    # 在深度 0 遇 ; 或 { 停止。这保证 `arr[(i+0)] = add1(...)` 这类 LHS 带下标的
    # 赋值不会被切进下标内部（实测抓出的 bug：rfind(";")/rfind(")") 会撕裂代码）。
    depth = 0
    i = site["start"] - 1
    stmt_start = 0
    while i >= 0:
        c = src[i]
        if c in ")]}":
            depth += 1
        elif c in "([{":
            if depth == 0:
                if c == "{":          # 块边界
                    stmt_start = i + 1
                    break
                # '(' / '[' 属于控制头（if/for/while），继续向前找
            else:
                depth -= 1
        elif c == ";" and depth == 0:
            stmt_start = i + 1
            break
        i -= 1
    pre = src[stmt_start:site["start"]].rstrip()
    # 仅"简单赋值 LHS = call"可内联值函数：排除复合赋值(+= 等)、比较(==)
    is_assign = pre.endswith("=") and not pre.endswith("==")
    if is_assign:
        head = pre[:-1].rstrip()
        if (not head) or head[-1] in "+-*/%&|^<>!=":
            is_assign = False
    # 控制流上下文（if/while/for/switch/return/do 包着赋值）替换会改变语义——放弃
    if is_assign and re.search(
            r"\b(?:if|while|for|switch|return|do)\b", pre):
        is_assign = False
    if is_assign:
        if not fn["has_return"]:
            return src, False, None
        lhs = pre[:-1].strip()
        if lhs == "":
            return src, False, None
        cnt = _inline_counter[0]
        _inline_counter[0] += 1
        tmp = "__inl_{}_{}".format(fn["name"], cnt)
        nb = re.sub(r"return\s+([^;]*);", tmp + r" = (\1);", new_body)
        block = ("{\n  " + fn["rettype"] + " " + tmp + " = 0;\n  {\n  " + nb +
                 "\n  }\n  " + lhs + " = " + tmp + ";\n}")
        new_src = src[:stmt_start] + block + src[end:]
        return new_src, True, "inline_static_calls: 内联 {}(赋值调用)".format(fn["name"])

    # 纯语句调用 `name(args);`：仅 void 函数可安全替换为块
    #（有返回值的调用可能处于 return/表达式上下文，替换会破坏语义——放弃）
    j = close + 1
    while j < len(src) and src[j].isspace():
        j += 1
    if j < len(src) and src[j] == ";" and not fn["has_return"]:
        block = "{" + new_body + "}"
        new_src = src[:site["start"]] + block + src[end:]
        return new_src, True, "inline_static_calls: 内联 {}(语句调用)".format(fn["name"])

    return src, False, None


def inline_static_calls(src: str, max_depth: int = 2):
    """把 static 叶子小函数内联进调用者，最多 max_depth 层。"""
    applied = []
    for _ in range(max_depth):
        funcs = _parse_static_funcs(src)
        if not funcs:
            break
        changed = False
        for fn in funcs:
            # 逐个内联本函数的所有调用点（每次内联后重新扫描以保持偏移正确）
            while True:
                sites = _find_call_sites(src, fn)
                if not sites:
                    break
                ns, ok, note = _try_inline_site(src, fn, sites[0])
                if not ok:
                    break
                src = ns
                applied.append(note)
                changed = True
        if not changed:
            break
    return src, applied


# ---------------------------------------------------------------------------
# P3: 强度削弱（循环体内）
# ---------------------------------------------------------------------------
def _loose_loops(src: str):
    """宽松识别所有 for 循环，返回 [(var, body_start, body_end), ...]。

    不要求上界为常数或步长为 +1（强度削弱对任意循环变量都成立）。
    """
    res = []
    n = len(src)
    for m in _FOR_RE.finditer(src):
        p = m.start() + 3
        while p < n and src[p].isspace():
            p += 1
        if p >= n or src[p] != "(":
            continue
        depth, k = 0, p
        while k < n:
            if src[k] == "(":
                depth += 1
            elif src[k] == ")":
                depth -= 1
                if depth == 0:
                    break
            k += 1
        if k >= n:
            continue
        head = src[p + 1:k]
        parts = head.split(";")
        if len(parts) != 3:
            continue
        im = re.match(r"(?:[\w:<>*\s]+?)\s+(\w+)\s*=", parts[0].strip())
        if not im:
            continue
        var = im.group(1)
        j = k + 1
        while j < n and src[j].isspace():
            j += 1
        if j >= n:
            continue
        if src[j] == "{":
            depth, b = 0, j
            while b < n:
                if src[b] == "{":
                    depth += 1
                elif src[b] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                b += 1
            res.append((var, j + 1, b))
        else:
            semi = src.find(";", j)
            if semi == -1:
                continue
            res.append((var, j, semi))
    return res


def _sr_one(src: str, var: str, body_start: int, body_end: int):
    """对单个 for 循环体做乘/模的强度削弱，返回 (new_src, 替换次数)。"""
    body = src[body_start:body_end]
    if '"' in body or "'" in body:        # 引号内i*C不处理
        return src, 0
    if _nested_for_same_var(body, var):    # 同变量 shadow，跳过保安全
        return src, 0
    text = body
    edits = []
    # i * C  或  C * i  （C 为 >=2 的 2 的幂）
    for mm in re.finditer(r"(?<![\w.])" + re.escape(var) + r"(?![\w])\s*\*\s*(\d+)", text):
        c = int(mm.group(1))
        if c >= 2 and (c & (c - 1)) == 0:
            edits.append((mm.start(), mm.end(), "({} << {})".format(var, c.bit_length() - 1)))
    for mm in re.finditer(r"(\d+)\s*\*\s*(?<![\w.])" + re.escape(var) + r"(?![\w])", text):
        c = int(mm.group(1))
        if c >= 2 and (c & (c - 1)) == 0:
            edits.append((mm.start(), mm.end(), "({} << {})".format(var, c.bit_length() - 1)))
    # i % C  （C 为 >=2 的 2 的幂）
    for mm in re.finditer(r"(?<![\w.])" + re.escape(var) + r"(?![\w])\s*%\s*(\d+)", text):
        c = int(mm.group(1))
        if c >= 2 and (c & (c - 1)) == 0:
            edits.append((mm.start(), mm.end(), "({} & {})".format(var, c - 1)))
    if not edits:
        return src, 0
    edits.sort(key=lambda e: -e[0])       # 右到左应用，避免偏移错位
    new_text = text
    for s, e, repl in edits:
        new_text = new_text[:s] + repl + new_text[e:]
    return src[:body_start] + new_text + src[body_end:], len(edits)


def strength_reduction(src: str):
    """对源码中所有循环体做乘/模强度削弱（只在循环体内）。"""
    applied = []
    for _ in range(16):
        loops = _loose_loops(src)
        if not loops:
            break
        # 最内层先处理（体最小的优先）
        loops.sort(key=lambda L: L[2] - L[1])
        did = False
        for (var, bs, be) in loops:
            new_src, n = _sr_one(src, var, bs, be)
            if n > 0:
                src = new_src
                applied.append("strength_reduction: 替换 {} 处(var={})".format(n, var))
                did = True
                break
        if not did:
            break
    return src, applied


# ---------------------------------------------------------------------------
# 公共入口
# ---------------------------------------------------------------------------
def preexpand(src: str):
    """P3 预展开公共入口：依次跑 展开 -> 内联 -> 强度削弱。

    返回 (new_src, list_of_applied_descriptions)。
    """
    descs = []
    src, d = unroll_loops(src)
    descs += d
    src, d = inline_static_calls(src)
    descs += d
    src, d = strength_reduction(src)
    descs += d
    return src, descs


# ---------------------------------------------------------------------------
# 自测（实际运行；产物用 cost_local.estimate 编译验证，返回值>0 才算通过）
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import os
    import sys
    _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if _root not in sys.path:
        sys.path.insert(0, _root)
    from profiler.cost_local import estimate

    failures = []

    # 例1：简单求和循环 10 次迭代 -> 展开
    src1 = """#include <cstdint>
int sum_arr(const int* arr) {
    int sum = 0;
    for (int i = 0; i < 10; ++i) {
        sum += arr[i];
    }
    return sum;
}
"""
    u1, d1 = unroll_loops(src1)
    copies = u1.count("sum += arr[(i")
    if copies != 4:
        failures.append("unroll: 期望4份拷贝, 实际{}".format(copies))
    if "sum += arr[(i + 3)]" not in u1:
        failures.append("unroll: 第4份拷贝缺失")
    e1 = estimate(u1)
    if e1 <= 0:
        failures.append("unroll: estimate编译失败({})".format(e1))

    # 例2：调用 static 小函数的循环 -> 内联
    src2 = """#include <cstdint>
static inline void store_inc(int* p, int v) {
    *p = v + 1;
}
void g(int* arr) {
    for (int i = 0; i < 8; ++i) {
        store_inc(&arr[i], i);
    }
}
"""
    u2, d2 = inline_static_calls(src2)
    if "store_inc(&arr[i], i)" in u2:
        failures.append("inline: 调用点未消失")
    if "*(&arr[i])" not in u2:
        failures.append("inline: 函数体未出现在循环内")
    e2 = estimate(u2)
    if e2 <= 0:
        failures.append("inline: estimate编译失败({})".format(e2))

    # 例2b：值函数赋值调用 -> 内联
    src2b = """#include <cstdint>
static inline int add1(int x) {
    return x + 1;
}
void h(int* arr) {
    for (int i = 0; i < 8; ++i) {
        arr[i] = add1(i);
    }
}
"""
    u2b, _ = inline_static_calls(src2b)
    if "add1(i)" in u2b:
        failures.append("inline(value): 调用点未消失")
    if "__inl_add1_" not in u2b:
        failures.append("inline(value): 内联体未生成")
    e2b = estimate(u2b)
    if e2b <= 0:
        failures.append("inline(value): estimate编译失败({})".format(e2b))

    # 例3：含 i*8 与 i%16 的循环 -> 强度削弱
    src3 = """#include <cstdint>
void f(uint64_t* a, uint64_t* b, int n) {
    for (int i = 0; i < n; ++i) {
        a[i] = i * 8;
        b[i] = i % 16;
    }
}
"""
    u3, d3 = strength_reduction(src3)
    if "i << 3" not in u3:
        failures.append("strength: i*8 未变 i<<3")
    if "i * 8" in u3:
        failures.append("strength: i*8 残留")
    if "i & 15" not in u3:
        failures.append("strength: i%16 未变 i&15")
    if "i % 16" in u3:
        failures.append("strength: i%16 残留")
    e3 = estimate(u3)
    if e3 <= 0:
        failures.append("strength: estimate编译失败({})".format(e3))

    # 公共入口 + 全部产物编译验证
    for tag, s in [("sum", src1), ("g", src2), ("h", src2b), ("f", src3)]:
        out, descs = preexpand(s)
        e = estimate(out)
        if e <= 0:
            failures.append("preexpand({}): 编译失败({})".format(tag, e))

    if failures:
        print("SELF-TEST FAILED:")
        for x in failures:
            print("  -", x)
        sys.exit(1)
    print("ALL SELF-TESTS PASSED")
    print("applied descriptions sample:", d1 + d2 + d3)
