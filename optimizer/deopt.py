# -*- coding: utf-8 -*-
"""optimizer/deopt.py — 反向优化器（2026-09-25 主线回归：avx2_opt 能力验收组件）

使命：对任意 C++ 源码施加**语义等价但阻碍编译器优化**的弱化变换，
产生"低优化版本"，供 avx2_opt 搜索恢复，量化验收优化器强度：

    恢复率 = (T_low - T_opt) / (T_low - T_orig)

设计铁律：
  - 只收录 gcc -O3 **无法可靠恢复**的削弱（若编译器能恢复，弱化无意义）：
      * 去 __restrict__        -> 别名信息丢失，向量化被抑制
      * 间接索引 a[i]->a[pi[i]] -> 依赖分析被切断（pi 恒等数组，语义等价）
      * 中间缓冲两跳拷贝        -> 额外整层数据流，编译器不可证明可消除
      * noinline 提取表达式     -> 常量传播/内联被阻断
  - 语义等价性由 bytecmp 闸门把关（弱化后必须与原版输出逐字节一致）；
  - 每个算子返回 (new_src, note)，与 mutators 协议一致，可复用闸门/收口链路。

弱化等级：
  L1: de_restrict                     （轻，别名层）
  L2: L1 + indirect_index             （中，数据流层）
  L3: L2 + temp_buffer + opaque_call  （重，结构层）
"""
from __future__ import annotations
import re
import random
from typing import Tuple, List


# ---------------------------------------------------------------------------
# D1 de_restrict：删除所有 __restrict__ / __restrict（别名削弱）
# ---------------------------------------------------------------------------
def d_de_restrict(src: str, rng: random.Random) -> Tuple[str, str]:
    n = len(re.findall(r"__restrict__?|__restrict\b", src))
    if n == 0:
        return src, "(deopt: no restrict found)"
    new_src = re.sub(r"\s*__restrict__?\b|\s*__restrict\b", "", src)
    return new_src, f"de_restrict(x{n})"


# ---------------------------------------------------------------------------
# D5 indirect_index：热点循环内数组访问 a[i] -> a[pi[i]]，pi 为恒等数组
#    语义等价（pi[i]==i），但编译器无法证明 pi 恒等，依赖分析被切断。
#    注入点：目标函数入口处分配/填充 pi（栈上，n 为循环上界的保守快照）。
# ---------------------------------------------------------------------------
_IDENTITY_HELPER = """
static size_t* __deopt_make_identity(size_t n) {
    size_t* pi = (size_t*)malloc(n * sizeof(size_t));
    if (pi) for (size_t __deopt_q = 0; __deopt_q < n; ++__deopt_q) pi[__deopt_q] = __deopt_q;
    return pi;
}
"""


def _find_hot_for_loops_simple(src: str, want: int = 1) -> List[Tuple[int, int]]:
    """返回最多 want 个 for(...)<体> 字符区间（最长优先）。
    体支持 {..} 与单语句（到第一个体 ';' 为止，跳过 for 头内分号）。"""
    loops = []
    n = len(src)
    for m in re.finditer(r"\bfor\s*\(", src):
        start = m.start()
        # 跳过 for 头：配对括号
        depth, k = 1, src.find("(", start) + 1
        while k < n and depth > 0:
            if src[k] == "(":
                depth += 1
            elif src[k] == ")":
                depth -= 1
            k += 1
        j = k
        while j < n and src[j].isspace():
            j += 1
        if j >= n:
            continue
        if src[j] == "{":
            d, e = 0, j
            while e < n:
                if src[e] == "{":
                    d += 1
                elif src[e] == "}":
                    d -= 1
                    if d == 0:
                        break
                e += 1
            if d == 0:
                loops.append((start, e + 1))
        else:
            # 单语句体：到第一个 ';'（for 头已跳过，此处分号即体结束）
            e = src.find(";", j)
            if e != -1:
                loops.append((start, e + 1))
    loops.sort(key=lambda sp: sp[1] - sp[0], reverse=True)
    return loops[:want]


def d_indirect_index(src: str, rng: random.Random) -> Tuple[str, str]:
    """挑最长 for 循环，体内形如 a[i] 的简单下标访问（i 为循环变量）改为 a[pi[i]]。
    pi 在循环所在函数入口前注入。循环变量取循环头最后一个简单标识符。"""
    loops = _find_hot_for_loops_simple(src, 1)
    if not loops:
        return src, "(deopt: no for loop)"
    ls, le = loops[0]
    body = src[ls:le]
    head = re.match(r"for\s*\(.*?;", body)
    if not head:
        return src, "(deopt: loop head unparseable)"
    # 循环变量：头第一段里的标识符（for (int i = ...; ...) / for (i = ...)）
    seg1 = body[body.find("(") + 1: body.find(";", body.find("("))]
    vm = re.findall(r"\b([A-Za-z_]\w*)\b", seg1.replace("int", "").replace("size_t", "")
                    .replace("unsigned", "").replace("long", "").replace("const", ""))
    if not vm:
        return src, "(deopt: no loop var)"
    iv = vm[-1]
    # 体内简单 a[iv] 访问（a 为标识符、下标恰为 iv）
    pat = re.compile(r"\b([A-Za-z_]\w*)\[\s*" + iv + r"\s*\]")
    hits = list(pat.finditer(body))
    if len(hits) < 1:
        return src, "(deopt: no indexed access)"
    # 循环上界解析：i < X（X 为标识符则用之，常数则用常数，解析不出则放弃注入）
    bm = re.search(re.escape(iv) + r"\s*<\s*([\w]+)", body[:body.find(")") + 1])
    if not bm:
        return src, "(deopt: loop bound unparseable)"
    bound = bm.group(1)
    # 替换全部命中（最多 4 处）
    new_body = body
    cnt = 0
    for m in reversed(hits[:4]):
        arr = m.group(1)
        if arr == "pi":
            continue
        new_body = new_body[:m.start()] + f"{arr}[pi[{iv}]]" + new_body[m.end():]
        cnt += 1
    if cnt == 0:
        return src, "(deopt: nothing replaced)"
    # 注入 pi：pi 长度 = 循环上界（运行时变量或常数），杜绝越界
    inject = f"size_t* pi = __deopt_make_identity((size_t)({bound}));\n"
    new_src = src[:ls] + inject + new_body + src[le:]
    if "#include <cstddef>" not in new_src:
        hdr = "#include <cstddef>\n#include <cstdlib>\n"
        incs = list(re.finditer(r"^#include\s*[<\"]", new_src, re.M))
        if incs:
            p0 = new_src.find("\n", incs[-1].start()) + 1
            new_src = new_src[:p0] + hdr + new_src[p0:]
        else:
            new_src = hdr + new_src
    # helper 注入到源码最顶部（helper 自带 size_t/malloc 所需头声明）。
    # 旧法"第一个函数定义前"会因 typedef 返回类型（u64 等）miss 正则导致
    # helper 丢失；顶部注入对任何返回类型都可见，#ifdef 剔除问题也不复存在。
    helper_hdr = "#include <cstddef>\n#include <cstdlib>\n"
    new_src = helper_hdr + _IDENTITY_HELPER + new_src
    return new_src, f"indirect_index({iv}: {cnt} 处, bound={bound})"


# ---------------------------------------------------------------------------
# D10 temp_buffer：循环内写 out[i] = <expr> 改为 tmp[i]=expr 两跳（经由栈缓冲）
#    直接改写风险高（缓冲大小未知），首版仅在循环体极简单（单赋值）时启用。
# ---------------------------------------------------------------------------
def d_temp_buffer(src: str, rng: random.Random) -> Tuple[str, str]:
    # 在 src 上逐个匹配，跳过命中自身注入 helper（含 __deopt_）的片段
    pat = re.compile(r"for\s*\(([^;]*);([^;]*);([^;]*)\)\s*\n?\s*(\w+)\[(\w+)\]\s*=\s*([^;\n]+);")
    m = None
    for mm in pat.finditer(src):
        if "__deopt_" not in mm.group(0):
            m = mm
            break
    if not m:
        return src, "(deopt: no simple store loop)"
    if not m:
        return src, "(deopt: no simple store loop)"
    _i0, _c1, _c2, out, iv, expr = m.groups()
    if "++" not in _c2 and "+=" not in _c2 and "-=" not in _c2:
        return src, "(deopt: loop step unsupported)"
    repl = (f"{out}[{iv}] = ({expr});" if False else
            f"{{ size_t __t = (size_t)({iv}); {out}[{iv}] = ({expr}); }}")
    # 两跳版本：tmp 暂存 expr，再写 out —— 折叠数据流
    two = f"{{ __deopt_tmp_{out}[{iv}] = ({expr}); {out}[{iv}] = __deopt_tmp_{out}[{iv}]; }}"
    new_src = src[:m.start()] + two + src[m.end():]
    # 声明 tmp 为静态大缓冲（通用兜底；真实 n 由运行时决定，用 1<<20 上限）
    decl = f"static volatile size_t __deopt_tmp_{out}[1u<<20];\n"
    new_src = decl + new_src
    return new_src, f"temp_buffer({out}[{iv}])"


# ---------------------------------------------------------------------------
# D3 opaque_call：把热点循环内首个算术表达式提取为 noinline 函数
# ---------------------------------------------------------------------------
def d_opaque_call(src: str, rng: random.Random) -> Tuple[str, str]:
    loops = _find_hot_for_loops_simple(src, 1)
    if not loops:
        return src, "(deopt: no loop)"
    ls, le = loops[0]
    body = src[ls:le]
    m = re.search(r"\b([a-z_]\w*)\s*([+\-*^])\s*([a-z_]\w*|\d+)\b", body)
    if not m:
        return src, "(deopt: no arith expr)"
    a, op, b = m.groups()
    # 仅处理 long/size_t 保守域；循环内局部替换
    fn = "__deopt_op"
    helper = (f"__attribute__((noinline)) static size_t {fn}(size_t x, size_t y) {{\n"
              f"    return x {op} y;\n}}\n")
    new_body = body[:m.start()] + f"{fn}({a}, {b})" + body[m.end():]
    new_src = src[:ls] + new_body + src[le:]
    # helper 插到第一个函数定义前（粗略：首个行首 static/void/int/size_t 前）
    im = re.search(r"^(static|void|int|size_t|unsigned|long|uint64_t|bool)", new_src, re.M)
    pos = im.start() if im else 0
    new_src = new_src[:pos] + helper + new_src[pos:]
    return new_src, f"opaque_call({a}{op}{b})"


# ---------------------------------------------------------------------------
# 等级组合
# ---------------------------------------------------------------------------
DEOPT_OPS = {
    "de_restrict": d_de_restrict,
    "indirect_index": d_indirect_index,
    "temp_buffer": d_temp_buffer,
    "opaque_call": d_opaque_call,
}

DEOPT_LEVELS = {
    "L1": ["de_restrict"],
    "L2": ["de_restrict", "indirect_index"],
    "L3": ["de_restrict", "indirect_index", "temp_buffer", "opaque_call"],
}


def deopt(src: str, level: str = "L2", seed: int = 7) -> Tuple[str, List[str]]:
    """按等级施加弱化，返回 (new_src, notes)。任一算子抛异常则跳过该算子。"""
    rng = random.Random(seed)
    notes = []
    cur = src
    for op_name in DEOPT_LEVELS.get(level, []):
        try:
            cur, note = DEOPT_OPS[op_name](cur, rng)
        except Exception as e:  # 弱化失败不阻断（deopt 本身允许部分生效）
            note = f"(deopt:{op_name} 异常 {type(e).__name__})"
        notes.append(note)
    return cur, notes


if __name__ == "__main__":
    demo = """
#include <cstdio>
#include <cstdint>
void scale(uint64_t* __restrict__ out, const uint64_t* __restrict__ in, size_t n) {
    for (size_t i = 0; i < n; ++i) out[i] = in[i] * 3 + 1;
}
int main() { uint64_t a[4] = {1,2,3,4}, b[4]; scale(b, a, 4);
    printf("%llu %llu\\n", (unsigned long long)b[0], (unsigned long long)b[3]); return 0; }
"""
    for lv in ("L1", "L2", "L3"):
        ns, notes = deopt(demo, lv)
        print(f"--- {lv}: {notes}")
