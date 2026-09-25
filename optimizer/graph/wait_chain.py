# optimizer/graph/wait_chain.py
#
# 等待链（waiting chain）分析 + 优化前景（下限）测算 —— 2026-09-25 用户指令
#
# 等待链 = 循环内"必须串行等待"的依赖链，是循环每迭代真实下限的第一性来源：
#   1. alu_serial    ：累加器自引用链（s = s + x）—— 每迭代必须等上一迭代结果
#   2. mem_carried   ：store-load 别名携带（a[i] 依赖 a[i-1]）—— 硬件最痛，
#                      向量化直接非法；也是 SAM fail 指针这类"语义串行"的文本可测形态
#   3. load_use      ：本迭代 load -> 计算链（可被预取/乱序隐藏，不算真串行）
#
# 前景（下限）= 三种下界的 max，除以当前估算得 headroom：
#   lat_bound ：等待链关键路径（每迭代，cycles）
#   tput_bound：吞吐下界（各资源类 throughput 求和，来自 targets JSON）
#   mem_bound ：访存字节 / L1 带宽的下界
#
# 用途：heuristic_search 候选聚焦（mem_carried → restrict/prefetch/dealias；
#       div 重 → recip_div；链短无 carry → simd/tile），以及评估器报告。

from __future__ import annotations
import json
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

_TARGETS = os.path.join(os.path.dirname(__file__), "..", "..", "optimizer", "targets")
_TARGETS = os.path.normpath(_TARGETS)

# 惰性加载目标档案（默认 znver3/7B13）
_PROFILE_CACHE: Dict[str, dict] = {}


def load_profile(name: str = "zen3_7b13") -> dict:
    if name not in _PROFILE_CACHE:
        p = os.path.join(_TARGETS, name + ".json")
        _PROFILE_CACHE[name] = json.load(open(p, encoding="utf-8"))
    return _PROFILE_CACHE[name]


@dataclass
class ChainInfo:
    kind: str              # alu_serial | mem_carried | load_use
    var: str               # 链载体（累加器名 / 数组名）
    pattern: str = ""      # 命中的源码片段（截断）
    per_iter_cycles: float = 0.0   # 该链每迭代消耗的下限


@dataclass
class WaitChainReport:
    chains: List[ChainInfo] = field(default_factory=list)
    vec_blocked: bool = False       # 存在 mem_carried / alu_serial 长链 → 向量化非法/无益
    lat_bound: float = 0.0          # 每迭代延迟下限（cycles）
    focus: List[str] = field(default_factory=list)  # 建议聚焦的 mutator 名

    @property
    def chain_kinds(self) -> List[str]:
        return sorted({c.kind for c in self.chains})


# ---------------------------------------------------------------------------
# 源码级等待链检测（文本可测形态，供搜索管线直接用）
# ---------------------------------------------------------------------------
_ACCUM_RE = re.compile(
    r"\b([A-Za-z_]\w*)\s*=\s*\1\s*([+\-*&|^]|<<|>>)\s*([^;\n]+);")
_ACCUM_RE2 = re.compile(
    r"\b([A-Za-z_]\w*)\s*([+\-*&|^])=\s*([^;\n]+);")
_MEM_CARRY_RE = re.compile(
    r"\b([A-Za-z_]\w*)\s*\[\s*([A-Za-z_]\w*)\s*([+\-])\s*(\d+)\s*\]\s*(?:[+\-*/&|^]|<<|>>)?=[^;\n]{0,120}?\b\1\s*\[\s*\2\s*\]")
_MEM_CARRY_RE2 = re.compile(
    r"\b([A-Za-z_]\w*)\s*\[\s*([A-Za-z_]\w*)\s*\]\s*(?:[+\-*/&|^]|<<|>>)?=[^;\n]{0,120}?\b\1\s*\[\s*\2\s*([+\-])\s*(\d+)\s*\]")
_GATHER_RE = re.compile(
    r"\b([A-Za-z_]\w*)\s*\[\s*([A-Za-z_]\w*)\s*\[\s*[A-Za-z_]\w*\s*\]\s*\]")
# 状态自引用遍历：st = <expr 含 st[...]>（自动机 fail 链/状态机，mem_carried 同级）
_STATE_SELF_RE = re.compile(
    r"\b([A-Za-z_]\w*)\s*=\s*[^;\n]*?\b([A-Za-z_]\w*)\s*\[\s*\1\s*[*+\-\s]")
_DIV_RE = re.compile(r"\b(\w+)\s*/\s*(\w+)|\b(\w+)\s*%\s*(\w+)")


def _chain_op_latency(op: str, prof: dict) -> float:
    thr = prof.get("throughput", {})
    # 等待链是依赖链，用 latency 而非吞吐；这里用 L1 命中基线近似
    base = {"+": 1.0, "-": 1.0, "&": 1.0, "|": 1.0, "^": 1.0,
            "*": 3.0, "/": 15.0, "%": 15.0, "<<": 1.0, ">>": 1.0}
    return base.get(op, 1.0)


def analyze_wait_chains(src: str, prof: Optional[dict] = None) -> WaitChainReport:
    """源码级等待链报告。识别循环体内的三类链 + 给出 mutator 聚焦建议。"""
    prof = prof or load_profile()
    rep = WaitChainReport()
    lat_bound = 0.0

    # 累加器链（每迭代一次依赖等待；取最长链为 lat_bound 候选）
    accum_vars = {}
    for rex in (_ACCUM_RE, _ACCUM_RE2):
        for m in rex.finditer(src):
            var, op = m.group(1), m.group(2)
            # 排除自身注入/声明行
            if "__deopt" in m.group(0):
                continue
            accum_vars.setdefault(var, m.group(0)[:60])
    for var, frag in accum_vars.items():
        rep.chains.append(ChainInfo("alu_serial", var, frag))
    if accum_vars:
        lat_bound = max(lat_bound, 1.0)   # 单 ALU 依赖链 ~1cy/iter 下限

    # 两跳累加器链：T = <...C...>; C = <...T...>;（C 经中间变量 T 成环）
    # 典型：t = a[i]+b[i]+carry; carry = t / BASE;  —— 十进制进位传播链。
    # 链延迟 = T 定义式与 C 定义式中算子延迟之和（除常数按 mul-shift ~6cy 计）。
    seen_2hop = set()
    _2HOP_RE = re.compile(
        r"\b([A-Za-z_]\w*)\s*=\s*([^;\n]*?\b([A-Za-z_]\w*)\b[^;\n]*?);"
        r"(.{0,200}?)\b\3\s*=\s*([^;\n]*?\b\1\b[^;\n]*?);", re.S)
    for m in _2HOP_RE.finditer(src):
        t_var, t_expr, c_var, _between, c_expr = m.groups()
        if (t_var == c_var or "__deopt" in m.group(0)
                or c_var in accum_vars or c_var in seen_2hop):
            continue
        # T 的定义必须真的引用 C（排除偶然同窗）
        if not re.search(r"\b" + re.escape(c_var) + r"\b", t_expr):
            continue
        seen_2hop.add(c_var)
        # 链延迟：两段表达式算子延迟求和（常数除按 mul-shift ~6cy，变量除 15cy）
        lat = 0.0
        for expr in (t_expr, c_expr):
            ops = re.findall(r"([+\-*&|^]|<<|>>|/|%)", expr)
            for op in ops:
                if op in ("/", "%"):
                    # 除数为数字字面量 -> gcc 乘移 ~6cy；变量除 -> 硬件 div 15cy
                    lat += 6.0 if re.search(re.escape(op) + r"\s*\d", expr) else 15.0
                else:
                    lat += _chain_op_latency(op, prof)
        lat = lat if lat > 0 else 2.0
        rep.chains.append(ChainInfo("alu_serial", c_var,
                                    f"2-hop: {c_var} <- {t_var} <- {c_var}",
                                    per_iter_cycles=lat))
        lat_bound = max(lat_bound, lat)
    if seen_2hop:
        rep.vec_blocked = True

    # memory-carried（a[i±d] 依赖同数组 a[i]）——最痛的链
    seen_carry = set()
    for rex in (_MEM_CARRY_RE, _MEM_CARRY_RE2):
        for m in rex.finditer(src):
            arr = m.group(1)
            if arr in seen_carry or "__deopt" in arr:
                continue
            seen_carry.add(arr)
            rep.chains.append(ChainInfo("mem_carried", arr, m.group(0)[:70]))
    # 状态自引用（st = b[st*4+c]）：变量自己的值做内存索引再赋给自己
    # ——自动机 fail 链/状态机遍历，与 mem_carried 同级串行
    for m in _STATE_SELF_RE.finditer(src):
        if "__deopt" in m.group(0) or m.group(1) in seen_carry:
            continue
        seen_carry.add(m.group(1))
        rep.chains.append(ChainInfo("mem_carried", m.group(1),
                                    f"state-self: {m.group(0)[:56]}"))
    if seen_carry:
        lat_bound = max(lat_bound, 4.0 + 1.0)   # load L1 + use，且向量化非法
        rep.vec_blocked = True

    # gather（间接索引 a[b[i]]）——硬件预取器盲区，向量化受 gather 指令限制
    gathers = {m.group(1) for m in _GATHER_RE.finditer(src)}
    for arr in sorted(gathers):
        rep.chains.append(ChainInfo("load_use", arr, f"gather: {arr}[b[i]]"))
    # 注：gather 不阻断向量化（AVX2 有 vgather）但拖吞吐；聚焦 prefetch/float
    if gathers:
        lat_bound = max(lat_bound, 4.0)

    rep.lat_bound = lat_bound

    # mutator 聚焦建议（供搜索采样加权）
    focus = []
    if seen_carry:
        focus += ["restrict", "tile_loop", "loop_interchange"]
    if gathers:
        focus += ["prefetch_dist", "simd_widen"]
    if re.search(r"\b/\b|\b%\b", src):
        focus += ["recip_div", "strength_reduce"]
    if accum_vars and not seen_carry:
        focus += ["simd_scan", "unroll", "align_arrays"]
    if not focus:
        focus = ["unroll", "always_inline", "align_arrays"]
    # 去重保序
    seen = set()
    rep.focus = [f for f in focus if not (f in seen or seen.add(f))]
    return rep


# ---------------------------------------------------------------------------
# 前景（下限）测算：lat / tput / mem 三界取 max
# ---------------------------------------------------------------------------
def estimate_lower_bound(src: str, prof: Optional[dict] = None) -> Dict[str, float]:
    """
    返回每迭代下限估算（cycles）：
      lat_bound  ：等待链延迟下限
      tput_bound ：指令吞吐下界（按源码算子类别计数 × 每类吞吐）
      mem_bound  ：每迭代访存字节 / L1 吞吐带宽（64B/2cy 量级）
      lower      ：max(三者)
    注意：这是"未实测的理论下限"（7B13 无真机），供前景排序使用。
    """
    prof = prof or load_profile()
    thr = prof.get("throughput", {})
    cache = prof.get("cache", {}).get("L1", {})
    line_bytes = cache.get("line_bytes", 64)

    rep = analyze_wait_chains(src, prof)
    lat_bound = rep.lat_bound

    # 吞吐下界：数循环体内算子种类（近似：整个热点体当单迭代）
    body = _pick_loop_body(src)
    n_ops = {
        "alu": len(re.findall(r"[+\-&|^]|<<|>>", body)),
        "mul": len(re.findall(r"\*", body)),
        "load": len(re.findall(r"\w+\[[^\]]+\]", body)) // 2,   # 读写对折
    }
    # 除/模按除数分类：变量除 = 硬件 div（~19cy 吞吐）；常数除 = gcc 乘移
    # （mulhi+shr+imul ~4-5 uops ≈ 2cy 吞吐）。2026-09-25 修正 tput_bound 膨胀。
    n_div_var = len(re.findall(r"[/%]\s*[A-Za-z_]", body))
    n_div_const = len(re.findall(r"[/%]\s*\d", body))
    tput_bound = (n_ops["alu"] * thr.get("alu_scalar", 0.34)
                  + n_ops["mul"] * 3.0
                  + n_div_var * thr.get("div64", 19.0)
                  + n_div_const * 2.0
                  + n_ops["load"] * thr.get("load", 0.5))
    tput_bound = max(tput_bound, 0.34)

    # 访存下界：循环体实际数组访问数 × 元素宽(8B)，除以 L1 带宽 ~64B/cy
    n_acc = len(re.findall(r"\b\w+\[", body))
    bytes_per_iter = max(n_acc * 8, 16)
    mem_bound = bytes_per_iter / 64.0

    lower = max(lat_bound, tput_bound, mem_bound)
    return {"lat_bound": lat_bound, "tput_bound": tput_bound,
            "mem_bound": mem_bound, "lower": lower,
            "vec_blocked": 1.0 if rep.vec_blocked else 0.0}


def _pick_loop_body(src: str) -> str:
    """
    取最内层（最短）for 循环体作为单迭代近似——性能主体几乎总在最内层。
    旧版取最长体会把建表/初始化大循环当单迭代，tput_bound 爆炸失真。
    无循环则全文。
    """
    best, best_len = "", 10 ** 9
    for m in re.finditer(r"\bfor\s*\(", src):
        # for 头括号配平（条件里可能有嵌套括号，find(")") 会截断）
        depth, i = 0, m.end() - 1
        while i < len(src):
            if src[i] == "(":
                depth += 1
            elif src[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if i >= len(src):
            continue
        k0 = i + 1
        while k0 < len(src) and src[k0] in " \t\r\n":
            k0 += 1
        if k0 < len(src) and src[k0] == "{":
            depth, k = 0, k0
            while k < len(src):
                if src[k] == "{":
                    depth += 1
                elif src[k] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                k += 1
            body = src[k0:k + 1]
        else:
            # 单语句循环体（无花括号）：取到下一个 ';'。此前直接 find("{") 找到
            # 远处的 '{' 或落空回退全文，导致 tput_bound 用整个函数签名计数虚高。
            e = src.find(";", k0)
            body = src[k0:e + 1] if e >= 0 else ""
        ln = len(body)
        if 0 < ln < best_len:
            best, best_len = body, ln
    return best if best else src


def frontier(src: str, current_cycles: float, prof: Optional[dict] = None) -> Dict[str, float]:
    """
    前景 = 当前估算 / 下限。>1 越大说明优化空间越大（搜索优先啃）；
    ~1 说明已贴近下限（再压空间小，换算法才有出路）。
    """
    lb = estimate_lower_bound(src, prof)
    headroom = (current_cycles / lb["lower"]) if (lb["lower"] > 0 and current_cycles > 0) else 0.0
    out = dict(lb)
    out["headroom"] = headroom
    return out


if __name__ == "__main__":
    samples = {
        "sum(累加链)": "uint64_t f(const uint64_t* a,size_t n){uint64_t s=0;for(size_t i=0;i<n;++i){s+=a[i];}return s;}",
        "scan(存储携带)": "void g(uint64_t* a,size_t n){for(size_t i=1;i<n;++i){a[i]+=a[i-1];}}",
        "gather(间接索引)": "uint64_t h(const uint64_t* a,const uint32_t* idx,size_t n){uint64_t s=0;for(size_t i=0;i<n;++i){s+=a[idx[i]];}return s;}",
        "纯流(无链)": "void k(uint64_t* o,const uint64_t* a,size_t n){for(size_t i=0;i<n;++i){o[i]=a[i]*3+1;}}",
    }
    for name, s in samples.items():
        rep = analyze_wait_chains(s)
        lb = estimate_lower_bound(s)
        print(f"== {name} ==")
        for c in rep.chains:
            print(f"   chain {c.kind:12s} var={c.var:8s} {c.pattern[:50]}")
        print(f"   vec_blocked={rep.vec_blocked} lat_bound={lb['lat_bound']} "
              f"tput={lb['tput_bound']:.2f} lower={lb['lower']:.2f} focus={rep.focus}")
