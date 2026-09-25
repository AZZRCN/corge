"""
profiler/throughput.py — v3.1 吞吐口径（稳态循环墙钟）

动机（2026-09-13 VM 校准报告，profiler/vm_calibrate.md）：
  v3 的串行延迟上界口径对**吞吐受限核**（如 u64 除法循环：latency 20c 但
  稳态吞吐远低）系统性高估 2-3 倍，与流式核的排序出现分歧（严格对 4/8）。

口径（架构诚实声明）：
  - v3   latency 口径 = 依赖链上界（长延迟单核独占的悲观估计）
  - v3.1 throughput 口径 = 稳态每迭代资源吞吐 / 元素数（多迭代流水下的
    现实口径，假设循环跑足够多次、资源是瓶颈）
  - 两者是同一现实的两种界；receipt 里同时给出，排序主要看 v3.1。
  - DIV 吞吐数据依赖（除数/被除数值相关），19c 是标称常数，未实测。

通用性：系数全部来自 optimizer/targets/zen3_7b13.json 的 "throughput" 节点
（换平台 = 换 JSON），不针对任何特定题目/提交特调。
"""
from __future__ import annotations
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import profiler.cost_local as _cl
import profiler.wallclock as _wc
from profiler.wallclock import estimate_wall, _classify_line


def _thr_const(profile, key: str, default: float) -> float:
    t = (profile.raw.get("throughput", {}) or {})
    return float(t.get(key, default))


def steady_state_cycles_per_elem(seq, elems: int, profile) -> float:
    """稳态吞吐口径：热点体每迭代资源吞吐总和 / 每迭代元素数。

    seq: __hot_kernel 段的 objdump 行列表（wallclock._LAST 提供）
    elems: 每迭代元素数（wallclock 已算好的向量化感知值）
    """
    if not seq or elems <= 0:
        return 0.0
    thr_alu = _thr_const(profile, "alu_scalar", 0.34)
    thr_ymm = _thr_const(profile, "alu_ymm", 0.5)
    thr_load = _thr_const(profile, "load", 0.5)
    thr_store = _thr_const(profile, "store", 1.0)
    thr_jcc = _thr_const(profile, "jcc", 0.5)
    thr_div = {64: _thr_const(profile, "div64", 19.0),
               32: _thr_const(profile, "div32", 7.0),
               16: _thr_const(profile, "div32", 7.0) * 0.5,
               8: _thr_const(profile, "div32", 7.0) * 0.25}
    total = 0.0
    for line in seq:
        c = _classify_line(line)
        if c is None:
            continue
        kind, mnem, extra = c
        up = line.upper()
        if kind == "alu":
            total += thr_ymm if ("YMM" in up or "XMM" in up) else thr_alu
        elif kind == "mem":
            total += thr_store if extra == "store" else thr_load
        elif kind == "div":
            total += thr_div.get(int(extra) if extra else 64, 19.0)
        elif kind == "branch":
            total += thr_jcc
    return total / elems


def estimate_wall_v31(src: str, channel=None) -> dict:
    """v3.1：延迟口径（v3）+ 稳态吞吐口径，receipt 双口径并报。

    排序建议以 v3.1（throughput_per_elem）为主——循环跑足够多次时资源
    吞吐决定墙钟；v3 保留为依赖链上界。
    """
    r3 = estimate_wall(src, channel=channel)
    if not r3.get("_raw", {}).get("ok"):
        out = dict(r3)
        out["mode"] = "v3.1"
        out["throughput_per_elem"] = 0.0
        return out
    last = getattr(_wc, "_LAST", None) or {}
    seq = last.get("seq") or []
    elems = last.get("elems") or 1
    from optimizer import targets as _t
    profile = _t.load()
    tp = steady_state_cycles_per_elem(seq, elems, profile)
    out = dict(r3)
    out["mode"] = "v3.1"
    out["throughput_per_elem"] = round(tp, 3)
    out["cycles"] = r3["cycles"]          # 延迟上界保留
    return out


if __name__ == "__main__":
    import profiler.vm_validate as V
    print("== v3 (延迟上界) vs v3.1 (稳态吞吐) 对比 ==")
    print(f"{'核':14s} {'v3延迟':>8s} {'v3.1吞吐':>9s} {'实测Ir':>7s} {'实测us':>9s}")
    rows = []
    for name, spec in V._KERNELS.items():
        ks = spec["kernel"]
        if "#include <cstdint>" not in ks:
            ks = "#include <cstdint>\n#include <cstddef>\n" + ks
        r = estimate_wall_v31(ks, channel="remote_ssh")
        # 实测对照（来自 vm_calibrate.md 校准）
        meas = {"add_scalar": (1.501, 0.00023), "add_avx2": (1.501, 0.00023),
                "mac_scalar": (3.252, 0.00024), "mac_unroll4": (3.252, 0.00025),
                "div_scalar": (9.002, 0.00220)}.get(name, (0, 0))
        rows.append((name, r))
        print(f"{name:14s} {r['cycles']:8.2f} {r['throughput_per_elem']:9.2f} "
              f"{meas[0]:7.3f} {meas[1]:9.5f}")
    by = {n: r for n, r in rows}
    assert by["div_scalar"]["throughput_per_elem"] < by["div_scalar"]["cycles"], \
        "吞吐口径应低于延迟上界（div 核修正生效）"
    assert by["div_scalar"]["throughput_per_elem"] > by["mac_scalar"]["throughput_per_elem"], \
        "除法核仍应最慢（吞吐口径下）"
    print("[自测通过] 吞吐修正生效且排序方向正确")
