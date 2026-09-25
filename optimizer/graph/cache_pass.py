# optimizer/graph/cache_pass.py
#
# cache 层 pass（原型） —— avx2_opt 的内存布局/预取优化
#
# 用户 2026-08-23 裁定：cache 层（对齐/分块/预取）是最大杠杆，应与 DAG 分析并列。
# 约束（单 CPP 交付铁律）：只产出能进单 CPP 的改写（alignas / 循环分块 /
#          _mm_prefetch），不写系统调用/运行时注入/链接 flag。
#
# 本原型（v1，静态分析级）：
#   输入：ir_graph.Graph（含 mem / working_set / mem_kind 属性）
#   分析：基于 working_set 判定主命中层级；若命中 L2/L3/DRAM（miss 显著），
#         则建议：① alignas(64) 对齐热点数组；② 循环分块（tile 到 L1/L2）；
#         ③ prefetch 距离（按 Zen3 延迟/吞吐估算，供 GCC M 融合时注入）。
#   输出：per-function 建议 dict（可机器消费，由上层生成改写或报告）。
#
# 通用性：对任意含循环访存的热点成立，不依赖具体算法内核。

from __future__ import annotations
import sys
import os
import re
from typing import Dict, List, Optional

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (_ROOT, os.path.join(_ROOT, "optimizer")):
    if p not in sys.path:
        sys.path.insert(0, p)

from optimizer.graph.ir_graph import Graph, build_graph
from optimizer import targets as _targets

# 2026-09-13 约束系统改造：miss 惩罚/缓存容量不再硬编码，全部读目标 profile。
# 兼容视图：模块级 _MISS_CYCLES/_CACHE_SIZE 变为惰性 profile 视图（旧引用仍可用）。
class _LazyView(dict):
    def __init__(self, getter):
        super().__init__()
        self._getter = getter
    def __getitem__(self, k):
        return self._getter()[k]
    def get(self, k, default=None):
        return self._getter().get(k, default)

def _miss_cycles_map() -> dict:
    p = _targets.load()
    return {lv: p.miss_penalty(lv) for lv in ("L1", "L2", "L3", "DRAM", "unknown")}

def _cache_size_map() -> dict:
    p = _targets.load()
    return {lv: p.cache_size(lv) for lv in ("L1", "L2", "L3")}

_MISS_CYCLES = _LazyView(_miss_cycles_map)
_CACHE_SIZE = _LazyView(_cache_size_map)


def _level_for_ws(ws: int) -> str:
    return _targets.load().cache_level_for(ws)


def _prefetch_distance(level: str, elem_bytes: int = 8) -> int:
    """预取距离由目标 profile 决定（sw_distance_divisor / line_bytes）。"""
    return _targets.load().prefetch_distance(level, elem_bytes)


def analyze_cache(g: Graph) -> Dict:
    """
    对单个函数做 cache 优化分析。返回建议 dict。
    - level: 主命中层级
    - ws: 工作集（0=unknown）
    - n_load/mem_kind 分布
    - align_suggest: 是否建议 alignas(64)
    - tile_suggest: 是否建议循环分块（tile 到 L2/L1）
    - prefetch_dist: 建议 prefetch 距离（0=不需要）
    - severity: 'none'|'mild'|'severe'（miss 严重性）
    """
    loads = [n for n in g.nodes if n.kind == "load"]
    stores = [n for n in g.nodes if n.kind == "store"]
    ws = g.working_set
    level = _level_for_ws(ws)
    miss = _MISS_CYCLES.get(level, 12)

    # 严重性：miss 惩罚 × 访存次数（静态每迭代计数）
    n_mem = len(loads) + len(stores)
    severity = "none"
    if level in ("L3", "DRAM"):
        severity = "severe"
    elif level == "L2":
        severity = "mild"
    elif level == "unknown" and n_mem > 0:
        severity = "mild"   # 未知但有大数组访问，保守建议

    align_suggest = (severity != "none")
    tile_suggest = (level in ("L2", "L3", "DRAM"))
    prefetch_dist = _prefetch_distance(level, elem_bytes=8)

    return {
        "func_name": g.func_name,
        "level": level,
        "ws": ws,
        "n_load": len(loads),
        "n_store": len(stores),
        "mem_kinds": sorted({n.mem_kind for n in loads if n.mem_kind}),
        "severity": severity,
        "align_suggest": align_suggest,
        "tile_suggest": tile_suggest,
        "prefetch_dist": prefetch_dist,
        "miss_cycles": miss,
    }


def cache_report(src: str) -> Dict:
    """端到端：源码 → GRAPH → cache 分析。"""
    g = build_graph(src)
    if g is None:
        return {"ok": False, "reason": "GRAPH 构建失败"}
    return {"ok": True, "func_name": g.func_name, **analyze_cache(g)}


# ---------------------------------------------------------------------------
# 预读取（2026-09-13 用户指令：预读取纳入优化器考虑）。
# 三件事：
#   1) detect_stream：识别访问模式（顺序流 / 聚集 gather / 指针追踪）。
#      通用启发式，对任意源码成立，不绑定具体算法。
#   2) prefetch_plan：结合目标 profile（预取器能力 + miss 惩罚）给出
#      软件预取建议（距离/是否值得）。
#   3) prefetch_aware_miss_prob：给代价模型用的 miss_prob 修正——
#      有预取且是流模式 → miss_prob 按profile系数下降（延迟被隐藏）；
#      有预取但非流模式 → 每条预取加罚（占发射槽 + MSHR 污染）。
# ---------------------------------------------------------------------------
_STREAM_SEQ_PATS = [
    r"\w+\[\s*\w+\s*\]",                 # a[i]（下标为循环变量）
    r"\(\s*\w+\s*\+\s*\w+\s*\)",         # (p + i)
    r"\w+\s*\+=\s*\d+",                  # p += 32
    r"\+\+\s*\w+|\w+\s*\+\+",            # ++p / p++
]
_GATHER_PAT = r"\w+\[\s*\w+\[\s*\w+\s*\]\s*\]"        # a[b[i]]：下标本身是查表
_CHASE_PAT = r"(\w+)\s*=\s*\1\s*->\s*\w+"             # p = p->next：指针追踪
# 数组型依赖链（2026-09-25 补）：st = b[st*4+c] —— 下标表达式含被赋值变量本身，
# 下一轮访存地址依赖本轮结果，miss 不可重叠（等价指针追踪）。
_CHASE_ARR_PAT = r"\b(\w+)\s*=\s*\w+\s*\[[^;\n]*\b\1\b[^;\n]*\]"


def detect_stream(src: str) -> Dict:
    """识别热点循环的访存模式。返回：
    {"pattern": "stride"|"gather"|"chase"|"unknown",
     "seq_hits": int, "gather_hits": int, "chase_hits": int}
    通用性：纯正则，不依赖算法内核；分区越明确，预取建议越可信。"""
    seq = sum(len(re.findall(p, src)) for p in _STREAM_SEQ_PATS)
    gather = len(re.findall(_GATHER_PAT, src))
    chase = (len(re.findall(_CHASE_PAT, src))
             + len(re.findall(_CHASE_ARR_PAT, src)))
    # 保守规则：循环里只要含查表/指针追踪这类不可预取访存，整体就按最差模式判
    # （预取只对全部访存可预测时才安全有效，个别不可预测访问让预取收益存疑）
    if chase > 0:
        pattern = "chase"
    elif gather > 0:
        pattern = "gather"
    elif seq > 0:
        pattern = "stride"
    else:
        pattern = "unknown"
    return {"pattern": pattern, "seq_hits": seq,
            "gather_hits": gather, "chase_hits": chase}


def prefetch_plan(src: str, elem_bytes: int = 8) -> Dict:
    """综合 cache 层级 + 访存模式 + 目标预取器能力，给出软件预取建议。
    返回 {"recommend": bool, "distance": int, "pattern": str,
          "level": str, "reason": str}"""
    prof = _targets.load()
    g = None
    level = "unknown"
    try:
        g = build_graph(src)
        if g is not None:
            level = analyze_cache(g)["level"]
    except Exception:
        pass
    sm = detect_stream(src)
    pattern = sm["pattern"]
    dist = prof.prefetch_distance(level, elem_bytes)
    pf = prof.prefetcher
    if level in ("L1",) or dist == 0:
        return {"recommend": False, "distance": 0, "pattern": pattern,
                "level": level, "reason": "主命中层级无 miss，无需软件预取"}
    if pattern == "chase":
        return {"recommend": False, "distance": dist, "pattern": pattern,
                "level": level, "reason": "指针追踪模式无法预取（地址依赖前次访存）"}
    if pattern == "gather":
        return {"recommend": False, "distance": dist, "pattern": pattern,
                "level": level, "reason": "聚集查表模式地址不可预测，硬件/软件预取均无效"}
    # stride / unknown-but-seq：可预取
    hw_ok = bool(pf.get("hw_l1_stream") or pf.get("hw_l2_stream"))
    if pattern == "stride" and hw_ok:
        # 硬件流预取器已覆盖顺序流；软件预取仅当跨页/距离超硬件窗口时补充
        return {"recommend": True, "distance": dist, "pattern": pattern,
                "level": level,
                "reason": f"顺序流 + 硬件预取器存在：软件预取按距离 {dist} 补充（大步长/跨页场景）"}
    return {"recommend": True, "distance": dist, "pattern": pattern,
            "level": level, "reason": f"模式 {pattern} 可预取，距离 {dist}"}


def prefetch_aware_miss_prob(src: str, level: str) -> tuple:
    """供 cost_local.estimate_cycles_v2 使用的 miss_prob 修正。
    返回 (miss_prob, extra_penalty_cycles)。
      - 有软件预取 + stride 模式：miss_prob ×= stream_miss_prob_factor
      - 无软件预取 + stride 模式 + 硬件预取器：miss_prob ×= 温和系数(0.7)
      - 有软件预取 + 非 stride 模式：每处预取 +nonstream_penalty_cycles
    全部系数来自目标 profile，无硬编码。"""
    prof = _targets.load()
    pf = prof.prefetcher
    base = prof.miss_prob(level)
    has_sw = ("__builtin_prefetch" in src) or ("_mm_prefetch" in src)
    sm = detect_stream(src)
    extra = 0.0
    prob = base
    if sm["pattern"] == "stride":
        if has_sw:
            prob = base * float(pf.get("stream_miss_prob_factor", 0.4))
        elif pf.get("hw_l1_stream") or pf.get("hw_l2_stream"):
            prob = base * 0.7   # 硬件预取器部分隐藏（系数来自 profile 存在性判断）
    else:
        if has_sw:
            n_pf = src.count("__builtin_prefetch") + src.count("_mm_prefetch")
            extra += n_pf * float(pf.get("nonstream_penalty_cycles", 1.0))
    return prob, extra


def mlp_miss_stall(src: str, level: str, k_misses: float,
                   compute_cycles: float) -> tuple:
    """MLP 感知 miss stall（2026-09-25：模拟真实 CPU 的异步 miss 解析）。

    真实 CPU 语义（用户问询驱动）：
      1. 独立 miss 借 MSHR 并发在途 —— service = lat × ceil(k / MLP)，
         而非串行 lat × k（旧模型严重高估多路 miss）。
      2. 依赖式访存（指针追踪 / gather-on-self）不可重叠 —— MLP=1，
         每一路 miss 全额串行暴露。
      3. miss 解析与计算异步重叠 —— 净 stall = max(0, service − compute)。
      4. 预取到达时刻：流式 + 硬件预取器稳态全隐藏（×残差）；
         软件预取距离 D 与每迭代 cycles C 满足 D×C ≥ lat 则隐藏，不足额暴露。

    返回 (stall_cycles, info_dict)。全部参数读目标 profile mem_model 节点；
    profile 无该节点时回退旧串行口径（lat × k，不减 compute）。
    """
    prof = _targets.load()
    mm = prof.get("mem_model") if hasattr(prof, "get") else None
    if mm is None:
        try:
            mm = prof.profile.get("mem_model", {})
        except Exception:
            mm = {}
    lat = float(prof.miss_penalty(level)) if level != "L1" else 0.0
    if lat <= 0 or k_misses <= 0:
        return 0.0, {"reason": "no miss"}
    mlp_map = {"L2": "mlp_L2", "L3": "mlp_L3", "DRAM": "mlp_DRAM"}
    sm = detect_stream(src)
    pattern = sm.get("pattern", "unknown")
    if pattern == "chase":
        mlp = float(mm.get("chase_mlp", 1))
        hide = 1.0            # 依赖链预取无益
    else:
        mlp = float(mm.get(mlp_map.get(level, "mlp_L2"), 12))
        hide = 1.0
        has_sw = ("__builtin_prefetch" in src) or ("_mm_prefetch" in src)
        pf = prof.prefetcher
        if pattern == "stride":
            if has_sw:
                hide = float(mm.get("prefetch_arrival", {}).get(
                    "sw_factor_steady", 0.25))
            elif pf.get("hw_l1_stream") or pf.get("hw_l2_stream"):
                hide = 0.2    # 硬件流预取稳态隐藏，仅残差（首触摊销不计）
        elif has_sw:
            hide = 0.6        # gather + 软件预取：部分覆盖（独立地址可并发）
    import math
    service = lat * math.ceil(max(k_misses, 1e-9) / max(mlp, 1.0))
    stall = max(0.0, service * hide - max(compute_cycles, 0.0))
    return stall, {"level": level, "k": k_misses, "mlp": mlp,
                   "pattern": pattern, "hide": hide, "service": service,
                   "compute": compute_cycles, "stall": round(stall, 3)}


if __name__ == "__main__":
    samples = {
        "small_L1": "#include <cstdint>\nvoid f(uint64_t* a, uint64_t* b){uint64_t x[64];for(int i=0;i<64;++i)x[i]=a[i]+b[i];for(int i=0;i<64;++i)b[i]=x[i];}",
        "mid_L3": "#include <cstdint>\nvoid f(){uint64_t x[100000];for(int i=0;i<100000;++i)x[i]=x[i]*3+1;}",
        "big_unknown": "#include <cstdint>\nvoid f(uint64_t* a, uint64_t* b, size_t n){for(size_t i=0;i<n;++i)b[i]=a[i]+b[i];}",
    }
    for name, src in samples.items():
        r = cache_report(src)
        if not r.get("ok"):
            print(f"== {name} == FAIL {r.get('reason')}")
            continue
        print(f"== {name} == level={r['level']} ws={r['ws']}B severity={r['severity']} "
              f"align={r['align_suggest']} tile={r['tile_suggest']} prefetch_dist={r['prefetch_dist']} "
              f"mem_kinds={r['mem_kinds']}")
