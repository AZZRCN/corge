# optimizer/graph/list_sched.py
#
# 贪婪列表调度（List Scheduling）原型 —— avx2_opt 的指令级优化核心算子
#
# 用户 2026-08-23 指令（DS 方案第一管 + 第三管融合）：
#   基于 DAG 关键路径/Slack，用独立指令填非关键路径槽位（隐藏长延迟/cache miss）。
#   调度权重 = Latency × (1 - Miss概率)，统一 ALU 层与 cache 层。
#
# 本原型（v1，静态分析级）：
#   - 输入：ir_graph.Graph（已含 latency / crit_len / slack / mem 属性）
#   - 算法：拓扑序就绪队列，每步选 priority 最高的就绪节点发射；
#           priority = latency × (1 - miss_prob)，miss_prob 来自 cache 层级。
#   - 输出：scheduled_order（节点 id 序列，代表一种合法指令排布）、
#           sched_makespan（调度后关键路径 cycles）、slack_fill_report（可填隙节点）。
#   - 注意：这是"静态可行调度"估算，不等同于真实 CPU 乱序执行；用于寻找
#           "编译器未做的最优排布"候选，由 cost_local / callgrind 收口。
#
# 通用性：对任意 DAG 成立，不依赖具体算法内核。不改 CFG，只重排指令顺序。

from __future__ import annotations
import sys
import os
from collections import deque
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple

# 允许从 avx2_opt 根导入
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
if os.path.join(_ROOT, "optimizer") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "optimizer"))

from optimizer.graph.ir_graph import Graph, Node

# cache 层级 → miss 概率（粗粒度静态估计，用于调度权重）。
# 命中 L1 几乎不拖慢；L2/L3/DRAM 随层级上升 miss 概率增大（相对延迟权重）。
_CACHE_MISS_PROB = {
    "L1": 0.0,
    "L2": 0.15,
    "L3": 0.5,
    "DRAM": 0.9,
    "unknown": 0.3,
}


def _node_miss_prob(n: Node, cache_level: str) -> float:
    """节点 miss 概率：仅 load/store 受 cache 影响；其余（binop/cmp/call）按 cache_level 粗略加权。"""
    if n.kind in ("load", "store"):
        return _CACHE_MISS_PROB.get(cache_level, 0.3)
    # 非访存节点：其延迟是否被 miss 拖慢取决于前驱，这里用微量权重
    return _CACHE_MISS_PROB.get(cache_level, 0.3) * 0.1


def _priority(n: Node, cache_level: str) -> float:
    """调度优先级 = latency × (1 - miss_prob)。值越大越先发射（更能隐藏延迟）。"""
    mp = _node_miss_prob(n, cache_level)
    return n.latency * (1.0 - mp)


def list_schedule(g: Graph, cache_level: str = "L2") -> Dict:
    """
    贪婪列表调度。返回调度结果 dict。
    - scheduled: List[int] 节点 id 发射顺序（合法拓扑序之一）
    - makespan: float 调度后关键路径长度（cycles，含 miss 惩罚的近似）
    - ready_fillable: List[int] 非关键路径、可延迟且不拖长全局的节点（填隙候选）
    - crit_path_orig: 原图 critical_path
    """
    idmap = {n.id: n for n in g.nodes}
    # 构建前驱/后继
    preds: Dict[int, List[int]] = {n.id: [] for n in g.nodes}
    succs: Dict[int, List[int]] = {n.id: [] for n in g.nodes}
    for (u, v) in g.edges:
        if u in preds and v in succs:
            succs[u].append(v)
            preds[v].append(u)

    indeg = {nid: len(preds[nid]) for nid in preds}
    # 已完成节点的"完成时间"（cycle），用于就绪判定与 makespan
    finish: Dict[int, float] = {}
    # 发射顺序
    scheduled: List[int] = []
    # 当前 cycle 游标（粗粒度；真实流水线下 cycle 可重叠，这里用 ASAP 近似）
    # 用事件驱动：每发射一个节点，其开始 = max(前驱 finish)，结束 = 开始 + latency*(1+miss_penalty_factor)
    # 简化：makespan 用最长路径（关键路径）近似，填隙不影响关键路径长度。
    # 但列表调度的"收益"体现在：把高延迟/miss 节点尽早排，让独立低延迟节点
    # 在其等待期间发射（隐藏气泡）。我们输出 ready_fillable 作为填隙候选。

    # Kahn 拓扑 + 优先队列（按 priority 降序，tie-break 按 slack 升序=更紧急）
    import heapq
    ready = [( -_priority(idmap[nid], cache_level), nid) for nid, d in indeg.items() if d == 0]
    heapq.heapify(ready)
    # 记录每个节点的 ASAP 开始时间（用于填隙分析）
    asap_start: Dict[int, float] = {}
    asap_finish: Dict[int, float] = {}

    while ready:
        neg_pri, nid = heapq.heappop(ready)
        n = idmap[nid]
        # 开始时间 = 所有前驱完成时间的最大值；无前驱则 0
        start = max((asap_finish[p] for p in preds[nid]), default=0.0)
        # 该节点有效延迟（含 miss 惩罚放大）：latency / (1 - miss_prob) 近似拖长
        mp = _node_miss_prob(n, cache_level)
        eff_lat = n.latency * (1.0 + mp * 3.0)   # miss 把有效延迟放大约 3×（经验）
        asap_start[nid] = start
        asap_finish[nid] = start + eff_lat
        scheduled.append(nid)
        for v in succs[nid]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(ready, (-_priority(idmap[v], cache_level), v))

    # makespan = max finish
    makespan = max(asap_finish.values()) if asap_finish else 0.0
    # 填隙候选：slack > 0 的节点（非关键路径，可延迟发射而不拖长全局）
    ready_fillable = [n.id for n in g.nodes if n.slack > 0 and n.kind in ("binop", "load", "store", "cmp")]
    # 按 slack 降序（最空闲的最先可填）
    ready_fillable.sort(key=lambda i: -idmap[i].slack)

    return {
        "scheduled": scheduled,
        "makespan": makespan,
        "crit_path_orig": g.critical_path,
        "ready_fillable": ready_fillable,
        "n_ready_fill": len(ready_fillable),
        "cache_level": cache_level,
    }


def sched_report(src: str, cache_level: str = "L2") -> Dict:
    """端到端：源码 → GRAPH → 列表调度报告。"""
    from optimizer.graph.ir_graph import build_graph
    g = build_graph(src)
    if g is None:
        return {"ok": False, "reason": "GRAPH 构建失败"}
    sched = list_schedule(g, cache_level)
    sched["ok"] = True
    sched["func_name"] = g.func_name
    sched["n_nodes"] = len(g.nodes)
    return sched


if __name__ == "__main__":
    samples = {
        "sum": "#include <cstdint>\nuint64_t sum_arr(const uint64_t* a, size_t n){uint64_t s=0;for(size_t i=0;i<n;++i)s+=a[i];return s;}",
        "saxpy": "#include <cstdint>\nvoid saxpy(uint64_t* b, const uint64_t* a, size_t n){for(size_t i=0;i<n;++i)b[i]=b[i]+a[i];}",
        "mid": "#include <cstdint>\nvoid f(){uint64_t x[100000];for(int i=0;i<100000;++i)x[i]=x[i]*3+1;}",
    }
    for name, src in samples.items():
        r = sched_report(src)
        if not r.get("ok"):
            print(f"== {name} == FAIL {r.get('reason')}")
            continue
        print(f"== {name} == nodes={r['n_nodes']} crit={r['crit_path_orig']:.0f}c "
              f"sched_makespan={r['makespan']:.0f}c fillable={r['n_ready_fill']} cache={r['cache_level']}")
        print(f"   order: {r['scheduled']}")
        print(f"   fillable_ids: {r['ready_fillable']}")
