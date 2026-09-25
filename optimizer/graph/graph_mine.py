# optimizer/graph/graph_mine.py
#
# 结构感知挖掘器 —— 突破 rule 字面匹配天花板
#
# 用户洞察（2026-08-23）：rule 只能识别"单条指令"或"固定句式"，无法识别
# "操作序列模式"。GRAPH 的威力在于：把热点函数解析成 def-use DAG 后，可以
# 基于拓扑发现"连续无循环携带依赖的操作链"，这正是 SIMD / 融合 / tiling 的
# 天然种子。
#
# 本模块做三件事：
#   1. 切分独立子图（independent island）：移除 loop_carried 节点后，仍连通的
#      非 carried 操作簇。每个 island 是一个潜在 SIMD 单元。
#   2. 模式识别：对每个 island 标注
#        - n_load / n_store / n_binop（按 op 细分）
#        - 是否存在 "load -> binop(add/mul) -> store" 同向链
#        - 访存连续性（contig 比例）
#        - 建议向量宽度（基于连续 load 个数与标量宽度推断）
#   3. 收益评估：调 ML predictor 估原 cycles，再按 SIMD 红利模型估向量化后
#      cycles，给出 deltas。
#
# 输出：结构化的 MiningResult，可被搜索框架直接消费（决定要不要采纳该改写）。

from __future__ import annotations
import sys, os
from typing import List, Dict, Set, Tuple, Optional
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # .../avx2_opt/
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "optimizer"))

from optimizer.graph.ir_graph import build_graph, Node, Graph

# 向量寄存器宽度（字节）—— AVX2 上限，用户铁律
VEC_BYTES = 32

# 可被 SIMD 化的二元 op
SIMD_BINOPS = {"+", "-", "*", "&", "|", "^"}

# op -> 对应 AVX2 内置（按 64-bit 单元举例；实际由 rewriter 据 dtype 选）
AVX2_INTRIN = {
    "+": "vpaddq", "-": "vpsubq", "*": "vpmullq (or mullo)",
    "&": "vpand", "|": "vpor", "^": "vpxor",
}


def _children(g: Graph, nid: int) -> List[int]:
    return [v for (u, v) in g.edges if u == nid]


def _parents(g: Graph, nid: int) -> List[int]:
    return [u for (u, v) in g.edges if v == nid]


def extract_islands(g: Graph) -> List[List[int]]:
    """移除 loop_carried 节点，剩余连通分量 = independent islands。"""
    carried = {n.id for n in g.nodes if n.loop_carried}
    # 仅保留非 carried 节点
    kept = {n.id for n in g.nodes if not n.loop_carried}
    # 在 kept 子图上做连通分量（仅沿 kept 内边）
    adj: Dict[int, List[int]] = {nid: [] for nid in kept}
    for (u, v) in g.edges:
        if u in kept and v in kept:
            adj[u].append(v)
            adj[v].append(u)
    visited: Set[int] = set()
    islands: List[List[int]] = []
    for nid in kept:
        if nid in visited:
            continue
        # BFS
        comp = []
        stack = [n  for n in [] ]  # placeholder
        q = [nid]
        while q:
            cur = q.pop()
            if cur in visited:
                continue
            visited.add(cur)
            comp.append(cur)
            for nb in adj[cur]:
                if nb not in visited:
                    q.append(nb)
        if comp:
            islands.append(sorted(comp))
    return islands


def classify_island(g: Graph, island: List[int]) -> Dict:
    """对单个 island 做模式识别。"""
    nodes = {n.id: n for n in g.nodes}
    loads = [nodes[n] for n in island if nodes[n].kind == "load"]
    stores = [nodes[n] for n in island if nodes[n].kind == "store"]
    binops = [nodes[n] for n in island if nodes[n].kind == "binop" and nodes[n].op in SIMD_BINOPS]
    anybin = [nodes[n] for n in island if nodes[n].kind == "binop"]

    # 连续负载链：从 island 入边（外部/叶子）到 store 的同向路径
    # 简化：统计 island 内 binop 的操作类型分布
    op_hist: Dict[str, int] = {}
    # 排除"指针算术"：i*8 / a+i*8 等 loop-invariant 索引计算。标量侧编译器本就
    # hoist 或 lea 融合，不该算进 SIMD 工作量（否则虚高 scalar，掩盖真实收益）。
    ptr_arith = []
    data_binops = []
    for n in binops:
        ops = [o for o in n.operands]
        # 乘常量 stride（如 *8）或 加指针基址 -> 指针算术
        is_ptr = (n.op == "*" and any(o.strip(" _").isdigit() and int(o.strip(" _")) in (8, 4, 2, 16) for o in ops)) or \
                 (n.op == "+" and any(o not in ("",) and not o.startswith("_") for o in ops)) or \
                 (n.op == "+" and len(ops) == 2 and all(o.startswith("_") or o.isdigit() for o in ops) and "_" in ops[0])
        if is_ptr:
            ptr_arith.append(n)
        else:
            data_binops.append(n)
            op_hist[n.op] = op_hist.get(n.op, 0) + 1

    # 推断标量元素宽度：从 load 的 dtype；GIMPLE 此处 dtype 为空，回退用 op 旁推断
    # 我们标记 "有 store 同向写回" -> 可向量化整,链
    has_store_chain = len(stores) > 0
    has_load_chain = len(loads) > 0
    # 建议向量宽度：AVX2 32 字节寄存器容纳的元素数（按最常见的 64-bit 单元 = 4 lane）。
    # 关键修正：lanes 取决于"向量寄存器宽度"，而非 island 内 load 语句的个数——
    # 每条独立 load 都应各自打包成 4 路 __m256i，故统一取 VEC_BYTES//8。
    suggested_lanes = VEC_BYTES // 8 if (has_load_chain or has_store_chain) else 1

    # 模式标记
    patterns = []
    if has_load_chain and data_binops and has_store_chain:
        patterns.append("LOAD_BINOP_STORE")      # 典型 map / saxpy
    # STORE_LOAD：连续 load -> 直接 store（无 binop），即 memcpy / 数据搬运。
    # 这是最高频的 SIMD 候选之一（256-bit 向量搬移），必须单独识别，否则会漏。
    if has_load_chain and has_store_chain and not data_binops:
        patterns.append("STORE_LOAD")
    # STORE_CONST：store 常量（如 a[i]=0），SIMD 清零/填充，频率极高（memzero）。
    # 标记为可向量化：用 _mm256_setzero / set1 替代标量写 0。
    if has_store_chain and not has_load_chain and not data_binops:
        patterns.append("STORE_CONST")
    if op_hist.get("+", 0) and op_hist.get("*", 0):
        patterns.append("MAC")               # mul + add 相邻 -> 融合乘加
    if len(loads) >= 2 and not has_store_chain:
        patterns.append("GATHER_LOAD")           # 多 load 无 store -> 读聚集
    if len(data_binops) >= 2:
        patterns.append("BINOP_FUSE")            # 相邻 binop 可融合
    # VECTOR_LOAD：纯连续 load（无 store / 无 data_binop），是 SIMD 向量加载种子，
    # 例如归约（reduce_sum）的 load 侧——标量侧每元素 1 条 load，SIMD 侧 1 条 vload 取 4 个。
    if has_load_chain and not has_store_chain and not data_binops:
        patterns.append("VECTOR_LOAD")

    return {
        "n_nodes": len(island),
        "n_load": len(loads),
        "n_store": len(stores),
        "n_binop": len(data_binops),
        "n_ptr_arith": len(ptr_arith),
        "op_hist": op_hist,
        "has_store_chain": has_store_chain,
        "suggested_lanes": suggested_lanes,
        "patterns": patterns,
        "intrinsics": [AVX2_INTRIN[o] for o in op_hist if o in AVX2_INTRIN],
    }


def estimate_simd_cycles(g: Graph, island_info: Dict) -> float:
    """
    向量化后 cycles 估算（启发式，非真值）：
      标量侧：岛内每个 op 保守 1c，总工作量 = n_ops（对 n 个元素）。
      SIMD 侧：每 lanes 个元素合并为 1 条 SIMD 指令；SIMD 整数 ALU 在 Zen3 上
              可流水线，等效每指令 ~1.5c（load/store 也有 ~2c 惩罚但被吞吐掩盖）。
              故 simd_cyc ≈ (n_ops / lanes) * SIMD_ISSUE。
    方向：SIMD 指令数 ≈ 标量 / lanes，latency 仅小幅上升 -> 净收益。
    """
    n_ops = island_info["n_load"] + island_info["n_store"] + island_info["n_binop"]
    lanes = max(1, island_info["suggested_lanes"])
    SIMD_ISSUE = 1.5   # AVX2 整数 SIMD 指令等效发射+延迟（可流水线中位估计）
    simd_cyc = (n_ops / lanes) * SIMD_ISSUE
    return simd_cyc


def mine(src: str, target_arch: str = "znver3") -> Dict:
    """主入口：源码 -> 挖掘结果。"""
    g = build_graph(src)
    if g is None or not g.nodes:
        return {"ok": False, "reason": "GRAPH 构建失败", "islands": []}
    islands = extract_islands(g)
    results = []
    for isl in islands:
        info = classify_island(g, isl)
        # 原始（标量）cycles 估算：岛内每个 op 1c（保守）
        scalar_cyc = info["n_load"] + info["n_store"] + info["n_binop"]
        simd_cyc = estimate_simd_cycles(g, info)
        speedup = scalar_cyc / simd_cyc if simd_cyc > 0 else 1.0
        # 采纳判定：speedup 显著（>1.15）且存在明确 SIMD 模式。
        # 明确模式：搬运/清零/读聚集/乘加/融合 —— 这些即使 n_binop 少也该采纳
        # （如 STORE_CONST memzero、STORE_LOAD memcpy 是最高频的向量化目标）。
        has_clear_pattern = bool(info["patterns"]) or info["n_binop"] >= 2
        results.append({
            "nodes": isl,
            "info": info,
            "scalar_cyc": scalar_cyc,
            "simd_cyc": simd_cyc,
            "speedup": speedup,
            "adopt": speedup > 1.15 and has_clear_pattern,
        })
    total_scalar = sum(r["scalar_cyc"] for r in results)
    total_simd = sum(r["simd_cyc"] for r in results)
    # 主导 island = 数据操作数（load+store+data_binop）最多的那个，作为采纳判定的主依据。
    dominant = max(results, key=lambda r: r["scalar_cyc"]) if results else None
    adopt_overall = bool(dominant and dominant["adopt"])
    return {
        "ok": True,
        "func_name": g.func_name,
        "n_islands": len(results),
        "dominant_island": dominant,
        "adopt": adopt_overall,
        "islands": results,
        "total_scalar_cyc": total_scalar,
        "total_simd_cyc": total_simd,
        "speedup": total_scalar / total_simd if total_simd > 0 else 1.0,
    }


def main():
    samples = {
        "sum": "uint64_t sum_arr(const uint64_t* a, size_t n){uint64_t s=0;for(size_t i=0;i<n;++i)s+=a[i];return s;}",
        "saxpy": "void saxpy(uint64_t* b, const uint64_t* a, size_t n){for(size_t i=0;i<n;++i)b[i]=b[i]+a[i];}",
        "dot": "uint64_t dot(const uint64_t* a, const uint64_t* b, size_t n){uint64_t s=0;for(size_t i=0;i<n;++i)s=s+(a[i]*b[i]);return s;}",
        "scale": "void scale(uint64_t* a, size_t n){for(size_t i=0;i<n;++i)a[i]=a[i]*3;}",
        "copy": "void copy(const uint64_t* a, uint64_t* b, size_t n){for(size_t i=0;i<n;++i)b[i]=a[i];}",
    }
    for name, src in samples.items():
        res = mine(src)
        print(f"########## {name} ##########")
        if not res["ok"]:
            print("  ", res["reason"]); continue
        print(f"  func={res['func_name']} islands={res['n_islands']} "
              f"scalar={res['total_scalar_cyc']:.0f} simd={res['total_simd_cyc']:.1f} "
              f"speedup={res['speedup']:.2f}x")
        for i, r in enumerate(res["islands"]):
            info = r["info"]
            print(f"    island#{i} nodes={info['n_nodes']} load={info['n_load']} "
                  f"store={info['n_store']} binop={info['n_binop']} "
                  f"patterns={info['patterns']} lanes={info['suggested_lanes']} "
                  f"adopt={r['adopt']} speedup={r['speedup']:.2f}x")


if __name__ == "__main__":
    main()
