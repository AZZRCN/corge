# optimizer/graph/ir_graph.py
#
# 单向 def-use DAG（依赖标注）—— avx2_opt 的结构感知核心
#
# 用户 2026-08-23 指令：建立单向 GRAPH，标记每个命令(操作)间的依赖与"做了什么"，
# 以便在独立子图（如相邻 add+mul 的无循环携带依赖区）考虑写 SIMD / 融合 / tiling。
#
# 实现：以 gcc -O0 -fdump-tree-gimple 的 SSA 三地址码为真实输入（结构化、可靠、
#       直接对应目标指令），解析成 def-use DAG。C++ 文本解析作为 fallback（_extract_cpp_loops）。
#
# 节点标注：op(+,-,*,/,<<,>>,&,|,^,load,store,cmp,call) / width / mem(contig,stride,gather)
#           / role(accum / assign) / loop_carried(bool)
# 出口：simd_candidates（无循环携带依赖且访存连续的子图种子）、feature_vector（喂 ML）

from __future__ import annotations
import re
import subprocess
import tempfile
import os
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Set, Tuple


@dataclass
class Node:
    id: int
    kind: str           # load|store|binop|cmp|call|const|other
    op: str
    dtype: str
    operands: List[str] = field(default_factory=list)
    target: Optional[str] = None
    mem_kind: str = ""   # ''|contig|stride|gather
    mem_expr: str = ""
    role: str = ""       # ''|accum|assign
    loop_carried: bool = False
    bb: str = ""         # 所属 basic block 标签
    text: str = ""
    # --- 2026-08-23 扩展（cache 层 + 关键路径分析）---
    latency: float = 1.0     # 该节点在 znver3 的单次估算延迟（cycles）
    crit_len: float = 0.0    # 以该节点为终点的关键路径长度（cycles）
    slack: float = 0.0       # 该节点可延迟的空闲槽（cycles），>0 表示非关键路径
    mem_bytes: int = 0       # 访存宽度（字节），load/store 有效
    align_hint: int = 0      # 建议对齐（字节），0=未知


@dataclass
class Graph:
    nodes: List[Node]
    edges: List[Tuple[int, int]]   # (def_id, use_id)
    func_name: str = ""
    loop_var: str = ""
    simd_candidates: List[int] = field(default_factory=list)
    critical_path: float = 0.0     # 整函数最长延迟路径（cycles）
    working_set: int = 0           # 估计工作集（字节），基于循环上界×元素宽


# ---------------------------------------------------------------------------
# GIMPLE 解析（主路径）
# ---------------------------------------------------------------------------
_BIN_RE = re.compile(r"^\s*(\*?[A-Za-z_]\w*(?:\[[^\]]+\])?|\*?_\d+(?:\[[^\]]+\])?)\s*=\s*(.+);\s*$")
_LABEL_RE = re.compile(r"^\s*<([A-Za-z0-9_.]+)>:\s*$")
_CTRL_RE = re.compile(r"^\s*(goto|if|return|else|then)\b")


def _gimple_dump(cpp_src: str) -> Optional[str]:
    """用 gcc -O0 -fdump-tree-gimple 生成 SSA 文本。失败返回 None。"""
    import shutil
    gpp = shutil.which("g++") or shutil.which("g++.exe") or "g++"
    # 注入标准头，避免 uint64_t/size_t 未定义导致编译失败（不改语义）
    cpp_src = "#include <cstdint>\n#include <cstdlib>\n" + cpp_src
    fd, src_path = tempfile.mkstemp(suffix=".cpp", prefix="gimple_")
    base = os.path.basename(src_path)
    dump_path = base + ".007t.gimple"   # gcc 把 dump 放在 cwd
    out_o = base[:-4] + ".o"
    saved_cwd = os.getcwd()
    try:
        with os.fdopen(fd, "w") as f:
            f.write(cpp_src)
        r = subprocess.run([gpp, "-O0", "-fdump-tree-gimple", "-c", "-o", out_o, base],
                           capture_output=True, text=True, timeout=60,
                           cwd=os.path.dirname(src_path))
        if not os.path.isfile(os.path.join(os.path.dirname(src_path), dump_path)):
            # fallback: 可能在 cwd
            if os.path.isfile(dump_path):
                txt = open(dump_path).read()
                return txt
            return None
        txt = open(os.path.join(os.path.dirname(src_path), dump_path)).read()
        return txt
    except Exception:
        return None
    finally:
        for p in (src_path,
                  os.path.join(os.path.dirname(src_path), dump_path),
                  os.path.join(os.path.dirname(src_path), out_o),
                  os.path.join(saved_cwd, dump_path)):
            try: os.remove(p)
            except OSError: pass


def _infer_op(expr: str) -> Tuple[str, str, List[str]]:
    """从 GIMPLE RHS 推断 op 与操作数。返回 (kind, op, operands)。"""
    e = expr.strip()
    # load: *ptr
    m = re.fullmatch(r"\*\s*([A-Za-z_]\w*|_\d+)", e)
    if m:
        return "load", "[]", [m.group(1)]
    # load: array_ref base[idx]（idx 可能带 (D) 版本标记）
    m = re.fullmatch(r"([A-Za-z_]\w*|_\d+)\[[^\]]+\]", e)
    if m:
        return "load", "[]", [m.group(1)]
    # store 在 LHS 以 '*' 开头（单独处理）；此处 RHS 不含 store
    # 比较: a < b 等
    for op in ("==", "!=", "<=", ">=", "<<", ">>", "<", ">",):
        if op in e and not e.startswith("__"):
            # 取第一个出现的二元比较（GIMPLE 单层）
            idx = e.find(op)
            # 避免误判负号/指针；简单处理
            l = e[:idx].strip(); r = e[idx+len(op):].strip()
            if l and r:
                return "cmp", op, [l, r]
    # 二元算术
    for op in ("+", "-", "*", "/", "%", "&", "|", "^"):
        # 找顶层（不在括号内）的 op
        depth = 0; found = -1
        for i, c in enumerate(e):
            if c == "(": depth += 1
            elif c == ")": depth -= 1
            elif depth == 0 and c == op:
                # 排除负号
                if op == "-" and (i == 0 or e[i-1] in "(+-*/"):
                    continue
                found = i; break
        if found >= 0:
            l = e[:found].strip(); r = e[found+1:].strip()
            if l and r:
                return "binop", op, [l, r]
    # 调用
    m = re.fullmatch(r"(\w+)\s*\(([^)]*)\)", e)
    if m:
        args = [a.strip() for a in m.group(2).split(",") if a.strip()]
        return "call", m.group(1), args
    # 其他：常量/转换
    if re.fullmatch(r"0x[0-9a-fA-F]+|\d+", e):
        return "const", "const", []
    return "other", "other", []


def _mem_classify(expr: str, loop_var: str) -> str:
    """GIMPLE 中访存索引通常是 _N = base + i*8 形式。粗略分类。"""
    if loop_var and loop_var in expr:
        # i*8 -> stride；多个 loop_var 交错 -> gather
        if expr.count(loop_var) > 1:
            return "gather"
        return "stride"
    return "stride"


def build_from_gimple(gimple: str, target_arch: str = "znver3") -> List[Graph]:
    """解析 GIMPLE 文本 -> 每个函数一个 Graph 列表。"""
    # 按函数切分（“func_name (...) {” ... 配对 “}”）
    funcs = _split_functions(gimple)
    graphs = []
    for fname, fsrc in funcs:
        g = _gimple_to_graph(fname, fsrc)
        if g and g.nodes:
            graphs.append(g)
    return graphs


def build_graph(func_src: str, use_gimple: bool = True,
                gimple_text: Optional[str] = None) -> Optional[Graph]:
    """
    便捷入口：
    - 默认走本机 g++ -O0 -fdump-tree-gimple（GIMPLE 主路径，无需 VM）。
    - 若 gimple_text 提供（来自 GCC M 的 O3 GIMPLE 或预展开 cpp），直接解析，
      跳过本机 dump —— 这是 GCC M 融合的输入源升级接口（VM 恢复后启用）。
    - 返回第一个函数的 Graph（单函数热点分析用）。
    """
    if gimple_text is not None:
        graphs = build_from_gimple(gimple_text)
        return graphs[0] if graphs else None
    if use_gimple:
        g = _gimple_dump(func_src)
        if g:
            graphs = build_from_gimple(g)
            if graphs:
                return graphs[0]
    raise NotImplementedError("C++ fallback 暂未实现；请保证 gcc 可用或提供 gimple_text。")


def _split_functions(gimple: str) -> List[Tuple[str, str]]:
    """切分 GIMPLE 文本为 (func_name, body) 列表。"""
    res = []
    # 函数声明行: "type name (args) {"
    for m in re.finditer(r"^\s*.*?([A-Za-z_]\w*)\s*\(([^)]*)\)\s*\{", gimple, re.MULTILINE):
        start = m.end() - 1  # 指向 '{'
        depth = 0
        i = start
        while i < len(gimple):
            if gimple[i] == "{": depth += 1
            elif gimple[i] == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        body = gimple[start+1:i]
        res.append((m.group(2), body))
    return res


def _gimple_to_graph(fname: str, body: str) -> Optional[Graph]:
    """解析单函数 GIMPLE body -> Graph。识别最内层循环（back-edge if/goto）。"""
    # 收集 stmt 行（跳过声明/标签/控制）
    stmts = []  # (bb_label, lhs, rhs_text, kind)
    cur_bb = ""
    for line in body.splitlines():
        lm = _LABEL_RE.match(line)
        if lm:
            cur_bb = lm.group(1)
            continue
        if _CTRL_RE.match(line):
            continue
        bm = _BIN_RE.match(line)
        if not bm:
            continue
        lhs, rhs = bm.group(1), bm.group(2)
        # store: LHS 以 '*' 开头（如 *_10 = _11）
        if lhs.startswith("*"):
            target = lhs[1:].strip()
            stmts.append((cur_bb, target, rhs, "store", "[]", [target, rhs]))
            continue
        # store: array_ref 形式 base[idx] = rhs（栈数组大数组保留；idx 可能为 i_2(D) 带版本标记）
        am = re.fullmatch(r"([A-Za-z_]\w*|_\d+)\[[^\]]+\]", lhs)
        if am:
            target = am.group(1)
            stmts.append((cur_bb, target, rhs, "store", "[]", [target, rhs]))
            continue
        kind, op, ops = _infer_op(rhs)
        stmts.append((cur_bb, lhs, rhs, kind, op, ops))

    if not stmts:
        return None

    # 构建节点 + def-use 边
    nodes: List[Node] = []
    edges = []
    def_id: Dict[str, int] = {}   # SSA 名 -> 节点 id
    next_id = 0
    bb_of = {}
    for (bb, lhs, rhs, kind, op, ops) in stmts:
        n = Node(id=next_id, kind=kind, op=op, dtype="", operands=ops,
                 target=lhs, bb=bb, text=f"{lhs} = {rhs}")
        # 访存分类（load）
        if kind == "load":
            n.mem_kind = _mem_classify(rhs, "")  # loop_var 后续补
        nodes.append(n)
        def_id[lhs] = next_id
        bb_of[next_id] = bb
        next_id += 1

    # 边：每个节点的 operand 若已定义 -> 连边
    for n in nodes:
        for opd in n.operands:
            if opd in def_id and def_id[opd] != n.id:
                edges.append((def_id[opd], n.id))

    # loop-carried 判定：找循环头（if 条件引用归纳变量）。简化为：
    # 归纳变量（出现在 if 比较中的 loop_var）对应的累加变量 -> 标记 carried。
    # 启发：若某 binop 的 op 为 +/- 且 target 是普通变量（非 _N）且 RHS 提及自身 -> accum/carried
    # 例外（2026-09-25）：i = i + 常量 的步进模式是归纳变量自增，不是数据累加链。
    for n in nodes:
        if n.kind in ("binop",) and n.target and not n.target.startswith("_"):
            # RHS 提及 target 自身 -> 累加（如 s = s + _3）
            if n.target in n.operands:
                others = [o for o in n.operands if o != n.target]
                is_step = (n.op in ("+", "-") and others
                           and re.fullmatch(r"0x[0-9a-fA-F]+|\d+", others[0]))
                if not is_step:
                    n.loop_carried = True
                    n.role = "accum"

    g = Graph(nodes, edges, fname)
    # 若无 carried -> 整轮独立 -> SIMD 候选
    if not any(n.loop_carried for n in g.nodes):
        loads = [n for n in g.nodes if n.kind == "load"]
        if loads:
            g.simd_candidates = [n.id for n in g.nodes]
    else:
        # 部分：标记非 carried 的 load/binop
        for n in g.nodes:
            if not n.loop_carried and n.kind in ("load", "binop"):
                g.simd_candidates.append(n.id)
    # --- 2026-08-23 扩展：latency 标注 + 关键路径/Slack + 工作集 ---
    _annotate_latency(g)
    _compute_critical_path(g)
    _estimate_working_set(g, body)
    return g


# ---------------------------------------------------------------------------
# 2026-08-23 扩展：latency / 关键路径 / 工作集（cache 层 + List Scheduling 地基）
# ---------------------------------------------------------------------------
# 简易 znver3 整数 ALU 延迟表（cycles）。load/store/call 为占位，具体 miss
# 惩罚在 cost_local.estimate_cycles 里按访问模式分级叠加；此处给"命中 L1"基线。
_LATENCY_TABLE = {
    "load": 4.0,    # L1 命中基线（实际 miss 在 cycles 模型里加）
    "store": 1.0,
    "binop": 1.0,   # 整数 add/sub/and/or/xor
    "+": 1.0, "-": 1.0, "&": 1.0, "|": 1.0, "^": 1.0,
    "*": 3.0,       # IMUL
    "/": 15.0, "%": 15.0,   # IDIV 区间中位
    "<<": 1.0, ">>": 1.0,
    "cmp": 1.0,
    "call": 5.0,    # 函数调用基线（不展开）
    "const": 0.0, "other": 1.0,
}
_MEM_BYTES_TABLE = {  # GIMPLE 此处 dtype 为空，按元素宽启发推断（默认 8B = uint64_t 场景）
    "load": 8, "store": 8,
}


def _annotate_latency(g: Graph) -> None:
    """给每个节点标注单次 latency（cycles，L1 命中基线）。"""
    for n in g.nodes:
        if n.kind == "load":
            n.latency = _LATENCY_TABLE["load"]
            n.mem_bytes = _MEM_BYTES_TABLE["load"]
        elif n.kind == "store":
            n.latency = _LATENCY_TABLE["store"]
            n.mem_bytes = _MEM_BYTES_TABLE["store"]
        else:
            n.latency = _LATENCY_TABLE.get(n.op, _LATENCY_TABLE.get(n.kind, 1.0))


def _compute_critical_path(g: Graph) -> None:
    """
    基于 def-use DAG 算关键路径（最长延迟路径）与每节点 slack。
    算法：拓扑序 DP。crit_len[v] = latency[v] + max(crit_len[u] for u in preds(v))。
    slack[v] = (最长路径总长) - (以 v 为终点的关键路径) - latency[v] 的剩余。
    简化：slack[v] = total_crit - (crit_len[v])，表示 v 之后还能延迟多少仍不拖长全局。
    """
    # 构建前驱表
    preds: Dict[int, List[int]] = {n.id: [] for n in g.nodes}
    succs: Dict[int, List[int]] = {n.id: [] for n in g.nodes}
    idmap = {n.id: n for n in g.nodes}
    for (u, v) in g.edges:
        if u in preds and v in succs:
            succs[u].append(v)
            preds[v].append(u)
    # 拓扑序（Kahn）
    indeg = {nid: len(preds[nid]) for nid in preds}
    from collections import deque
    q = deque([nid for nid, d in indeg.items() if d == 0])
    topo = []
    while q:
        u = q.popleft(); topo.append(u)
        for v in succs[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    # DP: crit_len
    crit_len = {nid: 0.0 for nid in preds}
    for v in topo:
        if preds[v]:
            crit_len[v] = idmap[v].latency + max(crit_len[u] for u in preds[v])
        else:
            crit_len[v] = idmap[v].latency
    total = max(crit_len.values()) if crit_len else 0.0
    g.critical_path = total
    for n in g.nodes:
        n.crit_len = crit_len[n.id]
        # slack = 总关键路径 - 以该节点为终点的路径长度（不含该节点后剩余）
        # 含义：该节点距"全局最长路径终点"还有多少余量（非关键路径节点 slack 大）
        n.slack = total - crit_len[n.id]
    # 同步写回 Graph 节点（已在对象上）


def _estimate_working_set(g: Graph, body: str) -> None:
    """
    估计工作集（字节）：累计所有循环上界（常量则相乘；含参数则标 unknown）。
    兼容 C 源码 `for(i<N;...)` 与 GIMPLE `if (i < N) goto` 两种表达。
    乘元素宽（默认 8B）。粗粒度，用于 cache 层 pass 判断 L1/L2/L3 命中可能性。
    """
    bounds = []
    unknown = False
    # 模式1: C 源码 for 循环
    for m in re.finditer(r"for\s*\([^;]*;\s*\w+\s*<\s*([^;]+);", body):
        expr = m.group(1).strip()
        cm = re.fullmatch(r"(\d+)", expr)
        if cm:
            bounds.append(int(cm.group(1)))
        else:
            unknown = True
            break
    # 模式2: GIMPLE if (i_2(D) <= N) / (i < N) 跳转（循环头，变量带 (D) 版本标记）
    if not bounds and not unknown:
        for m in re.finditer(r"if\s*\([^;]*?<=\s*(\d+)\s*\)", body):
            bounds.append(int(m.group(1)) + 1)
        if not bounds:
            for m in re.finditer(r"if\s*\([^;]*?<\s*(\d+)\s*\)", body):
                bounds.append(int(m.group(1)))
    elem = max((n.mem_bytes for n in g.nodes if n.mem_bytes), default=8)
    if unknown or not bounds:
        g.working_set = 0   # 0 表示"依赖运行时/未知"，cache pass 据此标记 unknown
    else:
        prod = 1
        for b in bounds:
            prod *= b
        g.working_set = prod * elem


# ---------------------------------------------------------------------------
# C++ 文本 fallback（保留，备用）—— 见 _extract_cpp_loops
# build_graph 的统一定义见上方 build_from_gimple 之后（含 gimple_text 接口）。

# ---------------------------------------------------------------------------
# 特征向量（喂 ML）
# ---------------------------------------------------------------------------
def waiting_chain(g: Graph) -> Dict[str, object]:
    """
    DAG 级等待链报告（2026-09-25）：与 wait_chain.py 的源码级检测互补。
    基于 def-use 边 + loop_carried + 关键路径 + 数组别名三源交叉：
      kind 判定优先级：mem_alias > alu_serial > independent
    数组名归一：*_N / a[i] / a_5(D) 的 SSA 修饰全部剥掉，沿 def 链 BFS
    收集语义名，步进归纳变量（i=i+1）进黑名单剔除。
    """
    carried = [n for n in g.nodes if n.loop_carried]

    def _base_name(x: str) -> str:
        x = re.sub(r"\[.*\]", "", x)
        x = x.lstrip("*").strip()
        x = re.sub(r"\(D\)$", "", x)
        return x

    # 步进归纳变量黑名单：i = i +/- 常量 的 target（它们参与地址计算但不是数组）
    step_vars = set()
    for n in g.nodes:
        if (n.kind == "binop" and n.target and n.target in n.operands
                and n.op in ("+", "-")):
            others = [o for o in n.operands if o != n.target]
            if others and re.fullmatch(r"0x[0-9a-fA-F]+|\d+", others[0]):
                step_vars.add(n.target)

    idmap = {n.id: n for n in g.nodes}
    def_map = {}
    for n in g.nodes:
        if n.target:
            def_map.setdefault(n.target, n.id)

    def _trace_bases(start_names, depth_limit=6) -> set:
        """从 SSA 名出发沿 def 链 BFS，收集链上节点 target/operands 的语义名。"""
        found, stack = set(), []
        for s in start_names:
            b = _base_name(s)
            if b and not b.startswith("_") and not re.fullmatch(r"\d+", b):
                found.add(b)          # 本身就是语义名（数组 array_ref 形态）
            elif s in def_map:
                stack.append(def_map[s])
        seen = set()
        while stack and len(seen) < depth_limit:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            nd = idmap[cur]
            cands = [nd.target] + nd.operands if nd.target else list(nd.operands)
            for c in cands:
                b = _base_name(c or "")
                if b and not b.startswith("_") and not re.fullmatch(r"\d+", b):
                    found.add(b)
                elif c and c in def_map and def_map[c] not in seen:
                    stack.append(def_map[c])
        return {x for x in found if x not in step_vars}

    stored, loaded = set(), set()
    for n in g.nodes:
        if n.kind == "store" and n.target:
            # 只 trace 指针基（store 的地址域）；operands 是数据值来源
            # （可能来自别的数组的 load），混进来会把 copy 误判成别名
            ptr = n.target.lstrip("*").strip()
            stored |= _trace_bases([ptr])
        if n.kind == "load":
            loaded |= _trace_bases(n.operands)

    alias = sorted(stored & loaded)
    if alias:
        kind = "mem_alias"
        chain = g.critical_path
        vec_ok = False
        sug = (f"数组 {alias} 同循环内既写又读 -> 存储携带依赖，向量化非法；"
               f"考虑 restrict 声明无别名 / 分双循环 / 滚动缓冲")
    elif carried:
        kind = "alu_serial"
        chain = max(n.crit_len for n in carried)
        vec_ok = False
        sug = (f"累加链 {sorted({n.target for n in carried if n.target})} 串行 "
               f"{chain:.1f} cy/iter；多累加器/树形归约可破链，SIMD 需 horizontal 补偿")
    else:
        kind = "independent"
        chain = g.critical_path
        vec_ok = bool(g.simd_candidates)
        sug = "无循环携带依赖 -> 可向量化（若访存连续）；tile/unroll 拓宽并行度"
    return {"kind": kind, "chain_cycles": chain, "critical_path": g.critical_path,
            "carried_vars": sorted({n.target for n in carried if n.target}),
            "alias_arrays": alias, "vec_ok": vec_ok, "suggestion": sug}


def feature_vector(g: Graph) -> Dict[str, float]:
    n = len(g.nodes)
    if n == 0:
        keys = ["n_nodes","n_load","n_store","n_binop","n_cmp","n_carry",
                "frac_contig","frac_stride","has_accum","simd_seed","n_edges"]
        return {k: 0.0 for k in keys}
    loads = [x for x in g.nodes if x.kind == "load"]
    stores = [x for x in g.nodes if x.kind == "store"]
    binops = [x for x in g.nodes if x.kind == "binop"]
    cmps = [x for x in g.nodes if x.kind == "cmp"]
    carry = [x for x in g.nodes if x.loop_carried]
    contig = [x for x in loads if x.mem_kind == "contig"]
    stride = [x for x in loads if x.mem_kind == "stride"]
    accum = [x for x in g.nodes if x.role == "accum"]
    return {
        "n_nodes": float(n),
        "n_load": float(len(loads)),
        "n_store": float(len(stores)),
        "n_binop": float(len(binops)),
        "n_cmp": float(len(cmps)),
        "n_carry": float(len(carry)),
        "frac_contig": float(len(contig) / max(1, len(loads))),
        "frac_stride": float(len(stride) / max(1, len(loads))),
        "has_accum": 1.0 if accum else 0.0,
        "simd_seed": 1.0 if g.simd_candidates else 0.0,
        "n_edges": float(len(g.edges)),
    }


if __name__ == "__main__":
    samples = {
        "sum": "uint64_t sum_arr(const uint64_t* a, size_t n){uint64_t s=0;for(size_t i=0;i<n;++i)s+=a[i];return s;}",
        "zero": "void zero_arr(uint64_t* a, size_t n){for(size_t i=0;i<n;++i)a[i]=0;}",
        "matmul_k": "void mul(){double A[100],B[100],C[100];for(int i=0;i<10;++i)for(int j=0;j<10;++j){double s=0;for(int k=0;k<10;++k)s+=A[i*10+k]*B[k*10+j];C[i*10+j]=s;}}",
        "transpose": "void tr(double* S,double* D,int N){for(int i=0;i<N;++i)for(int j=0;j<N;++j)D[j*N+i]=S[i*  N+j];}",
    }
    for name, src in samples.items():
        try:
            g = build_graph(src)
        except Exception as e:
            print(f"== {name} == ERROR {e}")
            continue
        print(f"== {name} == func={g.func_name} nodes={len(g.nodes)} simd={len(g.simd_candidates)}")
        for nd in g.nodes:
            print(f"  #{nd.id} {nd.kind}/{nd.op} carry={nd.loop_carried} role={nd.role} :: {nd.text[:45]}")
        print(f"  feat={feature_vector(g)}")
