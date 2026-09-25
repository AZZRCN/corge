"""本地静态代价模型（通用、对任意程序成立）。

2026-08-23 度量铁律修正：目标从 Ir（指令条数）切换为 **cycles（周期数）**。
原因：AVX2 宽指令 / 未对齐 load / cross-lane shuffle / 端口竞争在 Ir 上都记 1 条，
但实际有 cycle 惩罚，Ir 守不住速度。cycles 才是 Zen3 (EPYC 7B13) 真目标。

提供两个估计函数：
- estimate(src, arch)        -> 指令条数（旧 Ir 代理，降级为辅助对齐验证）
- estimate_cycles(src, arch) -> Zen3 静态 cycle 延迟之和（**搜索期快适应度**，新目标）

estimate_cycles 实现：g++ -O3 -march=arch -c 编译 -> objdump -d 提取每条指令
mnemonic -> 查 optimizer/zen3_penalty.json 的 per-mnemonic latency -> 求和。
这是 serial 上界粗估（吞吐/端口未建模 v1），但对“同源变异排序”足够。

callgrind Ir 降级为辅助（确认指令数级别无异常膨胀）；cycles 真值需 7B13 真机
perf，当前无真机，产物标注“未实测 cycles”。
"""
from __future__ import annotations
import os
import re
import sys
import json
import subprocess
import tempfile
import shutil


def _tool(name: str) -> str:
    # 优先用 PATH 里的（Windows 原生路径）
    p = shutil.which(name)
    if p:
        return p
    # Git Bash 风格路径 /d/... 转 Windows 绝对路径
    candidates = [
        f"D:/mingw64/bin/{name}.exe",
        f"C:/mingw64/bin/{name}.exe",
        f"D:/msys64/bin/{name}.exe",
        f"C:/msys64/bin/{name}.exe",
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return name


# ---------------------------------------------------------------------------
# Zen3 指令周期惩罚表加载（2026-09-13 起：表文件名由目标 profile 声明，
# 换平台 = 换 optimizer/targets/<name>.json，penalty 表随 profile 一起换）
# ---------------------------------------------------------------------------
_TARGETS_SYS = None


def _targets():
    """懒加载目标约束系统（避免 import 循环）。默认 profile 优先读
    optimizer/targets/ 下的 JSON，缺失回退内置 zen3_7b13。"""
    global _TARGETS_SYS
    if _TARGETS_SYS is None:
        _opt_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if _opt_dir not in sys.path:
            sys.path.insert(0, _opt_dir)
        from optimizer import targets as t
        _TARGETS_SYS = t
    return _TARGETS_SYS


def default_profile():
    return _targets().load()


# ---------------------------------------------------------------------------
# 工具链绑定（L1）：None → 本地 mingw 直编译（旧行为，windows-gnu approx 口径）；
# set_toolchain("remote_ssh") → Ubuntu ABI 编译（deployment 口径，慢但准）。
# 搜索期快适应度用 local，末代收口/验证用 remote_ssh——两层口径分离。
# ---------------------------------------------------------------------------
_TC_NAME = None


def set_toolchain(name) -> None:
    global _TC_NAME
    _TC_NAME = name


def _compile_obj(src: str, target_arch: str, extra_cxxflags: str):
    """编译 src → (res, asm_lines)。res=None 表示编译失败。
    走当前工具链通道；asm 行列表是所有代价函数的唯一汇编来源。"""
    flags = f"-march={target_arch}" + (f" {extra_cxxflags}" if extra_cxxflags else "")
    try:
        from profiler.toolchain import get_toolchain
        if _TC_NAME is not None:
            tc = get_toolchain(default_profile(), _TC_NAME)
            res = tc.compile(src, flags)
            if not res.get("ok"):
                return None, []
            lines = tc.disassemble(res)
            tc.cleanup(res)
            return res, lines
    except Exception:
        pass  # 工具链层异常 → 回退本地直编译
    # 本地直编译（原行为）
    gpp = _tool("g++.exe") if os.path.isfile("/d/mingw64/bin/g++.exe") else _tool("g++")
    fd, src_path = tempfile.mkstemp(suffix=".cpp", prefix="costloc_")
    obj_path = src_path[:-4] + ".o"
    try:
        with os.fdopen(fd, "w") as f:
            f.write(src)
        cmd = [gpp, "-O3", "-std=c++17", f"-march={target_arch}",
               "-g", "-c", "-o", obj_path, src_path]
        if extra_cxxflags:
            cmd.extend(extra_cxxflags.split())
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if r.returncode != 0 or not os.path.isfile(obj_path):
            return None, []
        objdump = _tool("objdump")
        out = subprocess.run([objdump, "-d", obj_path],
                             capture_output=True, text=True, timeout=120)
        lines = out.stdout.splitlines() if out.returncode == 0 else []
        return {"ok": True, "obj": obj_path, "local": True,
                "abi": "windows-gnu", "toolchain": "local", "accuracy": "approx"}, lines
    except Exception:
        return None, []
    finally:
        try:
            os.remove(src_path)
        except OSError:
            pass


_PENALTY = {}


def _load_penalty(profile=None) -> dict:
    """按 profile.penalty_table 加载 per-mnemonic 延迟表（带缓存）。
    旧签名 _load_penalty() 兼容：用默认 profile 的表。"""
    p = profile or default_profile()
    key = p.penalty_table
    tbl = _PENALTY.get(key)
    if tbl is None:
        path = os.path.normpath(os.path.join(
            os.path.dirname(__file__), "..", "optimizer", key))
        try:
            with open(path) as f:
                tbl = json.load(f)
        except Exception:
            tbl = {"default_latency": 1, "instructions": {}}
        _PENALTY[key] = tbl
    return tbl


def mnemonic_latency(mnem: str) -> int:
    """查 Zen3 单指令延迟（cycles）。未知指令回退 default_latency (=1)。"""
    p = _load_penalty()
    instrs = p.get("instructions", {})
    if mnem in instrs:
        return int(instrs[mnem])
    up = mnem.upper()
    if up in instrs:
        return int(instrs[up])
    return int(p.get("default_latency", 1))


# ---------------------------------------------------------------------------
# TARGET 一致性断言（修复 BUG：所有代价数据只对该文件标注的 target 有效，
# 静默传错 arch 会产出错误数字而不报警。调用方必须断言 arch 匹配。）
# ---------------------------------------------------------------------------
def _assert_target(target_arch: str) -> str:
    """返回本 penalty 表声明的 target 名；若 target_arch 不匹配则抛错。

    匹配规则：target_arch 等于 _meta.target，或在 _meta.aliases 别名列表中
    （大小写不敏感子串匹配，覆盖 'znver3'/'zen3'/'milan'/'7B13' 等调用约定名）。
    """
    p = _load_penalty()
    meta = p.get("_meta", {})
    declared = meta.get("target", "")
    if not meta.get("target_mandatory"):
        return declared
    ta = target_arch.lower()
    aliases = [a.lower() for a in meta.get("aliases", [])]
    if ta == declared.lower() or ta in aliases or any(ta in a for a in aliases):
        return declared
    raise ValueError(
        f"[cost_local] target_arch={target_arch!r} 不匹配 penalty 表声明的 "
        f"target={declared!r}（别名 {meta.get('aliases',[])}）。该表 cycles 仅对 "
        f"{declared} 有效，静默使用会得到错误数字。请传入正确 arch 或更新 penalty 表。")


def syscall_cost(src: str) -> dict:
    """估算源码里的 syscall 内核态惩罚（AMD EPYC 7B13 / Zen3）。

    识别热点循环体内的频繁 syscall 模式（分配/锁/IO），返回：
      {"total_cycles": int, "hits": [{"kind":str,"where":str,"cycles":int}, ...],
       "target": str}
    这是内核态 wall-cycles 估计（entry/exit + 典型内核工作），非用户态指令延迟，
    与 estimate_cycles_v2 的吞吐 cost 是**不同维度**，需加性叠加。
    """
    p = _load_penalty()
    sc = p.get("syscall", {})
    pats = sc.get("patterns", {})
    by_name = sc.get("by_name", {})
    base = int(sc.get("syscall_base", 700))
    hits = []
    # 切分循环体（粗略：按 for/while 分块，在块内计数模式）
    loops = re.split(r"(?:for|while)\s*\([^)]*\)\s*\{", src)
    for blk in loops[1:]:  # 第一个块是循环前，跳过
        # 取块首 ~400 字符作为循环体窗口（足够覆盖循环首部分配/锁）
        body = blk[:600]
        for pname, pinfo in pats.items():
            rx = pinfo.get("match", "")
            if not rx:
                continue
            for m in re.finditer(rx, body):
                per = int(pinfo.get("penalty_per_occurrence", base))
                hits.append({"kind": pname, "where": m.group(0)[:30],
                             "cycles": per})
    total = sum(h["cycles"] for h in hits)
    return {"total_cycles": total, "hits": hits,
            "target": p.get("_meta", {}).get("target", "")}


def _syscall_penalty_for_src(src: str) -> float:
    """供 estimate_cycles_v2 调用的 syscall 加性惩罚（每元素维度粗估）。

    策略：统计全源码里循环内（for/while 块内）的 syscall 模式命中数，
    每个命中按其 cycles 惩罚累加到每元素 cost（保守：假设每次迭代触发一次）。
    这是相对惩罚，目的是让“频繁 syscall 的热点”在搜索期被识别为次优，
    引导 mutator 去做“循环外提分配/锁/IO”类改写（呼应 small_00 623ms 教训）。
    """
    try:
        sc = _load_penalty().get("syscall", {})
        pats = sc.get("patterns", {})
        if not pats:
            return 0.0
        loops = re.split(r"(?:for|while)\s*\([^)]*\)\s*\{", src)
        pen = 0.0
        for blk in loops[1:]:
            body = blk[:600]
            for pinfo in pats.values():
                rx = pinfo.get("match", "")
                if not rx:
                    continue
                n = len(re.findall(rx, body))
                if n:
                    pen += n * float(pinfo.get("penalty_per_occurrence", 700))
        return pen
    except Exception:
        return 0.0



# ---------------------------------------------------------------------------
# 2026-09-13 约束系统改造：cache 容量/miss 惩罚不再硬编码，
# 全部读目标 profile（optimizer/targets/<name>.json）。miss_penalty 为累加口径。
# 旧模块级常数 _CACHE_MISS_PENALTY/_CACHE_SIZE 保留为惰性视图（向后兼容）。
# ---------------------------------------------------------------------------
def _cache_miss_penalty() -> dict:
    p = default_profile()
    return {lv: p.miss_penalty(lv) for lv in ("L1", "L2", "L3", "DRAM", "unknown")}


def _cache_size_map() -> dict:
    p = default_profile()
    return {lv: p.cache_size(lv) for lv in ("L1", "L2", "L3")}


class _ProfileView(dict):
    """惰性 profile 视图：每次下标访问实时取值（换 profile 后旧引用也生效）。"""
    def __init__(self, getter):
        super().__init__()
        self._getter = getter
    def __getitem__(self, k):
        return self._getter()[k]
    def get(self, k, default=None):
        return self._getter().get(k, default)


_CACHE_MISS_PENALTY = _ProfileView(_cache_miss_penalty)
_CACHE_SIZE = _ProfileView(_cache_size_map)


def _cache_level_for(working_set: int) -> str:
    """基于工作集估计主命中层级（由目标 profile 的缓存容量决定）。"""
    return default_profile().cache_level_for(working_set)


def estimate_cycles_with_graph(src: str, target_arch: str = "znver3",
                               extra_cxxflags: str = "") -> dict:
    """
    扩展 cycles 估计：ALU latency（objdump 静态） + cache miss 惩罚（GRAPH mem 分析）。

    返回 dict：
      alu_cycles   : objdump 静态 ALU/指令延迟之和（不含 miss）
      mem_penalty  : 访存 miss 惩罚总和（基于 GRAPH 工作集 + 访存次数）
      total_cycles : alu_cycles + mem_penalty
      n_load       : 识别的 load 数
      cache_level  : 主命中层级（L1/L2/L3/DRAM）
      working_set  : 估计工作集（字节，0=未知）

    这是 cache 层 pass 的快适应度：对齐/分块/prefetch 降低 miss 率后，
    mem_penalty 应下降，total_cycles 下降。
    """
    # 1) ALU 部分：复用原 estimate_cycles
    alu = estimate_cycles(src, target_arch, extra_cxxflags)
    # 2) GRAPH mem 分析
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "optimizer"))
        from optimizer.graph.ir_graph import build_graph
        g = build_graph(src)
    except Exception:
        g = None
    if g is None:
        return {"alu_cycles": alu, "mem_penalty": 0, "total_cycles": alu,
                "n_load": 0, "cache_level": "unknown", "working_set": 0}
    # 统计 load 次数（按 DAG 节点；实际循环迭代次数未知，这里用"每迭代 1 次"的静态计数，
    # 即 miss 惩罚 = 单迭代 miss × 1，排序时相对值有效；绝对 cycles 需乘迭代次数，由调用方处理）
    loads = [n for n in g.nodes if n.kind == "load"]
    n_load = len(loads)
    level = _cache_level_for(g.working_set)
    # 单迭代 miss 惩罚（保守：所有 load 都按主层级 miss）
    per_load = _CACHE_MISS_PENALTY[level]
    mem_penalty = n_load * per_load
    return {
        "alu_cycles": alu,
        "mem_penalty": mem_penalty,
        "total_cycles": alu + mem_penalty,
        "n_load": n_load,
        "cache_level": level,
        "working_set": g.working_set,
    }


# 反汇编指令行(MinGW objdump)：字节区长度不定、结尾空格数不定
#   0:	48 85 d2             	test   %rdx,%rdx
#   30:	c5 fd d4 00         	vpaddq (%rax),%ymm0,%ymm0
# 宽松匹配：地址: 后跟若干 "hex+空白" 再跟空白 再跟助记符
_INSN_RE = re.compile(r"^\s*[0-9a-f]+:\s+(?:[0-9a-f]{2}\s+)+\t?\s*")
_MNEM_RE = re.compile(r"^\s*[0-9a-f]+:\s+(?:[0-9a-f]{2}\s+)+\t?\s*([A-Za-z][A-Za-z0-9]*)")


def _count_text_insn(lines: list) -> int:
    """统计 .text 段反汇编指令条数（输入 = objdump 行列表）。"""
    n = 0
    in_text = False
    for line in lines:
        if line.startswith("Disassembly of section .text"):
            in_text = True
            continue
        if line.startswith("Disassembly of section "):
            in_text = False
            continue
        if not in_text:
            continue
        if _INSN_RE.match(line):
            n += 1
    return n


def _align_penalty(mnem: str) -> int:
    """多周期/对齐惩罚：手写 `_mm256_loadu_si256`/`storeu` 是未对齐意图，
    Zen3 上若实际未对齐有 +2c penalty（见 zen3_penalty.json prefix_penalties）。
    静态模型无法得知运行时对齐，保守默认按未对齐计（手写 loadu = 主动放弃对齐保证）。
    仅对 256-bit 未对齐变体（vmovdqu/vmovups/及其 16/32/64 宽度后缀）施加。
    """
    p = _load_penalty()
    pp = p.get("prefix_penalties", {})
    loadu = pp.get("V256_LOADU", {})
    pen = int(loadu.get("penalty_if_unaligned", 0))
    if pen == 0:
        return 0
    # 匹配 256-bit 未对齐移动（ymm 操作数，mnemonic 含 'dqu'/'ups'）
    if ("dqu" in mnem.lower() or "ups" in mnem.lower()):
        # 仅 256 位（ymm）才显著；128 位 (xmm) vmovdqu 对齐 penalty 较小，按同表保守计
        return pen
    return 0


def _sum_cycle_latency(lines: list) -> int:
    """统计 .text 段反汇编指令的 Zen3 静态 cycle 延迟之和（输入 = objdump 行列表）。

    注意（架构诚实声明）：
      - 当前是 **serial latency 上界**（每条指令 latency 求和），未建模吞吐/端口竞争
        （ILP 可并行时此值偏高）。详见 zen3_penalty.json _meta "Throughput/port not modeled yet"。
      - 已施加 prefix_penalties.V256_LOADU/STOREU 对齐 penalty（手写 loadu/storeu 默认未对齐 +2c）。
      - 该模型假设目标 = AMD Zen3 (7B13)；在 Intel VM 上跑出的 cycles 不是 7B13 真值。
    """
    total = 0
    in_text = False
    for line in lines:
        if line.startswith("Disassembly of section .text"):
            in_text = True
            continue
        if line.startswith("Disassembly of section "):
            in_text = False
            continue
        if not in_text:
            continue
        m = _MNEM_RE.search(line)
        if m:
            mn = m.group(1)
            total += mnemonic_latency(mn)
            total += _align_penalty(mn)  # 多周期/对齐惩罚（用户要求的"多周期惩罚"落地）
    return total


def estimate(src: str, target_arch: str = "znver3",
             extra_cxxflags: str = "") -> int:
    """编译 src 并统计 .text 反汇编指令条数（旧 Ir 代理，降级为辅助验证）。"""
    res, lines = _compile_obj(src, target_arch, extra_cxxflags)
    if res is None:
        return 0
    return _count_text_insn(lines)


def estimate_cycles(src: str, target_arch: str = "znver3",
                    extra_cxxflags: str = "") -> int:
    """编译 src 并估算 Zen3 静态 cycle 延迟之和（**搜索期快适应度**，新目标）。

    用 g++ -O3 -march=arch -c 编译 -> objdump -d -> 每条指令查 zen3_penalty.json
    latency -> 求和。serial 上界粗估，对同源变异排序足够。失败返回 0。
    """
    _assert_target(target_arch)  # BUG 修复：错 arch 静默用 1c 必须拦下
    res, lines = _compile_obj(src, target_arch, extra_cxxflags)
    if res is None:
        return 0
    return _sum_cycle_latency(lines)


def score_with_penalty(src: str, target_arch: str = "znver3",
                        extra_cxxflags: str = "", use_v2: bool = False) -> float:
    """自博弈代价函数：estimate_cycles + 结构性惩罚启发式。

    use_v2=False（默认）：base = v1 serial latency 上界（estimate_cycles）。
    use_v2=True：base = v2 throughput 每元素 cost（estimate_cycles_v2），
                 能在端口竞争维度区分向量化 vs 标量（v1 打不穿的维度）。
    """

    base = estimate_cycles_v2(src, target_arch, extra_cxxflags) if use_v2 \
        else estimate_cycles(src, target_arch, extra_cxxflags)
    if base == 0:
        return float("inf")  # 编译失败 → 判极劣，淘汰
    # ---- 启发式惩罚（不依赖外部 ref，纯结构自判）----
    penalty = 0.0
    # 统计 load/store 与运算指令（基于源码正则粗估，避免再编译）
    # 区分对齐版（_mm256_load_si256，零 loadu penalty）与 loadu 版
    n_load = len(re.findall(r"_mm256_loadu_si256|_mm256_load_si256|vmovdqu|vmovdqa|movq\s+\(", src))
    n_store = len(re.findall(r"_mm256_storeu_si256|_mm256_store_si256|vmovdqu\s+.*,|vmovdqa\s+.*,", src))
    n_op = len(re.findall(r"_mm256_(add|sub|and|or|xor|mul)", src))
    aligned_vec = bool(re.search(r"_mm256_load_si256|_mm256_store_si256|vmovdqa", src))
    mem = n_load + n_store
    total_insn = mem + n_op
    # 访存 bound 惩罚：纯搬运/常量 map（运算 <=1），向量化省前端不省端口。
    # 但对齐版（零 loadu penalty）在计算密集（n_op>=2）时，向量化仍可能赢——
    # 仅对"纯访存 + 未对齐"双重叠加才重罚；对齐版纯访存保守只罚 5%（不强杀）。
    if total_insn > 0 and mem / total_insn >= 0.6 and n_op <= 1:
        if aligned_vec:
            penalty += base * 0.05  # 对齐版纯搬运：轻罚（端口仍瓶颈，但省了 loadu penalty）
        else:
            penalty += base * 0.15  # 未对齐纯搬运：重罚（足以让 copy 类负优化自死）
    # 计算密集（n_op>=2）：对齐版减免收尾惩罚（向量化收益可覆盖收尾）
    # 收尾惩罚：检测标量收尾循环（'for (; i < (n); ++i)' 模式）
    if re.search(r"for\s*\(\s*;\s*\w+\s*<\s*\([^)]+\)\s*;\s*\+\+\w+\s*\)", src):
        if aligned_vec and n_op >= 2:
            penalty += 2.0   # 对齐计算密集：收尾开销小，轻罚
        else:
            penalty += 8.0   # 通用：收尾循环头 + 分支 ~8c 保守估计
    return base + penalty


# ---------------------------------------------------------------------------
# v2: throughput 感知调度模拟器（2026-08-23 22:47 后端工具补全）
# 取代 serial latency 上界求和，用 port 资源约束做轻量列表调度，
# 算真实 makespan 下界（吞吐维度），让 graph_simd 能在"端口竞争"维度
# 分出胜负（serial 维度手写向量化打不赢编译器，throughput 维度才能显优势）。
# ---------------------------------------------------------------------------
def _port_info(mnem: str) -> dict:
    """查指令的 port 映射 + reciprocal throughput + latency。"""
    p = _load_penalty()
    ports = p.get("ports", {})
    up = mnem.upper()
    # 先查精确 mnemonic（如 VPADDQ），再查前缀（如 VMOV* / VMOD*）
    if up in ports:
        return ports[up]
    # 前缀匹配：VMOVDQU / VMOVDQA / VMOVUPS 等归到 VMOV* 组
    for key, val in ports.items():
        if key.endswith("*") and up.startswith(key[:-1]):
            return val
    # 兜底：未知指令按通用 ALU（多端口、rpt=0.25）
    return {"ports": ["0", "1", "5", "6"], "rpt": 0.25}


def _extract_insn_sequence(lines: list) -> List[str]:
    """从 .text 段提取按程序序排列的指令行（含操作数，用于依赖分析）。
    输入 = objdump 行列表。"""
    seq = []
    in_text = False
    for line in lines:
        if line.startswith("Disassembly of section .text"):
            in_text = True
            continue
        if line.startswith("Disassembly of section "):
            in_text = False
            continue
        if not in_text:
            continue
        m = _MNEM_RE.search(line)
        if m:
            seq.append(line.strip())
    return seq


def _parse_reg_def_use(asm_line: str):
    """极简依赖分析：从 objdump 行提取 dst 寄存器（def）与 src 寄存器（use）。
    格式：'地址:\t opcode dst, src1, src2' 或 'opcode dst, src'。
    只认 %rxx / %ymmX / %xmmX / %eax 等寄存器，忽略立即数/内存。"""
    # 去掉地址和字节区
    m = _MNEM_RE.search(asm_line)
    if not m:
        return None, set()
    # 取 mnemonic 之后的操作数区
    after = asm_line[m.end():]
    # 去掉注释
    after = after.split("#")[0].strip()
    if not after:
        return None, set()
    # 逗号分隔操作数
    parts = [a.strip() for a in after.split(",")]
    regs = set()
    for pt in parts:
        # 提取 % 开头的寄存器
        for rm in re.finditer(r"%([a-z]{2,4}\d+|\w+)", pt):
            regs.add(rm.group(0))
    if not regs:
        return None, set()
    # dst = 第一个操作数（约定：x86 AT&T dst 在最后；但 objdump 默认 AT&T 即 src,dst 顺序？
    # objdump -d 默认 Intel 语法：'add %eax, %ebx' 是 AT&T？ 实际 objdump 默认 AT&T:
    #   'add %eax,%ebx' 含义 ebx += eax；dst=%ebx=最后操作数。
    # 为稳妥：def = 最后一个寄存器，use = 其余。
    dst = parts[-1] if parts else None
    dst_reg = None
    if dst:
        dm = re.search(r"%([a-z]{2,4}\d+|\w+)", dst)
        if dm:
            dst_reg = dm.group(0)
    use_regs = set()
    for pt in parts[:-1]:
        for rm in re.finditer(r"%([a-z]{2,4}\d+|\w+)", pt):
            use_regs.add(rm.group(0))
    return dst_reg, use_regs


def _schedule_seq_flat(seq: List[str]) -> float:
    """flat 列表调度：返回整个序列的 makespan（吞吐下界，非 serial 求和）。

    每条指令：发射时间 = max(依赖就绪, 最早可用 port 空闲)；
    完成 = 发射 + latency；占用所选 port 1/rpt 周期。
    这是资源约束下界，能区分"端口宽/ILP 高"vs"端口冲突密集"。
    """
    reg_ready = {}
    port_free = {}
    makespan = 0.0
    for asm in seq:
        mnem_m = _MNEM_RE.search(asm)
        if not mnem_m:
            continue
        mnem = mnem_m.group(1)
        info = _port_info(mnem)
        lat = mnemonic_latency(mnem)
        ports = info.get("ports", ["0", "1", "5", "6"])
        rpt = float(info.get("rpt", 0.25))
        occ = 1.0 / rpt if rpt > 0 else 1.0
        dst, uses = _parse_reg_def_use(asm)
        t_dep = 0.0
        for u in uses:
            t_dep = max(t_dep, reg_ready.get(u, 0.0))
        t_port = min(port_free.get(p, 0.0) for p in ports)
        t_issue = max(t_dep, t_port)
        t_done = t_issue + lat
        chosen = min(ports, key=lambda p: port_free.get(p, 0.0))
        port_free[chosen] = t_issue + occ
        if dst:
            reg_ready[dst] = t_done
        makespan = max(makespan, t_done)
    return makespan


def estimate_cycles_v2(src: str, target_arch: str = "znver3",
                       extra_cxxflags: str = "",
                       with_cache: bool = False) -> float:
    """v2: throughput 感知调度模拟，返回**每元素 cycles**下界（热点循环主导）。

    关键升级（相对 v1 serial 求和 + v2 全函数展开）：
      - 用 port 资源约束做轻量列表调度（RS 模型），得循环体 makespan。
      - **每元素 cost** = 循环体 makespan / 每次迭代处理的元素数。
        标量循环每迭代 1 元素 → /1；向量化主循环每迭代 4 元素 → /4。
        这样 4-wide 向量化的吞吐优势（端口利用率/前端摊薄）正确显现——
        这是 v1 serial 求和 + v2 全函数 flat 都看不到的维度。
      - 提取热点循环体：从源码正则定位首个 for 循环体，单独编译该片段，
        避免 main/收尾循环污染（v2 全函数展开的错误根源）。

    输出：每元素 cycles（越低越好）。失败回退 v1 serial 求和。
    """
    # 0) TARGET 一致性断言（BUG 修复：penalty 表仅对 7B13/Zen3 有效，
    #    错 arch 静默用 default_latency=1 会产出错误数字，必须拦下）
    _assert_target(target_arch)
    # 1) 提取非 main 热点函数体（含循环与外层块声明，如 size_t i=0）
    fn_body = _extract_hot_fn_body(src)
    if fn_body is None:
        # 无函数 → 退化 v1
        return float(estimate_cycles(src, target_arch, extra_cxxflags))
    # 2) 包装成可编译函数（保留 immintrin 等 include）
    includes = ""
    if "#include <immintrin.h>" in src:
        includes = "#include <immintrin.h>\n"
    # wrapper 用常见参数名（dst/a/b/src/d/c），覆盖绝大多数热点循环变量名
    wrapper = (includes + "#include <cstdint>\n#include <cstddef>\n"
               "void __hot_kernel(uint64_t* dst, const uint64_t* a, const uint64_t* b, "
               "const uint64_t* src, uint64_t* d, size_t n) {\n" + fn_body + "\n}\n")
    gpp_note = None  # 编译统一走 _compile_obj（工具链通道可选）
    res, lines = _compile_obj(wrapper, target_arch, extra_cxxflags)
    try:
        if res is None:
            return float(estimate_cycles(src, target_arch, extra_cxxflags))
        seq = _extract_insn_sequence(lines)
        if not seq:
            return float(estimate_cycles(src, target_arch, extra_cxxflags))
        body_cost = _schedule_seq_flat(seq)
        # 3) 每元素 cost：向量化主循环（步进 4）vs 标量（步进 1）
        elems_per_iter = _guess_elems_per_iter(fn_body)
        per_elem = body_cost / elems_per_iter
        # 3.5) loadu 对齐 penalty：手写 loadu 默认未对齐 +2c/条（对齐版免）
        # 仅在源码明确用 loadu 时加（对齐版用 load_si256 不加）
        if "_mm256_loadu_si256" in src or "vmovdqu" in src:
            per_elem += 2.0 * 0.25  # 每条 loadu +2c，按每迭代 1 条 load 粗估
        # 3.6) cache miss 权重融合（with_cache=True 时）：
        #   热点工作集 → 主命中层级 → miss 惩罚。若工作集超出 L1/L2 容量，
        #   每元素真实 cost 需叠加 miss 延迟。让 cache 层改写（align/tile/prefetch）
        #   在代价模型里显形（否则 v2 只看吞吐不感知 memory stall）。
        #   权重 = 1 + miss_prob × miss_cycles_norm，miss_cycles_norm 取 miss 惩罚
        #   与每元素基准吞吐成本的比值（避免绝对值失真）。
        if with_cache:
            try:
                from optimizer.graph.cache_pass import (analyze_cache,
                                                        prefetch_aware_miss_prob,
                                                        mlp_miss_stall)
                from optimizer.graph.ir_graph import build_graph
                g = build_graph(src)
                if g is not None:
                    cinfo = analyze_cache(g)
                    miss = cinfo.get("miss_cycles", 0)
                    level = cinfo.get("level", "L1")
                    if level in ("L2", "L3", "DRAM", "unknown") and miss > 0:
                        miss_prob, pf_extra = prefetch_aware_miss_prob(src, level)
                        # 2026-09-25 MLP 感知口径：miss 并发解析（MSHR）+ 与计算
                        # 异步重叠 + 预取到达隐藏。k = miss_prob × 每迭代访存数。
                        n_mem = cinfo.get("n_load", 1) + cinfo.get("n_store", 0)
                        k_miss = miss_prob * max(n_mem, 1)
                        epi = max(elems_per_iter, 1)
                        stall, minfo = mlp_miss_stall(src, level, k_miss,
                                                      per_elem * epi)
                        per_elem += stall / epi + pf_extra
                        if stall <= 0.0:
                            # MLP+预取全隐藏 → 退回轻微加权（保留带宽压力信号）
                            miss_norm = miss / max(per_elem, 1.0)
                            per_elem *= (1.0 + 0.25 * miss_prob
                                         * min(miss_norm, 4.0))
            except Exception:
                pass  # cache 分析失败 → 不加权，保持 v2 原行为
        # 3.7) syscall 内核态惩罚（2026-08-23 用户要求：syscall 代价特殊，
        #   内核态也占时间，precious small_00 因频繁 syscall 卡 623ms 实证）。
        #   循环内分配/锁/IO 每次迭代触发一次 syscall 的 wall-cycles 估计，
        #   加性叠加到每元素 cost，让 syscall-bound 热点在搜索期被识别为次优。
        try:
            sc_pen = _syscall_penalty_for_src(src)
            per_elem += sc_pen
        except Exception:
            pass
        return per_elem
    except Exception:
        return float(estimate_cycles(src, target_arch, extra_cxxflags))


def _extract_hot_fn_body(src: str) -> Optional[str]:
    """提取首个非 main 函数的**整个函数体**（含循环与外层块声明如 size_t i=0）。

    用整个函数体而非单独循环体，避免丢失外层变量声明（如 `size_t i = 0;`
    在 `_gen_simd_rewrite` 生成的 `{ idx=0; for(...)... }` 外层块里）。
    返回的体用于 wrapper 直接编译调度。
    """
    for m in re.finditer(r"\b(?:[\w:~]+[\w\s\*]*?)\s+(\w+)\s*\(([^)]*)\)\s*(?:const)?\s*\{", src):
        fn = m.group(1)
        if fn == "main":
            continue
        # 配对函数体的 {}
        depth = 0
        i = m.end() - 1  # 指向 '{'
        start = i
        while i < len(src):
            if src[i] == "{":
                depth += 1
            elif src[i] == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        return src[start + 1:i]  # 不含外层 {}
    return None


def _extract_hot_loop_body(src: str) -> Optional[str]:
    """从源码提取热点 for 循环体（含 for 头与体），用于单独编译调度。

    启发式（选最可能是热点的循环）：
      - **只在非 main 函数体内**提取（排除 main 的初始化/校验循环干扰）。
      - **向量化主循环优先**：含 `i += 4` / `i += 8` 步进的循环（手写 SIMD 主循环）评分最高。
      - 否则选**含数组/指针访问**最多的循环（计算热点特征，含 `a[i]` 和 `(p+i)` 两种形式）。
    """
    # 先切出非 main 函数体（第一个非 main 函数定义到其匹配的 '}'）
    fn_start = None
    for m in re.finditer(r"\b(?:[\w:~]+[\w\s\*]*?)\s+(\w+)\s*\(([^)]*)\)\s*(?:const)?\s*\{", src):
        fn = m.group(1)
        if fn == "main":
            continue
        fn_start = m.start()
        break
    if fn_start is None:
        # 无函数（纯代码片段）→ 全局搜
        search_region = src
    else:
        # 找该函数的匹配 '}'
        depth = 0
        i = src.find("{", fn_start)
        while i < len(src):
            if src[i] == "{":
                depth += 1
            elif src[i] == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        search_region = src[fn_start:i + 1]

    best = None
    best_score = -1
    # 匹配 for 头（含嵌套括号）后跟块或单语句
    for m in re.finditer(r"\bfor\s*\((?:[^()]|\([^()]*\))*\)\s*(\{.*?\}|[^;{}]*;)", search_region, re.S):
        body = m.group(0)
        score = 0
        # 向量化主循环信号（强优先）
        if re.search(r"i\s*\+=\s*[48]\b", body):
            score += 100
        # 数组下标访问 a[i]
        n_arr = len(re.findall(r"\w+\[\w+\]", body))
        # 指针算术访问 (p + i) / (p+i)
        n_ptr = len(re.findall(r"\w+\s*\+\s*\w+", body))
        if n_arr == 0 and n_ptr == 0:
            continue
        score += (n_arr + n_ptr) * 10 + len(body) * 0.1
        if score > best_score:
            best_score = score
            best = body
    return best


def _guess_elems_per_iter(loop_body: str) -> int:
    """猜每迭代处理元素数：向量化主循环步进 4 → 4；否则 1。
    检测 'i += 4' / 'i+4<=' 等模式。"""
    if re.search(r"i\s*\+=\s*4|i\s*\+=\s*8|\+\s*4\s*<=|\+\s*8\s*<=", loop_body):
        return 4
    if re.search(r"i\s*\+=\s*8", loop_body):
        return 8
    return 1


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        s = open(sys.argv[1]).read()
        arch = sys.argv[2] if len(sys.argv) > 2 else "znver3"
        print("insn:", estimate(s, arch), "cycles:", estimate_cycles(s, arch),
              "score:", score_with_penalty(s, arch))
