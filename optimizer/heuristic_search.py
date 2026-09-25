"""
optimizer/heuristic_search.py — 启发式搜索（替代写死规则）

核心思想（响应用户批评"写死规则有盲区"）：
  - 不靠"匹配A→改B"的写死规则推导，而是用**变异算子 + Ir 反馈 + 淘汰**的
    进化搜索自动发现改进。
  - 热点定位：用 callgrind 的 summarize(hotspots) 找 Ir 最重的函数/行，
    作为变异算子的启发式上下文（ctx），但**算子本身通用、不绑定模式**。
  - (1+λ) 进化策略：
      维护当前最优种群 pop（首代为原基线）。
      每代：对 pop 中每个个体，随机施加 1..K 个变异算子，生成 λ 个子代。
      所有子代：bytecmp 闸门（不过直接淘汰）→ VM callgrind Ir（base vs cand）。
      只保留 Ir 严格下降且 bytecmp 过的子代，并入下一代 pop。
      收敛条件：连续 G 代无改进 / Ir 下降 < eps。
  - high-risk 允许：变异算子含 SIMD 替换（vec_scan/use_adc/simd_store/pragma_target），
    但一律过 bytecmp 硬闸门，错误变体绝不接受。
  - 铁律：编译 -march=TARGET（znver3）；绝不 #pragma GCC optimize；Ir 唯一真值。

依赖：profiler.driver (compile_local)、profiler.gate (bytecmp)、
      profiler.callgrind (parse_callgrind/summarize/remote 采集)。
"""
from __future__ import annotations
import os
import re
import sys
import time
import hashlib
import tempfile
import random
import shutil
from typing import Tuple, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optimizer.mutators import ALL_MUTATORS, muts_for_profile
from optimizer.graph.preexpand import preexpand
import profiler.gate as gate
import profiler.driver as driver
import profiler.callgrind as callgrind
import profiler.cost_local as cost_local
import profiler.wallclock as wallclock  # v3 分解式墙钟模型 + receipt


class HeuristicSearcher:
    def __init__(self, target_arch: str = "znver3", remote: bool = False,
                 host: str = "192.168.1.66", user: str = "azzr",
                 key: str = None, workdir: str = None, verbose: bool = True,
                 seed: int = 20260823, k_call: int = 2,
                 remote_dir: str = None,  # None -> 每实例唯一子目录（并行搜索防串号）
                 # ---- 三处新资产集成开关（默认开启，向后兼容）----
                 profile=None, cap_gate: bool = True,
                 preexpand_on: bool = True, wall_fitness: bool = True,
                 wait_focus: bool = True, deopt_augment: bool = True,
                 ir_noise_pct: float = 0.05):
        self.target_arch = target_arch
        self.remote = remote
        self.host = host
        self.user = user
        self.key = key or os.path.expanduser("~/.ssh/id_ed25519")
        self.verbose = verbose
        self.k_call = k_call  # 每代最多跑 callgrind 的子代数（远程节流）
        self.remote_dir = remote_dir or (
            f"/tmp/avx2_hs_bench_{os.getpid()}_{int(time.time())}")
        self.profile = profile  # None -> muts_for_profile 内部加载默认 profile
        self.cap_gate = cap_gate            # (a) 能力闸门
        self.preexpand_on = preexpand_on    # (b) 预展开预处理
        self.wall_fitness = wall_fitness    # (c) 主适应度切 estimate_wall
        self.wait_focus = wait_focus        # (d) 等待链聚焦采样（2026-09-25）
        self.deopt_augment = deopt_augment  # (e) 反向优化器打散种群（2026-09-25）
        self.ir_noise_pct = ir_noise_pct    # (f) Ir 测量噪声带（callgrind 非确定性）
        self.workdir = workdir or tempfile.mkdtemp(prefix="avx2_hs_")
        os.makedirs(self.workdir, exist_ok=True)
        # receipt 目录：每次采纳新个体时落盘前后对比收据
        self.receipts_dir = os.path.join(self.workdir, "receipts")
        os.makedirs(self.receipts_dir, exist_ok=True)
        self._receipt_no = 0
        self.rng = random.Random(seed)
        self._frontier_cache: dict = {}  # 前景 LRU（key=hash(src)）
        self._ref_cache: dict = {}       # VM ref 编译缓存（key=sha1(ref_src)）
        # BUG 修复：搜索框架产物必须标注其为谁优化（7B13/Zen3）。
        # 静默用错 arch 的代价模型会产出错误数字，强制断言 penalty 表 target。
        try:
            self.target_label = cost_local._assert_target(target_arch)
        except ValueError as e:
            # 不要静默吞掉——直接报错，避免产物被误标/误用
            raise
        # (a) 能力闸门：搜索用 mutator 池 = muts_for_profile 放行名单 ∩ 原有池。
        # 关闭闸门（cap_gate=False）时退回全集（向后兼容旧行为）。
        if self.cap_gate:
            self._cap_allowed = set(muts_for_profile(self.profile))
        else:
            self._cap_allowed = None
        if self.verbose:
            print(f"[hs] 启发式搜索: TARGET={target_arch} ({self.target_label}) "
                  f"remote={remote} mutators={len(ALL_MUTATORS)} "
                  f"cap_gate={cap_gate}(allowed={len(self._cap_allowed) if self._cap_allowed else 'ALL'}) "
                  f"preexpand={preexpand_on} wall_fitness={wall_fitness}")

    # ---- 本地快适应度：v3 分解式墙钟 cycles（搜索期排序用，非真值）----
    def _local_cycles(self, src: str) -> float:
        """搜索期快适应度。

        (c) 默认走 v3 分解式墙钟模型 wallclock.estimate_wall 的 cycles 分项
        （per-element 总分解周期，越低越好）。estimate_wall 失败/返回 0 时
        回退旧路径（v2 throughput -> v1 serial latency）并在日志标注 fallback，
        保证排序逻辑永不崩（返回 inf 仅当两路都失败）。

        设计：搜索框架对比的是'同一份源码的不同改写'，编译器行为一致，
        相对排序方向才重要——故不强制 NOVEC（NOVEC 只在 m_graph_simd
        单点自博弈裁判时用，避免 self 已向量化导致 child 永远打不穿）。
        v3 的 cycles 与 v2 的每元素 cost / v1 的 latency 和同方向（越低越好），
        不破坏后续 est_rows.sort / dropped 筛选逻辑。
        """
        if self.wall_fitness:
            try:
                # 远程模式：源码含 POSIX/大页特性（LC 评测机口径），本机 mingw 编不过，
                # fitness 必须走部署口径通道（VM 编译+objdump），否则永远 0 → inf
                ch = "remote_ssh" if self.remote else None
                w = wallclock.estimate_wall(src, channel=ch)
                c = w.get("cycles", 0.0) if isinstance(w, dict) else 0.0
                if c and c > 0:
                    return float(c)
                if self.verbose:
                    print(f"[hs-fit] estimate_wall 返回 0/失败(cycles={c}) -> "
                          f"回退 v2/v1 路径")
            except Exception as e:
                if self.verbose:
                    print(f"[hs-fit] estimate_wall 异常({e}) -> 回退 v2/v1 路径")
        try:
            v2 = cost_local.estimate_cycles_v2(src, self.target_arch, with_cache=True)
            if v2 and v2 > 0:
                return v2
        except Exception:
            pass
        try:
            v1 = cost_local.estimate_cycles(src, self.target_arch)
            return v1
        except Exception:
            return float("inf")

    # ---- 编译（⑨ 门控，与基线同选项才能公平比 Ir）----
    def _compile(self, src: str, tag: str) -> str:
        path = os.path.join(self.workdir, f"{tag}.cpp")
        with open(path, "w") as f:
            f.write(src)
        exe = os.path.join(self.workdir, tag)
        try:
            return driver.compile_local(path, exe, self.target_arch,
                                        no_pie=self.remote)
        except Exception as e:
            if self.verbose:
                print(f"[hs] 编译失败 {tag}: {e}")
            return ""

    # ---- 本地零成本闸门：撕裂条件编译/语法坏点本地拦下，不浪费 VM ----
    def _pp_gate(self, src: str) -> bool:
        """静态预处理器健全性：行首 #if/#ifdef/#ifndef 与 #endif 计数守恒。
        零成本，先于一切编译。串联 mutator 撕裂条件编译的经典残留形态
        （unterminated #ifdef / 多余 #endif）在此直接判死。"""
        depth = 0
        for line in src.splitlines():
            s = line.lstrip()
            if s.startswith("#"):
                body = s[1:].lstrip()
                if body.startswith(("if", "ifdef", "ifndef")):
                    depth += 1
                elif body.startswith("endif"):
                    depth -= 1
                    if depth < 0:
                        return False
        return depth == 0

    def _local_syntax_ok(self, src: str, tag: str) -> bool:
        """本地 g++ -fsyntax-only（不产码不运行，纯语法验证，允许的环境铁律内
        「离线编译验证」）。拦下串联 mutator 产生的编译坏点，避免 scp+VM 编译白跑。
        本机无编译器时不拦（退回 VM 闸门兜底）。"""
        import subprocess
        gpp = shutil.which("g++") or shutil.which("g++.exe")
        if not gpp:
            return True
        path = os.path.join(self.workdir, f"{tag}_syn.cpp")
        with open(path, "w", encoding="utf-8") as f:
            f.write(src)
        try:
            r = subprocess.run([gpp, "-fsyntax-only", "-std=c++20",
                                f"-march={self.target_arch}", path],
                               capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            return False
        return r.returncode == 0

    # ---- 远程 bytecmp 闸门：VM 上编译两个 src，跑同一输入对比 stdout ----
    def _gate_remote(self, ref_src: str, cand_src: str, input_path: str,
                     tag: str) -> bool:
        """返回 True 表示 cand 与 ref 输出一致（正确性闸门）。
        VM 上编译两个 bin，用同一 stdin 跑，对比 stdout 字节。
        2026-09-25 增两级本地零成本前置闸门（pp 守恒 + 本地 syntax-only）：
        串联 mutator 撕裂条件编译的坏子代在本地判死，不再 scp+VM 编译白跑；
        ref 侧按源码哈希缓存编译产物（同一 base_src 的多子代只编译一次 ref）。"""
        import subprocess
        # 0) 本地零成本闸门
        if not self._pp_gate(cand_src):
            if self.verbose:
                print(f"[hs] pp 守恒失败 {tag}（#if/#endif 不守恒）")
            return False
        if not self._local_syntax_ok(cand_src, tag):
            if self.verbose:
                print(f"[hs] 本地语法闸门失败 {tag}（不送 VM）")
            return False
        ref_path = os.path.join(self.workdir, f"{tag}_ref.cpp")
        cand_path = os.path.join(self.workdir, f"{tag}_cand.cpp")
        with open(ref_path, "w") as f:
            f.write(ref_src)
        with open(cand_path, "w") as f:
            f.write(cand_src)
        h = hashlib.sha1(ref_src.encode("utf-8")).hexdigest()[:10]
        ref_bin = self._ref_cache.get(h) or f"{self.remote_dir}/bin_ref_{h}"
        cand_bin = f"{self.remote_dir}/bin_{tag}_cand"
        cxx_cand = (f"cd {self.remote_dir} && g++ -O3 -g -std=c++20 "
                    f"-march={self.target_arch} -no-pie -Wl,-z,max-page-size=2097152 "
                    f"-o {cand_bin} {os.path.basename(cand_path)}")
        # scp cand（每次都要）；ref 仅在缓存未命中时 scp+编译
        subprocess.run(["scp", "-i", self.key, "-o", "StrictHostKeyChecking=no",
                        "-o", "BatchMode=yes", cand_path,
                        f"{self.user}@{self.host}:{self.remote_dir}/"],
                      check=True, capture_output=True, text=True)
        if h not in self._ref_cache:
            subprocess.run(["scp", "-i", self.key, "-o", "StrictHostKeyChecking=no",
                            "-o", "BatchMode=yes", ref_path,
                            f"{self.user}@{self.host}:{self.remote_dir}/"],
                          check=True, capture_output=True, text=True)
            cxx_ref = (f"cd {self.remote_dir} && g++ -O3 -g -std=c++20 "
                       f"-march={self.target_arch} -no-pie -Wl,-z,max-page-size=2097152 "
                       f"-o {ref_bin} {os.path.basename(ref_path)}")
            r = callgrind._ssh_run(self.host, self.user, self.key, cxx_ref, timeout=300)
            if r.returncode != 0:
                if self.verbose:
                    print(f"[hs] 远程编译失败: {r.stderr[:200]}")
                return False
            self._ref_cache[h] = ref_bin
        # 跑两个 bin 对比
        stdin_remote = f"{self.remote_dir}/stdin_{tag}.in"
        subprocess.run(["scp", "-i", self.key, "-o", "StrictHostKeyChecking=no",
                        "-o", "BatchMode=yes", input_path,
                        f"{self.user}@{self.host}:{stdin_remote}"],
                      check=True, capture_output=True, text=True)
        cmd = (f"cd {self.remote_dir} && diff <({ref_bin} < {stdin_remote}) "
               f"<({cand_bin} < {stdin_remote}) > /dev/null && echo SAME || echo DIFF")
        r = callgrind._ssh_run(self.host, self.user, self.key, cmd, timeout=300)
        return "SAME" in r.stdout
    def _ir(self, src: str, input_path: str, tag: str) -> Tuple[int, Optional[Dict]]:
        """返回 (ir, ctx_or_None)。ctx 含 hotspots + 精确指针信息（来自 source_lines）。

        远程模式：跳过本地 _compile（避免 Windows 端无法编译 HEX 等含大对齐的源码），
        直接 collect_remote 在 VM 上编译 + callgrind。
        """
        if self.remote:
            try:
                src_path = os.path.join(self.workdir, f"{tag}.cpp")
                with open(src_path, "w") as f:
                    f.write(src)
                parsed = callgrind.collect_remote(
                    src_path,
                    host=self.host, user=self.user, key=self.key,
                    target_arch=self.target_arch,
                    remote_dir=self.remote_dir,
                    stdin_local=input_path, timeout=900)
                ir = parsed.get("total_ir", 0)
                summ = callgrind.summarize(parsed, top_n=10)
                ctx = self._extract_ctx(src, parsed.get("source_lines", []),
                                        summ.get("hotspots"))
                return ir, ctx
            except Exception as e:
                if self.verbose:
                    print(f"[hs] 远程 Ir 采集失败 {tag}: {e}")
                return 0, None
        # 本地模式：先编译
        exe = self._compile(src, tag)
        if not exe:
            return 0, None
        vg = shutil.which("valgrind")
        if not vg:
            return 0, None
        cg = os.path.join(self.workdir, f"{tag}.cg.out")
        try:
            import subprocess
            subprocess.run([vg, "--tool=callgrind",
                            f"--callgrind-out-file={cg}", exe],
                           stdin=open(input_path, "rb"),
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=120)
            if os.path.isfile(cg):
                parsed = callgrind.parse_callgrind(cg)
                summ = callgrind.summarize(parsed, top_n=10)
                ctx = self._extract_ctx(src, parsed.get("source_lines", []),
                                        summ.get("hotspots"))
                return parsed["total_ir"], ctx
        except Exception:
            return 0, None
        return 0, None
        # 本地
        vg = shutil.which("valgrind")
        if not vg:
            return 0, None
        cg = os.path.join(self.workdir, f"{tag}.cg.out")
        try:
            import subprocess
            subprocess.run([vg, "--tool=callgrind",
                            f"--callgrind-out-file={cg}", exe],
                           stdin=open(input_path, "rb"),
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=120)
            if os.path.isfile(cg):
                parsed = callgrind.parse_callgrind(cg)
                summ = callgrind.summarize(parsed, top_n=10)
                ctx = self._extract_ctx(src, parsed.get("source_lines", []),
                                        summ.get("hotspots"))
                return parsed["total_ir"], ctx
        except Exception:
            return 0, None
        return 0, None

    @staticmethod
    def _fn_of_line(src: str, line_no: int) -> str:
        """向上扫描找 line_no 所属的函数定义名（最后一个 `ret name(args) {` 之前的）。
        排除控制流关键字（if/for/while/switch/do/catch）。"""
        ctrl = {"if", "for", "while", "switch", "do", "catch", "namespace", "struct", "class"}
        lines = src.split("\n")
        if line_no < 1 or line_no > len(lines):
            return ""
        for i in range(line_no - 1, -1, -1):
            s = lines[i]
            m = re.search(r"(\b[\w:~]+[\w\s\*]*?)\s+(\w+)\s*\(([^)]*)\)\s*(?:const)?\s*\{", s)
            if m and m.group(2) not in ctrl:
                return m.group(2)
        return ""

    def _extract_ctx(self, src: str, source_lines: List[Dict],
                     hotspots: Optional[List[Dict]] = None) -> Dict:
        """启发式上下文提取：从 callgrind source_lines 高 Ir 行反查所属源码函数。
        这是'启发式'的核心——不写死规则，而是从热点定位信息推导变异目标。
        callgrind `positions: line` 模式下 fn= 多为数字 ID/hex 地址（用户函数被内联），
        故改用 source_lines 的有效行号反查函数定义。"""
        ctx = {}
        # 1) source_lines 行号 -> 反查函数，按函数聚合 Ir，选用户函数 Ir 最高者
        if source_lines:
            fn_ir: Dict[str, int] = {}
            for sl in source_lines:
                ln = sl.get("line", 0)
                if ln <= 0:
                    continue
                fn = self._fn_of_line(src, ln)
                if fn and fn not in ("main",):
                    fn_ir[fn] = fn_ir.get(fn, 0) + sl.get("ir", 0)
            if fn_ir:
                ranked = sorted(fn_ir.items(), key=lambda kv: kv[1], reverse=True)
                ctx["hot_fn"] = ranked[0][0]
                ctx["hot_fn_ir"] = ranked[0][1]
                ctx["hot_fn_rank"] = ranked[:5]
            # 指针名提取（高 Ir 行片段）
            top = sorted(source_lines, key=lambda x: x.get("ir", 0), reverse=True)[:5]
            ptr_names = set()
            for sl in top:
                ln = sl.get("line", 0)
                if ln <= 0:
                    continue
                lines = src.split("\n")
                lo = max(0, ln - 3)
                hi = min(len(lines), ln + 2)
                snippet = "\n".join(lines[lo:hi])
                for m in re.finditer(r"\b(\w+)\s*\+\+|(\*[\w]+)\s*[!=]|\b(\w+)\s*\*", snippet):
                    name = m.group(1) or m.group(2) or m.group(3)
                    if name and name not in ("if", "while", "for", "return"):
                        ptr_names.add(name.lstrip("*"))
            if ptr_names:
                candidates = [p for p in ptr_names
                              if p not in ("a", "b", "r", "A", "B", "R", "i", "j", "n")]
                ctx["scan_ptr"] = candidates[0] if candidates else list(ptr_names)[0]
                ctx["prefetch_ptr"] = ctx["scan_ptr"]
        # 2) hotspots 作为补充信息（即便名字是 ID，也保留供审计）
        if hotspots:
            ctx["hotspots"] = hotspots
        return ctx

    # 默认安全算子集（含通用循环变换；正确性由 bytecmp 闸门把关）
    # 注意：graph_simd 已从 SAFE_MUTATORS 移除（2026-08-23 实测 cycles 负收益 +24%），
    # 降级到 experimental 集——仅当 ctx 明确标记"编译器无法自动向量化"的结构才启用，
    # 否则手写 __m256i+loadu 在 trivial map/copy 上劣于编译器 -O2 标量版。
    SAFE_MUTATORS = ["pragma_target", "always_inline", "restrict", "prefetch",
                     "unroll", "loop_interchange", "align_arrays",
                     "strength_reduce", "invariant_hoist", "simd_scan",
                     "dealias_identity"]

    # cache 层物理改写：align_arrays 已进 SAFE（零语义风险，消 line 分裂）；
    # tile_loop 是 high-risk 结构性改写（改变循环嵌套），标 experimental，
    # 须由 gate(bytecmp) 真值收口——仅在 ctx 无精确指针信息时随机触发验证。

    # ---- 变异：随机选 k 个算子串行施加（含 safe + experimental）----
    # experimental (vec_scan/use_adc/simd_store) 仅在 ctx 有精确指针信息时真正改写，
    # 否则 no-op，不会破坏编译。这是"启发式"而非"写死规则"：目标由热点定位推导。
    def _mutate(self, src: str, ctx: Optional[Dict], k: int,
                names: Optional[List[str]] = None) -> Tuple[str, List[str]]:
        if ctx is None:
            ctx = {}
        if names is None:
            # graph_simd 进 experimental：仅当 ctx 显式要求（如"多指针/编译器无法向量化"标记）才在 _mutate 内被采纳
            names = self.SAFE_MUTATORS + ["vec_scan", "use_adc", "graph_simd", "tile_loop",
                                           "modulo_elim", "vec_simd",
                                           "assume_aligned", "recip_div", "simd_widen"]
        # 等待链聚焦加权（2026-09-25）：分析当前母本的依赖链形态，
        # 把建议聚焦的算子放进候选池两次（采样概率×2），让"链型对了的算子"更易被抽中。
        if self.wait_focus:
            try:
                from optimizer.graph.wait_chain import analyze_wait_chains
                rep = analyze_wait_chains(src)
                focus = [f for f in rep.focus if f in ALL_MUTATORS or f in names]
                if focus:
                    names = names + focus  # 聚焦算子重复入池 → 采样权重翻倍
                # 恢复算子定向采样：母本带 __deopt 打散痕迹时，dealias_identity
                # 置顶三连入池（概率×3）——通用随机采样曾致 mac/divmod 恢复率
                # 仅 0.3-0.5%，定向后本地验证 6/6 可恢复。
                if "__deopt_make_identity" in src and "dealias_identity" in ALL_MUTATORS:
                    names = ["dealias_identity"] * 3 + names
            except Exception:
                pass
        chosen = self.rng.sample(names, k=min(k, len(names)))
        cur = src
        notes = []
        for nm in chosen:
            # (a) 能力闸门：放过 _cap_allowed 未放行的算子（profile ISA 不满足）
            if self._cap_allowed is not None and nm not in self._cap_allowed:
                continue
            if nm not in ALL_MUTATORS:
                continue
            cur, note, risk = ALL_MUTATORS[nm](cur, self.rng, ctx)
            notes.append(f"{nm}({risk}):{note}")
        return cur, notes

    def _frontier_of(self, src: str) -> float:
        """候选的前景（headroom，当前估算/理论下限）。同分候选里优先送
        headroom 大的进 VM callgrind——每单位 VM 时间换取的信息量更大。
        失败/超时返回 0（不影响主排序）。带 LRU 防重复分析。"""
        if not self.wait_focus:
            return 0.0
        key = hash(src) & 0xFFFFFF
        hit = self._frontier_cache.get(key)
        if hit is not None:
            return hit
        try:
            from optimizer.graph.wait_chain import frontier
            cyc = self._local_cycles(src)
            fr = frontier(src, cyc if cyc > 0 else 1.0)
            val = fr.get("headroom", 0.0)
        except Exception:
            val = 0.0
        self._frontier_cache[key] = val
        return val

    # ---- receipt：每次采纳新个体时落盘前后对比收据 ----
    def _emit_receipt(self, prev_src: str, new_src: str, desc: str) -> Optional[str]:
        """对 prev/new 两版生成 wallclock.receipt 并写入 workdir/receipts/。

        文件名：三位序号 + 净化后的 desc（只保留 [A-Za-z0-9_-]）。
        返回写入路径；任何异常都静默吞掉（receipt 是审计副产物，不能阻断搜索）。
        """
        try:
            self._receipt_no += 1
            safe = re.sub(r"[^A-Za-z0-9_-]+", "_", (desc or "adopt"))[:40].strip("_")
            fname = f"{self._receipt_no:03d}_{safe}.md"
            path = os.path.join(self.receipts_dir, fname)
            body = wallclock.receipt(prev_src, new_src, desc)
            with open(path, "w", encoding="utf-8") as f:
                f.write(body + "\n")
            if self.verbose:
                print(f"  [receipt] 落盘 {fname}")
            return path
        except Exception as e:
            if self.verbose:
                print(f"  [receipt] 生成失败({e}) -> 跳过")
            return None

    def run(self, base_src: str, input_path: str,
            generations: int = 12, lambda_: int = 8, max_mut: int = 3,
            eps_pct: float = 0.05) -> dict:
        """(1+λ) 进化搜索。返回 {'best_src','rounds','baseline_ir','final_ir'}。

        远程节流：每代只对 bytecmp 通过的子代中改写量最大的前 k_call 个跑 callgrind
        （远程一次 ~90s，全跑不现实）。其余仅正确性过、无 Ir 反馈的子代标记为待定，
        下一轮作为变异母本重试。
        """
        # 基线 Ir + hotspots
        base_ir, base_hot = self._ir(base_src, input_path, "hs_base")
        if self.verbose:
            print(f"[hs] baseline Ir={base_ir}")

        # --- (d) 等待链 + 前景报告（评估器增强，2026-09-25）：基线处诊断一次 ---
        try:
            from optimizer.graph.wait_chain import analyze_wait_chains, frontier
            rep = analyze_wait_chains(base_src)
            cyc0 = self._local_cycles(base_src) if not self.remote else 0.0
            fr = frontier(base_src, cyc0 if cyc0 > 0 else (base_ir * 0.34))
            if self.verbose:
                print(f"[hs-wait] 链型={rep.chain_kinds or ['independent']} "
                      f"vec_blocked={rep.vec_blocked} focus={rep.focus}")
                print(f"[hs-frontier] 下限≈{fr['lower']:.2f} cy/iter "
                      f"(lat={fr['lat_bound']}, tput={fr['tput_bound']:.2f}) "
                      f"前景 headroom≈{fr['headroom']:.1f}x")
            import optimizer.algorithmic as _algo
            sug = _algo.suggest(base_src, rep)
            if sug["auto"] and self.verbose:
                print(f"[hs-algo] AUTO 算法级命中: {[(a['rule'], a['n']) for a in sug['auto']]}")
            if sug["template"] and self.verbose:
                for t in sug["template"]:
                    print(f"[hs-algo] TEMPLATE 建议: {t['name']} — {t['action'][:90]}")
        except Exception as _we:
            if self.verbose:
                print(f"[hs-wait] 分析跳过: {_we}")

        # --- (e) 反向优化器打散种群（2026-09-25 用户指令）：
        #     deopt L2 弱化基线 → 作为第二母本 alt_src 加入搜索。
        #     逻辑：弱化态与原态处于不同的搜索盆地；恢复算子(dealias_identity 等)
        #     从弱化态出发的变异轨迹与原态不同 → 种群多样性 → 有几率找到
        #     单起点搜索到不了的更优解。若弱化体编译/闸门失败则静默跳过。
        alt_src = None
        if self.deopt_augment:
            try:
                from optimizer.deopt import deopt as _deopt
                dsrc, dnotes = _deopt(base_src, "L2")
                if dsrc != base_src:
                    d_ok = False
                    if self.remote:
                        d_ok = self._gate_remote(base_src, dsrc, input_path, "deopt_seed")
                    else:
                        d_exe = self._compile(dsrc, "hs_deopt_seed")
                        ref_exe = self._compile(base_src, "hs_deopt_ref")
                        d_ok = bool(d_exe and ref_exe and
                                    gate.gate(ref_exe, d_exe, input_path)["passed"])
                    if d_ok:
                        alt_src = dsrc
                        if self.verbose:
                            print(f"[hs-deopt] 打散种子已入种群: {dnotes}")
                    elif self.verbose:
                        print(f"[hs-deopt] 打散种子未过闸门，跳过: {dnotes}")
            except Exception as _de:
                if self.verbose:
                    print(f"[hs-deopt] 打散跳过: {_de}")
        cur_src = base_src
        cur_ir = base_ir
        cur_hot = base_hot
        best_src, best_ir = cur_src, cur_ir

        # (b) 预展开预处理：对基线源码跑一次 preexpand()，与原基线比
        #     （bytecmp 正确性闸门 + estimate_wall 分数），择优作为初始种群个体。
        #     descs 记入日志；采用时落一张 receipt。若 preexpand 失效/正确性不过/
        #     分数不优，保持原基线（绝不因预处理变差起点）。
        if self.preexpand_on:
            try:
                pre_src, pre_descs = preexpand(base_src)
                if self.verbose and pre_descs:
                    print(f"[hs-pre] preexpand descs: {pre_descs}")
                if pre_src != base_src:
                    adopt_pre = False
                    if self.remote:
                        ok = self._gate_remote(base_src, pre_src, input_path, "pre")
                    else:
                        pre_exe = self._compile(pre_src, "hs_pre")
                        ref_exe = self._compile(base_src, "hs_base_ref2")
                        ok = bool(pre_exe and ref_exe and gate.gate(ref_exe, pre_exe, input_path)["passed"]) \
                            if (pre_exe and ref_exe) else False
                    if ok:
                        base_cyc = self._local_cycles(base_src)
                        pre_cyc = self._local_cycles(pre_src)
                        # 分数判定：能估且 pre 不劣于 base 才采纳；
                        # 两端都估不出(=0)时仍采纳展开体（结构更利于后续变异）。
                        if base_cyc <= 0 and pre_cyc <= 0:
                            adopt_pre = True
                        elif pre_cyc > 0 and (base_cyc <= 0 or pre_cyc <= base_cyc):
                            adopt_pre = True
                        if self.verbose:
                            print(f"[hs-pre] bytecmp={'PASS' if ok else 'FAIL'} "
                                  f"base_cyc={base_cyc} pre_cyc={pre_cyc} "
                                  f"-> {'采纳预展开' if adopt_pre else '保留基线'}")
                        if adopt_pre:
                            self._emit_receipt(base_src, pre_src,
                                               "preexpand: " + "; ".join(pre_descs))
                            cur_src, cur_ir, cur_hot = pre_src, base_ir, base_hot
                            # 预展开采纳后，best 起点即预展开体（base_ir 仍记原基线）
                            best_src, best_ir = cur_src, cur_ir
                    elif self.verbose:
                        print(f"[hs-pre] 正确性闸门 FAIL -> 保留基线")
                elif self.verbose:
                    print(f"[hs-pre] 无改写（descs 空）-> 跳过")
            except Exception as e:
                if self.verbose:
                    print(f"[hs-pre] 异常({e}) -> 跳过预处理，保留基线")

        # --- (f) 算法级 AUTO 规则预处理（2026-09-25）：重复减法除法/恒等表/
        #     逐位计数等已证明等价的算法形态，搜索前先白拿。闸门兜底。
        if self.deopt_augment:  # 复用同一开关：算法级预处理与打散同属"结构预处理"
            try:
                import optimizer.algorithmic as _algo
                a_src, a_descs = _algo.apply_all(cur_src)
                if a_src != cur_src and a_descs:
                    a_ok = False
                    if self.remote:
                        a_ok = self._gate_remote(cur_src, a_src, input_path, "algo_pre")
                    else:
                        a_exe = self._compile(a_src, "hs_algo_pre")
                        ref_exe = self._compile(cur_src, "hs_algo_ref")
                        a_ok = bool(a_exe and ref_exe and
                                    gate.gate(ref_exe, a_exe, input_path)["passed"])
                    if a_ok:
                        cur_src = a_src
                        best_src = a_src
                        if self.verbose:
                            print(f"[hs-algo] 算法级预处理采纳: {a_descs}")
                    elif self.verbose:
                        print(f"[hs-algo] 算法级预处理未过闸门: {a_descs}")
            except Exception as _ae:
                if self.verbose:
                    print(f"[hs-algo] 预处理跳过: {_ae}")

        rounds = []
        no_improve_gen = 0

        for gen in range(generations):
            if self.verbose:
                print(f"\n=== gen {gen+1} ===")
            # 1) 生成 λ 子代，bytecmp 筛选（远程走 VM bytecmp；本地走 gate.gate）
            compiled = []  # (src, notes, ir_placeholder, hot)
            for li in range(lambda_):
                k = self.rng.randint(1, max_mut)
                # (e) 打散种群：每代让 1 个子代槽位从弱化母本 alt_src 出发变异
                #     （搜索盆地多样性）；其余槽位照常从 cur_src 出发。
                if alt_src is not None and li == lambda_ - 1:
                    cand_src, notes = self._mutate(alt_src, cur_hot, k)
                    notes = ["[alt:deopt-seed]"] + notes
                else:
                    cand_src, notes = self._mutate(cur_src, cur_hot, k)
                if cand_src == cur_src:
                    continue
                if self.remote:
                    passed = self._gate_remote(cur_src, cand_src, input_path,
                                                f"g{gen}_c{li}")
                    if not passed:
                        if self.verbose:
                            print(f"  [x] child {li}: VM bytecmp FAIL -> 淘汰 ({', '.join(notes)})")
                        continue
                else:
                    cand_exe = self._compile(cand_src, f"g{gen}_c{li}")
                    if not cand_exe:
                        if self.verbose:
                            print(f"  [x] child {li}: 编译失败 -> 淘汰 ({', '.join(notes)})")
                        continue
                    ref_exe = self._compile(best_src, f"g{gen}_ref")
                    if not ref_exe:
                        continue
                    gres = gate.gate(ref_exe, cand_exe, input_path)
                    if not gres["passed"]:
                        if self.verbose:
                            print(f"  [x] child {li}: bytecmp FAIL "
                                  f"({gres.get('failures',1)} diff) -> 淘汰")
                        continue
                compiled.append((cand_src, notes, 0, None))
                if self.verbose:
                    print(f"  [~] child {li}: bytecmp PASS ({', '.join(notes)})")

            if not compiled:
                no_improve_gen += 1
                rounds.append({"gen": gen + 1, "improved": False, "ir": cur_ir})
                if no_improve_gen >= 3:
                    if self.verbose:
                        print(f"  {no_improve_gen} 代无改进，收敛。")
                    break
                continue

            # 2) 本地代价模型快排序（秒级，全评估）：对每个 bytecmp 通过的子代估 **Zen3 cycles**
            #    （2026-08-23 度量铁律修正：目标从 Ir 切到 cycles，estimate_cycles 查 zen3_penalty.json）。
            #    只把本地 cycles 最低的 k_call 个送 VM callgrind 真值收口（远程一次 ~90s，Ir 作辅助）。
            #    这样每代可评估全部 λ 子代，callgrind 只验证本地认为有潜力的候选。
            est_rows = []
            for cand_src, notes, _, _ in compiled:
                cyc = self._local_cycles(cand_src)
                est_rows.append((cand_src, notes, cyc))
            # 基线本地计数（v2 throughput 每元素 cost，失败回退 v1）
            base_cyc = self._local_cycles(base_src)
            cur_cyc = self._local_cycles(cur_src)
            est_rows.sort(key=lambda r: (r[2], -self._frontier_of(r[0])))
            if self.verbose:
                print(f"  [local] base_cyc={base_cyc} cur_cyc={cur_cyc} "
                      f"best_local={est_rows[0][2]} (of {len(est_rows)})")
            # 送 callgrind 的候选（保证 high-risk 结构性候选必被真值评估）：
            #  high-risk 算子（loop_interchange/vec_scan/use_adc 等）的本地计数不可靠，
            #  但其 callgrind 真值能判定 Ir 是否真的下降，故每代强制送至少一个
            #  high-risk 候选上真值（除非已被本地下降候选占满且 high-risk 已覆盖）。
            def _has_high_risk(notes):
                return any("high" in n for n in notes)
            high_risk = [r for r in est_rows if _has_high_risk(r[1])]
            dropped = [r for r in est_rows if r[2] and r[2] <= cur_cyc
                       and not _has_high_risk(r[1])]
            # 优先 high-risk（按本地 cycles 升序），再补本地下降候选，凑满 k_call
            high_risk.sort(key=lambda r: (r[2], -self._frontier_of(r[0])))
            top = list(high_risk[:self.k_call])
            for r in dropped:
                if len(top) >= self.k_call:
                    break
                if r not in top:
                    top.append(r)
            if not top:
                top = est_rows[:self.k_call]
            scored = []
            # 收口真值：VM callgrind Ir 可用时优先用 Ir（不变）；
            # 本地无 valgrind（Ir=0）时用 estimate_wall cycles 作同方向代理真值
            # 继续排序/采纳，保证本地也能跑通若干代并产出 receipt。
            # ⚠️ 绝不跨单位比较：远程模式 cur_ir==0 说明基线 Ir 采集失败，重试一次；
            # 仍失败则本代退回 wall 口径对 wall 候选（ADD_HEX 实测：Ir 383420 被拿去
            # 和 wall 7112 比较导致全部候选误杀——单位混比）。
            cur_rank = cur_ir if cur_ir > 0 else None
            if cur_rank is None and self.remote:
                cur_ir_retry, cur_hot_retry = self._ir(cur_src, input_path,
                                                       f"g{gen}_cur_retry")
                if cur_ir_retry and cur_ir_retry > 0:
                    cur_ir, cur_hot = cur_ir_retry, cur_hot_retry
                    cur_rank = cur_ir
                else:
                    # 远程模式基线 Ir 拿不到 -> 本代放弃（绝不退 wall 混比）
                    no_improve_gen += 1
                    rounds.append({"gen": gen + 1, "improved": False, "ir": 0})
                    if self.verbose:
                        print(f"  [!] g{gen}: 远程基线 Ir 失败 -> 本代跳过（禁混比）")
                    continue
            if cur_rank is None:
                cur_rank = cur_cyc
            for idx, (cand_src, notes, cyc) in enumerate(top):
                tag = f"g{gen}_cyc{idx}"
                cand_ir, cand_hot = self._ir(cand_src, input_path, tag)
                # 远程模式：Ir 采集失败重试一次；仍失败则跳过该候选。
                # ⚠️ 绝不允许回退 wall（本地静态 cycles）与 VM Ir 混比——
                #   量级差 ~1000 倍，wall 必然假"改进"（MUL_HEX -99.75% 假阳性教训）。
                if self.remote and not (cand_ir and cand_ir > 0):
                    cand_ir, cand_hot = self._ir(cand_src, input_path, tag + "_retry")
                    if not (cand_ir and cand_ir > 0):
                        if self.verbose:
                            print(f"  [~] {tag}: 远程 Ir 采集失败两次 -> 跳过（禁 wall 混比）")
                        continue
                if cand_ir and cand_ir > 0:
                    rank, via = cand_ir, "ir"
                elif not self.remote and cyc and cyc > 0:
                    rank, via = cyc, "wall"  # 仅本地模式允许 wall 口径
                else:
                    if self.verbose:
                        print(f"  [~] {tag}: 无 Ir 也无 wall 信号 -> 跳过")
                    continue
                # Ir 测量噪声带（2026-09-25 实测发现）：同一程序两次 callgrind
                # 相差 ±14/128229（~0.01%，ASLR/栈初始化）。严格 < 会把噪声
                # 误判为改进（DIV_HEX "-1 Ir" 即在此噪声带内，不可信）。
                # 远程 Ir 口径要求改进幅度超过噪声带才算候选。
                noise = (cur_rank * self.ir_noise_pct / 100.0) if via == "ir" else 0.0
                if rank < cur_rank - noise:
                    scored.append((cand_src, rank, notes, cand_hot, via))
                    if self.verbose:
                        print(f"  [+] {tag}: {via} {rank:.3f} < cur {cur_rank:.3f} "
                              f"-> 候选 ({', '.join(notes)})")
                else:
                    if self.verbose:
                        print(f"  [-] {tag}: {via} {rank:.3f} >= cur {cur_rank:.3f} -> 淘汰")

            if not scored:
                no_improve_gen += 1
                rounds.append({"gen": gen + 1, "improved": False, "ir": cur_ir})
                if no_improve_gen >= 3:
                    if self.verbose:
                        print(f"  {no_improve_gen} 代无改进，收敛。")
                    break
                continue

            scored.sort(key=lambda c: c[1])
            best_child = scored[0]
            if best_child[1] < cur_rank:
                prev_src = best_src
                best_src, best_ir = best_child[0], best_child[1]
                # Ir 真值仅在走 Ir 路径时更新；wall 路径不污染 Ir 真值（置 0，下代重算）
                cur_ir = best_child[1] if best_child[4] == "ir" else 0
                cur_src, cur_hot = best_child[0], best_child[3]
                via = best_child[4]
                no_improve_gen = 0
                # (c) 每次采纳新个体 -> 落 receipt（前后版分解对比）
                self._emit_receipt(prev_src, best_src,
                                   " | ".join(best_child[2]) + f" [{via}]")
                if base_ir and base_ir > 0:
                    d_pct = (best_ir - base_ir) / base_ir * 100.0
                else:
                    d_pct = (best_ir - cur_rank) / cur_rank * 100.0 if cur_rank else 0.0
                rounds.append({"gen": gen + 1, "improved": True,
                               "ir": best_ir, "via": via,
                               "delta_pct": d_pct,
                               "mutations": best_child[2]})
            else:
                no_improve_gen += 1
                rounds.append({"gen": gen + 1, "improved": False, "ir": cur_ir})
                cmp_base = abs((best_child[1] - base_ir) / base_ir * 100.0) if base_ir else 0.0
                if no_improve_gen >= 3 or cmp_base < eps_pct:
                    if self.verbose:
                        print(f"  改进 <{eps_pct}%，收敛。")
                    break

        final_ir, _ = self._ir(best_src, input_path, "hs_final")
        return {
            "best_src": best_src,
            "rounds": rounds,
            "baseline_ir": base_ir,
            "final_ir": final_ir if final_ir else best_ir,
            # BUG 修复：产物强制标注为谁优化，避免切换目标设备时误用
            "target_arch": self.target_arch,
            "target_label": self.target_label,
            "metric_note": "Ir=callgrind辅助对齐验证; cycles=静态模型(未实测7B13真机); syscall惩罚已计入v2",
        }
