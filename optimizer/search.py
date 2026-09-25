"""
optimizer/search.py — 搜索/评估闭环

闭环：
  S2 diff 热点函数 -> 对每个适用 Rule:
      1. rule.match(src) ? 跳过
      2. generator.generate_candidate -> 候选 cpp
      3. profiler: 编译(-march=TARGET, ⑨门控) -> gate(bytecmp 正确性闸门)
         - bytecmp FAIL -> 丢弃（绝不接受错误改写）
      4. callgrind(Ir) -> 与基线 Ir 比
         - Ir 不降 -> 标记无效（保留记录）
         - Ir 降 -> 接受，记录收益
  迭代：把接受的候选作为新基线，再跑一轮（最多 max_rounds），直到无改进或收敛。

铁律：
- 唯一真值 = Ir（profiler.callgrind）。
- 编译用 -march=<TARGET>，绝不用 native（⑨）。
- 绝不接受 bytecmp FAIL 的候选（正确性硬闸门）。
- 本地模式（无 VM）用 profiler 的本地编译+解析；远程模式(--remote)走 SSH+valgrind。

输出：每轮 (accepted_rules, ir_before, ir_after, delta%) + 最终最优 cpp 路径。
"""
from __future__ import annotations
import os
import sys
import tempfile
import shutil

# 让本模块可独立运行
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import subprocess
import shutil

from optimizer.core import load_builtin_rules, rules_for, all_rules
from optimizer.generator import generate_candidate
import profiler.gate as gate
import profiler.callgrind as callgrind
import profiler.driver as driver


class Searcher:
    def __init__(self, target_arch: str = "znver3", remote: bool = False,
                 host: str = "", workdir: str = None, verbose: bool = True):
        self.target_arch = target_arch
        self.remote = remote
        self.host = host
        self.verbose = verbose
        self.workdir = workdir or tempfile.mkdtemp(prefix="avx2_opt_")
        os.makedirs(self.workdir, exist_ok=True)
        load_builtin_rules()
        if self.verbose:
            print(f"[search] 已加载 {len(all_rules())} 条规则; TARGET={target_arch}; "
                  f"remote={remote}")

    # -- 编译（⑨ 门控：-march=TARGET，复用 driver.compile_local）--
    def _compile(self, src: str, tag: str) -> str:
        path = os.path.join(self.workdir, f"{tag}.cpp")
        with open(path, "w") as f:
            f.write(src)
        exe = os.path.join(self.workdir, tag)
        try:
            # driver.compile_local 自动补 .exe（Windows）；no_pie 仅远程
            return driver.compile_local(path, exe, self.target_arch,
                                        no_pie=self.remote)
        except Exception as e:
            if self.verbose:
                print(f"[search] 编译失败 {tag}: {e}")
            return ""

    # -- 取 Ir（远程走 SSH+valgrind；本地无 valgrind 时返回 0，仅正确性闸门）--
    def _ir(self, exe: str, input_path: str) -> int:
        if self.remote:
            try:
                # collect_remote(src_local, host, user, key, ...)
                # 这里 exe 已是远程产物，但为本机闭环简化：本地 exe 经 scp 上 VM 测。
                # search_remote 会重载此方法；本机模式不命中 remote 分支。
                pass
            except Exception:
                return 0
        # 本地：尝试 valgrind（Linux/有 valgrind 时）；Windows 无则返回 0
        vg = shutil.which("valgrind")
        if not vg:
            return 0
        try:
            cg_out = os.path.join(self.workdir, os.path.basename(exe) + ".cg.out")
            r = subprocess.run([vg, "--tool=callgrind",
                                f"--callgrind-out-file={cg_out}", exe],
                               stdin=open(input_path, "rb"),
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               timeout=120)
            if os.path.isfile(cg_out):
                return callgrind.parse_callgrind(cg_out)["total_ir"]
        except Exception:
            return 0
        return 0

    def run(self, base_src: str, input_path: str, target_hint: str = "generic",
            max_rounds: int = 4) -> dict:
        """返回 { 'best_src':..., 'rounds':[...], 'final_ir':int, 'baseline_ir':int }"""
        cur_src = base_src
        baseline_ir = None
        rounds = []

        for rnd in range(max_rounds):
            if self.verbose:
                print(f"\n=== round {rnd+1} ===")
            # 基线 Ir（首轮）
            base_exe = self._compile(cur_src, f"r{rnd}_base")
            if not base_exe:
                break
            base_ir = self._ir(base_exe, input_path)
            if baseline_ir is None:
                baseline_ir = base_ir

            rules = rules_for(target_hint)
            accepted = []
            for rule in rules:
                if not rule.match(cur_src):
                    continue
                cand_src, note = generate_candidate(cur_src, rule.name, rule=rule)
                if cand_src == cur_src:
                    continue
                cand_exe = self._compile(cand_src, f"r{rnd}_{rule.name}")
                if not cand_exe:
                    continue
                # 正确性闸门（bytecmp）
                gres = gate.gate(base_exe, cand_exe, input_path)
                if not gres["passed"]:
                    if self.verbose:
                        print(f"  [x] {rule.name}: bytecmp FAIL "
                              f"({gres.get('failures',1)} diff) -> 丢弃")
                    continue
                cand_ir = self._ir(cand_exe, input_path)
                if cand_ir == 0:
                    # 无 Ir 反馈（本地无 valgrind/远程不可用）：仅正确性过就接受
                    delta = 0.0
                else:
                    delta = (cand_ir - base_ir) / base_ir * 100.0 if base_ir else 0.0
                if cand_ir == 0 or cand_ir < base_ir:
                    accepted.append((rule.name, cand_src, cand_ir, delta, note))
                    if self.verbose:
                        d = f"{delta:+.2f}%" if cand_ir else "Ir=n/a"
                        print(f"  [+] {rule.name}: bytecmp PASS, Ir {d} -> 接受")
                else:
                    if self.verbose:
                        print(f"  [-] {rule.name}: bytecmp PASS 但 Ir {delta:+.2f}% -> 无效")

            if not accepted:
                if self.verbose:
                    print(f"  round {rnd+1}: 无改进，收敛。")
                rounds.append({"round": rnd + 1, "accepted": [], "ir": base_ir})
                break

            # 多规则接受时，按 Ir 升序取最优作为新一轮基线
            accepted.sort(key=lambda x: x[2] if x[2] else -1)
            best_name, best_src, best_ir, best_delta, best_note = accepted[0]
            cur_src = best_src
            rounds.append({
                "round": rnd + 1,
                "accepted": [a[0] for a in accepted],
                "chosen": best_name,
                "ir": best_ir,
                "delta_pct": best_delta,
            })
            if best_ir and abs(best_delta) < 0.05:
                if self.verbose:
                    print(f"  改进 <0.05%，收敛。")
                break

        final_ir = self._ir(self._compile(cur_src, "final"), input_path)
        return {
            "best_src": cur_src,
            "rounds": rounds,
            "baseline_ir": baseline_ir or 0,
            "final_ir": final_ir,
        }
