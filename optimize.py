#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
optimize.py — avx2_opt 顶层入口（优化器主体调度）

把三大模块串成闭环：
  gcc_m (S2 diff 热点)  ->  optimizer.search (规则匹配+生成候选+评估)
  ->  profiler (编译 -march=TARGET + bytecmp 闸门 + callgrind Ir)

用法：
  python optimize.py --src SRC.cpp --input CASES.in \
        --target-hint hex_add --target-arch znver3 \
        [--remote --host 192.168.1.66] \
        [--out best.cpp] [--report report.json]

铁律：
- 唯一真值 = callgrind Ir（profiler 提供）。
- 编译用 -march=<TARGET_ARCH>，绝不用 native（⑨）。
- 绝不接受 bytecmp FAIL 的候选（正确性硬闸门）。
- 绝不生成 #pragma GCC optimize；仅允许 #pragma GCC target（generator 注入）。

设计说明：
- 本地模式（Windows 无 valgrind）：闭环可跑，但 Ir 取不到（返回 0），
  此时只做正确性闸门 + 候选生成验证；真 Ir 需 --remote（VM 可用时）。
- --remote 模式：search 重载 _ir 走 callgrind.collect_remote。
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from optimizer.search import Searcher
from optimizer.core import load_builtin_rules
from optimizer.heuristic_search import HeuristicSearcher


def main(argv=None):
    ap = argparse.ArgumentParser(description="avx2_opt 优化器主体")
    ap.add_argument("--src", required=True, help="待优化源码 .cpp")
    ap.add_argument("--input", required=True, help="测试用例输入文件")
    ap.add_argument("--target-hint", default="generic",
                    help="规则粗筛 hint: hex_add / dec_add / generic")
    ap.add_argument("--target-arch", default="znver3",
                    help="编译目标 ISA (⑨门控)，默认 znver3 = EPYC 7B13 Zen3")
    ap.add_argument("--mode", choices=["rules", "heuristic"], default="rules",
                    help="rules=写死规则推导(兜底)；heuristic=变异算子+Ir反馈进化搜索(主用)")
    ap.add_argument("--remote", action="store_true",
                    help="Ir 走 SSH+valgrind (VM .66 callgrind 真值)")
    ap.add_argument("--host", default="192.168.1.66")
    ap.add_argument("--out", default=None, help="最优候选输出路径")
    ap.add_argument("--report", default=None, help="JSON 报告路径")
    ap.add_argument("--max-rounds", type=int, default=4,
                    help="rules 模式轮数")
    ap.add_argument("--generations", type=int, default=12,
                    help="heuristic 模式进化代数")
    ap.add_argument("--lambda", type=int, default=8, dest="lambda_",
                    help="heuristic 每代子代数")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    if not os.path.isfile(a.src):
        print(f"[err] 源码不存在: {a.src}")
        return 2
    if not os.path.isfile(a.input):
        print(f"[err] 输入不存在: {a.input}")
        return 2

    with open(a.src, "r", encoding="utf-8", errors="replace") as f:
        src = f.read()

    load_builtin_rules()

    if a.mode == "heuristic":
        searcher = HeuristicSearcher(target_arch=a.target_arch, remote=a.remote,
                                     host=a.host, verbose=not a.quiet)
        res = searcher.run(src, a.input, generations=a.generations,
                           lambda_=a.lambda_, max_mut=3)
    else:
        if a.remote:
            searcher = RemoteSearcher(target_arch=a.target_arch, remote=True,
                                      host=a.host, verbose=not a.quiet)
        else:
            searcher = Searcher(target_arch=a.target_arch, remote=False,
                                verbose=not a.quiet)
        res = searcher.run(src, a.input, target_hint=a.target_hint,
                           max_rounds=a.max_rounds)

    # 输出
    out_path = a.out or (os.path.splitext(a.src)[0] + "_opt.cpp")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(res["best_src"])

    report = {
        "mode": a.mode,
        "target_arch": a.target_arch,
        "target_hint": a.target_hint,
        "remote": a.remote,
        "baseline_ir": res["baseline_ir"],
        "final_ir": res["final_ir"],
        "rounds": res["rounds"],
        "best_out": out_path,
    }
    if a.report:
        json.dump(report, open(a.report, "w"), indent=2, ensure_ascii=False)

    print("\n================ 优化器报告 ================")
    print(f"MODE       : {a.mode}")
    print(f"TARGET arch: {a.target_arch}  (hint={a.target_hint}, remote={a.remote})")
    print(f"baseline Ir: {res['baseline_ir']}")
    print(f"final    Ir: {res['final_ir']}")
    if res["baseline_ir"] and res["final_ir"]:
        d = 100.0 * (res["final_ir"] - res["baseline_ir"]) / res["baseline_ir"]
        print(f"delta      : {d:+.2f}%")
    else:
        print("delta      : Ir 未采集（本地无 valgrind / 远程不可用）；仅验证正确性闭环")
    for r in res["rounds"]:
        if r.get("improved"):
            print(f"  gen {r['gen']}: 改进 -> Ir {r.get('ir')} "
                  f"({r.get('delta_pct'):+.2f}%) mutations={r.get('mutations')}")
        else:
            print(f"  gen {r['gen']}: 无改进/收敛 (ir={r.get('ir')})")
    print(f"最优候选已写: {out_path}")
    return 0


class RemoteSearcher(Searcher):
    """远程模式：_ir 走 SSH+valgrind 采集（复用 profiler.callgrind.collect_remote）。"""
    def _ir(self, exe: str, input_path: str) -> int:
        try:
            from profiler import callgrind as cg
            src = exe
            for suf in (".exe", ""):
                cand = src[:-4] + ".cpp" if src.endswith(suf) else src + ".cpp"
                if os.path.isfile(cand):
                    src = cand
                    break
            rp = cg.collect_remote(src, self.host, "azzr",
                                   os.path.expanduser("~/.ssh/id_ed25519"),
                                   target_arch=self.target_arch,
                                   stdin_file=input_path)
            return rp.get("total_ir", 0)
        except Exception as e:
            if self.verbose:
                print(f"  [warn] remote Ir 采集失败: {e} -> 仅正确性")
            return 0


if __name__ == "__main__":
    sys.exit(main())
