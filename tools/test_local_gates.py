# -*- coding: utf-8 -*-
"""本地零成本闸门验证：pp 守恒 + 本地 syntax-only（不需要 VM）。

背景：串联 mutator 偶发撕裂条件编译（unterminated #ifdef），以前只能靠
VM 编译失败兜底（浪费 VM 时间）。现在 _gate_remote 前置两级本地闸门。
本脚本离线验证两级闸门的判死/放行行为，不联网、不跑基准。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optimizer.heuristic_search import HeuristicSearcher  # noqa: E402
from optimizer.regress.kernels import get_kernels  # noqa: E402


def main() -> int:
    hs = HeuristicSearcher.__new__(HeuristicSearcher)  # 不跑 __init__（避免 SSH/目录副作用）
    hs.target_arch = "znver3"
    hs.workdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "gate_test")
    os.makedirs(hs.workdir, exist_ok=True)
    hs.verbose = True

    src = get_kernels()[0].program_src  # sum_u64_scalar 完整程序（含 #ifdef _WIN32）
    fails = []

    # 1) pp 守恒：合法源（含 #ifdef _WIN32/#endif）必须放行
    if not hs._pp_gate(src):
        fails.append("pp_gate 拒绝了合法源码（误杀）")

    # 2) pp 守恒：删掉 #endif 必须判死
    lines = src.splitlines(keepends=True)
    no_endif = "".join(l for l in lines if not l.lstrip().startswith("#endif"))
    if hs._pp_gate(no_endif) == hs._pp_gate(src):
        fails.append("pp_gate 没有区分缺 #endif 的源码")

    # 3) pp 守恒：多余 #endif 必须判死
    extra = src + "\n#endif\n"
    if hs._pp_gate(extra):
        fails.append("pp_gate 放行了多余 #endif")

    # 4) 本地语法闸门：合法源必须放行（本机无 g++ 时跳过该项）
    ok = hs._local_syntax_ok(src, "t_ok")
    has_gpp = os.system("where g++ >nul 2>nul") == 0
    if has_gpp and not ok:
        fails.append("local_syntax_ok 拒绝了合法源码（误杀）")

    # 5) 本地语法闸门：属性注入撕碎 # 行的经典坏点必须判死
    bad = src.replace("#include <cstdint>",
                      "[[gnu::always_inline]] #include <cstdint>", 1)
    if has_gpp and hs._local_syntax_ok(bad, "t_bad"):
        fails.append("local_syntax_ok 放行了撕裂的 #include")

    # 6) 本地语法闸门：纯语法错误必须判死
    broken = src.replace("int main", "int main(", 1) if "int main" in src else src + "}}"
    if has_gpp and hs._local_syntax_ok(broken, "t_broken"):
        fails.append("local_syntax_ok 放行了语法错误源码")

    if fails:
        print("FAIL:")
        for f in fails:
            print(" -", f)
        return 1
    print("PASS: pp_gate 3/3 + local_syntax_ok 判死/放行行为符合预期")
    return 0


if __name__ == "__main__":
    sys.exit(main())
