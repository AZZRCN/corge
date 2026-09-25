"""验证本地代价模型(objdump 指令计数) 与 VM callgrind Ir 的排序相关性。
用通用矩阵乘基准的 3 个独立变体（朴素/交换/分块），不特调任何题。
输出：本地计数排序 + 远程 Ir 排序，对比一致性。
"""
import os, sys, traceback
sys.path.insert(0, "D:/avx2_opt")
from profiler.cost_local import estimate
from optimizer.heuristic_search import HeuristicSearcher

FILES = {
    "naive":   "D:/avx2_opt/bench_naive.cpp",
    "swapped": "D:/avx2_opt/bench_swapped.cpp",
    "tiled":   "D:/avx2_opt/bench_tiled.cpp",
}

def main():
    rows = []
    for kind, path in FILES.items():
        src = open(path).read()
        loc = estimate(src, "znver3")
        rows.append((kind, loc, src))
        print(f"[local] {kind:8s} insn={loc}")
    # 排序（本地）
    rows.sort(key=lambda r: r[1])
    print("本地排序(升序):", " < ".join(f"{k}({n})" for k, n, _ in rows))
    # 远程 callgrind Ir
    hs = HeuristicSearcher(target_arch="znver3", remote=True, verbose=False, seed=1, k_call=1)
    ir_rows = []
    for kind, loc, src in rows:
        try:
            ir, _ = hs._ir(src, "D:/avx2_opt/bench_in.txt", f"vc_{kind}")
        except Exception as e:
            ir = -1
            traceback.print_exc()
        ir_rows.append((kind, ir))
        print(f"[remote] {kind:8s} Ir={ir}")
    ir_rows.sort(key=lambda r: r[1])
    print("远程排序(升序):", " < ".join(f"{k}({n})" for k, n in ir_rows))
    print("DONE")

if __name__ == "__main__":
    open("D:/avx2_opt/bench_in.txt", "w").close()
    main()
