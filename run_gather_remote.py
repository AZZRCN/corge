"""gather 核远程 VM 搜索驱动——新算子（prefetch_dist）+ 前景排序 + 算法预处理
首次在 VM Ir 真值下端到端收口。输出直接落日志文件（grep 管道缓冲教训）。"""
import sys
import os

ROOT = r"D:/avx2_opt"
sys.path.insert(0, ROOT)

from optimizer.heuristic_search import HeuristicSearcher  # noqa: E402

SRC = os.path.join(ROOT, "outputs", "deopt", "_gather_remote.cpp")
INP = os.path.join(ROOT, "outputs", "deopt", "in_gather_stride.bin")


def main():
    src = open(SRC, encoding="utf-8").read()
    hs = HeuristicSearcher(remote=True, host="192.168.1.55", user="azzr",
                           verbose=True, seed=20260925,
                           preexpand_on=False, wait_focus=True,
                           deopt_augment=True)
    r = hs.run(src, INP, generations=4, lambda_=6)
    best = r["best_src"]
    out = os.path.join(ROOT, "BEST_opt", "gather_stride_opt.cpp")
    with open(out, "w", encoding="utf-8") as f:
        f.write(best)
    print(f"[done] baseline_ir={r.get('baseline_ir')} final_ir={r.get('final_ir')}")
    print(f"[done] best!=orig: {best != src} -> {out}")


if __name__ == "__main__":
    main()
