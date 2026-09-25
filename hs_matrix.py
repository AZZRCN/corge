"""验证代价模型接入后的搜索管线（通用矩阵基准，不特调任何题）。
确认：本地快排序生效 + 远程 callgrind 收口 + 不崩溃。
"""
import os, sys, traceback
sys.path.insert(0, "D:/avx2_opt")
from optimizer.heuristic_search import HeuristicSearcher

LOG = "D:/avx2_opt/hs_matrix.log"
def log(*a):
    with open(LOG, "a") as f:
        f.write(" ".join(str(x) for x in a) + "\n"); f.flush()

def main():
    open(LOG, "w").close()
    src = open("D:/avx2_opt/bench_formA_pure.cpp").read()
    hs = HeuristicSearcher(target_arch="znver3", remote=True, verbose=True,
                           seed=7, k_call=2)
    try:
        res = hs.run(src, "D:/avx2_opt/bench_in.txt",
                     generations=5, lambda_=10, max_mut=3)
        log(f"baseline_ir={res['baseline_ir']} final_ir={res['final_ir']}")
        log(f"rounds={len(res['rounds'])}")
        for r in res["rounds"]:
            log(f"  gen{r['gen']} improved={r['improved']} ir={r.get('ir')}")
    except Exception:
        log("EXC"); traceback.print_exc()
    log("DONE")

if __name__ == "__main__":
    main()
