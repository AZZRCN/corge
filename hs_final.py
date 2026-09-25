import sys; sys.path.insert(0, 'D:/avx2_opt')
from optimizer.heuristic_search import HeuristicSearcher

src = open('D:/precious_speed/dec_best/add_opt.cpp').read()
INPUT = 'D:/avx2_opt/vm_dec_big.in'
hs = HeuristicSearcher(target_arch='znver3', remote=True, verbose=False, seed=7, k_call=1)
base_ir, base_hot = hs._ir(src, INPUT, "hs_base")
rank = (base_hot or {}).get("hot_fn_rank")
print("baseline_ir=", base_ir)
print("hot_fn_rank=", rank)
# 跑 3 代确认无下降
res = hs.run(src, INPUT, generations=3, lambda_=6, max_mut=3)
print("final_ir=", res["final_ir"], "baseline_ir=", res["baseline_ir"])
print("rounds=", [(r.get("gen"), r.get("improved"), r.get("ir")) for r in res["rounds"]])
