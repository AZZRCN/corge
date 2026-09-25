"""诊断 HEX/DEC 基线的 callgrind hotspots（按 self_ir 排序），落盘到 hot_diag.log。
用法: python hot_diag.py
"""
import os, sys, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from optimizer.heuristic_search import HeuristicSearcher

CASES = [
    ("DEC", "D:/precious_speed/dec_best/add_opt.cpp", "D:/avx2_opt/vm_dec_big.in"),
    ("HEX", "D:/precious_speed/393027_opt.cpp", "D:/avx2_opt/vm_hex_big.in"),
]

LOG = "D:/avx2_opt/hot_diag.log"

def log(*a):
    s = " ".join(str(x) for x in a)
    with open(LOG, "a") as f:
        f.write(s + "\n")
        f.flush()

def main():
    open(LOG, "w").close()
    for name, src_path, inp in CASES:
        log(f"===== {name} =====")
        src = open(src_path).read()
        hs = HeuristicSearcher(target_arch="znver3", remote=True, verbose=False,
                               seed=1, k_call=1)
        try:
            ir, ctx = hs._ir(src, inp, f"hot_{name}")
            log(f"total_ir={ir}")
            rank = (ctx or {}).get("hot_fn_rank") or []
            for fn, f_ir in rank[:15]:
                log(f"  {fn:24s} {f_ir}")
        except Exception as e:
            log(f"  EXC: {e}")
            traceback.print_exc()
    log("DONE")

if __name__ == "__main__":
    main()
