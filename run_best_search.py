# -*- coding: utf-8 -*-
"""BEST_20260913 六题 × 优化器搜索驱动。

对每题：读源码 → HeuristicSearcher.run()（本地闸门 + 静态适应度）→
最优产物写 BEST_opt/<名>.cpp，日志写 BEST_opt/<名>.log。
通用性：本脚本只做编排，不含任何题目特调逻辑。
"""
import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.abspath(__file__))
BEST = r"D:/precious_speed/BEST_20260913"
CASES = r"D:/precious_speed/tools"
OUT = os.path.join(ROOT, "BEST_opt")
os.makedirs(OUT, exist_ok=True)

# (源文件, 闸门输入, 追加重验输入列表)
TASKS = [
    ("ADD HEX.CPP",  f"{CASES}/cases_hex/bzbound_0.in", [f"{CASES}/cases_hex/max_1.in"]),
    ("MUL HEX.CPP",  f"{CASES}/cases_hex/bzbound_0.in", [f"{CASES}/cases_hex/max_1.in"]),
    ("DIV HEX.CPP",  f"{CASES}/cases_hex/bzbound_0.in", [f"{CASES}/cases_hex/max_1.in"]),
    ("ADD.CPP",      f"{CASES}/cases_dec/bzbound_0.in", [f"{CASES}/cases_dec/max_1.in"]),
    ("MUL.CPP",      f"{CASES}/cases_dec/bzbound_0.in", [f"{CASES}/cases_dec/max_1.in"]),
    ("DIV.CPP",      f"{CASES}/cases_dec/bzbound_0.in", [f"{CASES}/cases_dec/max_1.in"]),
]


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    gens = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    lam = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    remote = len(sys.argv) > 4 and sys.argv[4] == "remote"

    sys.path.insert(0, ROOT)
    from optimizer.heuristic_search import HeuristicSearcher

    for fname, gate_in, recheck in TASKS:
        tag = fname.replace(".CPP", "").replace(" ", "_")
        if only:
            norm = fname.lower().replace(" ", "_").replace(".cpp", "")
            # "exact:" 前缀 = 精确题名匹配（防 MUL 误中 MUL_HEX）；否则子串匹配
            if only.lower().startswith("exact:"):
                if only[6:].lower() != norm:
                    continue
            elif only.lower() not in norm:
                continue
        log_path = os.path.join(OUT, tag + ".log")
        src_path = os.path.join(BEST, fname)
        t0 = time.time()
        with open(log_path, "w", encoding="utf-8") as log:
            def P(*a):
                msg = " ".join(str(x) for x in a)
                log.write(msg + "\n")
                log.flush()
                print(f"[{tag}]", msg, flush=True)
            try:
                with open(src_path, encoding="utf-8", errors="replace") as f:
                    src = f.read()
                P(f"源码 {len(src)} 字节, 闸门输入 {gate_in}")
                hs = HeuristicSearcher(target_arch="znver3", remote=remote,
                                       host="192.168.1.55",
                                       verbose=True, seed=20260913,
                                       preexpand_on=False)
                res = hs.run(src, gate_in, generations=gens, lambda_=lam)
                best = res.get("best_src") or src
                # 追加重验：最优产物必须在更大输入上也正确
                ok2 = True
                if best != src:
                    if remote:
                        # 远程模式：本机编不过 POSIX/大页源码，重验走 VM bytecmp
                        for rp in recheck:
                            g = hs._gate_remote(src, best, rp, f"{tag}_rc")
                            P(f"重验(VM) {os.path.basename(rp)}: {'PASS' if g else 'FAIL'}")
                            ok2 = ok2 and g
                    else:
                        from profiler import gate
                        ref_exe = hs._compile(src, f"{tag}_recheck_ref")
                        cand_exe = hs._compile(best, f"{tag}_recheck_cand")
                        for rp in recheck:
                            if ref_exe and cand_exe:
                                g = gate.gate(ref_exe, cand_exe, rp)
                                P(f"重验 {os.path.basename(rp)}: {'PASS' if g['passed'] else 'FAIL'}")
                                ok2 = ok2 and g["passed"]
                            else:
                                P("重验编译失败")
                                ok2 = False
                out_path = os.path.join(OUT, fname)
                if ok2 and best != src:
                    with open(out_path, "w", encoding="utf-8") as f:
                        f.write(best)
                    P(f"产出 {out_path}（与基线不同）")
                else:
                    P(f"{'重验未过, 不落盘' if not ok2 else '无优于基线的变体'}")
                P(f"完成: rounds={res.get('rounds')} base_ir={res.get('baseline_ir')} "
                  f"final_ir={res.get('final_ir')} 用时 {time.time()-t0:.0f}s")
            except Exception:
                P("异常:\n" + traceback.format_exc())


if __name__ == "__main__":
    main()
