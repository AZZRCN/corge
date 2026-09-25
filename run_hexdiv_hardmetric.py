# -*- coding: utf-8 -*-
"""HEX div 靶子硬指标验证：VM callgrind Ir 真值收口 + v2 cycles 参考。
靶子 = target_hex_div.cpp (precious hex_best/div.cpp #393027 副本，原文件未动)。
硬指标 = Ir <= 93% (降 7%)，VM 真值覆盖全部热点（含 FFT/libc）。
"""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import profiler.cost_local as cost_local
import profiler.callgrind as callgrind
from optimizer.heuristic_search import HeuristicSearcher

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = "znver3"
BIG_IN = os.path.join(HERE, "vm_hex_big.in")      # 热点输入（大数除法路径）
CROSS_IN = os.path.join(HERE, "dec_cross.in")     # 复用为小 bytecmp 闸门（格式不同，HEX 用 hex 输入）
# HEX div 的 bytecmp 用 hex 格式输入；复用 work_hexadd_test.in 作小闸门
BYTECMP_IN = os.path.join(HERE, "work_hexadd_test.in")
KEY = "C:/Users/Administrator/.ssh/id_ed25519"


def v2(src, tag):
    try:
        c = cost_local.estimate_cycles_v2(src, TARGET, with_cache=True)
        if c and c > 0:
            return c
    except Exception as e:
        print(f"  [v2] {tag} 失败: {e}")
    return None


def main():
    base_src = open(os.path.join(HERE, "target_hex_div.cpp")).read()
    base_v2 = v2(base_src, "baseline")
    print(f"[baseline] v2 cycles(参考) = {base_v2}")

    s = HeuristicSearcher(target_arch=TARGET, remote=True, verbose=True, k_call=2)
    t0 = time.time()
    res = s.run(base_src, BIG_IN, generations=12, lambda_=6, max_mut=3)
    dt = time.time() - t0

    best_src = res.get("best_src", base_src)
    best_v2 = v2(best_src, "final")
    final_ir = res.get("final_ir")
    base_ir = res.get("baseline_ir")

    print(f"\n===== 完成 (耗时 {dt:.1f}s) =====")
    print(f"  target        = {res.get('target_label')}")
    print(f"  baseline v2   = {base_v2}")
    print(f"  final v2      = {best_v2}")
    if base_v2 and best_v2:
        ratio = best_v2 / base_v2 * 100.0
        print(f"  v2 ratio      = {ratio:.2f}%  (降 {100.0-ratio:.2f}%)")
    print(f"  baseline Ir   = {base_ir}")
    print(f"  final Ir      = {final_ir}")
    if base_ir and final_ir:
        ir_ratio = final_ir / base_ir * 100.0
        print(f"  Ir ratio      = {ir_ratio:.2f}%  (降 {100.0-ir_ratio:.2f}%)")
        print(f"  硬指标(Ir<=93%) = {'达标 ✅' if ir_ratio <= 93.0 else '未达标 ❌'}")

    out_src = os.path.join(HERE, "vm_ir", "_hs_hexdiv.out.cpp")
    with open(out_src, "w") as f:
        f.write(best_src)
    report = {
        "target_arch": res.get("target_arch"),
        "target_label": res.get("target_label"),
        "metric_note": res.get("metric_note"),
        "baseline_v2": base_v2, "final_v2": best_v2,
        "baseline_ir": base_ir, "final_ir": final_ir,
        "ir_ratio_pct": (final_ir/base_ir*100.0) if (base_ir and final_ir) else None,
        "target_met": (final_ir/base_ir*100.0 <= 93.0) if (base_ir and final_ir) else False,
        "rounds": res.get("rounds"),
        "best_src_path": out_src,
    }
    with open(os.path.join(HERE, "vm_ir", "_hs_hexdiv_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  产物 -> {out_src}")
    print(f"  报告 -> vm_ir/_hs_hexdiv_report.json")


if __name__ == "__main__":
    main()
