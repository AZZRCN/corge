# -*- coding: utf-8 -*-
"""run_deopt_check.py — avx2_opt 恢复率验收管线（反向优化器 → 正向搜索闭环）

对 avx2_opt 自带的 6 个通用核：
  1. orig = 原版程序，VM callgrind Ir 真值
  2. low  = deopt 弱化版（L1/L2），本地 bytecmp 闸门验证语义等价，VM Ir 真值
  3. opt  = heuristic_search 从 low 恢复后的最优版，VM Ir 真值
  4. 恢复率 = (Ir_low - Ir_opt) / (Ir_low - Ir_orig)

验收标准：opt 显著快于 low（Ir 明显下降），且越接近 orig 越好。
报告：D:/avx2_opt/outputs/deopt_report.md
"""
import os
import sys
import time
import tempfile
import traceback

ROOT = r"D:/avx2_opt"
sys.path.insert(0, ROOT)

OUTDIR = os.path.join(ROOT, "outputs", "deopt")
os.makedirs(OUTDIR, exist_ok=True)
REPORT = os.path.join(ROOT, "outputs", "deopt_report.md")

LEVELS = ["L1", "L2"]
GENS, LAM = 4, 6


def log(msg):
    print(msg, flush=True)


def vm_ir(src, input_path, tag):
    from optimizer.heuristic_search import HeuristicSearcher
    hs = HeuristicSearcher(remote=True, host="192.168.1.55", user="azzr",
                           verbose=False, preexpand_on=False)
    ir, _ = hs._ir(src, input_path, tag)
    return ir, hs


def main():
    from optimizer.regress import kernels
    from optimizer.deopt import deopt
    from optimizer.heuristic_search import HeuristicSearcher
    from profiler import gate as gate_mod

    results = []
    for k in kernels.get_kernels():
        input_bytes = k.make_input(20260925)
        in_path = os.path.join(OUTDIR, f"in_{k.name}.bin")
        with open(in_path, "wb") as f:
            f.write(input_bytes)

        # ---- orig 本地基线编译（供 bytecmp）----
        orig_path = os.path.join(OUTDIR, f"{k.name}_orig.cpp")
        with open(orig_path, "w", encoding="utf-8") as f:
            f.write(k.program_src)
        orig_exe = os.path.join(OUTDIR, f"{k.name}_orig.exe")
        r = os.system(f'g++ -O3 -std=c++20 -march=znver3 -o "{orig_exe}" "{orig_path}"')
        if r != 0:
            log(f"[{k.name}] 原版本地编译失败，跳过")
            continue

        for level in LEVELS:
            t0 = time.time()
            tag = f"{k.name}_{level}"
            try:
                low_src, notes = deopt(k.program_src, level)
                if low_src == k.program_src:
                    log(f"[{tag}] deopt 未生效（无削弱），跳过")
                    results.append((k.name, level, None, None, None, "deopt 无效"))
                    continue
                # ---- 语义等价闸门：弱化版 vs 原版，同输入 bytecmp ----
                low_path = os.path.join(OUTDIR, f"{k.name}_{level}_low.cpp")
                with open(low_path, "w", encoding="utf-8") as f:
                    f.write(low_src)
                low_exe = os.path.join(OUTDIR, f"{k.name}_{level}_low.exe")
                rc = os.system(f'g++ -O3 -std=c++20 -march=znver3 -o "{low_exe}" "{low_path}"')
                if rc != 0:
                    log(f"[{tag}] 弱化版编译失败（deopt 算子 bug），跳过")
                    results.append((k.name, level, None, None, None, "low 编译失败"))
                    continue
                g = gate_mod.gate(orig_exe, low_exe, in_path)
                if g is not None and not g.get("passed", False):
                    log(f"[{tag}] 弱化版输出不一致（等价性 FAIL），跳过")
                    results.append((k.name, level, None, None, None, "等价性 FAIL"))
                    continue
                # ---- VM Ir 三点测量 ----
                ir_orig, _ = vm_ir(k.program_src, in_path, f"{tag}_orig")
                ir_low, _ = vm_ir(low_src, in_path, f"{tag}_low")
                if not (ir_orig and ir_orig > 0 and ir_low and ir_low > 0):
                    log(f"[{tag}] VM Ir 采集失败 orig={ir_orig} low={ir_low}")
                    results.append((k.name, level, ir_orig, ir_low, None, "Ir 失败"))
                    continue
                # ---- 正向搜索恢复 ----
                hs = HeuristicSearcher(remote=True, host="192.168.1.55", user="azzr",
                                       verbose=True, seed=20260925, preexpand_on=False)
                res = hs.run(low_src, in_path, generations=GENS, lambda_=LAM)
                ir_opt = res.get("final_ir") or 0
                opt_src = res.get("best_src") or low_src
                if opt_src != low_src:
                    with open(os.path.join(OUTDIR, f"{k.name}_{level}_opt.cpp"), "w",
                              encoding="utf-8") as f:
                        f.write(opt_src)
                denom = (ir_low - ir_orig)
                rec = (ir_low - ir_opt) / denom if denom > 0 else None
                results.append((k.name, level, ir_orig, ir_low, ir_opt, rec))
                log(f"[{tag}] orig={ir_orig} low={ir_low} opt={ir_opt} "
                    f"恢复率={rec if rec is None else f'{rec:.1%}'} "
                    f"用时 {time.time()-t0:.0f}s")
            except Exception:
                log(f"[{tag}] 异常:\n" + traceback.format_exc())
                results.append((k.name, level, None, None, None, "异常"))

    # ---- 报告 ----
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("# avx2_opt 反向优化器恢复率验收报告\n\n")
        f.write(f"生成时间: {time.strftime('%Y-%m-%d %H:%M')}\n\n")
        f.write("恢复率 = (Ir_low - Ir_opt) / (Ir_low - Ir_orig)，越接近 100% 恢复越完整。\n\n")
        f.write("| 核 | 等级 | Ir_orig | Ir_low | Ir_opt | 恢复率 | 备注 |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for name, lv, io_, il, iop, rec in results:
            rs = f"{rec:.1%}" if isinstance(rec, float) else "-"
            f.write(f"| {name} | {lv} | {io_ or '-'} | {il or '-'} | {iop or '-'} | {rs} | {rec if isinstance(rec, str) else ''} |\n")
    log(f"报告已写入 {REPORT}")


if __name__ == "__main__":
    main()
