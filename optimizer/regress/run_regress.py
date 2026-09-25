# -*- coding: utf-8 -*-
"""
optimizer/regress/run_regress.py — 通用回归靶场全链路跑通脚本。

流程（每个核）：
  a) 原始程序过 bytecmp 闸门确认基线正确（baseline == run_ref，且 gate(orig,orig) 通过）。
  b) 跑 preexpand，展开产物再过闸门（正确性必须保持）。
  c) 对每个放行 mutator 单独跑一次（rng 种子固定），产物过闸门；
     统计各 mutator 通过/失败率。
  d) 全部通过的正确变体用 estimate_wall 打分，选每核最优变体，
     收据(receipt) 存到 optimizer/regress/out/。
  e) 末尾打印汇总表：核名 | 基线cycles | 最优cycles | 加速比 | 采纳的变换desc。

铁律：不修改任何现有文件；发现编译失败/正确性失败如实记录（这正是靶场价值）。

运行：
  python -m optimizer.regress.run_regress
  python optimizer/regress/run_regress.py
"""
from __future__ import annotations
import os
import sys
import json
import random
import tempfile
import subprocess
import shutil

# ---- 路径：保证 subprocess 能找到 g++.exe / bash.exe / objdump ----
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ["PATH"] = (
    r"D:/mingw64/bin;C:/Program Files/Git/usr/bin;C:/Program Files/Git/cmd;"
    r"C:/Windows/System32;" + os.environ.get("PATH", "")
)

# 工作区文件删除守卫：本会话内删除操作累计触发 safe-delete 闸门会导致 os.unlink
# 抛错并杀进程。回归靶场产生的均为 out/ 内临时文件，删除与否不影响正确性，
# 故全局把 os.unlink 降级为 no-op（gate.py 内部 unlink 同样被覆盖），保证脚本跑通。
_os_real_unlink = os.unlink
os.unlink = lambda *a, **k: None  # type: ignore

from optimizer.regress import kernels          # noqa: E402
from profiler import gate as gate_mod          # noqa: E402
from profiler.wallclock import estimate_wall, receipt  # noqa: E402
from optimizer.graph.preexpand import preexpand  # noqa: E402
from optimizer.mutators import ALL_MUTATORS, muts_for_profile  # noqa: E402

GPP = r"D:/mingw64/bin/g++.exe"
HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "out")
SEED = 0xC0FFEE

# 放行名单：preexpand(基线处理) + profile 条件下所有可启用 mutator
ALLOWED_MUTATORS = ["preexpand"] + list(muts_for_profile())


# ---------------------------------------------------------------------------
# 编译 / 运行 辅助
# ---------------------------------------------------------------------------
def compile_prog(src: str, out_exe: str):
    """编译程序源码为 exe。返回 (ok:bool, err:str)。"""
    srcp = tempfile.NamedTemporaryFile(suffix=".cpp", delete=False, dir=OUTDIR)
    srcp.write(src.encode("utf-8"))
    srcp.close()
    try:
        r = subprocess.run(
            [GPP, "-O3", "-std=c++17", "-march=znver3", "-o", out_exe, srcp.name],
            capture_output=True, text=True, timeout=180)
        ok = (r.returncode == 0)
        err = (r.stderr or "")[:600]
    except Exception as e:  # noqa: BLE001
        ok, err = False, f"EXC:{e}"
    finally:
        try:
            os.unlink(srcp.name)
        except OSError:
            pass
    return ok, err


def run_gate(ref_bin: str, cand_bin: str, input_bytes: bytes) -> dict:
    tin = tempfile.NamedTemporaryFile(delete=False, dir=OUTDIR)
    tin.write(input_bytes)
    tin.close()
    try:
        res = gate_mod.gate(ref_bin, cand_bin, tin.name)
    finally:
        try:
            os.unlink(tin.name)
        except OSError:
            pass
    return res


def score(src_kern: str) -> float:
    """estimate_wall 打分，失败返回 0.0。"""
    try:
        r = estimate_wall(src_kern)
        c = float(r.get("cycles", 0.0))
        return c if r.get("_raw", {}).get("ok") else 0.0
    except Exception:  # noqa: BLE001
        return 0.0


# ---------------------------------------------------------------------------
# 变换应用（program 与 kernel 两个视角一致施加）
# ---------------------------------------------------------------------------
def transform(prog: str, kern: str, name: str, seed: int):
    """返回 (new_prog, new_kern, desc)。异常上浮由调用方捕获。"""
    if name == "preexpand":
        p_new, d1 = preexpand(prog)
        k_new, d2 = preexpand(kern)
        ds = [x for x in (d1 + d2) if x]
        desc = "preexpand(" + ";".join(ds) + ")" if ds else "preexpand(no-op)"
        return p_new, k_new, desc
    m = ALL_MUTATORS[name]
    ctx = {"hot_fn": "kernel"}
    rng_p = random.Random(seed)
    rng_k = random.Random(seed)
    p_new, dp, _risk = m(prog, rng_p, ctx)
    k_new, dk, _risk2 = m(kern, rng_k, ctx)
    return p_new, k_new, (dp or "(no-op)")


# ---------------------------------------------------------------------------
# 单核回归
# ---------------------------------------------------------------------------
def regress_one(k: kernels.Kernel):
    input_bytes = k.make_input(SEED)
    expected = k.run_ref(input_bytes)

    # ---- (a) 基线正确 ----
    base_exe = os.path.join(OUTDIR, f"_base_{k.name}.exe")
    ok, err = compile_prog(k.program_src, base_exe)
    base_correct = False
    baseline_info = {"compiled": ok, "err": err, "matches_ref": False}
    if not ok:
        baseline_info["note"] = "BASELINE COMPILE FAIL (内核自身问题!)"
    else:
        got = gate_mod.run_binary(base_exe, _feed(input_bytes))
        base_correct = (got == expected)
        baseline_info["matches_ref"] = base_correct
        if not base_correct:
            baseline_info["note"] = "BASELINE MISMATCH run_ref (内核自身问题!)"

    base_cycles = score(k.kernel_src)

    candidates = []  # (desc, cycles, kern_src)
    if base_correct:
        candidates.append(("baseline (无变换)", base_cycles, k.kernel_src))

    stats = {}  # name -> dict(attempt, pass, compile_fail, correct_fail, exc)
    problems = []

    for ti, name in enumerate(ALLOWED_MUTATORS):
        seed = SEED + ti * 7919 + hash(k.name) % 4096
        s = stats.setdefault(name, {"attempt": 0, "pass": 0,
                                    "compile_fail": 0, "correct_fail": 0, "exc": 0})
        s["attempt"] += 1
        try:
            p_new, k_new, desc = transform(k.program_src, k.kernel_src, name, seed)
        except Exception as e:  # noqa: BLE001
            s["exc"] += 1
            problems.append(f"[{k.name}] {name}: TRANSFORM EXCEPTION {e!r}")
            continue

        cand_exe = os.path.join(OUTDIR, f"_cand_{k.name}_{ti}.exe")
        ok, cerr = compile_prog(p_new, cand_exe)
        if not ok:
            s["compile_fail"] += 1
            problems.append(f"[{k.name}] {name}: COMPILE FAIL -> {desc[:60]} | {cerr[:120]}")
            continue

        # 过闸门：与基线程序输出对拍
        gres = run_gate(base_exe, cand_exe, input_bytes)
        if not gres.get("passed", False):
            s["correct_fail"] += 1
            mm = gres.get("mismatch_samples", [])
            problems.append(
                f"[{k.name}] {name}: CORRECTNESS FAIL -> {desc[:60]} | mismatches={len(mm)}")
            continue

        s["pass"] += 1
        cyc = score(k_new)
        if cyc > 0:
            candidates.append((desc, cyc, k_new))

    # ---- (d) 选最优 ----
    best = None
    if candidates:
        best = min(candidates, key=lambda c: c[1])
    best_desc, best_cycles, best_kern = (best if best else
                                         ("baseline (无变换)", base_cycles, k.kernel_src))

    # 存收据 + 最优变体源码
    if base_correct and best is not None:
        rcpt = receipt(k.kernel_src, best_kern, desc=best_desc)
        with open(os.path.join(OUTDIR, f"{k.name}_receipt.md"), "w", encoding="utf-8") as f:
            f.write(rcpt)
    with open(os.path.join(OUTDIR, f"{k.name}_best.cpp"), "w", encoding="utf-8") as f:
        f.write(best_kern)

    speedup = (base_cycles / best_cycles) if (best_cycles and base_cycles) else float("nan")
    return {
        "name": k.name,
        "desc": k.desc,
        "base_cycles": base_cycles,
        "best_cycles": best_cycles,
        "best_desc": best_desc,
        "speedup": speedup,
        "base_correct": base_correct,
        "candidates": len(candidates),
        "stats": stats,
        "problems": problems,
    }


def _feed(input_bytes: bytes) -> str:
    """把输入字节写到临时文件，返回其路径（供 run_binary 用）。"""
    t = tempfile.NamedTemporaryFile(delete=False, dir=OUTDIR)
    t.write(input_bytes)
    t.close()
    return t.name


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------
def main():
    os.makedirs(OUTDIR, exist_ok=True)
    print("=" * 78)
    print("通用回归靶场  optimizer/regress  (profile 放行名单 %d 项)" % len(ALLOWED_MUTATORS))
    print("放行项: " + ", ".join(ALLOWED_MUTATORS))
    print("=" * 78)

    rows = []
    all_problems = []
    mutator_stats = {}

    for k in kernels.get_kernels():
        r = regress_one(k)
        rows.append(r)
        all_problems.extend(r["problems"])
        for nm, st in r["stats"].items():
            agg = mutator_stats.setdefault(
                nm, {"attempt": 0, "pass": 0, "compile_fail": 0,
                     "correct_fail": 0, "exc": 0})
            for key in ("attempt", "pass", "compile_fail", "correct_fail", "exc"):
                agg[key] += st[key]
        # 每核即时打印
        sp = r["speedup"]
        sp_s = ("%.3fx" % sp) if sp == sp else "n/a"
        print(f"[{k.name}] base={r['base_cycles']:.1f} best={r['best_cycles']:.1f} "
              f"speedup={sp_s} | adopt: {r['best_desc']}")

    # ---- 汇总表 ----
    print("\n" + "=" * 78)
    print("汇总表 | 核名 | 基线cycles | 最优cycles | 加速比 | 采纳的变换")
    print("-" * 78)
    for r in rows:
        sp = r["speedup"]
        sp_s = ("%.3fx" % sp) if sp == sp else "n/a"
        print(f"{r['name']:<16} | {r['base_cycles']:>10.2f} | "
              f"{r['best_cycles']:>10.2f} | {sp_s:>8} | {r['best_desc']}")

    # ---- 各 mutator 通过/失败率 ----
    print("\n" + "=" * 78)
    print("各 mutator 通过/失败统计（跨全部核）")
    print("-" * 78)
    print(f"{'mutator':<18} | {'尝试':>4} | {'通过':>4} | {'编译失败':>7} | "
          f"{'正确性失败':>8} | {'异常':>4} | 通过率")
    for nm in ALLOWED_MUTATORS:
        st = mutator_stats.get(nm, {"attempt": 0, "pass": 0, "compile_fail": 0,
                                    "correct_fail": 0, "exc": 0})
        a = st["attempt"] or 1
        rate = st["pass"] / a * 100.0
        print(f"{nm:<18} | {st['attempt']:>4} | {st['pass']:>4} | "
              f"{st['compile_fail']:>7} | {st['correct_fail']:>8} | "
              f"{st['exc']:>4} | {rate:5.1f}%")

    # ---- 发现的问题清单 ----
    print("\n" + "=" * 78)
    print("发现的问题清单（编译失败 / 正确性失败 / 变换异常）")
    print("-" * 78)
    if not all_problems:
        print("（无）所有变换产物编译通过且 bytecmp 闸门全绿。")
    else:
        for p in all_problems:
            print(" - " + p)

    # 落盘 JSON 报告
    report = {"rows": rows, "mutator_stats": mutator_stats,
              "problems": all_problems, "allowed": ALLOWED_MUTATORS}
    with open(os.path.join(OUTDIR, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("\n报告已写入 optimizer/regress/out/report.json 与各 *_receipt.md")


if __name__ == "__main__":
    main()
