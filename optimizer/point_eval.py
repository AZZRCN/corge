# -*- coding: utf-8 -*-
"""point_eval — GEN 用例驱动的逐测试点 Ir 收据评估器.

对给定源程序 + 用例目录(.in)，在 VM 上编译一次、逐测试点跑 callgrind，
产出 Ir 矩阵 + 占比分析。直接对齐计分测试点（用户口径：一切以目标
测试项为基准）。

用法:
    python optimizer/point_eval.py <src.cpp> <cases_dir> [--max N] [--tag TAG]
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from profiler.callgrind import parse_callgrind, _ssh_run  # noqa: E402

VM = dict(host="192.168.1.55", user="azzr",
          key=os.path.expanduser("~/.ssh/id_ed25519"))
REMOTE_DIR = "/tmp/avx2_opt_pointeval"


def _scp(local: str, remote: str) -> None:
    cmd = ["scp", "-i", VM["key"], "-o", "StrictHostKeyChecking=no",
           "-o", "BatchMode=yes", local, f"{VM['user']}@{VM['host']}:{remote}"]
    subprocess.run(cmd, check=True, capture_output=True, text=True,
                   encoding="utf-8", errors="replace")


def run_matrix(src_local: str, cases_dir: str, *,
               max_cases: int = 0, tag: str = "",
               target_arch: str = "znver3", timeout_per_case: int = 1800,
               verbose: bool = True) -> dict:
    """编译一次 + 逐测试点 callgrind。返回 {case: total_ir} 及元数据."""
    tag = tag or os.path.splitext(os.path.basename(src_local))[0]
    rdir = f"{REMOTE_DIR}/{tag}"
    cases = sorted(f for f in os.listdir(cases_dir) if f.endswith(".in"))
    if max_cases:
        cases = cases[:max_cases]
    if not cases:
        raise RuntimeError(f"no .in cases in {cases_dir}")

    # 1. 建目录 + 上传源码与全部用例
    _ssh_run(VM["host"], VM["user"], VM["key"], f"mkdir -p {rdir}", timeout=60)
    remote_src = f"{rdir}/src.cpp"
    _scp(src_local, remote_src)
    for c in cases:
        _scp(os.path.join(cases_dir, c), f"{rdir}/{c}")
    if verbose:
        print(f"[point-eval] {tag}: {len(cases)} cases uploaded", flush=True)

    # 2. 编译一次
    cxx = (f"cd {rdir} && g++ -O3 -g -std=c++20 -march={target_arch} -no-pie "
           f"-Wl,-z,max-page-size=2097152 -o bin src.cpp")
    r = _ssh_run(VM["host"], VM["user"], VM["key"], cxx, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"remote compile failed:\n{r.stderr[-2000:]}")
    if verbose:
        print(f"[point-eval] {tag}: compiled", flush=True)

    # 3. 远程批量 callgrind（循环内逐 case），每个 case 独立 cg.out
    loop = " && ".join(
        f"valgrind --tool=callgrind --callgrind-out-file=cg_{c}.out "
        f"./bin < {c} > /dev/null 2>&1 || echo FAILED_{c}"
        for c in cases)
    t0 = time.time()
    r = _ssh_run(VM["host"], VM["user"], VM["key"],
                 f"cd {rdir} && {loop}", timeout=timeout_per_case * len(cases))
    if verbose:
        print(f"[point-eval] {tag}: callgrind loop done in "
              f"{time.time()-t0:.0f}s", flush=True)

    # 4. 拉回全部 cg.out 到本地缓存并解析
    local_dir = os.path.join("outputs", "point_eval", tag)
    os.makedirs(local_dir, exist_ok=True)
    matrix, failed = {}, []
    for c in cases:
        local_cg = os.path.join(local_dir, f"cg_{c}.out")
        cmd = ["scp", "-i", VM["key"], "-o", "StrictHostKeyChecking=no",
               "-o", "BatchMode=yes",
               f"{VM['user']}@{VM['host']}:{rdir}/cg_{c}.out", local_cg]
        subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
        if not os.path.isfile(local_cg):
            failed.append(c)
            continue
        try:
            parsed = parse_callgrind(local_cg)
            matrix[c] = int(parsed.get("total_ir", 0))
        except Exception:
            failed.append(c)

    # 5. 汇总
    total = sum(matrix.values())
    report = {
        "src": os.path.abspath(src_local),
        "cases_dir": os.path.abspath(cases_dir),
        "tag": tag,
        "target_arch": target_arch,
        "matrix": dict(sorted(matrix.items(), key=lambda kv: -kv[1])),
        "failed": failed,
        "total_ir": total,
        "n_cases": len(cases),
    }
    if matrix:
        top = list(report["matrix"].items())[:5]
        share = sum(v for _, v in top) / total * 100 if total else 0
        report["top5_share_pct"] = round(share, 1)
    out_json = os.path.join(local_dir, "matrix.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    if verbose:
        print(f"[point-eval] {tag}: total={total:,} Ir over {len(matrix)} cases"
              f" (failed={len(failed)}) -> {out_json}", flush=True)
        for c, v in report["matrix"].items():
            pct = v / total * 100 if total else 0
            print(f"    {c:22s} {v:>15,}  {pct:5.1f}%", flush=True)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description="GEN 用例逐测试点 Ir 收据")
    ap.add_argument("src")
    ap.add_argument("cases_dir")
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    rep = run_matrix(a.src, a.cases_dir, max_cases=a.max, tag=a.tag)
    print(json.dumps({k: rep[k] for k in
                      ("tag", "total_ir", "n_cases", "top5_share_pct",
                       "failed")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
