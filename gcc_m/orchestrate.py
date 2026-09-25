#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GCC M 流程编排器（orchestrate）

把 S1(compile_gimple) / S2(gimple_diff) / S3(decompile) 编排为可并行调用的任务。
每个 S 作为**独立子代理任务**（符合"改代码小事情委派 subagent"铁律）：
  - 主代理只负责编排 + 审查，不直接改 GCC 内部代码。
  - 子代理输入：明确文件路径 + 参数；输出：明确产物路径 + 状态。
  - 任一 S 失败 → 该任务标 fail，不连坐其他并行任务。

本脚本在**本地 Windows** 上的职责：
  1. 为每个 S 生成"待执行命令 / 子代理 task 描述"（JSON）。
  2. 调度 S2（纯 Python，本地可立即跑）。
  3. S1/S3 需 VM（xg++）→ 生成 remote 任务，等 VM 回来后由子代理或手工执行。

并行模型：
  对 N 个源文件 × M 个步骤，生成为 N×M 个独立 task；S2 之间、S1/S3 之间可完全并行；
  S2 依赖 S1 的 dump（同文件内有序），跨文件无序。

用法：
  python3 orchestrate.py --manifest manifest.json --out plan.json
  python3 orchestrate.py --run-s2-only --a work/gimple_dump --b work/gimple_dump_opt --out work/diff.json
"""
import argparse
import json
import os
import sys
import datetime

def log(msg):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}][orchestrate] {msg}", flush=True)

def build_manifest(sources, out_dir, target_arch, ssh):
    """为每个源文件生成 S1/S2/S3 子任务描述。"""
    tasks = []
    for i, src in enumerate(sources):
        stem = os.path.splitext(os.path.basename(src))[0]
        sdir = os.path.join(out_dir, stem)
        tasks.append({
            "task_id": f"S1_{i}_{stem}",
            "step": "S1-compile_gimple",
            "src": src,
            "out_dir": sdir,
            "mode": "both",
            "target_arch": target_arch,
            "ssh": ssh,
            "remote_dir": "/home/azzr/gccg",
            "deps": [],
        })
        tasks.append({
            "task_id": f"S3_{i}_{stem}",
            "step": "S3-decompile",
            "src": src,
            "out_dir": sdir,
            "target_arch": target_arch,
            "ssh": ssh,
            "remote_dir": "/home/azzr/gccg",
            "deps": [],
        })
        # S2 需要 S1 的 gimple dump（同文件内有序）
        tasks.append({
            "task_id": f"S2_{i}_{stem}",
            "step": "S2-gimple_diff",
            "a": os.path.join(sdir, "gimple_dump"),
            "b": os.path.join(sdir, "gimple_dump_opt"),  # 优化版 dump 目录（若存在）
            "out": os.path.join(sdir, "diff_report.json"),
            "normalize_ssa": True,
            "deps": [f"S1_{i}_{stem}"],
            "note": "若只有单版 dump，S2 退化为单目录自比较或人工指定 --a/--b",
        })
    return tasks

def main():
    ap = argparse.ArgumentParser(description="GCC M orchestrate")
    ap.add_argument("--manifest", help="源文件清单 JSON（{sources:[...]}）")
    ap.add_argument("--sources", nargs="*", help="直接给源文件列表")
    ap.add_argument("--out-dir", default="work")
    ap.add_argument("--target-arch", default="znver3")
    ap.add_argument("--ssh", default=None)
    ap.add_argument("--out", default="work/plan.json")
    ap.add_argument("--run-s2-only", action="store_true",
                    help="直接跑 S2（本地 Python diff），不需 VM")
    ap.add_argument("--a", help="S2 --a")
    ap.add_argument("--b", help="S2 --b")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    if args.run_s2_only:
        if not (args.a and args.b):
            log("ERROR: --run-s2-only 需要 --a 与 --b")
            return 2
        # 直接调用 S2 模块
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import gimple_diff as G
        # 复用 main 逻辑：构造 argv
        sys.argv = ["gimple_diff.py", "--a", args.a, "--b", args.b,
                    "--out", args.out, "--normalize-ssa"]
        return G.main()

    sources = []
    if args.manifest:
        with open(args.manifest) as f:
            sources = json.load(f).get("sources", [])
    if args.sources:
        sources += args.sources

    if not sources:
        log("ERROR: 需 --manifest 或 --sources")
        return 2

    tasks = build_manifest(sources, args.out_dir, args.target_arch, args.ssh)
    plan = {
        "generated": datetime.datetime.now().isoformat(),
        "target_arch": args.target_arch,
        "ssh": args.ssh,
        "parallel_model": "per-task independent; S2 depends on S1 same-file dump",
        "tasks": tasks,
        "note": "S1/S3 需 VM xg++（VM 不可用期间为 dry-run）。S2 纯 Python 可本地并行。",
    }
    with open(args.out, "w") as f:
        json.dump(plan, f, indent=2)
    log(f"plan written: {args.out} ({len(tasks)} tasks)")
    log("next: 把每个 task 交给子代理；S2 可立即并行跑（run-s2-only）。")
    return 0

if __name__ == "__main__":
    sys.exit(main())
