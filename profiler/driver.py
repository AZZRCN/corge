#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
driver.py — 优化器闭环驱动（build → profile → gate → report）

这是"测速器"的主入口。它不依赖 GCC M（GIMPLE 反编译），只做：
  1. 编译 ref 与 cand（本地 g++ 或远程 SSH，-march=<TARGET>）
  2. 跑 callgrind 取 Ir（远程 VM；本地无 valgrind 时提供 dry-run 与解析-only）
  3. bytecmp 闸门
  4. 汇总 Ir 前后对比 + 正确性

当前环境（Windows 本地无 Linux/valgrind，VM 暂不可用）：
  - 解析器 / 闸门 / hotspot 可本地真跑（已用夹具验证）
  - 远程 callgrind 采集：代码完整，等 VM 回来直接跑

典型用法：
  python driver.py --ref src/ref.cpp --cand src/cand.cpp \
        --input tests/in1.txt,tests/in2.txt --target-arch znver3 \
        --remote --host 192.168.1.66
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from callgrind import parse_callgrind, collect_remote  # noqa
from gate import multi_gate  # noqa


def compile_local(src: str, out_bin: str, target_arch: str, extra: str = "",
                  no_pie: bool = False):
    import subprocess
    import shutil
    gpp = shutil.which("g++") or shutil.which("g++.exe")
    if not gpp:
        raise RuntimeError("g++ not found in PATH (need MinGW/Windows g++)")
    # Windows 下可执行需 .exe 后缀，统一补上
    if not out_bin.endswith(".exe"):
        out_bin += ".exe"
    cmd = [gpp, "-O3", "-g", "-std=c++17", f"-march={target_arch}"]
    # -no-pie 在 MinGW 15.2 本地链接会冲突(.refptr multiple def)，
    # 仅远程 VM callgrind 固定布局时才需要，本机验证默认关闭。
    if no_pie:
        cmd.append("-no-pie")
    if extra:
        cmd += extra.split()
    cmd += ["-o", out_bin, src]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"local compile failed:\n{r.stderr}\n{r.stdout}")
    return out_bin


def profile_local_bin(bin_path: str, input_path: str, args: str = "") -> int:
    """本地无 valgrind 时的占位：返回 None（Ir 未知），闸门仍能跑。"""
    return None  # 需要 valgrind/callgrind；Windows 本地无 -> 交由 remote 模式


def main(argv=None):
    ap = argparse.ArgumentParser(description="avx2_opt 测速器驱动")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--input", required=True, help="逗号分隔输入文件")
    ap.add_argument("--args", default="")
    ap.add_argument("--target-arch", default="znver3")
    ap.add_argument("--remote", action="store_true", help="走 SSH+valgrind 采集")
    ap.add_argument("--host", default="192.168.1.66")
    ap.add_argument("--user", default="azzr")
    ap.add_argument("--key", default=os.path.expanduser("~/.ssh/id_ed25519"))
    ap.add_argument("--report", default=None)
    ap.add_argument("--workdir", default=os.path.join(os.path.dirname(
        os.path.abspath(__file__)), "work"))
    a = ap.parse_args(argv)

    os.makedirs(a.workdir, exist_ok=True)
    inputs = [s.strip() for s in a.input.split(",") if s.strip()]

    ref_bin = os.path.join(a.workdir, "ref_bin")
    cand_bin = os.path.join(a.workdir, "cand_bin")
    compile_local(a.ref, ref_bin, a.target_arch, no_pie=a.remote)
    compile_local(a.cand, cand_bin, a.target_arch, no_pie=a.remote)

    ref_ir = cand_ir = None
    if a.remote:
        try:
            rp = collect_remote(a.ref, a.host, a.user, a.key,
                                a.target_arch, stdin_file=inputs[0] if inputs else None,
                                binary_args=a.args)
            ref_ir = rp["total_ir"]
            cp = collect_remote(a.cand, a.host, a.user, a.key,
                                a.target_arch, stdin_file=inputs[0] if inputs else None,
                                binary_args=a.args)
            cand_ir = cp["total_ir"]
        except Exception as e:
            print(f"[warn] remote collect failed: {e}; Ir 留空，仅跑闸门")
    else:
        print("[info] 本地模式：无 valgrind，Ir 未采集；仅 bytecmp 闸门。"
              "需要 Ir 真值请加 --remote（需 VM 可用）。")

    gate_res = multi_gate(ref_bin, cand_bin, inputs, a.args, ref_ir, cand_ir)
    if a.report:
        json.dump(gate_res, open(a.report, "w"), indent=2)
    print(json.dumps(gate_res, indent=2, ensure_ascii=False))
    return 0 if gate_res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
