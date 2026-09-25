# -*- coding: utf-8 -*-
"""recip_inv 上 DIV_DEC 实测：VM 编译 orig/cand，bytecmp 等价性 + callgrind Ir 对比。

流程：
  1. m_recip_inv 应用一次到 DIV.CPP（原文件不动，产物写 outputs/recip_inv/）
  2. 双源上传 .55 编译
  3. bytecmp：全部 26 用例 stdout 逐字节对比
  4. callgrind：small_0 / medium_0 / length_ratio_0 / max_0 四点 Ir 对比
"""
import os
import random
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optimizer.algo_rewrite import m_recip_inv  # noqa: E402
from profiler.callgrind import _ssh_run  # noqa: E402

SRC = r"D:/precious_speed/BEST_20260913/DIV.CPP"
CASES_DIR = r"D:/precious_speed/tools/cases_dec"
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "outputs", "recip_inv")
VM = dict(host="192.168.1.55", user="azzr",
          key=os.path.expanduser("~/.ssh/id_ed25519"))
RDIR = "/tmp/avx2_recipinv"
IR_POINTS = ["small_0.in", "medium_0.in", "length_ratio_0.in", "max_0.in"]


def scp(local, remote):
    subprocess.run(["scp", "-i", VM["key"], "-o", "StrictHostKeyChecking=no",
                    "-o", "BatchMode=yes", local, f"{VM['user']}@{VM['host']}:{remote}"],
                   check=True, capture_output=True, text=True)


def main() -> int:
    os.makedirs(OUT_DIR, exist_ok=True)
    src = open(SRC, encoding="utf-8").read()
    cand, desc, _ = m_recip_inv(src, random.Random(1), {})
    if "recip_inv" not in desc:
        print(f"未命中: {desc}")
        return 1
    cand_path = os.path.join(OUT_DIR, "DIV.CPP")
    with open(cand_path, "w", encoding="utf-8") as f:
        f.write(cand)
    print(f"[1] 变换完成: {desc}")

    _ssh_run(VM["host"], VM["user"], VM["key"],
             f"rm -rf {RDIR} && mkdir -p {RDIR}", timeout=60)
    scp(SRC, f"{RDIR}/orig.cpp")
    scp(cand_path, f"{RDIR}/cand.cpp")
    print("[2] 双源已上传")

    cxx = ("cd {d} && g++ -O3 -g -std=c++20 -march=znver3 -no-pie "
           "-Wl,-z,max-page-size=2097152 -o {b} {s}.cpp")
    for b, s in (("bin_orig", "orig"), ("bin_cand", "cand")):
        r = _ssh_run(VM["host"], VM["user"], VM["key"],
                     cxx.format(d=RDIR, b=b, s=s), timeout=900)
        if r.returncode != 0:
            print(f"编译失败 {s}: {r.stderr[-1500:]}")
            return 1
    print("[3] 双源编译通过（VM, -O3 -march=znver3）")

    cases = sorted(f for f in os.listdir(CASES_DIR) if f.endswith(".in"))
    for c in cases:
        scp(os.path.join(CASES_DIR, c), f"{RDIR}/{c}")
    # bytecmp 全用例
    checks = " && ".join(
        f"diff <(./bin_orig < {c}) <(./bin_cand < {c}) > /dev/null"
        for c in cases)
    r = _ssh_run(VM["host"], VM["user"], VM["key"],
                 f"cd {RDIR} && ({checks}) && echo ALLSAME || echo DIFF", timeout=1800)
    same = "ALLSAME" in r.stdout
    print(f"[4] bytecmp 26 用例: {'全部一致' if same else '发现差异!! ' + r.stdout[-300:]}")
    if not same:
        return 1

    # callgrind 四点 Ir 对比（cg.out 文件内格式为 "COLLECTED: <n>"，与 point_eval 同源）
    print("[5] callgrind Ir 对比：")
    total_o = total_c = 0
    for c in IR_POINTS:
        cmd = (f"cd {RDIR} && valgrind --tool=callgrind "
               f"--callgrind-out-file=cg_o_{c}.out ./bin_orig < {c} > /dev/null 2>&1; "
               f"valgrind --tool=callgrind "
               f"--callgrind-out-file=cg_c_{c}.out ./bin_cand < {c} > /dev/null 2>&1; "
               f"o=$(grep -h '^COLLECTED:' cg_o_{c}.out | grep -oP '\\d+'); "
               f"cc=$(grep -h '^COLLECTED:' cg_c_{c}.out | grep -oP '\\d+'); echo {c} $o $cc")
        t0 = time.time()
        r = _ssh_run(VM["host"], VM["user"], VM["key"], cmd, timeout=2400)
        parts = r.stdout.split()
        if len(parts) != 3:
            print(f"  {c}: 解析失败 {r.stdout[-200:]}")
            continue
        o, cc = int(parts[1]), int(parts[2])
        total_o += o
        total_c += cc
        print(f"  {c}: orig={o:,} cand={cc:,} delta={(cc-o)/o*100:+.2f}%  ({time.time()-t0:.0f}s)")
    if total_o:
        print(f"四点合计: orig={total_o:,} cand={total_c:,} "
              f"delta={(total_c-total_o)/total_o*100:+.2f}%")
    else:
        print("四点合计: 无有效 Ir 数据")
    with open(os.path.join(OUT_DIR, "result.md"), "w", encoding="utf-8") as f:
        f.write(f"# recip_inv @ DIV_DEC VM 实测\n\n- 变换: {desc}\n"
                f"- bytecmp: {'PASS (26/26)' if same else 'FAIL'}\n"
                f"- 四点合计 delta: "
                f"{(total_c-total_o)/total_o*100:+.2f}%\n" if total_o else
                f"# recip_inv @ DIV_DEC VM 实测\n\n- 变换: {desc}\n"
                f"- bytecmp: {'PASS (26/26)' if same else 'FAIL'}\n"
                f"- 四点合计 delta: N/A（解析失败，cg.out 已留在 {RDIR}）\n")
    print("[6] 收据已写 outputs/recip_inv/result.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
