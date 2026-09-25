#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验证 m_simd_widen (A9 carry chain wide-limb) 在 DEC add 靶子的 VM 真值。

流程（全走 VM .66，本地 Windows 无 g++/callgrind）：
  1. scp 原版 + widen 版到 VM
  2. 各编译 (-O3 -march=znver3 -std=c++17)
  3. 各跑 vm_dec_big.in + dec_cross.in，存 stdout，diff 做 bytecmp
  4. 各 callgrind Ir（覆盖 libc，x86-64 Intel/AMD 一致）
"""
import os, sys, subprocess, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

HOST, USER, KEY = "192.168.1.66", "azzr", os.path.expanduser("~/.ssh/id_ed25519")
REMOTE_DIR = "/tmp/avx2_opt_widen"
BASE = os.path.join(HERE, "target_dec_add.cpp")
WIDEN = os.path.join(HERE, "target_dec_add_widen.cpp")
BIG_IN = os.path.join(HERE, "vm_dec_big.in")
CROSS_IN = os.path.join(HERE, "dec_cross.in")

def ssh(cmd, timeout=600):
    r = subprocess.run(
        ["ssh", "-i", KEY, "-o", "StrictHostKeyChecking=no", "-o", "BatchMode=yes",
         "-o", f"ConnectTimeout=15", f"{USER}@{HOST}", cmd],
        capture_output=True, text=True, timeout=timeout)
    return r

def scp(local, remote):
    subprocess.run(
        ["scp", "-i", KEY, "-o", "StrictHostKeyChecking=no", "-o", "BatchMode=yes",
         local, f"{USER}@{HOST}:{remote}"],
        check=True, capture_output=True, text=True)

def main():
    print("=== [1] scp + mkdir ===")
    ssh(f"mkdir -p {REMOTE_DIR}")
    scp(BASE, f"{REMOTE_DIR}/base.cpp")
    scp(WIDEN, f"{REMOTE_DIR}/widen.cpp")
    scp(BIG_IN, f"{REMOTE_DIR}/big.in")
    scp(CROSS_IN, f"{REMOTE_DIR}/cross.in")

    print("=== [2] compile ===")
    for tag in ("base", "widen"):
        r = ssh(
            f"cd {REMOTE_DIR} && g++ -O3 -g -std=c++17 -march=znver3 -no-pie "
            f"-Wl,-z,max-page-size=2097152 -o bin_{tag} {tag}.cpp 2>&1 | head -30")
        if r.returncode != 0:
            print(f"  [{tag}] COMPILE FAIL:\n{r.stderr}\n{r.stdout}")
            return
        print(f"  [{tag}] compiled OK")

    print("=== [3] bytecmp (stdout diff) ===")
    for inp, name in ((f"{REMOTE_DIR}/big.in", "big"), (f"{REMOTE_DIR}/cross.in", "cross")):
        r = ssh(
            f"cd {REMOTE_DIR} && "
            f"./bin_base < {inp} > out_base_{name}.txt 2>&1; "
            f"./bin_widen < {inp} > out_widen_{name}.txt 2>&1; "
            f"cmp -s out_base_{name}.txt out_widen_{name}.txt && echo SAME || echo DIFF")
        print(f"  [{name}] {'BYTECMP PASS ✅' if 'SAME' in r.stdout else 'BYTECMP FAIL ❌'}")
        if 'DIFF' in r.stdout:
            ssh(f"cd {REMOTE_DIR} && diff out_base_{name}.txt out_widen_{name}.txt | head -5")

    print("=== [4] callgrind Ir (big input) ===")
    ir = {}
    for tag in ("base", "widen"):
        cg = f"{REMOTE_DIR}/cg_{tag}.out"
        r = ssh(
            f"cd {REMOTE_DIR} && valgrind --tool=callgrind --callgrind-out-file={cg} "
            f"./bin_{tag} < {REMOTE_DIR}/big.in > /dev/null 2>&1; "
            f"grep -E '^totals:' {cg} | head -1")
        # totals: 行形如 "totals: Ir  Cc  C1mr  C1mw  ..."
        for line in r.stdout.splitlines():
            if line.startswith("totals:"):
                parts = line.split()
                # parts[1] = Ir
                ir[tag] = int(parts[1])
                print(f"  [{tag}] Ir = {ir[tag]}")
                break
        else:
            print(f"  [{tag}] NO totals line; stderr={r.stderr[:200]}")

    if "base" in ir and "widen" in ir:
        ratio = ir["widen"] / ir["base"] * 100.0
        drop = 100.0 - ratio
        print(f"\n=== SUMMARY ===")
        print(f"  base Ir  = {ir['base']}")
        print(f"  widen Ir = {ir['widen']}")
        print(f"  ratio    = {ratio:.3f}%  (降 {drop:.3f}%)")
        # carry chain 在 DEC add 仅占 0.2%，最大理论降约 0.1%，故重点看占比
        print(f"  注：DEC add 99.8% Ir 在 libc strchr；carry chain 仅 ~0.2%，"
              f"本算子理论上限降 ~0.1%")

if __name__ == "__main__":
    main()
