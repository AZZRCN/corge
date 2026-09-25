# -*- coding: utf-8 -*-
"""拉回 cg.out 并解析 DIV_DEC small_0 热点。"""
import os
import subprocess
import sys

sys.path.insert(0, ".")
from profiler.callgrind import parse_callgrind, summarize  # noqa: E402

if __name__ == "__main__":
    key = os.path.expanduser("~/.ssh/id_ed25519")
    os.makedirs(os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "outputs", "recip_inv"), exist_ok=True)
    dst = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "outputs", "recip_inv", "cg_small_0.out")
    r = subprocess.run(["scp", "-i", key, "-o", "StrictHostKeyChecking=no",
                        "-o", "BatchMode=yes",
                        "azzr@192.168.1.55:/tmp/avx2_recipinv/cg_o_small_0.in.out",
                        dst], capture_output=True, text=True)
    if r.returncode != 0:
        print("scp 失败:", r.stderr[-500:])
        sys.exit(1)
    p = parse_callgrind(dst)
    print("total_ir =", p.get("total_ir"))
    s = summarize(p, top_n=12)
    for h in s.get("hotspots", [])[:12]:
        print(h)
