# -*- coding: utf-8 -*-
"""recip_inv @ DIV_DEC 四点 Ir 收取（summary 行解析）。"""
import sys

sys.path.insert(0, ".")
from profiler.callgrind import _ssh_run  # noqa: E402

CMD = (
    "cd /tmp/avx2_recipinv && for c in small_0.in medium_0.in "
    "length_ratio_0.in max_0.in; do "
    'o=$(grep -h "^summary:" cg_o_$c.out | grep -oP "\\d+"); '
    'cc=$(grep -h "^summary:" cg_c_$c.out | grep -oP "\\d+"); '
    "echo $c $o $cc; done"
)

if __name__ == "__main__":
    r = _ssh_run("192.168.1.55", "azzr",
                 "C:/Users/Administrator/.ssh/id_ed25519", CMD, timeout=120)
    print(r.stdout)
    print("ERR:", r.stderr[-300:] if r.stderr else "(none)")
    to = tc = 0
    for line in r.stdout.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1].isdigit():
            o, c = int(parts[1]), int(parts[2])
            to += o
            tc += c
            print(f"{parts[0]}: orig={o:,} cand={c:,} delta={(c-o)/o*100:+.3f}%")
    if to:
        print(f"合计: orig={to:,} cand={tc:,} delta={(tc-to)/to*100:+.3f}%")
