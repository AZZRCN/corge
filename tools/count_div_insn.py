# -*- coding: utf-8 -*-
"""检查 VM 上两二进制的 div/idiv 指令数（确认热点是否已无硬件除法）。"""
import sys

sys.path.insert(0, ".")
from profiler.callgrind import _ssh_run  # noqa: E402

CMD = (
    "cd /tmp/avx2_recipinv && "
    'echo "orig div:" $(objdump -d bin_orig | grep -cE "\\b(div|idiv)\\b"); '
    'echo "cand div:" $(objdump -d bin_cand | grep -cE "\\b(div|idiv)\\b"); '
    'echo "orig div addr+fn (前 12):"; '
    "objdump -d bin_orig | grep -E \"\\b(div|idiv)\\b\" | head -12"
)

if __name__ == "__main__":
    r = _ssh_run("192.168.1.55", "azzr",
                 "C:/Users/Administrator/.ssh/id_ed25519", CMD, timeout=300)
    print(r.stdout[-3000:])
    print("ERR:", r.stderr[-300:] if r.stderr else "(none)")
