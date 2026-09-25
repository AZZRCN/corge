# -*- coding: utf-8 -*-
"""诊断 point_eval 的 scp 255 失败。"""
import os
import subprocess
import sys

sys.path.insert(0, ".")
from profiler.callgrind import _ssh_run  # noqa: E402

if __name__ == "__main__":
    key = os.path.expanduser("~/.ssh/id_ed25519")
    print("key:", key, "exists:", os.path.exists(key))
    # 1) VM 连通性
    r = _ssh_run("192.168.1.55", "azzr", key, "echo ok && mkdir -p /tmp/avx2_opt_pointeval/DIV_DEC_CAND && ls -d /tmp/avx2_opt_pointeval/DIV_DEC_CAND", timeout=60)
    print("ssh rc:", r.returncode, "| out:", r.stdout.strip()[:200], "| err:", r.stderr.strip()[:200])
    # 2) 手动 scp 看完整报错
    r2 = subprocess.run(["scp", "-v", "-i", key, "-o", "StrictHostKeyChecking=no",
                         "-o", "BatchMode=yes",
                         "D:/avx2_opt/outputs/recip_inv/DIV.CPP",
                         "azzr@192.168.1.55:/tmp/avx2_opt_pointeval/DIV_DEC_CAND/src.cpp"],
                        capture_output=True, text=True)
    print("scp rc:", r2.returncode)
    print("scp stderr tail:", r2.stderr[-800:] if r2.stderr else "(none)")
