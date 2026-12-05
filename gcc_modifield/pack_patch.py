#!/usr/bin/env python3
# 打包 patch 文件并上传到 VM
import tarfile
import os
import subprocess
import sys

BASE = r"d:\gcc modifield\gcc-11.4.0"
FILES = [
    "gcc/common.opt",
    "gcc/opts.c",
    "gcc/cgraphunit.c",
    "gcc/Makefile.in",
    "gcc/gimple-to-cpp.h",
    "gcc/gimple-to-cpp.c",
]
OUT = r"d:\gcc modifield\patch_files.tar.gz"

# 1. 打包
print("=== 打包 patch 文件 ===")
with tarfile.open(OUT, "w:gz") as tar:
    for f in FILES:
        full = os.path.join(BASE, f)
        if not os.path.exists(full):
            print(f"ERROR: {full} 不存在")
            sys.exit(1)
        tar.add(full, arcname=f)
        print(f"  + {f} ({os.path.getsize(full)} bytes)")

size = os.path.getsize(OUT)
print(f"=== 打包完成: {OUT} ({size} bytes) ===")

# 2. 上传到 VM
print("=== 上传到 VM ===")
r = subprocess.run(["python", r"d:\precious_speed\ssh_exec.py", "--file", OUT, "/tmp/patch_files.tar.gz"],
                   capture_output=True, text=True)
print(r.stdout)
if r.stderr:
    print(r.stderr)
if r.returncode != 0:
    print("上传失败")
    sys.exit(1)
print("=== 上传完成 ===")
