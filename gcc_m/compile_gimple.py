#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
S1 — compile_gimple（编译为 GIMPLE）

独立可单调用步骤：把 C/C++ 源码交给定制 GCC（带 -fo3-pre-expand 的 xg++），
产出 GIMPLE IR dump 和/或预展开 C++20 源码。

本脚本不要求本地有编译好的 xg++：它生成可在 VM 上执行的命令（或经 SSH 远程执行）。
设计目标：每个步骤都能单独调用、输入输出文件明确、可被子代理并行处理。

用法：
  python3 compile_gimple.py --src src.cpp --out-dir work/ --mode gimple
  python3 compile_gimple.py --src src.cpp --out-dir work/ --mode pre  # 预展开 C++20
  python3 compile_gimple.py --src src.cpp --out-dir work/ --mode both \
        --ssh azzr@192.168.1.66 --remote-dir /home/azzr/gccg

--mode:
  gimple : 仅 GIMPLE dump（-fdump-tree-all-raw，含每个 pass 后的 .tu/.gimple 文件）
  pre    : 仅预展开 C++20（-fo3-pre-expand -S → *.pre.cpp）
  both   : 两者都做

注意：本地 D:\\gcc modifield 是 gcc-11.4.0 源码树，未在本 Windows build。
VM 上有编译好的 xg++（路径见下）。VM 不可用时，本脚本输出"应在 VM 上执行的命令"并退出 0（dry-run）。
"""
import argparse
import json
import os
import sys
import subprocess
import datetime

# ---- 配置（与 SPEC_AMENDMENTS A2.1 一致）----
VM_XGPP = "/home/azzr/gcc-work/build/gcc/xg++"
VM_CC1PLUS_DIR = "/home/azzr/gcc-work/build/gcc/"
SYS_GPP = "/usr/bin/g++"  # VM 上用于收口编译预展开 cpp

def log(msg):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}][S1-compile_gimple] {msg}", flush=True)

def build_local_cmd(src, out_dir, mode, target_arch):
    """生成本地/VM 上执行的 gcc 命令（字符串列表）。"""
    base = ["xg++", f"-march={target_arch}", "-O3", "-fo3-pre-expand"]
    cmds = []
    stem = os.path.splitext(os.path.basename(src))[0]
    if mode in ("gimple", "both"):
        # GIMPLE dump：每个 pass 后 dump 原始 GIMPLE
        dumpdir = os.path.join(out_dir, "gimple_dump")
        cmds.append(base + [
            f"-fdump-tree-all-raw", f"-dumpdir={dumpdir}/",
            "-c", src, "-o", os.path.join(out_dir, stem + ".o"),
        ])
    if mode in ("pre", "both"):
        # 预展开 C++20：emit_all 输出到 .pre.cpp
        out_cpp = os.path.join(out_dir, stem + ".pre.cpp")
        cmds.append(base + ["-S", src, "-o", out_cpp])
    return cmds

def run_remote(ssh_spec, remote_dir, src_name, cmds):
    """通过 SSH 在 VM 上执行命令。返回 (ok, detail)。"""
    import paramiko
    user_host, key = ssh_spec.split("@", 1)[0] + "@" + ssh_spec.split("@", 1)[1], None
    # ssh_spec 形如 azzr@192.168.1.66；key 走默认 ~/.ssh
    try:
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        client.connect(ssh_spec, username=ssh_spec.split("@")[0],
                       key_filename=os.path.expanduser("~/.ssh/id_ed25519"), timeout=30)
        # 上传源文件
        sftp = client.open_sftp()
        remote_src = remote_dir + "/" + src_name
        sftp.put(src_name, remote_src)
        sftp.close()
        results = []
        for c in cmds:
            # 在远程用 xg++ 需 -B 指定 cc1plus 目录
            rc = c.copy()
            if rc[0] == "xg++":
                rc = ["xg++", "-B", VM_CC1PLUS_DIR] + rc[1:]
            cmdline = "cd " + remote_dir + " && " + " ".join(rc)
            log("REMOTE: " + cmdline)
            stdin, stdout, stderr = client.exec_command(cmdline, timeout=600)
            out = stdout.read().decode(errors="replace")
            err = stderr.read().decode(errors="replace")
            results.append({"cmd": cmdline, "stdout": out, "stderr": err})
        client.close()
        return True, results
    except Exception as e:
        return False, str(e)

def main():
    ap = argparse.ArgumentParser(description="S1 compile_gimple")
    ap.add_argument("--src", required=True, help="源 c/cpp 文件")
    ap.add_argument("--out-dir", default="work", help="输出目录")
    ap.add_argument("--mode", choices=["gimple", "pre", "both"], default="pre")
    ap.add_argument("--target-arch", default="znver3",
                    help="TARGET ISA 对应的 -march（门控，见 SPEC_AMENDMENTS A1.1）")
    ap.add_argument("--ssh", default=None, help="SSH 目标，如 azzr@192.168.1.66；不填=本地 dry-run")
    ap.add_argument("--remote-dir", default="/home/azzr/gccg", help="VM 工作目录")
    args = ap.parse_args()

    if not os.path.exists(args.src):
        log(f"ERROR: src not found: {args.src}")
        return 2
    os.makedirs(args.out_dir, exist_ok=True)

    cmds = build_local_cmd(args.src, args.out_dir, args.mode, args.target_arch)
    report = {
        "step": "S1-compile_gimple",
        "src": os.path.abspath(args.src),
        "mode": args.mode,
        "target_arch": args.target_arch,
        "commands": cmds,
        "executed": False,
        "outputs": [],
    }

    if args.ssh:
        ok, detail = run_remote(args.ssh, args.remote_dir, os.path.basename(args.src), cmds)
        report["executed"] = ok
        report["remote_detail"] = detail
        if not ok:
            log(f"REMOTE FAILED: {detail}")
            with open(os.path.join(args.out_dir, "s1_report.json"), "w") as f:
                json.dump(report, f, indent=2)
            return 1
    else:
        log("No --ssh given → DRY-RUN (本地无编译好的 xg++)。以下命令应在 VM 上执行：")
        for c in cmds:
            log("  " + " ".join(c))
        log("（VM 不可用期间，请等 VM 恢复后加 --ssh 重跑；或手工在 VM 执行上述命令）")

    # 预期产物
    stem = os.path.splitext(os.path.basename(args.src))[0]
    if args.mode in ("pre", "both"):
        report["outputs"].append(os.path.join(args.out_dir, stem + ".pre.cpp"))
    if args.mode in ("gimple", "both"):
        report["outputs"].append(os.path.join(args.out_dir, "gimple_dump/"))

    with open(os.path.join(args.out_dir, "s1_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    log(f"report written: {os.path.join(args.out_dir, 's1_report.json')}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
