#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
S3 — decompile（GIMPLE → C++20 反编译）

独立可单调用步骤：调用定制 GCC 的 -fo3-pre-expand 把源码回译为合法 C++20
（gimple_to_cpp_emit_all 输出，跳过 RTL）。产出的 *.pre.cpp 可用系统 g++ -O2 重编。

本脚本封装：① 触发 xg++ 产出 pre.cpp（需 VM，或 dry-run）；② 收口编译验证（可选，需 g++）；
③ 功能对拍（可选，需 ref 程序与测试用例）。

注意：decompile 与 S1 的 --mode pre 实质相同，但 S3 额外承担"回译产物验收"职责，
故独立成步骤，便于子代理并行时明确责任边界（S3 = 反编译 + 验收）。

用法：
  # 触发反编译（VM 上）
  python3 decompile.py --src src.cpp --out-dir work/ --ssh azzr@192.168.1.66
  # 仅本地验收已有 pre.cpp（不需 GCC/VM）
  python3 decompile.py --pre work/src.pre.cpp --verify-only \
        --ref ref_bin --tests cases/ --out work/s3_verify.json
"""
import argparse
import json
import os
import sys
import datetime
import subprocess

VM_XGPP = "/home/azzr/gcc-work/build/gcc/xg++"
VM_CC1PLUS_DIR = "/home/azzr/gcc-work/build/gcc/"
SYS_GPP = "/usr/bin/g++"

def log(msg):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}][S3-decompile] {msg}", flush=True)

def trigger_remote(src, out_dir, ssh_spec, remote_dir, target_arch):
    """SSH 触发 xg++ 反编译并取回 pre.cpp。"""
    import paramiko
    try:
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        client.connect(ssh_spec, username=ssh_spec.split("@")[0],
                       key_filename=os.path.expanduser("~/.ssh/id_ed25519"), timeout=30)
        sftp = client.open_sftp()
        stem = os.path.splitext(os.path.basename(src))[0]
        remote_src = remote_dir + "/" + os.path.basename(src)
        sftp.put(src, remote_src)
        out_cpp = remote_dir + "/" + stem + ".pre.cpp"
        cmd = (f"cd {remote_dir} && {VM_XGPP} -B {VM_CC1PLUS_DIR} "
               f"-O3 -march={target_arch} -fo3-pre-expand -S {remote_src} -o {out_cpp}")
        log("REMOTE: " + cmd)
        stdin, stdout, stderr = client.exec_command(cmd, timeout=600)
        err = stderr.read().decode(errors="replace")
        sftp.get(out_cpp, os.path.join(out_dir, stem + ".pre.cpp"))
        sftp.close()
        client.close()
        return True, err
    except Exception as e:
        return False, str(e)

def verify_local(pre_cpp, ref_bin, tests_dir, out_json, target_arch, sys_gpp="g++"):
    """本地验收：编译 pre.cpp（-O2 -march=TARGET）→ 跑测试 → 与 ref 逐字节比对。
    需要本机有 g++（Windows 上可用 MSYS2/LLVM；VM 上有系统 g++）。"""
    report = {"step": "S3-decompile-verify", "pre": pre_cpp, "cases": [], "failures": 0, "ok": False}
    stem = os.path.splitext(os.path.basename(pre_cpp))[0]
    bin_path = pre_cpp + ".bin"
    compile_cmd = [sys_gpp, "-O2", f"-march={target_arch}", "-std=c++20",
                   pre_cpp, "-o", bin_path]
    log("COMPILE: " + " ".join(compile_cmd))
    r = subprocess.run(compile_cmd, capture_output=True, text=True)
    if r.returncode != 0:
        report["compile_error"] = r.stderr[:2000]
        report["ok"] = False
        with open(out_json, "w") as f: json.dump(report, f, indent=2)
        return report
    # 跑测试
    if os.path.isdir(tests_dir):
        for case in sorted(os.listdir(tests_dir)):
            inp = os.path.join(tests_dir, case)
            if not os.path.isfile(inp): continue
            rc = subprocess.run([bin_path], stdin=open(inp, "rb"),
                                capture_output=True)
            rr = subprocess.run([ref_bin], stdin=open(inp, "rb"),
                                capture_output=True)
            same = rc.stdout == rr.stdout and rc.returncode == rr.returncode
            report["cases"].append({"case": case, "match": same,
                                    "cand_rc": rc.returncode, "ref_rc": rr.returncode})
            if not same: report["failures"] += 1
    report["ok"] = report["failures"] == 0
    with open(out_json, "w") as f: json.dump(report, f, indent=2)
    log(f"verify done: failures={report['failures']} ok={report['ok']}")
    return report

def main():
    ap = argparse.ArgumentParser(description="S3 decompile")
    ap.add_argument("--src", help="源 c/cpp（触发反编译用）")
    ap.add_argument("--pre", help="已有 pre.cpp（仅验收用）")
    ap.add_argument("--out-dir", default="work")
    ap.add_argument("--ssh", default=None)
    ap.add_argument("--remote-dir", default="/home/azzr/gccg")
    ap.add_argument("--target-arch", default="znver3")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--ref", help="参考程序（对拍用）")
    ap.add_argument("--tests", help="测试用例目录")
    ap.add_argument("--sys-gpp", default="g++")
    ap.add_argument("--out", default=None, help="验收报告路径")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.verify_only and args.pre:
        if not (args.ref and args.tests):
            log("WARN: --verify-only 需要 --ref 与 --tests 才能跑对拍；仅做编译检查。")
        out_json = args.out or os.path.join(args.out_dir, "s3_verify.json")
        verify_local(args.pre, args.ref, args.tests, out_json, args.target_arch, args.sys_gpp)
        return 0

    if not args.src:
        log("ERROR: 需 --src（触发反编译）或 --pre + --verify-only（仅验收）")
        return 2

    if args.ssh:
        ok, detail = trigger_remote(args.src, args.out_dir, args.ssh,
                                    args.remote_dir, args.target_arch)
        if not ok:
            log(f"REMOTE FAILED: {detail}")
            return 1
        pre = os.path.join(args.out_dir, os.path.splitext(os.path.basename(args.src))[0] + ".pre.cpp")
        log(f"pre.cpp fetched: {pre}")
        if args.ref and args.tests:
            out_json = args.out or os.path.join(args.out_dir, "s3_verify.json")
            verify_local(pre, args.ref, args.tests, out_json, args.target_arch, args.sys_gpp)
    else:
        log("No --ssh → DRY-RUN。应在 VM 执行：")
        stem = os.path.splitext(os.path.basename(args.src))[0]
        log(f"  {VM_XGPP} -B {VM_CC1PLUS_DIR} -O3 -march={args.target_arch} "
            f"-fo3-pre-expand -S {args.src} -o {args.out_dir}/{stem}.pre.cpp")
        log("（VM 不可用期间等待恢复；或手工在 VM 执行）")
    return 0

if __name__ == "__main__":
    sys.exit(main())
