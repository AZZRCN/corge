#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gate.py — 正确性闸门（bytecmp）

职责：
  ref 程序与 cand 程序在**同一份输入**上运行，逐字节比对输出。
  任何 Ir 下降若伴随输出不一致 -> 一律判 FAIL。

铁律：优化器的唯一收口是「Ir 下降 AND 输出完全一致」。Ir 降了但输出错了，
      比不优化更糟（提交 LC 直接 WA）。

用法：
  python gate.py --ref-bin REF --cand-bin CAND --input IN [--args ARGS]
                 [--ref-ir IR] [--cand-ir IR] [--report JSON]

输出：{"passed": bool, "failures": int, "total": int, "mismatch_samples":[...]}
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile


def run_binary(bin_path: str, input_path: str, args: str = "") -> bytes:
    # Windows 下二进制可能带 .exe 后缀
    candidates = [bin_path, bin_path + ".exe"]
    real = next((p for p in candidates if os.path.isfile(p)), None)
    if real is None:
        raise FileNotFoundError(bin_path)
    # MinGW/Cygwin 编译的 exe 在 Python 直接 spawn + PIPE 下易崩溃
    # (rc=0xC00000xx)。最稳：通过 bash -c 执行，输出落临时文件再读回。
    import tempfile
    out_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".out").name
    if os.name == "nt":
        bash = shutil.which("bash.exe") or shutil.which("bash")
        if bash:
            # Git Bash 下 MinGW exe 需 Windows 风格绝对路径
            real_win = os.path.abspath(real).replace("/", "\\")
            in_win = os.path.abspath(input_path).replace("/", "\\")
            out_win = out_tmp.replace("/", "\\")
            cmd = [bash, "-c",
                   f'"{real_win}" {args} < "{in_win}" > "{out_win}"']
            r = subprocess.run(cmd, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
            if r.returncode == 0 and os.path.isfile(out_tmp):
                with open(out_tmp, "rb") as f:
                    data = f.read()
                try:
                    os.unlink(out_tmp)
                except OSError:
                    pass
                return data
            # bash wrap 失败则落到下面的临时文件分支
    # 非 Windows / bash 不可用：列表调用 + 临时文件收 stdout（避免 PIPE 崩溃）
    cmd = [os.path.abspath(real)] + (args.split() if args else [])
    si = subprocess.STARTUPINFO()
    si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    si.wShowWindow = subprocess.SW_HIDE
    with open(input_path, "rb") as fin:
        data = fin.read()
    r = subprocess.run(cmd, input=data, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, startupinfo=si)
    return r.stdout


def gate(ref_bin: str, cand_bin: str, input_path: str,
         args: str = "", ref_ir: int = None, cand_ir: int = None,
         max_samples: int = 5) -> dict:
    ref_out = run_binary(ref_bin, input_path, args)
    cand_out = run_binary(cand_bin, input_path, args)

    passed = (ref_out == cand_out)
    result = {
        "passed": passed,
        "failures": 0 if passed else 1,
        "total": 1,
        "ref_bytes": len(ref_out),
        "cand_bytes": len(cand_out),
        "ref_ir": ref_ir,
        "cand_ir": cand_ir,
        "mismatch_samples": [],
    }
    if not passed:
        # 提供前若干字节差异样本，便于定位
        n = min(len(ref_out), len(cand_out), 64)
        diffs = []
        for i in range(n):
            if ref_out[i] != cand_out[i]:
                diffs.append({"pos": i,
                              "ref": ref_out[i], "cand": cand_out[i]})
                if len(diffs) >= max_samples:
                    break
        result["mismatch_samples"] = diffs
        result["ref_head"] = ref_out[:64].hex()
        result["cand_head"] = cand_out[:64].hex()
    # Ir 语义校验：若 cand Ir >= ref Ir 且 passed，仍算 PASS（没变好但没变差）；
    # 若 passed 且 cand Ir < ref Ir -> 真优化；若 not passed -> FAIL（无论 Ir）。
    if passed and ref_ir is not None and cand_ir is not None:
        result["ir_delta"] = cand_ir - ref_ir
        result["ir_pct"] = round(100.0 * (cand_ir - ref_ir) / (ref_ir or 1), 3)
        result["verdict"] = "IMPROVED" if cand_ir < ref_ir else \
                            ("REGRESSED" if cand_ir > ref_ir else "NEUTRAL")
    else:
        result["verdict"] = "FAIL" if not passed else "UNKNOWN"
    return result


def multi_gate(ref_bin, cand_bin, inputs: list, args="",
               ref_ir=None, cand_ir=None) -> dict:
    """对多个输入文件批量闸门，汇总。"""
    agg = {"passed": True, "failures": 0, "total": 0,
           "per_input": [], "ref_ir": ref_ir, "cand_ir": cand_ir,
           "ir_delta": None, "ir_pct": None, "verdict": None}
    for inp in inputs:
        r = gate(ref_bin, cand_bin, inp, args, ref_ir, cand_ir)
        agg["total"] += 1
        if not r["passed"]:
            agg["passed"] = False
            agg["failures"] += 1
        agg["per_input"].append({"input": os.path.basename(inp),
                                  "passed": r["passed"],
                                  "verdict": r.get("verdict")})
    if ref_ir is not None and cand_ir is not None:
        agg["ir_delta"] = cand_ir - ref_ir
        agg["ir_pct"] = round(100.0 * (cand_ir - ref_ir) / (ref_ir or 1), 3)
        if not agg["passed"]:
            agg["verdict"] = "FAIL"
        else:
            agg["verdict"] = "IMPROVED" if cand_ir < ref_ir else \
                             ("REGRESSED" if cand_ir > ref_ir else "NEUTRAL")
    return agg


def main(argv=None):
    ap = argparse.ArgumentParser(description="bytecmp 正确性闸门")
    ap.add_argument("--ref-bin", required=True)
    ap.add_argument("--cand-bin", required=True)
    ap.add_argument("--input", required=True, help="输入文件(或逗号分隔多文件)")
    ap.add_argument("--args", default="")
    ap.add_argument("--ref-ir", type=int, default=None)
    ap.add_argument("--cand-ir", type=int, default=None)
    ap.add_argument("--report", default=None)
    args = ap.parse_args(argv)

    inputs = [s.strip() for s in args.input.split(",") if s.strip()]
    if len(inputs) == 1:
        r = gate(args.ref_bin, args.cand_bin, inputs[0], args.args,
                 args.ref_ir, args.cand_ir)
    else:
        r = multi_gate(args.ref_bin, args.cand_bin, inputs, args.args,
                       args.ref_ir, args.cand_ir)
    if args.report:
        json.dump(r, open(args.report, "w"), indent=2)
    print(json.dumps(r, indent=2, ensure_ascii=False))
    return 0 if r["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
