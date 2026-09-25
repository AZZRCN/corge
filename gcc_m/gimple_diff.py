#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
S2 — gimple_diff（PASS 间 GIMPLE diff）

独立可单调用步骤：对两个 GIMPLE dump（或任意文本 IR 快照）做结构化 diff，
定位"哪个 pass 改了什么"。纯 Python，本地 Windows 即可运行，不依赖 GCC / VM。

输入：两个目录（各含按 pass 排序的 GIMPLE 快照），或两个具体文件。
输出：diff 报告（JSON + 可读文本）。

GIMPLE dump 命名约定（gcc -fdump-tree-<pass>=<opts> 产出）：
  <stem>.<pass>.gimple / <stem>.<pass>.tu 等。
本脚本按文件名中的 pass 名排序，逐对相邻快照做 diff。

用法：
  python3 gimple_diff.py --a work/gimple_dump --b work/gimple_dump_opt \
        --out work/diff_report.json
  python3 gimple_diff.py --a f1.gimple --b f2.gimple --out work/diff.txt

策略：
  1. 若给目录：列出两目录共有前缀的快照，按 pass 名排序后逐相邻对 diff。
  2. 统计每对的：+行 / -行 / 函数级变化（以 ';; Function' 或 'function ' 切分）。
  3. 标出变化最大的 pass（hotspot pass），辅助定位 O4 pass 效果。

注意：GIMPLE 文本含 SSA 版本号（_1/_2...），同一逻辑在不同 pass 间版本号会漂，
因此本 diff 同时给出"原始文本 diff"与"去除 SSA 序号后的归一化 diff"两版，
归一化版更能反映真实结构变化。
"""
import argparse
import json
import os
import re
import sys
import datetime

def log(msg):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}][S2-gimple_diff] {msg}", flush=True)

SSA_RE = re.compile(r"_(\d+)\b")  # GIMPLE SSA 临时变量 _N

def normalize_ssa(text):
    """去除 SSA 版本号，使同逻辑不同 pass 的快照可比。"""
    return SSA_RE.sub("_N", text)

def list_snapshots(d):
    """列出目录下的 GIMPLE 快照，按 (stem, passname, ext) 解析。"""
    out = {}
    for fn in os.listdir(d):
        if not (fn.endswith(".gimple") or fn.endswith(".tu") or ".gimple." in fn):
            continue
        # 尝试从文件名提取 pass 名：<stem>.<pass>.<ext>
        parts = fn.split(".")
        if len(parts) >= 3:
            stem = parts[0]
            ext = parts[-1]
            passname = ".".join(parts[1:-1])
            out.setdefault(stem, []).append((passname, fn, ext))
    for stem in out:
        out[stem].sort(key=lambda x: x[0])
    return out

def diff_pair(text_a, text_b, normalize=False):
    if normalize:
        text_a, text_b = normalize_ssa(text_a), normalize_ssa(text_b)
    la, lb = text_a.splitlines(), text_b.splitlines()
    # 简单 LCS-free 行级 diff（对称差 + 公共前缀/后缀裁剪）
    # 用 difflib 更稳
    import difflib
    sm = difflib.SequenceMatcher(None, la, lb)
    add = sum(1 for t in sm.get_opcodes() if t[0] in ("insert", "replace"))
    rem = sum(1 for t in sm.get_opcodes() if t[0] in ("delete", "replace"))
    # 函数级变化：以 ';; Function' 或 'function ' 切分块
    funcs_a = re.split(r"(?m)^(?:;;\s*Function|function\s+\S+)", text_a)
    funcs_b = re.split(r"(?m)^(?:;;\s*Function|function\s+\S+)", text_b)
    return {
        "lines_added": add,
        "lines_removed": rem,
        "func_blocks_a": len(funcs_a),
        "func_blocks_b": len(funcs_b),
    }

def count_func_changes(text_a, text_b, normalize=False):
    if normalize:
        text_a, text_b = normalize_ssa(text_a), normalize_ssa(text_b)
    # 提取每个函数名及其体（基于 ';; Function NAME' 标记，gcc dump 常用）
    def funcs(text):
        d = {}
        cur = None
        for line in text.splitlines():
            m = re.match(r";;\s*Function\s+(\S+)", line)
            if m:
                cur = m.group(1)
                d[cur] = []
            elif cur is not None:
                d[cur].append(line)
        return d
    fa, fb = funcs(text_a), funcs(text_b)
    changed = []
    for name in set(fa) | set(fb):
        if fa.get(name) != fb.get(name):
            changed.append(name)
    return changed

def main():
    ap = argparse.ArgumentParser(description="S2 gimple_diff")
    ap.add_argument("--a", required=True, help="目录或文件 A")
    ap.add_argument("--b", required=True, help="目录或文件 B")
    ap.add_argument("--out", default="work/diff_report.json", help="输出报告")
    ap.add_argument("--normalize-ssa", action="store_true", help="去除 SSA 版本号后比较")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    report = {"step": "S2-gimple_diff", "pairs": [], "hotspot_pass": None}

    def read(f):
        with open(f, "r", errors="replace") as fh:
            return fh.read()

    if os.path.isdir(args.a) and os.path.isdir(args.b):
        sa, sb = list_snapshots(args.a), list_snapshots(args.b)
        common_stems = set(sa) & set(sb)
        for stem in sorted(common_stems):
            pa, pb = sa[stem], sb[stem]
            # 按 pass 名对齐
            mapa = {p: f for (p, f, e) in pa}
            mapb = {p: f for (p, f, e) in pb}
            common_passes = [p for p in mapa if p in mapb]
            for p in common_passes:
                ta, tb = read(os.path.join(args.a, mapa[p])), read(os.path.join(args.b, mapb[p]))
                d = diff_pair(ta, tb, args.normalize_ssa)
                d["pass"] = p
                d["funcs_changed"] = count_func_changes(ta, tb, args.normalize_ssa)
                d["file_a"] = mapa[p]
                d["file_b"] = mapb[p]
                report["pairs"].append(d)
                log(f"pass {p}: +{d['lines_added']} -{d['lines_removed']} funcs={len(d['funcs_changed'])}")
    else:
        ta, tb = read(args.a), read(args.b)
        d = diff_pair(ta, tb, args.normalize_ssa)
        d["funcs_changed"] = count_func_changes(ta, tb, args.normalize_ssa)
        d["file_a"], d["file_b"] = args.a, args.b
        report["pairs"].append(d)

    # hotspot pass = 变化行数最多
    if report["pairs"]:
        hp = max(report["pairs"], key=lambda x: x["lines_added"] + x["lines_removed"])
        report["hotspot_pass"] = hp.get("pass")
        report["hotspot_detail"] = {k: hp[k] for k in ("pass", "lines_added", "lines_removed", "funcs_changed") if k in hp}
        log(f"HOTSPOT pass = {report['hotspot_pass']} "
            f"(+{report['hotspot_detail'].get('lines_added')} -{report['hotspot_detail'].get('lines_removed')})")

    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    log(f"report written: {args.out}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
