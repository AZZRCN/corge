#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
hotspot.py — 基于 callgrind 解析结果的 hotspot 排序

输入：callgrind.parse_callgrind() 的返回值（dict）
输出：按 self_ir 降序排列的函数/源码行热点表，含占比。
"""
import sys
from callgrind import parse_callgrind, summarize


def rank_functions(parsed: dict, top_n: int = 30) -> list:
    total = parsed.get("total_ir", 0) or 1
    fns = parsed.get("functions", [])
    ranked = sorted(fns, key=lambda x: x.get("self_ir", 0), reverse=True)
    out = []
    for fn in ranked[:top_n]:
        out.append({
            "name": fn["name"],
            "self_ir": fn["self_ir"],
            "pct": round(100.0 * fn["self_ir"] / total, 2),
            "n_lines": len(fn.get("lines", [])),
        })
    return out


def rank_lines(parsed: dict, top_n: int = 30) -> list:
    total = parsed.get("total_ir", 0) or 1
    lines = parsed.get("source_lines", [])
    ranked = sorted(lines, key=lambda x: x.get("ir", 0), reverse=True)
    out = []
    for ln in ranked[:top_n]:
        out.append({
            "file": ln["file"],
            "line": ln["line"],
            "ir": ln["ir"],
            "pct": round(100.0 * ln["ir"] / total, 2),
            "fn": ln.get("fn", "??"),
        })
    return out


def report(parsed: dict, top_n: int = 20) -> dict:
    return {
        "total_ir": parsed.get("total_ir", 0),
        "top_functions": rank_functions(parsed, top_n),
        "top_lines": rank_lines(parsed, top_n),
    }


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="hotspot 排序")
    ap.add_argument("callgrind_out")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args(argv)
    parsed = parse_callgrind(a.callgrind_out)
    rep = report(parsed, a.top)
    if a.json_out:
        import json as _j
        _j.dump(rep, open(a.json_out, "w"), indent=2)
    print(_j.dumps(rep, indent=2, ensure_ascii=False) if False else
          __import__("json").dumps(rep, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
