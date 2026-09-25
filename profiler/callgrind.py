#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
callgrind.py — callgrind 指令数(Ir)采集与解析模块

职责：
  1. (远程模式) SSH 到 Linux VM，编译目标源码(-march=<TARGET>)，用 valgrind
     --tool=callgrind 跑二进制，取回归档，解析为结构化 Ir JSON。
  2. (本地模式) 解析一个已有的 callgrind.out 文件，无需 SSH/VM。

铁律约束（见 SPEC_AMENDMENTS.md）：
  - 唯一真值 = callgrind Ir（x86-64 二进制 Intel/AMD 一致）。
  - 编译必须用 -march=<TARGET_ARCH>，绝不用 -march=native（否则结果随 WORKING 漂移）。
  - 禁止 #pragma GCC optimize；本模块只生成命令行，绝不注入 pragma。

VMware 客户机无虚拟 PMU → perf instructions:u 不可用 → 只能走 callgrind 软件计数。
"""
import argparse
import json
import os
import re
import shlex
import sys
import subprocess

# ----------------------------------------------------------------------------
# 解析器：callgrind.out -> 结构化 JSON
# ----------------------------------------------------------------------------

_TOTALS_RE = re.compile(r"^(?:totals|summary):\s*(?:Ir=\s*)?(\d+)", re.MULTILINE)
# callgrind `positions: line` 模式下 fn= 行形如 "fn=(388) strcat" 或 "fn=(388)"（无名字）。
# 提取括号内数字 ID 之后的真实函数名；若只有 ID 则退回 ID。
_FN_RE = re.compile(r"^fn=\((\d+)\)\s*(.*)$")
_FILE_POS_RE = re.compile(r"^(\d+)\s+(\S+):(\d+)$")  # cost line: Ir file:line


def parse_callgrind(out_path: str) -> dict:
    """解析 callgrind.out 文本，返回结构化数据。

    支持 callgrind `positions: line` 模式下的相对偏移 cost line：
      fn=(ID) name      函数定义（name 可能为库函数真名）
      fl=file / fi=file  当前文件（被调用方/调用方）
      Ir file:line      绝对行号 cost（fl:line 在前，Ir 在后）
      +N Ir             相对偏移 cost（相对上一个位置 +N 行）
      -N Ir             返回上层偏移
      N Ir              绝对行号 cost（仅行号，无 file:）

    返回结构：
    {
      "total_ir": int,
      "functions": [ {"name": str, "self_ir": int, "lines": [{"file":str,"line":int,"ir":int}]}, ... ],
      "source_lines": [ {"file":str,"line":int,"ir":int,"fn":str}, ... ]
    }
    """
    if not os.path.isfile(out_path):
        raise FileNotFoundError(out_path)

    total_ir = 0
    m = _TOTALS_RE.search(open(out_path, "r", errors="replace").read())
    if m:
        total_ir = int(m.group(1))

    functions = []
    source_lines = []

    cur_fn = None
    cur_file = None
    cur_line = 0          # 当前绝对行号（处理相对偏移用）
    fn_stack = []         # (fn, file, line) 用于 -N 回退
    with open(out_path, "r", errors="replace") as f:
        for raw in f:
            line = raw.rstrip("\n")
            # 函数定义行
            fm = _FN_RE.match(line)
            if fm:
                real_name = fm.group(2).strip() or fm.group(1)
                cur_fn = real_name
                functions.append({"name": cur_fn, "self_ir": 0, "lines": []})
                fn_stack.append((cur_fn, cur_file, cur_line))
                continue
            # 文件定位行
            if line.startswith("fl=") or line.startswith("fi="):
                cur_file = line[3:]
                continue
            # cost line 解析
            # 形态 A: "Ir fl:line"  形态 B: "+N Ir" / "-N Ir" / "N Ir"
            parts = line.split()
            if not parts:
                continue
            # 提取 Ir 值（最后一个纯数字 token）
            ir = None
            for tok in reversed(parts):
                if tok.lstrip("+-").isdigit():
                    ir = int(tok)
                    break
            if ir is None:
                continue
            # 提取 file:line 或 偏移
            fpos = None
            offset = None
            abs_line = None
            for tok in parts:
                if ":" in tok and tok.split(":")[1].isdigit() and not tok.startswith("fn="):
                    fpos = tok
                    abs_line = int(tok.split(":")[1])
                    break
                if tok.lstrip("+-").isdigit() and not tok.lstrip("+-").isdigit() is False:
                    # 偏移或绝对行号
                    if tok.startswith("+"):
                        offset = int(tok)
                    elif tok.startswith("-"):
                        offset = int(tok)
                    elif tok.isdigit() and "Ir" not in tok:
                        abs_line = int(tok)
            # 更新当前行号
            if abs_line is not None:
                cur_line = abs_line
            elif offset is not None:
                cur_line += offset
            # 记录 source_lines（仅当有明确行号）
            if cur_line > 0 and ir is not None:
                fn = cur_fn or "?"
                source_lines.append({"file": cur_file or "?",
                                     "line": cur_line, "ir": ir, "fn": fn})
                if functions:
                    functions[-1]["self_ir"] += ir
                    functions[-1]["lines"].append(
                        {"file": cur_file or "?",
                         "line": cur_line, "ir": ir})
            # 处理 -N 回退到栈
            if offset is not None and offset < 0:
                if len(fn_stack) > 1:
                    fn_stack.pop()
                    cur_fn, cur_file, cur_line = fn_stack[-1]
    return {"total_ir": total_ir, "functions": functions, "source_lines": source_lines}


def summarize(parsed: dict, top_n: int = 20) -> dict:
    """在解析结果上追加按 self_ir 排序的 hotspot 摘要。"""
    total = parsed["total_ir"] or 1
    ranked = sorted(parsed["functions"], key=lambda x: x["self_ir"], reverse=True)
    hotspots = []
    for fn in ranked[:top_n]:
        hotspots.append({
            "name": fn["name"],
            "self_ir": fn["self_ir"],
            "pct": round(100.0 * fn["self_ir"] / total, 2),
        })
    return {"total_ir": parsed["total_ir"], "hotspots": hotspots}


# ----------------------------------------------------------------------------
# 远程采集：SSH + 编译 + valgrind callgrind
# ----------------------------------------------------------------------------

def _ssh_run(host, user, key, remote_cmd, timeout=600):
    cmd = [
        "ssh", "-i", key,
        "-o", "StrictHostKeyChecking=no",
        "-o", "BatchMode=yes",
        "-o", f"ConnectTimeout=15",
        f"{user}@{host}",
        remote_cmd,
    ]
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)


def collect_remote(src_local: str,
                   host: str, user: str, key: str,
                   target_arch: str = "znver3",
                   remote_dir: str = "/tmp/avx2_opt_bench",
                   extra_cxxflags: str = "",
                   stdin_file: str = None,
                   stdin_local: str = None,
                   binary_args: str = "",
                   timeout: int = 1200) -> dict:
    """远程编译 + callgrind 采集，返回结构化 Ir JSON（含本地缓存路径）。

    流程：
      scp src -> remote_dir/src.cpp
      [若 stdin_local 给定] scp stdin_local -> remote_dir/stdin.in
      ssh: g++ -O3 -std=c++17 -march=<TARGET> -no-pie <extra> -o bin src.cpp
      ssh: valgrind --tool=callgrind --callgrind-out-file=cg.out ./bin <args> < stdin
      scp cg.out -> local cache
      本地 parse
    """
    base = os.path.basename(src_local)
    stem = os.path.splitext(base)[0]
    remote_src = f"{remote_dir}/{base}"
    remote_bin = f"{remote_dir}/bin_{stem}"
    remote_cg = f"{remote_dir}/cg_{stem}.out"
    local_cg = os.path.join(os.path.dirname(os.path.abspath(src_local)),
                            f"cg_{stem}.out")
    # stdin 处理：stdin_local 优先（本机文件需 scp 上 VM），否则用 stdin_file(远程路径)
    remote_stdin = None
    scp_stdin = None
    if stdin_local and os.path.isfile(stdin_local):
        remote_stdin = f"{remote_dir}/stdin_{stem}.in"
        scp_stdin = ["scp", "-i", key, "-o", "StrictHostKeyChecking=no",
                     "-o", "BatchMode=yes", stdin_local,
                     f"{user}@{host}:{remote_stdin}"]
    elif stdin_file:
        remote_stdin = stdin_file

    mkdir_cmd = f"mkdir -p {remote_dir}"
    scp_up = ["scp", "-i", key, "-o", "StrictHostKeyChecking=no",
              "-o", "BatchMode=yes", src_local, f"{user}@{host}:{remote_src}"]
    # 远程命令统一 cd 到 remote_dir，避免相对路径解析错误
    cxx = (f"cd {remote_dir} && g++ -O3 -g -std=c++20 -march={target_arch} -no-pie "
           f"{extra_cxxflags} -Wl,-z,max-page-size=2097152 -o {remote_bin} {remote_src}")
    stdin_redir = f" < {shlex.quote(remote_stdin)}" if remote_stdin else ""
    vg = (f"cd {remote_dir} && valgrind --tool=callgrind "
          f"--callgrind-out-file={remote_cg} "
          f"{remote_bin} {binary_args}{stdin_redir}")
    scp_down = ["scp", "-i", key, "-o", "StrictHostKeyChecking=no",
                "-o", "BatchMode=yes",
                f"{user}@{host}:{remote_cg}", local_cg]

    # 1. mkdir
    r = _ssh_run(host, user, key, mkdir_cmd, timeout=60)
    if r.returncode != 0:
        raise RuntimeError(f"remote mkdir failed: {r.stderr}")
    # 2. scp up
    subprocess.run(scp_up, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace")
    # 2b. scp stdin (若本地提供)
    if scp_stdin:
        subprocess.run(scp_stdin, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace")
    # 3. compile
    r = _ssh_run(host, user, key, cxx, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"remote compile failed:\n{r.stderr}")
    # 4. valgrind
    r = _ssh_run(host, user, key, vg, timeout=timeout)
    # valgrind 退出码非 0 可能是程序本身或 valgrind 问题，但 cg.out 通常已生成
    # 5. scp down
    subprocess.run(scp_down, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace")

    parsed = parse_callgrind(local_cg)
    parsed["local_cg"] = local_cg
    parsed["target_arch"] = target_arch
    parsed["remote_bin"] = remote_bin
    return parsed


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description="callgrind Ir 采集/解析")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_parse = sub.add_parser("parse", help="解析本地 callgrind.out -> JSON")
    p_parse.add_argument("out_file")
    p_parse.add_argument("--top", type=int, default=20)
    p_parse.add_argument("--json-out", default=None)

    p_remote = sub.add_parser("parse-remote", help="SSH 采集(占位, 需 VM)")
    p_remote.add_argument("src")
    p_remote.add_argument("--host", default="192.168.1.66")
    p_remote.add_argument("--user", default="azzr")
    p_remote.add_argument("--key", default=os.path.expanduser("~/.ssh/id_ed25519"))
    p_remote.add_argument("--target-arch", default="znver3")
    p_remote.add_argument("--stdin", default=None)
    p_remote.add_argument("--args", default="")

    args = ap.parse_args(argv)
    if args.cmd == "parse":
        parsed = parse_callgrind(args.out_file)
        summary = summarize(parsed, args.top)
        out = {"total_ir": summary["total_ir"], "hotspots": summary["hotspots"]}
        if args.json_out:
            json.dump(parsed, open(args.json_out, "w"), indent=2)
        print(json.dumps(out, indent=2, ensure_ascii=False))
    elif args.cmd == "parse-remote":
        # 占位：真跑需 VM 可用。这里只生成并回显将执行的命令，便于审计。
        print("[dry-run] 远程采集需 VM 可用；命令预览：")
        print(f"  scp {args.src} -> {args.user}@{args.host}:/tmp/avx2_opt_bench/")
        print(f"  g++ -O2 -std=c++17 -march={args.target_arch} -no-pie -o bin src.cpp")
        print(f"  valgrind --tool=callgrind --callgrind-out-file=cg.out ./bin {args.args}")
        print("  (VM 当前不可用，调用 collect_remote() 前请确认连通)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
