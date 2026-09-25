"""optimizer/ingest_candidates.py — 把线上 LLM 回传的规则候选 JSON 落地为 rule_*.py。

配合 RULE_CANDIDATES_REQUEST.md 使用：
  线上 LLM 按文档中的 JSON schema 产出候选 -> 本脚本读 JSON -> 在 optimizer/rules/
  下生成 rule_<name>.py，可被 load_builtin_rules() 自动加载。

安全模型：
  - 本脚本只【写文件】，绝不 exec/eval LLM 代码。
  - 生成的 .py 在被 load_builtin_rules() import 时才执行 match/rewrite；
    而 search 阶段有 bytecmp（正确性闸门）+ callgrind Ir 真值（收口），
    数值错误 / Ir 退化的候选绝不会进入最终产物。
  - match_code 仅做基本危险 token 检查（禁 import/exec/eval/os./subprocess 等），
    因它会被执行；old_block/new_block 是字符串数据（repr 写入，不执行），不限制 intrinsics。

用法：
  python optimizer/ingest_candidates.py <candidates.json> [--out-dir optimizer/rules]
"""
from __future__ import annotations
import json
import sys
import os
import re

REQUIRED = ["name", "applies_to", "risk", "match_code", "old_block", "new_block"]
RISKS = {"low", "mid", "high"}
# 仅针对会被执行的 match_code 做检查；intrinsics（__m256i 等）不在禁止列表
_FORBIDDEN_IN_MATCH = ["import ", "exec(", "eval(", "os.", "subprocess", "sys.",
                       "__import__", "__subclasses__", "__builtins__", "open("]


def _sanitize_match(code: str) -> str:
    for bad in _FORBIDDEN_IN_MATCH:
        if bad in code:
            raise ValueError(f"match_code 含禁用 token: {bad!r}（match 不应 import/exec/open 等）")
    return code


def ingest(json_path: str, out_dir: str | None = None) -> list:
    if out_dir is None:
        out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "optimizer", "rules")
    os.makedirs(out_dir, exist_ok=True)
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    cands = data.get("candidates", [])
    written = []
    for c in cands:
        missing = [k for k in REQUIRED if k not in c]
        if missing:
            print(f"[ingest] 跳过 {c.get('name', '?')}: 缺字段 {missing}")
            continue
        name = c["name"]
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name):
            print(f"[ingest] 跳过非法规则名: {name!r}")
            continue
        risk = c["risk"] if c["risk"] in RISKS else "mid"
        try:
            match_code = _sanitize_match(c["match_code"].strip())
        except ValueError as e:
            print(f"[ingest] 跳过 {name}: {e}")
            continue
        old_block = c["old_block"]
        new_block = c["new_block"]
        fn = os.path.join(out_dir, f"rule_{name}.py")
        tpl = (
            f"# rule_{name}.py — 由 ingest_candidates.py 从 LLM 候选自动生成\n"
            f"# applies_to={c.get('applies_to', 'generic')} risk={risk}\n"
            f"# ir_mechanism: {c.get('ir_mechanism', '')}\n"
            f"# illustration: {c.get('illustration', '')}\n"
            f"from optimizer.core import make_rule, register\n\n"
            f"def _match(src: str) -> bool:\n"
            f"    {match_code}\n\n"
            f"def _rewrite(src: str):\n"
            f"    old = {old_block!r}\n"
            f"    new = {new_block!r}\n"
            f"    if old in src:\n"
            f"        return src.replace(old, new), \"{name}\"\n"
            f"    return src, \"(pattern 未匹配)\"\n\n"
            f"register(make_rule(\"{name}\", applies_to=\"{c.get('applies_to', 'generic')}\", "
            f"risk=\"{risk}\",\n"
            f"                   match_fn=_match, rewrite_fn=_rewrite))\n"
        )
        with open(fn, "w", encoding="utf-8") as f:
            f.write(tpl)
        written.append(fn)
        print(f"[ingest] 写 {fn}")
    return written


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python optimizer/ingest_candidates.py <candidates.json> [--out-dir DIR]")
        sys.exit(1)
    out = None
    args = sys.argv[1:]
    if "--out-dir" in args:
        i = args.index("--out-dir")
        out = args[i + 1]
    ingest(args[0], out)
