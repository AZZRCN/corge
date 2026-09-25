"""
optimizer/core.py — 优化器规则引擎核心

设计铁律（见 SPEC_AMENDMENTS.md）：
- 唯一真值 = callgrind Ir（由 profiler 提供反馈）。
- 绝不生成 `#pragma GCC optimize`（LC CE）。允许 `#pragma GCC target`。
- 规则只产出"候选变体"，正确性由 profiler.gate 的 bytecmp 把关，Ir 由 callgrind 把关。
- 规则是**纯函数式改写**：输入源码字符串 -> 输出 (新源码, 期望收益标签, 风险等级)。
  不保证正确，只保证"可被测"。search.py 用实测收敛。

Rule 接口：
  name        : 规则唯一名
  applies_to  : 适用目标 hint（'hex_add'/'dec_add'/'generic'...），用于粗筛
  risk        : 'low' | 'mid' | 'high'（影响 search 阶段的接受阈值）
  match(src)  -> bool          : 源码是否含有可改写特征
  rewrite(src)-> (new_src, note) : 产出候选；note 描述改了什么
"""

from __future__ import annotations
import re
import importlib
import pkgutil
import os
from dataclasses import dataclass, field
from typing import Callable, List, Tuple, Optional


@dataclass
class Rule:
    name: str
    applies_to: str = "generic"
    risk: str = "mid"  # low | mid | high
    _match: Callable[[str], bool] = None
    _rewrite: Callable[[str], Tuple[str, str]] = None

    def match(self, src: str) -> bool:
        return self._match(src) if self._match else False

    def rewrite(self, src: str) -> Tuple[str, str]:
        if not self._rewrite:
            return src, "(no-op)"
        return self._rewrite(src)


# ---------------------------------------------------------------------------
# 规则注册表
# ---------------------------------------------------------------------------
_REGISTRY: dict[str, Rule] = {}


def register(rule: Rule) -> Rule:
    _REGISTRY[rule.name] = rule
    return rule


def all_rules() -> List[Rule]:
    return list(_REGISTRY.values())


def rules_for(target_hint: str) -> List[Rule]:
    """粗筛：generic 规则永远候选；匹配 applies_to 的优先。"""
    out = []
    for r in _REGISTRY.values():
        if r.applies_to == target_hint or r.applies_to == "generic":
            out.append(r)
    return out


def load_builtin_rules(pkg_dir: Optional[str] = None) -> int:
    """从 rules/ 目录动态加载所有 rule_*.py 模块，自动注册。返回加载条数。"""
    if pkg_dir is None:
        pkg_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rules")
    if not os.path.isdir(pkg_dir):
        return 0
    n = 0
    for fn in sorted(os.listdir(pkg_dir)):
        if fn.startswith("rule_") and fn.endswith(".py"):
            modpath = os.path.join(pkg_dir, fn)
            try:
                import importlib.util
                spec = importlib.util.spec_from_file_location("optrule_" + fn[:-3], modpath)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                n += 1
            except Exception as e:  # 单规则加载失败不连坐
                print(f"[core] 规则加载失败 {fn}: {e}")
    return n


# ---------------------------------------------------------------------------
# 辅助：常见源码特征探测器（供规则 match 复用）
# ---------------------------------------------------------------------------
def has_loop_var(src: str, var: str) -> bool:
    return re.search(r"\bfor\s*\([^)]*\b" + re.escape(var) + r"\b", src) is not None


def count_occurrences(src: str, pat: str) -> int:
    return len(re.findall(pat, src))


def fn_contains(src: str, fn_name: str, needle: str) -> bool:
    """在 fn_name 函数体内查找 needle（粗略：从 'fn_name(' 到下一个顶层 '}'）。"""
    m = re.search(r"\b" + re.escape(fn_name) + r"\s*\([^)]*\)\s*\{", src)
    if not m:
        return False
    start = m.end()
    depth = 1
    i = start
    while i < len(src) and depth > 0:
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
        i += 1
    body = src[start:i]
    return needle in body


# 暴露给规则模块使用的便捷构造器
def make_rule(name, applies_to="generic", risk="mid",
              match_fn=None, rewrite_fn=None) -> Rule:
    return Rule(name=name, applies_to=applies_to, risk=risk,
                _match=match_fn, _rewrite=rewrite_fn)
