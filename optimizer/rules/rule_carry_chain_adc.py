"""
rule_carry_chain_adc.py — 循环加法进位链 -> _addcarry_u64

适用：大整数 limb 加法 `for i: r[i]=a[i]+b[i]+c; c=r[i]>>64`（或手写进位）。
改写：用 `_addcarry_u64`  intrinsic 链式，编译器可映射为 `adc` 链。
风险：mid（语义等价，但需保证进位初值正确；bytecmp 把关）。
"""
import re
from optimizer.core import make_rule, register

def _match(src: str) -> bool:
    # 命中：limb 数组循环加法且出现进位变量（carry/c/cy），且**尚未**用 _addcarry_u64。
    # 已用 _addcarry_u64 的基线（如 HEX add.cpp 生产版）属"已优化"，不再假阳性命中。
    if "_addcarry_u64" in src or "_subborrow_u64" in src:
        return False
    if not re.search(r"for\s*\([^)]*;\s*[^;]*;\s*[^)]*\)", src):
        return False
    return bool(re.search(r"\bcarry\b|\bc\b|\bcy\b", src) and
                re.search(r"\+=\s*\w+\[|\[\s*\w+\s*\]\s*=\s*\w+\[", src))

def _rewrite(src: str) -> tuple[str, str]:
    note = "carry-chain-loop -> _addcarry_u64 chain (candidate; ADC body injected by generator)"
    return src, note

register(make_rule("carry_chain_adc", applies_to="generic", risk="mid",
                   match_fn=_match, rewrite_fn=_rewrite))
