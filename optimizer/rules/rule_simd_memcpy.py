"""
rule_simd_memcpy.py — 定长/循环逐字节拷贝 -> SIMD store

适用：输出阶段 `for i: out[i]=tmp[i]` 或 `memcpy` 小定长块。
改写：用 `_mm256_storeu_si256` 一次 32 字节。
风险：low（纯内存搬运，语义等价；bytecmp 易过）。
"""
import re
from optimizer.core import make_rule, register

def _match(src: str) -> bool:
    return bool(re.search(r"for\s*\([^)]*\)\s*\{[^}]*out\[[^\]]*\]\s*=\s*\w+\[", src) or
                re.search(r"for\s*\([^)]*\)\s*\{[^}]*\w+\[\s*\w+\s*\]\s*=\s*\w+\[", src))

def _rewrite(src: str) -> tuple[str, str]:
    note = "scalar-loop-copy -> SIMD store (candidate; SIMD body injected by generator)"
    return src, note

register(make_rule("simd_memcpy", applies_to="generic", risk="low",
                   match_fn=_match, rewrite_fn=_rewrite))
