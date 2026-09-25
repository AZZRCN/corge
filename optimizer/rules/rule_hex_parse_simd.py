"""
rule_hex_parse_simd.py — 标量十六进制解析 -> SIMD 掩码解析

适用：把 hex 字符串按 16 字符一组 load 进 __m128i，用 `PSHUFB` 查表把
ASCII -> nibble，移位拼成 uint64 limb。替代逐字符 `val = val*16 + hex2int(c)`。
风险：mid（依赖输入定长/对齐假设；bytecmp 把关）。
"""
import re
from optimizer.core import make_rule, register

def _match(src: str) -> bool:
    # 命中：存在 hex->int 的标量累积（val = val*16 + ... 或 val<<4 | ...）
    return bool(re.search(r"val\s*=\s*\(?val\s*(?:<<\s*4|\*\s*16)", src) or
                re.search(r"val\s*=\s*val\s*\*\s*16", src) or
                re.search(r"res\s*=\s*\(?res\s*<<\s*4", src))

def _rewrite(src: str) -> tuple[str, str]:
    note = "scalar-hex-parse -> SIMD masked parse (candidate; SIMD body injected by generator)"
    return src, note

register(make_rule("hex_parse_simd", applies_to="hex_add", risk="mid",
                   match_fn=_match, rewrite_fn=_rewrite))
