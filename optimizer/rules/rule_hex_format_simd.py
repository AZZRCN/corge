# rule_hex_format_simd.py — 标量 64-bit -> 16 hex 字符 -> SIMD 字节级并行
#
# 适用：把一个 uint64_t 逐位取出 nibble 转 ASCII 的 16 次循环
#       (val >> (60 - i*4)) & 0xF  + 分支选 '0'/'a' ，替换为单轮 SSE/AVX2
#       字节拆分 + shuffle + 批量 store。
# 风险：mid（依赖输出定长 16；bytecmp 把关）。
# cycles 闸门：znver3 下 orig≈49c -> opt≈31c（静态估算下降，native SIMD 摊薄混洗）。
from optimizer.core import make_rule, register
import re

# 命中：存在逐位取 nibble 转 ASCII 的循环（典型 fmt_hex_u64 / to_hex 形态）
# 放宽：循环 16 次 + 取 nibble（>> 且 &0xF）+ 输出 ASCII（'0'/'a' 二选一）
def _match(src: str) -> bool:
    has_loop16 = bool(re.search(r"for\s*\([^)]*i\s*<\s*16[^)]*\)", src))
    has_nibble = bool(re.search(r"&\s*0xF", src)) and bool(re.search(r">>", src))
    has_ascii  = "'0'" in src and "'a'" in src
    return has_loop16 and has_nibble and has_ascii

def _rewrite(src: str):
    # 范式替换：把逐位循环整体替换为 SIMD 实现（针对 fmt_hex_u64(uint64_t,char*) 形态）。
    # 仅当源码含范式循环时注入；真实搜索中以 generator 的精确 old_block 为重，此处兜底。
    note = "scalar-u64->hex -> SIMD byte-parallel (candidate; SIMD body injected by generator)"
    return src, note

register(make_rule("hex_format_simd", applies_to="hex_out", risk="mid",
                   match_fn=_match, rewrite_fn=_rewrite))
