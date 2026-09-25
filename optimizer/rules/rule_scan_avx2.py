"""
rule_scan_avx2.py — 逐字节扫描分隔符 -> AVX2 32B 批量找分隔符

适用：读取定长/变长 token 流时常见的 `while(*p && *p!='\n') p++` 或
`for(; *p!=' '; ++p)` 标量扫描。
改写：用 `_mm256_loadu_si256` + `==分隔符` 比较 + `movemask` 一次跳 32 字节。
风险：low（纯 I/O 路径，不改语义，bytecmp 易过）。
注意：绝不引入 #pragma GCC optimize；#pragma GCC target 由 generate 阶段统一注入。
"""
import re
from optimizer.core import make_rule, register

SEP_SCAN_PAT = re.compile(
    r"while\s*\([^\n]*?(?:\*\s*\w+\s*!=\s*['\"](.)['\"]|!\s*isspace\s*\([^)]*\))[^\n]*?\)\s*\{?\s*\+\+[^\n]*?\w+\s*;",
    re.S,
)

def _match(src: str) -> bool:
    # 已用 AVX2 扫描（_mm256_loadu_si256 + movemask）的基线属"已优化"，跳过
    if "_mm256_loadu_si256" in src and "movemask" in src:
        return False
    # 匹配典型 "跳过空白/换行" 的标量扫描循环
    if "isspace" in src and ("while" in src or "for" in src):
        return True
    # 匹配 `while (*p && *p != X) ++p` 形态
    return bool(re.search(r"while\s*\([^)]*?\*[^\n]*?!=\s*['\"][^'\"]", src))

def _rewrite(src: str) -> tuple[str, str]:
    # 注：本规则在 search 阶段由 generate 注入 pragma target + 头文件。
    # 这里只做"标记 + 提供 SIMD 版模板函数"，实际替换由 search 在生成候选时
    # 调用 _emit_simd_scanner 注入。规则本身返回带锚点的源码以便 search 定位。
    note = "scalar-sep-scan -> AVX2 32B scanner (candidate; SIMD body injected by generator)"
    # 不在规则里直接重写大段（避免破坏其他逻辑），而是标记为可被 generator 改写。
    # search.py 检测 match=True 后，会调用 core 约定的 SIMD 注入点。
    return src, note

register(make_rule("scan_avx2", applies_to="generic", risk="low",
                   match_fn=_match, rewrite_fn=_rewrite))
