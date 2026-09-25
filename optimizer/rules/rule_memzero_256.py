# rule_memzero_256.py — 由 ingest_candidates.py 从 LLM 候选自动生成
# applies_to=generic risk=low
# ir_mechanism: 4-wide storeu 一次清 32 字节，把 n 次标量 store 折叠成 n/4 次向量 store + 收尾；确定性等价，真降 Ir（store 指令数下降）。
# illustration: 任意定长/循环逐元素清零（uint64_t 数组），如缓冲区初始化/临时数组重置
from optimizer.core import make_rule, register

def _match(src: str) -> bool:
    return 'void zero_arr_u64(uint64_t* a, size_t n)' in src

def _rewrite(src: str):
    old = 'void zero_arr_u64(uint64_t* a, size_t n) {\n    for (size_t i = 0; i < n; ++i) a[i] = 0;\n}'
    new = '#include <immintrin.h>\n#pragma GCC target("avx2,bmi,bmi2,popcnt,lzcnt")\nvoid zero_arr_u64(uint64_t* a, size_t n) {\n    __m256i z = _mm256_setzero_si256();\n    size_t i = 0;\n    for (; i + 4 <= n; i += 4) _mm256_storeu_si256((__m256i*)(a + i), z);\n    for (; i < n; ++i) a[i] = 0;\n}'
    if old in src:
        return src.replace(old, new), "memzero_256"
    return src, "(pattern 未匹配)"

register(make_rule("memzero_256", applies_to="generic", risk="low",
                   match_fn=_match, rewrite_fn=_rewrite))
