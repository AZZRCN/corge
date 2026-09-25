# rule_reduce_vec_sum.py — 由 ingest_candidates.py 从 LLM 候选自动生成
# applies_to=generic risk=high
# ir_mechanism: 4-wide __m256i 累加 + 水平归约，把 n/4 次标量 load/add/依赖链折叠成 1 次 per-4 的向量 add；剩余 <4 标量收尾。省循环控制与逐元素加法指令，真降 Ir。
# illustration: 任意对连续 uint64_t 数组求和的朴素 for 循环（数据并行，无进位链依赖），如归约/求 checksum
from optimizer.core import make_rule, register

def _match(src: str) -> bool:
    return 'uint64_t sum_arr_u64(const uint64_t* a, size_t n)' in src

def _rewrite(src: str):
    old = 'uint64_t sum_arr_u64(const uint64_t* a, size_t n) {\n    uint64_t s = 0;\n    for (size_t i = 0; i < n; ++i) s += a[i];\n    return s;\n}'
    new = '#include <immintrin.h>\n#pragma GCC target("avx2,bmi,bmi2,popcnt,lzcnt")\nuint64_t sum_arr_u64(const uint64_t* a, size_t n) {\n    __m256i acc = _mm256_setzero_si256();\n    size_t i = 0;\n    for (; i + 4 <= n; i += 4) {\n        __m256i v = _mm256_loadu_si256((const __m256i*)(a + i));\n        acc = _mm256_add_epi64(acc, v);\n    }\n    uint64_t s = (uint64_t)_mm256_extract_epi64(acc, 0) + (uint64_t)_mm256_extract_epi64(acc, 1) + (uint64_t)_mm256_extract_epi64(acc, 2) + (uint64_t)_mm256_extract_epi64(acc, 3);\n    for (; i < n; ++i) s += a[i];\n    return s;\n}'
    if old in src:
        return src.replace(old, new), "reduce_vec_sum"
    return src, "(pattern 未匹配)"

register(make_rule("reduce_vec_sum", applies_to="generic", risk="high",
                   match_fn=_match, rewrite_fn=_rewrite))
