# rule_reduce_vec_max.py — 由 ingest_candidates.py 从 LLM 候选自动生成
# applies_to=generic risk=high
# ir_mechanism: 4-wide __m256i 一次 load 4 个 u64，循环迭代与 load 指令降到 1/4；逐 4 元素标量比较收尾。省 3/4 的 load 与循环控制指令，真降 Ir（AVX2 无 epu64，比较标量保证正确）。
# illustration: 任意对连续 uint64_t 数组求最大值的朴素 for 循环（数据并行比较，无依赖链），如找极值/归一化
from optimizer.core import make_rule, register

def _match(src: str) -> bool:
    return 'uint64_t max_arr_u64(const uint64_t* a, size_t n)' in src

def _rewrite(src: str):
    old = 'uint64_t max_arr_u64(const uint64_t* a, size_t n) {\n    uint64_t m = a[0];\n    for (size_t i = 1; i < n; ++i) if (a[i] > m) m = a[i];\n    return m;\n}'
    new = '#include <immintrin.h>\n#pragma GCC target("avx2,bmi,bmi2,popcnt,lzcnt")\nuint64_t max_arr_u64(const uint64_t* a, size_t n) {\n    if (n == 0) return 0;\n    uint64_t m = a[0];\n    size_t i = 1;\n    for (; i + 4 <= n; i += 4) {\n        __m256i v = _mm256_loadu_si256((const __m256i*)(a + i));\n        for (int k = 0; k < 4; ++k) { uint64_t x = (uint64_t)_mm256_extract_epi64(v, k); if (x > m) m = x; }\n    }\n    for (; i < n; ++i) if (a[i] > m) m = a[i];\n    return m;\n}'
    if old in src:
        return src.replace(old, new), "reduce_vec_max"
    return src, "(pattern 未匹配)"

register(make_rule("reduce_vec_max", applies_to="generic", risk="high",
                   match_fn=_match, rewrite_fn=_rewrite))
