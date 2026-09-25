"""
optimizer/generator.py — 候选生成器

责任：把一条命中的 Rule + 原始源码 -> 一份**可编译**的候选 .cpp。
- 注入 `#pragma GCC target("avx2,bmi,bmi2,popcnt,lzcnt")`（合法，不触发 LC CE）。
- 注入 `#include <immintrin.h>`（若缺）。
- 绝不注入 `#pragma GCC optimize`（铁律）。
- 对 SIMD 类规则，按规则名注入对应的 SIMD 辅助函数模板（供 _rewrite 阶段链接）。

设计：规则本身只做"特征匹配 + 标记"，真正的 SIMD 代码注入由本模块按规则名
查 SIMD 片段库完成。这样规则文件保持轻量、可审计，generator 掌握所有 intrinsics 细节。
"""
from __future__ import annotations
import re
from typing import List, Tuple

# SIMD 片段库：规则名 -> 注入的辅助函数源码（纯文本，追加在文件尾部）
SIMD_FRAGMENTS = {
    "scan_avx2": r'''
// [avx2_opt] scan_avx2
#include <immintrin.h>
static inline const char* avx2_skip_until(const char* p, char sep) {
    __m256i vsep = _mm256_set1_epi8(sep);
    // 对齐前先标量处理到 32B 边界
    while (((uintptr_t)p & 31) && *p && *p != sep) ++p;
    for (;;) {
        __m256i v = _mm256_loadu_si256((const __m256i*)p);
        unsigned mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vsep));
        unsigned nul = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, _mm256_setzero_si256()));
        unsigned m = mask | nul;
        if (m) {
            int off = __builtin_ctz(m);
            return p + off;
        }
        p += 32;
    }
}
''',
    "hex_parse_simd": r'''
// [avx2_opt] hex_parse_simd
#include <immintrin.h>
static const __m128i HEX_SHUF = _mm_setr_epi8(
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1); // 占位，gen 阶段按表填
static inline uint64_t simd_parse_limb16(const char* s) {
    __m128i v = _mm_loadu_si128((const __m128i*)s);
    // 高低 8 字节分别 ascii->nibble 后错位拼合
    __m128i lo = _mm_and_si128(v, _mm_set1_epi8(0x0F));
    __m128i hi = _mm_srli_epi64(_mm_and_si128(v, _mm_set1_epi8(0xF0)), 4);
    // 简化路径：实际由 search 阶段针对具体格式微调；此处给可编译骨架
    uint64_t a[2]; _mm_storeu_si128((__m128i*)a, _mm_unpacklo_epi8(lo, hi));
    return a[0] | (a[1] << 8);
}
''',
    "carry_chain_adc": r'''
// [avx2_opt] carry_chain_adc
#include <immintrin.h>
static inline unsigned long long adc_limb(uint64_t* r, uint64_t a, uint64_t b,
                                           unsigned long long carry) {
    unsigned long long c1;
    r[0] = _addcarry_u64((unsigned char)carry, a, b, &c1);
    return c1;
}
''',
    "simd_memcpy": r'''
// [avx2_opt] simd_memcpy
#include <immintrin.h>
static inline void simd_store32(char* dst, const char* src) {
    _mm256_storeu_si256((__m256i*)dst, _mm256_loadu_si256((const __m256i*)src));
}
''',
}

TARGET_PRAGMA = '#pragma GCC target("avx2,bmi,bmi2,popcnt,lzcnt")'


def generate_candidate(src: str, rule_name: str, rule=None) -> Tuple[str, str]:
    """返回 (候选源码, 注入说明)。

    优先级：
      1) 若 rule 提供 rewrite(src) 且能产生真改写 -> 先调用它做逻辑替换。
      2) 否则按规则名注入 SIMD 辅助函数片段（保守形态）。
    最后统一补：TARGET_PRAGMA（若缺）、immintrin（若缺）、防重复。

    铁律：绝不注入 `#pragma GCC optimize`。
    """
    notes = []
    out = src

    # 1) 规则自带 rewrite（真正替换循环体 / 表达式）
    if rule is not None:
        try:
            new_src, note = rule.rewrite(src)
            if new_src != src:
                out = new_src
                if note:
                    notes.append("rewrite: " + note)
        except Exception as e:
            if "avx2_opt" not in src:
                notes.append(f"rewrite-error:{e}")

    # 2) TARGET pragma（合法，不触发 LC CE）
    if TARGET_PRAGMA not in out:
        if "#include" in out:
            out = out.replace("#include", TARGET_PRAGMA + "\n#include", 1)
        else:
            out = TARGET_PRAGMA + "\n" + out
        notes.append("injected " + TARGET_PRAGMA)

    # 3) immintrin
    if "#include <immintrin.h>" not in out:
        out = "#include <immintrin.h>\n" + out
        notes.append("injected immintrin.h")

    # 4) SIMD 片段（仅当规则未自带 rewrite 或需要辅助函数时）
    frag = SIMD_FRAGMENTS.get(rule_name)
    if frag:
        marker = f"// [avx2_opt] {rule_name}"
        if marker not in out:
            out = out.rstrip() + "\n" + frag + "\n"
            notes.append(f"appended SIMD fragment for {rule_name}")

    return out, "; ".join(notes) if notes else "no change (rule matched but no injection needed)"
