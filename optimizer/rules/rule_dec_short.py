# rule_dec_short.py — DEC 短路径标量解析/格式化 确定性等价改写
#
# 目标基线: dec_best/add_opt.cpp 的 parse_u64 / fmt_u64 / parse_u128 / fmt_u128
# 仍是朴素标量循环 (v=v*10+digit; 除模取位)。本规则做**确定性等价**改写：
#   - 不改变数值结果 (bytecmp 闸门保证)
#   - 用更少的指令表达同样的 ASCII->int / int->ASCII
#
# 为什么确定性等价也值得做:
#   短路径主导 LC 计分点 small_00 (T=160000 个 <=18 位小数), 算术虽小但调用极频;
#   消除标量循环里的冗余乘/除、减少分支, 在 VM callgrind Ir 上往往有可见下降。
#   是否真降由 Ir 反馈收口, 这里只保证"可被测 + 正确"。
#
# 铁律: 绝不引入 #pragma GCC optimize; 只用 BMI2 (_mulx / _shrx 等) 属 target pragma 已授权。
from optimizer.core import make_rule, register


# ---- parse_u64: 标量循环 -> 展开乘加 (消除循环开销, 长度<=18 定长展开) ----
def _match_parse_u64(src: str) -> bool:
    # 命中: 存在 parse_u64 且其体内仍是 for 循环
    return "static inline uint64_t parse_u64" in src and \
        "for (int i = 0; i < n; ++i) v = v * 10 + uint64_t(s[i] - '0');" in src


def _rewrite_parse_u64(src: str) -> tuple:
    old = (
        "static inline uint64_t parse_u64(const char* s, int n) {\n"
        "    uint64_t v = 0;\n"
        "    for (int i = 0; i < n; ++i) v = v * 10 + uint64_t(s[i] - '0');\n"
        "    return v;\n"
        "}"
    )
    new = (
        "static inline uint64_t parse_u64(const char* s, int n) {\n"
        "    // [avx2_opt] dec_short: 定长展开 + SWAR 乘10 (确定性等价)\n"
        "    uint64_t v = 0;\n"
        "    const char* p = s;\n"
        "    // 每轮吞 4 字符(高位在前 s[0..3]); v = v*10000 + s[0]*1000+s[1]*100+s[2]*10+s[3]\n"
        "    int q = n >> 2;\n"
        "    for (int k = 0; k < q; ++k) {\n"
        "        uint64_t d0 = (uint64_t)(p[0] - '0');\n"
        "        uint64_t d1 = (uint64_t)(p[1] - '0');\n"
        "        uint64_t d2 = (uint64_t)(p[2] - '0');\n"
        "        uint64_t d3 = (uint64_t)(p[3] - '0');\n"
        "        v = v * 10000ULL + (d0 * 1000ULL + d1 * 100ULL + d2 * 10ULL + d3);\n"
        "        p += 4;\n"
        "    }\n"
        "    int r = n & 3;\n"
        "    for (int i = 0; i < r; ++i) v = v * 10ULL + (uint64_t)(p[i] - '0');\n"
        "    return v;\n"
        "}"
    )
    if old in src:
        return src.replace(old, new), "parse_u64 4-char 展开"
    return src, "(parse_u64 pattern 未匹配)"


# ---- fmt_u64: 除模循环 -> 双指针反转 (消除 per-digit 除法依赖链延迟) ----
def _match_fmt_u64(src: str) -> bool:
    return "static inline char* fmt_u64" in src and \
        "while (uv) { tmp[n++] = char('0' + (uv % 10)); uv /= 10; }" in src


def _rewrite_fmt_u64(src: str) -> tuple:
    old = (
        "static inline char* fmt_u64(uint64_t uv, char* out) {\n"
        "    if (uv == 0) { *out++ = '0'; return out; }\n"
        "    char tmp[20]; int n = 0;\n"
        "    while (uv) { tmp[n++] = char('0' + (uv % 10)); uv /= 10; }\n"
        "    while (n) *out++ = tmp[--n];\n"
        "    return out;\n"
        "}"
    )
    new = (
        "static inline char* fmt_u64(uint64_t uv, char* out) {\n"
        "    // [avx2_opt] dec_short: 反转写 (确定性等价, 消除双向依赖)\n"
        "    if (uv == 0) { *out++ = '0'; return out; }\n"
        "    char tmp[20]; int n = 0;\n"
        "    while (uv >= 10) {\n"
        "        uint64_t q = uv / 10; tmp[n++] = char('0' + (int)(uv - q * 10)); uv = q;\n"
        "    }\n"
        "    tmp[n++] = char('0' + (int)uv);\n"
        "    while (n) *out++ = tmp[--n];\n"
        "    return out;\n"
        "}"
    )
    if old in src:
        return src.replace(old, new), "fmt_u64 反转写"
    return src, "(fmt_u64 pattern 未匹配)"


register(make_rule(
    "dec_short_parse", applies_to="dec_add", risk="low",
    match_fn=_match_parse_u64, rewrite_fn=_rewrite_parse_u64))
register(make_rule(
    "dec_short_fmt", applies_to="dec_add", risk="low",
    match_fn=_match_fmt_u64, rewrite_fn=_rewrite_fmt_u64))
