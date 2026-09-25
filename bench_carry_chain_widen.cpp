// micro-bench: 纯 base-10^9 limb 大数加法（无 strchr，carry chain 占主导）
// 用于验证 m_simd_widen (A9 wide-limb) 在 carry 链占主导场景的真价值。
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>

static const int N = 2000000;  // 200 万 limb ≈ 600 万位十进制
static uint32_t A[N], B[N], R[N];

int main() {
    // 随机填充（确定性）
    uint32_t seed = 12345;
    for (int i = 0; i < N; ++i) {
        seed = seed * 1103515245u + 12345u;
        A[i] = seed % 1000000000u;
        seed = seed * 1103515245u + 12345u;
        B[i] = seed % 1000000000u;
    }
    // 纯 limb 加法 carry chain（模式被 A9 识别）
    uint32_t carry = 0;
    int i = 0;
    {
  for (i = 0; i + 1 < (N); i += 2) {
    uint64_t _s0 = (uint64_t)A[i] + (uint64_t)B[i] + carry;
    uint32_t _c0 = _s0 >= (1000000000ULL) ? 1u : 0u;
    R[i] = (uint32_t)(_s0 - _c0 * (1000000000ULL));
    uint64_t _s1 = (uint64_t)A[i+1] + (uint64_t)B[i+1] + _c0;
    uint32_t _c1 = _s1 >= (1000000000ULL) ? 1u : 0u;
    R[i+1] = (uint32_t)(_s1 - _c1 * (1000000000ULL));
    carry = _c1;
  }
  for (; i < (N); ++i) {
    uint64_t _s = (uint64_t)A[i] + (uint64_t)B[i] + carry;
    carry = _s >= (1000000000ULL) ? 1u : 0u;
    R[i] = (uint32_t)(_s - carry * (1000000000ULL));
  }
}
    if (carry) R[N - 1] = 1;  // 简化：溢出标记（不影响热点）
    // 输出校验和（防止被优化掉）
    uint64_t chk = 0;
    for (int j = 0; j < N; ++j) chk = (chk + R[j]) % 1000000007ull;
    printf("%llu\n", (unsigned long long)chk);
    return 0;
}
