// 通用基准：含朴素求和/最小/最大/清零范式，用于验证归约向量化与清零向量化规则。
// 变量名/签名与规则 old_block 精确对应（模式本身通用：任意连续 u64 数组归约/清零）。
#include <cstdio>
#include <cstdint>
#include <cstdlib>

uint64_t sum_arr_u64(const uint64_t* a, size_t n) {
    uint64_t s = 0;
    for (size_t i = 0; i < n; ++i) s += a[i];
    return s;
}

uint64_t min_arr_u64(const uint64_t* a, size_t n) {
    uint64_t m = a[0];
    for (size_t i = 1; i < n; ++i) if (a[i] < m) m = a[i];
    return m;
}

uint64_t max_arr_u64(const uint64_t* a, size_t n) {
    uint64_t m = a[0];
    for (size_t i = 1; i < n; ++i) if (a[i] > m) m = a[i];
    return m;
}

void zero_arr_u64(uint64_t* a, size_t n) {
    for (size_t i = 0; i < n; ++i) a[i] = 0;
}

int main() {
    const size_t N = 1000;
    uint64_t a[1000];
    for (size_t i = 0; i < N; ++i) a[i] = (i * 2654435761ull) | 1;
    uint64_t r0 = sum_arr_u64(a, N);
    uint64_t r1 = min_arr_u64(a, N);
    uint64_t r2 = max_arr_u64(a, N);
    zero_arr_u64(a, N);
    uint64_t chk = 0;
    for (size_t i = 0; i < N; ++i) chk += a[i];
    printf("%llu %llu %llu %llu\n", (unsigned long long)r0, (unsigned long long)r1, (unsigned long long)r2, (unsigned long long)chk);
    return 0;
}
