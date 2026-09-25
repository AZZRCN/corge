// 微基准：隔离归约循环，排除 main/printf/初始化噪声。
// 在 1M 数组上反复求和/最值，使归约函数占绝对主导，才能看清 Ir 差异。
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
    const size_t N = 1000000;
    static uint64_t a[1000000];
    for (size_t i = 0; i < N; ++i) a[i] = (i * 2654435761ull) | 1;
    uint64_t acc = 0;
    for (int rep = 0; rep < 200; ++rep) {
        acc += sum_arr_u64(a, N);
        acc += min_arr_u64(a, N);
        acc += max_arr_u64(a, N);
        zero_arr_u64(a, N);
        for (size_t i = 0; i < N; ++i) a[i] = (i * 2654435761ull) | 1;
    }
    return (int)(acc & 1);
}
