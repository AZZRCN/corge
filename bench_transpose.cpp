// 通用自包含基准：矩阵转置 dst[j*N+i] = src[i*N+j]（双嵌套 i-j）。
// 不特调任何 LC 题。循环交换 i<->j 对 cache 行为有真实影响，用于验证
// loop_interchange 算子在搜索中能否被 callgrind 真值发现为 Ir 下降。
#include <cstdio>
#include <cstdlib>
#ifndef N
#define N 256
#endif
double S[N*N], D[N*N];
__attribute__((noinline)) void transpose() {
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            D[j*N + i] = S[i*N + j];
}
int main() {
    for (int i = 0; i < N*N; ++i) S[i] = (i * 1.0 + 1) / N;
    transpose();
    double s = 0; for (int i = 0; i < N*N; ++i) s += D[i];
    printf("%.6f\n", s);
    return 0;
}
