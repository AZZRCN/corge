// 通用自包含基准：验证 loop_interchange 在 Ir 真值下可被搜索发现为下降。
// 不特调任何 LC 题。
// 场景：外层 i 遍历列、内层 j 遍历行，做按列求和 acc[i] += A[j*N+i]。
// 原始顺序下内层每次重算 j*N+i（一次乘+加）。
// 交换后内层 i 上 j*N 成为循环不变量，编译器可把指针 base+j*N 提为运行中指针
// （每次 +1 增量代替乘），从而减少 Ir。这是 interchange 在 Ir 维度真实收益的
// 最小可复现案例（区别于 bench_transpose 那种纯 cache 收益、Ir≈0 的微基准）。
#include <cstdio>
#include <cstdlib>
#ifndef N
#define N 256
#endif
double A[N*N];
double acc[N];
__attribute__((noinline)) void colsum() {
    for (int i = 0; i < N; ++i) {
        double s = 0;
        for (int j = 0; j < N; ++j) {
            s += A[j*N + i];
        }
        acc[i] = s;
    }
}
int main() {
    for (int k = 0; k < N*N; ++k) A[k] = (k * 1.0 + 1) / N;
    colsum();
    double t = 0; for (int i = 0; i < N; ++i) t += acc[i];
    printf("%.6f\n", t);
    return 0;
}
