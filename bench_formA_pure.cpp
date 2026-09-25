// 通用自包含基准：纯双嵌套（外层块内只有内层 for，无兄弟语句）。
// 用于验证 loop_interchange 在形式 A（外层有花括号）且安全的情形下正确交换。
#include <cstdio>
#include <cstdlib>
#ifndef N
#define N 128
#endif
double A[N*N], B[N*N], C[N*N];
__attribute__((noinline)) void kernel() {
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            C[i*N + j] = A[i*N + j] * 2.0 + B[j*N + i];
        }
    }
}
int main() {
    for (int k = 0; k < N*N; ++k) { A[k] = (k+1)*0.5; B[k] = (k+2)*0.25; }
    kernel();
    double t = 0; for (int k = 0; k < N*N; ++k) t += C[k];
    printf("%.6f\n", t);
    return 0;
}
