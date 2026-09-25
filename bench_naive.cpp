// 通用自包含基准：朴素矩阵乘 C=A*B (N×N, double)。不特调任何 LC 题。
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifndef N
#define N 96
#endif
double A[N*N], B[N*N], C[N*N];
__attribute__((noinline)) void mul() {
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            double s = 0;
            for (int k = 0; k < N; ++k)
                s += A[i*N+k] * B[k*N+j];
            C[i*N+j] = s;
        }
}
int main() {
    for (int i = 0; i < N*N; ++i) { A[i] = (i*1.0+1)/N; B[i] = (i*2.0+1)/N; }
    mul();
    double s = 0; for (int i = 0; i < N*N; ++i) s += C[i];
    printf("%.6f\n", s);
    return 0;
}
