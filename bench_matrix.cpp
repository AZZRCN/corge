// 通用自包含基准：朴素矩阵乘 C = A*B (N×N, double)
// 用于验证本地代价模型(objdump 指令计数) 与 callgrind Ir 的相关性。
// 不特调任何 LC 题，纯算法微基准。
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifndef N
#define N 96
#endif

double A[N*N], B[N*N], C[N*N];

// 变体0：朴素 i-k-j
__attribute__((noinline)) void mul_naive() {
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            double s = 0;
            for (int k = 0; k < N; ++k)
                s += A[i*N+k] * B[k*N+j];
            C[i*N+j] = s;
        }
}

// 变体1：循环交换 i-j-k (j-k-i)
__attribute__((noinline)) void mul_swapped() {
    for (int i = 0; i < N; ++i)
        for (int k = 0; k < N; ++k) {
            double a = A[i*N+k];
            for (int j = 0; j < N; ++j)
                C[i*N+j] += a * B[k*N+j];
        }
}

// 变体2：分块 (NB×NB)
#ifndef NB
#define NB 16
#endif
__attribute__((noinline)) void mul_tiled() {
    for (int bi = 0; bi < N; bi += NB)
        for (int bk = 0; bk < N; bk += NB)
            for (int i = bi; i < bi+NB; ++i)
                for (int k = bk; k < bk+NB; ++k) {
                    double a = A[i*N+k];
                    for (int j = 0; j < N; ++j)
                        C[i*N+j] += a * B[k*N+j];
                }
}

int main(int argc, char** argv) {
    for (int i = 0; i < N*N; ++i) { A[i] = (i*1.0+1)/N; B[i] = (i*2.0+1)/N; }
    int mode = (argc > 1) ? argv[1][0] - '0' : 0;
    if (mode == 1) mul_swapped();
    else if (mode == 2) mul_tiled();
    else mul_naive();
    double s = 0; for (int i = 0; i < N*N; ++i) s += C[i];
    printf("%.6f\n", s);
    return 0;
}
