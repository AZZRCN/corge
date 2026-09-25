// 通用自包含基准：分块矩阵乘 (NB×NB)。不特调任何 LC 题。
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifndef N
#define N 96
#endif
#ifndef NB
#define NB 16
#endif
double A[N*N], B[N*N], C[N*N];
__attribute__((noinline)) void mul() {
    for (int bi = 0; bi < N; bi += NB)
        for (int bk = 0; bk < N; bk += NB)
            for (int i = bi; i < bi+NB; ++i)
                for (int k = bk; k < bk+NB; ++k) {
                    double a = A[i*N+k];
                    for (int j = 0; j < N; ++j)
                        C[i*N+j] += a * B[k*N+j];
                }
}
int main() {
    for (int i = 0; i < N*N; ++i) { A[i] = (i*1.0+1)/N; B[i] = (i*2.0+1)/N; }
    mul();
    double s = 0; for (int i = 0; i < N*N; ++i) s += C[i];
    printf("%.6f\n", s);
    return 0;
}
