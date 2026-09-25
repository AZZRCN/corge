#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <stdio.h>
#pragma GCC target("avx2,bmi,bmi2,popcnt,lzcnt")
static inline const char* simd_skip_ws(const char* p) {
    const __m256i thr = _mm256_set1_epi8((char)0x21);
    for (;;) {
        __m256i v = _mm256_loadu_si256((const __m256i*)p);
        __m256i is_ws = _mm256_cmpeq_epi8(_mm256_min_epu8(v, thr), v);
        unsigned m = (unsigned)_mm256_movemask_epi8(is_ws);
        if (m != 0xFFFFFFFFu) { int off = __builtin_ctz(~m); return p + off; }
        p += 32;
    }
}
static inline int simd_scan_digit_len(const char* p) {
    const __m256i lo = _mm256_set1_epi8('0');
    const __m256i hi = _mm256_set1_epi8('9' + 1);
    int total = 0;
    for (;;) {
        __m256i v = _mm256_loadu_si256((const __m256i*)p);
        __m256i ge = _mm256_cmpeq_epi8(_mm256_max_epu8(v, lo), v);
        __m256i lt = _mm256_cmpeq_epi8(_mm256_min_epu8(v, hi), v);
        unsigned m = (unsigned)_mm256_movemask_epi8(_mm256_and_si256(ge, lt));
        if (m == 0xFFFFFFFFu) { total += 32; p += 32; continue; }
        int tz = __builtin_ctz(~m);
        total += tz;
        return total;
    }
}
int main(){
    char buf[256]; memset(buf, 0, sizeof(buf));
    const char* t = "  12345 67890";
    memcpy(buf, t, strlen(t)+1);
    const char* p = simd_skip_ws(buf);
    printf("after skip_ws: '%s' (expect 12345...)\n", p);
    int la = simd_scan_digit_len(p);
    printf("la=%d (expect 5)\n", la);
    const char* p2 = p + la;
    printf("after digit: '%s' (expect ' 67890')\n", p2);
    // 测试负号场景
    char buf2[256]; memset(buf2,0,sizeof(buf2));
    const char* t2 = "-28482903254 4979";
    memcpy(buf2, t2, strlen(t2)+1);
    const char* q = simd_skip_ws(buf2);
    int sb = (*q=='-'); q+=sb;
    int lb = simd_scan_digit_len(q);
    printf("neg test: sb=%d lb=%d (expect sb=1 lb=11)\n", sb, lb);
    return 0;
}
