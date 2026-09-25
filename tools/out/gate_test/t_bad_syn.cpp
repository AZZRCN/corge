[[gnu::always_inline]] #include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif


void kernel(uint64_t* dst, const uint64_t* a, const uint64_t* b,
            const uint64_t* srcp, uint64_t* d, size_t n) {
    uint64_t acc = 0;
    for (size_t i = 0; i < n; ++i) acc += a[i];
    dst[0] = acc;
}

int main() {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif

    uint64_t n;
    fread(&n, 8, 1, stdin);
    uint64_t* a = (uint64_t*)malloc(n * 8);
    uint64_t* dst = (uint64_t*)malloc(8);
    fread(a, 8, n, stdin);
    kernel(dst, a, 0, 0, 0, n);
    fwrite(dst, 8, 1, stdout);
    return 0;
}
