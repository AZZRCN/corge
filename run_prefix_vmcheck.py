"""Hillis-Steele 前缀和重写的 VM 墙钟验收。
orig vs hillis 两版在 .55 上实测墙钟（n=4M，多次取 min）。
预期：Ir 增加（SIMD 开销）但墙钟下降（依赖链打破）——Ir 不可作为此变换的判据。"""
import subprocess
import sys
import os

VM = ["ssh", "-o", "ConnectTimeout=10", "azzr@192.168.1.55"]
DIR = "/tmp/pfx_check"


def vm(cmd: str, timeout=120):
    return subprocess.run(VM + [cmd], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout)


def main():
    orig = r"""#include <cstdio>
#include <cstdint>
#include <cstdlib>
typedef uint64_t u64;
int main() {
    size_t n = 1u << 22;
    u64* dst = (u64*)malloc(n * 8);
    u64* a = (u64*)malloc(n * 8);
    u64* b = (u64*)malloc(n * 8);
    for (size_t i = 0; i < n; ++i) { a[i] = i * 7 + 1; b[i] = i * 3; }
    dst[0] = a[0];
    for (size_t i = 1; i < n; ++i) dst[i] = dst[i-1] + a[i] + b[i];
    printf("%llu\n", (unsigned long long)dst[n-1]);
    return 0;
}"""
    hillis = r"""#include <cstdio>
#include <cstdint>
#include <cstdlib>
typedef uint64_t u64;
int main() {
    size_t n = 1u << 22;
    u64* dst = (u64*)malloc(n * 8);
    u64* a = (u64*)malloc(n * 8);
    u64* b = (u64*)malloc(n * 8);
    for (size_t i = 0; i < n; ++i) { a[i] = i * 7 + 1; b[i] = i * 3; }
    dst[0] = a[0];
    for (size_t i = 1; i < n; ++i) dst[i] = a[i] + b[i];
    for (size_t __d = 1; __d < n; __d <<= 1)
        for (size_t __i = n; __i-- > __d;) dst[__i] += dst[__i - __d];
    printf("%llu\n", (unsigned long long)dst[n-1]);
    return 0;
}"""
    vm(f"mkdir -p {DIR}")
    sftp = subprocess.run(["scp", r"D:/avx2_opt/_wmo.cpp", f"azzr@192.168.1.55:{DIR}/orig.cpp"],
                          capture_output=True, text=True)
    # 用 stdin 传源码更稳（避免 scp 依赖）
    r1 = subprocess.run(VM + [f"cat > {DIR}/orig.cpp"], input=orig.encode())
    r2 = subprocess.run(VM + [f"cat > {DIR}/hillis.cpp"], input=hillis.encode())
    print("upload rc:", r1.returncode, r2.returncode)
    r = vm(f"cd {DIR} && g++ -O3 -std=c++20 -march=znver3 -o orig.orig orig.cpp && "
           f"g++ -O3 -std=c++20 -march=znver3 -o hillis.bin hillis.cpp && echo BUILD_OK", timeout=120)
    print(r.stdout.strip(), r.stderr.strip()[-200:])
    # 输出一致性
    r = vm(f"cd {DIR} && ./orig.orig && ./hillis.bin", timeout=120)
    outs = r.stdout.strip().splitlines()
    print("输出一致:", len(outs) == 2 and outs[0] == outs[1], outs)
    # 墙钟：各 5 次取 min
    for name in ("orig.orig", "hillis.bin"):
        r = vm(f"cd {DIR} && for k in 1 2 3 4 5; do /usr/bin/time -f '%e' ./{name} 2>&1 | tail -1; done",
               timeout=300)
        ts = [x for x in r.stdout.strip().splitlines() if x.replace('.', '').isdigit()]
        print(name, "wall(s):", ts, "min:", min(ts) if ts else "?")
    vm(f"rm -rf {DIR}")


if __name__ == "__main__":
    main()
