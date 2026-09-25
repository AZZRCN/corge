# -*- coding: utf-8 -*-
"""
optimizer/regress/kernels.py — 通用回归靶场的**通用内核**集合。

设计铁律（来自任务要求）：
  - 内核是**通用算术核**，绝不针对任何特定题目/提交特调。
  - 每个核提供：
      program_src : 完整 C++ 程序（含 kernel 函数 + main，
                    从 stdin 读输入、调用 kernel、把输出写 stdout），
                    供 gate.bytecmp 闸门编译成对拍。
      kernel_src  : 仅含 kernel 函数（+ 可能的 static inline helper）的源码，
                    kernel 函数签名严格遵循
                      void kernel(uint64_t* dst, const uint64_t* a,
                                  const uint64_t* b, const uint64_t* srcp,
                                  uint64_t* d, size_t n)
                    供 wallclock.estimate_wall 直接编译打分。
      make_input(seed) -> bytes : 确定性伪随机输入（同一 seed 必复现）。
      run_ref(data)   -> bytes : 朴素 Python 语义算出参考输出，供对拍。

正确性：gate 拿"原始程序"做 ref，"变换后程序"做 cand，输出必须逐字节一致。
基线正确性：run_ref 算出绝对参考，原始程序输出必须 == run_ref。

注意（Windows 平台坑）：minGW 编译的程序默认 **文本模式** stdin，遇 0x1A(^Z)
字节会当 EOF 截断，导致随机输入（含 0x1A）读出垃圾、输出非确定。所有 main
统一用 _setmode 切二进制模式，确保对拍稳定。
"""
from __future__ import annotations
import random
import struct

MASK64 = (1 << 64) - 1

PROG_HEAD = """#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
"""

KERN_HEAD = """#include <cstdint>
#include <cstddef>
"""

# 每个 main 开头强制二进制模式（Windows 文本 stdin 遇 0x1A 会截断）
BINMODE = (
    "#ifdef _WIN32\n"
    "    _setmode(_fileno(stdin), _O_BINARY);\n"
    "    _setmode(_fileno(stdout), _O_BINARY);\n"
    "#endif\n"
)


def _u64(v):
    return struct.pack("<Q", v & MASK64)


def _u32(v):
    return struct.pack("<I", v & 0xFFFFFFFF)


class Kernel:
    def __init__(self, name, program_src, kernel_src, make_input, run_ref, desc):
        self.name = name
        self.program_src = program_src
        self.kernel_src = kernel_src
        self.make_input = make_input
        self.run_ref = run_ref
        self.desc = desc


def _assemble(kernel_fn: str, main_body: str) -> str:
    """拼装完整程序：头 + kernel_fn + int main(){ BINMODE + body }。"""
    return (PROG_HEAD + "\n" + kernel_fn + "\n"
            + "int main() {\n" + BINMODE + main_body + "}\n")


# ---------------------------------------------------------------------------
# 1) u64 数组求和（标量）
# ---------------------------------------------------------------------------
_sum_fn = """
void kernel(uint64_t* dst, const uint64_t* a, const uint64_t* b,
            const uint64_t* srcp, uint64_t* d, size_t n) {
    uint64_t acc = 0;
    for (size_t i = 0; i < n; ++i) acc += a[i];
    dst[0] = acc;
}
"""
_sum_main = """
    uint64_t n;
    fread(&n, 8, 1, stdin);
    uint64_t* a = (uint64_t*)malloc(n * 8);
    uint64_t* dst = (uint64_t*)malloc(8);
    fread(a, 8, n, stdin);
    kernel(dst, a, 0, 0, 0, n);
    fwrite(dst, 8, 1, stdout);
    return 0;
"""


def _sum_make(seed):
    rng = random.Random(seed)
    n = 256
    a = [rng.getrandbits(64) for _ in range(n)]
    return struct.pack("<Q", n) + b"".join(_u64(x) for x in a)


def _sum_ref(data):
    n = struct.unpack("<Q", data[:8])[0]
    a = [struct.unpack("<Q", data[8 + 8 * i:16 + 8 * i])[0] for i in range(n)]
    return _u64(sum(a) & MASK64)


# ---------------------------------------------------------------------------
# 2) u64 逐元素相加（两进一出）
# ---------------------------------------------------------------------------
_add_fn = """
void kernel(uint64_t* dst, const uint64_t* a, const uint64_t* b,
            const uint64_t* srcp, uint64_t* d, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = a[i] + b[i];
}
"""
_add_main = """
    uint64_t n;
    fread(&n, 8, 1, stdin);
    uint64_t* a = (uint64_t*)malloc(n * 8);
    uint64_t* b = (uint64_t*)malloc(n * 8);
    uint64_t* dst = (uint64_t*)malloc(n * 8);
    fread(a, 8, n, stdin);
    fread(b, 8, n, stdin);
    kernel(dst, a, b, 0, 0, n);
    fwrite(dst, 8, n, stdout);
    return 0;
"""


def _add_make(seed):
    rng = random.Random(seed)
    n = 256
    a = [rng.getrandbits(64) for _ in range(n)]
    b = [rng.getrandbits(64) for _ in range(n)]
    return (struct.pack("<Q", n)
            + b"".join(_u64(x) for x in a)
            + b"".join(_u64(x) for x in b))


def _add_ref(data):
    n = struct.unpack("<Q", data[:8])[0]
    a = [struct.unpack("<Q", data[8 + 8 * i:16 + 8 * i])[0] for i in range(n)]
    b = [struct.unpack("<Q", data[8 + 8 * n + 8 * i:16 + 8 * n + 8 * i])[0]
         for i in range(n)]
    return b"".join(_u64((x + y) & MASK64) for x, y in zip(a, b))


# ---------------------------------------------------------------------------
# 3) u32 数组点积（每个元素 4 字节存储，输出单个 u64 点积和）
# ---------------------------------------------------------------------------
_dot_fn = """
void kernel(uint64_t* dst, const uint64_t* a, const uint64_t* b,
            const uint64_t* srcp, uint64_t* d, size_t n) {
    const uint32_t* x = (const uint32_t*)a;
    const uint32_t* y = (const uint32_t*)b;
    uint64_t acc = 0;
    for (size_t i = 0; i < n; ++i) acc += (uint64_t)x[i] * (uint64_t)y[i];
    dst[0] = acc;
}
"""
_dot_main = """
    uint64_t n;
    fread(&n, 8, 1, stdin);
    uint64_t* a = (uint64_t*)malloc(n * 8);
    uint64_t* b = (uint64_t*)malloc(n * 8);
    uint64_t* dst = (uint64_t*)malloc(8);
    fread(a, 4, n, stdin);
    fread(b, 4, n, stdin);
    kernel(dst, a, b, 0, 0, n);
    fwrite(dst, 8, 1, stdout);
    return 0;
"""


def _dot_make(seed):
    rng = random.Random(seed)
    n = 256
    a = [rng.getrandbits(32) for _ in range(n)]
    b = [rng.getrandbits(32) for _ in range(n)]
    return (struct.pack("<Q", n)
            + b"".join(_u32(x) for x in a)
            + b"".join(_u32(x) for x in b))


def _dot_ref(data):
    n = struct.unpack("<Q", data[:8])[0]
    ax = data[8:8 + 4 * n]
    bx = data[8 + 4 * n:8 + 8 * n]
    acc = 0
    for i in range(n):
        x = struct.unpack("<I", ax[4 * i:4 * i + 4])[0]
        y = struct.unpack("<I", bx[4 * i:4 * i + 4])[0]
        acc = (acc + x * y) & MASK64
    return _u64(acc)


# ---------------------------------------------------------------------------
# 4) 带 static inline helper 的混合核（helper 内有乘加）
#    helper fma_u64(x,y,z) = x*y + z，kernel 逐元素调用 helper。
#    覆盖 preexpand.inline_static_calls 的内联路径。
# ---------------------------------------------------------------------------
_mac_fn = """
static inline uint64_t fma_u64(uint64_t x, uint64_t y, uint64_t z) {
    return x * y + z;
}
void kernel(uint64_t* dst, const uint64_t* a, const uint64_t* b,
            const uint64_t* srcp, uint64_t* d, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = fma_u64(a[i], b[i], srcp[i]);
}
"""
_mac_main = """
    uint64_t n;
    fread(&n, 8, 1, stdin);
    uint64_t* a = (uint64_t*)malloc(n * 8);
    uint64_t* b = (uint64_t*)malloc(n * 8);
    uint64_t* c = (uint64_t*)malloc(n * 8);
    uint64_t* dst = (uint64_t*)malloc(n * 8);
    fread(a, 8, n, stdin);
    fread(b, 8, n, stdin);
    fread(c, 8, n, stdin);
    kernel(dst, a, b, c, 0, n);
    fwrite(dst, 8, n, stdout);
    return 0;
"""


def _mac_make(seed):
    rng = random.Random(seed)
    n = 256
    a = [rng.getrandbits(64) for _ in range(n)]
    b = [rng.getrandbits(64) for _ in range(n)]
    c = [rng.getrandbits(64) for _ in range(n)]
    return (struct.pack("<Q", n)
            + b"".join(_u64(x) for x in a)
            + b"".join(_u64(x) for x in b)
            + b"".join(_u64(x) for x in c))


def _mac_ref(data):
    n = struct.unpack("<Q", data[:8])[0]
    base = 8
    a = [struct.unpack("<Q", data[base + 8 * i:base + 8 + 8 * i])[0]
         for i in range(n)]
    b = [struct.unpack("<Q", data[base + 8 * n + 8 * i:base + 8 * n + 8 + 8 * i])[0]
         for i in range(n)]
    c = [struct.unpack("<Q",
                       data[base + 16 * n + 8 * i:base + 16 * n + 8 + 8 * i])[0]
         for i in range(n)]
    return b"".join(_u64((x * y + z) & MASK64) for x, y, z in zip(a, b, c))


# ---------------------------------------------------------------------------
# 5) 含 u64 除法/取模的核（div 链路覆盖）
#    den = b[i] | 1 （保证 >=1，避免除零）；dst[i] = a[i]/den + a[i]%den。
# ---------------------------------------------------------------------------
_div_fn = """
void kernel(uint64_t* dst, const uint64_t* a, const uint64_t* b,
            const uint64_t* srcp, uint64_t* d, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint64_t den = b[i] | 1ULL;
        dst[i] = a[i] / den + a[i] % den;
    }
}
"""
_div_main = """
    uint64_t n;
    fread(&n, 8, 1, stdin);
    uint64_t* a = (uint64_t*)malloc(n * 8);
    uint64_t* b = (uint64_t*)malloc(n * 8);
    uint64_t* dst = (uint64_t*)malloc(n * 8);
    fread(a, 8, n, stdin);
    fread(b, 8, n, stdin);
    kernel(dst, a, b, 0, 0, n);
    fwrite(dst, 8, n, stdout);
    return 0;
"""


def _div_make(seed):
    rng = random.Random(seed)
    n = 256
    a = [rng.getrandbits(64) for _ in range(n)]
    b = [rng.getrandbits(64) for _ in range(n)]
    return (struct.pack("<Q", n)
            + b"".join(_u64(x) for x in a)
            + b"".join(_u64(x) for x in b))


def _div_ref(data):
    n = struct.unpack("<Q", data[:8])[0]
    a = [struct.unpack("<Q", data[8 + 8 * i:16 + 8 * i])[0] for i in range(n)]
    b = [struct.unpack("<Q", data[8 + 8 * n + 8 * i:16 + 8 * n + 8 * i])[0]
         for i in range(n)]
    out = []
    for x, y in zip(a, b):
        den = y | 1
        out.append(_u64(((x // den) + (x % den)) & MASK64))
    return b"".join(out)


# ---------------------------------------------------------------------------
# 6) 步长 gather 核（out[i] = tbl[idx[i]]），覆盖 prefetch 闸门拒绝路径
#    a=表，b=索引（索引值严格 < 表长）。detect_stream 判为 gather -> prefetch 跳过。
# ---------------------------------------------------------------------------
_gat_fn = """
void kernel(uint64_t* dst, const uint64_t* a, const uint64_t* b,
            const uint64_t* srcp, uint64_t* d, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = a[b[i]];
}
"""
_gat_main = """
    uint64_t n, m;
    fread(&n, 8, 1, stdin);
    fread(&m, 8, 1, stdin);
    uint64_t* a = (uint64_t*)malloc(m * 8);
    uint64_t* b = (uint64_t*)malloc(n * 8);
    uint64_t* dst = (uint64_t*)malloc(n * 8);
    fread(a, 8, m, stdin);
    fread(b, 8, n, stdin);
    kernel(dst, a, b, 0, 0, n);
    fwrite(dst, 8, n, stdout);
    return 0;
"""


def _gat_make(seed):
    rng = random.Random(seed)
    n = 256
    m = 64
    tbl = [rng.getrandbits(64) for _ in range(m)]
    idx = [rng.randrange(m) for _ in range(n)]
    return (struct.pack("<Q", n) + struct.pack("<Q", m)
            + b"".join(_u64(x) for x in tbl)
            + b"".join(_u64(x) for x in idx))


def _gat_ref(data):
    n = struct.unpack("<Q", data[:8])[0]
    m = struct.unpack("<Q", data[8:16])[0]
    tbl = [struct.unpack("<Q", data[16 + 8 * i:24 + 8 * i])[0] for i in range(m)]
    idx = [struct.unpack("<Q", data[16 + 8 * m + 8 * i:24 + 8 * m + 8 * i])[0]
           for i in range(n)]
    return b"".join(_u64(tbl[i] & MASK64) for i in idx)


# --- 2026-09-25 新增：mem_carried 形态核（算法级算子的验收靶） ---
_scan_fn = """
void kernel(uint64_t* dst, const uint64_t* a, const uint64_t* b,
            const uint64_t* srcp, uint64_t* d, size_t n) {
    dst[0] = a[0];
    for (size_t i = 1; i < n; ++i) dst[i] = dst[i-1] + a[i] + b[i];
}
"""
_scan_main = """
    uint64_t n;
    fread(&n, 8, 1, stdin);
    uint64_t* a = (uint64_t*)malloc(n * 8);
    uint64_t* b = (uint64_t*)malloc(n * 8);
    uint64_t* dst = (uint64_t*)malloc(n * 8);
    fread(a, 8, n, stdin);
    fread(b, 8, n, stdin);
    kernel(dst, a, b, 0, 0, n);
    fwrite(dst, 8, n, stdout);
    return 0;
"""


def _scan_make(seed):
    import random as _r
    rng = _r.Random(seed)
    n = 4096
    a = [rng.randrange(0, 100) for _ in range(n)]
    b = [rng.randrange(0, 100) for _ in range(n)]
    import struct
    return struct.pack("<Q", n) + b"".join(_u64(x) for x in a) + b"".join(_u64(x) for x in b)


def _scan_ref(data):
    n = struct.unpack("<Q", data[:8])[0]
    a = [struct.unpack("<Q", data[8 + 8 * i:16 + 8 * i])[0] for i in range(n)]
    b = [struct.unpack("<Q", data[8 + 8 * n + 8 * i:16 + 8 * n + 8 * i])[0] for i in range(n)]
    out, acc = [], 0
    for i in range(n):
        acc = (a[i] if i == 0 else (acc + a[i] + b[i])) & MASK64
        out.append(acc)
    return b"".join(_u64(x) for x in out)


_auto_fn = """
void kernel(uint64_t* dst, const uint64_t* a, const uint64_t* b,
            const uint64_t* srcp, uint64_t* d, size_t n) {
    uint64_t s = 0;
    uint64_t st = 0;
    for (size_t i = 0; i < n; ++i) {
        uint64_t c = a[i] & 3;
        while (st && !((b[st*4+c] >> 0) & 1)) st = b[st*4+0] >> 1;
        st = b[st*4+c] >> 1;
        s += st;
    }
    dst[0] = s;
}
"""
_auto_main = """
    uint64_t n;
    fread(&n, 8, 1, stdin);
    uint64_t* a = (uint64_t*)malloc(n * 8);
    uint64_t* b = (uint64_t*)malloc(16 * 4 * 8);
    uint64_t* dst = (uint64_t*)malloc(8);
    fread(a, 8, n, stdin);
    for (int q = 0; q < 16 * 4; ++q) b[q] = ((uint64_t)q % 16) + 1;
    kernel(dst, a, b, 0, 0, n);
    fwrite(dst, 8, 1, stdout);
    return 0;
"""


def _auto_make(seed):
    import random as _r
    rng = _r.Random(seed ^ 0xA0)
    n = 4096
    a = [rng.randrange(0, 4) for _ in range(n)]
    import struct
    return struct.pack("<Q", n) + b"".join(_u64(x) for x in a)


def _auto_ref(data):
    n = struct.unpack("<Q", data[:8])[0]
    a = [struct.unpack("<Q", data[8 + 8 * i:16 + 8 * i])[0] for i in range(n)]
    b = [(q % 16) + 1 for q in range(16 * 4)]
    s, st = 0, 0
    for i in range(n):
        c = a[i] & 3
        while st and not ((b[st * 4 + c] >> 0) & 1):
            st = b[st * 4 + 0] >> 1
        st = b[st * 4 + c] >> 1
        s += st
    return _u64(s & MASK64)


# ---------------------------------------------------------------------------
# 9) 十进制大整数加法内核（base=1e9 进位传播，mem_carried 串行链靶）
#    dst[i] = (a[i]+b[i]+carry) % 1e9; carry = (a[i]+b[i]+carry) / 1e9
#    覆盖 algorithmic.carry_select01 的验收路径。
# ---------------------------------------------------------------------------
_carry_fn = """
void kernel(uint64_t* dst, const uint64_t* a, const uint64_t* b,
            const uint64_t* srcp, uint64_t* d, size_t n) {
    uint64_t carry = 0;
    for (size_t i = 0; i < n; ++i) {
        uint64_t t = a[i] + b[i] + carry;
        dst[i] = t % 1000000000ULL;
        carry = t / 1000000000ULL;
    }
    dst[n] = carry;
}
"""
_carry_main = """
    uint64_t n;
    fread(&n, 8, 1, stdin);
    uint64_t* a = (uint64_t*)malloc(n * 8);
    uint64_t* b = (uint64_t*)malloc(n * 8);
    uint64_t* dst = (uint64_t*)malloc((n + 1) * 8);
    fread(a, 8, n, stdin);
    fread(b, 8, n, stdin);
    kernel(dst, a, b, 0, 0, n);
    fwrite(dst, 8, n + 1, stdout);
    return 0;
"""


def _carry_make(seed):
    import random as _r
    rng = _r.Random(seed ^ 0xC1)
    n = 4096
    a = [rng.randrange(0, 1000000000) for _ in range(n)]
    b = [rng.randrange(0, 1000000000) for _ in range(n)]
    return (struct.pack("<Q", n)
            + b"".join(_u64(x) for x in a)
            + b"".join(_u64(x) for x in b))


def _carry_ref(data):
    n = struct.unpack("<Q", data[:8])[0]
    a = [struct.unpack("<Q", data[8 + 8 * i:16 + 8 * i])[0] for i in range(n)]
    b = [struct.unpack("<Q", data[8 + 8 * n + 8 * i:16 + 8 * n + 8 * i])[0]
         for i in range(n)]
    out, carry = [], 0
    for x, y in zip(a, b):
        t = x + y + carry
        out.append(_u64(t % 1000000000))
        carry = t // 1000000000
    out.append(_u64(carry))
    return b"".join(out)


# ---------------------------------------------------------------------------
# 第 10 核 dual_parse（2026-09-25）：相邻双 128b SIMD 载入 + 同构 lane 内链，
# 覆盖 mutators.m_load_merge 的验收路径（2x16B -> 1x32B 合并）。
# ---------------------------------------------------------------------------
_dp_fn = """
#include <immintrin.h>
void kernel(uint64_t* dst, const uint64_t* a, const uint64_t* b,
            const uint64_t* srcp, uint64_t* d, size_t n) {
    const uint8_t* in = (const uint8_t*)a;
    uint8_t* out = (uint8_t*)dst;
    for (size_t i = 0; i + 31 < n * 8; i += 32) {
        __m128i va = _mm_loadu_si128((const __m128i*)(in + i));
        __m128i ta = _mm_sub_epi8(va, _mm_set1_epi8(48));
        __m128i sa = _mm_and_si128(ta, _mm_set1_epi8(15));
        __m128i vb = _mm_loadu_si128((const __m128i*)(in + i + 16));
        __m128i tb = _mm_sub_epi8(vb, _mm_set1_epi8(48));
        __m128i sb = _mm_and_si128(tb, _mm_set1_epi8(15));
        _mm_storeu_si128((__m128i*)(out + i), sa);
        _mm_storeu_si128((__m128i*)(out + i + 16), sb);
    }
}
"""
_dp_main = """
    uint64_t n;
    fread(&n, 8, 1, stdin);
    uint64_t* a = (uint64_t*)malloc(n * 8);
    uint64_t* dst = (uint64_t*)malloc(n * 8);
    fread(a, 8, n, stdin);
    kernel(dst, a, 0, 0, 0, n);
    fwrite(dst, 8, n, stdout);
    return 0;
"""


def _dp_make(seed):
    import random as _r
    rng = _r.Random(seed ^ 0xDD)
    nbytes = 4096
    raw = bytes(rng.randrange(48, 48 + 16) for _ in range(nbytes))
    nw = nbytes // 8
    return (struct.pack("<Q", nw)
            + b"".join(struct.pack("<Q", int.from_bytes(raw[8 * i:8 * i + 8], "little"))
                       for i in range(nw)))


def _dp_ref(data):
    nw = struct.unpack("<Q", data[:8])[0]
    raw = b"".join(struct.pack("<Q", struct.unpack("<Q", data[8 + 8 * i:16 + 8 * i])[0])
                   for i in range(nw))
    return bytes([(v - 48) & 15 for v in raw])


# ---------------------------------------------------------------------------
# 组装 + 注册表
# ---------------------------------------------------------------------------
def get_kernels():
    return [
        Kernel("sum_u64_scalar",
               _assemble(_sum_fn, _sum_main), KERN_HEAD + _sum_fn,
               _sum_make, _sum_ref, "u64 数组求和（标量归约）"),
        Kernel("add_u64_elem",
               _assemble(_add_fn, _add_main), KERN_HEAD + _add_fn,
               _add_make, _add_ref, "u64 逐元素相加（两进一出）"),
        Kernel("dot_u32",
               _assemble(_dot_fn, _dot_main), KERN_HEAD + _dot_fn,
               _dot_make, _dot_ref, "u32 数组点积"),
        Kernel("scan_u64",
               _assemble(_scan_fn, _scan_main), KERN_HEAD + _scan_fn,
               _scan_make, _scan_ref, "u64 前缀和（mem_carried 存储携带）"),
        Kernel("auto_walk",
               _assemble(_auto_fn, _auto_main), KERN_HEAD + _auto_fn,
               _auto_make, _auto_ref, "自动机遍历（fail 追链/自引用状态机）"),
        Kernel("mac_helper",
               _assemble(_mac_fn, _mac_main), KERN_HEAD + _mac_fn,
               _mac_make, _mac_ref, "static inline helper 乘加混合核"),
        Kernel("divmod_u64",
               _assemble(_div_fn, _div_main), KERN_HEAD + _div_fn,
               _div_make, _div_ref, "u64 除法/取模核（div 链路）"),
        Kernel("gather_stride",
               _assemble(_gat_fn, _gat_main), KERN_HEAD + _gat_fn,
               _gat_make, _gat_ref, "步长 gather 核（prefetch 拒绝路径）"),
        Kernel("carry_add",
               _assemble(_carry_fn, _carry_main), KERN_HEAD + _carry_fn,
               _carry_make, _carry_ref, "十进制大整数加法（base=1e9 进位传播链）"),
        Kernel("dual_parse",
               _assemble(_dp_fn, _dp_main), KERN_HEAD + _dp_fn,
               _dp_make, _dp_ref, "相邻双 16B SIMD 解析（load_merge 合并靶）"),
    ]


if __name__ == "__main__":
    for k in get_kernels():
        data = k.make_input(12345)
        ref = k.run_ref(data)
        assert len(ref) > 0, k.name
        assert k.make_input(12345) == data, k.name
        # 过一遍 gate.run_binary 验证程序与 run_ref 一致（小样本 + 固定输入）
        import os, tempfile, subprocess
        os.environ["PATH"] = (r"D:/mingw64/bin;C:/Program Files/Git/usr/bin;"
                              r"C:/Windows/System32;" + os.environ.get("PATH", ""))
        from profiler import gate as _g
        exe = tempfile.mktemp(suffix=".exe", dir=os.path.dirname(__file__))
        srcp = tempfile.NamedTemporaryFile(suffix=".cpp", delete=False,
                                           dir=os.path.dirname(__file__))
        srcp.write(k.program_src.encode()); srcp.close()
        subprocess.run([r"D:/mingw64/bin/g++.exe", "-O3", "-std=c++17",
                        "-march=znver3", "-o", exe, srcp.name],
                       capture_output=True, text=True)
        tin = tempfile.NamedTemporaryFile(delete=False,
                                          dir=os.path.dirname(__file__))
        tin.write(data); tin.close()
        got = _g.run_binary(exe, tin.name)
        assert got == ref, f"{k.name}: prog!=ref ({got[:16].hex()} vs {ref[:16].hex()})"
        print(f"{k.name}: input={len(data)}B ref={len(ref)}B PROG==REF OK")
    print("ALL KERNEL SELF-TESTS PASSED")
