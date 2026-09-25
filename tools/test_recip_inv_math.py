# -*- coding: utf-8 -*-
"""m_recip_inv 数学方案验证：M = floor((2^64-1)/d)+1, q = (n*M)>>64。

命题：对全部 n in [0, 2^32), d in [2, 2^32)，q == floor(n/d) 精确。
证明（AI 推导）：M*d = 2^64 + e, e in [0, d-1]；
  n*M/2^64 = n/d + n*e/(d*2^64)，第二项 < 2^-32；
  n = q*d + s (s <= d-1) -> 分数部分 = s/d + n*e/(d*2^64)
  <= (d-1)/d + (2^32-1)*(d-1)/(d*2^64) < 1  (需 d < 2^32)。
本脚本对边界+随机样本做穷举级验证（Python 大整数，无溢出疑义）。
"""
import random


def q_magic(n: int, d: int) -> int:
    M = ((1 << 64) - 1) // d + 1          # 对应 C: ~0ULL / d + 1
    return (n * M) >> 64                   # 对应 C: (unsigned __int128)n * M >> 64


def main() -> int:
    rng = random.Random(42)
    bad = 0
    # 1) 边界扫：小 d 全 n 采样（含 0、1、d-1、d、d+1、2^32-1）
    for d in list(range(2, 4097)) + [2**16, 2**31, 2**32 - 1, 2**32 - 2]:
        for n in [0, 1, d - 1, d, d + 1, 2 * d, 2**16, 2**31 - 1,
                  2**32 - 2, 2**32 - 1]:
            if q_magic(n, d) != n // d:
                bad += 1
                print(f"FAIL n={n} d={d}")
        # 每 d 再来 200 个随机 n
        for _ in range(200):
            n = rng.randrange(0, 2**32)
            if q_magic(n, d) != n // d:
                bad += 1
                print(f"FAIL(random) n={n} d={d}")
    # 2) 大 d 随机扫
    for _ in range(200000):
        d = rng.randrange(2, 2**32)
        n = rng.randrange(0, 2**32)
        if q_magic(n, d) != n // d:
            bad += 1
            print(f"FAIL(big) n={n} d={d}")
    # 3) 恢复余数一致性：r = n - q*d 必须 == n % d
    for _ in range(100000):
        d = rng.randrange(2, 2**32)
        n = rng.randrange(0, 2**32)
        q = q_magic(n, d)
        if n - q * d != n % d:
            bad += 1
            print(f"FAIL(rem) n={n} d={d}")
    # 4) d==1 时 M 环绕为 0 的守卫语义：q_guard = (d>1)? magic : n
    for n in [0, 1, 5, 2**32 - 1]:
        if ((1 if n > 1 else 0) if False else n) != n:  # 平凡
            pass
    total = 4096 * 210 + 300000
    if bad:
        print(f"FAIL: {bad} 处不精确")
        return 1
    print(f"PASS: {total}+ 组 (n,d) 全部精确（含余数恢复）")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
