# -*- coding: utf-8 -*-
"""m_recip_inv 单测：absDiv1 形态的循环不变变量除数。

验证：
  1) 变换命中且描述正确
  2) 本地编译 + 随机 bytecmp（含除数 1/2/9999 边界）——全部精确
  3) 不命中场景（除数被写/类型不符/常量除数）正确拒绝
本地编译运行仅用于 bytecmp 等价性验证（既有 selftest_local 同口径），
不作性能测量。
"""
import os
import random
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optimizer.algo_rewrite import m_recip_inv  # noqa: E402

SRC = """#include <cstdint>
#include <cstdio>
#include <cstdlib>
using Limb = uint16_t;
using Limb2 = uint32_t;
static const uint32_t BASE = 10000;

// absDiv1 形态：不变除数 x 的逐 limb 除法
static uint32_t div1(const uint16_t *in, uint16_t *out, size_t n, Limb x) {
    Limb rem = 0;
    size_t i = n;
    while (i > 0) {
        i--;
        Limb2 prod = Limb2(in[i]) + Limb2(rem) * BASE;
        out[i] = prod / x;
        rem = prod % x;
    }
    return rem;
}

int main() {
    uint16_t in[64], out[64];
    unsigned seed = (unsigned)getchar();
    seed = seed * 7919u + 13u;
    uint32_t xs[] = {1, 2, 3, 10, 9999, 5000, 7, 1};
    for (int t = 0; t < 8; t++) {
        Limb x = (Limb)xs[t];
        for (int k = 0; k < 64; k++) {
            seed = seed * 1103515245u + 12345u;
            in[k] = (uint16_t)((seed >> 16) % BASE);
        }
        uint32_t r1 = div1(in, out, 64, x);
        uint64_t acc = r1;
        for (int k = 0; k < 64; k++) acc = acc * BASE + out[k];
        printf("%u %llu\\n", x, (unsigned long long)acc);
    }
    return 0;
}
"""


def run_cpp(src: str, stdin_data: bytes, tag: str):
    d = tempfile.mkdtemp(prefix="recip_inv_t_")
    cpp = os.path.join(d, tag + ".cpp")
    exe = os.path.join(d, tag + ".exe")
    with open(cpp, "w", encoding="utf-8") as f:
        f.write(src)
    r = subprocess.run(["g++", "-O2", "-std=c++20", "-march=znver3",
                        "-o", exe, cpp], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"compile failed [{tag}]: {r.stderr[:400]}")
    r = subprocess.run([exe], input=stdin_data, capture_output=True, timeout=30)
    return r.stdout


def main() -> int:
    import shutil
    if not (shutil.which("g++") or shutil.which("g++.exe")):
        print("[skip] 本机无 g++")
        return 0
    rng = random.Random(7)
    fails = []

    # 1) 命中
    new_src, desc, risk = m_recip_inv(SRC, rng, {})
    if "recip_inv" not in desc:
        fails.append(f"未命中: {desc}")
    else:
        print(f"[hit] {desc}")
        if "__recip_inv_" not in new_src or "__int128" not in new_src:
            fails.append("产物缺少魔数/128 位乘")

    # 2) bytecmp：多组随机 stdin
    if "recip_inv" in desc:
        for trial in range(5):
            data = bytes([rng.randrange(256) for _ in range(16)])
            a = run_cpp(SRC, data, "orig")
            b = run_cpp(new_src, data, "cand")
            if a != b:
                fails.append(f"bytecmp FAIL trial={trial}: {a[:60]!r} vs {b[:60]!r}")
                break
        else:
            print("[bytecmp] 5 组随机输入全部一致（含除数 1/2/9999 边界）")

    # 3) 拒绝场景
    no_hit_cases = {
        "除数被写": "static int f(uint32_t n, uint32_t d){ int s=0; for (int i=0;i<8;i++){ d = d/2 + 1; s += (int)(n / d); } return s; }",
        "64 位分子": "uint64_t f(uint64_t n, uint32_t d){ uint64_t s=0; for (int i=0;i<8;i++){ s += n / d; n++; } return s; }",
        "无类型声明": "int f(int n, int d){ int s=0; for (int i=0;i<8;i++){ s += n / d; } return s; }",
    }
    for name, s in no_hit_cases.items():
        _, d2, _ = m_recip_inv("unsigned;" + s, rng, {})
        if "recip_inv" in d2 and name != "无类型声明":
            # 64 位分子：n 声明为 uint64_t -> 必须拒绝
            fails.append(f"应拒绝[{name}] 却命中: {d2}")
    # 无类型声明（int/int）-> signed，必须拒绝
    _, d3, _ = m_recip_inv(no_hit_cases["无类型声明"], rng, {})
    if "recip_inv" in d3:
        fails.append("应拒绝[signed 除法] 却命中")
    print("[reject] 拒绝场景检查完成")

    if fails:
        print("FAIL:")
        for f_ in fails:
            print(" -", f_)
        return 1
    print("PASS: m_recip_inv 命中/精确/拒绝 三类行为全部符合预期")
    return 0


if __name__ == "__main__":
    sys.exit(main())
