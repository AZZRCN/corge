#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
selftest_local.py — optimizer 本地闭环自检（无需 VM）

验证项：
  1. 规则加载（>=5 条：scan/hex_parse/carry/ memcpy/dec_short*2）
  2. 规则 match 对已知特征源码能命中
  3. generator 注入不破坏编译、不重复注入、不注入 pragma optimize
  4. search 闭环：编译(-march=znver3) + bytecmp 闸门可跑
  5. 端到端 bytecmp：HEX ADD 基线 与 DEC ADD 基线 经规则改写后均逐字节一致

用法：python selftest_local.py
退出码 0=全过，1=有失败
"""
import os
import sys
import tempfile
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))  # 父目录，使 `optimizer.xxx` 可解析

from optimizer.core import load_builtin_rules, all_rules, rules_for
from optimizer.generator import generate_candidate
import profiler.driver as driver
import profiler.gate as gate

PASS = []
FAIL = []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'+' if cond else 'x'}] {name}" + (f" -- {detail}" if detail else ""))


def _find_input():
    """优先用真实 HEX ADD 测试用例；否则造 stub。"""
    cands = [
        os.path.join(os.path.dirname(os.path.dirname(HERE)), "work_hexadd_test.in"),
        r"D:\avx2_opt\work_hexadd_test.in",
        r"D:\precious_speed\hex_best\hexadd_test.in",
    ]
    for c in cands:
        if os.path.isfile(c):
            return c
    return None


def _make_stub_input(tmp):
    p = os.path.join(tmp, "stub.in")
    with open(p, "w") as f:
        f.write("2\nff\n01\nab\ncd\n")
    return p


def _real_path(*parts):
    cands = [
        os.path.join(os.path.dirname(os.path.dirname(HERE)), *parts),
        os.path.join(r"D:\avx2_opt", *parts),
        os.path.join(r"D:\precious_speed", *parts),
    ]
    for c in cands:
        if os.path.isfile(c):
            return c
    return None


def _e2e(target_hint, src_path):
    """对某个基线跑 search 闭环，验证候选 bytecmp 一致。返回 (passed, detail)。"""
    src = src_path
    with open(src) as f:
        src_text = f.read()
    tmp = tempfile.mkdtemp(prefix="opt_self_")
    try:
        from optimizer.search import Searcher
        s = Searcher(target_arch="znver3", remote=False, workdir=tmp, verbose=False)
        res = s.run(src_text, _find_input() or _make_stub_input(tmp),
                    target_hint=target_hint, max_rounds=3)
        if "best_src" not in res or not res["best_src"]:
            return False, "search 未返回 best_src"
        base_exe = os.path.join(tmp, "baseChk.exe")
        cand_exe = os.path.join(tmp, "candChk.exe")
        driver.compile_local(src, base_exe, "znver3")
        cand_cpp = os.path.join(tmp, "candChk.cpp")
        with open(cand_cpp, "w") as f:
            f.write(res["best_src"])
        driver.compile_local(cand_cpp, cand_exe, "znver3")
        inp = _find_input() or _make_stub_input(tmp)
        g = gate.gate(base_exe, cand_exe, inp)
        return g["passed"], f"failures={g.get('failures')}; rounds={len(res['rounds'])}"
    except Exception as e:
        return False, f"EXC:{e}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    print("=== optimizer 本地自检 ===")
    # 1) 规则加载
    n = load_builtin_rules()
    check("规则加载 >=5", len(all_rules()) >= 5, f"loaded={len(all_rules())}")

    # 2) match 命中
    hex_src = "uint64_t val=0; for(int i=0;i<n;++i) val = val*16 + hex2int(s[i]);"
    rules = rules_for("hex_add")
    hit = [r.name for r in rules if r.match(hex_src)]
    check("hex_parse_simd 命中", "hex_parse_simd" in hit, f"hit={hit}")

    carry_src = "unsigned carry=0; for(int i=0;i<n;++i){ r[i]=a[i]+b[i]+carry; carry=r[i]>>64; }"
    hit2 = [r.name for r in all_rules() if r.match(carry_src)]
    check("carry_chain_adc 命中", "carry_chain_adc" in hit2, f"hit={hit2}")

    dec_src = ("static inline uint64_t parse_u64(const char* s, int n) {\n"
               "    uint64_t v = 0;\n"
               "    for (int i = 0; i < n; ++i) v = v * 10 + uint64_t(s[i] - '0');\n"
               "    return v;\n}")
    hit3 = [r.name for r in rules_for("dec_add") if r.match(dec_src)]
    check("dec_short_parse 命中", "dec_short_parse" in hit3, f"hit={hit3}")

    # 3) generator 注入 + 防重复 + 铁律
    base = "#include <cstdint>\nuint64_t f(){return 0;}\n"
    cand1, _ = generate_candidate(base, "carry_chain_adc")
    cand2, _ = generate_candidate(cand1, "carry_chain_adc")
    check("generator 首次注入", "adc_limb" in cand1 and "carry_chain_adc" in cand1)
    check("generator 防重复注入", cand1 == cand2)
    check("generator 不注入 pragma optimize", "#pragma GCC optimize" not in cand1)
    check("generator 注入 pragma target", '#pragma GCC target("avx2' in cand1)

    # 4)+5) 端到端：HEX 基线 + DEC 基线 均 bytecmp 一致
    hex_real = _real_path("precious_speed", "hex_best", "add.cpp")
    if hex_real:
        ok, d = _e2e("hex_add", hex_real)
        check("HEX ADD 端到端 bytecmp", ok, d)
    else:
        print("  [skip] 未找到 HEX add.cpp")

    dec_real = _real_path("precious_speed", "dec_best", "add_opt.cpp")
    if dec_real:
        ok, d = _e2e("dec_add", dec_real)
        check("DEC ADD 端到端 bytecmp", ok, d)
    else:
        print("  [skip] 未找到 DEC add_opt.cpp")

    print(f"\n=== 结果: {len(PASS)} 过, {len(FAIL)} 失败 ===")
    if FAIL:
        print("失败项:", FAIL)
        return 1
    print("全部通过 ✓")
    return 0


if __name__ == "__main__":
    sys.exit(main())
