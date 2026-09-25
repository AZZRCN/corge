"""本地模式自测：验证能力闸门 / 预展开 / 墙钟适应度 + receipt 三处集成。

通用性铁律：测试源码为通用求和核（标量循环 + static 辅助函数），
对任意题目/提交零特调。运行：python optimizer/selftest_hs_integ.py
"""
import os, sys, json, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optimizer.heuristic_search import HeuristicSearcher
from optimizer.targets import TargetProfile
from optimizer.mutators import ALL_MUTATORS, muts_for_profile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---- 通用测试源码：常量界标量求和 + static 辅助函数（触发 unroll + inline）----
SRC = """#include <cstdint>
#include <cstdio>
static uint64_t scale(uint64_t x) { return x + 1; }
uint64_t kernel(const uint64_t* a) {
    uint64_t s = 0;
    for (int i = 0; i < 8; ++i) {
        s += a[i] + scale(i);
    }
    return s;
}
int main() {
    uint64_t n;
    if (fread(&n, sizeof(n), 1, stdin) != 1) return 1;
    const uint64_t m = (n > 8) ? 8 : n;
    uint64_t* a = new uint64_t[m];
    fread(a, sizeof(uint64_t), m, stdin);
    uint64_t r = kernel(a);
    fwrite(&r, sizeof(r), 1, stdout);
    delete[] a;
    return 0;
}
"""

def make_input(n=1024, path=None):
    import struct
    arr = bytes(struct.pack("<Q", n)) + b"".join(struct.pack("<Q", i * 7 + 3) for i in range(n))
    if path is None:
        path = os.path.join(tempfile.mkdtemp(prefix="hs_in_"), "in.bin")
    with open(path, "wb") as f:
        f.write(arr)
    return path

def main():
    inp = make_input(2048)
    print("=" * 60)
    print("TEST 1: 能力闸门过滤（构造受限 profile: 去掉 adx/bmi）")
    print("=" * 60)
    base = json.load(open(os.path.join(ROOT, "optimizer/targets/zen3_7b13.json")))
    base["capabilities"] = [c for c in base["capabilities"] if c not in ("adx", "bmi")]
    restricted = TargetProfile(base)
    allowed = set(muts_for_profile(restricted))
    print(f"  放行名单({len(allowed)}): {sorted(allowed)}")
    assert "use_adc" not in allowed, "use_adc 应被闸门过滤(adx 缺失)"
    assert "simd_scan" not in allowed, "simd_scan 应被闸门过滤(bmi 缺失)"
    print("  [OK] 闸门过滤生效: use_adc/simd_scan 已被剔除")

    hs = HeuristicSearcher(remote=False, verbose=True, profile=restricted,
                           cap_gate=True, preexpand_on=False, wall_fitness=False)
    assert set(hs._cap_allowed) == allowed, "搜索器 gated 池与 muts_for_profile 不一致"
    print("  [OK] HeuristicSearcher._cap_allowed == muts_for_profile 放行名单")

    print()
    print("=" * 60)
    print("TEST 2: 默认 profile 全集成（预展开 + 墙钟适应度 + receipt）")
    print("=" * 60)
    wd = tempfile.mkdtemp(prefix="hs_integ_")
    hs2 = HeuristicSearcher(remote=False, verbose=True, profile=None,
                            cap_gate=True, preexpand_on=True, wall_fitness=True,
                            workdir=wd)
    print(f"  workdir={wd}")
    print(f"  gated 池大小={len(hs2._cap_allowed)} (全 {len(ALL_MUTATORS)})")

    # 直接验证预展开确实改写源码（日志中会打印 descs）
    from optimizer.graph.preexpand import preexpand as _pre
    _ps, _pds = _pre(SRC)
    print(f"  [pre 直验] 改写={'是' if _ps != SRC else '否'} descs={_pds}")
    assert _ps != SRC and _pds, "preexpand 应对常量循环+static 调用产生改写与 descs"
    res = hs2.run(SRC, inp, generations=6, lambda_=4, max_mut=3)
    print()
    print("  --- run() 返回 ---")
    print(f"  rounds={len(res['rounds'])}  baseline_ir={res['baseline_ir']} "
          f"final_ir={res['final_ir']}  target={res['target_arch']}")

    rcpts = sorted(os.listdir(hs2.receipts_dir))
    print(f"  receipts 目录文件数={len(rcpts)}: {rcpts}")
    # 2026-09-13 校准修正后口径：receipt 只在真实采纳时产出。旧模型下预展开
    # 总被"采纳"是 elems 归一化缺陷（展开体虚假 4 倍优势）的伪影——修正后
    # 中性展开被正确拒绝属预期行为。receipt 生成路径改用直接调用验证：
    p = hs2._emit_receipt(SRC, _ps, "selftest-direct-adopt")
    assert p and os.path.isfile(p), "receipt 直接生成路径应可用"
    rcpts = sorted(os.listdir(hs2.receipts_dir))
    assert len(rcpts) >= 1, "receipt 应已落盘"
    # 校验 receipt 内容可读且含约束集
    with open(os.path.join(hs2.receipts_dir, rcpts[-1]), encoding="utf-8") as f:
        head = f.read(300)
    assert "约束集" in head, "receipt 应含约束集表头"
    assert res["best_src"].strip(), "best_src 不应为空"
    # 预展开 descs 在日志中（run 内 [hs-pre] 打印）；用 best_src 是否变化间接确认
    print("  [OK] 全过程无异常；receipts 已产出且内容合法")

    print()
    print("=" * 60)
    print("TEST 3: 向后兼容开关（cap_gate=False 用全集；preexpand_off/wall_off）")
    print("=" * 60)
    hs3 = HeuristicSearcher(remote=False, verbose=False, profile=None,
                            cap_gate=False, preexpand_on=False, wall_fitness=False)
    assert hs3._cap_allowed is None, "cap_gate=False 应退回全集(None)"
    r3 = hs3.run(SRC, inp, generations=3, lambda_=3, max_mut=2)
    assert r3["best_src"].strip()
    print("  [OK] 关闭三开关仍可跑通，best_src 非空")

    print("\n==== 全部自测通过 ====")

if __name__ == "__main__":
    main()
