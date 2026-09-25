# optimizer/graph/mine_review.py
#
# 结构感知挖掘回顾 —— 验证 GRAPH miner 对现有 rule 覆盖模式的识别能力，
# 并发现 rule 字面匹配的盲区。
#
# 用法：
#   python mine_review.py
#
# 输出：每个真实热点函数的 GRAPH 挖掘结论（模式、lanes、speedup、adopt），
#       并与现有 rule 的"命中条件"对比。

from __future__ import annotations
import os, sys
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "optimizer"))
from optimizer.graph.graph_mine import mine

# 真实热点函数（对应 rules 目录中各 rule 的目标形态）
SAMPLES = {
    "reduce_sum": (
        "uint64_t sum_arr_u64(const uint64_t* a, size_t n){uint64_t s=0;"
        "for(size_t i=0;i<n;++i)s+=a[i];return s;}",
        "rule_reduce_vec_sum (精确签名匹配)"),
    "memzero": (
        "void zero_arr_u64(uint64_t* a, size_t n){"
        "for(size_t i=0;i<n;++i)a[i]=0;}",
        "rule_memzero_256 (精确签名匹配)"),
    "memcpy": (
        "void copy_u64(const uint64_t* a, uint64_t* b, size_t n){"
        "for(size_t i=0;i<n;++i)b[i]=a[i];}",
        "rule_simd_memcpy (正则: out[idx]=src[idx])"),
    "scale": (
        "void scale_u64(uint64_t* a, size_t n){"
        "for(size_t i=0;i<n;++i)a[i]=a[i]*3;}",
        "无 rule 覆盖 (盲区!)"),
    "saxpy": (
        "void saxpy_u64(uint64_t* y, const uint64_t* x, size_t n){"
        "for(size_t i=0;i<n;++i)y[i]=y[i]+x[i];}",
        "无 rule 覆盖 (盲区!)"),
    "hex_format_nibble": (
        "void fmt_hex_u64(uint64_t v, char* out){"
        "for(int i=0;i<16;++i){int sh=(15-i)*4;char nib=(char)((v>>sh)&0xF);"
        "out[i]=(char)(nib<10?nib+'0':nib-10+'a');}}",
        "rule_hex_format_simd (正则: loop16 + &0xF + '0'+'a')"),
    "hex_parse_accum": (
        "uint64_t parse_hex(const char* s, size_t n){uint64_t val=0;"
        "for(size_t i=0;i<n;++i)val=(val<<4)|(uint64_t)(s[i]>='0'&&s[i]<='9'?"
        "s[i]-'0':s[i]-'a'+10);return val;}",
        "rule_hex_parse_simd (正则: val<<4|...)"),
    "dot": (
        "uint64_t dot_u64(const uint64_t* a, const uint64_t* b, size_t n){"
        "uint64_t s=0;for(size_t i=0;i<n;++i)s=s+(a[i]*b[i]);return s;}",
        "无 rule 覆盖 (盲区!)"),
}

def main():
    print("="*72)
    print("GRAPH 结构感知挖掘回顾报告")
    print("="*72)
    adopted = []
    blind = []
    for name, (src, rule_ref) in SAMPLES.items():
        res = mine(src)
        print(f"\n### {name}  [{rule_ref}]")
        if not res["ok"]:
            print("   GRAPH 失败:", res["reason"]); continue
        adopt_any = res["adopt"]
        pats = set()
        for r in res["islands"]:
            for p in r["info"]["patterns"]:
                pats.add(p)
        print(f"   islands={res['n_islands']} "
              f"scalar_cyc={res['total_scalar_cyc']:.0f} "
              f"simd_cyc={res['total_simd_cyc']:.1f} "
              f"speedup={res['speedup']:.2f}x adopt={adopt_any}")
        print(f"   模式: {sorted(pats)}")
        if adopt_any:
            adopted.append((name, res["speedup"]))
        if "无 rule" in rule_ref:
            blind.append((name, res["speedup"], adopt_any))
    print("\n" + "="*72)
    print(f"GRAPH 自动采纳的模式: {len(adopted)}/{len(SAMPLES)}")
    print(f"其中手写 rule 的盲区(无 rule 覆盖): {len(blind)}")
    for n, sp, a in blind:
        print(f"   - {n}: GRAPH speedup={sp:.2f}x, adopt={a} "
              f"{'✅ GRAPH 已补盲' if a else '⚠️ 仍未识别'}")
    print("="*72)

if __name__ == "__main__":
    main()
