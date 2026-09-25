# optimizer/evaluator.py
#
# 统一评估器（2026-09-25 用户指令"增强评估器"）：
#   输入源码 -> 输出结构化诊断 + 人类可读报告
#   组成 = 等待链形态 + 优化前景（三界下限/headroom）+ 算法级建议
#          + 算法常数估算（每迭代 cycles 下限，即"这算法天生多贵"）
#
# 用法：
#   from optimizer.evaluator import evaluate, render_report
#   rep = evaluate(src)          # dict
#   print(render_report(rep))    # markdown
#   python optimizer/evaluator.py <file.cpp>   # CLI 直读文件

from __future__ import annotations
import io
import os
import re
import sys
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optimizer.graph.wait_chain import (  # noqa: E402
    analyze_wait_chains, estimate_lower_bound, load_profile)
import optimizer.algorithmic as _algo  # noqa: E402


def evaluate(src: str, prof_name: str = "zen3_7b13") -> Dict:
    """统一评估。所有数字均为静态理论估算，未实测（7B13 无真机）。"""
    prof = load_profile(prof_name)
    wc = analyze_wait_chains(src, prof)
    lb = estimate_lower_bound(src, prof)
    algo = _algo.suggest(src, wc)

    # 算法常数 = 每迭代不可压下限（cycles）。三类界各代表一种"天生成本"：
    #   lat_bound  依赖串行性（链多长就多贵）
    #   tput_bound 指令吞吐（算术密度）
    #   mem_bound  带宽（字节/64B每cy）
    # mem_carried 链抬高 lat_bound 且封死 SIMD —— 是"换算法才解"的信号
    bottleneck = "latency(等待链)" if lb["lat_bound"] >= max(lb["tput_bound"], lb["mem_bound"]) \
        else ("throughput(算术密度)" if lb["tput_bound"] >= lb["mem_bound"]
              else "bandwidth(访存带宽)")

    # 推荐动作排序：mem_carried 优先级最高（算法层），其余按链型给
    actions: List[Dict] = []
    if wc.vec_blocked:
        actions.append({"priority": 1, "kind": "algorithm",
                        "text": "存在 mem_carried 链 -> 微架构变换无解，先看算法层"
                                "（滚动数组/分块/确定性化），或 restrict 声明无别名"})
    if any(c.kind == "load_use" for c in wc.chains):
        actions.append({"priority": 2, "kind": "microarch",
                        "text": "gather 间接索引 -> prefetch_dist（距离可搜）+ SIMD 批量预取"})
    if any(c.kind == "alu_serial" for c in wc.chains) and not wc.vec_blocked:
        actions.append({"priority": 2, "kind": "microarch",
                        "text": "累加链 -> 多累加器/树形归约破链；或 SIMD 多 lane 累加+horizontal"})
    if algo["auto"]:
        actions.append({"priority": 1, "kind": "algorithm",
                        "text": f"AUTO 规则命中: {[(a['rule'], a['n']) for a in algo['auto']]} "
                                f"-> apply_all 白拿"})
    if not actions:
        actions.append({"priority": 3, "kind": "microarch",
                        "text": "无结构瓶颈 -> 常规算子池（unroll/align/tile）+ VM Ir 收口"})

    return {"wait_chain": wc, "lower_bound": lb, "algo": algo,
            "bottleneck": bottleneck, "actions": sorted(actions, key=lambda a: a["priority"]),
            "profile": prof_name}


def render_report(rep: Dict, title: str = "source") -> str:
    wc, lb = rep["wait_chain"], rep["lower_bound"]
    L = [f"## 评估报告：{title}", ""]
    L.append(f"- 目标平台：{rep['profile']}（静态理论估算，未实测）")
    L.append(f"- 瓶颈类型：**{rep['bottleneck']}**")
    L.append(f"- 向量化：{'被等待链阻断' if wc.vec_blocked else '允许（若访存连续）'}")
    L.append("")
    L.append("### 等待链")
    if wc.chains:
        for c in wc.chains:
            L.append(f"- `{c.kind}` 载体={c.var}  `{c.pattern[:56]}`")
    else:
        L.append("- 无串行链（fully independent）")
    L.append("")
    L.append("### 优化前景（每迭代下限，cycles）")
    L.append(f"| 界 | 值 | 含义 |")
    L.append(f"|---|---|---|")
    L.append(f"| lat_bound | {lb['lat_bound']:.2f} | 等待链串行延迟 |")
    L.append(f"| tput_bound | {lb['tput_bound']:.2f} | 指令吞吐 |")
    L.append(f"| mem_bound | {lb['mem_bound']:.2f} | L1 带宽 |")
    L.append(f"| **lower(下限)** | **{lb['lower']:.2f}** | 三者取 max |")
    L.append(f"| headroom | {lb.get('headroom', 0):.1f}x | 当前估算/下限（供搜索排序） |")
    L.append("")
    if rep["algo"]["auto"] or rep["algo"]["template"]:
        L.append("### 算法级建议")
        for a in rep["algo"]["auto"]:
            L.append(f"- **[AUTO]** {a['rule']} ×{a['n']}：{a['gain']}")
        for t in rep["algo"]["template"]:
            L.append(f"- **[TEMPLATE]** {t['name']}：{t['action'][:120]}（例：{t['example']}）")
        L.append("")
    L.append("### 推荐动作（按优先级）")
    for a in rep["actions"]:
        L.append(f"- P{a['priority']} [{a['kind']}] {a['text']}")
    L.append("")
    return "\n".join(L)


def evaluate_file(path: str) -> str:
    src = open(path, encoding="utf-8", errors="replace").read()
    rep = evaluate(src)
    return render_report(rep, os.path.basename(path))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(evaluate_file(sys.argv[1]))
    else:
        demos = {
            "sum(累加链)": "uint64_t f(const uint64_t* a,size_t n){uint64_t s=0;for(size_t i=0;i<n;++i){s+=a[i];}return s;}",
            "scan(存储携带)": "void g(uint64_t* a,size_t n){for(size_t i=1;i<n;++i){a[i]+=a[i-1];}}",
        }
        for name, s in demos.items():
            print(render_report(evaluate(s), name))
            print("=" * 50)
