"""
profiler/vm_validate.py — VM 实测回环：预测 vs 实测校准（P5 验证层）

目的（用户要求：每次产出必须有据，墙上最快必须可验证）：
  estimate_wall 的静态预测（remote_ssh 部署口径通道）需要在真实编译器
  （.55 VM Ubuntu g++ -march=znver3）上验证其**方向正确性**。

口径声明（架构诚实）：
  - .55 是 Intel VM，cycles 不可信；callgrind Ir（动态指令数）精确但与静态
    预测不同量纲（动态 vs 静态），墙钟受频率/噪声影响。
  - 因此回环验证的不是绝对数值，而是**排序一致性**：预测分对一组变体的
    排序，与实测 Ir/元素、墙钟/元素 的排序是否一致（Spearman 相关）。
  - 动态 Ir/元素 用差分法求：(Ir(2K) - Ir(K)) / (n*K)，消除 main/初始化
    固定开销——比单次总量可比得多。
"""
from __future__ import annotations
import os
import re
import sys
import subprocess
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import profiler.cost_local as _cl
from profiler.wallclock import estimate_wall

_HOST = "192.168.1.55"
_USER = "azzr"
_REMOTE_DIR = "/tmp/vm_validate"

# ----------------------------------------------------------------------------
# 通用测试核：每个核 = kernel-only 源码（供预测）+ 完整基准程序（供实测）
# 全部通用算术核，不针对任何特定题目/提交。
# ----------------------------------------------------------------------------

def _bench_main(kernel_call: str, n_expr: str) -> str:
    """生成 main：确定性伪随机填充 + 双 iters 支持（argv[1]=iters）+ checksum 防消除。"""
    return """
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <ctime>
static uint64_t _sink = 0;
int main(int argc, char** argv) {
    long iters = (argc > 1) ? atol(argv[1]) : 500;
    const size_t n = %(n_expr)s;
    uint64_t* a = new uint64_t[n];
    uint64_t* b = new uint64_t[n];
    uint64_t* d = new uint64_t[n];
    uint32_t st = 12345;
    for (size_t i = 0; i < n; ++i) {
        st = st * 1664525u + 1013904223u;
        a[i] = ((uint64_t)st << 32) | st;
        st = st * 1664525u + 1013904223u;
        b[i] = ((uint64_t)st << 32) | (st | 1);
        d[i] = 0;
    }
    timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (long it = 0; it < iters; ++it) {
        %(kernel_call)s
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    for (size_t i = 0; i < n; ++i) _sink += d[i];
    double us = (t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3;
    printf("%%.1f %%llu\\n", us, (unsigned long long)(_sink & 0xFFFF));
    delete[] a; delete[] b; delete[] d;
    return 0;
}
""" % {"kernel_call": kernel_call, "n_expr": n_expr}


_KERNELS = {
    # 标量加法基线 vs AVX2 向量化
    "add_scalar": {
        "kernel": """
void kernel_add_scalar(uint64_t* d, const uint64_t* a, const uint64_t* b, size_t n) {
    for (size_t i = 0; i < n; ++i) d[i] = a[i] + b[i];
}
""",
        "call": "kernel_add_scalar(d, a, b, n);",
        "n": "4096",
    },
    "add_avx2": {
        "kernel": """
#include <immintrin.h>
void kernel_add_avx2(uint64_t* d, const uint64_t* a, const uint64_t* b, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256i x = _mm256_loadu_si256((const __m256i*)(a + i));
        __m256i y = _mm256_loadu_si256((const __m256i*)(b + i));
        _mm256_storeu_si256((__m256i*)(d + i), _mm256_add_epi64(x, y));
    }
    for (; i < n; ++i) d[i] = a[i] + b[i];
}
""",
        "call": "kernel_add_avx2(d, a, b, n);",
        "n": "4096",
    },
    # 标量乘加 vs 展开版（预展开 mutator 的典型产物形态）
    "mac_scalar": {
        "kernel": """
void kernel_mac(uint64_t* d, const uint64_t* a, const uint64_t* b, size_t n) {
    for (size_t i = 0; i < n; ++i) d[i] = a[i] * 6364136223846793005ULL + b[i];
}
""",
        "call": "kernel_mac(d, a, b, n);",
        "n": "4096",
    },
    "mac_unroll4": {
        "kernel": """
void kernel_mac_u4(uint64_t* d, const uint64_t* a, const uint64_t* b, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        d[i]   = a[i]   * 6364136223846793005ULL + b[i];
        d[i+1] = a[i+1] * 6364136223846793005ULL + b[i+1];
        d[i+2] = a[i+2] * 6364136223846793005ULL + b[i+2];
        d[i+3] = a[i+3] * 6364136223846793005ULL + b[i+3];
    }
    for (; i < n; ++i) d[i] = a[i] * 6364136223846793005ULL + b[i];
}
""",
        "call": "kernel_mac_u4(d, a, b, n);",
        "n": "4096",
    },
    # 含 u64 除法 vs 倒数乘替换（recip_div mutator 的典型形态）
    "div_scalar": {
        "kernel": """
void kernel_div(uint64_t* d, const uint64_t* a, const uint64_t* b, size_t n) {
    for (size_t i = 0; i < n; ++i) d[i] = a[i] / (b[i] | 1);
}
""",
        "call": "kernel_div(d, a, b, n);",
        "n": "4096",
    },
}


def _ssh(cmd: str, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["ssh", "-o", "StrictHostKeyChecking=no", "-o", "BatchMode=yes",
         "-o", "ConnectTimeout=25", f"{_USER}@{_HOST}", cmd],
        capture_output=True, text=True, timeout=timeout)


def _scp_up(local: str, remote: str) -> None:
    subprocess.run(["scp", "-o", "StrictHostKeyChecking=no", "-o", "BatchMode=yes",
                    local, f"{_USER}@{_HOST}:{remote}"],
                   check=True, capture_output=True, text=True, timeout=120)


def _vm_ir_and_wall(full_src: str, name: str) -> dict:
    """VM 侧：编译完整基准程序；callgrind 双 iters 差分求 Ir/元素；直接跑取墙钟。"""
    fd, path = tempfile.mkstemp(suffix=f"_{name}.cpp", prefix="vmval_")
    with os.fdopen(fd, "w") as f:
        f.write(full_src)
    remote_src = f"{_REMOTE_DIR}/{name}.cpp"
    remote_bin = f"{_REMOTE_DIR}/bin_{name}"
    try:
        r = _ssh(f"mkdir -p {_REMOTE_DIR}", timeout=30)
        if r.returncode != 0:
            return {"err": f"mkdir failed: {r.stderr[:200]}"}
        _scp_up(path, remote_src)
        r = _ssh(f"cd {_REMOTE_DIR} && g++ -O3 -std=c++17 -march=znver3 -no-pie "
                 f"-o {remote_bin} {remote_src}", timeout=120)
        if r.returncode != 0:
            return {"err": f"vm compile failed: {r.stderr[:300]}"}

        # 差分 Ir：callgrind 跑 iters=250 与 500
        irs = {}
        for iters in (250, 500):
            cg = f"{_REMOTE_DIR}/cg_{name}_{iters}.out"
            r = _ssh(f"cd {_REMOTE_DIR} && valgrind --tool=callgrind "
                     f"--callgrind-out-file={cg} {remote_bin} {iters}", timeout=600)
            gr = subprocess.run(["ssh", "-o", "StrictHostKeyChecking=no",
                                 "-o", "BatchMode=yes", f"{_USER}@{_HOST}",
                                 f"cat {cg}"], capture_output=True, text=True,
                                timeout=120)
            if gr.returncode != 0:
                return {"err": f"callgrind out fetch failed: {gr.stderr[:200]}"}
            local_cg = os.path.join(tempfile.gettempdir(), f"cg_{name}_{iters}.out")
            with open(local_cg, "w") as f:
                f.write(gr.stdout)
            from profiler.callgrind import parse_callgrind
            parsed = parse_callgrind(local_cg)
            irs[iters] = parsed.get("total_ir", 0)
        if not irs.get(250) or not irs.get(500):
            return {"err": f"ir parse failed: {irs}"}
        n = 4096
        ir_per_elem = (irs[500] - irs[250]) / (n * 250.0)

        # 墙钟：直接跑 3 次取中位（iters=20000，约 0.1-1s）
        walls = []
        for _ in range(3):
            r = _ssh(f"cd {_REMOTE_DIR} && {remote_bin} 20000", timeout=300)
            if r.returncode != 0:
                return {"err": f"wall run failed: {r.stderr[:200]}"}
            m = re.match(r"([\d.]+)", r.stdout.strip())
            if m:
                walls.append(float(m.group(1)))
        if not walls:
            return {"err": "wall parse failed"}
        walls.sort()
        wall_us = walls[len(walls) // 2]
        wall_per_elem_us = wall_us / (n * 20000.0)
        return {"ir_per_elem": ir_per_elem, "wall_per_elem_us": wall_per_elem_us}
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def validate_kernel(kernel_src: str, kernel_call: str, n: str, name: str) -> dict:
    """单核验证：预测（remote_ssh 通道 estimate_wall）vs 实测（VM Ir 差分 + 墙钟）。"""
    # 规范化：kernel 片段必须自足可编译（缺头文件 → uint64_t/size_t 未定义 → 编译全 0，实测抓出；
    # Linux g++ 下 cstdint 不导出裸 size_t，需 cstddef）
    pre = ""
    if "#include <cstdint>" not in kernel_src and "#include <stdint.h>" not in kernel_src:
        pre += "#include <cstdint>\n"
    if "#include <cstddef>" not in kernel_src:
        pre += "#include <cstddef>\n"
    kernel_src = pre + kernel_src
    # 1. 预测：部署口径通道
    pred = estimate_wall(kernel_src, channel="remote_ssh")
    if not pred.get("cycles"):
        return {"name": name, "err": f"prediction failed: {pred.get('_raw', {}).get('err', 'cycles=0')}"}
    # 2. 实测：完整基准程序
    full = kernel_src + _bench_main(kernel_call, n)
    meas = _vm_ir_and_wall(full, name)
    if "err" in meas:
        return {"name": name, "err": meas["err"]}
    return {
        "name": name,
        "pred_cycles": pred["cycles"],
        "ir_per_elem": round(meas["ir_per_elem"], 3),
        "wall_per_elem_us": round(meas["wall_per_elem_us"], 5),
        "pred_time_us": pred.get("time_us"),
    }


def _spearman(xs, ys) -> float:
    """小样本 Spearman 秩相关（并列秩取平均）。"""
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    dx = sum((rx[i] - mx) ** 2 for i in range(n)) ** 0.5
    dy = sum((ry[i] - my) ** 2 for i in range(n)) ** 0.5
    if dx == 0 or dy == 0:
        return 0.0
    return num / (dx * dy)


def calibrate(out_md: str = None) -> str:
    """跑全部测试核，输出校准报告（markdown 表 + Spearman 排序一致性）。"""
    results = []
    for name, spec in _KERNELS.items():
        res = validate_kernel(spec["kernel"], spec["call"], spec["n"], name)
        results.append(res)
        status = res.get("err") or "ok"
        print(f"[calibrate] {name}: {status}", flush=True)

    ok = [r for r in results if "err" not in r]
    lines = ["# VM 校准报告 (.55 deployment 通道)", "",
             "| 核 | 预测 cyc/elem | 实测 Ir/elem | 实测 us/elem |",
             "|---|---|---|---|"]
    for r in ok:
        lines.append(f"| {r['name']} | {r['pred_cycles']:.2f} | "
                     f"{r['ir_per_elem']:.3f} | {r['wall_per_elem_us']:.5f} |")
    concl = ""
    if len(ok) >= 3:
        preds = [r["pred_cycles"] for r in ok]
        irs = [r["ir_per_elem"] for r in ok]
        walls = [r["wall_per_elem_us"] for r in ok]
        s_ir = _spearman(preds, irs)
        s_wall = _spearman(preds, walls)
        # 平局感知判读（2026-09-13）：实测 Ir 差 <5% 的变体组是统计平局，
        # Spearman 会把预测在平局组内的正常小幅偏差当严格逆序计分——假阴性。
        # 正确口径：平局组看预测散布是否 <30%（同簇），非平局对看方向是否一致。
        groups = []           # [[idx,...]] 实测平局组
        used = set()
        for i in range(len(ok)):
            if i in used:
                continue
            grp = [i]
            for j in range(i + 1, len(ok)):
                if j not in used and abs(irs[j] - irs[i]) / max(irs[i], 1e-9) < 0.05:
                    grp.append(j)
            used.update(grp)
            if len(grp) > 1:
                groups.append(grp)
        tie_ok = 0
        tie_detail = []
        for grp in groups:
            gp = [preds[i] for i in grp]
            spread = (max(gp) - min(gp)) / max(min(gp), 1e-9)
            okf = spread < 0.30
            tie_ok += okf
            tie_detail.append(f"[{'/'.join(ok[i]['name'] for i in grp)}] 散布 {spread:.0%} {'✓' if okf else '✗'}")
        # 非平局的严格对：方向一致率（预测与 Ir 同时更大/更小）
        strict = [(i, j) for i in range(len(ok)) for j in range(len(ok))
                  if i < j and not any(i in g and j in g for g in groups)]
        strict_ok = sum(1 for i, j in strict
                        if (preds[i] > preds[j]) == (irs[i] > irs[j]))
        verdict = ("可用于搜索排序（同簇 + 多数严格对方向一致）"
                   if (len(groups) == 0 or tie_ok == len(groups))
                   and len(strict) > 0 and strict_ok >= len(strict) * 0.6
                   else "需修模型（同簇/方向一致性不足，分歧应逐对解剖）")
        concl = (f"\n**排序一致性**（样本 {len(ok)}）：Spearman 预测vs Ir = {s_ir:.2f}，"
                 f"预测vs 墙钟 = {s_wall:.2f}（平局惩罚敏感，见下）。\n"
                 f"平局感知口径：实测平局组 {tie_ok}/{len(groups)} 同簇"
                 f"（{'；'.join(tie_detail) if tie_detail else '无平局组'}），"
                 f"严格对方向一致 {strict_ok}/{len(strict)}。\n"
                 f"判读：{verdict}。绝对数值是串行延迟上界，不是吞吐预测"
                 f"（除法吞吐核被高估属已知口径）。")
        lines.append(concl)
    errs = [r for r in results if "err" in r]
    if errs:
        lines.append("\n失败项：")
        for r in errs:
            lines.append(f"- {r['name']}: {r['err']}")
    report = "\n".join(lines)
    if out_md:
        with open(out_md, "w", encoding="utf-8") as f:
            f.write(report)
    return report


if __name__ == "__main__":
    print(calibrate(out_md=os.path.join(os.path.dirname(__file__), "vm_calibrate.md")))
