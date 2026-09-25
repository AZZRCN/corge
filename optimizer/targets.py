"""目标平台约束系统（Target Profile System）—— 通用、数据驱动。

2026-09-13 用户指令：优化器每次产出优化都必须绑定**实际硬件约束**
（指令集、缓存大小、MISS 惩罚周期等），使同一套优化器在任意目标平台上
只需换 profile 文件即可工作——不允许对任何特定源文件（如 BEST_20260913）
做硬编码特调；通用模式可以由具体案例归纳，但必须以数据/规则形式入档。

设计原则：
1. **数据驱动**：所有平台常数（ISA 能力、缓存层级容量/延迟、miss 惩罚、
   预取器行为、端口模型引用）都放在 optimizer/targets/<name>.json；
   优化器代码零硬编码平台常数。
2. **统一语义**：miss_penalty 为**累加值**（从 L1 miss 起算到该层级驻留的
   总额外周期）。L2=12 表示 L1 miss 但 L2 命中多花 12c；DRAM=242 表示
   一路 miss 到内存约 242c。旧 cost_local(30/200) 与 cache_pass(42/242)
   两套不一致数字，统一取 42/242 口径（来源标注 Zen3 公开延迟量级）。
3. **缺失回退**：profile 文件缺失/字段缺失时回退内置 zen3_7b13 默认值
   并打印警告——绝不静默用错数字。
4. **penalty 表联动**：每份 profile 声明它配套的 per-mnemonic 延迟表
   （penalty_table），cost_local 据此加载，跨平台时表随 profile 一起换。

profile JSON schema (v1):
{
  "schema": 1,
  "name": "zen3_7b13",
  "description": "...",
  "arch": "znver3",                        # g++ -march= 值
  "penalty_table": "zen3_penalty.json",    # optimizer/ 下 per-mnemonic 表
  "isa": {
    "avx2": true, "adx": true, "bmi2": true,
    "vector_width_bits": 256, "mul_width_bits": 64,
    "gpr_width_bits": 64
  },
  "cache": {
    "L1":  {"size_bytes": 32768,  "line_bytes": 64, "latency": 4},
    "L2":  {"size_bytes": 524288, "line_bytes": 64, "latency": 16},
    "L3":  {"size_bytes": 33554432, "line_bytes": 64, "latency": 46},
    "dram": {"latency": 288}
  },
  "miss_penalty": {"L1": 0, "L2": 12, "L3": 42, "DRAM": 242, "unknown": 12},
  "miss_prob": {"L1": 0.0, "L2": 0.15, "L3": 0.5, "DRAM": 0.9, "unknown": 0.3},
  "prefetcher": {
    "hw_l1_stream": true,     # L1 硬件预取器（顺序流）
    "hw_l1_stride": true,     # L1 步长预取器
    "hw_l2_stream": true,
    "sw_distance_divisor": 8, # sw prefetch 距离 = miss_cycles / divisor
    "sw_min_line_elems": 8,   # 距离下限 = line_bytes / elem_bytes
    "stream_miss_prob_factor": 0.4,  # 软件预取命中流模式时 miss_prob 缩放
    "nonstream_penalty_cycles": 1.0  # 无流模式强行 prefetch 的每条惩罚
  }
}
"""
from __future__ import annotations
import json
import os
import sys
from typing import Dict, Optional

_TARGETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "targets")

# 内置默认：zen3_7b13（与 zen3_penalty.json / 旧 cost_local 常数对齐；
# 仅作 profile 文件缺失时的回退，正常运行一律读 JSON）
_BUILTIN_ZEN3_7B13: Dict = {
    "schema": 1,
    "name": "zen3_7b13",
    "description": "AMD EPYC 7B13 (Milan, Zen3) 单核静态约束（内置回退默认）",
    "arch": "znver3",
    "penalty_table": "zen3_penalty.json",
    "isa": {
        "avx2": True, "adx": True, "bmi2": True,
        "vector_width_bits": 256, "mul_width_bits": 64, "gpr_width_bits": 64,
    },
    "cache": {
        "L1": {"size_bytes": 32768, "line_bytes": 64, "latency": 4},
        "L2": {"size_bytes": 524288, "line_bytes": 64, "latency": 16},
        "L3": {"size_bytes": 33554432, "line_bytes": 64, "latency": 46},
        "dram": {"latency": 288},
    },
    "miss_penalty": {"L1": 0, "L2": 12, "L3": 42, "DRAM": 242, "unknown": 12},
    "miss_prob": {"L1": 0.0, "L2": 0.15, "L3": 0.5, "DRAM": 0.9, "unknown": 0.3},
    "prefetcher": {
        "hw_l1_stream": True, "hw_l1_stride": True, "hw_l2_stream": True,
        "sw_distance_divisor": 8, "sw_min_line_elems": 8,
        "stream_miss_prob_factor": 0.4, "nonstream_penalty_cycles": 1.0,
    },
}

_REQUIRED_KEYS = ("name", "arch", "penalty_table", "cache", "miss_penalty")


class TargetProfile:
    """一个目标平台的完整静态约束集。只读视图 + 常用查询方法。"""

    def __init__(self, data: Dict, source: str = "builtin"):
        missing = [k for k in _REQUIRED_KEYS if k not in data]
        if missing:
            raise ValueError(f"target profile 缺字段: {missing} (source={source})")
        self._d = data
        self.source = source  # "builtin" 或 JSON 路径

    # ---- 基本身份 ----
    @property
    def name(self) -> str:
        return self._d["name"]

    @property
    def arch(self) -> str:
        return self._d["arch"]

    @property
    def penalty_table(self) -> str:
        """配套 per-mnemonic 延迟表文件名（位于 optimizer/ 下）。"""
        return self._d["penalty_table"]

    @property
    def raw(self) -> Dict:
        return self._d

    # ---- ISA 能力 ----
    def isa(self, key: str, default=None):
        return self._d.get("isa", {}).get(key, default)

    def has_capability(self, name: str) -> bool:
        """查询目标是否支持某项 ISA 能力（如 'avx2' / 'bmi2' / 'adx'）。

        能力闸门核心方法：mutator 在施加变换前用此方法确认目标平台具备
        该变换所需的指令集（如 AVX2 内建、ADX 进位指令）。

        向后兼容：profile 未声明 capabilities 字段时一律返回 True（老 profile
        无法判定能力，放行所有 mutator，绝不因字段缺失而静默屏蔽优化）。
        """
        caps = self._d.get("capabilities")
        if caps is None:
            return True
        return name in caps

    @property
    def vector_width_bits(self) -> int:
        return int(self.isa("vector_width_bits", 128))

    @property
    def vector_bytes(self) -> int:
        return self.vector_width_bits // 8

    # ---- 缓存层级 ----
    def cache(self, level: str, field: str) -> Optional[int]:
        """level ∈ {L1,L2,L3,dram}（大小写不敏感），field ∈ {size_bytes,line_bytes,latency}。"""
        lv = level.upper() if level.upper() in ("L1", "L2", "L3") else level.lower()
        return self._d.get("cache", {}).get(lv, {}).get(field)

    def cache_size(self, level: str) -> int:
        v = self.cache(level, "size_bytes")
        return int(v) if v is not None else (1 << 62)  # 未知层视作无限大

    @property
    def line_bytes(self) -> int:
        return int(self.cache("L1", "line_bytes") or 64)

    # ---- miss 惩罚 / miss 概率（累加口径，语义见模块 docstring）----
    def miss_penalty(self, level: str) -> int:
        return int(self._d.get("miss_penalty", {}).get(level.upper() if level.upper() in ("L1", "L2", "L3", "DRAM") else level, 12))

    def miss_prob(self, level: str) -> float:
        return float(self._d.get("miss_prob", {}).get(level.upper() if level.upper() in ("L1", "L2", "L3", "DRAM") else level, 0.3))

    # ---- 预取器 ----
    @property
    def prefetcher(self) -> Dict:
        return self._d.get("prefetcher", {})

    def prefetch_distance(self, level: str, elem_bytes: int = 8) -> int:
        """软件预取建议距离（元素个数）：覆盖 miss 延迟 + 至少跨 1 条 cache line。
        L1/unknown 命中层级返回 0（无需软件预取）。"""
        mp = self.miss_penalty(level)
        if level.upper() in ("L1",) or mp <= 0:
            return 0
        divisor = int(self.prefetcher.get("sw_distance_divisor", 8))
        min_line = max(1, self.line_bytes // max(1, elem_bytes))
        return max(min_line, mp // max(1, divisor))

    # ---- 工作集 → 命中层级 ----
    def cache_level_for(self, working_set: int) -> str:
        """按工作集估计主命中层级；working_set<=0 视为 unknown。"""
        if working_set <= 0:
            return "unknown"
        for lv in ("L1", "L2", "L3"):
            if working_set <= self.cache_size(lv):
                return lv
        return "DRAM"

    def describe(self) -> str:
        d = self._d
        return (f"[{d['name']}] arch={d['arch']} penalty_table={d['penalty_table']} "
                f"L1={self.cache_size('L1')>>10}K L2={self.cache_size('L2')>>10}K "
                f"L3={self.cache_size('L3')>>20}M miss(L2/L3/DRAM)="
                f"{self.miss_penalty('L2')}/{self.miss_penalty('L3')}/{self.miss_penalty('DRAM')}c "
                f"src={self.source}")


_CACHE: Dict[str, TargetProfile] = {}


def load(name: Optional[str] = None, warn: bool = True) -> TargetProfile:
    """加载目标 profile。name=None → 默认（第一个 JSON 或内置 zen3_7b13）。
    文件缺失/损坏时回退内置默认并告警（绝不静默）。"""
    cache_key = name or "__default__"
    if cache_key in _CACHE:
        return _CACHE[cache_key]
    if name:
        path = os.path.join(_TARGETS_DIR, f"{name}.json")
        if not os.path.isfile(path):
            if warn:
                print(f"[targets] profile '{name}' 不存在，回退内置 zen3_7b13", file=sys.stderr)
            p = TargetProfile(_BUILTIN_ZEN3_7B13, "builtin")
        else:
            try:
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
                p = TargetProfile(data, path)
            except Exception as e:
                if warn:
                    print(f"[targets] profile '{name}' 加载失败({e})，回退内置 zen3_7b13",
                          file=sys.stderr)
                p = TargetProfile(_BUILTIN_ZEN3_7B13, "builtin")
    else:
        # 默认：targets 目录里第一个合法 JSON；否则内置
        p = None
        try:
            for fn in sorted(os.listdir(_TARGETS_DIR)):
                if fn.endswith(".json"):
                    path = os.path.join(_TARGETS_DIR, fn)
                    try:
                        with open(path, encoding="utf-8") as f:
                            data = json.load(f)
                        p = TargetProfile(data, path)
                        break
                    except Exception:
                        continue
        except OSError:
            pass
        if p is None:
            if warn:
                print("[targets] 无任何 profile 文件，用内置 zen3_7b13", file=sys.stderr)
            p = TargetProfile(_BUILTIN_ZEN3_7B13, "builtin")
    _CACHE[cache_key] = p
    return p


def list_targets() -> list:
    """列出 targets 目录下所有可用 profile 名（含内置回退项标注）。"""
    out = []
    try:
        for fn in sorted(os.listdir(_TARGETS_DIR)):
            if fn.endswith(".json"):
                try:
                    with open(os.path.join(_TARGETS_DIR, fn), encoding="utf-8") as f:
                        d = json.load(f)
                    out.append(d.get("name", fn[:-5]))
                except Exception:
                    out.append(fn[:-5] + " (损坏)")
    except OSError:
        pass
    if not out:
        out.append("zen3_7b13 (builtin)")
    return out


if __name__ == "__main__":
    print("可用 profile:", list_targets())
    p = load()
    print(p.describe())
    print("prefetch_distance(L2) =", p.prefetch_distance("L2"))
    print("prefetch_distance(DRAM) =", p.prefetch_distance("DRAM"))
    print("cache_level_for(64K) =", p.cache_level_for(64 * 1024))
    print("cache_level_for(2M)  =", p.cache_level_for(2 * 1024 * 1024))
