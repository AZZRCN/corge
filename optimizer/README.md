# optimizer — avx2_opt 优化器主体（规则引擎 + 搜索闭环）

## 定位

avx2_opt 的"大脑"。读源码 -> 匹配 AVX2 改写规则 -> 生成候选 -> **实测收敛**。
不靠推理自洽，靠 profiler 的 bytecmp(正确性) + callgrind(Ir) 双闸门收口。

## 模块

| 文件 | 职责 |
|---|---|
| `core.py` | Rule 基类 + 注册表 + 特征探测器（match/rewrite 接口） |
| `rules/rule_*.py` | 单文件一规则：扫描/hex解析/进位链/拷贝，粗筛 hint + risk |
| `generator.py` | 把"命中规则"转成**可编译候选**：注入 `#pragma GCC target` + immintrin + SIMD 片段（防重复注入）。**绝不注入 `#pragma GCC optimize`** |
| `search.py` | 搜索闭环：S2 热点 -> 逐规则生成候选 -> 编译(`-march=TARGET`) -> gate(bytecmp) -> callgrind(Ir) -> 只保留 bytecmp 过且 Ir 降的变体 -> 迭代 |
| `../optimize.py` | 顶层 CLI 入口，串 gcc_m(S2) + optimizer + profiler |

## 铁律落点（见 SPEC_AMENDMENTS.md）

- **唯一真值 = callgrind Ir**。本地无 valgrind（Windows）时 Ir=0，仅验证正确性闭环；
  真 Ir 需 `--remote`（VM 可用，`-march=<TARGET>`，绝不用 native）。
- **TARGET ≠ WORKING**：编译统一 `-march=<TARGET_ARCH>`（默认 `znver3` = EPYC 7B13 Zen3）。
- **正确性硬闸门**：bytecmp FAIL 的候选一律丢弃，绝不接受错误改写。
- **禁止 `#pragma GCC optimize`**：generator 只注入 `#pragma GCC target`（LC 合法）。

## 用法

```bash
# 本地验证闭环（无 valgrind，仅正确性 + 候选生成）
python optimize.py --src src.cpp --input cases.in \
    --target-hint hex_add --target-arch znver3 \
    --out best.cpp --report report.json

# 真 Ir 采集（VM 可用，高负载时勿跑以免污染）
python optimize.py --src src.cpp --input cases.in \
    --target-hint hex_add --target-arch znver3 \
    --remote --host 192.168.1.66 --out best.cpp
```

## 规则扩展

新增规则：`rules/rule_xxx.py`
```python
from optimizer.core import make_rule, register
def _match(src): ...          # 返回是否含可改写特征
def _rewrite(src): return src, "note"   # 当前保守形态：标记，SIMD 体由 generator 注入
register(make_rule("xxx", applies_to="hex_add", risk="mid",
                   match_fn=_match, rewrite_fn=_rewrite))
```
SIMD 片段库在 `generator.SIMD_FRAGMENTS`，key 与规则名一致，marker 为 `// [avx2_opt] {key}`。

## 当前状态（2026-08-22）

- 端到端闭环本地跑通：规则加载(4) -> match -> generator 注入 -> 编译(-march=znver3) -> bytecmp PASS。
- 已抓并修 2 个 generator bug（ADC 类型错、重复注入重定义）——证明"候选必须经编译+gate 把关"的设计有效。
- 待办：VM 负载降后跑 `--remote` 取真 Ir，驱动"替换循环体"型 high-risk 规则收敛。
