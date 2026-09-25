# CORGE — CPP Forge

**C**++ **FORGE** —— 一个源码级启发式优化器：把普通 C++ 源码锻造成面向目标微架构（x86-64 / AMD Zen3, `-march=znver3`）的最快形态。

## 它做什么

CORGE 不改算法语义，只做**可证明等价**的源码变换。核心循环：

1. **图分析**：GCC GIMPLE dump → def-use DAG，标注操作宽度、访存、循环携带依赖；
2. **变换**：28 个 mutator（SIMD 向量化、循环分块、对齐注入、不变量外提、强度削减、进位链改写、循环不变除数→魔数倒数、相邻 128b 载入合并为 256b 等）；
3. **代价模型**：Zen3 静态模型（延迟 + 端口吞吐 + MLP miss 模型）作搜索期快适应度；
4. **收口**：VM 上 callgrind 实测指令数（Ir）作真值，bytecmp 逐字节比对作正确性闸门。

每个候选变换都要过三关：数学可证（先证明精确性再放行）、模型排序、VM 实测不回退。

## 快速开始

```bash
# 离线自检（无需 VM）
python -m optimizer.selftest_local

# 回归测试：靶核 × 算子 全矩阵
python -m optimizer.regress.run_regress

# 对单个源码跑优化搜索
python optimize.py --src your_code.cpp
```

依赖：Python 3.11+；完整功能需可 SSH 的 Linux VM（g++ + valgrind/callgrind）。

## 仓库结构

```
optimizer/        核心包：graph 分析、mutators、启发式搜索、回归框架
profiler/         代价模型（Zen3 静态模型 + callgrind 收口）
gcc_m/            GCC 魔改实验（GIMPLE 级反向变换，实验性）
tools/            验证脚本
ROADMAP.md        路线图与进度日志
ARCHITECTURE.md   架构说明
```

## 设计原则

- **不赌闸门**：有损风险的变换先做数学证明，等价性再由 bytecmp + Ir 双闸门兜底；
- **收据文化**：每个优化决策留下可复查的实测数据，不靠推理自洽；
- **通用性优先**：面向模式而非面向具体题目——手写技巧应被泛化成可复用变换。
