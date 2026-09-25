# 优化器强化总览计划（2026-09-13 定稿）

## 使命

通用源码级优化器：对**任意** C++ 程序，在**目标平台约束**下产出**静态可推导的
墙钟最快**代码。禁止对任何特定源文件特调；通用模式可由具体案例归纳，
但必须以数据/规则形式进优化器。

## 核心公式（墙钟静态估计，固定频率假设）

```
T_wall = (cycles_alu + cycles_mem + cycles_div + cycles_branch + cycles_syscall) / f_target

cycles_alu     : port 约束列表调度 makespan（已有 v2，待升级为分解式）
cycles_mem     : Σ miss次数(层级) × miss_penalty(层级, profile)
                 miss 概率按访问模式修正：stride流+预取 → 大幅下降；gather/chase → 无修正
cycles_div     : Σ div次数(位宽) × div_rpt(位宽, profile)   ← 除法器非全流水，独占资源
cycles_branch  : Σ 可疑分支数 × mispredict_penalty(profile)（启发式：数据依赖分支才计）
cycles_syscall : 已有（syscall 模式匹配）
```

每一项都是**可归因的分解项**——每次采纳优化必须给出 receipt：
约束集 + 各项前后对比 + 采纳理由。不许只报总分。

## 平台差异模拟（Ubuntu vs Windows，同编译器不同目标）

**事实**：同一 g++ 在 x86_64-pc-windows-gnu 与 x86_64-linux-gnu 两个 target 下
代码生成不同（ABI 不同 → 易失寄存器集合不同 → 寄存器分配/溢出/指令选择不同）。
mingw 本机编译测的是 Windows ABI 的代码，不是 Ubuntu 目标的代码。

**方案 — 工具链绑定层**（profiler/toolchain.py）：
- profile 声明 `abi`（部署目标）+ `toolchains`（可用编译通道）。
- 通道三种：`local`（本机 mingw，Windows ABI，快、粗）、
  `remote_ssh`（.55 VM 的 Linux g++，Ubuntu ABI，与部署一致，慢、准）、
  `cross`（本机 cross 工具链，若装了 x86_64-linux-gnu-gcc）。
- 静态模型的 compile+objdump 走指定通道；结果元数据带 `{abi, toolchain}`
  —— Windows ABI 的数字**只许标注为近似**，Ubuntu ABI 才是部署真值口径。

## 分层架构（巨兽结构，各层可独立替换）

```
L0 约束层   optimizer/targets/*.json        平台常数（ISA/缓存/miss/除法器/分支/频率/ABI）
L1 工具链层 profiler/toolchain.py            编译通道绑定（local/remote/cross），ABI 元数据
L2 分析层   optimizer/graph/*               GIMPLE DAG + cache/stream/div/branch 分析（自动分析）
L3 代价层   profiler/cost_local.py          v3 分解式墙钟估计（唯一适应度）
L4 变换层   optimizer/mutators.py           约束闸门 mutator（能力声明：需要 avx2? adx? …）
L5 搜索层   optimizer/heuristic_search.py   多目标：主=est_wall，tie=Ir，安全闸=正确性
L6 验证层   profiler/callgrind.py + VM      Ir 一致性背书 + 正确性 oracle
```

## 预展开（P3）定位

graph 构建前的**源码级预处理**：单用小函数内联展开 + 热循环白名单展开，
使 L2 分析层看到更完整的直线代码。预展开本身不改语义（保守规则），
展开收益交给 L3 判定。入口：optimizer/preexpand.py。

## 实施阶段

| 阶段 | 内容 | 状态 |
|---|---|---|
| P0 | 目标 profile 系统 + 预取建模（detect_stream/prefetch_plan/miss_prob 修正）| ✅ 2026-09-13 |
| P1 | 工具链绑定层 + v3 分解式代价模型（div/branch 项，receipt 输出）| 本轮 |
| P2 | mutator 能力闸门（按 profile ISA 能力启用/禁用变换）| 待做 |
| P3 | 预展开 pass（内联+展开预处理）| 待做 |
| P4 | 搜索层接 v3 + receipt 全链路 | 待做 |
| P5 | VM 验证回环（Ubuntu ABI 编译 + Ir 背书 + oracle 正确性）| 待做 |

## 度量纪律（不变）

- 所有 cycles 数字 = 静态估计，标注"未实测"。
- Ir（VM callgrind）只作指令数一致性背书，不判方向。
- 换平台 = 换 profile JSON + penalty 表 + 工具链通道，优化器代码零改动。
