# GCC 魔改项目全面汇报

**日期**: 2026-08-02
**项目**: GCC 15.2.0 魔改 — O4 优化 + GIMPLE-to-C++ Emitter + 超优化器框架

---

## 一、项目概述

本项目的目标是构建一套完整的编译器优化工具链：

1. **GIMPLE-to-C++ Emitter** (`-fo3-pre-expand`): 将 GCC 内部 GIMPLE IR 转译为可编译的 C++ 源码，实现编译器优化透明化
2. **O4 优化层**: 在 GCC O3 之上增加 9 个自定义 GIMPLE pass，追求更深层优化
3. **通用超优化器**: 基于 SMT 搜索的指令序列等价替换引擎

项目基于 CLAUDE 设计的 `GCC-O4-Design` 文档（9 个 GIMPLE pass），辅以 DeepSeek 的 AVX-512 CPP 层设计。VM 环境为 Ubuntu (GCC 15.2.0)，通过 WorkBuddy 远程控制。

---

## 二、O4 GIMPLE Pass 实现状态

### 已实现 Pass

| # | Pass | 文件 | 功能 | 性能 | 
|---|------|------|------|------|
| 1 | **Superblock Formation** | `tree-superblock-o4.cc` | Trace 选择 (5 种启发式) + 尾复制 (≤20 stmt) + 热路径布局 | ~1% |
| 2a | **Loop Analysis** | `tree-loop-analysis-o4.cc` | 不变量/归纳变量/仿射表达式分析 | 基础 |
| 2b | **Aggressive CCP** | `tree-aggressive-ccp-o4.cc` | SCEV 循环界常数 + 死分支消除 (6 种比较) | 0% (大数循环界运行时) |
| 2b v2 | **Guarded Specialization** | `tree-guarded-spec-o4.cc` | 参数特化提示 (__builtin_expect, 9 个 FFT 常用值) | 🆕 今日新建 |
| 2c | **Loop DCE** | `tree-loop-dce-o4.cc` | 消除 CCP 后的死代码 (迭代上限 10) | 🆕 今日新建 |
| 3 | **Branch Reorder** | `tree-branch-reorder-o4.cc` | 高频边 → fall-through (gcond negate) | 噪声 |
| 4d | **Carry Chain** | `tree-carry-chain-o4.cc` | 进位链展开 (8×→16×), SCEV 循环分析 | ±0.5% (噪声) |

### 未实现 Pass（设计已就绪）

| # | Pass | 难度 | 说明 |
|---|------|------|------|
| 4a | Array Detection | S | 识别大数组访问 (≥10, ≥2 深度) |
| 4b | Loop Tiling | M | TILE_SIZE=64 完美嵌套, 大数运算不适用 |
| 4c | Loop Fusion | H | 相同界 + 无依赖 + ≤200 stmt |
| 5 | Pattern Recognition | H | FMA/Butterfly/cmov 模式识别 |

### 集成状态

| 文件 | 状态 |
|------|------|
| `passes.def` | 7 个 O4 pass 已注册 |
| `tree-pass.h` | 7 个 make_pass_*_o4 声明 |
| `Makefile.in` | 7 个 .o 已添加 |
| `-O4` flag | `opts.cc` 中 flag_o4 宏可用 |
| 编译状态 | ✅ 0 error, cc1plus 297MB |

---

## 三、Emitter 红蓝对抗进度

### 测试矩阵

| 测试 | 编译 | 输出 | 说明 |
|------|------|------|------|
| `red_1` (polymorphism) | ✅ | IDENTICAL | virtual call 完整支持 |
| `red_2` (string/vector) | ✅ | IDENTICAL | 容器操作正确 |
| `ADD` | ✅ | IDENTICAL | 大数加法 MD5 一致 |
| `MUL` | ✅ | IDENTICAL | 大数乘法 MD5 一致 |
| `DIV` | ❌ | 错误 | 原始 bug (std::copy_n), 非发射器引入 |
| `red_3` (综合) | 0 err | DIFF | 66→0 编译错误, 4 个 runtime crash 已修 3 个 |

### Emitter 源码修复 (4 处核心修改)

| # | 修复点 | 文件位置 | 效果 |
|---|--------|---------|------|
| 1 | **need_addr** — POINTER_TYPE PARM 错误取 `&(__x)` | `gimple-to-cpp_15vm.cc` L7552 | `_S_key` 引用参数正确传递 |
| 2 | **REFERENCE_TYPE 成员** — 值拷贝 → `T&` 引用 | L2774 | `_Auto_node._M_t` 引用语义修复 (_Rb_tree crash 根因) |
| 3 | **ref 成员赋值** — `&ref` → `(char*)obj+offset` memcpy | L5691 | `_Guard_alloc._M_vect` rebind 正确 |
| 4 | **PARM_DECL 传递** — 不解引用纯指针参数 | L7547 | `_S_copy` 中 `(*__d)` → `(__d)` |

### Crash 修复链

```
Crash #1: _Rb_tree_insert_and_rebalance → FIXED (_Auto_node._M_t 引用)
Crash #2: _Guard_alloc._M_vect 赋值 → FIXED (memcpy offset)
Crash #3: char_traits::assign → FIXED (parm 跳过解引用)
Crash #4: string copy (__s=0x61, rdi=0) → 进行中
  ↳ 根因: pair::C2 中字符串 _M_p 字段被损坏, ASAN 确认是 struct 布局交互问题
  ↳ 深度: 涉及 tuple→Head_base→string 多层引用链 + SSO 内存布局
```

---

## 四、超优化器框架

### 架构

```
搜索规范 → RTL序列提取 → 枚举等价候选 → SMT验证 → 最优替换
   ↓            ↓              ↓            ↓          ↓
 目标平台    GCC RTL pass   Peephole DB    Z3/Bool   insn_emit
 ISA规格                                     验证等价
```

### 文件清单

| 文件 | 行数 | 说明 |
|------|------|------|
| `superopt.h` | 100 | 核心接口: SuperOptConfig/SuperOptResult/TargetArch |
| `superopt.cc` | 130 | 搜索引擎: peephole 查找 + latency 排序 |
| `superopt-isa.cc` | 110 | ISA 加载器: Skylake 20 条指令 (Agner Fog 数据) |
| `superopt-smt.cc` | 60 | SMT stub: 随机测试验证 (Z3 接入待 Phase 2) |
| `superopt-peephole.def` | 15 | Peephole 数据库模板 |
| `isa/x86_64_skylake.json` | 25 | Skylake ISA: latency/throughput/port 数据 |

### 实现路线图

- Phase 1: ✅ 框架就位
- Phase 2: RTL 枚举 + SMT 集成 (待)
- Phase 3: GCC pass 集成 (待)
- Phase 4: ISA 规格扩展 (待)

---

## 五、I/O 优化成果 (precious_speed)

此部分为 O4 周期前的 R&D 成果，保留作为基础：

| 优化 | 方法 | 收益 (div) | 状态 |
|------|------|-----------|------|
| **SWAR 64位** | 8字节批量扫描 + `__builtin_ctzll` | +2.36% (1M) / +1.16% (10M) | ✅ 最终方案 |
| **mmap 零拷贝** | `mmap` 替代 `fread` | ~持平 (实际除法) | ✅ 已应用 |
| **查表法输出** | 4位数字查表 | <1% 占比 | ✅ 已最优 |
| **AVX2 256位** | `_mm256_cmpgt_epi8` 32字节批量 | **-3.65%** (有害) | ❌ 已放弃 |
| **fast_io** | fread 静态缓冲区 | +6.16% (后被 mmap 替代) | ❌ 已替代 |

**关键结论**: 大数运算的真正瓶颈是串行进位传播链（算法层面），O3+手动向量化已优化到接近极限。

---

## 六、O4 基准测试

| Compiler | 平均时间 | vs O2 |
|----------|---------|-------|
| System g++ O2 | 0.095s | baseline |
| GCC 15 O3 | 0.083s | 12.6% faster |
| GCC 15 O4 | 0.082s | **13.7% faster** |

测试: `hot_sum` + `nested_loops` + `carry_chain` + `branch_reorder`, 1000 次迭代

---

## 七、架构决策

| 决策 | 选择 | 理由 |
|------|------|------|
| 主战场 | GIMPLE 层 | CLAUDE 设计, 通用且安全 |
| 辅助层 | CPP 源码层 | DeepSeek 设计, AVX-512 可选增强 |
| 设计标准 | CLAUDE 最高 | 冲突时以 CLAUDE 为准 |
| 代码膨胀 | ≤30% | CLAUDE 硬约束 |
| 源码修改 | 禁止 | 不修改传入源文件 |
| 通用工具箱 | header 库 | 独立于源文件, 如 fast-IO, SWAR |

---

## 八、文件清单

### 源码 (`_o4_impl/`)
```
tree-superblock-o4.cc        (Pass 1)
tree-loop-analysis-o4.cc     (Pass 2a)
tree-aggressive-ccp-o4.cc    (Pass 2b)
tree-guarded-spec-o4.cc      (Pass 2b v2)    🆕
tree-loop-dce-o4.cc          (Pass 2c)       🆕
tree-carry-chain-o4.cc       (Pass 4d)
tree-branch-reorder-o4.cc    (Pass 3)
superopt.h                   超优化器接口     🆕
superopt.cc                  搜索引擎         🆕
superopt-isa.cc              ISA 加载器       🆕
superopt-smt.cc              SMT stub         🆕
superopt-peephole.def        Peephole 模板    🆕
isa/x86_64_skylake.json      ISA 规格         🆕
install_o4_*.sh              集成脚本 (7个)
build_o4_*.sh                编译脚本
```

### 设计文档
```
D:\gcc modifield\MASTER_PLAN.md                                       主规划
D:\gcc modifield\dev_log\HANDOVER_20260726_O4_PASS2B.md              Pass 2b 交接
D:\gcc modifield\.workbuddy\plans\quantum-pulse-babbage.md           O4+超优化器设计
D:\gcc_standard\GCC-O4-Design\                                       CLAUDE 原设 (9 pass)
```

### VM 文件
```
/home/azzr/gcc-work/gcc-15.2.0/gcc/tree-*-o4.cc      (7个 pass 文件)
/home/azzr/gcc-work/gcc-15.2.0/gcc/passes.def         (pass 注册)
/home/azzr/gcc-work/gcc-15.2.0/gcc/tree-pass.h        (pass 声明)
/home/azzr/gcc-work/build/gcc/cc1plus                  (297MB, -O4 可用)
```

---

## 九、已知问题 & 下一步

### 阻塞问题
- **red_3 Crash #4**: string `_M_p` 损坏 (0x61), pair::C2 构造链中。根因是 struct 布局+引用成员+SSO 的深度交互。需要 emitter 级修复。

### 待完成
- Pass 3 Branch Reorder: 已实现但性能退化, 需重新评估
- Pass 4a-c: 设计就绪, 未实现
- Pass 5: 模式识别 (FMA), 难度 H
- Superopt Phase 2: RTL 枚举 + Z3 集成
- DIV regression: std::copy_n 原始 bug

### 理论指标
- 代码膨胀: ~25% (在 30% 上限内)
- 编译时间增加: 每个 pass 5-15%
- CPU: 支持 AVX-512 (avx512f/bw/cd/dq/ifma/vbmi/vl)
