# 规范修正与补充协议（SPEC_AMENDMENTS）

> 本文件记录对 `ARCHITECTURE.md`（Haiku v0.2 Refined）**已确认**的修正与补充。
> 生效优先级：本文件 > ARCHITECTURE.md（冲突时以本文件为准）。
> 确认人：用户（AZZRCN）+ AI。日期：2026-08-22。

---

## A0. 铁律级前提（覆盖 ARCHITECTURE 多处）

1. **唯一真值 = callgrind `Ir`（指令条数）**。
   - x86-64 二进制指令条数在 Intel/AMD 上**完全一致**（微码不改原始指令数），故 VM 上测的 Ir 直接等于目标机 AMD EPYC 7B13 (Zen3) 的 Ir。
   - VMware 客户机**无虚拟 PMU** → `perf instructions:u` 不可用；墙钟抖动大，不可作真值。
2. **目标平台 TARGET ≠ 工作平台 WORKING**。
   - 优化结果**不因 WORKING 改变**（这是设计硬约束）。
   - Ir 天然跨平台一致 → 主导真值 ✓
   - 墙钟**绝对时长**弃用（WORKING 相关）。
   - 墙钟**相对时长**（`t_user / 1M基准`）保留为辅助指标：消除 WORKING 频率，使相对时长跨平台可比 ✓
3. **禁止 `#pragma GCC optimize`**（LC CE 不支持）。`#pragma GCC target` 可用。
4. **目标平台默认 = AMD EPYC 7B13 (Zen3)**：无 AVX-512，AVX2/256-bit 是物理天花板。

---

## A1. 修正点清单（对应 ARCHITECTURE 章节）

### A1.1 【⑨ 已确认】`-march` 必须门控为 TARGET（修正 7.1 / 8.2 / 9.1 / 11.1）

**原规范问题**：7.1 / 11.1 用 `-march=native`，直接违反"结果不因 WORKING 变"。
因为 O4 pass 的向量化/展开/FMA 决策依赖 `-march` 暴露的 ISA；若用 native，优化器跑在 Intel VM 上就按 Intel 决策、跑在 7B13 上就按 Zen3 决策 → 同一 TARGET 源码产出不同 Ir。

**修正**：
- 7.1 强制编译选项改为：`-O2 -march=<TARGET_ARCH> -fno-fast-math`（TARGET_ARCH 由 TARGET ISA 决定，如 `znver3`/`skylake-avx2`/`x86-64-v3`）。
- 8.2 Vectorization 参数空间随 TARGET 动态裁剪（见 A1.3）。
- 11.1 基准程序**改用 `-O0` 命令行**，优化器生成代码**永不**引入 pragma（自相矛盾已解除）。
- 9.1 示例 cpu 改为 7B13，删除 `avx512f: true`。

### A1.2 【② 已确认】墙钟权重最高 → 改为 Ir 主导（修正 1.2 / 7.6 / 5.1）

**原规范问题**：1.2 原则 1"追求最快墙钟"、7.6 默认 `w1=0.5(wallclock) > w2=0.3(miss) > w3=0.2(callgrind)` 直接违反铁律 A0.1。

**修正**：
- 1.2 原则 1 改为"追求最小 callgrind Ir（跨平台一致真值）"；墙钟仅作辅助异常剔除。
- 7.6 默认权重改为 `w_ir=0.7, w_miss=0.2, w_wall_rel=0.1`（墙钟仅相对时长入权重）。
- 5.1 `--weights` 默认值同步改；且明确第三项是"相对墙钟"而非绝对墙钟。
- 绝对 wallclock_ms 仍采集（report.json 保留），但**不参与 fitness 主导**，仅用于"相对时长异常剔除"（如某候选 wall_rel 暴涨但 Ir 下降，标 suspect 人工复核）。

### A1.3 【③ 已确认】AVX-512 不硬编码删除，按 TARGET 门控（修正 8.2 / 10.1 / 9.1）

**原规范问题**：9.1 把 5950X 标 `"avx512f": true`（错，Zen3 无 512）；8.2 Vectorization 含 `[128,256,512]` 隐含 512 默认可用。

**修正**：
- 8.2 / 10.1 的 `simd_width` 参数空间改为**由 TARGET ISA 决定**：
  - TARGET 支持 512（如 `skylake-avx512`）→ `[128,256,512]`
  - TARGET 仅 AVX2（如 7B13 `znver3` / `x86-64-v3`）→ `[128,256]`（512 被门控剔除）
- 9.1 TARGET 默认 7B13：`"avx512f": false`，明确标注"Zen3 全系无 AVX-512"。
- **铁律备注**：即便 TARGET 支持 512（Zen4+），AVX-512 有频率/宽度切换惩罚，慎用；本项目默认 TARGET 7B13 上 512 物理不存在。

### A1.4 【④ 已确认】pragma 自相矛盾解除（修正 11.1）

- 11.1 基准程序改用 `-O0` 命令行编译，**移除 `#pragma GCC optimize("O0")`**。
- 优化器生成代码永不引入任何 pragma。
- 输入检查（7.1 / 1.3）检测 `#pragma GCC optimize` 仍直接 abort —— 现与基准程序自身一致（基准程序也不用了）。

### A1.5 【⑩ 已确认】TARGET 范围 = A 版（WORKING 支持的 x86-64 子集）

- **A 版（当前实现）**：TARGET ISA ⊆ WORKING CPU 支持的指令集 → WORKING 直接执行二进制，callgrind 直接计数。
  - 覆盖所有真实 x86 目标（7B13 / 5950X / skylake-avx512 等）。
- **B 版（未来，留接口不实现）**：TARGET 含 WORKING 不支持的指令 / 异 ISA → 需 QEMU 用户态 + TCG 指令计数插件（valgrind 不能嵌套 QEMU）。
  - 在 `remote.py` / `callgrind.py` 预留 `backend="qemu"` 抽象，接口定义但不实现。
- **禁止**：TARGET="虚构 AVX-512 平台" 但 WORKING 无 512 → 二进制含 512 指令，WORKING 执行 SIGILL。A 版下该 TARGET 被拒绝（门控在 TARGET 校验阶段）。

### A1.6 【O4 自创·激进设计】写进 8.1 备注

- 明确：O4 选项是**自创**的，实测优化幅度极小（GIMPLE pass 对大数运算在噪声范围 ±0.5%，见 precious_speed MASTER_PLAN 3.1.7 节严谨复测）。
- 因此**需要激进设计**：不能只靠"通用 GIMPLE pass"，必须结合：
  - 策展式源码级变换（SIMD skip_spaces / 滑窗输出等，已验证可提交 LC）
  - GIMPLE→C++ 回译后的后处理（emitter CPP 层优化）
  - 算法级重构（属算法 AI 职责，非优化器）
- 优化器的"代码变换层"应同时支持两种变换来源：**(a) 策展式源码 patch（推荐、可提交）** 与 **(b) GIMPLE pass 参数（实验、需回译）**。

---

## A2. GCC M 流程拆分（新增章节，独立于优化器）

用户要求把定制 GCC（`D:\gcc modifield`，源码树 gcc-11.4.0，含 `gimple-to-cpp.c`）的多步流水线**单拎成可独立调用的部分**，且能用子代理并行处理。

### A2.1 真实流程边界（已实地核实）

定制 GCC 在 `-fo3-pre-expand` 下：所有 GIMPLE pass（含 O4 独有）完成后，
由 `symbol_table::compile()` 调 `gimple_to_cpp_emit_all`（`gcc/gimple-to-cpp.h`）
把所有函数/全局变量以**合法 C++20** 输出、跳过 RTL。VM 上有编译好的 `xg++`：
- VM 路径：`/home/azzr/gcc-work/build/gcc/xg++`，需 `-B/home/azzr/gcc-work/build/gcc/` 指定 cc1plus
- 命令：`xg++ -O3 -fo3-pre-expand -S test.cpp -o test_pre.cpp` → 输出预展开 C++20
- 系统 g++ 收口编译：`/usr/bin/g++ -O2 -std=c++20 test_pre.cpp -o bin`

### A2.2 三个独立可单调用步骤

| 步骤 | 名称 | 输入 | 输出 | 调用命令（VM） | 可并行 |
|---|---|---|---|---|---|
| **S1** | compile_gimple（编译为 GIMPLE） | `src.cpp` | GIMPLE dump（`-fdump-tree-<pass>=<opts>`） | `xg++ -O3 -fo3-pre-expand -fdump-tree-all-raw ... src.cpp` | 多文件并行 |
| **S2** | gimple_diff（PASS 间 diff） | 两个 GIMPLE dump | diff 报告（JSON/文本） | 纯 Python 文本/结构化 diff（本地即可，不依赖 GCC） | 多 pair 并行 |
| **S3** | decompile（GIMPLE→C++ 反编译） | `src.cpp` | 预展开 `*.pre.cpp`（C++20） | `xg++ -O3 -fo3-pre-expand -S src.cpp -o out.pre.cpp` | 多文件并行 |

> S2（diff）是纯 Python，**完全可在本地 Windows 跑**，不依赖 VM / GCC 构建。
> S1 / S3 需要 VM 上编译好的 `xg++`（本地 Windows 这棵 11.4 是源码树，未 build；且 VM 当前不可用 → 脚本封装 + 文档化调用路径，真跑等 VM 回来）。

### A2.3 子代理并行契约

- 每个 S1/S2/S3 作为**独立子代理任务**，主代理只编排 + 审查（符合既有铁律"改代码小事情委派 subagent"）。
- 子代理输入：明确文件路径 + 参数；输出：明确产物路径 + 状态（success/fail + delta）。
- 回退：任一 S 失败 → 该任务标 fail，主代理决定是否重试或人工介入；不连坐其他并行任务。
- 审查：主代理对 S3 产出的 `*.pre.cpp` 做编译验证（-O2） + 功能对拍（gen+对拍）后，才接纳。

### A2.4 与优化器的关系

- 优化器的"代码变换层"可消费 S3 的预展开 C++20 作为**待优化中间表示**（比直接吃原始源码更易做激进变换）。
- 但**提交 LC 的代码**必须用 S3 产出 + 系统 g++ 收口编译，且过 bytecmp 闸门。
- 优化器本身（callgrind 采集/hotspot/变换/闸门）与 GCC M 拆分布局为同工作区两个子系统：`avx2_opt/`（优化器）与 `gcc_m/`（流程拆分封装）。

---

## A3. 待用户最终拍板（非阻塞，已按上述落地）

- ⑩ B 版（QEMU 后端）何时实现？→ 当前留接口，不实现。
- O4 路线（GIMPLE pass）与策展式源码变换的**最终分工**：当前两者并存于变换层，GA 大搜索仅用于策展式变换的参数（因 GIMPLE 路线在 VM callgrind 上跑 5000 次不现实，见 A1.6）。
