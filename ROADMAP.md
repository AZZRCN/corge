# avx2_opt 技术路线图（ROADMAP）

> 最后更新：2026-08-23（暑假收官版）
> 作者：AZZRCN + AI 协作
> 状态：**暑假交差归档**。precious_speed 收手；avx2_opt 主线可续；gcc modified 融合方向明确。

---

## 0. 一句话总览

三个项目不是独立仓库，而是一个**相互喂养的反馈闭环**：
**precious_speed（P 源码）是验证场 + 基线，avx2_opt 是通用优化决策层，gcc modified 是 IR 落点（预展开 + 反编译）**。
优化后的 P 源码本身成为下一轮优化的更高基线，闭环上升。

---

## 1. 三项目职责边界（铁律，不可混淆）

| 项目 | 路径 | 专职 | 禁区 / 边界 |
|------|------|------|-------------|
| **precious_speed** | `D:\precious_speed` | 竞速代码（Library Checker 大整数题：DEC/HEX/ADD 等）。**当前 LC 全球第一，前无古人、极可能后无来者** | 是 avx2_opt 的**验证靶场**，不是 avx2_opt 的特调对象。可收手，但留口子（见 §6） |
| **avx2_opt** | `D:\avx2_opt` | **通用优化器**：对任意源码成立的结构性改写（指令调度 / 向量化 / 内存布局 / 预取）。产出须能**塌缩成单 CPP** 交付 OJ | ❌ **禁止对 precious 某题做特调**（如"针对 HEX 的专属改写"）。凡只对该算法内核有效的改写，一律不进 avx2_opt |
| **gcc modified** | `D:\avx2_opt\gcc_m`（及 `D:\gcc modifield`） | **预展开 + 反编译器**：GIMPLE↔CPP 双向转换，专注 IR 转换与代码体积压缩 | 不做"优化决策"，只做 IR 转换/压缩。是 avx2_opt 的 IR 底座 |

**相互依赖闭环（核心）**：
```
   precious_speed ──提交竞速/验证收益──► 成为 avx2_opt 的新基线
        ▲                                  │
        │  优化后源码回灌                    │ 优化决策（GRAPH/DAG/调度）
        │                                  ▼
   gcc modified ◄──融合── avx2_opt ──► 作用在 GIMPLE，由 GCC M 吐优化后 CPP
```
- P 是**最严苛验证场**：avx2_opt 任何 pass 先在 P 上实测指令数/cycles 是否下降、正确性是否保持。
- 优化后的 P 不是终点，是**下一轮更高基线**——源码提速 → 进一步优化的动力。
- avx2_opt 通用性铁律不变：pass 对任意源码成立，P 只是验证载体。

---

## 2. 不可动摇的硬约束

### 2.1 通用性铁律
avx2_opt 的所有功能（rule / 挖掘器 / 调度器 / 内存布局 pass）必须**对任意源码成立**。
- 反例（禁止）："识别 HEX 的 nibble 循环 → 专用 SIMD 改写" → 这是 precious 专项，不进 avx2_opt。
- 正例（允许）："识别 `for(){load; binop; store}` 连续访存链 → 通用向量化" → 对任意同类热点成立。

### 2.2 单 CPP 交付铁律（OJ 合规）
- 线上 Library Checker **只允许交单 CPP，不允许交其他内容**（多文件/外部脚本/运行时注入器都不行）。
- 因此 avx2_opt 产物必须能**塌缩成一份纯 C++ 单文件**。
- **推论**：以下手法**不能写进交付产物**（只能作为本地验证环境手段）：
  - 大页 `mmap(MAP_HUGETLB)` / THP（系统调用）
  - 线程绑定 / NUMA 绑定（运行时）
  - 劫持 `new` / 自定义分配器（除非纯源码内静态实现）
  - 需要链接期 flag 的优化（LTO/PGO 由编译环境提供，不写进提交）
- **可进单 CPP 的手法**：`alignas(64)` / `__builtin_assume_aligned` / 循环分块 / `_mm_prefetch` / FTZ 设置（浮点专项）/ 指令重排——这些是源码内合法表达。

### 2.3 度量铁律（2026-08-23 修正：Ir → cycles）
- **目标 = 最小化 znver3 (Zen3 / EPYC 7B13) 上的 cycles**，不是 Ir。
- 原因：AVX2 宽指令 / 未对齐 load / cross-lane shuffle / 端口竞争在 Ir 上记 1 条，但实际有 cycle 惩罚，Ir 守不住速度。
- **两层度量**：
  - 搜索期快适应度 = 本地静态代价模型（`optimizer/zen3_penalty.json`，uops.info + Agner Fog + Haiku 汇编的 Zen3 惩罚表）。
  - 末代真值收口 = cycles 实测。**无 7B13 真机**（VM 无虚拟 PMU），故用静态模型 + Zen3 惩罚清单作准真值，产物标注"未实测 cycles"。将来若有真机用 `perf stat -e cycles,instructions` 回传收口。
- callgrind Ir 降级为"辅助对齐验证"（确认指令条数级别无异常膨胀）。

### 2.4 实测收口铁律
- VM callgrind 取 Ir（`valgrind --tool=callgrind` → 解析 `totals:` 行 Ir 字段），字节级 diff 做正确性闸门。
- **不依赖 LC 回执作真值**（2026-08-14 起铁律）。指令数在 x86-64 二进制下 Intel/AMD 一致，故 VM(Intel) 测量对 Zen3 方向有效（跨架构只差 cycles 不影响 Ir）。

---

## 3. 五层 CPU 性能透视镜（方法论沉淀）

| 层级 | 核心思想 | 能否进 avx2_opt（单CPP+通用） | 落位档位 |
|------|----------|-------------------------------|----------|
| ① 指令 DAG / List Scheduling | 建 def-use DAG，算关键路径 + Slack，用独立指令填非关键路径槽位，隐藏长延迟 | ✅ 纯改写，通用 | **立即做** |
| ② 缓存层：64B 对齐 / 分块 / 预取距离 | 围绕 64B 缓存行重构内存布局与循环边界；prefetch 距离 `= ceil(MemLatency/(Avg_CPI×Issue_Width))` | ✅ `alignas(64)`/分块/prefetch 进 CPP | **立即做（cache 层）** |
| ③ 多核层：原子震荡 / 伪共享 | per-thread accumulator 替代共享原子累加；padding 防伪共享 | ⚠️ per-thread 模式通用但触发窄（需源码有多线程）；padding 进 CPP | **长期列表（多核专项）** |
| ④ 浮点层：Denormal 微码陷阱 | `_MM_SET_FLUSH_ZERO_MODE` / `_MM_SET_DENORMALS_ZERO_MODE` 防微码辅助 | ⚠️ 浮点专项，整数靶场（precious）无效，不默认注入 | **浮点专项 pass（可选）** |
| ⑤ MMU 层：TLB / 大页 | THP / 2MB 对齐降低 Page Walk | ❌ 进不了单 CPP（系统调用/分配器） | **环境手段，不进产物** |

**优先级协商结论（用户 2026-08-23 裁定）**：
- ② cache 层（对齐/分块/预取）是**最大杠杆**（memory stall 动辄几百 cycle，远超 ALU 优化），应与 ① DAG 分析**并列一等**，在同一 List Scheduling 闭环里统一优化。
- 调度权重函数采用 DS 建议：`weight = Latency × (1 - Miss概率)`，把 ALU 层与 cache 层统一进一个 DAG 调度框架。
- ⑤ TLB/大页虽最强但无法进提交，只作本地评测环境（VM 上开 THP 逼近真机）。

**对齐/缓存块粒度准则（设计时硬编码，不运行时探测）**：
- 运行时探测 line size 有害（恒为 64B，分支本身耗流水线）→ 直接 `alignas(64)` 硬编码。
- 行分裂惩罚（跨 64B 边界）→ 对齐消 3~8% 随机访存延迟。
- 伪共享（多核计数器同 line）→ 暴跌 10~100×，需 padding（仅多核路径）。
- 流式分块：每次吃满 8×FP64 / 16×FP32 一条 line，最大化带宽。
- 页着色（A/B 数组差 4KB 整数倍 → 同 set 互驱 → 命中率 90%→10%）：分配时偏移非 4KB 倍数。对我们的 FFT/大整数双缓冲数组直接 relevant。

---

## 4. 已落地资产清单（avx2_opt 当前状态）

### 4.1 GRAPH 引擎（结构感知核心）
- `optimizer/graph/ir_graph.py`：GIMPLE（`gcc -O0 -fdump-tree-gimple`）→ def-use DAG。
  - 节点标注 op/width/mem/role/loop_carried；边 = 数据/控制依赖。
  - SIMD 候选标记（无循环携带依赖子图）。
  - `feature_vector` 输出 ML 特征。
  - **2026-08-23 修复**：GIMPLE 正则不允许 LHS 以 `*` 开头，导致所有 `*ptr=val` store 语句被跳过 → 已修，热点函数不再丢失 store 节点。
- `optimizer/graph/graph_mine.py`：**结构感知挖掘器**（突破 rule 字面匹配天花板）。
  - 切"无循环携带依赖独立子图" → 识别操作链模式：`LOAD_BINOP_STORE` / `STORE_LOAD`(memcpy) / `STORE_CONST`(memzero) / `VECTOR_LOAD`(归约) / `GATHER_LOAD` / `MAC` / `BINOP_FUSE`。
  - SIMD 红利按 AVX2 32B 寄存器 lanes=4 估算，排除 `i*8`/`a+i*8` 指针算术虚高。
  - 保守拦截（宁漏勿误）：8-bit 窄元素（hex_format）、归约累积（hex_parse）被阈值挡下。
- `optimizer/graph/mine_review.py`：验证脚本。**实证补盲**：手写 rule 覆盖 ~5 模式，GRAPH 自动识别 6/8，其中 scale/saxpy/dot 是手写 rule 完全盲区的模式，GRAPH 全部正确补盲。
- `optimizer/graph/GRAPH_MINING.md`：设计/验证文档。

### 4.2 静态代价模型（cycles）
- `optimizer/zen3_penalty.json`：mnemonic→latency(cycles) 机器可读惩罚表（整数 AVX2 + 基础指令），源自 Haiku/Duck.ai 汇编（Agner Fog + AMD 文档）。
- `profiler/cost_local.py`：`estimate_cycles(src, arch)` —— objdump 提取 mnemonic → 查 zen3_penalty → 求和 latency。`estimate`(指令数) 保留作辅助。

### 4.3 ML predictor（已降级为对照代理）
- `optimizer/ml/cycle_predictor.py`：torch MLP（特征 10→64→64→1），GIMPLE→GRAPH→feature→预测 znver3 cycles。
  - 自举数据集 `_gen_hotspot_variants`（程序化热点函数 + `cost_local.estimate_cycles` 标签）。
  - 端到端 train_MSE 3421→570 / test_MSE 3163→647。
- **2026-08-23 裁定**：DS/线上 LLM 均认为纯 ML 优化器不行 → **ML 废除"主优化器"角色，降级为搜索期快适应度对照/加速代理**，主线切回"静态 DAG 分析 + 静态 cycles 模型 + 贪婪 List Scheduling"。已训模型保留不删。

### 4.4 参考仓库（_refs）
- `D:\avx2_opt\_refs\apache\tvm`：AutoTVM learned cost model 标杆。
- `D:\avx2_opt\_refs\facebookresearch\CompilerGym`：RL 优化 LLVM IR + cost model。
- 克隆需 `git -c http.sslVerify=false -c http.schannelCheckRevoke=false clone`（Windows schannel 吊销检查规避）。

### 4.5 其它已落地
- `optimizer/rules/rule_hex_format_simd.py`：doubao hex_format 候选落地（49→31c），bytecmp 12/12 通过。**注意**：此 rule 是早期"验证框架"产物，按通用性铁律应审视是否泛化为通用 nibble→ASCII 模式，而非 HEX 特调。
- `ASM_PROOF_2026-08-23.md`：汇编实证（手写规则 vs -O3 真 SIMD 对比）。
- `everything-search` skill：Everything HTTP（`http://localhost:21465/`）本机全盘搜索封装。

---

## 5. gcc modified 融合方向（关键待激活项）

### 5.1 为什么融合
- 当前 avx2_opt 的 GRAPH 吃"用户源码"自己解析，脆弱（C++ 文本解析难）。
- gcc modified 已能吐 `-O3` GIMPLE 且 GIMPLE→CPP 反向能力强悍（可扩展）。
- **正确架构**：avx2_opt 的优化决策（GRAPH/DAG/List Scheduling/cache 调度）**直接作用在 GCC M 的 GIMPLE 流水线上**，最后由 GCC M 统一吐优化后 CPP/汇编。
  - 避免重造编译器后端。
  - 天然满足单 CPP 交付（GCC M 本来就是编译器）。
  - 站在 `-O3` 已优化 IR 上做**增量改写**（插 prefetch / 重排关键路径填隙 / 调对齐属性 / cache 友好分块），找编译器漏的那几个百分点。

### 5.2 融合后的数据流
```
  源码 .cpp
    │  gcc modified: -O3 -fdump-tree-gimple（预展开，得 O3-GIMPLE）
    ▼
  O3-GIMPLE ──► avx2_opt GRAPH/DAG 分析（关键路径/Slack/mem 属性）
    │            └─ List Scheduling（权重 Latency×(1-Miss概率)）
    │            └─ cache 层 pass（对齐/分块/prefetch 距离）
    ▼
  优化后 GIMPLE ──► gcc modified: GIMPLE→CPP 反向（或继续编译）
    ▼
  优化后 .cpp（单文件，OJ 合规）
```

### 5.3 实际路径与待办（2026-08-23 核实）
- **真实布局**：定制 GCC 源码树在 `D:\gcc modifield`（gcc-11.4.0，含 `gimple-to-cpp.c` Emitter，Windows 未 build）；流程封装脚本在 `D:\avx2_opt\gcc_m\`（compile_gimple.py / decompile.py / gimple_diff.py / orchestrate.py）。**VM 上有编译好的 `xg++`**：`/home/azzr/gcc-work/build/gcc/xg++`，反编译命令 `xg++ -O3 -march=<TARGET> -fo3-pre-expand -S src.cpp -o out.pre.cpp`；收口 `/usr/bin/g++ -O2 -std=c++20 out.pre.cpp`。**VM 当前不可用**（硬件有别活），S1/S3 真跑等 VM 恢复；S2（gimple_diff）本地可跑。
- **已就绪接口**：`ir_graph.build_graph(func_src, gimple_text=...)` 已支持接收 GCC M 的 O3 GIMPLE/预展开 cpp 作为 IR 输入（跳过本机 O0 dump）。
- **待办（VM 恢复后）**：① 用 `compile_gimple.py --mode both --ssh azzr@192.168.1.66` 产出 O3 GIMPLE + 预展开 cpp；② 把 avx2_opt 的 GRAPH/DAG/调度 pass 作用在 O3 GIMPLE 上；③ 由 GCC M 反向吐优化后 cpp（不改 CFG，只改指令排布/内存布局/寄存器分配）。

---

## 6. precious_speed 终态（收手但留口子）

- **状态**：LC 全球第一，前无古人、极可能后无来者。**可以收手**，不主动攻坚。
- **算法层冻结（2026-08-23 用户明确）**：P 已换过多轮算法，指令数差可达 **二三十倍**，算法层**无更换可能性**。→ 这意味着 avx2_opt 可**真正专注指令级优化本身**（指令调度/向量化/内存布局/预取），无需再纠结"换算法"这个更大杠杆；也反向固化"通用优化器不特调 P 算法、只做指令/内存布局改写"的定位。
- **但**：avx2_opt × GCC M 融合后若产出能突破现有基线的改写（P 源码实测指令数/cycles 进一步下降、且 LC 提交仍合规单 CPP），即"进一步成果"——届时带**实测数据**（callgrind Ir / 静态 cycles 对比 + 正确性闸门）回报，不空谈。
- **已冻结的历史攻坚**（不再推进，存档备查）：HEX #393027 系列、#26 回退结论、LEAF=13、zero-hi path2 红利等。

## 6.1 五天冲刺窗口（2026-08-23 起，用户寄宿学校、电脑不在手边）
- 用户明确：暑假还有 **5 天**，期间不关对话、让 AI 连跑五天自主推进 avx2_opt 主线。
- 推进重点（按 §7 优先级，不偏离）：① GRAPH 扩展 mem/关键路径属性 → ② graph_simd 算子接入 heuristic_search 跑一代 → ③ 静态 cycles 模型加 miss 分级 → ④ List Scheduling 原型 → ⑤ cache 层 pass（对齐/分块/prefetch 距离）→ ⑥ GCC M 融合准备（O3-GIMPLE 输入源升级）。
- 有实质进展写入 ROADMAP（§7 勾选）+ 今日 journal；不空谈、不扰用户。

---

## 7. 未来激活路线（按优先级）

### 第一梯队（立即做 / 一阶闭环）—— 2026-08-23 五天冲刺进度
1. ✅ **GRAPH 扩展 mem 属性 + 关键路径/Slack**（`ir_graph.py`：Node 加 latency/crit_len/slack/mem_bytes；Graph 加 critical_path/working_set；`_annotate_latency`/`_compute_critical_path`/`_estimate_working_set`）。修复 array_ref load/store 正则（`x[i]` 大栈数组）+ `_BIN_RE` 允许 LHS 带 `[idx]`。
2. ⚠️ **graph_simd 重构为自博弈（自己打败自己）+ 代价惩罚闸门——2026-08-23 22:30 完成**：
   - **架构升级（响应"自己打败自己"思路）**：`m_graph_simd` 不再拿外部 ref 当基准对比，而是**同一编译条件下 child 与 self 用代价模型自博弈**——仅当 `score(child) < score(self)*0.97` 才采纳，否则返回 self（no-op）。代价模型 = `cost_local.score_with_penalty`（estimate_cycles + 访存 bound 惩罚 + 收尾惩罚，已落地 loadu 对齐 penalty）。
   - **关键编译条件**：自博弈用 `-fno-tree-vectorize` 让 self 保持编译器标量版，child 手写向量化才能公平比；若用 `-O3` 默认则 self 已向量化 → child 永远打不穿 → 正确 no-op（不出乱子）。
   - **候选空间扩展**：`_gen_simd_rewrite` 从单指针 map/copy 扩展到 **单指针 / 双指针 saxpy / 三运算链 chain3**（计算密集，load/store 占比低）。
   - **实测自博弈结果（5 类 kernel，`-fno-tree-vectorize` 真标量 self）**：
     - copy: self=283 → child=435（+53% 被访存 bound 惩罚淘汰）
     - add_const: self=291 → child=388（+33%）
     - saxpy: self=297 → child=379（+28%）
     - saxpy_sub: self=297 → child=383（+29%）
     - compute_dense(chain3): self=294 → child=391（+33%）
     - **全部被自博弈正确拒绝（无负优化出乱子）**。
   - **核心结论**：在 `_mm256_loadu_si256`（未对齐）前提下，无论单/双指针/计算密集，手写向量化都打不赢编译器标量版（对齐 penalty + 收尾开销主导）。**正优化空间 = 对齐保证版（`alignas(32)` + `_mm256_load_si256`）**，但通用函数接口下 `uint64_t*` 不能保证 32B 对齐 → 需调用方配合（restrict + alignas）才可达。
   - **对齐感知版落地（2026-08-23 22:40 完成）**：`_gen_simd_rewrite` 新增 `_has_aligned_array` 探测（源码含 `alignas(32/64)` 或局部 `uint64_t name[N]` 数组 → 用 `_mm256_load_si256`/`_mm256_store_si256` 对齐版 intrin，零 loadu penalty）；`score_with_penalty` 对对齐版减免访存 bound 惩罚（纯搬运 15%→5%）与收尾惩罚（计算密集 8c→2c）。代价模型能识别对齐版源码并减免。
   - **对齐版实测（仍全部拒绝，诚实结论）**：copy 对齐版 self=195→child=260（+33% 拒绝）；compute_dense 对齐版 self=270→child=318（+18% 拒绝）。**根因：serial latency 模型下，AVX2 256-bit 运算延迟与 128-bit 相同（1c），手写 4-wide 省的是前端指令数而非延迟；编译器 `-O3` 标量版已被调度极紧，手写向量化在 serial 维度打不赢**。对齐版消除 loadu penalty 但仍受"向量化开销 > 标量"本质限制 → **真正能赢的维度是吞吐/端口竞争（v2 模型），对齐只是 v2 下的必要前提**。
   - **修复（已做）**：单语句体提取 `rp=head.rfind(")")` → `rp=hm.end()`（嵌套括号截断 bug）；chain3 best 索引错位；new_loop 作用域 bug（`{size_t i=0;` 漏 for 头 / 收尾循环 i 超出作用域）→ 改为 `{idx=0; for(;...)` 外层块包裹）；op 变量作用域；note 构造。graph_simd 仍在 `ALL_MUTATORS`（experimental），不在 `SAFE_MUTATORS`（默认不主动采）。

### 后端工具补全（2026-08-23 22:47 起，用户要求"先完善后端再谈探测效果"）
1. ✅ **Zen3 吞吐/端口数据表**（`optimizer/zen3_penalty.json` 新增 `ports` 段）：每个关键指令（整数 ADD/IMUL/IDIV、AVX2 256-bit 加载/存储/算术/混洗、load/store、分支）补 Agner Fog 12.1 Zen3 的 **port 映射 + reciprocal throughput (rpt)**。覆盖 p0/1/5/6（ALU/SIMD 整数）与 p2/4（AGU load/store）。高可信整数/SIMD 范畴。
2. ✅ **throughput 感知调度模拟器 v2**（`profiler/cost_local.py`：`estimate_cycles_v2`）：
   - 编译→objdump 提取**非 main 热点函数体**→ `_schedule_seq_flat` 做 port 约束列表调度（RS 模型），得循环体 makespan。
   - **每元素 cost** = makespan / 每迭代元素数（标量/1，向量/4）——这是 v1 serial 求和 + v2 flat 全函数都看不到的维度。
   - 对齐感知：源码含 `alignas(32/64)` 或局部 `uint64_t name[N]` → 用 `load_si256`（零 loadu penalty）；否则 `loadu` +2c/条 penalty（防出乱子）。
   - 失败回退 v1（estimate_cycles）。
3. ✅ **v2 接入自博弈闸门**：`score_with_penalty(use_v2=True)` + `m_graph_simd` 自博弈改走 v2。
   - **实测（对齐版源码，v2 真赢）**：copy self=21→child=20.07 WIN；saxpy self=18→child=16.66 WIN；compute_dense self=17→child=24.25 reject（chain3 端口冲突仍差）。
   - **非对齐版（v2 仍拒）**：loadu penalty 顶回，child=18>=self=18 → 不出乱子。
   - **结论**：v2 成功在吞吐维度区分"能赢的"（对齐版 copy/saxpy）与"不能赢的"（非对齐/chain3），graph_simd 自博弈首次能真正采纳合法优化而非全拒。
4. ⚠️ **v2 已知局限（诚实）**：依赖链建模用 objdump 寄存器名粗匹配（AT&T 语法 dst=末操作数），未建完整 SSA；cache miss / 分支预测 / 前端取指未建模；每元素 cost 假设循环体可无限展开（忽略迭代间控制流开销）。绝对 cycles 数字仍非真值，但**同源变异排序方向正确**——这是搜索期快适应度的本职。
3. ✅ **静态 cycles 模型加 miss 分级**（`profiler/cost_local.py`：`estimate_cycles_with_graph` 加 cache miss 惩罚分级 L1/L2/L3/DRAM，基于 GRAPH working_set + 访存次数）。修复 alu=0（测试缺 include）+ 工作集正则（GIMPLE `if(i<=N)` 与 `(D)` 标记）。
4. ✅ **List Scheduling 原型**（`optimizer/graph/list_sched.py`：贪婪列表调度，权重 Latency×(1-Miss概率)，输出发射顺序/makespan/可填隙节点）。
5. ✅ **cache 层 pass（对齐/分块/prefetch 距离）**（`optimizer/graph/cache_pass.py`：基于 working_set 判定命中层级，severe(L3)→建议 align+tile+prefetch_dist=8；L1 命中→不误伤）。
6. ⚠️ **GCC M 融合准备（O3-GIMPLE 输入源升级）**：接口就绪（`ir_graph.build_graph` 加 `gimple_text` 参数）。**VM 当前不可用**（硬件有别活），真跑等 VM 恢复。gcc modified 真实路径修正见 §5.3。

### 7.1 后端工具补全收尾（2026-08-23 23:10 完成）
- **v2 模型通电到搜索框架**（`heuristic_search.py`）：`estimate_cycles`(v1) → `_local_cycles` helper 改调 `estimate_cycles_v2`（失败回退 v1）。搜索期快适应度终于在吞吐正确维度排序。
- **cache 层物理改写 mutator 落地**（之前只有分析原型 `cache_pass.py`，缺生成器）：
  - `m_align_arrays`（M9）：给热点函数内大局部数组（>=16 elem）注 `alignas(64)`，消 cache line 分裂 + 让 AVX2 加载天然对齐。**零语义风险**（low）。
  - `m_tile_loop`（M10）：单重热点循环 cache 友好分块（T=256/512/1024），**high-risk**（改循环嵌套），须 bytecmp 收口。已修单语句体循环（无 `{}`）解析 + `semi>end` 边界 bug。
  - 注册进 `ALL_MUTATORS`；`align_arrays` 进 `SAFE_MUTATORS`（默认启用），`tile_loop` 进 experimental 集。
  - **顺带修 `m_restrict` 已有 bug**：重组签名时丢了 `{`（`src[m.end():]` 不含 `{`），链式 `align+restrict` 编译失败。改 `src[m.end()-1:]` 补回 `{`。
- **v2 融合 cache miss 权重**（`estimate_cycles_v2(with_cache=True)`）：调 `cache_pass.analyze_cache(build_graph)` 拿 miss_cycles，对 L2/L3/DRAM/unknown 工作集乘 `(1 + miss_prob × miss_norm)`。实测 memory-bound 18.0→21.6（+20%），L1 小数组 13.0→13.0（不加权，正确）。搜索框架 `_local_cycles` 默认 `with_cache=True`。
- **实测（memory-bound 热点，vm_ir/bench_cache_kernel.cpp）**：搜索一代 `best_local` 从 base 130.9 降到 49.6（cache 改写被 v2 识别为显著优化），align/tile/align+restrict 改写均 bytecmp PASS（正确性 OK）。**但本地 Windows 无 callgrind → Ir 收口通道断（`Ir=0(无反馈)`），候选无法被真值确认采纳**——这是环境限制非代码问题，VM 恢复后 Ir 收口即可打通采纳路径。
- 文件：`mutators.py` / `heuristic_search.py` / `cost_local.py` / 新增 `vm_ir/bench_cache_kernel.cpp` 测试源。

### L0 算法级等价替换层（2026-08-23 深夜设计，cache kernel 暴露的真实盲区）
- **诊断**：端到端跑 `HeuristicSearcher(remote=True)` 对 `bench_cache_kernel.cpp`，
  `tile_loop` 真值 Ir **+66%/+30%**（取模 `i&4095` 让分块失效），最终只采纳 `pragma_target`（-0.003% trivial）。
  → **根因：12 个 mutator 全是循环/函数级变换，缺"算法级等价替换"层**，对取模/数据布局类瓶颈无能为力。
- **设计文档**：`optimizer/DESIGN_deep_optimization.md`（分层架构 L0~L4 + L0 算子集 + 衔接 + 路线）。
- **L0 算子集（通用，对任意源码成立，复用 GRAPH 节点属性触发）**：
  1. **强度削弱** (P0, low)：`MUL` 一操作数为 2 的幂 → `x*k`→`x<<m`（`ir_graph` MUL 节点）。
  2. **取模消除** (P0, low-mid)：`arr[i & (K-1)]` 且 `arr` 大小=`K` → 去取模（cache kernel 对症）。
  3. **循环不变量外提 ICM** (P1, low)：`loop_carried=False` 子树 → 提循环外（与 syscall 惩罚协同，消重复 malloc/futex，呼应 small_00）。
  4. **查表替换** (P1, mid)：循环内 `CALL`（有限域）→ 预计算查表。
  5. **数据布局重排** (P2, high)：AoS→SoA（high-risk，bytecmp+接口审查）。
- **衔接**：检测器落在 `optimizer/algo_rewrite.py`，签名同现有 mutator `(new_src, note, risk)`，
  注册进 `ALL_MUTATORS` + `SAFE_MUTATORS`（P0 默认启 / P2 进 experimental）；候选走现有
  bytecmp + 本地 v2 cycles 排序 + VM callgrind 收口（不新建搜索循环）。
- **L3 调度落差**：`graph/list_sched.py` 算出 makespan 但没落成改写 → 短期出 annotate 注释，长期走 GCC M GIMPLE 重排。
- **落地路线**：先写 `algo_rewrite.py` 4 检测器 → 注册 → 用 `bench_cache_kernel.cpp` 回归验证取模消除后 tile 真降 Ir → 加 `bench_strength_reduce.cpp`/`bench_invariant.cpp` 新靶子。
  - **2026-08-24 落地 + 指标实测（用户硬指标：v2 cycles ≤ 原版 93%；靶子纠正为 precious DEC add #1）**：
  - `optimizer/algo_rewrite.py` 已实现 4 算子：`m_strength_reduce`(P0) / `m_modulo_elim`(P0) / `m_invariant_hoist`(A3, P0 默认启) / `m_simd_scan`(A4, high) + 注册进 `mutators.ALL_MUTATORS`；`simd_scan` 进 experimental 集（bytecmp 闸门严控）。
  - **靶子纠正**：用户指出 `bench_syscall_bound.cpp` 是"降门槛"——硬指标靶子必须是 **precious DEC add #1 真身**（`dec_best/add_opt.cpp`，占 LC #1）。靶子 = `avx2_opt/target_dec_add.cpp`（副本，原文件未动）。
  - **VM callgrind 真值暴露真实瓶颈**：DEC add 在 `vm_dec_big.in`（T=7 百万位大数）上 **99.8% Ir 在 libc `strchr`/`index`**（GCC 把 `while(*p < '0') ++p` 类字符扫描识别成 `strchr` 库调用）；大数 base-10^9 进位循环仅 0.2%。
  - **通用 mutator 全跑（VM Ir 真值）**：pragma_target/unroll/prefetch/restrict/align/strength_reduce/invariant_hoist/modulo_elim → **Ir 降 0.00%**（热点在 libc，通用变换碰不到）。
  - **`m_simd_scan` 实测**（通用算子：`while(*p OP c)++p` → AVX2 批量扫描；bytecmp 等价性 PASS）+ `-fno-builtin-strchr` 编译标志：**Ir +0.57%**（微劣化）。根因：`strchr`(libc, Zen3 AVX2 专调) 已是最优，手写 AVX2 替代打不过它。
  - **结论**：DEC add #1 在"不许动 precious 源码 + 通用 mutator"约束下**物理上 strchr-bound，无法降 7% Ir**。破局需 A5 深改 I/O 解析层（整块 SIMD 定位 + 批量拼 limb，消除 strchr 依赖）——precious HEX #1 用此策略，但接近特调 DEC 解析结构，需用户放宽"通用禁止特调"铁律。
  - **禁区遵守**：全程未动 precious 源码，靶子为副本 `target_dec_add.cpp`。

### 第二梯队（长期列表 / cache 层）
7. **cache 静态分析器增强**：基于 GRAPH mem 属性 + 缓存块粒度（64B 硬编码），识别热点 miss 点、评估 prefetch 距离（cache_pass.py 原型待增强页着色）。
8. **对齐/分块 pass 落地改写**：`alignas(64)` + 循环分块（每次吃满一条 line）+ 页着色（偏移非 4KB 倍数）→ 生成实际可编译改写（当前 cache_pass 只出建议，待接改写生成器）。
9. **多核专项**：per-thread accumulator 模式识别（触发窄，需源码有多线程）；padding 防伪共享。

### 第三梯队（专项 / 可选）
10. **浮点专项 pass**：检测到浮点热点 → 注入 FTZ/DZ（不默认对所有代码注入，整数代码冗余）。
11. **XOR 哈希规避组集冲突**：哈希类热点才激活（当前 limb/FFT 顺序访问不触发，作知识储备）。

### 环境手段（不进产物）
11. **TLB/大页**：VM 本地评测开 THP 逼近真机；不写进提交 CPP。

---

## 8. 风险与已知局限（诚实记录）

- **静态 cycles 模型盲区**：无法识别"-O3 已自动做的优化"（trivial 归约/sum 编译器已向量化）。凡 trivial 范式模型判"持平/略优"实际无收益 → 靠规则适用条件规避，不靠模型排序。
- **graph_simd 当前实现 cycles 负收益（2026-08-23 实测）**：手写 `__m256i` + `_mm256_loadu_si256`（未对齐 load penalty）+ 标量收尾，在 trivial map/copy 上比编译器 `-O2` 标量版 **平均 +24% cycles 更差**（本地 Zen3 静态模型，`-fno-tree-vectorize` 公平对比）；VM callgrind Ir 持平（-1%~+0%，Ir 不区分指令宽度）。**性能收口必须用 cycles，不能用 Ir**——Ir 在 AVX2 向量化上完全失守（记 1 条/指令）。graph_simd 须重构为"只碰编译器不能自动向量化的结构"才能转正。
- **GRAPH 对 8-bit 窄元素 lanes 估算偏低**：hex_format（16 路字节）被保守拦截，未误纳。待补 8-bit lanes 推断解锁。
- **无 7B13 真机 + VM 是 Intel（架构错配）**：VM .66 = **Intel Core Ultra 9 285H (Arrow Lake)**，非 AMD。callgrind 测的 **Ir（指令条数）在 x86-64 二进制下 Intel/AMD 一致**，故 VM Ir 对 7B13 方向有效；但 **cycles 不可信**——VM Intel 测出的 cycles 是 Arrow Lake uarch 的，不是 Zen3。本地 `estimate_cycles` 用 `-march=znver3` 编译 + 查 `zen3_penalty.json` 才是 7B13 假设真值。结论：**VM callgrind 只能收口 Ir，cycles 收口只能靠静态 znver3 模型或等真机**；不要混用两者当同一度量。
- **静态 cycles 模型 throughput 未建模（v1 局限）**：`_sum_cycle_latency` 是 **serial latency 上界求和**，未建模吞吐/端口竞争（ILP 可并行时偏高）。已补 `prefix_penalties.V256_LOADU/STOREU` 对齐 penalty（+2c，手写 loadu 默认未对齐）。`zen3_penalty.json._meta` 自承 "Throughput/port not modeled yet"。当前 cycles 数字是**带方向性的粗估**，非精确真值。
- **graph_simd 当前实现 cycles 负收益（2026-08-23 实测，已施加 loadu penalty）**：手写 `__m256i` + `_mm256_loadu_si256`（未对齐 load penalty）+ 标量收尾，在 trivial map/copy 上比编译器 `-O2` 标量版 **平均 +26% cycles 更差**（本地 Zen3 静态模型，`-fno-tree-vectorize` 公平对比，施加 loadu +2c 后 copy +21% / sub +35% / and/or/xor +28%）；VM callgrind Ir 持平（-1%~+0%，Ir 不区分指令宽度）。**性能收口必须用 cycles，不能用 Ir**——Ir 在 AVX2 向量化上完全失守（记 1 条/指令）。graph_simd 须重构为"只碰编译器不能自动向量化的结构"才能转正。
- **ML 非真值**：降级为对照代理，不依赖其做最终采纳决策。
- **gcc modified 路径不一致**：memory 中 `D:\gcc modifield` 与 `D:\avx2_opt\gcc_m` 两处，需用户在场确认实际布局。
- **VM .66 在线可用（2026-08-23 23:30 实测纠正）**：此前误记"本机 Ir 收口通道断 / VM .66 硬件不可用"——**已证伪**。`.66`(192.168.1.66) 一直在线、valgrind 已装；搜索框架 `_ir`→`callgrind.collect_remote` 走 SSH 在 VM 编译+callgrind，不依赖本机 Windows。`collect_remote(copy_ref.cpp)` 4.0s 返回 `total_ir=2483004`，6 例 ref/cand 全收口。框架 Ir 收口从未断，可直接端到端跑。注意 callgrind 取的是 **Ir 不是 cycles**（见上"VM 是 Intel"条）。
- **syscall 内核态惩罚未覆盖（用户 2026-08-23 指正 + 已补）**：原模型只看用户态指令/cycles，syscall 进入内核后的 cycles 是盲区。已加 `zen3_penalty.json.syscall` 段（按 Zen3/7B13 实测 ~700c/次普通 syscall、mmap/munmap/futex/write/read/clock_gettime 分级、循环内 alloc/lock/IO 模式惩罚）+ `cost_local.syscall_cost()` / `_syscall_penalty_for_src()`，`estimate_cycles_v2` 已叠加 syscall 惩罚。实证：循环内 `new/delete` 版 v2=722c vs 分配外提版 52.6c（14× 差距，正是 small_00 623ms 教训的模型化）。syscall 代价特殊——precious `small_00` 因频繁 syscall 卡 623ms（正常 <20ms），必须建模。
- **TARGET 标注 BUG（用户 2026-08-23 指正 + 已修）**：原所有代价数据/产物未强制标注"为 AMD EPYC 7B13 (Zen3) 而写"，切目标设备会静默产出错误数字。已修：`zen3_penalty.json._meta` 加 `schema_version`/`target_mandatory`/`aliases`；`cost_local._assert_target()` 在 `estimate_cycles`/`estimate_cycles_v2` 入口强制断言 arch 匹配（错 arch 如 icelake 直接抛错）；`HeuristicSearcher` 产物 dict 加 `target_arch`/`target_label`/`metric_note` 字段。→ 现在任何 arch 误用都会被拦下而非静默错算。

---

## 9. 铁律速查（给未来会话的硬约束清单）

1. avx2_opt 所有 pass 对任意源码成立（禁止 precious 特调）。
2. 产物须能塌缩成单 CPP 交付 OJ（系统调用/运行时注入/链接 flag 类不进产物）。
3. 目标最小化 znver3 cycles（非 Ir）；无真机→静态模型准真值，标注"未实测 cycles"。
4. 实测收口 = VM callgrind Ir + 字节 diff 正确性闸门；不依赖 LC 回执。
5. 三项目相互依赖反馈闭环：P=验证场+基线，avx2_opt=优化决策，GCC M=IR 落点；优化后 P 成为下一轮新基线。
6. ML 降级为对照代理，主线 = 静态 DAG 分析 + 静态 cycles + 贪婪 List Scheduling。
7. precious 收手但留口子：有进一步突破带实测数据回报。
