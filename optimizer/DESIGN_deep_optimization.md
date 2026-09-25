# avx2_opt 深度优化策略设计（2026-08-23 深夜）

> 背景：刚刚端到端跑通 `HeuristicSearcher(remote=True)` 对 `bench_cache_kernel.cpp`，
> 结果暴露当前优化器的真实天花板——**所有 mutator 都是循环/函数级变换，
> 缺"算法级等价替换"层**。本文给出系统性、分层深入的优化策略设计，
> 每层都对"任意源码"成立（通用性铁律），不特调任何具体题目。

---

## 0. 现状诊断：cache kernel 为什么跑不出收益

`bench_cache_kernel.cpp` 瓶颈：
```cpp
uint64_t buf[4096];
for (i) buf[i & 4095] = a[i] + b[i];   // 取模索引
for (i) dst[i] = buf[i & 4095] * 3 + a[i];
```
- 主要成本 = `i & 4095` 取模 + `buf[4096]`（32KB）交替访存跨 L1 边界。
- 这是**数据布局/算法问题**，不是循环结构问题。

实测搜索结果：
- `tile_loop`（T=256/512）→ VM 真值 Ir **+66% / +30%**（劣化，被正确淘汰）。
  根因：分块后 `i` 在 tile 内连续，但 `& 4095` 映射回 buf 同位置，L1 仍被驱逐。
- 最终只采纳 `pragma_target(avx2)` → Ir **-0.003%**（trivial，-O3 已做）。
- **结论**：mutator 集合没有"去掉取模/重排数据布局"能力 → 结构性收益挖不出。

当前 12 个 mutator 全是 **L1 层（循环/函数变换）**：
unroll / vec_scan / use_adc / simd_store / prefetch / always_inline /
restrict / pragma_target / loop_interchange / graph_simd / align_arrays / tile_loop

缺失 = **L0 算法级等价替换层** + **L3 调度结果未落成改写**。

---

## 1. 分层架构（目标态）

```
L0  算法级等价替换（语义变换，最强杠杆）   ← 当前缺失，本文重点
L1  循环/函数变换（现有 12 mutator）
L2  结构感知挖掘（graph_mine：SIMD 模式识别）
L3  指令调度（list_sched：关键路径填隙）→ 需落成改写
L4  编译器融合（GCC M GIMPLE 流水线）
```

度量贯穿：本地 v2 cycles（搜索期排序）→ VM callgrind Ir（真值收口）→ 7B13 perf（终极真值，待真机）。

---

## 2. L0 算法级等价替换算子集（通用，对任意源码成立）

> 设计原则：每个算子必须 **(a) 对任意源码都成立**，(b) **语义等价**（bytecmp 闸门兜底），
> (c) 由 GRAPH 引擎识别触发条件（复用 `graph_mine.classify_island` / `ir_graph` 节点属性），
> 不手写字符串特调。

### 2.1 强度削弱（Strength Reduction）— 低风险，优先做
- 模式：GRAPH 中 `MUL` 节点，一操作数为 **2 的幂常量**（`k = 2^m`）。
- 改写：`x * k` → `x << m`；`x / k` → `x >> m`；`x % k` → `x & (k-1)`。
- 收益：IMUL 3c → LSH 1c（zen3_penalty），且移位可与其他运算并行填隙。
- 触发：`ir_graph` 节点 op=MUL 且 `const_operand` 是 2 的幂。

### 2.2 取模/边界索引消除（Modulo Elimination）— cache kernel 直接对症
- 模式：循环内 `arr[i & (K-1)]` 或 `arr[i % K]`，`K` 为常量且 `arr` 大小为 `K`（环形/窗口缓冲）。
- 改写：**去掉取模**，改为维护 `idx` 变量，每次 `idx = (idx+1) == K ? 0 : idx+1`（或 `idx++ & (K-1)`）。
  或当 `arr` 是临时缓冲且总访问量 < K 时，直接 `arr[i]`（去掉 & 映射）。
- 收益：每迭代省一条 `AND`/`DIV` + 让 index 连续 → cache 友好（分块/tile 才能生效）。
- 触发：GRAPH 中 `AND`/`MOD` 节点，操作数含循环变量 `i` 且另一操作数为 `K-1`（K=数组大小）。
- **这正是 cache kernel 的解药**：`i & 4095` 消除后 `tile_loop` 才能真降 Ir。

### 2.3 循环不变量外提（Invariant Code Motion，ICM）
- 模式：循环体内表达式，操作数均 **不依赖循环变量**（常量/函数参数/其他不变值）。
- 改写：提到循环外，循环内用临时变量。
- 收益：减少每迭代计算；与 syscall 惩罚联动（若外提的是 `new`/`malloc` → 直接消 syscall，呼应 small_00 教训）。
- 触发：GRAPH 中 `loop_carried=False` 且子树所有叶子均非循环变量。

### 2.4 数据布局重排（Data Layout Transform）— 高阶，high-risk
- 模式：AoS（struct of arrays）→ SoA，或交错数组 → 连续数组。
- 改写：识别 `struct { T a; T b; } arr[N]` 被循环内交替访问 `arr[i].a`/`arr[i].b`
  → 重排为 `T a[N]; T b[N];`（或 `_mm256` 友好交错）。
- 收益：向量化友好 + cache 行利用率翻倍。
- 风险：改变内存布局，须 bytecmp + 接口契约审查（high-risk，默认不主动采）。

### 2.5 分治/查表替换（Divide & Conquer / Lookup Table）— 特定模式
- 模式：循环内**昂贵纯函数**（如 `popcount`/`log2`/自定义映射）被重复调用且输入域有限。
- 改写：预计算查表（表外提循环外）；或幂等运算（如 `x*x*x` 多次）提到外层。
- 收益：函数调用 → 数组查表（或常量折叠）。
- 触发：GRAPH 中 `CALL` 节点在循环内，且参数域可由静态分析界定。

---

## 3. L0 与现有引擎的衔接（不重造）

```
源码 .cpp
   │  gcc -O0 -fdump-tree-gimple  (本机) 或 GCC M O3-GIMPLE (VM)
   ▼
ir_graph.build_graph()  →  def-use DAG（节点已标 op/width/mem/loop_carried）
   │
   ├─ graph_mine.classify_island()  →  已有模式（LOAD_BINOP_STORE/MAC/...）
   │      └─ 现有：SIMD 向量化建议
   │      └─ 新增：在 island 上叠加 L0 语义变换检测（2.1~2.5）
   │
   └─ L0 检测器（新增 optimizer/algo_rewrite.py）
         MUL(2的幂) → 强度削弱
         AND/MOD(i, K-1) & arr[K] → 取模消除
         loop_carried=False 子树 → ICM
         CALL(循环内, 有限域) → 查表
         ↓
      生成改写候选 → 交给现有 bytecmp 闸门 + 本地 v2 cycles 排序 + VM callgrind 收口
```

**复用点**：
- 触发条件全来自 GRAPH 节点属性（不写字符串特调）→ 满足通用性铁律。
- 生成候选后走**现有搜索框架**（`HeuristicSearcher._mutate` 注册新 mutator 即可），
  不新建搜索循环。
- 正确性由现有 `gate.gate`（bytecmp）+ VM 真值双闸门兜底。

---

## 4. L3 调度落差（list_sched 结果 → 改写）

`optimizer/graph/list_sched.py` 已能算 makespan + 可填隙节点，但**没落成代码改写**。
- 策略：把调度结果（发射顺序/填隙建议）反向生成 `__asm__ volatile` 或
  `#pragma GCC schedule`（若 GCC M 融合则直接在 GIMPLE 层重排）。
- 短期（VM 不可用）：输出"关键路径节点 + 建议指令重排"作为 **annotate 注释**，
  人工/半自动采纳；长期走 GCC M GIMPLE 直接重排。

---

## 5. 优先级与落地路线（按 ROI 排序）

| 优先级 | 算子 | 风险 | 预期收益 | 依赖 |
|---|---|---|---|---|
| P0 | 强度削弱 (2.1) | low | 中（IMUL→LSH） | GRAPH MUL 节点 |
| P0 | 取模消除 (2.2) | low-mid | **高**（cache kernel 对症） | GRAPH AND/MOD 节点 |
| P1 | ICM (2.3) | low | 中（含消 syscall） | GRAPH loop_carried |
| P1 | 查表 (2.5) | mid | 中（特定热点） | GRAPH CALL 节点 |
| P2 | 数据布局 (2.4) | high | 高（向量化前提） | bytecmp + 接口审查 |
| P2 | L3 调度改写 | mid | 低-中（填隙） | GCC M 或 asm |

**落地步骤**：
1. 写 `optimizer/algo_rewrite.py`：4 个检测器（强度削弱/取模消除/ICM/查表），
   每个返回 `(new_src, note, risk)` 同现有 mutator 签名。
2. 注册进 `mutators.ALL_MUTATORS` + `SAFE_MUTATORS`（P0 默认启用，P2 进 experimental）。
3. 用 `bench_cache_kernel.cpp` 回归：验证取模消除后 `tile_loop` 能真降 Ir（端到端闭环）。
4. 加 `vm_ir/bench_strength_reduce.cpp` / `bench_invariant.cpp` 等新靶子验证 P0/P1。
5. 接 GCC M（VM 恢复后）做 L3/L4 真融合。

---

## 6. 诚实局限

- L0 检测器依赖 GRAPH 节点属性准确度（GIMPLE 正则解析已修，但复杂模板/C++ 仍脆弱）。
- 取模消除需证明 `arr` 大小恰为 `K`（否则语义不等价）→ 检测需保守，bytecmp 兜底。
- 真收益仍待 VM callgrind 真值 + 7B13 perf 终极收口。
- 算法级替换不改变"算法层已最优"前提（precious 已冻结），只做**指令/内存布局级等价变换**。

---

## 7. 与 syscall 惩罚的协同

L0-ICM (2.3) 与 syscall 惩罚（#103）天然协同：循环内 `new`/`malloc`/`futex` 被 ICM 外提
→ 直接消重复 syscall → v2 cycles 模型（含 syscall 惩罚）会给大幅降分 → 搜索框架优先采纳。
这正是对 small_00（频繁 syscall 卡 623ms）的**通用化修复路径**（对任意频繁 syscall 热点成立）。
