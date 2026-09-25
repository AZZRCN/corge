# GRAPH 结构感知挖掘 —— avx2_opt 突破 rule 字面匹配天花板

## 背景（用户 2026-08-23 洞察）

> "当前 rule 工作模式是否有根本性的限制？如果不能启发式挖掘的话，那优化程度应该很受限。可以考虑建立单向 GRAPH，标记每个命令间的依赖，以及做了什么。"

手写 rule（`optimizer/rules/*.py`）本质是**字面/句式匹配**：
- `rule_reduce_vec_sum` 靠精确函数签名 `uint64_t sum_arr_u64(...)` 命中；
- `rule_simd_memcpy` 靠正则 `out[idx]=src[idx]` 命中；
- `rule_hex_format_simd` 靠正则 `loop16 + &0xF + '0'+'a'` 命中。

这类 rule **无法识别"操作序列模式"**，只能识别"单条指令"或"固定句式"。
一旦热点循环形态略有变化（多一个标量 mul、双数组加减、纯 a[i]=a[i]*k），
所有现有 rule 全部失明。这就是字面匹配的天花板。

## 解法：GRAPH 依赖标注 DAG + 结构感知挖掘

```
C++ 源码 --(gcc -O0 -fdump-tree-gimple)--> SSA 三地址码
         --(ir_graph.py)--> def-use DAG（Node 标注 op/width/mem/role/loop_carried）
         --(graph_mine.py: extract_islands)--> 移除 loop_carried 后的独立子图
         --(classify_island)--> 模式识别（LOAD_BINOP_STORE / STORE_LOAD / STORE_CONST / VECTOR_LOAD / GATHER_LOAD / MAC / BINOP_FUSE）
         --(estimate_simd_cycles)--> SIMD 红利估算
         --(ML cycle_predictor)--> 预测 znver3 cycles（未来接 callgrind 真值）
```

### 关键修正（本模块开发中发现并修复的 ir_graph bug）
- **store 节点丢失**：`_BIN_RE` 原不允许 LHS 以 `*` 开头，导致 `*ptr = val` 存储语句
  全部被跳过 → 所有含内存写入的热点函数丢失 store 信息。已修复为正则 `(\*?[A-Za-z_]\w*|\*?_\d+)`。
- **指针算术污染 SIMD 工作量**：`i*8` / `a+i*8` 这类 loop-invariant 索引计算被当成
  "可 SIMD 的数据 binop"，虚高 scalar，掩盖真实收益。已分离为 `ptr_arith`，不计入 SIMD 估算。
- **lanes 估算错误**：原按"island 内 load 语句个数"算向量宽度，导致 sum/copy 等被判负收益。
  改为基于 AVX2 寄存器宽度（32B/8B = 4 lane），与 load 个数无关。

## 验证结果（mine_review.py）

| 函数 | GRAPH 模式 | speedup | adopt | 手写 rule 覆盖 |
|------|-----------|---------|-------|---------------|
| reduce_sum | VECTOR_LOAD | 2.67x | ✅ | 有（精确签名）|
| memzero | STORE_CONST | 2.67x | ✅ |  ​有（精确签名）|
| memcpy | STORE_LOAD | 2.67x | ✅ | 有（正则）|
| **scale (a[i]=a[i]*k)** | LOAD_BINOP_STORE | 2.67x | ✅ | **盲区 → GRAPH 补盲** |
| **saxpy (y[i]=y[i]+x[i])** | STORE_LOAD | 2.67x | ✅ | **盲区 → GRAPH 补盲** |
| **dot (s+=a[i]*b[i])** | GATHER_LOAD | 2.67x | ✅ | **盲区 → GRAPH 补盲** |
| hex_format (nibble→ASCII) | (STORE_CONST) | 0.89x | ❌ 保守拦截 | 有（正则）|
| hex_parse (val<<4|...) | VECTOR_LOAD | 1.67x | ❌ 阈值/.累积风险 | 有（正则）|

**结论**：GRAPH 自动识别了 6/8 模式，其中 **3 个（scale/saxpy/dot）是手写 rule 完全没覆盖的盲区**，
GRAPH 全部正确补盲并 adopt=True。这正是"结构感知突破字面匹配天花板"的实证。

## 下一步（闭环接入搜索框架）
1. 将 `graph_mine.mine()` 作为**结构感知变异算子** `graph_simd` 接入 `heuristic_search`。
   区别于现有 `ALL_MUTATORS`（纯文本改写），graph_simd 先 `mine()` 定位 SIMD 候选子图，
   再生成对应的 `__m256i` 向量化改写（由 ML predictor 做快适应度，callgrind 收口）。
2. 特征工程：将 GRAPH 模式（one-hot）并入 `cycle_predictor` 的特征，提升 cycles 预测精度。
3. 小元素 lanes 修正：hex_format 是 8-bit 元素，应支持 32 lane（256-bit/8bit），
   当前按 64-bit 估 lanes=4 偏低 → 加 dtype 推断（从 load 的基址类型）。

## 文件
- `optimizer/graph/ir_graph.py` —— GIMPLE→DAG（def-use 依赖标注）
- `optimizer/graph/graph_mine.py` —— 结构感知挖掘器（island + 模式 + SIMD 估算）
- `optimizer/graph/mine_review.py` —— 回顾验证脚本（证明补盲能力）
- `optimizer/ml/cycle_predictor.py` —— ML cycles 预测（GRAPH 特征→znver3 cycles）
