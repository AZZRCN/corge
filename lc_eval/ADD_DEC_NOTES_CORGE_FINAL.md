# CORGE 对 ADD_DEC 的完整证据链（2026-12-05 深夜，**此线关闭**）

## 实验 3：把 `addLimbs` 改写成 CORGE 认识的 carry-loop 形状，再喂一次

为排除"mutator 形状不匹配"这个借口，按它 `simd_widen` 的 pattern 重写了 `addLimbs` 两种写法：

**变体 A**（单循环 + 零填充 + `c = s >= 10000; r = s - c*10000`）
**变体 B**（同上，但 `c = (s>=10000)?1:0; r = s - (c?10000:0)`）

两者都先验证正确性：**1000 位 × 5 行 逐字节 AC** ✓

### CORGE 结果：两个变体都是 **0 命中**
| 变体 | baseline Ir | 最终 Ir | delta | 结果 |
|---|---|---|---|---|
| A | 237,600 | 237,576 | −0.01% | 3 代收敛，6 候选全被 VM bytecmp 淘汰 |
| B | 233,424 | 233,400 | −0.01% | 同上，**逐字相同**的失败列表 |

关键诊断（CORGE 自己打的）：
```
[hs-wait] 链型=['alu_serial','load_use']  vec_blocked=True
[hs-pre] preexpand descs: ['inline_static_calls: 内联 addLimbs(赋值调用)']
[hs-pre] 正确性闸门 FAIL -> 保留基线
```
- **它自己判定 `vec_blocked=True`** —— 与 lead 的预判完全一致：carry 链串行，向量化不能改善吞吐。
- 它连"内联 addLimbs"这个预备改写都**过不了自己的正确性闸门**。

## 三条结论（到此 CORGE 对本项目无效，有完整证据链）
| # | 靶子 | 尝试 | 结果 |
|---|---|---|---|
| 1 | **热路径**（手写 intrinsics：mask 扫描 + 定点除法 + 查表） | 全部 28 个 mutator | **0 命中** |
| 2 | **冷路径**（标量 limb 循环 `addLimbs/subLimbs/formatLimbs`） | heuristic 8 代 × 6 | **0 命中** |
| 3 | 冷路径**改写成它认识的形状后** | 2 变体 × 8 代 × 6 | **仍然 0 命中**，且它自报 `vec_blocked=True` |

⇒ **"avx2opt 对本项目无效"现在有完整的证据链，以后不必再试。**

## 原因总结（为什么 CORGE 在这里不可能赢）
1. **热点不是"可向量化的循环"，而是依赖链**：短路径是 4 条独立定点除法 + 一条 store 地址链；
   长路径是**串行 carry 链**。两者的瓶颈都不是"循环体里有多少可并行的 lane"。
2. **我们的热点代码已经是手写 SIMD**（`vpmaxub` 扫描、`vpmaddubsw` 解析、查表格式化），
   CORGE 的 mutator 只会"重新发现"我们已经做过的手工优化。
3. **它的 cost model 是静态 Ir 推算** —— 今晚反复证明 Ir 少了 cycles 反而涨
   （加宽解析 −1.1M Ir / +18.6% cycles；定点乘替代查表 +75%；O3 unroll −9.6% Ir / 0 收益）。
4. 它报的候选还必须过 VM 逐字节对比 —— 而我们的输入里正负数混排、长短不一，
   任何重排边界的变换都会挂（本次 6 个候选全部如此）。

## 交付状态（未变）
`deliver/ADD_DEC_v10.cpp`（sha256 `9a722060…312b`）：
small_00 **16.70–17.06M** / IPC **2.52** / max_max_03 ~10.0–12.1M / 22 点 AC + 116 次对抗全过。
