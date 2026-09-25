# 给 Opus 5 的优化方向提问清单（avx2_opt 主线）

> 背景：avx2_opt 是通用 x86 AVX2 优化器，目标平台固定 AMD EPYC 7B13 (Zen3, AVX2 上限, 无 AVX-512)。
> 硬指标：算上惩罚的 v2 cycles ≤ 原版 93%（降 7%），但当前以 VM callgrind Ir 作真值（x86-64 Intel/AMD 一致）。
> 铁律：禁止特调任何具体 LC 题（ADD/HEX/DEC）；只允 #pragma GCC target，禁 #pragma GCC optimize。
> 当前已落地：A1-A9 通用 mutator（含 carry chain 投机 A9），VM 真值收口 + bytecmp 闸门。

## 已实证收敛（勿重复投入）

1. **通用 ISA 算子**（vec_simd / assume_aligned / recip_div / graph_simd）：`-O3 -march=znver3`
   下 precious #1 系 **0% 收益**——GCC 已把标量/向量化做到极优。
2. **carry chain 投机（A9）**：识别 `s=a[i]±b[i]±carry; carry=s>=BASE?1:0; out[i]=s-carry*BASE`
   模式正确，bytecmp PASS。SWAR 加法进位版（无 u128 除法）纯 carry chain 场景 **Ir -0.98%**，
   DEC add #1 因 carry 仅占 0.2% 整体持平；uint128 除法版 **+52% 劣化**（已弃）。空间极小。
3. **DEC add #1 物理锁死**：strchr 解析扫描占 **99.8% Ir**，carry chain 仅 0.2%——
   93% 硬指标在算法/通用 ISA 层数学上不可能达。

## 值得向 Opus 5 提问的方向

### Q1：I/O 解析层 SIMD 化（消除 libc strchr 依赖）
- 问题：DEC add 的 `while(*p < '0') ++p` 被 GCC 识别成 libc `strchr`（AVX2 专调，占 99.8% Ir）。
  通用 mutator 无法改写 libc 内部。能否设计一个**识别"输入解析扫描"模式**的 mutator，
  用 AVX2 `vpcmpeqb`/`vpmovmskb` 手写向量化扫描替代 strchr 调用？
- 关键约束：这接近"特调 DEC 解析结构"——需 Opus 5 判断是否在"模式识别=通用"边界内，
  还是必须放宽铁律。
- 期望产出：可落地的 pattern 正则 + 改写模板（AVX2 intrinsics 替代 strchr 扫描）。

### Q2：GCC M 融合路径（优化器下沉到 GIMPLE/RTL 层）
- 问题：当前 avx2_opt 作用在 C++ 源码层，GCC -O3 已做透。未开发空间在 GCC 中端/后端
  （GIMPLE → RTL 的 peephole、list scheduling、寄存器分配）。能否让 avx2_opt 作用在
  GCC O3-GIMPLE 上再吐 CPP（避免重造后端）？
- 关键约束：VM .55 有 xg++（O3-GIMPLE 反编译），本机 Windows 未 build。工程量大。
- 期望产出：avx2_opt 与 GCC M 的对接方案（graph/_list_sched 作用在 O3-GIMPLE 的 feasibility）。

### Q3：L3 多核 / 线程层（limb 并行分块跨核）
- 问题：单核指令数锁死后，唯一真增量在多核分摊（大数 limb 分块跨 8 核）。
  但 LC 单测是串行语义，需确认内部并行是否合规。
- 期望产出：LC 法官对内部并行（thread/OpenMP）的接受度 + 大数运算 limb 分块的
  低同步开销并行模板。

### Q4：SWAR / 多 limb 打包的深层模式（非 base-10^9）
- 问题：当前 base-10^9 limb 用 u128 除法劣化（52%）。能否识别**小位宽 limb**（uint8/uint16）
  或改用 base-2^32 limb + 硬件 `addcarry` 链（`_addcarry_u64`）做真·进位链向量化？
- 关键约束：需 Opus 5 评估 `_addcarry_u64` 跨 limb 进位传播在 AVX2 上的可行性
  （lane 间 carry 需 movemask + 标量修正，是否值得）。

### Q5：cycles 维度真值（v2 惩罚模型校准）
- 问题：用户最初硬指标是 **v2 cycles ≤ 93%**，但当前以 VM Ir 代理（7B13 真机未到位）。
  v2 静态模型（zen3_penalty.json 每指令 latency+port+rpt）对 AVX2 端口竞争、
  shuffle、cache miss 的覆盖是否充分？Ir 降了但 cycles 可能没降（port 竞争）。
- 期望产出：v2 模型对 AVX2 宽指令的校准建议；或确认 Ir 代理在 Zen3 上的有效性边界。

## 用户决策点（需 Opus 5 辅助判断）
- A) 放宽"通用禁止特调"铁律，允许 I/O 解析层 SIMD 化（Q1）→ 直接破 99.8% strchr 锁死
- B) 转 GCC M 融合（Q2）→ 工程量大但空间最深
- C) 转 L3 多核（Q3）→ 需确认 LC 合规
- D) 接受通用层已无空间，沉淀算子资产，转向 cycles 真值校准（Q5）
