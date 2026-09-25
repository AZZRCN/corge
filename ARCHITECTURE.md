# 高性能算法优化器 - 架构规范文档（修订版）

**版本**: v0.2 Refined  
**日期**: 2026-08-22  
**目标平台**: Ubuntu Linux (x86-64)  
**应用场景**: 算法级高性能计算优化（OJ代码风格）

---

## 1. 系统总体设计

### 1.1 核心定位

本系统是一个**完全自动化的算法级代码优化工具链**，面向追求极限墙钟性能的场景（如竞速编程、算法竞赛）。

**关键特性**：
- **多维测速** - 墙钟、指令计数、缓存miss、callgrind等
- **硬件建模** - 导入CPU参数（频率、缓存、指令集周期数等）
- **自动优化** - 遗传算法驱动，无人值守推进
- **源码级变换** - 通过GIMPLE中间表示输出优化后源码
- **测试驱动** - gen.cpp + 对拍.cpp确保功能正确性

### 1.2 设计原则

1. **功利优先** - 追求具体硬件上的最快墙钟时间
2. **模型误差可接受** - callgrind与真机miss率有偏差是正常的
3. **代码级精细分析** - 不被统一编译开关限制，因代码而异
4. **参数自适应** - 遗传算法参数范围根据代码特征动态调整
5. **无人值守运行** - 支持长期后台自动优化迭代

### 1.3 输入约束

- **源码**: 单个C/C++文件（.c/.cpp）
- **测试**: gen.cpp（生成测试数据）+ 对拍.cpp（参考实现）
- **编译**: 强制 `-O2` 编译
- **pragma**: 检测到 `#pragma GCC optimize("O3")` 等直接abort()
- **环境**: 专用Ubuntu服务器（极低噪声，<5% 时间波动）
- **通信**: SSH通道

---

## 2. 模块划分

```
优化器系统架构
│
├─ 输入处理 (Input Handler)
│  ├─ 源码读取 & pragma检查
│  ├─ 测试代码验证 (gen.cpp + 对拍.cpp)
│  └─ 基础编译检查
│
├─ 代码分析 (Code Analyzer)
│  ├─ Token化 (词法分析)
│  ├─ GIMPLE IR解析
│  ├─ 特征提取 (循环深度/访存/依赖)
│  └─ 优化空间评估
│
├─ 测速 (Benchmarking)
│  ├─ 基准程序运行 (1M单周期指令)
│  ├─ 稳定性判定 (见7.5)
│  ├─ 墙钟测速
│  ├─ Callgrind集成
│  └─ 数据归一化 (见7.6)
│
├─ 代码变换 (Code Transformer)
│  ├─ GIMPLE优化规则库
│  ├─ 遗传算法参数应用
│  ├─ GIMPLE → C++ 转换
│  └─ 线程安全检查 (见7.3)
│
├─ 遗传算法 (Genetic Algorithm)
│  ├─ 个体编码与基因表示
│  ├─ 适应度评估与选择
│  ├─ 交叉与变异
│  ├─ 参数范围自适应
│  └─ 收敛判定 (见10.3)
│
├─ 验证 (Validation)
│  ├─ 编译验证 (-O2)
│  ├─ 功能测试 (gen+对拍)
│  ├─ 性能回归检测
│  └─ 数值精度检查 (可选)
│
└─ 输出 (Output Handler)
   ├─ 优化后源码
   ├─ 性能报告 (JSON)
   ├─ 优化链路日志 (CSV)
   └─ 诊断信息
```

---

## 3. 数据流与工作流

### 3.1 完整优化流程

```
用户提交源码 + gen.cpp + 对拍.cpp
     ↓
[1] 输入处理
    - 读取并检查pragma
    - 验证gen.cpp和对拍.cpp
    - 基础编译测试
     ↓
[2] 代码分析
    - 编译为GIMPLE IR
    - 提取代码特征
    - 评估优化空间
     ↓
[3] 基准测试
    - 运行1M单周期指令基准
    - 编译原始代码 (-O2)
    - 预热至稳定（见7.5）
    - 记录基准数据
     ↓
[4] 遗传算法优化迭代
    ┌────────────────────────────┐
    │  Generation N                │
    ├────────────────────────────┤
    │ 生成候选群体                │
    │ ↓                            │
    │ 对每个候选:                  │
    │  [4a] GIMPLE变换             │
    │  [4b] 编译验证               │
    │  [4c] 功能测试               │
    │  [4d] 线程安全检查           │
    │  [4e] 测速 (墙钟+callgrind)  │
    │  [4f] 适应度计算             │
    │ ↓                            │
    │ 选择/交叉/变异 → 下一代      │
    │ ↓                            │
    │ 参数范围自适应               │
    │ ↓                            │
    │ 收敛？(见10.3)               │
    │ 是 → 跳出 | 否 → 继续        │
    └────────────────────────────┘
     ↓
[5] 最优解验证
    - 功能测试（重复3次确认）
    - 性能测速稳定性检查
     ↓
[6] 输出生成
    - 优化后源码
    - 性能报告与诊断
    - 优化链路日志
     ↓
完成
```

---

## 4. 关键数据结构

**代码特征集** (Feature Vector):
```json
{
  "loop_depth_max": 3,
  "loop_iterations_sum": 1000000,
  "memory_access_pattern": "sequential",
  "data_dependency_score": 0.6,
  "control_flow_complexity": 0.4,
  "working_set_size_kb": 512,
  "simd_potential": 0.85,
  "has_recursion": false,
  "has_dynamic_allocation": false
}
```

**遗传算法个体** (Candidate):
```json
{
  "id": "gen5_pop23",
  "genes": {
    "loop_unroll": 4,
    "simd_width": 256,
    "cache_block": 128,
    "inline_threshold": 100,
    "prefetch_distance": 4,
    "scheduling_strategy": "aggressive"
  },
  "measurements": {
    "wallclock_ms": 651.23,
    "instructions": 3.1e9,
    "l3_miss_rate": 0.032,
    "callgrind_cost": 3.2e9
  },
  "fitness_score": 0.42,
  "status": "valid"
}
```

**测速结果** (BenchmarkResult):
```json
{
  "wallclock_ms": 651.23,
  "wallclock_normalized": 0.427,
  "instructions_executed": 3.1e9,
  "l1_miss_rate": 0.015,
  "l2_miss_rate": 0.025,
  "l3_miss_rate": 0.032,
  "callgrind_cost": 3.2e9,
  "callgrind_normalized": 0.711,
  "stability_score": 0.98,
  "timestamp": "2026-08-22T14:35:20Z"
}
```

---

## 5. API / 接口规范

### 5.1 命令行接口

```bash
optimizer [OPTIONS] <source_file> <gen_file> <ref_file>

OPTIONS:
  -h, --help                      显示帮助
  -o, --output <dir>              输出目录 (默认: ./output)
  -m, --mode <mode>               优化模式: full|quick|analyse (默认: full)
  --iterations <N>                遗传算法最大代数 (默认: 100)
  --population <N>                种群大小 (默认: 50)
  --timeout <seconds>             优化总超时 (默认: 3600)
  --weights <w1,w2,w3>            适应度权重: wallclock,miss,callgrind
                                  (默认: 0.5,0.3,0.2)
  --stability-threshold <abs,rel,max>
                                  稳定性阈值
                                  (默认: 2ms,5%,50)
  --hardware-config <file>        硬件参数配置 (JSON)
  --precision <epsilon>           数值精度容差 (可选)
  --no-ml                         禁用ML辅助 (当提供时)
  --verbose                       详细日志
  --output-format <fmt>           输出格式: source,json,csv (默认: all)

EXAMPLES:
  optimizer -m full solution.cpp gen.cpp ref.cpp
  optimizer --timeout 7200 --iterations 200 main.c test_gen.c test_ref.c
```

### 5.2 Python API

```python
from optimizer import Optimizer, Config

config = Config(
    mode="full",
    timeout=3600,
    weights=(0.5, 0.3, 0.2),
    stability_threshold=(2, 0.05, 50),  # 2ms, 5%, 50轮
)

opt = Optimizer(config)
result = opt.optimize(
    source_file="algorithm.cpp",
    gen_file="gen.cpp",
    ref_file="ref.cpp",
    hardware_config="ryzen5950x.json"
)

print(f"Speedup: {result.speedup}x")
print(f"Transforms: {[t.name for t in result.transforms]}")
```

---

## 6. SSH集成

### 6.1 服务架构

```
本地客户端 ←→ SSH ←→ 优化服务器 (Ubuntu)
                      │
                      ├─ optimizer-daemon
                      ├─ job-queue
                      ├─ worker-pool (4 workers)
                      └─ result-storage
```

### 6.2 任务提交与获取

```bash
# 上传文件
scp solution.cpp gen.cpp ref.cpp user@server:/tmp/

# 提交任务
optimizer-cli submit solution.cpp gen.cpp ref.cpp \
  --mode full --timeout 7200

# 返回: job_id = "job_20260822_001"

# 查询状态
optimizer-cli status job_20260822_001

# 获取结果
optimizer-cli fetch job_20260822_001 --output ./results/

# 流式日志
optimizer-cli logs job_20260822_001 --follow
```

---

## 7. 验证与测速

### 7.1 编译验证

```
强制编译选项: -O2 -march=native -fno-fast-math

检查项:
1. 无编译错误
2. 无致命警告 (-Werror)
3. Pragma: 若包含 O3/Ofast，直接abort()
```

### 7.2 功能验证

**输入**：
- `gen.cpp` - 生成测试数据的程序（调用者提供）
- `对拍.cpp` - 参考实现（调用者提供）
- 待验证的优化代码

**验证流程**：
```
步骤:
1. 编译 gen.cpp → 生成测试数据生成器
2. 编译 对拍.cpp → 生成参考实现
3. 运行 gen.cpp 生成测试用例集合
4. 对每个测试用例:
   a. 用参考实现（对拍.cpp）生成预期输出
   b. 用优化代码生成实际输出
   c. 逐项对比输出
   d. 若指定了 precision_epsilon，进行浮点误差检查
5. 若发现任何不匹配，标记该候选为 "invalid"，不参与适应度计算
```

**错误处理**：
- 编译错误 → 候选标记为invalid
- 运行时崩溃 → 候选标记为invalid
- 功能不符 → 候选标记为invalid
- 数值精度超出容差 → 候选标记为invalid（若指定了精度）

### 7.3 线程安全检查

**检测方式**：
- GIMPLE层扫描并发模式
- 识别：`pthread_*`、`std::thread`、`#pragma omp parallel` 等

**处理策略**：
```
IF 检测到并发构造:
  IF 是GIMPLE可消除的已知模式:
    - 应用针对性变换消除并发
    - 继续优化
  ELSE:
    - 拒绝优化该候选
    - 标记为 "concurrent_detected"
    - 建议用户检查代码
```

**注**：大多数OJ代码无并发，此检查主要为安全防护。

### 7.4 性能回归检测

```
IF 优化后性能 < 基准性能 × 0.95:
  拒绝该候选（保留基准）
```

### 7.5 稳定性判定标准

**定义**：连续三轮测量在以下条件至少满足一个：
- 绝对误差 < 2ms（默认可配）
- 相对误差 < 5%（默认可配）

即：若最近三轮为 `[t1, t2, t3]`，则：
```
stable := (|t1-t2| < threshold_abs OR |t1-t2|/t1 < threshold_rel) AND
          (|t2-t3| < threshold_abs OR |t2-t3|/t2 < threshold_rel)
```

**热启动过程**：
```
第1轮 → 检查稳定性
第2轮 → 检查稳定性
...
第50轮 → 未稳定 → ERROR
```

**调整方式**：
```bash
optimizer --stability-threshold 5ms,3%,100 source.cpp gen.cpp ref.cpp
# 自定义：绝对误差5ms，相对误差3%，最多100轮
```

### 7.6 适应度计算与归一化

**原始指标**：
- `t` - 墙钟时间（毫秒）
- `m` - L3 miss率（0-1）
- `c` - callgrind成本（指令数）

**归一化**：
```
t_norm = t / t_baseline
m_norm = m / m_baseline
c_norm = c / c_baseline
```

**加权求和**：
```
raw_fitness = w1 * t_norm + w2 * m_norm + w3 * c_norm

其中 w1 + w2 + w3 = 1
默认: (w1=0.5, w2=0.3, w3=0.2)
```

**特殊情况** - 若某指标无法获取，进行权重转移：
```
IF 无法获取callgrind_cost:
  fitness = (0.5*t_norm + 0.3*m_norm) / 0.8
  # w3权重分配给t_norm和m_norm
```

**最小化目标**：fitness越小越好

---

## 8. 代码变换工具链

### 8.1 工具架构

**核心工具**：GCC Modified (D:\gcc_modified)
- GIMPLE → C++ 转换能力（GCC中间表示）
- GIMPLE是机器码风格的IR，便于精细优化
- 优化后回译为C++源码

**工作流程**：
```
原始C/C++代码
    ↓ [GCC前端编译]
  GIMPLE IR
    ↓ [遗传算法参数应用优化规则]
  优化后GIMPLE
    ↓ [GCC后端反编译]
  优化后C++源码
```

### 8.2 支持的优化规则

| 规则 | 目标 | GIMPLE操作 | 参数范围 |
|------|------|---------|---------|
| Loop Unrolling | 展开循环减少跳转 | 复制GIMPLE块 | [1,2,4,8,16,32] |
| Vectorization | SIMD向量化 | 转换访存为向量指令 | [128,256,512] |
| Data Layout | AoS ↔ SoA | 重排结构体成员 | [AoS,SoA,blocked] |
| Cache Blocking | 分块提高缓存命中 | 分解循环 | [64,128,256,512] |
| Function Inlining | 消除调用开销 | 展开函数体 | [50,100,200] |
| Prefetching | 提前加载数据 | 插入prefetch指令 | [1,4,8,16] |
| Instruction Scheduling | 重排指令减依赖 | 调整语句顺序 | [basic,aggressive] |

### 8.3 扩展新规则

1. 在GIMPLE层定义变换逻辑
2. 参数化关键参数
3. 添加到遗传算法基因空间
4. 提供编译/验证支持

**注**：GIMPLE → C++ 转换较成熟，扩展是简单工作。

---

## 9. 硬件建模

### 9.1 硬件配置文件格式 (JSON)

```json
{
  "cpu": {
    "model": "AMD Ryzen 5950X",
    "base_frequency_ghz": 3.4,
    "cores": 16,
    "threads": 32
  },
  "cache": {
    "l1_data_kb": 32,
    "l1_data_latency_cycles": 4,
    "l2_kb": 512,
    "l2_latency_cycles": 12,
    "l3_mb": 64,
    "l3_latency_cycles": 42,
    "l3_bandwidth_gbs": 128
  },
  "memory": {
    "type": "DDR4",
    "frequency_mhz": 3600,
    "bandwidth_gbs": 57.6
  },
  "simd": {
    "avx2": true,
    "avx512f": true,
    "avx512_cycles_penalty": 1.0
  }
}
```

**注**：动态频率（Turbo/Boost）认为固定，因为我们只关心相对时间而非绝对时间。

### 9.2 参数导入

```bash
optimizer --hardware-config cpus/ryzen5950x.json source.cpp gen.cpp ref.cpp
```

---

## 10. 遗传算法设计

### 10.1 基因编码

**参数空间**：
```python
genes = {
    "loop_unroll": [1, 2, 4, 8, 16, 32],
    "simd_width": [128, 256, 512],
    "cache_block": [64, 128, 256, 512],
    "inline_threshold": [50, 100, 200],
    "prefetch_distance": [1, 4, 8, 16],
    "scheduling_strategy": ["basic", "aggressive"],
    ...
}
```

每个个体随机采样这些参数。

### 10.2 参数自适应范围

根据代码特征动态调整参数范围：

```
IF loop_depth > 3:
  loop_unroll 禁用超大因子（避免寄存器溢出）
  
IF data_dependency_score > 0.8:
  inline_threshold 减小（避免寄存器压力）
  
IF working_set_size > L3_size:
  启用cache_blocking优化
  
IF simd_potential < 0.3:
  减小simd_width探索范围
```

### 10.3 遗传算法参数

```
种群大小: 50 (可配置)
最大代数: 100 (可配置)
选择方式: 轮盘赌 (Roulette Wheel Selection)
交叉概率: 0.8
变异概率: 0.1 (自适应调整)

收敛条件:
  - 10代无改进 OR
  - 达到迭代上限 OR
  - 超时
```

---

## 11. 基准程序实现

### 11.1 1M单周期指令基准

**目的**：标准化不同环境的测速数据，消除系统差异

**实现**：
```c
// benchmark.c
#include <time.h>

int main() {
    volatile int sum = 0;
    // 1M次单周期指令（加法）
    // 禁用优化 (-O0)
    #pragma GCC optimize("O0")
    for (int i = 0; i < 1000000; i++) {
        sum += 1;  // 单周期指令
    }
    return sum;
}
```

**编译**：
```bash
gcc -O0 -march=native benchmark.c -o benchmark
```

**用途**：
```
baseline_time = 运行1M基准程序的墙钟时间

用户代码优化前: t1
用户代码优化后: t2

相对时间 = t2 / t1  （与baseline_time无关）
```

---

## 12. 输出格式

### 12.1 输出目录结构

```
./output/
├── optimized_source.cpp         优化后源码
├── report.json                  完整性能报告
├── optimization_log.csv         GA迭代日志
├── transformations.txt          应用的变换列表
├── benchmark_original.txt       原始代码测速详情
├── benchmark_optimized.txt      优化代码测速详情
├── stability_report.json        稳定性检查结果
└── diagnostics.txt              诊断与建议
```

### 12.2 性能报告 (report.json)

```json
{
  "metadata": {
    "source_file": "algorithm.cpp",
    "timestamp": "2026-08-22T14:35:20Z",
    "optimization_mode": "full",
    "total_duration_seconds": 1234,
    "hardware_target": "AMD Ryzen 5950X"
  },
  "baseline": {
    "wallclock_ms": 1523.45,
    "instructions": 4.2e9,
    "l3_miss_rate": 0.085,
    "callgrind_cost": 4.5e9
  },
  "optimized": {
    "wallclock_ms": 651.23,
    "instructions": 3.1e9,
    "l3_miss_rate": 0.032,
    "callgrind_cost": 3.2e9
  },
  "improvements": {
    "speedup": 2.34,
    "instruction_reduction_percent": 26.2,
    "miss_rate_reduction_percent": 62.4
  },
  "transforms_applied": [
    {
      "id": 1,
      "name": "Loop Unrolling",
      "target": "main_loop_L42",
      "parameters": {"factor": 4},
      "estimated_contribution": 1.15
    },
    {
      "id": 2,
      "name": "SIMD Vectorization",
      "target": "inner_computation",
      "parameters": {"width": 256},
      "estimated_contribution": 1.28
    }
  ],
  "stability": {
    "baseline_runs": 3,
    "baseline_std_percent": 1.8,
    "optimized_runs": 3,
    "optimized_std_percent": 1.6,
    "reliable": true
  }
}
```

### 12.3 优化链路日志 (optimization_log.csv)

```csv
Generation,Candidate_ID,Unroll,SIMD_Width,Cache_Block,Wallclock_ms,L3_Miss_Rate,Fitness,Status
0,0_001,1,128,64,1523.45,0.0850,1.0000,baseline
0,0_002,2,128,64,1401.23,0.0762,0.9234,selected
0,0_003,4,256,128,951.34,0.0428,0.8901,selected
1,1_001,4,256,64,1012.45,0.0501,0.8234,pruned
1,1_002,4,256,128,951.23,0.0427,0.8902,best
2,2_001,4,256,128,951.45,0.0429,0.8900,stable
...
FINAL,best,4,256,128,651.23,0.0320,0.4200,converged
```

---

## 13. 尚未设计的部分

### 13.1 ML模型集成 ⚠️

**状态**：暂未设计

原因：
- Token化编码方案与层级嵌套结构定义复杂
- ML模型的角色（推荐vs强制）不明确
- 训练数据的获取方式待定

**可能的后续方案**：
1. 咨询在线LLM获取设计建议
2. 从遗传算法历史数据积累训练集
3. 使用迁移学习（基于开源代码库训练基础模型）
4. 可选集成（非核心依赖）

**当前推荐**：
- 优先完成基础遗传算法版本
- ML作为可选加速项（后续迭代）

---

## 14. 设计约束与权衡

| 维度 | 考量 | 决策 |
|------|------|------|
| 优化质量 vs 时间 | 更好解 vs 更快完成 | 可配置超时和迭代数 |
| 精度 vs 速度 | callgrind精确 vs 运行快 | 可配置采样率 |
| 通用性 vs 深度 | 跨代码 vs 极限优化 | 特征自适应参数范围 |
| 代码可读性 vs 性能 | 清晰 vs 激进优化 | 保留原代码注释 |

---

## 15. 风险与缓解

| 风险 | 影响 | 缓解方案 |
|------|------|---------|
| 优化后功能错误 | 生成错误程序 | 强制功能测试（gen+对拍） |
| 性能倒退 | 优化失效 | 回归检测×0.95，保留基准 |
| GA不收敛 | 永不停止 | 设置迭代上限和超时 |
| 硬件模型不准 | 优化不符真实硬件 | callgrind + 真机测速对齐 |
| 并发代码 | 不确定性结果 | GIMPLE层检测+拒绝 |

---

## 16. 版本与计划

- **v0.2** - 架构规范确定（当前）
- **v0.3** - 核心模块实现（输入+分析+测速）
- **v0.4** - 遗传算法 + GIMPLE变换
- **v0.5** - 完整验证 + 输出格式
- **v1.0** - 首个稳定版本 + 测试

---

**文档更新日期**: 2026-08-22  
**下一步**: 模块实现与集成测试
