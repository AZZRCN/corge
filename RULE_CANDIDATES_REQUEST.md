# 请求线上 LLM 产出更多通用优化规则候选

> 用途：把本文件作为 prompt 喂给线上 LLM，请它针对 **avx2_opt 通用优化器** 挖掘一批
> 「能降低指令数（Ir）的源码级改写候选」。LLM 按文末 JSON schema 回传候选，
> 我们再用 `optimizer/ingest_candidates.py` 落成 `rule_*.py`，经 bytecmp + callgrind 真值
> 验证后并入搜索。这样 LLM 负责「想点子」，框架负责「验真伪」，整体效率约 3×。

---

## 0. 项目铁律（不可违反，违反的候选一律丢弃）

1. **通用优化器，禁止特调任何具体题目**。avx2_opt 面向任意 C++ 源码，
   不是为某个 Library Checker 题（ADD/HEX/DEC 等）定制。候选人必须是
   **对任意同构热点成立的通用改写模式**；可以用 DEC/HEX 的代码作【实例化示例】，
   但模式本身不能只对该题成立（例如「把任意 `for` 累计 `v=v*10+d` 的 ASCII→int 循环
   改成 4-char SWAR 展开」是通用模式；「把 DEC 的 `parse_u64` 函数体硬编码替换」不是）。
2. **唯一真值 = callgrind 指令数（Ir）**。我们不优化墙钟/cycles，只优化 Ir。
   编译选项固定 `g++ -O3 -std=c++17 -march=znver3`（= AMD EPYC 7B13 Zen3）。
   候选必须说明「预期降低 Ir 的机制」（如消除循环控制、减少依赖链、批量向量化省_scalar 指令）。
3. **绝不引入 `#pragma GCC optimize`**（会触发 LC 编译错误）。允许且仅允许
   `#pragma GCC target("avx2,bmi,bmi2,popcnt,lzcnt")` 与 `#include <immintrin.h>`。
   SIMD 用 AVX2/256-bit 上限（目标机无 AVX-512）。
4. **确定性/语义等价**。改写不能改变数值结果——框架用 bytecmp（同输入比 stdout）把关，
   任何数值差异直接淘汰。允许等价代数变形、循环展开、向量化，但禁止近似/截断。

---

## 1. 现有规则清单（避免重复，LLM 应补空白）

已落地（收益均经 VM callgrind 实测，多为噪声级，基线已 `-O3` 极致）：

| 规则名 | applies_to | risk | 做什么 | 实测 |
|---|---|---|---|---|
| dec_short_parse | dec_add | low | `parse_u64` 标量循环→4-char SWAR 展开 | Ir 噪声级 |
| dec_short_fmt | dec_add | low | `fmt_u64` 除模循环→反转写 | Ir 噪声级 |
| carry_chain_adc | generic | mid | limb 加法链→`_addcarry_u64` | 零收益（已 -O3） |
| scan_avx2 | generic | mid | `skip_until(sep)`→AVX2 movemask 扫描 | 零收益（无匹配模式） |
| hex_parse_simd | hex_add | high | 16-char→limb 的 AVX2 ascii→nibble | 零收益（骨架未接真值） |
| simd_memcpy | generic | low | 32B 对齐 store/load | 零收益 |
| loop_interchange | generic | high | 双嵌套 for 交换（cache 优化，Ir 中性） | Ir 中性/微负 |

**空白区（LLM 重点挖掘方向，预期能实打实降 Ir 的 high-risk 类）：**
- **批量向量化解析/格式化**：循环读 N 个连续字符转 limb（十进制/十六进制）、循环写 limb 为
  十进制/十六进制数字串——用 AVX2 一次处理 16/32 字节，省大量标量指令。
- **循环分块（tiling）/寄存器阻塞**：大循环拆块提升 ILP 与寄存器复用。
- **循环融合 / 标量替换（scalar replacement）**：相邻循环合并、数组元素提升为标量。
- **归约向量化**：sum/min/max 类归约循环的 AVX2 水平归约。
- **内存拷贝/清零的对齐 256-bit 化**：已知模式但需针对真实热点实例化。

---

## 2. 候选 JSON schema（LLM 输出格式）

LLM 必须输出**严格 JSON**，结构如下。每个候选一个对象：

```json
{
  "candidates": [
    {
      "name": "dec_batch_parse_simd",          // [必须] 蛇形命名，唯一；生成文件名 rule_<name>.py
      "applies_to": "generic",                 // [必须] generic | dec_add | hex_add | 其他 hint
      "risk": "high",                           // [必须] low | mid | high
      "match_code": "return 'for (int i = 0; i < n; ++i) v = v * 10' in src",  // [必须] Python 表达式/函数体（每行缩进4空格），判断源码是否含可改写特征；禁止 import/exec/eval/open/os./subprocess
      "old_block": "static inline uint64_t parse_u64(const char* s, int n) {\n    uint64_t v = 0;\n    for (int i = 0; i < n; ++i) v = v * 10 + uint64_t(s[i] - '0');\n    return v;\n}",  // [必须] 精确原代码片段（字符串），供 src.replace 匹配；必须能在目标源码中精确定位
      "new_block": "static inline uint64_t parse_u64(const char* s, int n) {\n    ...AVX2 批量版本... \n}",  // [必须] 改写后代码片段（字符串）；必须可编译、语义等价
      "ir_mechanism": "一次 _mm256_loadu_si256 处理 32 字符，用 BMI2 _mulx/_shrx 做 SWAR 基转换，省 32 次标量 v*10+d 与边界分支",  // [必须] 说明为何降 Ir
      "illustration": "DEC parse_u64 / 任意 ASCII 十进制串→整数 的标量累计循环"  // [必须] 通用模式描述 + 实例化示例
    }
  ]
}
```

**字段约束：**
- `name`：蛇形、字母数字下划线；生成 `rule_<name>.py`，重复名会覆盖。
- `match_code`：会被执行，只能是无副作用的 `return <expr> in src` 形式；可引用 `src` 变量。
  禁止 `import`/`exec`/`eval`/`open`/`os.`/`subprocess`/`sys.`。
- `old_block` / `new_block`：是**字符串数据**（不是执行），可含 intrinsics（`__m256i` 等）、
  换行用 `\n`。`old_block` 必须能在目标源码中 `in` 精确定位（否则 rewrite 自动 no-op 跳过）。
- `new_block` 必须：① 可编译（`-O3 -march=znver3`，可用 `<immintrin.h>`）；
  ② 与 `old_block` 语义等价（bytecmp 把关）；③ 不引入 `#pragma GCC optimize`。

---

## 3. 产出后如何验证（我们侧，LLM 无需做）

```bash
# 1) LLM 回传 candidates.json -> 落成规则
python optimizer/ingest_candidates.py candidates.json

# 2) 加载规则并跑 search（VM callgrind Ir 真值收口）
python -m optimizer.search --target hex_add --src <基线.cpp> --remote
# 或本地仅验证正确性（无 VM）：
python optimizer/selftest_local.py

# 3) 接受标准：bytecmp PASS 且 callgrind Ir 严格下降（相对基线 > eps）
#    不降或数值错误的候选自动淘汰，绝不进入产物。
```

---

## 4. 反面教材（LLM 不要产出这类）

- ❌ 只针对 `dec_best/add_opt.cpp` 里某个具体函数名硬编码替换（违反通用性）。
- ❌ 引入 `#pragma GCC optimize("O3","unroll-loops")` 之类（触发 LC CE）。
- ❌ 把 `double` 当 `float` 近似、或截断精度换速度（bytecmp 会 FAIL）。
- ❌ 只说「这样更快」却无 Ir 下降机制说明（我们无法判断，且实测会证伪）。
- ❌ 产出 AVX-512 指令（目标机 EPYC 7B13 Zen3 无 AVX-512，物理不存在）。

---

## 5. 期望产出规模

请产出 **5–15 条**候选，优先 high-risk 的批量向量化/循环变换类（§1 空白区），
因为它们是唯一可能实打实降 Ir 的方向；low/mid 的确定性等价改写也欢迎但请标注
「预期 Ir 收益小（基线已 -O3）」。每条都必须按 §2 schema 给全字段。
