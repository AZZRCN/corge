# GCC M 流程拆分（gcc_m）

把定制 GCC（`D:\gcc modifield`，gcc-11.4.0 源码树，含 `gimple-to-cpp.c` Emitter）
的多步流水线**单拎成可独立调用的部分**，且每个部分都能作为独立子代理任务并行处理。

## 真实流程边界（已实地核实）

定制 GCC 在 `-fo3-pre-expand` 下，所有 GIMPLE pass（含 O4 独有）完成后，
由 `symbol_table::compile()` 调 `gimple_to_cpp_emit_all`（`gcc/gimple-to-cpp.h`）
把所有函数/全局变量以**合法 C++20** 输出、跳过 RTL。

VM 上有编译好的 `xg++`：
- 路径：`/home/azzr/gcc-work/build/gcc/xg++`，需 `-B/home/azzr/gcc-work/build/gcc/` 指定 cc1plus
- 反编译：`xg++ -O3 -march=<TARGET> -fo3-pre-expand -S src.cpp -o out.pre.cpp`
- 收口：`/usr/bin/g++ -O2 -std=c++20 out.pre.cpp -o bin`

> 本地 `D:\gcc modifield` 是**源码树**，未在 Windows 上 build；VM 当前不可用
> （硬件有别活）。因此 S1/S3 脚本封装 + 文档化 VM 调用路径，真跑等 VM 回来。
> S2（纯 Python diff）**本地立即可跑**，已验证。

## 三个独立可单调用步骤

| 步骤 | 脚本 | 输入 | 输出 | 依赖 | 本地可跑 |
|---|---|---|---|---|---|
| **S1** compile_gimple | `compile_gimple.py` | `src.cpp` | GIMPLE dump +/ 预展开 cpp | — | 需 VM（dry-run 否则） |
| **S2** gimple_diff | `gimple_diff.py` | 两个 GIMPLE dump | diff 报告 JSON | S1(同文件) | ✅ 纯 Python |
| **S3** decompile | `decompile.py` | `src.cpp` | 预展开 `*.pre.cpp` + 验收 | — | 触发需 VM；验收可本地 |

### 调用示例

```bash
# S2 本地立即跑（不需要 GCC/VM）
python3 gimple_diff.py --a work/gimple_dump --b work/gimple_dump_opt \
        --out work/diff_report.json --normalize-ssa

# S1 / S3 触发反编译（VM 上）
python3 compile_gimple.py --src examples/sample.cpp --out-dir work/ \
        --mode both --ssh azzr@192.168.1.66
python3 decompile.py --src examples/sample.cpp --out-dir work/ \
        --ssh azzr@192.168.1.66

# S3 仅本地验收已有 pre.cpp（需本机 g++）
python3 decompile.py --pre work/sample.pre.cpp --verify-only \
        --ref ref_bin --tests cases/ --sys-gpp g++

# 编排：生成子代理任务计划
python3 orchestrate.py --sources examples/sample.cpp --out work/plan.json
```

## 子代理并行契约

- 每个 S1/S2/S3 是**独立子代理任务**；主代理只编排 + 审查（符合"改代码小事情委派 subagent"铁律）。
- 子代理输入：明确文件路径 + 参数；输出：明确产物路径 + 状态（success/fail + delta）。
- 并行模型：跨文件完全并行；同文件内 S2 依赖 S1 的 dump（有序）。
- S1/S3 需 VM → 生成 remote 任务；S2 纯 Python → 可立即并行。
- 任一 S 失败 → 该任务标 fail，不连坐其他并行任务；主代理决定是否重试/人工介入。

## 与优化器（avx2_opt）的关系

- 优化器"代码变换层"可消费 S3 的预展开 C++20 作为**待优化中间表示**
  （比直接吃原始源码更易做激进变换，见 SPEC_AMENDMENTS A1.6）。
- 提交 LC 的代码 = S3 产出 + 系统 g++ 收口编译 + bytecmp 闸门。
- 优化器本身（callgrind 采集/hotspot/变换/闸门）与 gcc_m 同工作区两个子系统。

## 规范修正

见同级 `SPEC_AMENDMENTS.md`：⑨ `-march=<TARGET>` 门控、⑩ A 版、铁律 Ir 主导、
pragma 约束、O4 自创需激进设计等已确认决策。
