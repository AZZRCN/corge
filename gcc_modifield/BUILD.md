# gimple-to-cpp：定制 GCC 的反编译后端（deopt）

从 GIMPLE 反编译回**合法 C++20**，用于 `deopt -> re-opt` 流程：把手写 intrinsics 的代码降级成普通 C++，交给 CORGE 重新优化。

## 组成

| 文件 | 说明 |
|---|---|
| `gimple-to-cpp.c` (250 KB) | Emitter：遍历函数体，输出 C++20（跳过 RTL） |
| `gimple-to-cpp.h` | 入口声明 `gimple_to_cpp_emit_all` |
| `o4_passes/` | O4 自创 pass 源码 |
| `apply_patch.sh` | VM 上的集成脚本（解 patch、改 Makefile、重编 all-gcc） |
| `rebuild.sh` / `query_compile.sh` / `query_flags.sh` | 构建与查询辅助 |
| `patch_architecture.md` (9.9 KB) | 集成架构说明 |
| `PROJECT_STATUS.md` | 项目状态快照 |

## 构建步骤（从 gcc-11.4.0 源码）

1. 下载 **gcc-11.4.0** 发布源码并解压（公开 tarball，未随仓库上传）
2. 把 `gimple-to-cpp.c` / `gimple-to-cpp.h` 放进 `gcc/`
3. 在 `gcc/Makefile.in` 的 `OBJS` 列表里加上 `gimple-to-cpp.o`（本树已验证：`gimple-to-cpp.o \` 已存在于 Makefile.in）
4. 在 `symbol_table::compile()`（`gcc/cgraphunit.c`）的 pass 序列之后调用 `gimple_to_cpp_emit_all()`
5. configure + `make -j` **all-gcc**（跳过 libsanitizer 等运行时库）
6. 反编译用法：
   `
   xg++ -O3 -march=<TARGET> -fo3-pre-expand -S src.cpp -o out.pre.cpp
   g++ -O2 -std=c++20 out.pre.cpp -o bin
   `

原始工作目录（VM）：`/home/azzr/gcc-work/gcc-11.4.0`

## 验证

在 `div.cpp`（340 KB）上：产物 **73 KB**，编译通过，输出**逐字节一致**。

## 与 CORGE 的关系

优化器的"代码变换层"可以消费这里的预展开 C++20 作为**待优化中间表示** —— 比直接吃原始源码更容易做激进变换（见 `SPEC_AMENDMENTS` A1.6 节）。

## 在 Library Checker 六题上的评估

见 `../lc_eval/ADD_DEC_NOTES_CORGE*.md`：**三级评估全部 0 命中**
1. 热路径（手写 intrinsics）—— 28 个 mutator 形状全部不匹配
2. 冷路径（标量 limb 循环）—— heuristic 8 代 × 6 候选，0 命中
3. 改写成它认识的形状后 —— 仍 0 命中，CORGE 自报 `vec_blocked=True`（carry 链串行）

**未上传**：gcc-11.4.0 源码树 562 MB（99.99% 是上游发布源码，公开可下载）。
