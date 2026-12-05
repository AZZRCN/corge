# gimple-to-cpp Emitter（定制 GCC 的反编译后端）

来自 gcc-11.4.0 源码树的 `gcc/gimple-to-cpp.c`（250KB）+ 头文件。
配合 `-fo3-pre-expand` 把所有 GIMPLE pass 完成后的函数体以合法 C++20 输出（跳过 RTL）。

## 用途
deopt → re-opt 流程：把手写 intrinsics 的代码降级成普通 C++，交给 CORGE 重新优化。

## 构建
需要完整 gcc-11.4.0 源码树 + `D` 文件，把这两个文件放进 `gcc/`，在 `Makefile.in` 的 `OBJS` 里加 `gimple-to-cpp.o`，
并在 `symbol_table::compile()` 里调用 `gimple_to_cpp_emit_all`。

## 验证
在 div.cpp（340KB）上产物 73KB、输出逐字节一致。

## LC 评估结论
见 `../lc_eval/ADD_DEC_NOTES_CORGE*.md`：CORGE 对本项目的三级评估（热路径/冷路径/改写形状）全部 0 命中。
