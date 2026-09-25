# profiler — avx2_opt 测速器（callgrind 采集 + bytecmp 闸门）

## 鹅鹅鹅，测速器能写，而且本地就能验证

之前把"测速器"和"GCC M 编译链"混为一谈了。澄清：
- **GCC M**（GIMPLE→C++）确实要 VM 上编译好的 `xg++` 才能真跑 → 等 VM。
- **测速器**（callgrind Ir 采集 + 解析 + bytecmp 闸门）是**纯 Python + SSH/valgrind 调用**，
  不依赖 GCC M。代码现在就写出来，而且**本地 Windows（有 MinGW g++）就能验证解析器与闸门**。

## 模块

| 文件 | 职责 | 本地可跑 |
|---|---|---|
| `callgrind.py` | 解析 callgrind.out → 结构化 Ir JSON（total/per-fn/per-line）；`collect_remote()` SSH 编译+valgrind 采集 | 解析 ✅；远程采集需 VM |
| `hotspot.py` | 按 self_ir 降序排序函数/行，给占比 | ✅ |
| `gate.py` | ref/cand 同输入 bytecmp，汇总 failures + Ir 前后对比 | ✅（MinGW g++ 编译本地二进制） |
| `driver.py` | 闭环：编译→(远程)profile→gate→report | 本地模式 ✅；`--remote` 需 VM |

## 铁律落点（见 SPEC_AMENDMENTS.md）
- 唯一真值 = callgrind Ir（`-march=<TARGET>`，绝不用 `native`）。
- 禁止 `#pragma GCC optimize`；本模块只生成命令行。
- VMware 客户机无虚拟 PMU → perf 不可用 → 只能 callgrind 软件计数。

## 本地验证记录（2026-08-22）
- 解析器：假 callgrind.out（真实格式 `Ir file:line`）→ total_ir=21551170，parse_hex 占 85.38%、skip_spaces 10.3% ✓
- 闸门：
  - 等价 ref/cand → `passed=true, failures=0` ✓
  - 故意错误 cand（去 `s%=16`）→ `passed=false, failures=1` ✓
- 远程采集：VM 不可用时 `collect_remote` 优雅报错跳过，本地闸门照常 ✓

## 已知坑（已修）
- MinGW exe 在 Python subprocess 下需：绝对 Windows 路径 + 隐藏窗口 + 大栈数组改 `static`（否则 STACK_OVERFLOW rc=0xC00000FD）。

## 等 VM 回来后的真跑
```
python driver.py --ref src/ref.cpp --cand src/cand.cpp \
  --input tests/in1.txt,tests/in2.txt --target-arch znver3 --remote
```
→ 真 callgrind Ir 真值 + bytecmp 闸门，闭环收口。
