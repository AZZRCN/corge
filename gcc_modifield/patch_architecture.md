# GCC 11.4 O3 预展开改造 - Patch 架构设计

## 项目目标
改造 GCC 11.4，新增 `-fo3-pre-expand` 开关。开启后：
1. 在当前指令集下对 .cpp 文件应用所有 15 个 O3 独有优化 pass
2. 优化完成后输出 .cpp 文件（合法 C++20 源码）
3. 跳过 RTL/backend，提前退出编译

**用途**：绕过 LC (judge.yosupo.jp) 评测只允许 -O2 的限制。生成的 .cpp 以纯 -O2 编译时，已固化 O3 优化。

## 用户决策（2026-07-18）
- O3 范围：所有 15 个 O3 独有 pass
- 改造方式：改 gcc 源码内置 emitter（非外部脚本，非插件）
- 编译环境：VM Ubuntu（192.168.1.55, gcc 15.2.0）
- 源码位置：`d:\gcc modifield\gcc-11.4.0\`（已复制，109102 文件）

## 15 个 O3 独有优化（opts.c:530-545）
1. fgcse-after-reload
2. fipa-cp-clone
3. floop-interchange
4. floop-unroll-and-jam
5. fpeel-loops
6. fpredictive-commoning
7. fsplit-loops
8. fsplit-paths
9. ftree-loop-distribution
10. ftree-loop-vectorize
11. ftree-partial-pre
12. ftree-slp-vectorize
13. funswitch-loops
14. fvect-cost-model=dynamic
15. fversion-loops-for-strides

## Patch 文件清单

| 文件 | 修改类型 | 行数估计 | 说明 |
|------|----------|----------|------|
| `gcc/common.opt` | 新增选项 | +4 | 添加 `fo3-pre-expand` 选项定义 |
| `gcc/opts.c` | 修改 | +20 | 处理 `-fo3-pre-expand`，强制启用 15 个 O3 flag |
| `gcc/gimple-to-cpp.c` | 新建 | 2000-4000 | GIMPLE→C++ emitter 主体 |
| `gcc/gimple-to-cpp.h` | 新建 | +30 | emitter 函数声明 |
| `gcc/cgraphunit.c` | 修改 | +15 | 在 `symbol_table::compile()` 插入 emitter + 提前退出 |
| `gcc/Makefile.in` | 修改 | +2 | 添加 `gimple-to-cpp.o` 到编译列表 |
| `gcc/passes.def` | 可能修改 | - | 确保 O3 pass 在 emitter 调用前全部执行 |

## 详细设计

### 1. common.opt 新增选项

参考 `fpeel-loops` 格式（common.opt:2906）：
```
fo3-pre-expand
Common Var(flag_o3_pre_expand) Optimization
Perform O3 pre-expansion and emit C++ source instead of compiling to object.
```

位置：放在 O3 相关选项附近（如 `fpeel-loops` 之后）。

### 2. opts.c 选项处理

在 `maybe_default_options`（opts.c:646 调用点）之后或 `decode_options` 中，添加逻辑：
- 检测 `flag_o3_pre_expand`
- 若为真，强制设置 15 个 O3 独有 flag 为启用状态
- 设置输出文件为 .cpp（覆盖 asm_out_file 的逻辑）

```c
// 伪代码
if (flag_o3_pre_expand)
{
  flag_gcse_after_reload = 1;
  flag_ipa_cp_clone = 1;
  flag_loop_interchange = 1;
  flag_loop_unroll_and_jam = 1;
  flag_peel_loops = 1;
  flag_predictive_commoning = 1;
  flag_split_loops = 1;
  flag_split_paths = 1;
  flag_tree_loop_distribution = 1;
  flag_tree_loop_vectorize = 1;
  flag_tree_partial_pre = 1;
  flag_tree_slp_vectorize = 1;
  flag_unswitch_loops = 1;
  flag_vect_cost_model = VECT_COST_MODEL_DYNAMIC;
  flag_version_loops_for_strides = 1;
}
```

### 3. cgraphunit.c 插入点

在 `symbol_table::compile()`（cgraphunit.c:2269）中，IPA passes 完成后、`expand_all_functions()` 之前插入：

```c
void symbol_table::compile (void)
{
  // ... 现有 IPA passes ...

  if (flag_o3_pre_expand)
  {
    gimple_to_cpp_emit_all(asm_out_file);  // 输出所有函数到 .cpp
    return;  // 跳过 expand_all_functions 和后续 RTL/backend
  }

  // ... 现有 expand_all_functions ...
}
```

**关键**：emitter 必须在所有 GIMPLE pass（含 O3 独有）完成后调用。IPA passes 包含了大部分 O3 优化，所以在 IPA 之后是正确位置。

### 4. gimple-to-cpp.c Emitter 设计

#### 4.1 主入口
```c
void gimple_to_cpp_emit_all(FILE *out);
```
- 遍历所有 `FOR_EACH_FUNCTION_WITH_GIMPLE_BODY(node)`
- 对每个函数调用 `gimple_to_cpp_emit_function(node->decl, out)`
- 遍历所有 `FOR_EACH_DEFINED_VARIABLE(node)` 输出全局变量

#### 4.2 单函数输出流程
```
1. push_cfun(DECL_STRUCT_FUNCTION(fndecl))
2. 输出函数签名: <ret_type> <name>(<args>)
   - ret_type: TREE_TYPE(DECL_RESULT(fndecl)) 或 TREE_TYPE(fndecl)
   - name: IDENTIFIER_POINTER(DECL_NAME(fndecl))
   - args: 遍历 DECL_ARGUMENTS(fndecl)
3. 输出 "{\n"
4. 输出局部变量声明:
   - FOR_EACH_LOCAL_DECL(cfun, ix, var) → print_declaration
   - FOR_EACH_SSA_NAME(ix, name, cfun) → "  <type> ssa_<version>;\n"
5. 输出 CFG:
   - FOR_EACH_BB_FN(bb, cfun)
     - 输出 "  /* BB <index> */\n"
     - PHI 节点: gsi_start_phis(bb) → 转换为 if-else 链
     - 语句: gsi_start_bb(bb) → 按 gimple_code 分发
6. 输出 "}\n"
7. pop_cfun()
```

#### 4.3 语句分发（参考 pp_gimple_stmt_1:2601）
```c
switch (gimple_code(stmt))
{
  case GIMPLE_ASSIGN:  // 最常见
    // lhs = rhs1 op rhs2;
    // 复用 dump_unary_rhs/dump_binary_rhs/dump_ternary_rhs 逻辑
  case GIMPLE_CALL:
    // lhs = fn(args); 或 fn(args);
    // 处理 internal_fn（IFN_*）特殊情况
  case GIMPLE_COND:
    // if (lhs <op> rhs) goto true_label; else goto false_label;
  case GIMPLE_RETURN:
    // return retval;
  case GIMPLE_GOTO:
    // goto dest;
  case GIMPLE_LABEL:
    // dest:
  case GIMPLE_SWITCH:
    // switch (index) { case ...: goto ...; }
  case GIMPLE_BIND:
    // 嵌套作用域 { }
  case GIMPLE_NOP: break;
  case GIMPLE_DEBUG: break;  // 跳过
  case GIMPLE_ASM:
    // __asm__ volatile (...);
  default:
    // 输出注释 /* unsupported: <code_name> */
}
```

#### 4.4 PHI 节点转换（关键难点）
GIMPLE PHI 在 C++ 中无直接对应。两种策略：

**策略 A（前驱 BB 末尾赋值）**：
```cpp
// BB1 末尾: goto BB3;
// BB2 末尾: goto BB3;
// BB3 PHI: x = PHI<val1(BB1), val2(BB2)>
// 转换为：在 BB1 末尾加 x = val1; 在 BB2 末尾加 x = val2;
```
- 优点：生成的代码自然，C++ 编译器可再优化
- 缺点：需预扫描所有 PHI，修改前驱 BB 输出

**策略 B（BB 开头 if-else 链）**：
```cpp
// BB3:
//   if (came_from_BB1) x = val1;
//   else if (came_from_BB2) x = val2;
```
- 优点：实现简单
- 缺点：需引入 "last_bb" 变量追踪来源

**选择**：策略 A（更自然，C++ 编译器可消除冗余赋值）

#### 4.5 SSA 名处理
- `SSA_NAME_VAR` 关联 _DECL 时：用原名（如 `x`），但需加版本避免冲突（如 `x_5`）
- 无名 SSA：用 `ssa_<version>`（如 `ssa_5`）
- 所有 SSA 名在函数头预声明（`<type> ssa_5;`）
- 类型从 `TREE_TYPE(name)` 获取

#### 4.6 运算符映射（复用 op_symbol_code）
| tree_code | C++ 运算符 |
|-----------|-----------|
| PLUS_EXPR | + |
| MINUS_EXPR | - |
| MULT_EXPR | * |
| LSHIFT_EXPR | << |
| RSHIFT_EXPR | >> |
| BIT_AND_EXPR | & |
| BIT_IOR_EXPR | \| |
| BIT_XOR_EXPR | ^ |
| EQ_EXPR/NE_EXPR/LT_EXPR/LE_EXPR/GT_EXPR/GE_EXPR | ==/!=/</<=/>/>= |
| NEGATE_EXPR | -（一元） |
| BIT_NOT_EXPR | ~ |
| TRUTH_NOT_EXPR | ! |
| ADDR_EXPR | & |
| INDIRECT_REF | * |
| ABS_EXPR | std::abs 或三元 |
| MIN_EXPR/MAX_EXPR | std::min/std::max |
| CONVERT_EXPR/NOP_EXPR | (type) |
| ARRAY_REF | a[i] |
| COMPONENT_REF | a.b 或 a->b |
| MEM_REF | *(ptr+offset) |

#### 4.7 类型输出
复用 `dump_generic_node` 对类型的处理（tree-pretty-print.c:1737-1774）：
- VOID_TYPE/INTEGER_TYPE/REAL_TYPE/COMPLEX_TYPE/VECTOR_TYPE/ENUMERAL_TYPE/BOOLEAN_TYPE
- POINTER_TYPE: `<base_type> *`
- REFERENCE_TYPE: `<base_type> &`
- ARRAY_TYPE: `<base_type> [<size>]`
- RECORD_TYPE: `struct <name>` 或 `class <name>`
- FUNCTION_TYPE/METHOD_TYPE: 函数指针

## 技术难点与对策

### 难点 1：PHI 节点（已设计策略 A）
- 预扫描每个 BB 的 PHI，收集 (bb, phi_result, [(pred_bb, def), ...])
- 输出前驱 BB 时，在 goto 前插入 `phi_result = def;`

### 难点 2：SSA 名生命周期
- C++ 变量需先声明后使用
- 在函数头预声明所有 SSA 名（`FOR_EACH_SSA_NAME`）
- 类型从 `TREE_TYPE(name)`

### 难点 3：内部函数 IFN_*
- `gimple_call_internal_p` 检测
- 常见 IFN（MASK_LOAD/MASK_STORE/AVG_FLOOR 等）映射到 C++ intrinsics 或内联汇编
- 不认识的 IFN 输出注释并 fallback 到普通 call

### 难点 4：GIMPLE ASM
- GIMPLE ASM 与 C++ asm 语法不同
- 直接输出 `__asm__ __volatile__(...)` 并尽力转换

### 难点 5：全局变量初始化
- `FOR_EACH_STATIC_INITIALIZER` 处理
- `DECL_INITIAL` 输出初始值（CONSTRUCTOR/STRING_CST/INTEGER_CST 等）

### 难点 6：类型完整性
- 匿名 struct/union：从 `TYPE_FIELDS` 重建字段
- 局部 class：从 `TYPE_NAME` 获取名字
- 模板实例化：保持模板名（可能丢失模板参数，需特殊处理）

## Baseline 编译状态
- VM: /home/azzr/gcc-work/build/
- 第一次失败：GCC 15 把 simple-object-mach-o.c:1231 的 -Wincompatible-pointer-types 升级为 error
- 修复：`set_32 (&index[i], index[i])` → `set_32 ((unsigned char *) &index[i], index[i])`
- 重新 make PID=78748，预计 1-2 小时

## 实现顺序
1. 等 baseline 编译完成（验证环境）
2. 实现 common.opt + opts.c（选项定义）
3. 实现 gimple-to-cpp.h + gimple-to-cpp.c 骨架（dispatcher + 类型输出）
4. 实现各 gimple_code 的 emitter（assign/call/cond/return/goto/label/switch/bind）
5. 实现 PHI 节点转换
6. 实现 SSA 名声明
7. 修改 cgraphunit.c 插入点
8. 修改 Makefile.in
9. 编译改造版 gcc
10. 测试 `-fo3-pre-expand` 输出 .cpp
11. 验证输出的 .cpp 能以 -O2 编译并运行正确

## 关键源码参考位置
- `gcc/opts.c:530-545` - O3 独有 15 flag 定义
- `gcc/opts.c:646` - maybe_default_options 调用点
- `gcc/cgraphunit.c:2269` - symbol_table::compile() 入口
- `gcc/cgraphunit.c:2313-2323` - output_in_order 区域
- `gcc/gimple-pretty-print.c:2571-2654` - pp_gimple_stmt_1 dispatcher
- `gcc/gimple-pretty-print.c:633-689` - dump_gimple_assign 参考
- `gcc/tree-pretty-print.c:4095-4258` - op_symbol_code 运算符映射
- `gcc/tree-cfg.c:8005-8258` - dump_function_to_file 函数输出参考
- `gcc/gimple.h:30-35` - enum gimple_code 定义
- `gcc/gimple.def` - 所有 GIMPLE 语句类型
- `gcc/tree.def` - 所有 tree_code 定义
- `gcc/basic-block.h:217-253` - FOR_EACH_BB_FN 等遍历宏
- `gcc/cgraph.h:3041` - FOR_EACH_FUNCTION 宏
