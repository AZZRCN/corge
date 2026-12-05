/* GIMPLE to C++ source emitter.
   Copyright (C) 2021 Free Software Foundation, Inc.

This file is part of GCC.

GCC is free software; you can redistribute it and/or modify it under
the terms of the GNU General Public License as published by the Free
Software Foundation; either version 3, or (at your option) any later
version.

GCC is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or
FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
for more details.

You should have received a copy of the GNU General Public License
along with GCC; see the file COPYING3.  If not see
<http://www.gnu.org/licenses/>.  */

/* 本文件实现 GIMPLE IR -> C++20 源码 的 emitter。
   在 -fo3-pre-expand 开启时，所有 GIMPLE pass（含 O3 独有）完成后，
   由 cgraphunit.c 中的 symbol_table::compile() 调用 gimple_to_cpp_emit_all，
   将所有函数与全局变量以合法 C++20 源码形式输出到指定文件，
   随后跳过 RTL/backend。

   输出原则：
   - 所有 SSA 名在函数头预声明，确保先声明后使用
   - PHI 节点采用策略 A（在每条前驱边上插入对应赋值）
   - 复杂表达式加括号避免优先级问题
   - 不认识的节点退化到 print_generic_expr 或注释 */

#include "config.h"
#include "system.h"
#include "coretypes.h"
#include "backend.h"
#include "target.h"
#include "tree.h"
#include "gimple.h"
#include "gimple-iterator.h"
#include "gimple-pretty-print.h"
#include "tree-pretty-print.h"
#include "tree-cfg.h"
#include "cgraph.h"
#include "dumpfile.h"
#include "gimple-ssa.h"
#include "gimple-expr.h"
#include "stringpool.h"
#include "tree-vrp.h"
#include "tree-ssanames.h"
#include "tree-dfa.h"
#include "function.h"
#include "basic-block.h"
#include "cfganal.h"
#include "cfgloop.h"
#include "bitmap.h"
#include "gimple-to-cpp.h"
#include "attribs.h"
#include "real.h"
#include "fold-const.h"
#include "internal-fn.h"
#include "stor-layout.h"
#include "dominance.h"
#include "ipa-param-manipulation.h"
#include "alloc-pool.h"
#include "symbol-summary.h"
#include "symtab-clones.h"

/* ------------------------------------------------------------------ */
/* 前向声明                                                            */
/* ------------------------------------------------------------------ */

static void emit_type (FILE *out, tree type);
static void emit_ident_str (FILE *out, const char *s);
static void emit_decl_name (FILE *out, tree decl);
static void emit_ssa_name (FILE *out, tree name);
static void emit_tree (FILE *out, tree node);
static int  op_priority (enum tree_code code) ATTRIBUTE_UNUSED;

/* SSA 名友好名称映射：纯 SSA 名（无关联 _DECL）按定义语句语义命名。
   映射按 SSA_NAME_VERSION 索引，NULL 表示该 SSA 名用默认逻辑输出。
   每次 emit_function 开始时重建。  */
static char **ssa_friendly_names = NULL;
static unsigned ssa_friendly_names_size = 0;

/* SSA 名使用计数（按 SSA_NAME_VERSION 索引）。
   用于识别"单次使用"的 SSA 名，以便内联消除传递赋值。  */
static unsigned *ssa_use_counts = NULL;
static unsigned ssa_use_counts_size = 0;

/* SSA 名内联定义语句映射（按 SSA_NAME_VERSION 索引）。
   非NULL 表示该 SSA 名可内联到使用处（其定义语句将跳过输出）。
   记录的是 gassign*，emit_ssa_name 遇到引用时输出其 RHS 表达式。  */
static gassign **ssa_inline_stmts = NULL;
static unsigned ssa_inline_stmts_size = 0;

/* SSA 名声明合并到首次赋值的映射（按 SSA_NAME_VERSION 索引）。
   非 NULL 表示当前函数正在输出，且对应 SSA 名的常量初始化已合并到声明
   （如 "int i_2 = 0;"），emit_bb_non_terminator_stmts 应跳过其定义语句。
   指向 emit_function 中的局部 auto_bitmap，函数返回前设回 NULL。  */
static bitmap ssa_decl_merged = NULL;

/* 当前函数的 entry BB（ENTRY 的唯一 succ），用于 PHI arg 合并判断。
   在 emit_function 中设置，函数返回前设回 NULL。  */
static basic_block cpp_entry_bb = NULL;

/* 当前函数的已消费 BB 集合（被 if/else 结构消费）和 goto 目标集合。
   指向 emit_function 中的局部 auto_bitmap，函数返回前设回 NULL。
   用于 emit_bb_terminator 中判断 while 退出 BB 是否需要显式 goto。  */
static bitmap cpp_consumed_bbs = NULL;
static bitmap cpp_goto_targets = NULL;

/* ------------------------------------------------------------------ */
/* RPO（逆后序）遍历支持                                                */
/* ------------------------------------------------------------------ */

/* BB 的 RPO 顺序数组：cpp_rpo_order[i] = 第 i 个 BB 的 index。
   用于按执行顺序遍历 BB（处理嵌套循环时 BB index 顺序与执行顺序不一致）。  */
static int *cpp_rpo_order = NULL;
static int cpp_rpo_count = 0;

/* BB index → RPO 位置映射：cpp_rpo_pos[bb->index] = 该 BB 在 RPO 中的位置。
   -1 表示该 BB 不在 RPO 中（如 ENTRY/EXIT）。  */
static int *cpp_rpo_pos = NULL;
static unsigned cpp_rpo_pos_size = 0;

/* cpp_dfs_visit 和 build_rpo_order 定义在 free_loops 之后（依赖 cpp_loop_info）  */

/* 内联表达式外层括号控制：true 时顶层内联表达式不加外层括号。
   用于赋值 RHS / return 等顶层场景，避免 x = (a + b); 的冗余括号。
   emit_inline_expr 进入后会立即重置为 false，保证嵌套内联正常加括号。  */
static bool cpp_inline_no_paren = false;

static void
free_rpo_order (void)
{
  if (cpp_rpo_order)
    { free (cpp_rpo_order); cpp_rpo_order = NULL; }
  cpp_rpo_count = 0;
  if (cpp_rpo_pos)
    { free (cpp_rpo_pos); cpp_rpo_pos = NULL; cpp_rpo_pos_size = 0; }
}

/* 判断 succ 是否是 bb 在 RPO 中的下一个 BB（fall-through）。
   RPO 不可用时退化到 index 相邻性判断。  */
static inline bool
cpp_is_fall_through (basic_block bb, basic_block succ)
{
  if (!bb || !succ) return false;
  if (cpp_rpo_pos && cpp_rpo_order)
    {
      int pos_bb = (unsigned) bb->index < cpp_rpo_pos_size
		     ? cpp_rpo_pos[bb->index] : -1;
      if (pos_bb < 0 || pos_bb + 1 >= cpp_rpo_count) return false;
      return cpp_rpo_order[pos_bb + 1] == succ->index;
    }
  return succ->index == bb->index + 1;
}

/* 构建 SSA 名友好名称映射（纯 SSA 名按语义命名）。
   需在 push_cfun 之后调用，遍历当前函数的所有 SSA 名。  */
static void
build_ssa_friendly_names (void)
{
  /* 释放旧数据  */
  if (ssa_friendly_names)
    {
      for (unsigned i = 0; i < ssa_friendly_names_size; ++i)
	if (ssa_friendly_names[i])
	  free (ssa_friendly_names[i]);
      free (ssa_friendly_names);
      ssa_friendly_names = NULL;
      ssa_friendly_names_size = 0;
    }

  if (num_ssa_names == 0)
    return;

  ssa_friendly_names_size = num_ssa_names;
  ssa_friendly_names = XCNEWVEC (char *, ssa_friendly_names_size);

  /* 按语义类型分组计数  */
  unsigned ptr_cnt = 0, val_cnt = 0, sum_cnt = 0, diff_cnt = 0;
  unsigned prod_cnt = 0, cast_cnt = 0, addr_cnt = 0, phi_cnt = 0;
  unsigned call_cnt = 0, arg_cnt = 0, t_cnt = 0;

  for (unsigned i = 1; i < num_ssa_names; ++i)
    {
      tree ssa = ssa_name (i);
      if (!ssa)
	continue;
      /* 虚拟 SSA 名跳过  */
      if (virtual_operand_p (ssa))
	continue;

      tree var = SSA_NAME_VAR (ssa);
      /* 有源变量名的跳过（用默认逻辑 <name>_<version> 输出）  */
      if (var
	  && DECL_NAME (var)
	  && IDENTIFIER_POINTER (DECL_NAME (var))
	  && (TREE_CODE (var) == VAR_DECL
	      || TREE_CODE (var) == PARM_DECL
	      || TREE_CODE (var) == RESULT_DECL))
	continue;

      char buf[64];
      gimple *def = SSA_NAME_DEF_STMT (ssa);

      if (SSA_NAME_IS_DEFAULT_DEF (ssa))
	{
	  /* 默认定义但无源变量名：用 arg_  */
	  snprintf (buf, sizeof (buf), "arg_%u", ++arg_cnt);
	}
      else if (!def || gimple_nop_p (def))
	{
	  snprintf (buf, sizeof (buf), "t_%u", ++t_cnt);
	}
      else if (gassign *assign = dyn_cast<gassign *> (def))
	{
	  enum tree_code code = gimple_assign_rhs_code (assign);
	  switch (code)
	    {
	    case POINTER_PLUS_EXPR:
	      snprintf (buf, sizeof (buf), "ptr_%u", ++ptr_cnt);
	      break;
	    case MEM_REF:
	    case ARRAY_REF:
	    case INDIRECT_REF:
	    case COMPONENT_REF:
	    case TARGET_MEM_REF:
	      snprintf (buf, sizeof (buf), "val_%u", ++val_cnt);
	      break;
	    case PLUS_EXPR:
	      snprintf (buf, sizeof (buf), "sum_%u", ++sum_cnt);
	      break;
	    case MINUS_EXPR:
	      snprintf (buf, sizeof (buf), "diff_%u", ++diff_cnt);
	      break;
	    case MULT_EXPR:
	      snprintf (buf, sizeof (buf), "prod_%u", ++prod_cnt);
	      break;
	    case CONVERT_EXPR:
	    case NOP_EXPR:
	    case FLOAT_EXPR:
	    case FIX_TRUNC_EXPR:
	      snprintf (buf, sizeof (buf), "cast_%u", ++cast_cnt);
	      break;
	    case ADDR_EXPR:
	      snprintf (buf, sizeof (buf), "addr_%u", ++addr_cnt);
	      break;
	    default:
	      snprintf (buf, sizeof (buf), "t_%u", ++t_cnt);
	      break;
	    }
	}
      else if (is_a<gphi *> (def))
	{
	  snprintf (buf, sizeof (buf), "phi_%u", ++phi_cnt);
	}
      else if (is_a<gcall *> (def))
	{
	  snprintf (buf, sizeof (buf), "call_%u", ++call_cnt);
	}
      else
	{
	  snprintf (buf, sizeof (buf), "t_%u", ++t_cnt);
	}

      ssa_friendly_names[i] = xstrdup (buf);
    }
}

/* 释放 SSA 名友好名称映射  */
static void
free_ssa_friendly_names (void)
{
  if (ssa_friendly_names)
    {
      for (unsigned i = 0; i < ssa_friendly_names_size; ++i)
	if (ssa_friendly_names[i])
	  free (ssa_friendly_names[i]);
      free (ssa_friendly_names);
      ssa_friendly_names = NULL;
      ssa_friendly_names_size = 0;
    }
}

/* ------------------------------------------------------------------ */
/* SSA 名单次使用内联                                                  */
/* ------------------------------------------------------------------ */

/* walk_tree 回调：统计 tree 表达式中所有 SSA_NAME 的使用次数  */
static tree
count_ssa_uses_cb (tree *tp, int *walk_subtrees, void *data)
{
  unsigned *counts = (unsigned *) data;
  if (*tp && TREE_CODE (*tp) == SSA_NAME)
    {
      unsigned ver = SSA_NAME_VERSION (*tp);
      if (ver < ssa_use_counts_size)
	counts[ver]++;
    }
  return NULL_TREE;
}

/* 统计当前函数所有 SSA 名的使用次数。
   需在 push_cfun 之后调用。
   遍历所有 BB 的普通语句操作数（递归遍历 tree 表达式）+ PHI 节点参数。  */
static void
build_ssa_use_counts (void)
{
  if (ssa_use_counts)
    {
      free (ssa_use_counts);
      ssa_use_counts = NULL;
      ssa_use_counts_size = 0;
    }

  if (num_ssa_names == 0)
    return;

  ssa_use_counts_size = num_ssa_names;
  ssa_use_counts = XCNEWVEC (unsigned, ssa_use_counts_size);

  basic_block bb;
  FOR_EACH_BB_FN (bb, cfun)
    {
      /* 普通语句的操作数：遍历 gimple_op（跳过 op[0]=lhs，统计 op[1..]）
         对每个 op 用 walk_tree 递归遍历，统计嵌套的 SSA_NAME 使用。
         对于 GIMPLE_COND，op[0] 是比较左操作数（是"使用"不是"定义"）  */
      gimple_stmt_iterator gsi;
      for (gsi = gsi_start_bb (bb); !gsi_end_p (gsi); gsi_next (&gsi))
	{
	  gimple *stmt = gsi_stmt (gsi);
	  enum gimple_code gc = gimple_code (stmt);
	  if (gc == GIMPLE_PHI)
	    continue;

	  /* GIMPLE_ASSIGN: op[0]=lhs(定义), op[1..]=rhs(使用)
	     其他语句: 所有 op 都是使用  */
	  unsigned start = (gc == GIMPLE_ASSIGN) ? 1 : 0;
	  unsigned n = gimple_num_ops (stmt);
	  for (unsigned j = start; j < n; ++j)
	    {
	      tree op = gimple_op (stmt, j);
	      if (op)
		walk_tree (&op, count_ssa_uses_cb, ssa_use_counts, NULL);
	    }
	}

      /* PHI 节点参数也算使用  */
      for (gphi_iterator gpi = gsi_start_phis (bb);
	   !gsi_end_p (gpi); gsi_next (&gpi))
	{
	  gphi *phi = gpi.phi ();
	  if (!phi) continue;
	  for (unsigned i = 0; i < gimple_phi_num_args (phi); ++i)
	    {
	      tree def = gimple_phi_arg_def (phi, i);
	      if (def && TREE_CODE (def) == SSA_NAME)
		{
		  unsigned ver = SSA_NAME_VERSION (def);
		  if (ver < ssa_use_counts_size)
		    ssa_use_counts[ver]++;
		}
	    }
	}
    }
}

/* 判断 SSA 名是否可内联到使用处。
   安全边界（逐步推进）：
   - 只内联 gassign 定义（不含 gcall/gphi/默认定义/虚拟操作数）
   - 使用次数必须 = 1
   - RHS 代码必须是纯算术/转换/指针运算/内存解引用（无副作用）
   - RHS 不含 volatile  */
static bool
ssa_is_inline_safe (tree ssa)
{
  if (!ssa) return false;
  if (SSA_NAME_IS_DEFAULT_DEF (ssa)) return false;
  if (virtual_operand_p (ssa)) return false;

  unsigned ver = SSA_NAME_VERSION (ssa);
  if (ver >= ssa_use_counts_size) return false;
  if (ssa_use_counts[ver] != 1) return false;

  gimple *def = SSA_NAME_DEF_STMT (ssa);
  if (!def || gimple_nop_p (def)) return false;

  gassign *assign = dyn_cast<gassign *> (def);
  if (!assign) return false;

  enum tree_code code = gimple_assign_rhs_code (assign);
  switch (code)
    {
    case PLUS_EXPR:
    case MINUS_EXPR:
    case MULT_EXPR:
    case CONVERT_EXPR:
    case NOP_EXPR:
    case FLOAT_EXPR:
    case FIX_TRUNC_EXPR:
    case POINTER_PLUS_EXPR:
    case MEM_REF:
    case LSHIFT_EXPR:
    case RSHIFT_EXPR:
    case BIT_AND_EXPR:
    case BIT_IOR_EXPR:
    case BIT_XOR_EXPR:
      break;
    default:
      return false;
    }

  /* 检查 RHS 是否含 volatile 或可能有副作用的操作数  */
  for (unsigned j = 1; j < gimple_num_ops (assign); ++j)
    {
      tree op = gimple_op (assign, j);
      if (!op) continue;
      if (TREE_THIS_VOLATILE (op)) return false;
      /* ADDR_EXPR of volatile 不内联  */
      if (TREE_CODE (op) == ADDR_EXPR
	  && TREE_THIS_VOLATILE (TREE_OPERAND (op, 0)))
	return false;
    }

  return true;
}

/* 构建可内联 SSA 名映射。
   对每个可内联的 SSA 名，记录其定义语句 gassign*。  */
static void
build_ssa_inline_stmts (void)
{
  if (ssa_inline_stmts)
    {
      free (ssa_inline_stmts);
      ssa_inline_stmts = NULL;
      ssa_inline_stmts_size = 0;
    }

  if (num_ssa_names == 0)
    return;

  ssa_inline_stmts_size = num_ssa_names;
  ssa_inline_stmts = XCNEWVEC (gassign *, ssa_inline_stmts_size);

  for (unsigned i = 1; i < num_ssa_names; ++i)
    {
      tree ssa = ssa_name (i);
      if (!ssa) continue;
      if (!ssa_is_inline_safe (ssa)) continue;

      gassign *def = as_a<gassign *> (SSA_NAME_DEF_STMT (ssa));
      ssa_inline_stmts[i] = def;
    }
}

static void
free_ssa_use_counts (void)
{
  if (ssa_use_counts)
    {
      free (ssa_use_counts);
      ssa_use_counts = NULL;
      ssa_use_counts_size = 0;
    }
}

static void
free_ssa_inline_stmts (void)
{
  if (ssa_inline_stmts)
    {
      free (ssa_inline_stmts);
      ssa_inline_stmts = NULL;
      ssa_inline_stmts_size = 0;
    }
}

/* ------------------------------------------------------------------ */
/* SSA 名声明合并到首次赋值（消除 "T x; ...; x = const;" 割裂）         */
/* ------------------------------------------------------------------ */

/* 判断 gassign 是否是"简单常量初始化"，可合并到变量声明。
   安全边界：
   - num_ops = 2（单 RHS）
   - RHS 是 CONSTANT（INTEGER_CST/REAL_CST/STRING_CST/...），
     或是 CONVERT_EXPR/NOP_EXPR/FLOAT_EXPR/FIX_TRUNC_EXPR 的 CONSTANT 包装。
   - LHS 是 SSA_NAME（非默认定义、非虚拟操作数）。  */
static bool
is_simple_const_init (gassign *stmt)
{
  if (!stmt) return false;
  if (gimple_num_ops (stmt) != 2) return false;

  tree lhs = gimple_assign_lhs (stmt);
  if (!lhs || TREE_CODE (lhs) != SSA_NAME) return false;
  if (SSA_NAME_IS_DEFAULT_DEF (lhs)) return false;
  if (virtual_operand_p (lhs)) return false;

  enum tree_code code = gimple_assign_rhs_code (stmt);
  tree rhs1 = gimple_assign_rhs1 (stmt);
  if (!rhs1) return false;

  switch (code)
    {
    case INTEGER_CST:
    case REAL_CST:
    case STRING_CST:
    case COMPLEX_CST:
    case VECTOR_CST:
      return true;
    /* 转换的常量：如 (size_t)(-4)、(float)0 等  */
    case CONVERT_EXPR:
    case NOP_EXPR:
    case FLOAT_EXPR:
    case FIX_TRUNC_EXPR:
      {
	enum tree_code rcode = TREE_CODE (rhs1);
	return (rcode == INTEGER_CST || rcode == REAL_CST
		|| rcode == STRING_CST || rcode == COMPLEX_CST
		|| rcode == VECTOR_CST);
      }
    default:
      return false;
    }
}

/* 构建 SSA 名声明合并映射。
   扫描所有 BB 的 PHI 节点，识别循环头 PHI 的 entry-path 常量 arg。
   loop-rotate 后，循环初始化（如 i_2 = 0）在循环头 PHI 中：
     i_2 = PHI <0(entry_bb), i_16(latch_bb)>
   合并常量 arg 到 SSA 声明，emit_phi_assignments_for_edge 跳过该 arg 输出。

   安全条件：
   - PHI 的某个 arg 是常量（INTEGER_CST/REAL_CST/...）
   - 该 arg 对应的前驱是 entry_bb（第一次进入循环的路径）
   - SSA 名非默认定义、非虚拟操作数

   同时设置 cpp_entry_bb 全局变量，供 emit_phi_assignments_for_edge 判断。  */
static void
build_ssa_decl_merged (bitmap merged)
{
  gcc_assert (merged != NULL);
  bitmap_clear (merged);

  if (!cfun || !cfun->cfg) return;

  /* entry BB = ENTRY 的 succ（通常唯一）  */
  basic_block entry_bb = NULL;
  edge e;
  edge_iterator ei;
  FOR_EACH_EDGE (e, ei, ENTRY_BLOCK_PTR_FOR_FN (cfun)->succs)
    {
      entry_bb = e->dest;
      break;
    }
  if (!entry_bb || entry_bb == EXIT_BLOCK_PTR_FOR_FN (cfun))
    return;

  cpp_entry_bb = entry_bb;

  /* 遍历所有 BB 的 PHI 节点  */
  basic_block b;
  FOR_EACH_BB_FN (b, cfun)
    {
      /* 只处理前驱数 >= 2 的 BB（循环头或 if merge）  */
      int np = b->preds ? b->preds->length () : 0;
      if (np < 2) continue;

      for (gphi_iterator gpi = gsi_start_phis (b);
	   !gsi_end_p (gpi); gsi_next (&gpi))
	{
	  gphi *phi = gpi.phi ();
	  if (!phi) continue;
	  tree lhs = gimple_phi_result (phi);
	  if (!lhs || TREE_CODE (lhs) != SSA_NAME) continue;
	  if (SSA_NAME_IS_DEFAULT_DEF (lhs)) continue;
	  if (virtual_operand_p (lhs)) continue;

	  /* 找常量 arg 且前驱是 entry_bb（第一次进入循环的路径）。
	     只处理第一个循环的入口 PHI，避免误合并后续循环。
	     后续循环的初始化（如 s_26 = 0）是 gassign，由 is_simple_const_init 处理。  */
	  for (unsigned i = 0; i < gimple_phi_num_args (phi); ++i)
	    {
	      tree arg = gimple_phi_arg_def (phi, i);
	      if (!arg) continue;
	      enum tree_code ac = TREE_CODE (arg);
	      if (ac != INTEGER_CST && ac != REAL_CST
		  && ac != STRING_CST && ac != COMPLEX_CST
		  && ac != VECTOR_CST)
		continue;
	      edge pe = gimple_phi_arg_edge (phi, i);
	      if (pe->src != entry_bb) continue;

	      unsigned ver = SSA_NAME_VERSION (lhs);
	      bitmap_set_bit (merged, ver);
	      break;
	    }
	}
    }
}

/* ------------------------------------------------------------------ */
/* SSA 拷贝/PHI 规范名化简（消除简单等号）                              */
/* ------------------------------------------------------------------ */

/* SSA 名规范名映射（按 SSA_NAME_VERSION 索引）。
   非 NULL 表示该 SSA 名是纯拷贝（s_x = s_y 或单一前驱/全同 arg 的 PHI），
   其所有引用应替换为映射指向的 SSA 名（canonical）。
   链式跟随：s_x → s_y → s_z，ssa_canonical(s_x) = s_z。

   作用：
   - 消除满 CPP 的简单等号赋值（s_29 = s_26; 等后续 PHI 拷贝）
   - 修复循环 header 跳过时退出边 PHI 赋值丢失的 bug（无需输出即可）  */
static tree *ssa_canonical_map = NULL;
static unsigned ssa_canonical_map_size = 0;

/* 构建 SSA 名规范名映射。
   需在 build_ssa_inline_stmts 之后调用（依赖 ssa_inline_stmts 判断源是否可内联）。
   安全边界：
   - gassign: s_x = s_y（RHS 是单个 SSA_NAME，op 数 = 2）
   - gphi: 单一前驱（nargs=1），或所有 arg 是同一个 SSA_NAME
   - 源 SSA 名不能是可内联的（否则 s_x 的多处引用会重复展开 s_src 的 RHS）  */
static void
build_ssa_canonical_map (void)
{
  if (ssa_canonical_map)
    {
      free (ssa_canonical_map);
      ssa_canonical_map = NULL;
      ssa_canonical_map_size = 0;
    }

  if (num_ssa_names == 0)
    return;

  ssa_canonical_map_size = num_ssa_names;
  ssa_canonical_map = XCNEWVEC (tree, ssa_canonical_map_size);

  for (unsigned i = 1; i < num_ssa_names; ++i)
    {
      tree ssa = ssa_name (i);
      if (!ssa) continue;
      if (SSA_NAME_IS_DEFAULT_DEF (ssa)) continue;
      if (virtual_operand_p (ssa)) continue;

      gimple *def = SSA_NAME_DEF_STMT (ssa);
      if (!def || gimple_nop_p (def)) continue;

      tree src = NULL_TREE;

      /* Case 1: gassign s_x = s_y（RHS 是单个 SSA_NAME）  */
      if (gassign *assign = dyn_cast<gassign *> (def))
	{
	  if (gimple_assign_rhs_code (assign) == SSA_NAME
	      && gimple_num_ops (assign) == 2)
	    src = gimple_assign_rhs1 (assign);
	}
      /* Case 2: gphi  */
      else if (is_a<gphi *> (def))
	{
	  gphi *phi = as_a<gphi *> (def);
	  unsigned nargs = gimple_phi_num_args (phi);
	  if (nargs == 1)
	    {
	      /* 单一前驱：纯拷贝  */
	      tree arg = gimple_phi_arg_def (phi, 0);
	      if (arg && TREE_CODE (arg) == SSA_NAME)
		src = arg;
	    }
	  else if (nargs >= 2)
	    {
	      /* 所有 arg 是同一个 SSA_NAME：等效纯拷贝  */
	      tree first = gimple_phi_arg_def (phi, 0);
	      if (first && TREE_CODE (first) == SSA_NAME)
		{
		  bool all_same = true;
		  for (unsigned j = 1; j < nargs; ++j)
		    {
		      tree arg = gimple_phi_arg_def (phi, j);
		      if (!arg || TREE_CODE (arg) != SSA_NAME || arg != first)
			{
			  all_same = false;
			  break;
			}
		    }
		  if (all_same)
		    src = first;
		}
	    }
	}

      if (!src || TREE_CODE (src) != SSA_NAME)
	continue;

      /* 源不能是可内联的（避免 s_x 的多处引用重复展开 s_src 的 RHS）  */
      unsigned src_ver = SSA_NAME_VERSION (src);
      if (ssa_inline_stmts && src_ver < ssa_inline_stmts_size
	  && ssa_inline_stmts[src_ver])
	continue;

      ssa_canonical_map[i] = src;
    }
}

/* 返回 ssa 的规范名（跟随拷贝链到终点）。
   带 cycle 防护（valid SSA 不会有环，但防御性编程）。  */
static tree
ssa_canonical (tree ssa)
{
  if (!ssa || TREE_CODE (ssa) != SSA_NAME)
    return ssa;

  unsigned ver = SSA_NAME_VERSION (ssa);
  if (ver >= ssa_canonical_map_size)
    return ssa;

  /* 跟随链，最多 ssa_canonical_map_size+1 步  */
  tree cur = ssa;
  for (unsigned steps = 0; steps <= ssa_canonical_map_size; ++steps)
    {
      unsigned cur_ver = SSA_NAME_VERSION (cur);
      if (cur_ver >= ssa_canonical_map_size)
	break;
      tree next = ssa_canonical_map[cur_ver];
      if (!next || next == cur)
	break;
      cur = next;
    }
  return cur;
}

static void
free_ssa_canonical_map (void)
{
  if (ssa_canonical_map)
    {
      free (ssa_canonical_map);
      ssa_canonical_map = NULL;
      ssa_canonical_map_size = 0;
    }
}

/* ------------------------------------------------------------------ */
/* 循环识别（while/for 模式结构化）                                    */
/* ------------------------------------------------------------------ */

/* 前向声明：这些函数在后面定义，但循环识别代码需要使用  */
static bool is_terminator_p (gimple *stmt);
static void emit_binary_operand (FILE *out, tree node);

/* 循环信息结构。
   识别 GIMPLE 阶段典型的 while 循环模式：
     init_BB:  i = 0; goto header;
     body_BB:  body...; i = i + 1; (fall-through 到 header = back-edge)
     header:   if (cond) goto body_BB;
   输出为：
     i = 0;
     while (cond) {
       body...;
       i = i + 1;
     }
   header BB 被跳过（cond 已作为 while 条件）。
   body_start BB 不输出标签（while 块入口）。
   latch BB 的 back-edge（fall-through 或 goto 到 header）替换为 '}'。
   非 latch BB 的 succ == header 时跳过 goto（init BB 的 goto header）。  */
struct cpp_loop_info
{
  basic_block header;      /* 循环 header（含 cond 终结语句）  */
  basic_block body_start;  /* 循环体开始 BB（cond true/false edge 指向）  */
  basic_block latch;       /* 循环 latch（back-edge 源）  */
  gcond *cond_stmt;        /* header 的 cond 语句  */
  bool cond_inverted;      /* true 表示 false edge 指向 body，需取反条件  */
};

static vec<cpp_loop_info> cpp_loops;

/* 按 header 查找循环  */
static cpp_loop_info *
find_loop_by_header (basic_block bb)
{
  for (unsigned i = 0; i < cpp_loops.length (); ++i)
    if (cpp_loops[i].header == bb)
      return &cpp_loops[i];
  return NULL;
}

/* 按 body_start 查找循环  */
static cpp_loop_info *
find_loop_by_body_start (basic_block bb)
{
  for (unsigned i = 0; i < cpp_loops.length (); ++i)
    if (cpp_loops[i].body_start == bb)
      return &cpp_loops[i];
  return NULL;
}

/* 按 latch 查找循环  */
static cpp_loop_info *
find_loop_by_latch (basic_block bb)
{
  for (unsigned i = 0; i < cpp_loops.length (); ++i)
    if (cpp_loops[i].latch == bb)
      return &cpp_loops[i];
  return NULL;
}

/* 判断 BB 是否是循环 header  */
static inline bool
is_loop_header (basic_block bb)
{
  return find_loop_by_header (bb) != NULL;
}

/* 判断 BB 是否是循环 body_start  */
static inline bool
is_loop_body_start (basic_block bb)
{
  return find_loop_by_body_start (bb) != NULL;
}

/* 判断 BB 是否是循环 latch  */
static inline bool
is_loop_latch (basic_block bb)
{
  return find_loop_by_latch (bb) != NULL;
}

/* 识别当前函数的所有 while 循环。
   需在 push_cfun 之后调用。
   使用 dominator 信息找 back-edge，判断 header 是否是简单 cond BB。  */
static void
build_loops (void)
{
  cpp_loops.truncate (0);

  calculate_dominance_info (CDI_DOMINATORS);

  basic_block bb;
  FOR_EACH_BB_FN (bb, cfun)
    {
      edge e;
      edge_iterator ei;
      FOR_EACH_EDGE (e, ei, bb->succs)
	{
	  if (e->dest == EXIT_BLOCK_PTR_FOR_FN (cfun))
	    continue;
	  /* back-edge: dest 支配 src  */
	  if (!dominated_by_p (CDI_DOMINATORS, e->src, e->dest))
	    continue;

	  basic_block header = e->dest;
	  basic_block latch = e->src;

	  /* 检查 header 是否是简单 cond BB：
	     只允许 PHI + 单个 cond 终结语句，无其他非终结语句。  */
	  gcond *cond_stmt = NULL;
	  bool has_non_phi_non_cond = false;
	  gimple_stmt_iterator gsi;
	  for (gsi = gsi_start_bb (header); !gsi_end_p (gsi); gsi_next (&gsi))
	    {
	      gimple *s = gsi_stmt (gsi);
	      enum gimple_code gc = gimple_code (s);
	      if (gc == GIMPLE_PHI || gc == GIMPLE_DEBUG)
		continue;
	      if (is_terminator_p (s))
		{
		  if (gc == GIMPLE_COND && !cond_stmt)
		    cond_stmt = as_a <gcond *> (s);
		  else
		    {
		      has_non_phi_non_cond = true;
		      break;
		    }
		}
	      else
		{
		  has_non_phi_non_cond = true;
		  break;
		}
	    }

	  if (has_non_phi_non_cond || !cond_stmt)
	    continue;

	  /* 确定 body_start：cond 的 true/false edge 中指向循环内的那个  */
	  edge true_edge, false_edge;
	  extract_true_false_edges_from_block (header, &true_edge, &false_edge);

	  basic_block body_start = NULL;
	  bool cond_inverted = false;

	  if (true_edge && true_edge->dest != EXIT_BLOCK_PTR_FOR_FN (cfun)
	      && true_edge->dest != header
	      && dominated_by_p (CDI_DOMINATORS, true_edge->dest, header))
	    {
	      body_start = true_edge->dest;
	      cond_inverted = false;
	    }
	  else if (false_edge && false_edge->dest != EXIT_BLOCK_PTR_FOR_FN (cfun)
		   && false_edge->dest != header
		   && dominated_by_p (CDI_DOMINATORS, false_edge->dest, header))
	    {
	      body_start = false_edge->dest;
	      cond_inverted = true;
	    }

	  if (!body_start)
	    continue;

	  /* 避免重复：同一 header 已有记录则跳过  */
	  if (find_loop_by_header (header))
	    continue;

	  cpp_loop_info info;
	  info.header = header;
	  info.body_start = body_start;
	  info.latch = latch;
	  info.cond_stmt = cond_stmt;
	  info.cond_inverted = cond_inverted;
	  cpp_loops.safe_push (info);
	}
    }

  free_dominance_info (CDI_DOMINATORS);
}

static void
free_loops (void)
{
  cpp_loops.truncate (0);
  cpp_loops.release ();
}

/* ------------------------------------------------------------------ */
/* RPO（逆后序）遍历：自定义 DFS                                        */
/* ------------------------------------------------------------------ */

/* 自定义 DFS 递归访问。
   对循环 header 先访问退出边再访问 body 边，
   保证 body_start 在 RPO 中紧随 header 之后，嵌套循环结构正确。  */
static void
cpp_dfs_visit (auto_bitmap *visited, basic_block bb, vec<int> *post_order)
{
  if (!bb || bb == EXIT_BLOCK_PTR_FOR_FN (cfun))
    return;
  if (bitmap_bit_p (*visited, bb->index))
    return;
  bitmap_set_bit (*visited, bb->index);

  int n_succ = bb->succs ? bb->succs->length () : 0;

  /* 检查是否是循环 header  */
  cpp_loop_info *loop = find_loop_by_header (bb);

  if (loop && n_succ == 2)
    {
      /* 循环 header：先访问退出边，再访问 body 边。
         body 边最后访问 → body 子树在 post_order 中最后 →
         在 RPO（post_order 逆序）中最早（紧随 header）。  */
      edge e0 = (*bb->succs)[0];
      edge e1 = (*bb->succs)[1];
      edge exit_edge = NULL, body_edge = NULL;

      if (e0->dest == loop->body_start)
	{ body_edge = e0; exit_edge = e1; }
      else if (e1->dest == loop->body_start)
	{ body_edge = e1; exit_edge = e0; }

      if (body_edge && exit_edge)
	{
	  /* 先访问退出边  */
	  if (exit_edge->dest != EXIT_BLOCK_PTR_FOR_FN (cfun))
	    cpp_dfs_visit (visited, exit_edge->dest, post_order);
	  /* 再访问 body 边（最后访问 → RPO 中最早）  */
	  if (body_edge->dest != EXIT_BLOCK_PTR_FOR_FN (cfun))
	    cpp_dfs_visit (visited, body_edge->dest, post_order);
	}
      else
	{
	  /* body_start 不是直接后继，退化到标准顺序  */
	  for (int i = 0; i < n_succ; ++i)
	    {
	      edge e = (*bb->succs)[i];
	      if (e->dest != EXIT_BLOCK_PTR_FOR_FN (cfun))
		cpp_dfs_visit (visited, e->dest, post_order);
	    }
	}
    }
  else
    {
      /* 非 header：按标准顺序访问所有后继  */
      for (int i = 0; i < n_succ; ++i)
	{
	  edge e = (*bb->succs)[i];
	  if (e->dest != EXIT_BLOCK_PTR_FOR_FN (cfun))
	    cpp_dfs_visit (visited, e->dest, post_order);
	}
    }

  post_order->safe_push (bb->index);
}

/* 构建当前函数的 RPO 顺序。需在 push_cfun 和 build_loops 之后调用。  */
static void
build_rpo_order (void)
{
  if (cpp_rpo_order)
    { free (cpp_rpo_order); cpp_rpo_order = NULL; }
  if (cpp_rpo_pos)
    { free (cpp_rpo_pos); cpp_rpo_pos = NULL; cpp_rpo_pos_size = 0; }
  cpp_rpo_count = 0;

  unsigned n = n_basic_blocks_for_fn (cfun);
  if (n == 0) return;

  /* 自定义 DFS 计算 post-order  */
  auto_bitmap visited;
  vec<int> post_order = vNULL;

  /* 从 entry BB 开始 DFS  */
  basic_block start = cpp_entry_bb;
  if (!start)
    {
      edge e;
      edge_iterator ei;
      FOR_EACH_EDGE (e, ei, ENTRY_BLOCK_PTR_FOR_FN (cfun)->succs)
	{ start = e->dest; break; }
    }
  if (start)
    cpp_dfs_visit (&visited, start, &post_order);

  /* RPO = post-order 的逆序  */
  cpp_rpo_count = post_order.length ();
  if (cpp_rpo_count <= 0)
    { post_order.release (); return; }

  cpp_rpo_order = XNEWVEC (int, cpp_rpo_count);
  for (int i = 0; i < cpp_rpo_count; ++i)
    cpp_rpo_order[i] = post_order[cpp_rpo_count - 1 - i];

  post_order.release ();

  cpp_rpo_pos_size = last_basic_block_for_fn (cfun) + 1;
  cpp_rpo_pos = XNEWVEC (int, cpp_rpo_pos_size);
  for (unsigned i = 0; i < cpp_rpo_pos_size; ++i)
    cpp_rpo_pos[i] = -1;
  for (int i = 0; i < cpp_rpo_count; ++i)
    cpp_rpo_pos[cpp_rpo_order[i]] = i;
}

/* ------------------------------------------------------------------ */
/* if/else 钻石模式识别（消除 goto 的 if/else 模式）                    */
/* ------------------------------------------------------------------ */

/* 可结构化的 if/else 信息：
     cond_bb → true_bb  → merge_bb
     cond_bb → false_bb → merge_bb
   true_bb/false_bb 可以是简单 BB 或嵌套的结构化 cond BB（if-else-if 链）。
   输出为：
     if (cond) { <true body> } else { <false body> }  */
struct cpp_if_info
{
  basic_block cond_bb;   /* 条件 BB（含 GIMPLE_COND）  */
  basic_block merge_bb;  /* 两个分支的汇合 BB  */
};

static vec<cpp_if_info> cpp_ifs;
/* consumed_bbs 和 if_merge_targets 由 emit_function 的局部 auto_bitmap 持有，
   通过参数传递给 build_ifs / emit_if_structure。
   （文件作用域 bitmap 跨函数持久化会引用已释放的 obstack 内存）  */

static cpp_if_info *
find_if_by_cond (basic_block bb)
{
  for (unsigned i = 0; i < cpp_ifs.length (); ++i)
    if (cpp_ifs[i].cond_bb == bb)
      return &cpp_ifs[i];
  return NULL;
}

/* 判断 BB 是否是 cond BB（含 GIMPLE_COND 终结语句，无其他终结语句）  */
static bool
is_cond_bb (basic_block bb)
{
  if (!bb) return false;
  gimple_stmt_iterator gsi;
  for (gsi = gsi_start_bb (bb); !gsi_end_p (gsi); gsi_next (&gsi))
    {
      gimple *s = gsi_stmt (gsi);
      if (gimple_code (s) == GIMPLE_DEBUG) continue;
      if (gimple_code (s) == GIMPLE_PHI) continue;
      if (is_terminator_p (s))
	return gimple_code (s) == GIMPLE_COND;
    }
  return false;
}

/* 判断 BB 是否是简单 if 分支体：
   - 1 前驱，1 后继
   - 后继非 EXIT，非循环 header
   - 非循环相关（非 header/body_start/latch）
   - 终结语句不是 GIMPLE_COND（即不是嵌套 cond）  */
static bool
is_simple_if_branch (basic_block bb)
{
  if (!bb || bb == EXIT_BLOCK_PTR_FOR_FN (cfun))
    return false;
  int n_pred = bb->preds ? bb->preds->length () : 0;
  if (n_pred != 1) return false;
  int n_succ = bb->succs ? bb->succs->length () : 0;
  if (n_succ != 1) return false;
  basic_block succ = (*bb->succs)[0]->dest;
  if (succ == EXIT_BLOCK_PTR_FOR_FN (cfun)) return false;
  if (is_loop_header (bb) || is_loop_body_start (bb) || is_loop_latch (bb))
    return false;
  if (is_loop_header (succ)) return false;
  /* 不能含 GIMPLE_COND（嵌套 cond 由 get_branch_exit 单独处理）  */
  gimple_stmt_iterator gsi;
  for (gsi = gsi_start_bb (bb); !gsi_end_p (gsi); gsi_next (&gsi))
    {
      gimple *s = gsi_stmt (gsi);
      if (gimple_code (s) == GIMPLE_DEBUG) continue;
      if (gimple_code (s) == GIMPLE_PHI) continue;
      if (is_terminator_p (s) && gimple_code (s) == GIMPLE_COND)
	return false;
    }
  return true;
}

/* 获取分支体的出口 BB：
   - 简单分支 → 其唯一后继
   - 结构化 cond BB → 其 merge_bb
   - 其他 → NULL（不可结构化）  */
static basic_block
get_branch_exit (basic_block bb)
{
  if (!bb) return NULL;
  if (is_simple_if_branch (bb))
    return (*bb->succs)[0]->dest;
  if (find_if_by_cond (bb))
    return find_if_by_cond (bb)->merge_bb;
  return NULL;
}

/* 识别所有可结构化的 cond BB（if/else 钻石模式，含 if-else-if 链）。
   需在 build_loops 之后调用（依赖循环识别结果）。
   不动点迭代：内层 cond 先识别，外层 cond 才能利用其 merge。
   consumed_bbs 和 if_merge_targets 由调用方的 auto_bitmap 持有，
   本函数只清空使用。  */
static void
build_ifs (bitmap consumed_bbs, bitmap if_merge_targets)
{
  cpp_ifs.truncate (0);
  bitmap_clear (consumed_bbs);
  bitmap_clear (if_merge_targets);

  bool changed = true;
  while (changed)
    {
      changed = false;
      basic_block bb;
      FOR_EACH_BB_FN (bb, cfun)
	{
	  if (find_if_by_cond (bb)) continue;
      if (!is_cond_bb (bb)) continue;
      if (is_loop_header (bb)) continue;
      if (is_loop_latch (bb)) continue;
      /* body_start 可以同时是 cond_bb（while 体内首条语句是 if 的情况）。
	 emit_function 会先输出 while(...) { 再输出 if/else 结构。  */

	  edge true_edge, false_edge;
	  extract_true_false_edges_from_block (bb, &true_edge, &false_edge);
	  basic_block true_bb = true_edge ? true_edge->dest : NULL;
	  basic_block false_bb = false_edge ? false_edge->dest : NULL;

	  if (!true_bb || !false_bb) continue;
	  if (true_bb == false_bb) continue;
	  if (true_bb == EXIT_BLOCK_PTR_FOR_FN (cfun)
	      || false_bb == EXIT_BLOCK_PTR_FOR_FN (cfun))
	    continue;
	  if (is_loop_header (true_bb) || is_loop_header (false_bb))
	    continue;
	  if (is_loop_body_start (true_bb) || is_loop_body_start (false_bb))
	    continue;
	  if (is_loop_latch (true_bb) || is_loop_latch (false_bb))
	    continue;

	  /* 前驱唯一性：true_bb/false_bb 的前驱必须是 cond_bb  */
	  int true_pred = true_bb->preds ? true_bb->preds->length () : 0;
	  int false_pred = false_bb->preds ? false_bb->preds->length () : 0;
	  if (true_pred != 1 || false_pred != 1) continue;

	  basic_block true_exit = get_branch_exit (true_bb);
	  basic_block false_exit = get_branch_exit (false_bb);

	  if (!true_exit || !false_exit) continue;
	  if (true_exit != false_exit) continue;
	  if (true_exit == bb) continue;

	  cpp_if_info info;
	  info.cond_bb = bb;
	  info.merge_bb = true_exit;
	  cpp_ifs.safe_push (info);
	  changed = true;
	}
    }
}

/* 预标记被 if/else 结构消费的 BB 到 consumed_bbs。
   用于 goto_targets 计算时排除被消费 BB 的边（避免多余的 merge_bb 标签）。
   注意：只标记分支 BB（true_bb/false_bb），不标记 cond_bb。
   - 顶层 cond_bb 不被预标记：emit_function 主循环需要看到它才能输出 while/if 结构。
   - 嵌套 cond_bb（外层分支 = 内层 cond_bb）：也不预标记，由 emit_if_structure
     递归调用时通过 bitmap_set_bit 标记（emit_if_structure 内部会标记 cond_bb）。
   - 简单分支 BB：预标记，主循环跳过它们。  */
static void
mark_consumed_bbs_for_ifs (bitmap consumed_bbs)
{
  for (unsigned i = 0; i < cpp_ifs.length (); ++i)
    {
      cpp_if_info *info = &cpp_ifs[i];
      edge true_edge, false_edge;
      extract_true_false_edges_from_block (info->cond_bb, &true_edge, &false_edge);
      basic_block true_bb = true_edge ? true_edge->dest : NULL;
      basic_block false_bb = false_edge ? false_edge->dest : NULL;
      /* 只标记非 cond_bb 的分支（cond_bb 由 emit_if_structure 处理）  */
      if (true_bb && !find_if_by_cond (true_bb))
	bitmap_set_bit (consumed_bbs, true_bb->index);
      if (false_bb && !find_if_by_cond (false_bb))
	bitmap_set_bit (consumed_bbs, false_bb->index);
    }
}

static void
free_ifs (void)
{
  cpp_ifs.truncate (0);
  cpp_ifs.release ();
  /* consumed_bbs 和 if_merge_targets 由 emit_function 的 auto_bitmap 自动释放  */
}

/* 偏执括号上下文：emit_binary_operand 调用 emit_tree 时使用。
   g_parent_op_prio/g_parent_op_code/g_parent_is_rhs 描述父运算符上下文，
   g_skip_outer_parens > 0 时通知 emit_tree(binary) 不加自己的外层括号。
   定义提前到 emit_loop_while_cond 之前，因为 emit_loop_while_cond 和
   emit_inline_expr 都需要引用这些变量。  */
static int g_parent_op_prio = 0;
static enum tree_code g_parent_op_code = ERROR_MARK;
static bool g_parent_is_rhs = false;
static int g_skip_outer_parens = 0;

/* 前向声明：op_priority 和 is_commutative_code 在后面定义，
   但 emit_loop_while_cond 和 emit_inline_expr 需要引用。  */
static int op_priority (enum tree_code code);
static bool is_commutative_code (enum tree_code code);

/* 输出 while 循环头部条件表达式。
   根据 cond_inverted 决定是否取反条件。  */
static void
emit_loop_while_cond (FILE *out, cpp_loop_info *loop)
{
  gcond *stmt = loop->cond_stmt;
  tree lhs = gimple_cond_lhs (stmt);
  tree rhs = gimple_cond_rhs (stmt);
  enum tree_code code = gimple_cond_code (stmt);

  if (loop->cond_inverted)
    {
      enum tree_code neg_code = invert_tree_comparison (code, false);
      if (neg_code != ERROR_MARK)
	code = neg_code;
    }

  const char *op = op_symbol_code (code);
  /* 偏执括号：while 条件中的 lhs/rhs 父上下文设置  */
  auto emit_while_op = [&] (tree node, bool is_rhs, enum tree_code pcode) {
    int saved_prio = g_parent_op_prio;
    enum tree_code saved_code = g_parent_op_code;
    bool saved_is_rhs = g_parent_is_rhs;
    g_parent_op_prio = op_priority (pcode);
    g_parent_op_code = pcode;
    g_parent_is_rhs = is_rhs;
    emit_binary_operand (out, node);
    g_parent_op_prio = saved_prio;
    g_parent_op_code = saved_code;
    g_parent_is_rhs = saved_is_rhs;
  };
  if (!op || strcmp (op, "<<< ??? >>>") == 0)
    {
      /* 兜底：用 !(cond) 形式  */
      fprintf (out, "!(");
      emit_while_op (lhs, false, gimple_cond_code (stmt));
      fprintf (out, " %s ", op_symbol_code (gimple_cond_code (stmt)));
      emit_while_op (rhs, true, gimple_cond_code (stmt));
      fprintf (out, ")");
    }
  else
    {
      emit_while_op (lhs, false, code);
      fprintf (out, " %s ", op);
      emit_while_op (rhs, true, code);
    }
}

/* 输出可内联 SSA 名的定义表达式（RHS）。
   加外层括号保证优先级安全。
   递归：表达式内的 SSA 名引用会再次触发内联。  */
static void emit_unary_rhs (FILE *out, gassign *stmt);
static void emit_binary_rhs (FILE *out, gassign *stmt);
static void emit_ternary_rhs (FILE *out, gassign *stmt);

static void
emit_inline_expr (FILE *out, gassign *stmt)
{
  enum gimple_rhs_class cls = gimple_assign_rhs_class (stmt);
  /* 偏执括号：对二元运算根据优先级和父上下文决定是否加外层括号。
     单目/单 RHS 通常不需要（如 (T)x、&x、*x 本身优先级高）。
     cpp_inline_no_paren=true 时顶层不加括号（赋值RHS/return场景），
     立即重置为 false 保证嵌套内联正常加括号。
     g_parent_op_prio 由父 emit_binary_operand/emit_gimple_cond 设置，
     表示内联表达式所处的父运算符上下文。  */
  bool saved_no_paren = cpp_inline_no_paren;
  cpp_inline_no_paren = false;
  bool need_paren = false;
  if ((cls == GIMPLE_BINARY_RHS || cls == GIMPLE_TERNARY_RHS)
      && !saved_no_paren)
    {
      enum tree_code rhs_code = gimple_assign_rhs_code (stmt);
      int child_prio = op_priority (rhs_code);
      int parent_prio = g_parent_op_prio;
      if (child_prio > parent_prio)
	need_paren = false;
      else if (child_prio < parent_prio)
	need_paren = true;
      else
	{
	  if (!g_parent_is_rhs)
	    need_paren = false;
	  else if (is_commutative_code (g_parent_op_code))
	    need_paren = false;
	  else
	    need_paren = true;
	}
    }
  if (need_paren) fprintf (out, "(");
  switch (cls)
    {
    case GIMPLE_SINGLE_RHS:
      emit_tree (out, gimple_assign_rhs1 (stmt));
      break;
    case GIMPLE_UNARY_RHS:
      emit_unary_rhs (out, stmt);
      break;
    case GIMPLE_BINARY_RHS:
      emit_binary_rhs (out, stmt);
      break;
    case GIMPLE_TERNARY_RHS:
      emit_ternary_rhs (out, stmt);
      break;
    default:
      fprintf (out, "/* unknown inline */ 0");
      break;
    }
  if (need_paren) fprintf (out, ")");
  cpp_inline_no_paren = saved_no_paren;
}

/* 判断 SSA 名是否被内联（用于跳过定义语句和预声明）  */
static inline bool
ssa_is_inlined (tree ssa)
{
  if (!ssa || TREE_CODE (ssa) != SSA_NAME) return false;
  unsigned ver = SSA_NAME_VERSION (ssa);
  return (ssa_inline_stmts && ver < ssa_inline_stmts_size
	  && ssa_inline_stmts[ver] != NULL);
}

static void emit_gimple_stmt (FILE *out, gimple *stmt);
static void emit_gimple_assign (FILE *out, gassign *stmt);
static void emit_gimple_call (FILE *out, gcall *stmt);
static void emit_gimple_cond (FILE *out, gcond *stmt, basic_block bb);
static void emit_gimple_return (FILE *out, greturn *stmt);
static void emit_gimple_goto (FILE *out, ggoto *stmt);
static void emit_gimple_label (FILE *out, glabel *stmt);
static void emit_gimple_switch (FILE *out, gswitch *stmt, basic_block bb);
static void emit_gimple_bind (FILE *out, gbind *stmt);
static void emit_gimple_asm (FILE *out, gasm *stmt);

static void emit_unary_rhs (FILE *out, gassign *stmt);
static void emit_binary_rhs (FILE *out, gassign *stmt);
static void emit_ternary_rhs (FILE *out, gassign *stmt);

static void emit_function (FILE *out, tree fndecl);
static void emit_function_forward_decl (FILE *out, tree fndecl);
static void emit_global_variable (FILE *out, varpool_node *vnode);

/* PHI 策略 A：输出从 pred 到 succ 这条边上应执行的 phi 赋值  */
static void emit_phi_assignments_for_edge (FILE *out, basic_block pred,
					   basic_block succ);

/* 输出 BB 的所有非终结语句（不含 PHI 与 terminator）。
   返回 terminator 语句（若存在），否则 NULL。  */
static gimple *emit_bb_non_terminator_stmts (FILE *out, basic_block bb);

/* 判断 stmt 是否是 BB 的终结语句（goto/cond/return/switch/resx/asm）  */
static bool is_terminator_p (gimple *stmt);

/* 输出 BB 终结语句（含前驱 PHI 赋值）  */
static void emit_bb_terminator (FILE *out, basic_block bb);

/* ------------------------------------------------------------------ */
/* 类型输出                                                            */
/* ------------------------------------------------------------------ */

/* 输出类型名（不含 struct/union/enum 前缀）。
   统一用 TYPE_MAIN_VARIANT 的名字 + TYPE_UID 后缀，
   确保不同模板实例化（如 vector<double> 和 vector<uint16_t>）有唯一名字，
   同时保证 typedef variant 与 main variant 引用一致。
   返回 true 表示成功输出名字，false 表示匿名类型。  */
static bool
emit_type_name (FILE *out, tree type)
{
  tree mv = TYPE_MAIN_VARIANT (type);
  tree name_decl = TYPE_NAME (mv);
  if (!name_decl) return false;
  tree name_id = NULL_TREE;
  if (TREE_CODE (name_decl) == TYPE_DECL)
    name_id = DECL_NAME (name_decl);
  else if (TREE_CODE (name_decl) == IDENTIFIER_NODE)
    name_id = name_decl;
  if (!name_id || TREE_CODE (name_id) != IDENTIFIER_NODE
      || !IDENTIFIER_POINTER (name_id))
    return false;
  const char *n = IDENTIFIER_POINTER (name_id);
  /* 标准 C 库类型（glibc 内部 struct + typedef）：
     这些类型在 <cstdio>/<stdio.h> 等系统头中已定义，
     不加 UID 后缀以保持与系统头兼容（避免 FILE* ↔ _IO_FILE_N* 转换错误）。
     FILE 是 typedef struct _IO_FILE FILE; — 输出 FILE（不带 struct）。
     _IO_FILE/_IO_marker/_IO_codecvt/_IO_wide_data 是 glibc 内部 struct，
     输出原名（不带 UID）。  */
  if (strcmp (n, "FILE") == 0
      || strcmp (n, "_IO_FILE") == 0
      || strcmp (n, "_IO_marker") == 0
      || strcmp (n, "_IO_codecvt") == 0
      || strcmp (n, "_IO_wide_data") == 0
      || strcmp (n, "stat") == 0
      || strcmp (n, "stat64") == 0
      || strcmp (n, "timespec") == 0
      || strcmp (n, "timeval") == 0
      || strcmp (n, "tm") == 0
      || strcmp (n, "div_t") == 0
      || strcmp (n, "ldiv_t") == 0
      || strcmp (n, "lldiv_t") == 0)
    {
      emit_ident_str (out, n);
      return true;
    }
  emit_ident_str (out, n);
  fprintf (out, "_%d", TYPE_UID (mv));
  return true;
}

/* 输出类型 type 到 out。  */
static void
emit_type (FILE *out, tree type)
{
  if (type == NULL_TREE || type == error_mark_node)
    {
      fprintf (out, "void");
      return;
    }

  switch (TREE_CODE (type))
    {
    case VOID_TYPE:
      fprintf (out, "void");
      break;

    case BOOLEAN_TYPE:
      fprintf (out, "bool");
      break;

    case INTEGER_TYPE:
      {
	/* 用 main variant 避免 typedef variant（如 size_type、uint16_t）
	   输出 typedef 名而非基本类型名，导致下游编译器找不到声明  */
	tree mv = TYPE_MAIN_VARIANT (type);
	tree name = TYPE_NAME (mv);
	const char *s = NULL;
	if (name && TREE_CODE (name) == IDENTIFIER_NODE
	    && IDENTIFIER_POINTER (name))
	  s = IDENTIFIER_POINTER (name);
	else if (name && TREE_CODE (name) == TYPE_DECL && DECL_NAME (name))
	  s = IDENTIFIER_POINTER (DECL_NAME (name));

	if (s)
	  {
	    if (strcmp (s, "_Bool") == 0)
	      fprintf (out, "bool");
	    else if (strcmp (s, "__int128") == 0)
	      fprintf (out, "__int128");
	    else if (strcmp (s, "unsigned __int128") == 0)
	      fprintf (out, "unsigned __int128");
	    else if (strcmp (s, "sizetype") == 0
		     || strcmp (s, "bitsizetype") == 0
		     || strcmp (s, "ssizetype") == 0
		     || strcmp (s, "sbitsizetype") == 0)
	      /* GCC 内部 sizetype 实为 size_t（无符号，指针宽度）  */
	      fprintf (out, "size_t");
	    else if (strncmp (s, "int", 3) == 0
		     && strlen (s) > 5
		     && strcmp (s + strlen (s) - 3, "_t") == 0)
	      {
		/* intN_t 其中 N 为非标准宽度（24/40/48/56 等），
		   GCC 为非标准位域宽度合成的 INTEGER_TYPE，
		   C++ 中没有对应 typedef，按精度选最接近的标准宽度
		   （位域宽度由 :N 单独指定，类型只需能容纳）。
		   排除标准 int8_t/int16_t/int32_t/int64_t（它们有 typedef）。  */
		char *end;
		long n = strtol (s + 3, &end, 10);
		if (end == s + strlen (s) - 3 && n > 0
		    && n != 8 && n != 16 && n != 32 && n != 64)
		  {
		    if (n <= 32)
		      fprintf (out, "int");
		    else if (n <= 64)
		      fprintf (out, "long long");
		    else
		      fprintf (out, "__int128");
		  }
		else
		  fprintf (out, "%s", s);
	      }
	    else
	      fprintf (out, "%s", s);
	  }
	else
	  {
	    /* 无名整数类型，根据精度推断  */
	    unsigned prec = TYPE_PRECISION (type);
	    bool uns = TYPE_UNSIGNED (type);
	    if (prec == CHAR_TYPE_SIZE)
	      fprintf (out, uns ? "unsigned char" : "char");
	    else if (prec == SHORT_TYPE_SIZE)
	      fprintf (out, uns ? "unsigned short" : "short");
	    else if (prec == INT_TYPE_SIZE)
	      fprintf (out, uns ? "unsigned int" : "int");
	    else if (prec == LONG_TYPE_SIZE)
	      fprintf (out, uns ? "unsigned long" : "long");
	    else if (prec == LONG_LONG_TYPE_SIZE)
	      fprintf (out, uns ? "unsigned long long" : "long long");
	    else
	      fprintf (out, "int%u_t", prec);
	  }
	break;
      }

    case REAL_TYPE:
      {
	unsigned prec = TYPE_PRECISION (type);
	if (prec == FLOAT_TYPE_SIZE)
	  fprintf (out, "float");
	else if (prec == DOUBLE_TYPE_SIZE)
	  fprintf (out, "double");
	else if (prec == LONG_DOUBLE_TYPE_SIZE)
	  fprintf (out, "long double");
	else
	  fprintf (out, "double");
	break;
      }

    case POINTER_TYPE:
      /* 函数指针：FUNCTION_TYPE 分支已输出 "ret_type (*)(...)"，
         不再加 "*"（否则产生 "ret_type (*)(...)*" 非法语法）  */
      if (TREE_CODE (TREE_TYPE (type)) == FUNCTION_TYPE
	  || TREE_CODE (TREE_TYPE (type)) == METHOD_TYPE)
	emit_type (out, TREE_TYPE (type));
      else if (TREE_CODE (TREE_TYPE (type)) == ARRAY_TYPE)
	{
	  /* 指向数组的指针：必须输出 T (*)[N]，不能输出 T [N]*（非法）。
	     C++ 语法要求括号包围 *，否则 T [N]* 被解析为 (T [N])* 非法  */
	  tree elem = TREE_TYPE (TREE_TYPE (type));
	  emit_type (out, elem);
	  fprintf (out, " (*)");
	  /* 输出各维大小（支持多维数组指针）  */
	  tree arr = TREE_TYPE (type);
	  while (TREE_CODE (arr) == ARRAY_TYPE)
	    {
	      tree dom = TYPE_DOMAIN (arr);
	      if (dom && TYPE_MAX_VALUE (dom)
		  && TREE_CODE (TYPE_MAX_VALUE (dom)) == INTEGER_CST)
		{
		  unsigned HOST_WIDE_INT sz = tree_to_uhwi (TYPE_MAX_VALUE (dom)) + 1;
		  tree mn = TYPE_MIN_VALUE (dom);
		  if (mn && TREE_CODE (mn) == INTEGER_CST
		      && tree_to_uhwi (mn) != 0)
		    sz -= tree_to_uhwi (mn);
		  fprintf (out, " [%" PRIu64 "]", (uint64_t) sz);
		}
	      else
		fprintf (out, " []");
	      arr = TREE_TYPE (arr);
	    }
	}
      else
	{
	  emit_type (out, TREE_TYPE (type));
	  fprintf (out, "*");
	}
      break;

    case REFERENCE_TYPE:
      emit_type (out, TREE_TYPE (type));
      fprintf (out, "&");
      break;

    case ARRAY_TYPE:
      {
	tree elem = TREE_TYPE (type);
	tree dom = TYPE_DOMAIN (type);
	emit_type (out, elem);
	if (dom)
	  {
	    tree max = TYPE_MAX_VALUE (dom);
	    tree min = TYPE_MIN_VALUE (dom);
	    if (max && TREE_CODE (max) == INTEGER_CST)
	      {
		unsigned HOST_WIDE_INT sz = tree_to_uhwi (max) + 1;
		if (min && TREE_CODE (min) == INTEGER_CST
		    && tree_to_uhwi (min) != 0)
		  sz -= tree_to_uhwi (min);
		fprintf (out, " [%" PRIu64 "]", (uint64_t) sz);
	      }
	    else
	      fprintf (out, " []");
	  }
	else
	  fprintf (out, " []");
	break;
      }

    case RECORD_TYPE:
      {
	tree mv = TYPE_MAIN_VARIANT (type);
	if (TYPE_NAME (mv))
	  {
	    /* FILE 是 typedef struct _IO_FILE FILE; 不是 struct tag，
	       输出 struct FILE 在某些编译器下不识别，直接输出 FILE。  */
	    tree name_decl = TYPE_NAME (mv);
	    const char *tn = NULL;
	    if (name_decl)
	      {
		tree name_id = (TREE_CODE (name_decl) == TYPE_DECL)
			       ? DECL_NAME (name_decl) : name_decl;
		if (name_id && IDENTIFIER_POINTER (name_id))
		  tn = IDENTIFIER_POINTER (name_id);
	      }
	    if (tn && strcmp (tn, "FILE") == 0)
	      emit_type_name (out, type);
	    else
	      {
		fprintf (out, "struct ");
		emit_type_name (out, type);
	      }
	  }
	else
	  fprintf (out, "/* anon_record */ int");
	break;
      }

    case UNION_TYPE:
    case QUAL_UNION_TYPE:
      {
	tree mv = TYPE_MAIN_VARIANT (type);
	if (TYPE_NAME (mv))
	  {
	    fprintf (out, "union ");
	    emit_type_name (out, type);
	  }
	else
	  fprintf (out, "/* anon_union */ int");
	break;
      }

    case ENUMERAL_TYPE:
      {
	tree mv = TYPE_MAIN_VARIANT (type);
	if (TYPE_NAME (mv))
	  {
	    fprintf (out, "enum ");
	    emit_type_name (out, type);
	  }
	else
	  fprintf (out, "int");
	break;
      }

    case FUNCTION_TYPE:
    case METHOD_TYPE:
      emit_type (out, TREE_TYPE (type));
      fprintf (out, " (*)(...)");
      break;

    case COMPLEX_TYPE:
      fprintf (out, "_Complex ");
      emit_type (out, TREE_TYPE (type));
      break;

    case VECTOR_TYPE:
      {
	/* 用 GCC 属性语法声明 vector：T __attribute__((vector_size(N), aligned(1)))
	   N 是字节数（= 元素数 * sizeof(元素)）。
	   __vector(N) 关键字语法在 -std=c++20 严格模式下不可用,
	   但 __attribute__ 始终可用。
	   aligned(1): 标记此类型对齐要求为 1 字节 (即无对齐要求),
	   使 GCC 后端对 *(T*)ptr 的解引用生成 movdqu (无对齐加载)
	   而非 movdqa (16/32 字节对齐加载),避免源指针未对齐时 SIGSEGV。
	   原始代码用 _mm_loadu_si128 (movdqu),emitter 必须保留此语义。  */
	tree elem = TREE_TYPE (type);
	unsigned HOST_WIDE_INT bytes = TREE_INT_CST_LOW (TYPE_SIZE_UNIT (type));
	emit_type (out, elem);
	fprintf (out, " __attribute__((vector_size(%llu), aligned(1)))",
		 (unsigned long long) bytes);
	break;
      }

    case NULLPTR_TYPE:
      fprintf (out, "std::nullptr_t");
      break;

    case OFFSET_TYPE:
      fprintf (out, "/* offset */ long");
      break;

    case LANG_TYPE:
      fprintf (out, "/* lang_type */ int");
      break;

    default:
      fprintf (out, "/* fallback_type_%s */ int",
	       get_tree_code_name (TREE_CODE (type)));
      break;
    }
}

/* ------------------------------------------------------------------ */
/* 类型定义输出（struct/union/enum 完整定义）                            */
/* ------------------------------------------------------------------ */

/* 从 type 递归收集所有命名的 RECORD_TYPE/UNION_TYPE/ENUMERAL_TYPE
   （以 TYPE_MAIN_VARIANT 为准）到 out_types，用 seen_types bitmap 去重。
   仅收集有名字的类型，匿名类型不输出（其字段会被外层结构包含）。  */
static void
collect_referenced_types (tree type, bitmap seen_types,
			  auto_vec<tree> *out_types)
{
  if (!type || type == error_mark_node) return;

  /* 统一处理 main variant，避免重复  */
  tree mv = TYPE_MAIN_VARIANT (type);
  if (mv != type)
    {
      collect_referenced_types (mv, seen_types, out_types);
      return;
    }

  enum tree_code code = TREE_CODE (type);
  if (code == RECORD_TYPE || code == UNION_TYPE || code == ENUMERAL_TYPE)
    {
      tree name = TYPE_NAME (type);
      tree name_id = NULL_TREE;
      if (name && TREE_CODE (name) == TYPE_DECL)
	name_id = DECL_NAME (name);
      else if (name && TREE_CODE (name) == IDENTIFIER_NODE)
	name_id = name;

      if (name_id && TREE_CODE (name_id) == IDENTIFIER_NODE
	  && IDENTIFIER_POINTER (name_id))
	{
	  int uid = TYPE_UID (type);
	  if (!bitmap_bit_p (seen_types, uid))
	    {
	      bitmap_set_bit (seen_types, uid);
	      out_types->safe_push (type);

	      /* 递归收集字段引用的类型（enum 无字段）  */
	      if (code != ENUMERAL_TYPE)
		{
		  for (tree f = TYPE_FIELDS (type); f; f = TREE_CHAIN (f))
		    if (TREE_CODE (f) == FIELD_DECL)
		      collect_referenced_types (TREE_TYPE (f), seen_types,
						out_types);
		}
	    }
	}
    }
  else if (code == ARRAY_TYPE)
    collect_referenced_types (TREE_TYPE (type), seen_types, out_types);
  else if (code == POINTER_TYPE || code == REFERENCE_TYPE)
    collect_referenced_types (TREE_TYPE (type), seen_types, out_types);
  else if (code == FUNCTION_TYPE || code == METHOD_TYPE)
    {
      collect_referenced_types (TREE_TYPE (type), seen_types, out_types);
      for (tree a = TYPE_ARG_TYPES (type); a && a != void_list_node;
	   a = TREE_CHAIN (a))
	collect_referenced_types (TREE_VALUE (a), seen_types, out_types);
    }
}

/* 输出单个类型定义（struct/union/enum）。
   只处理 TYPE_MAIN_VARIANT 且有名字的类型。  */
static void
emit_type_definition (FILE *out, tree type)
{
  if (!type) return;

  /* 只处理 main variant，避免重复输出  */
  if (type != TYPE_MAIN_VARIANT (type)) return;

  enum tree_code code = TREE_CODE (type);
  if (code != RECORD_TYPE && code != UNION_TYPE && code != ENUMERAL_TYPE)
    return;

  tree name_decl = TYPE_NAME (type);
  if (!name_decl) return;
  tree name_id = NULL_TREE;
  if (TREE_CODE (name_decl) == TYPE_DECL)
    name_id = DECL_NAME (name_decl);
  else if (TREE_CODE (name_decl) == IDENTIFIER_NODE)
    name_id = name_decl;
  if (!name_id || TREE_CODE (name_id) != IDENTIFIER_NODE
      || !IDENTIFIER_POINTER (name_id))
    return;

  /* 含引用成员的类型：原逻辑直接 return 不输出定义，
     导致变量声明 `struct T var;` 报 incomplete type 错误。
     现改为输出定义，引用字段输出为值类型 T（不是 T*）。
     理由：IPA-SRA 拆分后，匿名 struct 中的"引用字段"实际是值存储槽位，
     赋值端是 `field = value`（值赋值），而非 `field = &value`（指针赋值）。
     引用语义在 GIMPLE 中已通过 MEM_REF 解引用体现，
     emitter 不需要把字段声明为指针类型。  */

  const char *kw = (code == RECORD_TYPE) ? "struct" :
		   (code == UNION_TYPE) ? "union" : "enum";
  fprintf (out, "%s ", kw);
  emit_type_name (out, type);
  fprintf (out, " {\n");

  if (code == ENUMERAL_TYPE)
    {
      tree ev;
      int idx = 0;
      for (ev = TYPE_VALUES (type); ev; ev = TREE_CHAIN (ev))
	{
	  fprintf (out, "  ");
	  tree pname = NULL_TREE;
	  if (TREE_CODE (ev) == TREE_LIST)
	    pname = TREE_PURPOSE (ev);
	  else if (TREE_CODE (ev) == IDENTIFIER_NODE)
	    pname = ev;

	  if (pname && TREE_CODE (pname) == IDENTIFIER_NODE
	      && IDENTIFIER_POINTER (pname))
	    emit_ident_str (out, IDENTIFIER_POINTER (pname));
	  else
	    fprintf (out, "_ev_%d", idx);
	  fprintf (out, ",\n");
	  idx++;
	}
    }
  else
    {
      tree field;
      bool emitted_any_field = false;
      for (field = TYPE_FIELDS (type); field; field = TREE_CHAIN (field))
	{
	  if (TREE_CODE (field) != FIELD_DECL) continue;
	  emitted_any_field = true;
	  fprintf (out, "  ");
	  tree ft = TREE_TYPE (field);
	  if (TREE_CODE (ft) == ARRAY_TYPE)
	    {
	      /* 数组字段：输出 "base_type name[dim1][dim2]..."  */
	      tree base = ft;
	      auto_vec<tree, 4> domains;
	      while (base && TREE_CODE (base) == ARRAY_TYPE)
		{
		  domains.safe_push (TYPE_DOMAIN (base));
		  base = TREE_TYPE (base);
		}
	      emit_type (out, base);
	      fprintf (out, " ");
	      emit_decl_name (out, field);
	      for (unsigned i = 0; i < domains.length (); ++i)
		{
		  tree dom = domains[i];
		  if (dom)
		    {
		      tree max = TYPE_MAX_VALUE (dom);
		      if (max && TREE_CODE (max) == INTEGER_CST)
			{
			  unsigned HOST_WIDE_INT sz = tree_to_uhwi (max) + 1;
			  tree min = TYPE_MIN_VALUE (dom);
			  if (min && TREE_CODE (min) == INTEGER_CST
			      && tree_to_uhwi (min) != 0)
			    sz -= tree_to_uhwi (min);
			  fprintf (out, "[%" PRIu64 "]", (uint64_t) sz);
			}
		      else
			fprintf (out, "[]");
		    }
		  else
		    fprintf (out, "[]");
		}
	    }
	  else
	    {
	      /* 引用字段输出为值类型 T（IPA-SRA 拆分后是值存储槽位）  */
	      if (ft && TREE_CODE (ft) == REFERENCE_TYPE)
		emit_type (out, TREE_TYPE (ft));
	      else
		emit_type (out, ft);
	      fprintf (out, " ");
	      emit_decl_name (out, field);
	    }
	  /* 位域：输出位宽  */
	  if (DECL_BIT_FIELD (field) && DECL_SIZE (field)
	      && TREE_CODE (DECL_SIZE (field)) == INTEGER_CST)
	    fprintf (out, " : %" PRIu64,
		     (uint64_t) tree_to_uhwi (DECL_SIZE (field)));
	  fprintf (out, ";\n");
	}
      /* 空 RECORD_TYPE 修复：GIMPLE 中空结构体（如 C++ EBO 后的空基类
	 new_allocator/allocator）的 size 为 0，但 C++ 标准规定空类 size 为 1。
	 这会导致含空结构体成员的复合类型布局与 GIMPLE 假设不一致
	 （例如 _Vector_impl 中 _Vector_impl_data 实际偏移 8 而非 0），
	 进而使 gimple-to-cpp 生成的 cast-based 字段访问
	 (*(struct _Vector_impl_data*)(char*)&obj).field 写错位置。
	 解决：对空 RECORD_TYPE 添加 GCC 扩展的零长度数组字段，
	 强制其 size 为 0，匹配 GIMPLE 的 EBO 布局假设。
	 -std=gnu++20 接受此扩展；-pedantic-errors 下会报错（但当前构建
	 脚本未启用 -pedantic-errors）。  */
      if (!emitted_any_field && code == RECORD_TYPE)
	fprintf (out, "  char _gcm_empty[0];\n");
    }

  fprintf (out, "};\n\n");
}

/* 拓扑排序输出类型定义：值类型字段引用的类型必须先定义。
   指针/引用字段只需前向声明（已在前面输出），不需要先定义。
   C++ 中值类型字段不能形成循环依赖（struct A { A a; }; 非法），
   所以值类型依赖是 DAG，可安全拓扑排序。
   defined_types 记录已输出定义的类型（按 TYPE_UID）。  */
static void
emit_type_definition_ordered (FILE *out, tree type, bitmap defined_types)
{
  if (!type) return;
  tree mv = TYPE_MAIN_VARIANT (type);
  if (mv != type)
    {
      emit_type_definition_ordered (out, mv, defined_types);
      return;
    }
  int uid = TYPE_UID (mv);
  if (bitmap_bit_p (defined_types, uid)) return;

  enum tree_code code = TREE_CODE (mv);
  if (code != RECORD_TYPE && code != UNION_TYPE && code != ENUMERAL_TYPE)
    return;
  if (!TYPE_NAME (mv)) return;  /* 匿名类型不输出  */

  /* 跳过标准 C 库类型（FILE/_IO_FILE/stat 等）：这些类型在
     <cstdio>/<stdio.h>/<sys/stat.h> 等系统头中已定义，
     emitter 重新定义会导致 redefinition 错误。  */
  {
    tree nd = TYPE_NAME (mv);
    tree nid = (nd && TREE_CODE (nd) == TYPE_DECL) ? DECL_NAME (nd) : nd;
    if (nid && IDENTIFIER_POINTER (nid))
      {
	const char *tn = IDENTIFIER_POINTER (nid);
	if (strcmp (tn, "FILE") == 0
	    || strcmp (tn, "_IO_FILE") == 0
	    || strcmp (tn, "_IO_marker") == 0
	    || strcmp (tn, "_IO_codecvt") == 0
	    || strcmp (tn, "_IO_wide_data") == 0
	    || strcmp (tn, "stat") == 0
	    || strcmp (tn, "stat64") == 0
	    || strcmp (tn, "timespec") == 0
	    || strcmp (tn, "timeval") == 0
	    || strcmp (tn, "tm") == 0
	    || strcmp (tn, "div_t") == 0
	    || strcmp (tn, "ldiv_t") == 0
	    || strcmp (tn, "lldiv_t") == 0)
	  {
	    bitmap_set_bit (defined_types, uid);
	    return;
	  }
      }
  }

  /* 标记为已定义（防止循环依赖导致无限递归）  */
  bitmap_set_bit (defined_types, uid);

  /* 先输出值类型字段引用的类型定义（指针/引用字段跳过）  */
  if (code == RECORD_TYPE || code == UNION_TYPE)
    {
      for (tree f = TYPE_FIELDS (mv); f; f = TREE_CHAIN (f))
	{
	  if (TREE_CODE (f) != FIELD_DECL) continue;
	  tree ft = TREE_TYPE (f);
	  /* 跳过指针/引用字段（前向声明即可）  */
	  tree t = ft;
	  while (TREE_CODE (t) == ARRAY_TYPE)
	    t = TREE_TYPE (t);  /* 数组字段看元素类型  */
	  if (TREE_CODE (t) == POINTER_TYPE
	      || TREE_CODE (t) == REFERENCE_TYPE)
	    continue;
	  /* 值类型字段：递归输出引用的类型定义  */
	  emit_type_definition_ordered (out, ft, defined_types);
	}
    }

  /* 输出当前类型定义  */
  emit_type_definition (out, mv);
}

/* ------------------------------------------------------------------ */
/* 名字输出                                                            */
/* ------------------------------------------------------------------ */

/* 输出 _DECL 的名字。  */
/* 输出清理后的 C/C++ 标识符字符串。
   GCC clone 函数名（如 "foo.part.0"、"bar.constprop"）含 '.'，
   不是合法 C++ 标识符，需替换为 '_'。
   保留字母、数字、下划线，其余字符替换为 '_'。  */
static void
emit_ident_str (FILE *out, const char *s)
{
  if (!s) { fprintf (out, "_null_"); return; }
  /* DEBUG: 追踪 ISRA.1351 输出，打印调用者地址  */
  if (getenv ("GTP_DEBUG_IDENT") && strncmp (s, "ISRA", 4) == 0)
    fprintf (stderr, "[IDENT] output='%s' caller=%p\n",
	     s, __builtin_return_address (0));
  for (const char *p = s; *p; ++p)
    {
      if (ISALNUM (*p) || *p == '_')
	fputc (*p, out);
      else
	fputc ('_', out);
    }
}

/* 判断标识符是否是 C++ operator 函数名（operator+, operator-, ...）。
   C++ operator 函数名以 "operator" 开头，后跟非字母数字字符。
   emit_ident_str 会把 +,-,*,/ 等都替换为 _，导致 operator+ 和 operator- 同名。
   对此类函数应改用 DECL_ASSEMBLER_NAME（mangled name 唯一）。  */
static bool
is_cpp_operator_name (const char *s)
{
  if (!s) return false;
  if (strncmp (s, "operator", 8) != 0) return false;
  char c = s[8];
  if (c == '\0') return false;
  if (ISALNUM (c) || c == '_') return false;
  return true;
}

/* 判断函数是否是 IPA clone（IPA-SRA / IPA-CP / partial）。
   IPA-CP clone 的 cgraph_node::clone_of != NULL，但 IPA-SRA 是原地修改，
   clone_of 为 NULL，需通过 DECL_ASSEMBLER_NAME 后缀检测：
   .isra.N (IPA-SRA)、.constprop.N (IPA-CP)、.part.N (partial)。  */
static bool
is_ipa_clone_fn (tree fndecl)
{
  if (!fndecl) return false;
  cgraph_node *cnode = cgraph_node::get (fndecl);
  if (cnode && cnode->clone_of != NULL)
    return true;
  if (DECL_ASSEMBLER_NAME_SET_P (fndecl))
    {
      const char *s = IDENTIFIER_POINTER (DECL_ASSEMBLER_NAME (fndecl));
      if (s)
	{
	  /* 查找 ".isra." / ".constprop." / ".part." 子串  */
      if (strstr (s, ".isra.") || strstr (s, ".constprop.")
	      || strstr (s, ".part."))
	    return true;
	}
    }
  return false;
}

/* 判断 clone 是否减少了参数数量。
   pass_split_functions 的 .part.N clone 把 cold 分支外联，
   外联分支不需要原函数的所有参数，导致参数被 strip。
   但 .part.N_constprop_M_isra_K 等 IPA-CP 进一步 clone 通常保留参数数量。
   用参数数量比较作为"参数被 strip"的准确判断。

   注意：GCC cgraph 中 .part.0 的 clone_of 可能指向自己（自循环），
   此时直接比较会返回 false（误判为参数未减少）。
   调用方应通过 clone_of_root 回溯到根函数传入 orig_fn。  */
static bool
clone_args_reduced (tree orig_fn, tree clone_fn)
{
  if (!orig_fn || !clone_fn) return false;
  int orig_nargs = 0, clone_nargs = 0;
  for (tree p = DECL_ARGUMENTS (orig_fn); p; p = TREE_CHAIN (p)) orig_nargs++;
  for (tree p = DECL_ARGUMENTS (clone_fn); p; p = TREE_CHAIN (p)) clone_nargs++;
  return clone_nargs < orig_nargs;
}

/* 回溯 cgraph clone_of 链，找到根函数（非 .part./.isra./.constprop. 的原始函数）。
   用于 build_clone_map 中获取 .part. clone 的真正原函数，
   避免 .part.0 的 clone_of 自循环导致参数比较错误。
   返回 NULL_TREE 如果回溯失败。  */
static tree
get_clone_root (cgraph_node *node)
{
  if (!node) return NULL_TREE;
  /* 限制回溯深度，防止环 */
  for (int i = 0; i < 32 && node && node->clone_of; ++i)
    {
      cgraph_node *parent = node->clone_of;
      if (parent == node) break;  /* 自循环 */
      tree decl = parent->decl;
      if (!decl || !DECL_ASSEMBLER_NAME_SET_P (decl))
	break;
      const char *asm_s = IDENTIFIER_POINTER (DECL_ASSEMBLER_NAME (decl));
      /* 根函数：asm name 不含 .part./.isra./.constprop. 后缀 */
      if (!strstr (asm_s, ".part.")
	  && !strstr (asm_s, ".isra.")
	  && !strstr (asm_s, ".constprop."))
	return decl;
      node = parent;
    }
  return NULL_TREE;
}

/* 全局 clone 映射表：原始函数 decl → clone decl。
   在 gimple_to_cpp_emit_all 开始时建立，emit_gimple_call 中作为
   cgraph_edge 反查失败时的回退。
   场景：IPA-SRA clone 的定义用 clone 名（带 .isra.N 后缀），
   但 call site 的 gcall.fndecl 仍是原始函数，且 cgraph edge
   可能因 IPA pass 后状态变化而无法反查到 clone。  */
static hash_map<tree, tree> *g_clone_map = NULL;

/* 构建 g_clone_map：遍历所有 cgraph_node，
   对每个 clone_of != NULL 的节点建立 原始 decl → clone decl 映射。
   关键：用 DECL_ASSEMBLER_NAME 的字符串（通过 get_identifier 复用 interned tree）
   作为 key，避免 tree 指针不一致问题（call site 的 fndecl 可能与
   former_clone_of 返回的 tree 节点不同，但 asm name 字符串一致）。  */
static void
build_clone_map ()
{
  if (g_clone_map) delete g_clone_map;
  g_clone_map = new hash_map<tree, tree> ();

  cgraph_node *node;
  FOR_EACH_FUNCTION (node)
    {
      if (!node || !node->clone_of) continue;
      tree clone_decl = node->decl;
      if (!clone_decl) continue;
      /* 过滤：DECL_ASSEMBLER_NAME 必须带 .isra./.constprop./.part. 后缀  */
      if (!DECL_ASSEMBLER_NAME_SET_P (clone_decl)) continue;
      const char *asm_s = IDENTIFIER_POINTER (DECL_ASSEMBLER_NAME (clone_decl));
      if (!asm_s) continue;
      const char *suffix_pos = NULL;
      if ((suffix_pos = strstr (asm_s, ".isra."))
	  || (suffix_pos = strstr (asm_s, ".constprop."))
	  || (suffix_pos = strstr (asm_s, ".part.")))
	{
	  /* .part. 是 pass_split_functions 的外联 cold 分支，
	     只在原函数内部被调用（assert 失败/异常路径），
	     不应作为外部调用的重定向目标。
	     若把外部调用重定向到 .part.，会丢失参数（.part. 参数被 strip）
	     且语义错误。
	     但 .part.N_constprop_M_isra_K 等 IPA-CP 进一步 clone 通常保留参数，
	     可以作为重定向目标。用参数数量判断是否被 strip。  */
	  if (suffix_pos && strstr (suffix_pos, ".part."))
	    {
	      /* 回溯 clone_of 链找根函数，避免 .part.0 自循环导致参数比较错误。
		 .part.0 的 clone_of 可能指向自己（GCC cgraph 特殊行为），
		 直接比较会返回 false（误判参数未减少）。
		 用 get_clone_root 找到真正的原函数（无 .part./.isra./.constprop. 后缀）。  */
	      tree orig_decl = get_clone_root (node);
	      bool reduced = clone_args_reduced (orig_decl, clone_decl);
	      if (getenv ("GTP_DEBUG_CLONE"))
		{
		  int orig_n = 0, clone_n = 0;
		  if (orig_decl)
		    for (tree p = DECL_ARGUMENTS (orig_decl); p; p = TREE_CHAIN (p)) orig_n++;
		  for (tree p = DECL_ARGUMENTS (clone_decl); p; p = TREE_CHAIN (p)) clone_n++;
		  fprintf (stderr,
			   "[CLONE_MAP] clone=%s root=%s orig_nargs=%d clone_nargs=%d reduced=%d\n",
			   asm_s,
			   (orig_decl && DECL_ASSEMBLER_NAME_SET_P (orig_decl))
			     ? IDENTIFIER_POINTER (DECL_ASSEMBLER_NAME (orig_decl)) : "(null)",
			   orig_n, clone_n, (int) reduced);
		}
	      if (reduced)
		continue;
	    }
	  /* 用 clone asm name 去掉后缀的部分作为原始函数名，
	     通过 get_identifier 复用 interned tree 节点作为 key。
	     call site 的 fndecl->DECL_ASSEMBLER_NAME 也通过 get_identifier
	     interning，保证 tree 指针一致。  */
	  size_t orig_len = suffix_pos - asm_s;
	  char *orig_name = (char *) xmalloc (orig_len + 1);
	  memcpy (orig_name, asm_s, orig_len);
	  orig_name[orig_len] = '\0';
	  tree orig_key = get_identifier (orig_name);
	  free (orig_name);
	  g_clone_map->put (orig_key, clone_decl);
	}
    }
}

/* 查表：fndecl 是原始函数 decl 时，返回对应 clone decl；否则返回 NULL_TREE。
   用 fndecl 的 DECL_ASSEMBLER_NAME 字符串通过 get_identifier 复用 key。  */
static tree
lookup_clone_for (tree fndecl)
{
  if (!g_clone_map || !fndecl) return NULL_TREE;
  if (!DECL_ASSEMBLER_NAME_SET_P (fndecl)) return NULL_TREE;
  const char *asm_s = IDENTIFIER_POINTER (DECL_ASSEMBLER_NAME (fndecl));
  if (!asm_s) return NULL_TREE;
  /* get_identifier 返回 interned tree，与 build_clone_map 中的 key 一致  */
  tree key = get_identifier (asm_s);
  tree *slot = g_clone_map->get (key);
  return slot ? *slot : NULL_TREE;
}

static void
emit_decl_name (FILE *out, tree decl)
{
  if (decl == NULL_TREE)
    {
      fprintf (out, "/* null_decl */");
      return;
    }

  /* DEBUG: 追踪 PARM_DECL 的 DECL_NAME 输出  */
  if (getenv ("GTP_DEBUG_DECLNAME")
      && TREE_CODE (decl) == PARM_DECL
      && DECL_NAME (decl)
      && IDENTIFIER_POINTER (DECL_NAME (decl)))
    {
      const char *nm = IDENTIFIER_POINTER (DECL_NAME (decl));
      if (strncmp (nm, "ISRA", 4) == 0)
	fprintf (stderr, "[DECLNAME] PARM_DECL name=%s type=%s\n",
		 nm,
		 TREE_TYPE (decl)
		   ? get_tree_code_name (TREE_CODE (TREE_TYPE (decl)))
		   : "(null)");
    }

  /* RESULT_DECL: function return value slot.
     Use a fixed name _result; emit_function prologue emits its declaration
     when the return type is non-void.  */
  if (TREE_CODE (decl) == RESULT_DECL)
    {
      fprintf (out, "_result");
      return;
    }

  /* FUNCTION_DECL: 与 emit_function / emit_gimple_call 保持一致，
     只对用户自定义函数（非 main、非 DECL_EXTERNAL、非 __builtin_*）用
     DECL_ASSEMBLER_NAME（mangled name 唯一），避免：
     1. IPA clone 同名（IPA-CP / IPA-SRA / partial）
     2. C++ operator 函数（operator+, operator-）经 emit_ident_str 都变成 operator_
     3. 不同 template 实例化（idit<false>, idit<true>）的 DECL_NAME 相同
     库函数（memmove, sin 等）和 __builtin_* 保持原名。
     这里的处理对函数指针初始化器（_hint_export_absSqr = absSqr）等
     非 call 场景的 FUNCTION_DECL 引用同样适用。  */
  if (TREE_CODE (decl) == FUNCTION_DECL)
    {
      tree fn_name = DECL_NAME (decl);
      const char *fn_name_str = (fn_name && IDENTIFIER_POINTER (fn_name))
				? IDENTIFIER_POINTER (fn_name) : NULL;
      bool is_main_fn = (fn_name_str && strcmp (fn_name_str, "main") == 0);
      bool is_fn_builtin = (fn_name_str
			    && strncmp (fn_name_str, "__builtin", 9) == 0);
      bool is_fn_external = (DECL_EXTERNAL (decl) && TREE_PUBLIC (decl));
      if (is_main_fn || is_fn_builtin || is_fn_external)
	{
	  if (fn_name_str)
	    emit_ident_str (out, fn_name_str);
	  else if (flag_o3_pre_expand_stable_anon)
	    fprintf (out, "_anon_fn_u%d", DECL_UID (decl));
	  else
	    fprintf (out, "_anon_fn_%p", (void *) decl);
	  return;
	}
      if (DECL_ASSEMBLER_NAME_SET_P (decl))
	{
	  tree asm_name = DECL_ASSEMBLER_NAME (decl);
	  if (asm_name && TREE_CODE (asm_name) == IDENTIFIER_NODE
	      && IDENTIFIER_POINTER (asm_name))
	    {
	      fprintf (out, "_gcm_");
	      emit_ident_str (out, IDENTIFIER_POINTER (asm_name));
	      return;
	    }
	}
      if (fn_name_str)
	{
	  emit_ident_str (out, fn_name_str);
	  return;
	}
      if (flag_o3_pre_expand_stable_anon)
	fprintf (out, "_anon_fn_u%d", DECL_UID (decl));
      else
	fprintf (out, "_anon_fn_%p", (void *) decl);
      return;
    }

  /* Anonymous VAR_DECL: GIMPLE introduces temporaries without DECL_NAME.
     Use _tmp_<uid> (UID is stable across the function) and emit a
     declaration in the prologue.  */
  if (TREE_CODE (decl) == VAR_DECL && DECL_NAME (decl) == NULL_TREE)
    {
      fprintf (out, "_tmp_%u", (unsigned) DECL_UID (decl));
      return;
    }

  tree name = DECL_NAME (decl);
  if (name && TREE_CODE (name) == IDENTIFIER_NODE
      && IDENTIFIER_POINTER (name))
    {
      /* C++ keyword 'this' cannot be used as an identifier.
	 Member functions are lowered to plain functions in GIMPLE,
	 the this pointer is the first PARM_DECL named "this".
	 IPA-SRA may turn PARM_DECL into VAR_DECL, so check all _DECL kinds.
	 Replace with _this in both signature and body.  */
      if ((TREE_CODE (decl) == PARM_DECL
	   || TREE_CODE (decl) == VAR_DECL
	   || TREE_CODE (decl) == RESULT_DECL)
	  && strcmp (IDENTIFIER_POINTER (name), "this") == 0)
	{
	  fprintf (out, "_this");
	  return;
	}
      emit_ident_str (out, IDENTIFIER_POINTER (name));
      return;
    }

  if (DECL_ASSEMBLER_NAME_SET_P (decl))
    {
      tree asm_name = DECL_ASSEMBLER_NAME (decl);
      if (asm_name && TREE_CODE (asm_name) == IDENTIFIER_NODE
	  && IDENTIFIER_POINTER (asm_name))
	{
	  fprintf (out, "_gcm_");
	  emit_ident_str (out, IDENTIFIER_POINTER (asm_name));
	  return;
	}
    }

  /* 匿名声明：默认用指针哈希（_anon_<ptr>），开启 stable-anon 时用 DECL_UID。
     指针哈希每次编译都不同（不可复现、不可 diff），UID 在同一翻译单元内稳定。  */
  if (flag_o3_pre_expand_stable_anon)
    fprintf (out, "_anon_u%d", DECL_UID (decl));
  else
    fprintf (out, "_anon_%p", (void *) decl);
}

/* 输出 LABEL_DECL 的名字（用于 goto 目标）。
   我们用 L<index> 形式，其中 index 来自 DECL_UID 或 LABEL_DECL_UID。
   实际上更简单：用 DECL_NAME 或生成 _L<uid>。  */
static void
emit_label_name (FILE *out, tree label)
{
  if (label == NULL_TREE)
    {
      fprintf (out, "/* null_label */");
      return;
    }

  tree name = DECL_NAME (label);
  if (name && IDENTIFIER_POINTER (name))
    {
      const char *s = IDENTIFIER_POINTER (name);
      /* 清洗为合法 C++ 标识符  */
      fprintf (out, "L_");
      for (const char *p = s; *p; ++p)
	{
	  if ((ISALNUM (*p) && *p != '.') || *p == '_')
	    fputc (*p, out);
	  else
	    fputc ('_', out);
	}
      return;
    }

  /* 用 UID 生成唯一名  */
  fprintf (out, "L_%u", (unsigned) DECL_UID (label));
}

/* 输出 SSA 名引用。
   查询顺序：
   0. 若该 SSA 名可内联（单次使用且定义安全），直接输出其定义表达式
   1. 友好名称映射（纯 SSA 名按语义命名，如 ptr_1, val_2, sum_3）
   2. 默认定义且关联 _DECL：直接用 _DECL 名（参数/返回值的初始 SSA）
   3. 关联有命名 _DECL：<name>_<version>
   4. 否则：ssa_<version>  */
static void
emit_ssa_name (FILE *out, tree name)
{
  if (name == NULL_TREE || TREE_CODE (name) != SSA_NAME)
    {
      fprintf (out, "/* bad_ssa */");
      return;
    }

  /* DEBUG: 追踪 ISRA.1351 输出（规范化后检查，确认拷贝链）  */
  if (getenv ("GTP_DEBUG_SSA"))
    {
      tree name_before = name;
      tree name_after = ssa_canonical (name);
      tree var0 = SSA_NAME_VAR (name_after);
      if (var0 && DECL_NAME (var0)
	  && IDENTIFIER_POINTER (DECL_NAME (var0))
	  && strncmp (IDENTIFIER_POINTER (DECL_NAME (var0)), "ISRA.1351", 8) == 0)
	fprintf (stderr, "[SSA] ver=%u(default_def=%d) -> canon_ver=%u(default_def=%d) var_name=%s\n",
		 SSA_NAME_VERSION (name_before),
		 SSA_NAME_IS_DEFAULT_DEF (name_before),
		 SSA_NAME_VERSION (name_after),
		 SSA_NAME_IS_DEFAULT_DEF (name_after),
		 IDENTIFIER_POINTER (DECL_NAME (var0)));
    }

  /* 规范名替换：s_x = s_y 时，使用 s_y（跟随拷贝链到终点）。
     必须在 inline 检查之前做，否则 s_x 被内联后规范名不生效。  */
  name = ssa_canonical (name);

  unsigned ver = SSA_NAME_VERSION (name);

  /* 可内联 SSA 名：直接输出其定义表达式（递归内联）  */
  if (ssa_inline_stmts && ver < ssa_inline_stmts_size
      && ssa_inline_stmts[ver])
    {
      emit_inline_expr (out, ssa_inline_stmts[ver]);
      return;
    }

  /* 优先查友好名称映射  */
  if (ssa_friendly_names && ver < ssa_friendly_names_size
      && ssa_friendly_names[ver])
    {
      fprintf (out, "%s", ssa_friendly_names[ver]);
      return;
    }

  tree var = SSA_NAME_VAR (name);

  /* 默认定义：直接用关联 _DECL 的名字  */
  if (SSA_NAME_IS_DEFAULT_DEF (name) && var)
    {
      if ((TREE_CODE (var) == PARM_DECL
	   || TREE_CODE (var) == RESULT_DECL
	   || TREE_CODE (var) == VAR_DECL)
	  && DECL_NAME (var)
	  && TREE_CODE (DECL_NAME (var)) == IDENTIFIER_NODE
	  && IDENTIFIER_POINTER (DECL_NAME (var)))
	{
	  /* this 指针的 SSA 名输出 _this（与 emit_decl_name 保持一致）。
	     IPA-SRA 可能把 PARM_DECL 变为 VAR_DECL，检查所有 _DECL 类型。  */
	  if ((TREE_CODE (var) == PARM_DECL
	       || TREE_CODE (var) == VAR_DECL
	       || TREE_CODE (var) == RESULT_DECL)
	      && strcmp (IDENTIFIER_POINTER (DECL_NAME (var)), "this") == 0)
	    {
	      fprintf (out, "_this");
	      return;
	    }
	  emit_ident_str (out, IDENTIFIER_POINTER (DECL_NAME (var)));
	  return;
	}
    }

  /* 关联有命名 _DECL：<name>_<version>  */
  if (var
      && (TREE_CODE (var) == VAR_DECL
	  || TREE_CODE (var) == PARM_DECL
	  || TREE_CODE (var) == RESULT_DECL)
      && DECL_NAME (var)
      && TREE_CODE (DECL_NAME (var)) == IDENTIFIER_NODE
      && IDENTIFIER_POINTER (DECL_NAME (var)))
    {
      /* this 指针的非默认定义 SSA 名：输出 _this_<version>  */
      if ((TREE_CODE (var) == PARM_DECL
	   || TREE_CODE (var) == VAR_DECL
	   || TREE_CODE (var) == RESULT_DECL)
	  && strcmp (IDENTIFIER_POINTER (DECL_NAME (var)), "this") == 0)
	{
	  fprintf (out, "_this_%u", ver);
	  return;
	}
      emit_ident_str (out, IDENTIFIER_POINTER (DECL_NAME (var)));
      fprintf (out, "_%u", ver);
      return;
    }

  /* 否则：ssa_<version>  */
  fprintf (out, "ssa_%u", ver);
}

/* 判断操作数在二元运算中是否"简单"（无需保护性括号）。
   SSA 形式下二元运算的操作数通常是 SSA_NAME 或常量，去括号安全。
   MEM_REF(*ptr)、ARRAY_REF(a[i])、INDIRECT_REF(*ptr) 是高优先级运算，
   在二元运算中无需保护性括号。
   对 POINTER_PLUS_EXPR 等复杂表达式保留括号。  */
static bool
is_simple_operand (tree node)
{
  if (!node || node == error_mark_node)
    return true;
  enum tree_code c = TREE_CODE (node);
  switch (c)
    {
    case SSA_NAME:
    case VAR_DECL:
    case PARM_DECL:
    case RESULT_DECL:
    case CONST_DECL:
    case FUNCTION_DECL:
    case INTEGER_CST:
    case REAL_CST:
    case STRING_CST:
    case ADDR_EXPR:
    case MEM_REF:
    case INDIRECT_REF:
    case ARRAY_REF:
    case COMPONENT_REF:
    case TARGET_MEM_REF:
      return true;
    default:
      return false;
    }
}

/* 判断 code 是否为交换律运算符（同优先级右操作数不需括号）  */
static bool
is_commutative_code (enum tree_code code)
{
  switch (code)
    {
    case PLUS_EXPR:
    case MULT_EXPR:
    case BIT_AND_EXPR:
    case BIT_IOR_EXPR:
    case BIT_XOR_EXPR:
    case TRUTH_AND_EXPR:
    case TRUTH_OR_EXPR:
    case TRUTH_XOR_EXPR:
    case TRUTH_ANDIF_EXPR:
    case TRUTH_ORIF_EXPR:
    case EQ_EXPR:
    case NE_EXPR:
      return true;
    default:
      return false;
    }
}

/* 输出二元运算的操作数：根据父运算符优先级智能判断是否需要保护性括号。
   - 简单操作数（SSA_NAME/常量/MEM_REF 等高优先级）：直接输出，不加括号
   - 子优先级 > 父优先级：不加括号，并通知 emit_tree 不要加外层括号
   - 子优先级 < 父优先级：emit_tree 自带括号
   - 同优先级左操作数：不加括号
   - 同优先级右操作数：交换律不加括号，非交换律加括号  */
static void
emit_binary_operand (FILE *out, tree node)
{
  if (!node || node == error_mark_node || is_simple_operand (node))
    {
      emit_tree (out, node);
      return;
    }

  enum tree_code child_code = TREE_CODE (node);
  int child_prio = op_priority (child_code);

  /* 高优先级表达式（MEM_REF/ARRAY_REF/INDIRECT_REF/CONVERT_EXPR 等，
     emit_tree 输出形式自带保护或优先级足够高），不需额外括号  */
  if (child_prio >= 14)
    {
      emit_tree (out, node);
      return;
    }

  /* child 是 binary/ternary expr（优先级 3..13），
     根据 parent 优先级判断是否需要括号  */
  int parent_prio = g_parent_op_prio;
  bool need_parens;
  if (child_prio > parent_prio)
    need_parens = false;
  else if (child_prio < parent_prio)
    need_parens = true;
  else
    {
      /* 同优先级：左结合规则  */
      if (!g_parent_is_rhs)
	need_parens = false;
      else if (is_commutative_code (g_parent_op_code))
	need_parens = false;
      else
	need_parens = true;
    }

  if (need_parens)
    emit_tree (out, node);	/* emit_tree(binary) 自带外层括号  */
  else
    {
      /* 通知 emit_tree(binary) 不加自己的外层括号。
	 注意：emit_tree(binary) 内部会重置并恢复 g_skip_outer_parens，
	 所以这里必须 save/restore 而非简单 ++/--。  */
      int saved_skip = g_skip_outer_parens;
      g_skip_outer_parens = saved_skip + 1;
      emit_tree (out, node);
      g_skip_outer_parens = saved_skip;
    }
}

/* 判断 MEM_REF/POINTER_PLUS_EXPR 的 base 是否需要先取地址。
   GIMPLE 中 MEM_REF(base, off) 语义为 *((T*)((char*)base + off))，
   base 应为指针。但 base 可能是引用类型或值类型表达式，
   C++ 不允许 (char*)value（值类型/引用不能 reinterpret_cast 到指针）。
   此时需先取地址：(char*)&(base)。
   只有 POINTER_TYPE（指针）和 ARRAY_TYPE（数组，可隐式转指针）可以直接 cast。
   REFERENCE_TYPE 虽然底层是指针，但 C++ 语义上是别名，不能 cast 到 char*。  */
static bool
tree_base_needs_addr (tree base)
{
  if (!base) return false;
  /* 规范化 SSA_NAME：跟随拷贝链到终点。
     IPA-SRA 后，MEM_REF 的 base 可能是某个拷贝 SSA_NAME（如 ssa_5 = ssa_default_def），
     其类型已被 IPA-SRA 改为 POINTER_TYPE，但 emit_ssa_name 会规范化并输出
     默认定义关联的 _DECL 名（如 ISRA_1351）。emitter 输出参数声明用 _DECL 类型
     （REFERENCE_TYPE → T&），所以判断取地址必须用规范化后的 _DECL 类型。  */
  if (TREE_CODE (base) == SSA_NAME)
    base = ssa_canonical (base);
  tree bt = TREE_TYPE (base);
  if (!bt) return false;
  /* DEBUG: 调试 MEM_REF base 取地址判断  */
  static int g_memref_debug_depth = 0;
  bool memref_debug = (getenv ("GTP_DEBUG_MEMREF") && g_memref_debug_depth == 0);
  if (memref_debug)
    {
      g_memref_debug_depth = 1;
      bool result = tree_base_needs_addr (base);
      g_memref_debug_depth = 0;
      fprintf (stderr, "[MEMREF] base_code=%s type_code=%s",
	       get_tree_code_name (TREE_CODE (base)),
	       bt ? get_tree_code_name (TREE_CODE (bt)) : "(null)");
      if (TREE_CODE (base) == SSA_NAME)
	{
	  tree sv = SSA_NAME_VAR (base);
	  fprintf (stderr, " default_def=%d var_code=%s ver=%u",
		   SSA_NAME_IS_DEFAULT_DEF (base),
		   sv ? get_tree_code_name (TREE_CODE (sv)) : "(null)",
		   SSA_NAME_VERSION (base));
	  if (sv && DECL_NAME (sv)
	      && IDENTIFIER_POINTER (DECL_NAME (sv)))
	    fprintf (stderr, " var_name=%s var_type=%s",
		     IDENTIFIER_POINTER (DECL_NAME (sv)),
		     TREE_TYPE (sv)
		       ? get_tree_code_name (TREE_CODE (TREE_TYPE (sv)))
		       : "(null)");
	}
      fprintf (stderr, " needs_addr=%d\n", (int) result);
    }
  /* 默认定义 SSA_NAME：使用关联 _DECL 的类型判断。
     IPA-SRA 后 SSA_NAME 类型可能从 REFERENCE_TYPE 变为 POINTER_TYPE，
     但 emitter 输出参数声明时用 _DECL 的类型（REFERENCE_TYPE → T&），
     所以必须用 _DECL 类型才能匹配 C++ 中的实际类型。
     但若 SSA 名本身类型是 POINTER_TYPE/ARRAY_TYPE（如 RVO 隐式指针），
     emitter 在 SSA 预声明时输出 T*，应直接 cast 不取地址。
     RESULT_DECL/VAR_DECL 的 REFERENCE_TYPE 默认定义（如 IPA-SRA 后的
     返回值隐式指针）：emitter 在 SSA 预声明中用 emit_pointer_type 输出为 T*，
     C++ 中是指针变量，不需取地址。只有 PARM_DECL 的 REFERENCE_TYPE
     才是真正的引用参数（T&），需要取地址。  */
  if (TREE_CODE (base) == SSA_NAME
      && SSA_NAME_IS_DEFAULT_DEF (base))
    {
      /* 先检查 SSA 名本身的类型：T* 不取地址  */
      tree ssa_type = TREE_TYPE (base);
      if (ssa_type
	  && (TREE_CODE (ssa_type) == POINTER_TYPE
	      || TREE_CODE (ssa_type) == ARRAY_TYPE))
	return false;
      tree var = SSA_NAME_VAR (base);
      if (var && TREE_TYPE (var))
	bt = TREE_TYPE (var);
      /* 用 _DECL 类型判断：
	 POINTER_TYPE/ARRAY_TYPE → T* → 不取地址
	 REFERENCE_TYPE:
	   - PARM_DECL → T& 参数 → 取地址
	   - RESULT_DECL/VAR_DECL → T* (SSA 预声明转为指针) → 不取地址
	 其他值类型 → 取地址  */
      if (TREE_CODE (bt) == POINTER_TYPE || TREE_CODE (bt) == ARRAY_TYPE)
	return false;
      if (TREE_CODE (bt) == REFERENCE_TYPE
	  && var && TREE_CODE (var) != PARM_DECL)
	return false;
      return true;
    }
  /* 指针/数组可以直接 cast 到 char*  */
  if (TREE_CODE (bt) == POINTER_TYPE || TREE_CODE (bt) == ARRAY_TYPE)
    return false;
  /* REFERENCE_TYPE 的非默认定义 SSA_NAME：emitter 在函数体开头声明为 T*
     （见 emit_function 中的 SSA_NAME 声明逻辑，行 ~6215 emit_pointer_type），
     C++ 中是 T* 变量，可直接 cast 到 char*。若取地址会变成 &(ssa_name)，
     MEM_REF 解引用时读到的是 SSA_NAME 本身的值（指针值），而非 SSA_NAME
     指向的值，导致 PHI 指针解引用错误（如 _M_check_len 中的 phi_1）。  */
  if (TREE_CODE (bt) == REFERENCE_TYPE
      && TREE_CODE (base) == SSA_NAME)
    return false;
  /* 其他值类型（含 PARM_DECL/VAR_DECL/RESULT_DECL 的 REFERENCE_TYPE）
     在 C++ 中是 T& 或 T，不能 cast 到 char*，需要取地址  */
  return true;
}

/* 判断 node 是否为 C++ lvalue（可取地址）。
   用于 VIEW_CONVERT_EXPR 等"先取地址再解引用"模式：
   若 operand 是 rvalue（如算术表达式 t_8 + 0），
   则 &(...) 非法，需走 std::bit_cast 路径。
   参考 GCC 前端 c-typeck.c 的 lvalue_p 实现（仅覆盖 GIMPLE 常见形式）。  */
static bool
cpp_lvalue_p (tree node)
{
  if (!node || node == error_mark_node)
    return false;
  enum tree_code c = TREE_CODE (node);
  switch (c)
    {
    case SSA_NAME:
    case VAR_DECL:
    case PARM_DECL:
    case RESULT_DECL:
    case STRING_CST:
    case COMPOUND_LITERAL_EXPR:
    case INDIRECT_REF:
    case ARRAY_REF:
    case ARRAY_RANGE_REF:
    case MEM_REF:
    case TARGET_MEM_REF:
    case BIT_FIELD_REF:
    case COMPONENT_REF:
      return true;
    case REALPART_EXPR:
    case IMAGPART_EXPR:
    case PAREN_EXPR:
      return cpp_lvalue_p (TREE_OPERAND (node, 0));
    default:
      return false;
    }
}

/* 输出 MEM_REF/POINTER_PLUS_EXPR 的 base，需要时加 & 取地址  */
static void
emit_mem_ref_base (FILE *out, tree base)
{
  /* DEBUG: 打印 base 信息  */
  if (getenv ("GTP_DEBUG_MEMREF3"))
    {
      fprintf (stderr, "[MEMREF3] base_code=%s",
	       get_tree_code_name (TREE_CODE (base)));
      tree bt = TREE_TYPE (base);
      fprintf (stderr, " type_code=%s",
	       bt ? get_tree_code_name (TREE_CODE (bt)) : "(null)");
      if (TREE_CODE (base) == SSA_NAME)
	{
	  tree sv = SSA_NAME_VAR (base);
	  fprintf (stderr, " default_def=%d var_code=%s",
		   SSA_NAME_IS_DEFAULT_DEF (base),
		   sv ? get_tree_code_name (TREE_CODE (sv)) : "(null)");
	  if (sv && DECL_NAME (sv) && IDENTIFIER_POINTER (DECL_NAME (sv)))
	    fprintf (stderr, " var_name=%s",
		     IDENTIFIER_POINTER (DECL_NAME (sv)));
	}
      else if (DECL_NAME (base) && IDENTIFIER_POINTER (DECL_NAME (base)))
	fprintf (stderr, " decl_name=%s",
		 IDENTIFIER_POINTER (DECL_NAME (base)));
      fprintf (stderr, "\n");
    }
  if (tree_base_needs_addr (base))
    {
      /* 偏执括号：& 后跟简单标识符（VAR_DECL/PARM_DECL/SSA_NAME/RESULT_DECL 等）
	 不需括号。& 是一元运算符，优先级高于任何二元运算符，&other 等价于 &(other)。
	 仅当 base 是复杂表达式（含二元运算/cast 等）时才需 &(...) 括号保护。  */
      enum tree_code bc = TREE_CODE (base);
      bool simple_base = (bc == VAR_DECL || bc == PARM_DECL
			  || bc == SSA_NAME || bc == RESULT_DECL
			  || bc == CONST_DECL || bc == FUNCTION_DECL);
      if (simple_base)
	{
	  fprintf (out, "&");
	  emit_tree (out, base);
	}
      else
	{
	  fprintf (out, "&(");
	  emit_tree (out, base);
	  fprintf (out, ")");
	}
    }
  else
    emit_binary_operand (out, base);
}

/* 输出指针类型（T*）。若 type 是 REFERENCE_TYPE（T&），转为对应的指针类型 T*。
   GIMPLE 中 POINTER_PLUS_EXPR 的 lhs 类型可能是引用类型（POINTER_TYPE_P 包含
   REFERENCE_TYPE），但 C++ 中 (T&)(prvalue) 是非法 cast，必须用 T*。
   若 type 是 ARRAY_TYPE（T [N]），输出 T (*)[N]（指向数组的指针），
   不能输出 T [N]*（非法 C++ 语法）  */
static void
emit_pointer_type (FILE *out, tree type)
{
  if (!type || type == error_mark_node)
    {
      fprintf (out, "void*");
      return;
    }
  enum tree_code tc = TREE_CODE (type);
  if (tc == REFERENCE_TYPE)
    {
      /* T& → T*（去掉引用，加 *）  */
      emit_type (out, TREE_TYPE (type));
      fprintf (out, "*");
    }
  else if (tc == ARRAY_TYPE)
    {
      /* T[N] → T (*)[N]（指向数组的指针，支持多维）  */
      tree elem = TREE_TYPE (type);
      emit_type (out, elem);
      fprintf (out, " (*)");
      tree arr = type;
      while (TREE_CODE (arr) == ARRAY_TYPE)
	{
	  tree dom = TYPE_DOMAIN (arr);
	  if (dom && TYPE_MAX_VALUE (dom)
	      && TREE_CODE (TYPE_MAX_VALUE (dom)) == INTEGER_CST)
	    {
	      unsigned HOST_WIDE_INT sz = tree_to_uhwi (TYPE_MAX_VALUE (dom)) + 1;
	      tree mn = TYPE_MIN_VALUE (dom);
	      if (mn && TREE_CODE (mn) == INTEGER_CST
		  && tree_to_uhwi (mn) != 0)
		sz -= tree_to_uhwi (mn);
	      fprintf (out, " [%" PRIu64 "]", (uint64_t) sz);
	    }
	  else
	    fprintf (out, " []");
	  arr = TREE_TYPE (arr);
	}
    }
  else if (tc == POINTER_TYPE)
    {
      /* T* → T*（已经是指针，emit_type 的 POINTER_TYPE 分支输出 T*）  */
      emit_type (out, type);
    }
  else
    {
      /* T → T*（普通类型加 *）  */
      emit_type (out, type);
      fprintf (out, "*");
    }
}

/* ------------------------------------------------------------------ */
/* tree 表达式输出                                                     */
/* ------------------------------------------------------------------ */

/* 返回运算符优先级（保留给将来使用，目前 emit_tree 全程加括号）  */
static int
op_priority (enum tree_code code)
{
  switch (code)
    {
    case INTEGER_CST:
    case REAL_CST:
    case STRING_CST:
    case SSA_NAME:
    case VAR_DECL:
    case PARM_DECL:
    case RESULT_DECL:
    case FIELD_DECL:
    case CONST_DECL:
    case FUNCTION_DECL:
    case LABEL_DECL:
    case ARRAY_REF:
    case COMPONENT_REF:
    case BIT_FIELD_REF:
    case INDIRECT_REF:
    case MEM_REF:
    case TARGET_MEM_REF:
      return 15;
    case ADDR_EXPR:
    case CONVERT_EXPR:
    case NOP_EXPR:
    case FLOAT_EXPR:
    case FIX_TRUNC_EXPR:
    case NEGATE_EXPR:
    case BIT_NOT_EXPR:
    case TRUTH_NOT_EXPR:
    case ABS_EXPR:
    case ABSU_EXPR:
    case CONSTRUCTOR:
    case REALPART_EXPR:
    case IMAGPART_EXPR:
    case PAREN_EXPR:
    case VIEW_CONVERT_EXPR:
      return 14;
    case MULT_EXPR:
    case TRUNC_DIV_EXPR:
    case CEIL_DIV_EXPR:
    case FLOOR_DIV_EXPR:
    case ROUND_DIV_EXPR:
    case RDIV_EXPR:
    case TRUNC_MOD_EXPR:
    case CEIL_MOD_EXPR:
    case FLOOR_MOD_EXPR:
    case ROUND_MOD_EXPR:
    case EXACT_DIV_EXPR:
    case POINTER_PLUS_EXPR:
    case POINTER_DIFF_EXPR:
      return 13;
    case PLUS_EXPR:
    case MINUS_EXPR:
      return 12;
    case LSHIFT_EXPR:
    case RSHIFT_EXPR:
    case LROTATE_EXPR:
    case RROTATE_EXPR:
      return 11;
    case LT_EXPR:
    case LE_EXPR:
    case GT_EXPR:
    case GE_EXPR:
      return 10;
    case EQ_EXPR:
    case NE_EXPR:
      return 9;
    case BIT_AND_EXPR:
      return 8;
    case BIT_XOR_EXPR:
    case TRUTH_XOR_EXPR:
      return 7;
    case BIT_IOR_EXPR:
      return 6;
    case TRUTH_AND_EXPR:
    case TRUTH_ANDIF_EXPR:
      return 5;
    case TRUTH_OR_EXPR:
    case TRUTH_ORIF_EXPR:
      return 4;
    case COND_EXPR:
    case VEC_COND_EXPR:
      return 3;
    case MODIFY_EXPR:
    case INIT_EXPR:
      return 2;
    default:
      return 0;
    }
}

/* 尝试识别数组访问模式并输出 (arr)[idx]。
   识别链（GIMPLE SSA 形式）:
     MEM_REF(ptr_ssa, 0)
       ptr_ssa 定义 = gassign(POINTER_PLUS_EXPR, arr, off)
       off = MULT_EXPR(idx, sizeof_const) 或 off 是可内联 SSA 名其定义为此
   
   所有穿透的 SSA 名必须是可内联的（单次使用），否则不能穿透。
   识别成功输出并返回 true，失败返回 false。  */
static bool
try_emit_array_access (FILE *out, tree mem_ref)
{
  if (!mem_ref || TREE_CODE (mem_ref) != MEM_REF)
    return false;

  tree base = TREE_OPERAND (mem_ref, 0);
  tree off = TREE_OPERAND (mem_ref, 1);
  tree elem_type = TREE_TYPE (mem_ref);

  /* off 必须是常量 0  */
  if (!off || TREE_CODE (off) != INTEGER_CST)
    return false;
  if (wi::to_widest (off) != 0)
    return false;

  /* base 必须是可内联 SSA 名，其定义是 POINTER_PLUS_EXPR  */
  if (!base || TREE_CODE (base) != SSA_NAME)
    return false;
  if (!ssa_is_inlined (base))
    return false;

  gimple *base_def = SSA_NAME_DEF_STMT (base);
  gassign *ptr_assign = dyn_cast <gassign *> (base_def);
  if (!ptr_assign)
    return false;
  if (gimple_assign_rhs_code (ptr_assign) != POINTER_PLUS_EXPR)
    return false;

  tree arr = gimple_assign_rhs1 (ptr_assign);
  tree offset = gimple_assign_rhs2 (ptr_assign);

  /* 计算 sizeof(elem_type)  */
  if (!elem_type || elem_type == error_mark_node)
    return false;
  tree size_unit = TYPE_SIZE_UNIT (elem_type);
  if (!size_unit || TREE_CODE (size_unit) != INTEGER_CST)
    return false;
  unsigned HOST_WIDE_INT elem_size = tree_to_uhwi (size_unit);
  if (elem_size == 0)
    return false;

  /* 从 offset 提取 idx:
     - offset 可能直接是 MULT_EXPR
     - offset 可能是可内联 SSA 名，其定义是 MULT_EXPR
     - elem_size==1 时 offset 本身就是 idx  */
  tree idx = NULL;
  if (offset && TREE_CODE (offset) == SSA_NAME && ssa_is_inlined (offset))
    {
      /* offset 是可内联 SSA 名，穿透到其定义  */
      gimple *odef = SSA_NAME_DEF_STMT (offset);
      gassign *oassign = dyn_cast <gassign *> (odef);
      if (oassign && gimple_assign_rhs_code (oassign) == MULT_EXPR)
	{
	  tree op1 = gimple_assign_rhs1 (oassign);
	  tree op2 = gimple_assign_rhs2 (oassign);
	  if (op2 && TREE_CODE (op2) == INTEGER_CST
	      && tree_to_uhwi (op2) == elem_size)
	    idx = op1;
	  else if (op1 && TREE_CODE (op1) == INTEGER_CST
		   && tree_to_uhwi (op1) == elem_size)
	    idx = op2;
	}
    }
  else if (offset && TREE_CODE (offset) == MULT_EXPR)
    {
      tree op1 = TREE_OPERAND (offset, 0);
      tree op2 = TREE_OPERAND (offset, 1);
      if (op2 && TREE_CODE (op2) == INTEGER_CST
	  && tree_to_uhwi (op2) == elem_size)
	idx = op1;
      else if (op1 && TREE_CODE (op1) == INTEGER_CST
	       && tree_to_uhwi (op1) == elem_size)
	idx = op2;
    }
  else if (offset && elem_size == 1)
    idx = offset;

  if (!idx)
    return false;

  /* 输出 arr[idx]：简单数组名（VAR_DECL/SSA_NAME/PARM_DECL）不加括号，
     复杂表达式（如指针运算结果）保留括号保护优先级。  */
  if (is_simple_operand (arr))
    emit_tree (out, arr);
  else
    {
      fprintf (out, "(");
      emit_tree (out, arr);
      fprintf (out, ")");
    }
  fprintf (out, "[");
  emit_tree (out, idx);
  fprintf (out, "]");
  return true;
}

/* 输出 tree 表达式 node。
   所有子表达式都加括号确保正确性。  */
static void
emit_tree (FILE *out, tree node)
{
  if (node == NULL_TREE)
    {
      fprintf (out, "/* null */");
      return;
    }

  switch (TREE_CODE (node))
    {
    case INTEGER_CST:
      {
	tree ntype = TREE_TYPE (node);
	signop sgn = TYPE_SIGN (ntype);
	/* BOOLEAN_TYPE 特殊处理：bool 只有 0/1 两个值，
	   直接输出 false/true，避免 1-bit prec 下被误判为负数
	   导致输出 (bool)(--1) 这种非法形式。  */
	if (ntype && TREE_CODE (ntype) == BOOLEAN_TYPE)
	  {
	    if (integer_zerop (node))
	      fprintf (out, "false");
	    else
	      fprintf (out, "true");
	    break;
	  }
	/* 无符号类型的大值（最高位为1）：输出 (T)(-N) 形式，
	   避免 0xfffffffffffffffc 这样的不友好表示。
	   注意：排除 prec<=1 的小类型（如 1-bit bool），避免误判。  */
	if (sgn == UNSIGNED
	    && ntype != NULL_TREE
	    && TYPE_PRECISION (ntype) > 1
	    && TYPE_PRECISION (ntype) <= HOST_BITS_PER_WIDE_INT)
	  {
	    unsigned prec = TYPE_PRECISION (ntype);
	    wide_int v = wi::to_wide (node, prec);
	    if (wi::neg_p (v, SIGNED))
	      {
		fprintf (out, "(");
		emit_type (out, ntype);
		fprintf (out, ")(-");
		wide_int neg = -v;
		print_dec (neg, out, SIGNED);
		fprintf (out, ")");
		break;
	      }
	  }
	widest_int wi = wi::to_widest (node);
	print_dec (wi, out, sgn);
	/* 无符号字面量加 U 后缀，避免被 C++ 推断为 signed long，
	   导致 std::min(uint, long) 等模板类型不匹配。
	   U 后缀在所有 C++ 上下文均合法。  */
	if (sgn == UNSIGNED)
	  fprintf (out, "U");
	break;
      }

    case REAL_CST:
      {
	char buf[256];
	REAL_VALUE_TYPE r = TREE_REAL_CST (node);
	real_to_decimal (buf, &r, sizeof (buf), 0, 1);
	fprintf (out, "%s", buf);
	tree rt = TREE_TYPE (node);
	if (rt && TYPE_PRECISION (rt) == FLOAT_TYPE_SIZE)
	  fprintf (out, "f");
	else if (rt && TYPE_PRECISION (rt) == LONG_DOUBLE_TYPE_SIZE)
	  fprintf (out, "L");
	break;
      }

    case FIXED_CST:
      fprintf (out, "/* fixed */ 0");
      break;

    case VECTOR_CST:
      {
	/* 向量常量：输出为复合字面量 (ELEM_TYPE __attribute__((vector_size(N))) ){e0,e1,...}
	   C++ 中 vector 类型不能用 {e0,e1} 直接初始化，必须显式 cast。
	   复合字面量是 GCC 扩展（gnu++ 模式可用）。  */
	tree vt = TREE_TYPE (node);
	tree elem = TREE_TYPE (vt);
	unsigned HOST_WIDE_INT bytes = TREE_INT_CST_LOW (TYPE_SIZE_UNIT (vt));
	fprintf (out, "(");
	emit_type (out, elem);
	fprintf (out, " __attribute__((vector_size(%llu))) ){",
		 (unsigned long long) bytes);
	unsigned n = VECTOR_CST_NELTS (node).to_constant ();
	for (unsigned i = 0; i < n; ++i)
	  {
	    if (i) fprintf (out, ", ");
	    emit_tree (out, VECTOR_CST_ELT (node, i));
	  }
	fprintf (out, "}");
	break;
      }

    case STRING_CST:
      {
	const char *s = TREE_STRING_POINTER (node);
	size_t len = TREE_STRING_LENGTH (node);
	/* 去掉末尾的 null 终止符（C++ 字符串字面量自动 null 终止），
	   避免 \x00 污染输出。  */
	while (len > 0 && s[len - 1] == '\0')
	  --len;
	fprintf (out, "\"");
	for (size_t i = 0; i < len; ++i)
	  {
	    unsigned char c = (unsigned char) s[i];
	    if (c == '"' || c == '\\')
	      fprintf (out, "\\%c", c);
	    else if (c == '\n')
	      fprintf (out, "\\n");
	    else if (c == '\t')
	      fprintf (out, "\\t");
	    else if (c == '\r')
	      fprintf (out, "\\r");
	    else if (c == '\0')
	      fprintf (out, "\\0");
	    else if (c >= 0x20 && c < 0x7f)
	      fputc (c, out);
	    else
	      fprintf (out, "\\x%02x", c);
	  }
	fprintf (out, "\"");
	break;
      }

    case SSA_NAME:
      emit_ssa_name (out, node);
      break;

    case VAR_DECL:
    case PARM_DECL:
    case RESULT_DECL:
    case CONST_DECL:
    case FUNCTION_DECL:
    case TYPE_DECL:
      emit_decl_name (out, node);
      break;

    case LABEL_DECL:
      emit_label_name (out, node);
      break;

    case FIELD_DECL:
      /* 用 emit_decl_name 输出字段名，匿名字段输出 _anon_<ptr>
	 与 emit_type_definition 保持一致  */
      emit_decl_name (out, node);
      break;

    case ADDR_EXPR:
      {
	/* ADDR_EXPR(STRING_CST)：字符串字面量本身可隐式转 const char*，
	   不能再对字符串字面量取地址（C++ 不允许 &("...")）。  */
	tree op0 = TREE_OPERAND (node, 0);
	if (op0 && TREE_CODE (op0) == STRING_CST)
	  {
	    emit_tree (out, op0);
	    break;
	  }
	/* ADDR_EXPR(VAR_DECL 数组)：&a 的 TREE_TYPE 是 T(*)[N]，
	   但函数参数通常需要 T*。数组名 a 本身可隐式转 T*（首元素指针），
	   且避免输出非法类型名 T[N]*。故直接输出数组名。  */
	if (op0 && TREE_CODE (op0) == VAR_DECL
	    && TREE_TYPE (op0)
	    && TREE_CODE (TREE_TYPE (op0)) == ARRAY_TYPE)
	  {
	    emit_decl_name (out, op0);
	    break;
	  }
	/* ADDR_EXPR(FUNCTION_DECL)：函数名隐式转函数指针（function-to-pointer
	   decay），无需 & 也无需 cast。emit_type 对 FUNCTION_TYPE 固定输出
	   "ret (*)(...)"（变参），cast 会产生不兼容类型转换错误。  */
	if (op0 && TREE_CODE (op0) == FUNCTION_DECL)
	  {
	    emit_decl_name (out, op0);
	    break;
	  }
	/* 其他 ADDR_EXPR：TREE_TYPE 是普通指针类型，强转避免类型不匹配。
	   & 取地址优先级高，无需外层括号保护。  */
	tree ptr_type = TREE_TYPE (node);
	/* 若 ADDR_EXPR 的类型是 REFERENCE_TYPE，说明 GIMPLE 中是用 &var 把 lvalue
	   转成引用（GIMPLE 中引用=指针）。C++ 中 lvalue 可直接绑定到引用，
	   无需 & 也无需 cast，直接输出操作数。  */
	if (ptr_type && TREE_CODE (ptr_type) == REFERENCE_TYPE)
	  {
	    if (is_simple_operand (op0))
	      emit_tree (out, op0);
	    else
	      {
		fprintf (out, "(");
		emit_tree (out, op0);
		fprintf (out, ")");
	      }
	    break;
	  }
	if (ptr_type == NULL_TREE || ptr_type == error_mark_node
	    || !POINTER_TYPE_P (ptr_type)
	    || (TREE_TYPE (ptr_type)
		&& TREE_CODE (TREE_TYPE (ptr_type)) == ARRAY_TYPE))
	  {
	    /* 退化或指向数组的指针：直接输出 &expr  */
	    fprintf (out, "&");
	    if (is_simple_operand (op0))
	      emit_tree (out, op0);
	    else
	      {
		fprintf (out, "(");
		emit_tree (out, op0);
		fprintf (out, ")");
	      }
	  }
	else
	  {
	    /* (T*)&expr：类型转换 + 取地址  */
	    fprintf (out, "(");
	    emit_type (out, ptr_type);
	    fprintf (out, ")&");
	    if (is_simple_operand (op0))
	      emit_tree (out, op0);
	    else
	      {
		fprintf (out, "(");
		emit_tree (out, op0);
		fprintf (out, ")");
	      }
	  }
	break;
      }

    case INDIRECT_REF:
      /* *ptr：操作数是简单表达式时不加内层括号（* 优先级高于二元运算）  */
      fprintf (out, "*");
      if (is_simple_operand (TREE_OPERAND (node, 0)))
	emit_tree (out, TREE_OPERAND (node, 0));
      else
	{
	  fprintf (out, "(");
	  emit_tree (out, TREE_OPERAND (node, 0));
	  fprintf (out, ")");
	}
      break;

    case MEM_REF:
      {
	/* MEM_REF: *(T*)(base + offset_bytes). 第二操作数是字节偏移常量。
	   T = TREE_TYPE(node) 是解引用后的元素类型。
	   优先尝试识别为数组访问 base[idx]，识别失败回退到默认输出。  */

	tree mr_base = TREE_OPERAND (node, 0);
	tree mr_off = TREE_OPERAND (node, 1);
	tree mr_elem = TREE_TYPE (node);
	if (mr_elem && TREE_CODE (mr_elem) == REFERENCE_TYPE)
	  mr_elem = TREE_TYPE (mr_elem);

	/* vector MEM_REF 加载路径拦截：用 __builtin_memcpy 替代指针解引用。
	   GCC 后端对 *(T __attribute__((vector_size(N)))*)ptr 编译为
	   movdqa/movaps (要求对齐),但原始代码用 _mm_loadu_si128 (movdqu,
	   无对齐要求)。aligned(1) 属性被 GCC 忽略,只能用 memcpy 规避。
	   输出 lambda 包装的 memcpy 加载,返回 vector 值。
	   注意:此分支仅适用于 rvalue 上下文。LHS 上下文由 emit_gimple_assign
	   和 emit_gimple_call 中的拦截处理。  */
	if (mr_elem && TREE_CODE (mr_elem) == VECTOR_TYPE)
	  {
	    fprintf (out, "[&](){ ");
	    emit_type (out, mr_elem);
	    fprintf (out, " __gcm_v; __builtin_memcpy(&__gcm_v, ");
	    if (mr_off && TREE_CODE (mr_off) == INTEGER_CST
		&& wi::to_widest (mr_off) != 0)
	      {
		fprintf (out, "((char*)");
		emit_mem_ref_base (out, mr_base);
		fprintf (out, " + ");
		wide_int wo = wi::to_wide (mr_off);
		print_dec (wo, out, SIGNED);
		fprintf (out, ")");
	      }
	    else
	      {
		fprintf (out, "(char*)");
		emit_mem_ref_base (out, mr_base);
	      }
	    fprintf (out, ", sizeof(__gcm_v)); return __gcm_v; }()");
	    break;
	  }

	if (try_emit_array_access (out, node))
	  break;

	tree base = TREE_OPERAND (node, 0);
	tree off = TREE_OPERAND (node, 1);
	tree elem_type = TREE_TYPE (node);
	if (elem_type == NULL_TREE || elem_type == error_mark_node)
	  elem_type = integer_type_node;
	/* MEM_REF 的结果类型不应是引用，但某些情况下 elem_type 是 T&。
	   去掉引用，用 T 代替，避免 emit_type 输出 T& 导致 *(T&*) 非法  */
	if (TREE_CODE (elem_type) == REFERENCE_TYPE)
	  elem_type = TREE_TYPE (elem_type);

	/* 优化：off==0 且 base 是已内联 SSA 名，其定义是 POINTER_PLUS_EXPR。
	   POINTER_PLUS_EXPR 已输出 (T*)((char*)ptr + off)，MEM_REF 只需加 * 前缀。
	   避免多余的 *(T*)(char*)((T*)((char*)ptr + off)) 嵌套。  */
	if (off && TREE_CODE (off) == INTEGER_CST
	    && wi::to_widest (off) == 0
	    && base && TREE_CODE (base) == SSA_NAME
	    && ssa_is_inlined (base))
	  {
	    gimple *base_def = SSA_NAME_DEF_STMT (base);
	    gassign *ptr_assign = dyn_cast <gassign *> (base_def);
	    if (ptr_assign
		&& gimple_assign_rhs_code (ptr_assign) == POINTER_PLUS_EXPR)
	      {
		/* 验证类型匹配：POINTER_PLUS_EXPR 的 lhs 类型指向的类型 == elem_type  */
		tree ptr_lhs = gimple_assign_lhs (ptr_assign);
		tree ptr_res_type = TREE_TYPE (ptr_lhs);
		tree ptr_elem = (ptr_res_type && POINTER_TYPE_P (ptr_res_type))
				  ? TREE_TYPE (ptr_res_type) : NULL_TREE;
		if (ptr_elem && types_compatible_p (ptr_elem, elem_type))
		  {
		    /* 直接输出 *(POINTER_PLUS_EXPR)，无外层括号。
		       POINTER_PLUS_EXPR 输出 (T*)((char*)ptr + off)，* 前缀使其解引用。
		       * 解引用优先级高于二元运算，无需外层括号保护。  */
		    fprintf (out, "*");
		    emit_binary_rhs (out, ptr_assign);
		    break;
		  }
	      }
	  }

	/* *(T*)((char*)base + offset)：* 解引用优先级高，无需外层括号。
	   用 emit_pointer_type 处理 ARRAY_TYPE（T [N] → T (*)[N]）
	   和 REFERENCE_TYPE（T& → T*）。
	   emit_pointer_type 输出完整指针类型（带 *），所以这里不额外加 *。
	   但当 elem_type 本身是指针类型 (U*) 时，emit_pointer_type 的
	   POINTER_TYPE 分支会原样输出 U*，导致 *(U*)(...) 错误地解引用
	   出 U 值而非 U* 值。正确应为 *(U**)(...) —— 即用 U** 转换 base
	   再解引用得到 U* 值。  */
	fprintf (out, "*(");
	if (elem_type != NULL_TREE
	    && TREE_CODE (elem_type) == POINTER_TYPE)
	  {
	    /* elem_type = U*，需要输出 U**（指向 U* 的指针）  */
	    emit_type (out, elem_type);
	    fprintf (out, "*");
	  }
	else
	  emit_pointer_type (out, elem_type);
	fprintf (out, ")");
	if (off && TREE_CODE (off) == INTEGER_CST
	    && wi::to_widest (off) != 0)
	  {
	    /* off!=0: ((char*)base + offset)
	   括号匹配: ( (char*) base + off )
	   外层 ( ... ) 分组 + 运算, (char*) 是 cast
	   base 可能是值类型，emit_mem_ref_base 会自动加 &  */
	fprintf (out, "((char*)");
	emit_mem_ref_base (out, base);
	fprintf (out, " + ");
	wide_int wo = wi::to_wide (off);
	print_dec (wo, out, SIGNED);
	fprintf (out, ")");
	  }
	else
	  {
	    /* off==0 保守优化：*(T*)base
	       原输出 *(T*)(char*)base 中 (char*) 是冗余中间转换：
	       (T*)(char*)X 和 (T*)X 在 C++ 中都是 reinterpret_cast，语义等价。
	       省 7 字节/处。emit_mem_ref_base 自动处理取地址与括号保护。  */
	    emit_mem_ref_base (out, base);
	  }
	break;
      }

    case ARRAY_REF:
      /* arr[idx]：简单操作数（VAR_DECL/SSA_NAME/PARM_DECL/常量等）不加括号。
	 ARRAY_REF/COMPONENT_REF 自身也不加括号（后缀运算符左结合，a[i][j] / a[i].b / a.b[i] 安全）。
	 但 MEM_REF/INDIRECT_REF 等含 cast 或前缀 * 的表达式必须加括号，
	 否则 [idx] 会抢先绑定到内层（如 *(T*)(char*)base[idx] 会被解析为
	 *((T*)(char*)(base[idx]))）。  */
      {
	tree arr = TREE_OPERAND (node, 0);
	enum tree_code ac = TREE_CODE (arr);
	bool simple_arr = (ac == VAR_DECL || ac == SSA_NAME
			   || ac == PARM_DECL || ac == RESULT_DECL
			   || ac == CONST_DECL || ac == FUNCTION_DECL
			   || ac == INTEGER_CST || ac == REAL_CST
			   || ac == STRING_CST
			   || ac == ARRAY_REF || ac == COMPONENT_REF);
	if (simple_arr)
	  emit_tree (out, arr);
	else
	  {
	    fprintf (out, "(");
	    emit_tree (out, arr);
	    fprintf (out, ")");
	  }
	fprintf (out, "[");
	emit_tree (out, TREE_OPERAND (node, 1));
	fprintf (out, "]");
	break;
      }

    case ARRAY_RANGE_REF:
      {
	tree arr = TREE_OPERAND (node, 0);
	enum tree_code ac = TREE_CODE (arr);
	bool simple_arr = (ac == VAR_DECL || ac == SSA_NAME
			   || ac == PARM_DECL || ac == RESULT_DECL
			   || ac == CONST_DECL || ac == FUNCTION_DECL
			   || ac == INTEGER_CST || ac == REAL_CST
			   || ac == STRING_CST
			   || ac == ARRAY_REF || ac == COMPONENT_REF);
	if (simple_arr)
	  emit_tree (out, arr);
	else
	  {
	    fprintf (out, "(");
	    emit_tree (out, arr);
	    fprintf (out, ")");
	  }
	fprintf (out, "[");
	emit_tree (out, TREE_OPERAND (node, 1));
	fprintf (out, "]");
	break;
      }

    case COMPONENT_REF:
      {
	tree obj = TREE_OPERAND (node, 0);
	tree field = TREE_OPERAND (node, 1);
	/* obj.field / obj->field：简单变量（VAR_DECL/SSA_NAME/PARM_DECL 等）不加括号。
	   COMPONENT_REF/ARRAY_REF 自身也不加括号（后缀运算符左结合，a.b.c / a.b[i] / a[i].b 安全）。
	   ADDR_EXPR/MEM_REF/INDIRECT_REF 等输出可能包含 cast 或前缀 *，
	   cast 优先级低于 -> / . ，不加括号会导致 (char*)base->field
	   被解析为 (char*)(base->field) 。  */
	enum tree_code oc = TREE_CODE (obj);
	bool simple_obj = (oc == VAR_DECL || oc == SSA_NAME
			   || oc == PARM_DECL || oc == RESULT_DECL
			   || oc == CONST_DECL || oc == FUNCTION_DECL
			   || oc == INTEGER_CST || oc == REAL_CST
			   || oc == STRING_CST
			   || oc == ARRAY_REF || oc == COMPONENT_REF);
	if (simple_obj)
	  emit_tree (out, obj);
	else
	  {
	    fprintf (out, "(");
	    emit_tree (out, obj);
	    fprintf (out, ")");
	  }
	bool is_ptr = (TREE_TYPE (obj)
		       && TREE_CODE (TREE_TYPE (obj)) == POINTER_TYPE);
	fprintf (out, is_ptr ? "->" : ".");
	/* 用 emit_decl_name 输出字段名，匿名字段输出 _anon_<ptr>
	   与 emit_type_definition 中的字段名保持一致  */
	if (field && TREE_CODE (field) == FIELD_DECL)
	  emit_decl_name (out, field);
	else
	  fprintf (out, "/* bad_field */");
	break;
      }

    case BIT_FIELD_REF:
      {
	/* BIT_FIELD_REF(op, type, bitsize, bitpos)：从 op 中提取
	   [bitpos, bitpos+bitsize) 位的值，作为 type 类型。
	   常见于 vector 提取元素：BIT_FIELD_REF(vec, long_long, 64, 0)
	   等价于读取 vec 的前 8 字节为 long long。
	   实现：*((type*)((char*)&op + bitpos/8))
	   要求 op 是 lvalue。  */
	tree op0 = TREE_OPERAND (node, 0);
	tree op_type = TREE_TYPE (op0);
	tree target_type = TREE_TYPE (node);
	if (op_type && TREE_CODE (op_type) == VECTOR_TYPE
	    && target_type && INTEGRAL_TYPE_P (target_type))
	  {
	    unsigned bitpos = TREE_INT_CST_LOW (TREE_OPERAND (node, 2));
	    unsigned byte_offset = bitpos / 8;
	    fprintf (out, "(*((");
	    emit_type (out, target_type);
	    fprintf (out, "*)(((char*)&(");
	    emit_tree (out, op0);
	    fprintf (out, ")) + %u)))", byte_offset);
	  }
	else
	  {
	    /* 标量 BIT_FIELD_REF：保留原 fallback，未实现完整位提取  */
	    fprintf (out, "/* bit_field_ref */ (");
	    emit_tree (out, op0);
	    fprintf (out, ")");
	  }
	break;
      }

    case TARGET_MEM_REF:
      /* TARGET_MEM_REF 总是引用内存（lvalue），用 *((char*)&(base)) 模式  */
      fprintf (out, "(*((char*)&(");
      emit_tree (out, TREE_OPERAND (node, 0));
      fprintf (out, ")))");
      break;

    case VIEW_CONVERT_EXPR:
      {
	/* VIEW_CONVERT_EXPR(T, expr) 语义：把 expr 的字节按 T 类型视图查看。
	   原代码硬编码 char* + &expr 模式在 SSA 内联展开后会变成
	   &(t_1 + t_2) 这种对 rvalue 取地址的非法形式。
	   统一用 std::bit_cast<T>(expr)（C++20，需 #include <bit>），
	   它对 lvalue 和 rvalue 都安全，且不依赖 &expr。
	   注意：若 VIEW_CONVERT_EXPR 出现在赋值左侧（lvalue 上下文），
	   std::bit_cast 不适用，但 GIMPLE 中 VIEW_CONVERT_EXPR 极少
	   出现在 LHS，且现有 SSA 输出中未观察到该模式。  */
	tree op0 = TREE_OPERAND (node, 0);
	tree target_type = TREE_TYPE (node);
	fprintf (out, "std::bit_cast<");
	emit_type (out, target_type ? target_type : char_type_node);
	fprintf (out, ">(");
	emit_tree (out, op0);
	fprintf (out, ")");
	break;
      }

    case REALPART_EXPR:
      fprintf (out, "__real (");
      emit_tree (out, TREE_OPERAND (node, 0));
      fprintf (out, ")");
      break;

    case IMAGPART_EXPR:
      fprintf (out, "__imag (");
      emit_tree (out, TREE_OPERAND (node, 0));
      fprintf (out, ")");
      break;

    case PAREN_EXPR:
      fprintf (out, "(");
      emit_tree (out, TREE_OPERAND (node, 0));
      fprintf (out, ")");
      break;

    case CONVERT_EXPR:
    case NOP_EXPR:
    case FLOAT_EXPR:
    case FIX_TRUNC_EXPR:
    case ADDR_SPACE_CONVERT_EXPR:
    case FIXED_CONVERT_EXPR:
      {
	/* 引用类型 cast: (T&)prvalue 在 C++ 中非法（prvalue 不能 cast 到引用）。
	   GIMPLE 中 CONVERT_EXPR(T&, X) 通常是把指针 X 解释为 T 类型的引用，
	   语义上等价于 *(T*)X（把 X 当作 T* 再解引用得到 T 类型的 lvalue）。
	   所以当目标类型是 REFERENCE_TYPE 时，输出 *(T*)X 而不是 (T&)X。  */
	tree target_type = TREE_TYPE (node);
	if (TREE_CODE (target_type) == REFERENCE_TYPE)
	  {
	    tree op0 = TREE_OPERAND (node, 0);
	    tree op0_type = op0 ? TREE_TYPE (op0) : NULL_TREE;
	    fprintf (out, "*((");
	    emit_type (out, TREE_TYPE (target_type)); /* 输出 T，不带 & */
	    fprintf (out, "*)");
	    /* 如果 operand 不是指针类型（如值类型），需要先取地址再 cast 成 T*。
	       指针类型直接 cast。  */
	    if (op0_type
		&& TREE_CODE (op0_type) != POINTER_TYPE
		&& TREE_CODE (op0_type) != ARRAY_TYPE)
	      {
		fprintf (out, "(&(");
		emit_binary_operand (out, op0);
		fprintf (out, "))");
	      }
	    else
	      {
		emit_binary_operand (out, op0);
		fprintf (out, ")");
	      }
	  }
	else if (TREE_CODE (target_type) == POINTER_TYPE
		 || TREE_CODE (target_type) == ARRAY_TYPE)
	  {
	    /* 指针/数组目标 cast: (T*)X 或 (T(*)[N])X。
	       若 X 是值类型（非指针/非数组/非 ADDR_EXPR），需先取地址。
	       例: (char*)fib_table[n] -> (char*)&(fib_table[n])
	       但 ADDR_EXPR 已经返回指针，不需再取地址。  */
	    tree op0 = TREE_OPERAND (node, 0);
	    tree op0_type = op0 ? TREE_TYPE (op0) : NULL_TREE;

	    /* 函数指针 cast 特殊处理：
	       emit_type 对 FUNCTION_TYPE 固定输出 "ret (*)(...)"（变参），
	       C++ 不允许从 void(*)(...) 转换到具体参数类型的函数指针。
	       当源是 ADDR_EXPR of FUNCTION_DECL 或函数指针，目标也是函数指针时，
	       直接输出源（函数地址已兼容具体函数指针变量）。  */
	    bool src_is_fn_ptr
	      = (op0_type
		 && TREE_CODE (op0_type) == POINTER_TYPE
		 && TREE_CODE (TREE_TYPE (op0_type)) == FUNCTION_TYPE);
	    bool src_is_addr_of_fn
	      = (op0 && TREE_CODE (op0) == ADDR_EXPR
		 && TREE_OPERAND (op0, 0)
		 && TREE_CODE (TREE_OPERAND (op0, 0)) == FUNCTION_DECL);
	    bool tgt_is_fn_ptr
	      = (TREE_CODE (TREE_TYPE (target_type)) == FUNCTION_TYPE);
	    if ((src_is_fn_ptr || src_is_addr_of_fn) && tgt_is_fn_ptr)
	      {
		emit_binary_operand (out, op0);
		break;
	      }

	    fprintf (out, "(");
	    emit_type (out, target_type);
	    fprintf (out, ")");
	    if (op0_type
		&& TREE_CODE (op0) != ADDR_EXPR
		&& TREE_CODE (op0_type) != POINTER_TYPE
		&& TREE_CODE (op0_type) != ARRAY_TYPE
		&& TREE_CODE (op0_type) != REFERENCE_TYPE
		&& TREE_CODE (op0_type) != INTEGER_TYPE
		&& TREE_CODE (op0_type) != REAL_TYPE
		&& TREE_CODE (op0_type) != BOOLEAN_TYPE
		&& TREE_CODE (op0_type) != ENUMERAL_TYPE)
	      {
		/* 聚合值类型 -> 指针：先取地址  */
		fprintf (out, "&(");
		emit_binary_operand (out, op0);
		fprintf (out, ")");
	      }
	    else
	      emit_binary_operand (out, op0);
	  }
	else
	  {
	    fprintf (out, "(");
	    emit_type (out, target_type);
	    fprintf (out, ")");
	    emit_binary_operand (out, TREE_OPERAND (node, 0));
	  }
	break;
      }

    case NEGATE_EXPR:
      fprintf (out, "(-");
      emit_binary_operand (out, TREE_OPERAND (node, 0));
      fprintf (out, ")");
      break;

    case BIT_NOT_EXPR:
      fprintf (out, "(~");
      emit_binary_operand (out, TREE_OPERAND (node, 0));
      fprintf (out, ")");
      break;

    case TRUTH_NOT_EXPR:
      fprintf (out, "(!");
      emit_binary_operand (out, TREE_OPERAND (node, 0));
      fprintf (out, ")");
      break;

    case ABS_EXPR:
      fprintf (out, "std::abs(");
      emit_tree (out, TREE_OPERAND (node, 0));
      fprintf (out, ")");
      break;

    case ABSU_EXPR:
      fprintf (out, "((x)<0?-(x):(x)) /* absu */ (");
      emit_tree (out, TREE_OPERAND (node, 0));
      fprintf (out, ")");
      break;

    case CONJ_EXPR:
      fprintf (out, "__builtin_conj(");
      emit_tree (out, TREE_OPERAND (node, 0));
      fprintf (out, ")");
      break;

    case PLUS_EXPR:
    case MINUS_EXPR:
    case MULT_EXPR:
    case TRUNC_DIV_EXPR:
    case CEIL_DIV_EXPR:
    case FLOOR_DIV_EXPR:
    case ROUND_DIV_EXPR:
    case RDIV_EXPR:
    case EXACT_DIV_EXPR:
    case TRUNC_MOD_EXPR:
    case CEIL_MOD_EXPR:
    case FLOOR_MOD_EXPR:
    case ROUND_MOD_EXPR:
    case LSHIFT_EXPR:
    case RSHIFT_EXPR:
    case LROTATE_EXPR:
    case RROTATE_EXPR:
    case BIT_AND_EXPR:
    case BIT_IOR_EXPR:
    case BIT_XOR_EXPR:
    case TRUTH_AND_EXPR:
    case TRUTH_ANDIF_EXPR:
    case TRUTH_OR_EXPR:
    case TRUTH_ORIF_EXPR:
    case TRUTH_XOR_EXPR:
    case LT_EXPR:
    case LE_EXPR:
    case GT_EXPR:
    case GE_EXPR:
    case EQ_EXPR:
    case NE_EXPR:
    case UNEQ_EXPR:
    case UNLT_EXPR:
    case UNLE_EXPR:
    case UNGT_EXPR:
    case UNGE_EXPR:
    case LTGT_EXPR:
    case UNORDERED_EXPR:
    case ORDERED_EXPR:
    case POINTER_PLUS_EXPR:
    case POINTER_DIFF_EXPR:
    case MAX_EXPR:
    case MIN_EXPR:
      {
	enum tree_code code = TREE_CODE (node);

	if (code == MIN_EXPR)
	  {
	    fprintf (out, "std::min(");
	    emit_binary_operand (out, TREE_OPERAND (node, 0));
	    fprintf (out, ", ");
	    emit_binary_operand (out, TREE_OPERAND (node, 1));
	    fprintf (out, ")");
	    break;
	  }
	if (code == MAX_EXPR)
	  {
	    fprintf (out, "std::max(");
	    emit_binary_operand (out, TREE_OPERAND (node, 0));
	    fprintf (out, ", ");
	    emit_binary_operand (out, TREE_OPERAND (node, 1));
	    fprintf (out, ")");
	    break;
	  }

	if (code == UNORDERED_EXPR)
	  {
	    fprintf (out, "(std::isnan(");
	    emit_tree (out, TREE_OPERAND (node, 0));
	    fprintf (out, ") || std::isnan(");
	    emit_tree (out, TREE_OPERAND (node, 1));
	    fprintf (out, "))");
	    break;
	  }
	if (code == ORDERED_EXPR)
	  {
	    fprintf (out, "(!std::isnan(");
	    emit_tree (out, TREE_OPERAND (node, 0));
	    fprintf (out, ") && !std::isnan(");
	    emit_tree (out, TREE_OPERAND (node, 1));
	    fprintf (out, "))");
	    break;
	  }
	if (code == LTGT_EXPR)
	  {
	    fprintf (out, "(!std::isnan(");
	    emit_tree (out, TREE_OPERAND (node, 0));
	    fprintf (out, ") && !std::isnan(");
	    emit_tree (out, TREE_OPERAND (node, 1));
	    fprintf (out, ") && (");
	    emit_tree (out, TREE_OPERAND (node, 0));
	    fprintf (out, ") != (");
	    emit_tree (out, TREE_OPERAND (node, 1));
	    fprintf (out, "))");
	    break;
	  }
	if (code == UNLT_EXPR || code == UNLE_EXPR
	    || code == UNGT_EXPR || code == UNGE_EXPR
	    || code == UNEQ_EXPR)
	  {
	    const char *real_op = "==";
	    if (code == UNLT_EXPR) real_op = "<";
	    else if (code == UNLE_EXPR) real_op = "<=";
	    else if (code == UNGT_EXPR) real_op = ">";
	    else if (code == UNGE_EXPR) real_op = ">=";
	    fprintf (out, "((std::isnan(");
	    emit_tree (out, TREE_OPERAND (node, 0));
	    fprintf (out, ") || std::isnan(");
	    emit_tree (out, TREE_OPERAND (node, 1));
	    fprintf (out, ")) ? false : ((");
	    emit_tree (out, TREE_OPERAND (node, 0));
	    fprintf (out, ") %s (", real_op);
	    emit_tree (out, TREE_OPERAND (node, 1));
	    fprintf (out, ")))");
	    break;
	  }

	/* LROTATE_EXPR/RROTATE_EXPR: C++20 std::rotl/std::rotr。
	   GCC 内部符号 l<</r>> 不是合法 C++ 运算符。
	   std::rotl/std::rotr 要求 unsigned_integral，GIMPLE 中位旋转
	   操作数通常已是 unsigned 类型。  */
	if (code == LROTATE_EXPR)
	  {
	    fprintf (out, "std::rotl(");
	    emit_binary_operand (out, TREE_OPERAND (node, 0));
	    fprintf (out, ", ");
	    emit_binary_operand (out, TREE_OPERAND (node, 1));
	    fprintf (out, ")");
	    break;
	  }
	if (code == RROTATE_EXPR)
	  {
	    fprintf (out, "std::rotr(");
	    emit_binary_operand (out, TREE_OPERAND (node, 0));
	    fprintf (out, ", ");
	    emit_binary_operand (out, TREE_OPERAND (node, 1));
	    fprintf (out, ")");
	    break;
	  }

	if (code == POINTER_PLUS_EXPR)
	  {
	    /* POINTER_PLUS_EXPR: (T*)(ptr + offset_bytes).
	       结果类型 = TREE_TYPE(node)，必须强转避免 char* 赋给 T* 失败。
	       输出格式: (T*)((char*)ptr + offset)
	       注意: (T*) 后必须紧跟 (expr)，不能有额外括号分隔，
	       否则编译器把 (T*) 当成括号表达式而非类型转换。
	       base 可能是值类型，emit_mem_ref_base 会自动加 & 。
	       用 emit_pointer_type 处理 REFERENCE_TYPE（T& → T*）。
	       偏执括号：外层括号响应 g_skip_outer_parens；
	       offset 是 PLUS_EXPR 的右操作数，设置父上下文优先级 12。  */
	    tree res_type = TREE_TYPE (node);
	    if (res_type == NULL_TREE || res_type == error_mark_node)
	      res_type = ptr_type_node;
	    bool outer_parens = (g_skip_outer_parens == 0);
	    int saved_skip = g_skip_outer_parens;
	    g_skip_outer_parens = 0;
	    int saved_prio = g_parent_op_prio;
	    enum tree_code saved_code2 = g_parent_op_code;
	    bool saved_is_rhs = g_parent_is_rhs;
	    if (outer_parens) fprintf (out, "(");
	    fprintf (out, "(");
	    emit_pointer_type (out, res_type);
	    fprintf (out, ")((char*)");
	    emit_mem_ref_base (out, TREE_OPERAND (node, 0));
	    fprintf (out, " + ");
	    g_parent_op_prio = 12;
	    g_parent_op_code = PLUS_EXPR;
	    g_parent_is_rhs = true;
	    emit_binary_operand (out, TREE_OPERAND (node, 1));
	    fprintf (out, ")");
	    if (outer_parens) fprintf (out, ")");
	    g_parent_op_prio = saved_prio;
	    g_parent_op_code = saved_code2;
	    g_parent_is_rhs = saved_is_rhs;
	    g_skip_outer_parens = saved_skip;
	    break;
	  }
	if (code == POINTER_DIFF_EXPR)
	  {
	    /* 偏执括号：外层括号响应 g_skip_outer_parens。
	       内层 (char*)(op) 中 op 的父上下文是 cast（优先级 14），
	       简单变量不需括号，二元运算需括号。  */
	    bool outer_parens = (g_skip_outer_parens == 0);
	    int saved_skip = g_skip_outer_parens;
	    g_skip_outer_parens = 0;
	    int saved_prio = g_parent_op_prio;
	    enum tree_code saved_code = g_parent_op_code;
	    bool saved_is_rhs = g_parent_is_rhs;
	    if (outer_parens) fprintf (out, "(");
	    fprintf (out, "(char*)");
	    g_parent_op_prio = 14;
	    g_parent_op_code = CONVERT_EXPR;
	    g_parent_is_rhs = false;
	    emit_binary_operand (out, TREE_OPERAND (node, 0));
	    fprintf (out, " - (char*)");
	    g_parent_is_rhs = false;
	    emit_binary_operand (out, TREE_OPERAND (node, 1));
	    if (outer_parens) fprintf (out, ")");
	    g_parent_op_prio = saved_prio;
	    g_parent_op_code = saved_code;
	    g_parent_is_rhs = saved_is_rhs;
	    g_skip_outer_parens = saved_skip;
	    break;
	  }

	const char *op = op_symbol_code (code);
	if (code == FLOOR_DIV_EXPR || code == CEIL_DIV_EXPR
	    || code == ROUND_DIV_EXPR || code == EXACT_DIV_EXPR)
	  op = "/";
	if (code == FLOOR_MOD_EXPR || code == CEIL_MOD_EXPR
	    || code == ROUND_MOD_EXPR)
	  op = "%";

	if (strcmp (op, "<<< ??? >>>") == 0)
	  {
	    fprintf (out, "/* unhandled %s */ (",
		     get_tree_code_name (code));
	    emit_tree (out, TREE_OPERAND (node, 0));
	    fprintf (out, ") /* ? */ (");
	    emit_tree (out, TREE_OPERAND (node, 1));
	    fprintf (out, ")");
	    break;
	  }

	/* 偏执括号：根据 g_skip_outer_parens 决定是否加外层括号。
	   进入 binary 内部时重置 g_skip_outer_parens=0（子表达式默认要括号），
	   退出时恢复。同时设置 g_parent_op_* 给 emit_binary_operand 用。  */
	{
	  int saved_skip = g_skip_outer_parens;
	  bool outer_parens = (saved_skip == 0);
	  g_skip_outer_parens = 0;

	  int saved_prio = g_parent_op_prio;
	  enum tree_code saved_code = g_parent_op_code;
	  bool saved_is_rhs = g_parent_is_rhs;

	  if (outer_parens)
	    fprintf (out, "(");

	  g_parent_op_prio = op_priority (code);
	  g_parent_op_code = code;
	  g_parent_is_rhs = false;
	  emit_binary_operand (out, TREE_OPERAND (node, 0));
	  fprintf (out, " %s ", op);
	  g_parent_is_rhs = true;
	  emit_binary_operand (out, TREE_OPERAND (node, 1));

	  if (outer_parens)
	    fprintf (out, ")");

	  g_parent_op_prio = saved_prio;
	  g_parent_op_code = saved_code;
	  g_parent_is_rhs = saved_is_rhs;
	  g_skip_outer_parens = saved_skip;
	  break;
	}
      }

    case COND_EXPR:
      {
	/* 偏执括号：外层括号响应 g_skip_outer_parens。
	   cond/then/else 使用 emit_binary_operand 智能判断。  */
	bool outer_parens = (g_skip_outer_parens == 0);
	int saved_skip = g_skip_outer_parens;
	g_skip_outer_parens = 0;
	int saved_prio = g_parent_op_prio;
	enum tree_code saved_code = g_parent_op_code;
	bool saved_is_rhs = g_parent_is_rhs;

	if (outer_parens) fprintf (out, "(");

	/* cond: COND_EXPR/VEC_COND_EXPR 子节点强制加括号（C++ 语法）  */
	tree cond = TREE_OPERAND (node, 0);
	enum tree_code cond_code = TREE_CODE (cond);
	if (cond_code == COND_EXPR || cond_code == VEC_COND_EXPR)
	  {
	    fprintf (out, "(");
	    emit_tree (out, cond);
	    fprintf (out, ")");
	  }
	else
	  {
	    g_parent_op_prio = 3;
	    g_parent_op_code = COND_EXPR;
	    g_parent_is_rhs = false;
	    emit_binary_operand (out, cond);
	  }
	fprintf (out, " ? ");
	g_parent_op_prio = 2;
	g_parent_op_code = COND_EXPR;
	g_parent_is_rhs = false;
	emit_binary_operand (out, TREE_OPERAND (node, 1));
	fprintf (out, " : ");
	g_parent_op_prio = 2;
	g_parent_op_code = COND_EXPR;
	g_parent_is_rhs = false;
	emit_binary_operand (out, TREE_OPERAND (node, 2));

	if (outer_parens) fprintf (out, ")");
	g_parent_op_prio = saved_prio;
	g_parent_op_code = saved_code;
	g_parent_is_rhs = saved_is_rhs;
	g_skip_outer_parens = saved_skip;
	break;
      }

    case VEC_COND_EXPR:
      fprintf (out, "/* vec_cond */ ((");
      emit_tree (out, TREE_OPERAND (node, 0));
      fprintf (out, ") ? (");
      emit_tree (out, TREE_OPERAND (node, 1));
      fprintf (out, ") : (");
      emit_tree (out, TREE_OPERAND (node, 2));
      fprintf (out, "))");
      break;

    case CONSTRUCTOR:
      {
	/* 若是 vector 类型的 CONSTRUCTOR，输出为复合字面量
	   (ELEM_TYPE __attribute__((vector_size(N))) ){e0,e1,...}
	   否则输出普通 { ... } 初始化列表。  */
	tree ct = TREE_TYPE (node);
	bool is_vec_ctor = (ct && TREE_CODE (ct) == VECTOR_TYPE);
	if (is_vec_ctor)
	  {
	    tree elem = TREE_TYPE (ct);
	    unsigned HOST_WIDE_INT bytes = TREE_INT_CST_LOW (TYPE_SIZE_UNIT (ct));
	    fprintf (out, "(");
	    emit_type (out, elem);
	    fprintf (out, " __attribute__((vector_size(%llu))) ){",
		     (unsigned long long) bytes);
	  }
	else
	  fprintf (out, "{ ");
	unsigned len = CONSTRUCTOR_NELTS (node);
	vec<constructor_elt, va_gc> *elts = CONSTRUCTOR_ELTS (node);
	/* 数组类型的 CONSTRUCTOR 可能是稀疏存储：每个元素有自己的 index。
	   若直接顺序输出，位置会错乱（如 64KB 查找表只有 100 个非零元素）。
	   对 ARRAY_TYPE，按 index 输出，中间位置补 0。
	   C 允许部分初始化（未列出的位置自动为 0），所以只需输出到最后一个非零 index。
	   注意：index 可能是 RANGE_EXPR（表示一个范围都用同一个值）。  */
	bool is_array = (ct && TREE_CODE (ct) == ARRAY_TYPE);
	if (is_array && len > 0)
	  {
	    unsigned HOST_WIDE_INT next_idx = 0;
	    for (unsigned i = 0; i < len; ++i)
	      {
		tree idx_tree = (*elts)[i].index;
		unsigned HOST_WIDE_INT idx_lo = 0, idx_hi = 0;
		bool is_range = false;
		if (idx_tree && TREE_CODE (idx_tree) == INTEGER_CST)
		  idx_lo = idx_hi = TREE_INT_CST_LOW (idx_tree);
		else if (idx_tree && TREE_CODE (idx_tree) == RANGE_EXPR)
		  {
		    is_range = true;
		    idx_lo = TREE_INT_CST_LOW (TREE_OPERAND (idx_tree, 0));
		    idx_hi = TREE_INT_CST_LOW (TREE_OPERAND (idx_tree, 1));
		  }
		/* 补零直到当前元素的 index_lo */
		while (next_idx < idx_lo)
		  {
		    if (next_idx) fprintf (out, ", ");
		    fprintf (out, "0");
		    next_idx++;
		  }
		/* 输出 value，覆盖 [idx_lo, idx_hi] 范围 */
		if (is_range)
		  {
		    for (unsigned HOST_WIDE_INT k = idx_lo; k <= idx_hi; ++k)
		      {
			if (next_idx) fprintf (out, ", ");
			emit_tree (out, (*elts)[i].value);
			next_idx = k + 1;
		      }
		  }
		else
		  {
		    if (next_idx) fprintf (out, ", ");
		    emit_tree (out, (*elts)[i].value);
		    next_idx = idx_lo + 1;
		  }
	      }
	  }
	else
	  {
	    for (unsigned i = 0; i < len; ++i)
	      {
		if (i) fprintf (out, ", ");
		emit_tree (out, (*elts)[i].value);
	      }
	  }
	if (is_vec_ctor)
	  fprintf (out, "}");
	else
	  fprintf (out, " }");
	break;
      }

    case COMPOUND_EXPR:
      fprintf (out, "(");
      emit_tree (out, TREE_OPERAND (node, 0));
      fprintf (out, ", ");
      emit_tree (out, TREE_OPERAND (node, 1));
      fprintf (out, ")");
      break;

    case MODIFY_EXPR:
    case INIT_EXPR:
      fprintf (out, "(");
      emit_tree (out, TREE_OPERAND (node, 0));
      fprintf (out, " = ");
      emit_tree (out, TREE_OPERAND (node, 1));
      fprintf (out, ")");
      break;

    case PREDECREMENT_EXPR:
    case PREINCREMENT_EXPR:
    case POSTDECREMENT_EXPR:
    case POSTINCREMENT_EXPR:
      {
	const char *op = op_symbol_code (TREE_CODE (node));
	fprintf (out, "(");
	emit_tree (out, TREE_OPERAND (node, 0));
	fprintf (out, "%s)", op);
	break;
      }

    case NON_LVALUE_EXPR:
      emit_tree (out, TREE_OPERAND (node, 0));
      break;

    case SIZEOF_EXPR:
    case ALIGNOF_EXPR:
      fprintf (out, "sizeof(");
      if (TREE_OPERAND (node, 0))
	emit_tree (out, TREE_OPERAND (node, 0));
      else
	emit_type (out, TREE_TYPE (node));
      fprintf (out, ")");
      break;

    case ARROW_EXPR:
      fprintf (out, "(");
      emit_tree (out, TREE_OPERAND (node, 0));
      fprintf (out, ")/* -> */");
      break;

    case OBJ_TYPE_REF:
      emit_tree (out, TREE_OPERAND (node, 0));
      break;

    case ASSERT_EXPR:
      emit_tree (out, TREE_OPERAND (node, 0));
      break;

    case DOT_PROD_EXPR:
    case SAD_EXPR:
    case WIDEN_MULT_PLUS_EXPR:
    case WIDEN_MULT_MINUS_EXPR:
    case VEC_PACK_TRUNC_EXPR:
    case VEC_PACK_SAT_EXPR:
    case VEC_PACK_FIX_TRUNC_EXPR:
    case VEC_PACK_FLOAT_EXPR:
    case VEC_WIDEN_LSHIFT_HI_EXPR:
    case VEC_WIDEN_LSHIFT_LO_EXPR:
    case VEC_WIDEN_PLUS_HI_EXPR:
    case VEC_WIDEN_PLUS_LO_EXPR:
    case VEC_WIDEN_MINUS_HI_EXPR:
    case VEC_WIDEN_MINUS_LO_EXPR:
    case VEC_SERIES_EXPR:
    case VEC_PERM_EXPR:
    case REALIGN_LOAD_EXPR:
    case BIT_INSERT_EXPR:
    case WIDEN_SUM_EXPR:
    case WIDEN_MINUS_EXPR:
    case WIDEN_LSHIFT_EXPR:
    case WIDEN_PLUS_EXPR:
    case WIDEN_MULT_EXPR:
    case MULT_HIGHPART_EXPR:
      {
	const char *p = get_tree_code_name (TREE_CODE (node));
	fprintf (out, "/* %s */ (0", p);
	int n = TREE_OPERAND_LENGTH (node);
	for (int i = 0; i < n; ++i)
	  {
	    fprintf (out, " /* + ");
	    emit_tree (out, TREE_OPERAND (node, i));
	    fprintf (out, " */");
	  }
	fprintf (out, ")");
	break;
      }

    case CALL_EXPR:
      {
	tree fn = CALL_EXPR_FN (node);
	fprintf (out, "(");
	emit_tree (out, fn);
	fprintf (out, ")(");
	int n = call_expr_nargs (node);
	for (int i = 0; i < n; ++i)
	  {
	    if (i) fprintf (out, ", ");
	    emit_tree (out, CALL_EXPR_ARG (node, i));
	  }
	fprintf (out, ")");
	break;
      }

    case TARGET_EXPR:
      fprintf (out, "(/* target */ ");
      emit_tree (out, TREE_OPERAND (node, 1));
      fprintf (out, ")");
      break;

    case STMT_EXPR:
      fprintf (out, "(/* stmt_expr */ 0)");
      break;

    case BIND_EXPR:
      fprintf (out, "(/* bind_expr */ 0)");
      break;

    case CLEANUP_POINT_EXPR:
      emit_tree (out, TREE_OPERAND (node, 0));
      break;

    case PLACEHOLDER_EXPR:
      fprintf (out, "/* placeholder */ 0");
      break;

    case EMPTY_CLASS_EXPR:
      fprintf (out, "{}");
      break;

    case LABEL_EXPR:
      fprintf (out, "/* label */");
      break;

    default:
      fprintf (out, "(/* fallback_%s */ 0)",
	       get_tree_code_name (TREE_CODE (node)));
      break;
    }
}

/* ------------------------------------------------------------------ */
/* GIMPLE 语句输出                                                     */
/* ------------------------------------------------------------------ */

/* 输出 gassign 的 RHS 表达式（不含 "lhs = " 前缀）。
   用于变量声明初始化器等场景。  */
static void
emit_gimple_assign_rhs (FILE *out, gassign *stmt)
{
  enum gimple_rhs_class cls = gimple_assign_rhs_class (stmt);
  switch (cls)
    {
    case GIMPLE_SINGLE_RHS:
      {
	/* 顶层 RHS：若值是内联 SSA 名，不加外层括号（避免 x = (a+b);）  */
	bool saved = cpp_inline_no_paren;
	cpp_inline_no_paren = true;
	emit_tree (out, gimple_assign_rhs1 (stmt));
	cpp_inline_no_paren = saved;
	break;
      }
    case GIMPLE_UNARY_RHS:
      emit_unary_rhs (out, stmt);
      break;
    case GIMPLE_BINARY_RHS:
      emit_binary_rhs (out, stmt);
      break;
    case GIMPLE_TERNARY_RHS:
      emit_ternary_rhs (out, stmt);
      break;
    default:
      fprintf (out, "/* unknown rhs class %d */ 0", (int) cls);
      break;
    }
}

/* GIMPLE_ASSIGN 处理  */
static void
emit_gimple_assign (FILE *out, gassign *stmt)
{
  tree lhs = gimple_assign_lhs (stmt);

  /* 兜底保护：可内联 SSA 名的定义语句不应被输出。
     正常路径下 emit_bb_non_terminator_stmts 已跳过；
     此处防止其他路径（如 GIMPLE_BIND）误输出。  */
  if (ssa_is_inlined (lhs))
    return;

  /* 跳过 CLOBBER 语句（变量生命周期结束标记，非真实赋值）。
     CLOBBER 在 GIMPLE 中表现为 RHS 为 volatile 空 CONSTRUCTOR。  */
  if (gimple_assign_rhs_code (stmt) == CONSTRUCTOR)
    {
      tree rhs1 = gimple_assign_rhs1 (stmt);
      if (rhs1 && TREE_CLOBBER_P (rhs1))
	return;
      /* 空 CONSTRUCTOR 赋值给数组：C++ 不允许 `arr = {  }`，
	 用 memset 替代。仅当 CONSTRUCTOR 无元素且 lhs 是 ARRAY_TYPE。  */
      if (rhs1 && CONSTRUCTOR_NELTS (rhs1) == 0)
	{
	  tree lhs_type_peek = TREE_TYPE (lhs);
	  if (lhs_type_peek
	      && TREE_CODE (lhs_type_peek) == ARRAY_TYPE)
	    {
	      fprintf (out, "memset(&");
	      emit_tree (out, lhs);
	      fprintf (out, ", 0, sizeof(");
	      emit_tree (out, lhs);
	      fprintf (out, "));\n");
	      return;
	    }
	}
    }

  /* vector MEM_REF 存储路径拦截：用 __builtin_memcpy 替代指针解引用。
     GCC 后端对 *(T __attribute__((vector_size(N)))*)ptr = rhs 编译为
     movdqa/movaps (要求对齐),但原始代码用 _mm_storeu_si128 (movdqu,
     无对齐要求)。aligned(1) 属性被 GCC 忽略,只能用 memcpy 规避。
     输出: { vtype __gcm_v = (rhs); __builtin_memcpy(dst, &__gcm_v, sizeof); }  */
  if (lhs && TREE_CODE (lhs) == MEM_REF)
    {
      tree lhs_elem = TREE_TYPE (lhs);
      if (lhs_elem && TREE_CODE (lhs_elem) == REFERENCE_TYPE)
	lhs_elem = TREE_TYPE (lhs_elem);
      if (lhs_elem && TREE_CODE (lhs_elem) == VECTOR_TYPE)
	{
	  tree v_base = TREE_OPERAND (lhs, 0);
	  tree v_off = TREE_OPERAND (lhs, 1);
	  fprintf (out, "{ ");
	  emit_type (out, lhs_elem);
	  fprintf (out, " __gcm_v = (");
	  emit_gimple_assign_rhs (out, stmt);
	  fprintf (out, "); __builtin_memcpy(");
	  if (v_off && TREE_CODE (v_off) == INTEGER_CST
	      && wi::to_widest (v_off) != 0)
	    {
	      fprintf (out, "((char*)");
	      emit_mem_ref_base (out, v_base);
	      fprintf (out, " + ");
	      wide_int wo = wi::to_wide (v_off);
	      print_dec (wo, out, SIGNED);
	      fprintf (out, ")");
	    }
	  else
	    {
	      fprintf (out, "(char*)");
	      emit_mem_ref_base (out, v_base);
	    }
	  fprintf (out, ", &__gcm_v, sizeof(__gcm_v)); }\n");
	  return;
	}
    }

  emit_tree (out, lhs);
  fprintf (out, " = ");

  /* 指针类型不匹配时，对 RHS 加 cast。
     GIMPLE 中 PHI 节点可能合并不同指针类型（如 double* 与 Complex2*），
     emitter 根据 PHI 某个入参推断 LHS 类型，但 RHS 可能是另一种指针类型。
     此时 C++ 需要显式 cast，否则报 "cannot convert X* to Y*" 错误。
     同样处理数组地址到指针的转换（如 Complex2(*)[32] 到 double*）。
     GIMPLE 中 REFERENCE_TYPE 行为类似指针，也需处理。  */
  tree lhs_type = TREE_TYPE (lhs);
  tree rhs1 = gimple_assign_rhs1 (stmt);
  tree rhs_type = rhs1 ? TREE_TYPE (rhs1) : NULL_TREE;
  bool need_ptr_cast = false;
  if (lhs_type && rhs_type
      && TREE_CODE (lhs_type) == POINTER_TYPE
      && (TREE_CODE (rhs_type) == POINTER_TYPE
	  || TREE_CODE (rhs_type) == REFERENCE_TYPE)
      && TYPE_MAIN_VARIANT (TREE_TYPE (lhs_type))
	 != TYPE_MAIN_VARIANT (TREE_TYPE (rhs_type)))
    need_ptr_cast = true;

  if (need_ptr_cast)
    {
      fprintf (out, "(");
      emit_type (out, lhs_type);
      fprintf (out, ")(");
      emit_gimple_assign_rhs (out, stmt);
      fprintf (out, ")");
    }
  else
    emit_gimple_assign_rhs (out, stmt);

  fprintf (out, ";\n");
}

/* 单目 RHS 输出  */
static void
emit_unary_rhs (FILE *out, gassign *stmt)
{
  enum tree_code code = gimple_assign_rhs_code (stmt);
  tree rhs1 = gimple_assign_rhs1 (stmt);
  tree lhs = gimple_assign_lhs (stmt);

  switch (code)
    {
    case FIXED_CONVERT_EXPR:
    case ADDR_SPACE_CONVERT_EXPR:
    case FIX_TRUNC_EXPR:
    case FLOAT_EXPR:
    case CONVERT_EXPR:
    case NOP_EXPR:
      {
	/* 引用类型 cast: (T&)prvalue 非法，改为 *(T*)operand。
	   与 emit_tree 的 CONVERT_EXPR 分支保持一致。
	   这里用 lhs 的类型作为目标类型（gassign 无 node，lhs 类型即 cast 目标）。  */
	tree target_type = TREE_TYPE (lhs);
	if (TREE_CODE (target_type) == REFERENCE_TYPE)
	  {
	    tree op0_type = rhs1 ? TREE_TYPE (rhs1) : NULL_TREE;
	    fprintf (out, "*((");
	    emit_type (out, TREE_TYPE (target_type));
	    fprintf (out, "*)");
	    if (op0_type
		&& TREE_CODE (op0_type) != POINTER_TYPE
		&& TREE_CODE (op0_type) != ARRAY_TYPE)
	      {
		fprintf (out, "(&(");
		emit_binary_operand (out, rhs1);
		fprintf (out, "))");
	      }
	    else
	      {
		emit_binary_operand (out, rhs1);
		fprintf (out, ")");
	      }
	  }
	else if (TREE_CODE (target_type) == POINTER_TYPE
		 || TREE_CODE (target_type) == ARRAY_TYPE)
	  {
	    /* 指针/数组目标 cast: 值类型 operand 需先取地址。
	       与 emit_tree CONVERT_EXPR 分支保持一致。  */
	    tree op0_type = rhs1 ? TREE_TYPE (rhs1) : NULL_TREE;
	    fprintf (out, "(");
	    emit_type (out, target_type);
	    fprintf (out, ")");
	    if (op0_type
		&& rhs1 && TREE_CODE (rhs1) != ADDR_EXPR
		&& TREE_CODE (op0_type) != POINTER_TYPE
		&& TREE_CODE (op0_type) != ARRAY_TYPE
		&& TREE_CODE (op0_type) != REFERENCE_TYPE
		&& TREE_CODE (op0_type) != INTEGER_TYPE
		&& TREE_CODE (op0_type) != REAL_TYPE
		&& TREE_CODE (op0_type) != BOOLEAN_TYPE
		&& TREE_CODE (op0_type) != ENUMERAL_TYPE)
	      {
		fprintf (out, "&(");
		emit_binary_operand (out, rhs1);
		fprintf (out, ")");
	      }
	    else
	      emit_binary_operand (out, rhs1);
	  }
	else
	  {
	    fprintf (out, "(");
	    emit_type (out, target_type);
	    fprintf (out, ")");
	    emit_binary_operand (out, rhs1);
	  }
	break;
      }

    case PAREN_EXPR:
      fprintf (out, "(");
      emit_tree (out, rhs1);
      fprintf (out, ")");
      break;

    case ABS_EXPR:
      fprintf (out, "std::abs(");
      emit_tree (out, rhs1);
      fprintf (out, ")");
      break;

    case ABSU_EXPR:
      fprintf (out, "((/* absu */");
      emit_tree (out, rhs1);
      fprintf (out, ")<0?-(");
      emit_tree (out, rhs1);
      fprintf (out, "):(");
      emit_tree (out, rhs1);
      fprintf (out, "))");
      break;

    case BIT_NOT_EXPR:
      /* ~expr：简单操作数不加内层括号（~ 优先级高于二元运算）  */
      fprintf (out, "~");
      if (is_simple_operand (rhs1))
	emit_tree (out, rhs1);
      else
	{
	  fprintf (out, "(");
	  emit_tree (out, rhs1);
	  fprintf (out, ")");
	}
      break;

    case TRUTH_NOT_EXPR:
      fprintf (out, "!");
      if (is_simple_operand (rhs1))
	emit_tree (out, rhs1);
      else
	{
	  fprintf (out, "(");
	  emit_tree (out, rhs1);
	  fprintf (out, ")");
	}
      break;

    case NEGATE_EXPR:
      /* 注意：如果操作数是负数常量（如 -1），输出 -(-1) 会被
	 解析为前置自减 --1（非法）。常量必须加括号。
	 类似地，NEGATE_EXPR 嵌套也会产生 --x 形式。  */
      fprintf (out, "-");
      if (is_simple_operand (rhs1)
	  && TREE_CODE (rhs1) != INTEGER_CST
	  && TREE_CODE (rhs1) != REAL_CST)
	emit_tree (out, rhs1);
      else
	{
	  fprintf (out, "(");
	  emit_tree (out, rhs1);
	  fprintf (out, ")");
	}
      break;

    case ADDR_EXPR:
      fprintf (out, "&");
      if (is_simple_operand (rhs1))
	emit_tree (out, rhs1);
      else
	{
	  fprintf (out, "(");
	  emit_tree (out, rhs1);
	  fprintf (out, ")");
	}
      break;

    case INDIRECT_REF:
      fprintf (out, "*");
      if (is_simple_operand (rhs1))
	emit_tree (out, rhs1);
      else
	{
	  fprintf (out, "(");
	  emit_tree (out, rhs1);
	  fprintf (out, ")");
	}
      break;

    case VIEW_CONVERT_EXPR:
    case ASSERT_EXPR:
      emit_tree (out, rhs1);
      break;

    default:
      if (TREE_CODE_CLASS (code) == tcc_declaration
	  || TREE_CODE_CLASS (code) == tcc_constant
	  || TREE_CODE_CLASS (code) == tcc_reference
	  || code == SSA_NAME
	  || code == ADDR_EXPR
	  || code == CONSTRUCTOR)
	{
	  emit_tree (out, rhs1);
	}
      else
	{
	  /* 其他一元运算符：直接构造一个 tree 节点不便，
	     用 emit_tree 风格输出  */
	  if (code == REALPART_EXPR)
	    {
	      fprintf (out, "__real (");
	      emit_tree (out, rhs1);
	      fprintf (out, ")");
	    }
	  else if (code == IMAGPART_EXPR)
	    {
	      fprintf (out, "__imag (");
	      emit_tree (out, rhs1);
	      fprintf (out, ")");
	    }
	  else
	    {
	      fprintf (out, "/* unary %s */ (", get_tree_code_name (code));
	      emit_tree (out, rhs1);
	      fprintf (out, ")");
	    }
	}
      break;
    }
}

/* 双目 RHS 输出  */
static void
emit_binary_rhs (FILE *out, gassign *stmt)
{
  enum tree_code code = gimple_assign_rhs_code (stmt);
  tree rhs1 = gimple_assign_rhs1 (stmt);
  tree rhs2 = gimple_assign_rhs2 (stmt);

  if (code == MIN_EXPR)
    {
      fprintf (out, "std::min(");
      emit_binary_operand (out, rhs1);
      fprintf (out, ", ");
      emit_binary_operand (out, rhs2);
      fprintf (out, ")");
      return;
    }
  if (code == MAX_EXPR)
    {
      fprintf (out, "std::max(");
      emit_binary_operand (out, rhs1);
      fprintf (out, ", ");
      emit_binary_operand (out, rhs2);
      fprintf (out, ")");
      return;
    }

  if (code == COMPLEX_EXPR)
    {
      fprintf (out, "/* complex */ {");
      emit_tree (out, rhs1);
      fprintf (out, ", ");
      emit_tree (out, rhs2);
      fprintf (out, "}");
      return;
    }

  /* LROTATE_EXPR/RROTATE_EXPR: C++20 std::rotl/std::rotr。
     GCC 内部符号 l<</r>> 不是合法 C++ 运算符。  */
  if (code == LROTATE_EXPR)
    {
      fprintf (out, "std::rotl(");
      emit_binary_operand (out, rhs1);
      fprintf (out, ", ");
      emit_binary_operand (out, rhs2);
      fprintf (out, ")");
      return;
    }
  if (code == RROTATE_EXPR)
    {
      fprintf (out, "std::rotr(");
      emit_binary_operand (out, rhs1);
      fprintf (out, ", ");
      emit_binary_operand (out, rhs2);
      fprintf (out, ")");
      return;
    }

  if (code == POINTER_PLUS_EXPR)
    {
      /* POINTER_PLUS_EXPR: (T*)(ptr + offset_bytes).
	 结果类型 = TREE_TYPE(stmt 的 lhs)，但此处 stmt 是 gassign*，
	 取 TREE_TYPE(node) 不便。用 lhs 类型作为结果类型。
	 输出格式: (T*)((char*)(ptr) + offset)
	 base 可能是值类型，emit_mem_ref_base 会自动加 & 。
	 用 emit_pointer_type 处理 REFERENCE_TYPE（POINTER_TYPE_P 包含
	 REFERENCE_TYPE，但 (T&)(prvalue) 非法，需转为 T*）。
	 偏执括号：offset 是 PLUS_EXPR 的右操作数，设置父上下文优先级 12。  */
      tree res_type = TREE_TYPE (gimple_assign_lhs (stmt));
      if (res_type == NULL_TREE || res_type == error_mark_node
	  || !POINTER_TYPE_P (res_type))
	res_type = ptr_type_node;
      int saved_prio = g_parent_op_prio;
      enum tree_code saved_code = g_parent_op_code;
      bool saved_is_rhs = g_parent_is_rhs;
      fprintf (out, "(");
      emit_pointer_type (out, res_type);
      fprintf (out, ")((char*)");
      emit_mem_ref_base (out, rhs1);
      fprintf (out, " + ");
      g_parent_op_prio = 12;
      g_parent_op_code = PLUS_EXPR;
      g_parent_is_rhs = true;
      emit_binary_operand (out, rhs2);
      g_parent_op_prio = saved_prio;
      g_parent_op_code = saved_code;
      g_parent_is_rhs = saved_is_rhs;
      fprintf (out, ")");
      return;
    }

  if (code == POINTER_DIFF_EXPR)
    {
      /* POINTER_DIFF_EXPR: GIMPLE 中两指针相减，结果是字节差（ssize_t）。
	 C/C++ 中 `ptr1 - ptr2`（同类型指针）返回的是元素数差（ptrdiff_t），
	 不是字节差。若直接发射 `a - b`，后续的 `/ sizeof(T)` 就会多除一次。
	 必须发射 `(char*)(a) - (char*)(b)` 才能得到字节差，匹配 GIMPLE 语义。
	 例如 removeLeadingZero 中：
	   GIMPLE: _20 = _18 - _19;            // POINTER_DIFF_EXPR，字节差
	           _21 = _20 /[ex] 2;           // /sizeof(short)=2 转元素数
	   错误输出: t_1 = val_2 - val_3;       // C 中是元素数差
	            t_2 = t_1 / 2;              // 多除一次，结果错误
	   正确输出: t_1 = (char*)val_2 - (char*)val_3;  // 字节差
	            t_2 = t_1 / 2;              // 转元素数，正确
	 偏执括号：不加外层括号（由 emit_inline_expr 或赋值上下文控制）。
	 内层 (char*)(op) 中 op 的父上下文是 cast（优先级 14）。  */
      int saved_prio = g_parent_op_prio;
      enum tree_code saved_code = g_parent_op_code;
      bool saved_is_rhs = g_parent_is_rhs;
      fprintf (out, "(char*)");
      g_parent_op_prio = 14;
      g_parent_op_code = CONVERT_EXPR;
      g_parent_is_rhs = false;
      emit_binary_operand (out, rhs1);
      fprintf (out, " - (char*)");
      g_parent_is_rhs = false;
      emit_binary_operand (out, rhs2);
      g_parent_op_prio = saved_prio;
      g_parent_op_code = saved_code;
      g_parent_is_rhs = saved_is_rhs;
      return;
    }

  /* 向量化/宽化运算符：用注释兜底  */
  switch (code)
    {
    case VEC_WIDEN_MULT_HI_EXPR:
    case VEC_WIDEN_MULT_LO_EXPR:
    case VEC_WIDEN_MULT_EVEN_EXPR:
    case VEC_WIDEN_MULT_ODD_EXPR:
    case VEC_PACK_TRUNC_EXPR:
    case VEC_PACK_SAT_EXPR:
    case VEC_PACK_FIX_TRUNC_EXPR:
    case VEC_PACK_FLOAT_EXPR:
    case VEC_WIDEN_LSHIFT_HI_EXPR:
    case VEC_WIDEN_LSHIFT_LO_EXPR:
    case VEC_WIDEN_PLUS_HI_EXPR:
    case VEC_WIDEN_PLUS_LO_EXPR:
    case VEC_WIDEN_MINUS_HI_EXPR:
    case VEC_WIDEN_MINUS_LO_EXPR:
    case VEC_SERIES_EXPR:
    case WIDEN_MULT_EXPR:
    case WIDEN_PLUS_EXPR:
    case WIDEN_MINUS_EXPR:
    case WIDEN_LSHIFT_EXPR:
    case WIDEN_SUM_EXPR:
    case MULT_HIGHPART_EXPR:
      {
	const char *p = get_tree_code_name (code);
	fprintf (out, "/* %s */ ((", p);
	emit_tree (out, rhs1);
	fprintf (out, ") /* op */ (");
	emit_tree (out, rhs2);
	fprintf (out, "))");
	return;
      }
    default:
      break;
    }

  const char *op = op_symbol_code (code);

  if (code == FLOOR_DIV_EXPR || code == CEIL_DIV_EXPR
      || code == ROUND_DIV_EXPR || code == EXACT_DIV_EXPR)
    op = "/";
  if (code == FLOOR_MOD_EXPR || code == CEIL_MOD_EXPR
      || code == ROUND_MOD_EXPR)
    op = "%";

  if (strcmp (op, "<<< ??? >>>") == 0)
    {
      fprintf (out, "/* unhandled binary %s */ (",
	       get_tree_code_name (code));
      emit_tree (out, rhs1);
      fprintf (out, ") ? (");
      emit_tree (out, rhs2);
      fprintf (out, ") : 0");
      return;
    }

  /* 偏执括号：emit_binary_rhs 的 RHS 不需要外层括号（赋值 RHS 上下文），
     但内部二元运算需正确括号。设置 g_parent_op_* 给 emit_binary_operand 用。  */
  {
    int saved_prio = g_parent_op_prio;
    enum tree_code saved_code = g_parent_op_code;
    bool saved_is_rhs = g_parent_is_rhs;
    int saved_skip = g_skip_outer_parens;

    g_skip_outer_parens = 1;	/* RHS 整体不加外层括号  */
    g_parent_op_prio = op_priority (code);
    g_parent_op_code = code;
    g_parent_is_rhs = false;
    emit_binary_operand (out, rhs1);
    fprintf (out, " %s ", op);
    g_parent_is_rhs = true;
    emit_binary_operand (out, rhs2);

    g_parent_op_prio = saved_prio;
    g_parent_op_code = saved_code;
    g_parent_is_rhs = saved_is_rhs;
    g_skip_outer_parens = saved_skip;
  }
}

/* 三元 RHS 输出  */
static void
emit_ternary_rhs (FILE *out, gassign *stmt)
{
  enum tree_code code = gimple_assign_rhs_code (stmt);
  tree rhs1 = gimple_assign_rhs1 (stmt);
  tree rhs2 = gimple_assign_rhs2 (stmt);
  tree rhs3 = gimple_assign_rhs3 (stmt);

  if (code == COND_EXPR)
    {
      /* 偏执括号：?: 优先级 3。
	 cond 部分：C++ 语法要求 cond 中的 ?: 必须加括号。
	 then/else 部分：可以是任意表达式，?: 右结合，不需括号。
	 外层括号由 emit_inline_expr 或父上下文控制（emit_tree COND_EXPR 也有自己的外层括号）。  */
      int saved_prio = g_parent_op_prio;
      enum tree_code saved_code = g_parent_op_code;
      bool saved_is_rhs = g_parent_is_rhs;

      /* cond: 父优先级 3，但 COND_EXPR/VEC_COND_EXPR 子节点需要强制加括号  */
      enum tree_code cond_code = TREE_CODE (rhs1);
      if (cond_code == COND_EXPR || cond_code == VEC_COND_EXPR)
	{
	  fprintf (out, "(");
	  emit_tree (out, rhs1);
	  fprintf (out, ")");
	}
      else
	{
	  g_parent_op_prio = 3;
	  g_parent_op_code = COND_EXPR;
	  g_parent_is_rhs = false;
	  emit_binary_operand (out, rhs1);
	}
      fprintf (out, " ? ");
      /* then: 父优先级 2（低于 ?: 3），允许嵌套 ?: 和赋值  */
      g_parent_op_prio = 2;
      g_parent_op_code = COND_EXPR;
      g_parent_is_rhs = false;
      emit_binary_operand (out, rhs2);
      fprintf (out, " : ");
      /* else: 父优先级 2，?: 右结合，允许嵌套 ?: 和赋值  */
      g_parent_op_prio = 2;
      g_parent_op_code = COND_EXPR;
      g_parent_is_rhs = false;
      emit_binary_operand (out, rhs3);

      g_parent_op_prio = saved_prio;
      g_parent_op_code = saved_code;
      g_parent_is_rhs = saved_is_rhs;
      return;
    }

  if (code == VEC_COND_EXPR)
    {
      fprintf (out, "/* vec_cond */ ((");
      emit_tree (out, rhs1);
      fprintf (out, ") ? (");
      emit_tree (out, rhs2);
      fprintf (out, ") : (");
      emit_tree (out, rhs3);
      fprintf (out, "))");
      return;
    }

  if (code == BIT_INSERT_EXPR)
    {
      fprintf (out, "/* bit_insert */ (");
      emit_tree (out, rhs1);
      fprintf (out, ")");
      return;
    }

  if (code == WIDEN_MULT_PLUS_EXPR || code == WIDEN_MULT_MINUS_EXPR
      || code == DOT_PROD_EXPR || code == SAD_EXPR)
    {
      const char *p = get_tree_code_name (code);
      fprintf (out, "/* %s */ (((", p);
      emit_tree (out, rhs1);
      fprintf (out, ") * (");
      emit_tree (out, rhs2);
      fprintf (out, ")) + (");
      emit_tree (out, rhs3);
      fprintf (out, "))");
      return;
    }

  if (code == VEC_PERM_EXPR || code == REALIGN_LOAD_EXPR)
    {
      fprintf (out, "/* %s */ (", get_tree_code_name (code));
      emit_tree (out, rhs1);
      fprintf (out, ")");
      return;
    }

  fprintf (out, "/* unhandled ternary %s */ 0", get_tree_code_name (code));
}

/* GIMPLE_CALL 处理  */
static void
emit_gimple_call (FILE *out, gcall *stmt)
{
  tree lhs = gimple_call_lhs (stmt);

  if (gimple_call_internal_p (stmt))
    {
      enum internal_fn ifn = gimple_call_internal_fn (stmt);
      const char *name = internal_fn_name (ifn);
      if (lhs)
	{
	  emit_tree (out, lhs);
	  fprintf (out, " = /* IFN_%s */ 0;\n", name);
	}
      else
	fprintf (out, "/* IFN_%s */;\n", name);
      return;
    }

  if (lhs)
    {
      emit_tree (out, lhs);
      fprintf (out, " = ");
    }

  tree fndecl = gimple_call_fndecl (stmt);

  /* Pattern 3 修复：LHS 是指针类型，但函数返回引用类型。
     GIMPLE 把引用实现为指针，emitter 也把引用类型的 SSA 名声明为 T*。
     但 C++ 中函数返回 T& 时调用表达式类型是 T&，
     不能直接赋值给 T* 变量，必须取地址 &(func(args))。
     典型场景：operator+/add 等返回 const T& 的运算符重载。
     注意：只在 lhs 是 SSA 名（非 RESULT_DECL）时处理，
     避免影响 return 语句的返回槽变量。  */
  bool rhs_needs_addr = false;
  if (lhs
      && TREE_CODE (lhs) == SSA_NAME
      && TREE_TYPE (lhs)
      && (TREE_CODE (TREE_TYPE (lhs)) == POINTER_TYPE
	  || TREE_CODE (TREE_TYPE (lhs)) == REFERENCE_TYPE))
    {
      tree orig_fndecl = gimple_call_fndecl (stmt);
      if (orig_fndecl)
	{
	  tree fnt = TREE_TYPE (orig_fndecl);
	  if (fnt)
	    {
	      tree rt = TREE_TYPE (fnt);
	      if (rt && TREE_CODE (rt) == REFERENCE_TYPE)
		rhs_needs_addr = true;
	    }
	}
    }
  /* 注意:rhs_needs_addr 输出 "&(" 移到 fndecl 重定向之后,
     因为重定向到 clone (.part./.isra.) 后,clone 的返回类型可能不再是
     REFERENCE_TYPE (如 .part. 通常 void),此时不应输出 &(。  */

  /* operator new 返回 void*，但 lhs 通常是指针类型（short*, double* 等）。
     C++ 中 void* 不能隐式转其他指针类型（-fpermissive 下是警告但 -fno-permissive 是错误），
     需要显式 cast: lhs = (T*)::operator new(...);  */
  bool needs_new_cast = false;
  if (lhs && TREE_TYPE (lhs)
      && TREE_CODE (TREE_TYPE (lhs)) == POINTER_TYPE)
    {
      tree fn_peek = gimple_call_fndecl (stmt);
      if (fn_peek && DECL_NAME (fn_peek))
	{
	  const char *peek_name = IDENTIFIER_POINTER (DECL_NAME (fn_peek));
	  if (strcmp (peek_name, "operator new") == 0
	      || strcmp (peek_name, "operator new []") == 0)
	    needs_new_cast = true;
	}
    }
  if (needs_new_cast)
    {
      fprintf (out, "(");
      emit_type (out, TREE_TYPE (lhs));
      fprintf (out, ")");
    }

  /* IPA-CP 克隆重定向：cgraph 边可能指向克隆版本（如 vec_add.constprop.0），
     但 gcall 中的 fndecl 仍是原始函数。
     通过 cgraph 边查找实际被调用者，如果是克隆则使用克隆的 fndecl。
     同时保存 edge 和 callee_cnode，用于后续参数索引映射。  */
  bool is_clone = false;
  cgraph_edge *clone_edge = NULL;
  /* 检查 clone 是否能正确替代原函数:
     .part. clone 可能把原函数的"返回引用"逻辑外联,clone 自己返回 void。
     若原函数返回 REFERENCE_TYPE 而 clone 返回 void,且 lhs 存在,
     重定向会丢失返回值语义 (lhs = void_call() 非法),
     此时应跳过重定向,保持原函数调用 (lhs = &(orig_func()) 正确)。
     注意:只对 .part. clone 跳过,.isra./.constprop. 是参数特化,
     返回引用语义应保留,且原函数已被 IPA-SRA 改名,跳过会导致调用点未声明。  */
  auto clone_preserves_ret = [] (tree orig_fn, tree clone_fn) -> bool {
    if (!orig_fn || !clone_fn) return true;
    tree orig_fnt = TREE_TYPE (orig_fn);
    tree clone_fnt = TREE_TYPE (clone_fn);
    if (!orig_fnt || !clone_fnt) return true;
    tree orig_rt = TREE_TYPE (orig_fnt);
    tree clone_rt = TREE_TYPE (clone_fnt);
    if (orig_rt && TREE_CODE (orig_rt) == REFERENCE_TYPE
	&& (!clone_rt || clone_rt == void_type_node))
      {
	/* 只对 .part. clone 跳过:.part. 是外联 clone,不返回原函数的值。
	   .isra./.constprop. 是参数特化,返回引用应保留。  */
	if (DECL_ASSEMBLER_NAME_SET_P (clone_fn))
	  {
	    const char *asm_name =
	      IDENTIFIER_POINTER (DECL_ASSEMBLER_NAME (clone_fn));
	    if (strstr (asm_name, ".part."))
	      return false;
	  }
      }
    return true;
  };
  if (cfun && cfun->decl)
    {
      cgraph_node *caller = cgraph_node::get (cfun->decl);
      if (caller)
	{
	  cgraph_edge *edge = caller->get_edge (stmt);
	  if (edge && edge->callee)
	    {
	      tree callee_decl = edge->callee->decl;
      /* 跳过参数被 strip 的 .part. clone：pass_split_functions 的外联 cold 分支，
		 参数被 strip，不能作为外部调用的目标。
		 典型场景：absMul 被 split 成 absMul + absMul.part.0，
		 cgraph edge 可能错误地指向 .part.0，导致丢失参数。
		 但 .part.N_constprop_M_isra_K 等 IPA-CP 进一步 clone 保留参数，
		 可以作为重定向目标。用参数数量判断。  */
      bool is_part_clone = false;
      if (callee_decl && DECL_ASSEMBLER_NAME_SET_P (callee_decl))
	{
	  const char *asm_s =
		IDENTIFIER_POINTER (DECL_ASSEMBLER_NAME (callee_decl));
	  if (asm_s && strstr (asm_s, ".part.")
	      && clone_args_reduced (fndecl, callee_decl))
	    is_part_clone = true;
	}
      if (getenv ("GTP_DEBUG_CLONE") && callee_decl
	  && DECL_ASSEMBLER_NAME_SET_P (callee_decl))
	{
	  const char *orig_asm = (DECL_ASSEMBLER_NAME_SET_P (fndecl))
	    ? IDENTIFIER_POINTER (DECL_ASSEMBLER_NAME (fndecl)) : "(noasm)";
	  const char *cal_asm = IDENTIFIER_POINTER (DECL_ASSEMBLER_NAME (callee_decl));
	  if (strstr (orig_asm, "absMul") || strstr (cal_asm, "absMul"))
	    fprintf (stderr,
		     "[CALL_EDGE] orig=%s callee=%s is_part=%d preserves_ret=%d\n",
		     orig_asm, cal_asm, (int) is_part_clone,
		     (int) clone_preserves_ret (fndecl, callee_decl));
	}
	      if (callee_decl && callee_decl != fndecl
		  && !is_part_clone
		  && clone_preserves_ret (fndecl, callee_decl))
		{
		  fndecl = callee_decl;
		  is_clone = true;
		  clone_edge = edge;
		}
	    }
	}
    }

  /* edge 反查失败时的全局映射回退：
     场景：cfun 为 NULL、edge 未建立、edge->callee 为 NULL、
     或 callee_decl == fndecl（edge 未重定向但实际有 clone 存在）。
     通过 g_clone_map 查 fndecl 是否有对应 clone decl，
     若有则改用 clone decl 并标记 is_clone。  */
  if (!is_clone && fndecl)
    {
      tree clone_decl = lookup_clone_for (fndecl);
      bool clone_is_part = false;
      if (clone_decl && DECL_ASSEMBLER_NAME_SET_P (clone_decl))
	{
	  const char *asm_s =
	    IDENTIFIER_POINTER (DECL_ASSEMBLER_NAME (clone_decl));
	  if (asm_s && strstr (asm_s, ".part.")
	      && clone_args_reduced (fndecl, clone_decl))
	    clone_is_part = true;
	}
      if (getenv ("GTP_DEBUG_CLONE") && clone_decl
	  && DECL_ASSEMBLER_NAME_SET_P (clone_decl))
	{
	  const char *orig_asm = (DECL_ASSEMBLER_NAME_SET_P (fndecl))
	    ? IDENTIFIER_POINTER (DECL_ASSEMBLER_NAME (fndecl)) : "(noasm)";
	  const char *cl_asm = IDENTIFIER_POINTER (DECL_ASSEMBLER_NAME (clone_decl));
	  if (strstr (orig_asm, "absMul") || strstr (cl_asm, "absMul"))
	    fprintf (stderr,
		     "[CALL_FALLBACK] orig=%s clone=%s is_part=%d preserves_ret=%d\n",
		     orig_asm, cl_asm, (int) clone_is_part,
		     (int) clone_preserves_ret (fndecl, clone_decl));
	}
      if (clone_decl && clone_decl != fndecl
	  && !clone_is_part
	  && clone_preserves_ret (fndecl, clone_decl))
	{
	  fndecl = clone_decl;
	  is_clone = true;
	  /* clone_edge 保持 NULL；下面取 param_adjustments 时改用 fndecl  */
	}
    }

  /* rhs_needs_addr 修正:重定向到 clone 后,clone 的 GIMPLE 返回类型可能
     从 REFERENCE_TYPE 变为 void (.part. 外联) 或 POINTER_TYPE (引用实现为指针)。
     若最终 fndecl 的返回类型不是 REFERENCE_TYPE,则取消 &( 输出:
     - clone 返回 POINTER_TYPE: lhs = call() 直接得到 T*,赋值正确
     - clone 返回 void: lhs = call() 编译错误,但 &(void_call()) 同样错误,
       保留前者至少不引入新的 lvalue 错误  */
  if (rhs_needs_addr && fndecl)
    {
      tree clone_fnt = TREE_TYPE (fndecl);
      if (clone_fnt)
	{
	  tree clone_rt = TREE_TYPE (clone_fnt);
	  if (!clone_rt || TREE_CODE (clone_rt) != REFERENCE_TYPE)
	    rhs_needs_addr = false;
	}
    }

  /* clone 返回 void 但 lhs 存在的特殊处理:
     .part. clone 把原函数的"返回引用"逻辑外联,clone 自己返回 void,
     但 gcall 仍有 lhs (类型 T*,因为原函数返回 T&)。
     emit ((void)call(...), nullptr) 作为 rhs:
     - call(...) 作为副作用执行 (init 静态变量等)
     - nullptr 赋给 lhs (T* 类型匹配)
     注:此分支与 rhs_needs_addr 互斥 (rhs_needs_addr 已被上面重置为 false)  */
  bool clone_void_with_lhs = false;
  if (lhs && fndecl && !rhs_needs_addr)
    {
      tree clone_fnt = TREE_TYPE (fndecl);
      tree clone_rt = clone_fnt ? TREE_TYPE (clone_fnt) : NULL_TREE;
      if (clone_rt && clone_rt == void_type_node
	  && TREE_CODE (lhs) == SSA_NAME
	  && TREE_TYPE (lhs)
	  && (TREE_CODE (TREE_TYPE (lhs)) == POINTER_TYPE
	      || TREE_CODE (TREE_TYPE (lhs)) == REFERENCE_TYPE))
	clone_void_with_lhs = true;
    }

  if (rhs_needs_addr)
    fprintf (out, "&(");
  if (clone_void_with_lhs)
    fprintf (out, "((void)");

  if (fndecl && DECL_NAME (fndecl))
    {
      const char *name = IDENTIFIER_POINTER (DECL_NAME (fndecl));
      /* Filter C++ ABI runtime and GCC internal symbols.
	 __cxa_atexit and __cxa_guard_ family and __cxa_thread_atexit:
	   static local guard.
	 __ct_comp_ and __dt_comp_: ctor/dtor internal alias.
	 __dso_handle: DSO handle.
	 These symbols are meaningless for functional validation, skip call.  */
      if (strcmp (name, "__cxa_atexit") == 0
	  || strcmp (name, "__cxa_thread_atexit") == 0
	  || strcmp (name, "__cxa_guard_acquire") == 0
	  || strcmp (name, "__cxa_guard_release") == 0
	  || strcmp (name, "__cxa_guard_abort") == 0
	  /* __ct_comp/__dt_comp 是构造/析构内部别名，
	     GIMPLE 中名称带尾随空格（"__ct_comp "），也可能有数字后缀。
	     用 9 字符前缀比较覆盖所有变体。  */
	  || strncmp (name, "__ct_comp", 9) == 0
	  || strncmp (name, "__dt_comp", 9) == 0
	  /* C++ runtime: throw helpers.  */
	  || strcmp (name, "__throw_bad_alloc") == 0
	  || strcmp (name, "__throw_bad_array_new_length") == 0
	  || strcmp (name, "__throw_length_error") == 0
	  || strcmp (name, "__throw_logic_error") == 0
	  || strcmp (name, "__throw_out_of_range_fmt") == 0
	  || strcmp (name, "__throw_out_of_range") == 0
	  || strcmp (name, "__throw_runtime_error") == 0
	  || strcmp (name, "__throw_invalid_argument") == 0
	  || strcmp (name, "__throw_overflow_error") == 0
	  || strcmp (name, "__throw_underflow_error") == 0
	  || strcmp (name, "__throw_bad_cast") == 0
	  || strcmp (name, "__throw_bad_typeid") == 0)
	{
	  if (lhs)
	    {
	      fprintf (out, "/* %s */ 0;\n", name);
	    }
	  else
	    fprintf (out, "/* %s */;\n", name);
	  return;
	}
      /* C++ 全局 operator new/delete：GIMPLE 中函数名带空格
	 ("operator new", "operator delete")。
	 输出 ::operator new(...) / ::operator delete(...) 才是合法 C++。
	 注意 emit_ident_str 会把空格替换为下划线，
	 所以不能依赖默认的 name 输出。  */
      if (strcmp (name, "operator new") == 0
	  || strcmp (name, "operator delete") == 0
	  || strcmp (name, "operator new []") == 0
	  || strcmp (name, "operator delete []") == 0)
	{
	  fprintf (out, "::");
	  /* 原样输出 name（包含空格），不经过 emit_ident_str  */
	  fprintf (out, "%s", name);
	  /* 进入参数输出逻辑（与下方正常 call 一致）  */
	  goto emit_call_args;
	}
      /* 函数名：与 emit_function 保持一致。
	 只对用户自定义函数（非 DECL_EXTERNAL、非 __builtin_*）用 DECL_ASSEMBLER_NAME，
	 避免库函数（memmove, sin 等）和 __builtin_* 被改名。  */
      bool is_main_call = (strcmp (name, "main") == 0);
      bool is_builtin = (strncmp (name, "__builtin", 9) == 0);
      bool is_external = (DECL_EXTERNAL (fndecl) && TREE_PUBLIC (fndecl));
      if (is_main_call || is_builtin || is_external)
	emit_ident_str (out, name);
      else if (DECL_ASSEMBLER_NAME_SET_P (fndecl))
	{
	  const char *asm_s = IDENTIFIER_POINTER (DECL_ASSEMBLER_NAME (fndecl));
	  fprintf (out, "_gcm_");
	  emit_ident_str (out, asm_s);
	}
      else
	emit_ident_str (out, name);
    }
  else
    {
      tree fn = gimple_call_fn (stmt);
      fprintf (out, "(");
      emit_tree (out, fn);
      fprintf (out, ")");
    }

emit_call_args:
  fprintf (out, "(");
  unsigned n = gimple_call_num_args (stmt);
  /* n_orig: 原始 gcall arg 数量（未被 clone 参数数量削减）。
     用于 src_idx 边界检查：adj_params[i].base_index 是原函数参数索引，
     必须用 n_orig 而非 n 来判断边界，否则被特化的参数会被误判为越界
     导致输出 0（如 allocate_constprop_0 的 __n 参数被误输出为 0）。  */
  unsigned n_orig = n;

  /* IPA-CP 克隆函数的参数可能被常量传播移除（如 n 被替换为常量后参数被删除）。
     若 fndecl 是克隆版本且参数数量少于原始调用，按 fndecl 的实际参数数量输出。
     简单策略：若克隆 fndecl 无 DECL_ARGUMENTS，则不输出参数。
     注意：n 用于限制输出 arg 数量，但 src_idx 边界检查用 n_orig。  */
  if (is_clone)
    {
      /* 克隆版本：按 DECL_ARGUMENTS 数量输出参数  */
      unsigned decl_arg_count = 0;
      for (tree a = DECL_ARGUMENTS (fndecl); a; a = DECL_CHAIN (a))
	decl_arg_count++;
      if (decl_arg_count < n)
	n = decl_arg_count;
    }

  /* IPA-CP/IPA-SRA 克隆后，cgraph edge 已指向克隆，但 GIMPLE_CALL 语句
     本身仍是原始参数（IPA-CP 只重定向 edge，不修改 call stmt）。
     需要从 callee 的 clone_info 取 param_adjustments，按 base_index
     映射新参数 i → 原始参数 base_index。
     对于 IPA_PARAM_OP_COPY：新参数 i = 原始参数 base_index
     对于 IPA_PARAM_OP_NEW/SPLIT：无法简单映射，用 i 兜底  */
  ipa_param_adjustments *padjs = NULL;
  if (clone_edge && clone_edge->callee)
    {
      clone_info *info = clone_info::get (clone_edge->callee);
      if (info)
	padjs = info->param_adjustments;
    }
  else if (is_clone && fndecl)
    {
      /* 全局映射回退路径：clone_edge 为 NULL 但 fndecl 是 clone decl。
	 通过 cgraph_node::get(fndecl) 取 clone_info。  */
      cgraph_node *cnode = cgraph_node::get (fndecl);
      if (cnode)
	{
	  clone_info *info = clone_info::get (cnode);
	  if (info)
	    padjs = info->param_adjustments;
	}
    }
  vec<ipa_adjusted_param, va_gc> *adj_params = NULL;
  if (padjs)
    adj_params = padjs->m_adj_params;

  /* 获取形参类型链（用于指针↔引用适配）  */
  tree arg_type_chain = NULL_TREE;
  if (fndecl)
    {
      tree fntype = TREE_TYPE (fndecl);
      if (fntype)
	arg_type_chain = TYPE_ARG_TYPES (fntype);
      /* METHOD_TYPE 跳过 this 参数  */
      if (fntype && TREE_CODE (fntype) == METHOD_TYPE && arg_type_chain)
	arg_type_chain = TREE_CHAIN (arg_type_chain);
    }
  /* 克隆版本用 DECL_ARGUMENTS 更准确  */
  tree decl_arg_chain = NULL_TREE;
  if (fndecl)
    decl_arg_chain = DECL_ARGUMENTS (fndecl);

  /* IPA-SRA clone 的 C++ 签名参数数 = adj_params.length()（克隆签名）。
     非 clone 用 call site 的 n。
     注意：clone 的 call site 可能未被 IPA-SRA 完全变换（n 与 adj_params.length()
     不一致），此时缺失的 arg 用默认值填充。  */
  unsigned n_args = adj_params ? vec_safe_length (adj_params) : n;

  for (unsigned i = 0; i < n_args; ++i)
    {
      if (i) fprintf (out, ", ");
      /* 若有 param_adjustments，按 base_index 映射原始参数索引  */
      unsigned src_idx = i;
      bool is_split = false;
      unsigned split_offset = 0;
      if (adj_params && i < vec_safe_length (adj_params))
	{
	  ipa_adjusted_param *apm = &(*adj_params)[i];
	  if (apm->op == IPA_PARAM_OP_COPY)
	    src_idx = apm->base_index;
	  else if (apm->op == IPA_PARAM_OP_SPLIT)
	    {
	      /* IPA-SRA 拆分：从原参数 base_index 的偏移 unit_offset 处
		 取出子字段作为新参数。  */
	      src_idx = apm->base_index;
	      is_split = true;
	      split_offset = apm->unit_offset;
	    }
	}
      tree arg = (src_idx < n_orig) ? gimple_call_arg (stmt, src_idx) : NULL_TREE;
      /* Fallback: gcall 已被 IPA-SRA 修改为匹配 clone 签名时，
	 base_index 可能超出 n_orig（base_index 是原函数索引）。
	 此时 gcall arg i 已是 clone 参数 i 的值（IPA-SRA 已变换 call site），
	 用 i 作为索引兜底。仅对 COPY 有效（SPLIT 拆分逻辑依赖原参数，不能兜底）。  */
      if (arg == NULL_TREE && !is_split && i < n_orig)
	arg = gimple_call_arg (stmt, i);
      /* 取形参类型：优先用 DECL_ARGUMENTS（克隆版本准确）  */
      tree formal_type = NULL_TREE;
      if (decl_arg_chain)
	{
	  formal_type = TREE_TYPE (decl_arg_chain);
	  decl_arg_chain = DECL_CHAIN (decl_arg_chain);
	}
      else if (arg_type_chain)
	{
	  formal_type = TREE_VALUE (arg_type_chain);
	  arg_type_chain = TREE_CHAIN (arg_type_chain);
	}
      tree arg_type = arg ? TREE_TYPE (arg) : NULL_TREE;

      /* 指针↔引用适配：GIMPLE 中引用即指针，但 C++ 语义不同。
	 注意：emitter 把 REFERENCE_TYPE 的 SSA 名声明为 T*，
	 所以 REFERENCE_TYPE 实参的 SSA 名已经是 T* 变量，
	 不再需要取地址。  */
      bool emitted = false;
      /* IPA-SRA SPLIT 处理：从原参数 base_index 偏移 unit_offset 处
	 取子字段作为新参数。
	 输出 `(*((cast_type*)((char*)<arg_addr> + offset)))`
	 其中 arg_addr 是 &arg（arg 是值类型）或 arg（arg 是指针类型）。
	 典型场景：clone 形参从 vector* 拆解为 short*（取 _M_start 字段），
	 或从含引用字段的 struct 拆解出引用字段为独立参数。  */
      if (is_split && formal_type && arg != NULL_TREE)
	{
	  bool arg_is_ptr = (arg && TREE_TYPE (arg)
			     && TREE_CODE (TREE_TYPE (arg)) == POINTER_TYPE);
	  /* formal_type 是 REFERENCE_TYPE 时，确定 cast_type：
	     - T&  : inner=T,  cast_type=T,  输出 (*(T*)addr)  得 T lvalue,  绑定 T&
	     - T*& : inner=T*, cast_type=T*, 输出 (*(T**)addr) 得 T* lvalue, 绑定 T*&
	     emitter 已把 REFERENCE_TYPE 字段输出为 inner 值类型，
	     所以内存槽位是 inner 类型。外层模板 (*(cast_type*)addr) 会自动加 *,
	     所以 cast_type 应为 inner (不带额外 *)。  */
	  tree cast_type = formal_type;
	  if (TREE_CODE (formal_type) == REFERENCE_TYPE)
	    cast_type = TREE_TYPE (formal_type);
	  /* DEBUG: 调试 SPLIT 路径的 formal_type/cast_type  */
	  if (getenv ("GTP_DEBUG_SPLIT"))
	    {
	      fprintf (stderr, "[SPLIT] formal_code=%s cast_code=%s is_ptr=%d\n",
		       get_tree_code_name (TREE_CODE (formal_type)),
		       cast_type ? get_tree_code_name (TREE_CODE (cast_type))
				 : "(null)",
		       arg_is_ptr);
	    }
	  fprintf (out, "(*(");
	  emit_type (out, cast_type);
	  fprintf (out, "*)((char*)");
	  if (!arg_is_ptr)
	    fprintf (out, "&");
	  emit_tree (out, arg);
	  fprintf (out, " + %u))", split_offset);
	  emitted = true;
	}
      /* arg 为 NULL_TREE：call site 缺失此 arg（IPA-SRA 未完全变换）。
	 输出基于 formal_type 的默认值，保证 C++ 语法合法。
	 - 整数/枚举: 0
	 - 指针: nullptr
	 - 引用: (*(T*)nullptr) (编译期合法，运行期 UB，但调用不会真执行)
	 - 其他/未知: 0  */
      else if (arg == NULL_TREE)
	{
	  if (formal_type)
	    {
	      enum tree_code ftc = TREE_CODE (formal_type);
	      if (ftc == POINTER_TYPE)
		fprintf (out, "nullptr");
	      else if (ftc == REFERENCE_TYPE)
		{
		  /* T& 或 T*& 都用 (*(inner*)nullptr)：
	     - T& : inner=T,  (*(T*)nullptr)   是 T lvalue, 绑定 T&
	     - T*&: inner=T*, (*(T**)nullptr)  是 T* lvalue, 绑定 T*&  */
		  tree inner = TREE_TYPE (formal_type);
		  fprintf (out, "(*(");
		  emit_type (out, inner);
		  fprintf (out, "*)nullptr)");
		}
	      else if (ftc == RECORD_TYPE || ftc == UNION_TYPE)
		{
		  /* 类类型：输出默认构造 T()
		     用 emit_type_name 不带 struct/union 关键字前缀，
		     因为 `struct T()` 在 C++ 中是非法语法（关键字不能
		     出现在类型构造表达式前）。  */
		  if (!emit_type_name (out, formal_type))
		    {
		      /* 匿名 RECORD/UNION：fallback 到 0  */
		      fprintf (out, "0");
		    }
		  fprintf (out, "()");
		}
	      else
		fprintf (out, "0");
	    }
	  else
	    fprintf (out, "0");
	  emitted = true;
	}
      else if (formal_type && arg_type)
	{
	  enum tree_code ftc = TREE_CODE (formal_type);
	  enum tree_code atc = TREE_CODE (arg_type);
	  /* 形参是引用、实参是指针：解引用 *ptr  */
	  if (ftc == REFERENCE_TYPE && atc == POINTER_TYPE)
	    {
	      fprintf (out, "(*");
	      emit_tree (out, arg);
	      fprintf (out, ")");
	      emitted = true;
	    }
	  /* 形参是引用、实参是引用类型：
	     - PARM_DECL 或 default_def(PARM_DECL) 的 SSA_NAME：C++ 中是 T& 别名，
	       传给 T& 形参直接使用，不需解引用
	     - 非 default_def 的 SSA_NAME：emitter 把 REFERENCE_TYPE SSA_NAME
	       声明为 T* (POINTER_TYPE)，传给 T& 形参需解引用 (*ssa_name)
	     - MEM_REF/ADDR_EXPR 等表达式：C++ 输出已是 T lvalue，不解引用  */
	  else if (ftc == REFERENCE_TYPE && atc == REFERENCE_TYPE
		   && TREE_CODE (arg) == SSA_NAME
		   && !SSA_NAME_IS_DEFAULT_DEF (arg))
	    {
	      fprintf (out, "(*");
	      emit_tree (out, arg);
	      fprintf (out, ")");
	      emitted = true;
	    }
	  /* 形参是指针、实参是引用类型：
	     REFERENCE_TYPE 在 C++ 中是引用（T&），不能隐式转 T*。
	     - 若 arg 是 PARM_DECL 或其 default_def SSA 名：C++ 类型是 T&，需要 &arg
	     - 若 arg 是普通 SSA 名：emitter 已声明为 T*，直接输出即可  */
	  else if (ftc == POINTER_TYPE && atc == REFERENCE_TYPE)
	    {
	      bool is_parm = false;
	      if (TREE_CODE (arg) == PARM_DECL)
		is_parm = true;
	      else if (TREE_CODE (arg) == SSA_NAME
		       && SSA_NAME_IS_DEFAULT_DEF (arg))
		{
		  tree var = SSA_NAME_VAR (arg);
		  if (var && TREE_CODE (var) == PARM_DECL)
		    is_parm = true;
		}
	      if (is_parm)
		{
		  fprintf (out, "(&");
		  emit_tree (out, arg);
		  fprintf (out, ")");
		}
	      else
		emit_tree (out, arg);
	      emitted = true;
	    }
	  /* IPA-SRA：形参是值类型（非指针非引用），实参是指针。
	     IPA-SRA 把 callee 形参从 const T& 改为 T，但 call site 未同步。
	     需要：
	     - 实参是 ADDR_EXPR（可能被 cast 包裹）：剥离 ADDR_EXPR，输出内部变量
	     - 实参是指针（非 ADDR_EXPR）：解引用 *ptr  */
	  else if (ftc != POINTER_TYPE && ftc != REFERENCE_TYPE
		   && atc == POINTER_TYPE)
	    {
	      tree stripped = arg;
	      /* 剥离 NOP_EXPR/CONVERT_EXPR cast  */
	      while (stripped
		     && (TREE_CODE (stripped) == NOP_EXPR
			 || TREE_CODE (stripped) == CONVERT_EXPR))
		stripped = TREE_OPERAND (stripped, 0);
	      if (stripped && TREE_CODE (stripped) == ADDR_EXPR)
		{
		  tree inner = TREE_OPERAND (stripped, 0);
		  emit_tree (out, inner);
		}
	      else
		{
		  fprintf (out, "(*");
		  emit_tree (out, arg);
		  fprintf (out, ")");
		}
	      emitted = true;
	    }
	  /* IPA-SRA：形参是指针，实参是聚合类型（RECORD_TYPE）。
	     IPA-SRA 把 callee 形参从 SpanTy/ViewTy 改为 short unsigned int*
	     （只取第一个指针字段 ptr），但 call site 仍传整个聚合。
	     修复：输出 arg.ptr 提取第一个指针字段。
	     仅当聚合第一个数据字段是指针类型时适用。
	     注意：C++ 类的 TYPE_FIELDS 第一个可能是成员函数（FUNCTION_DECL），
	     需要遍历找到第一个 FIELD_DECL。  */
	  else if (ftc == POINTER_TYPE && atc == RECORD_TYPE)
	    {
	      tree field = TYPE_FIELDS (arg_type);
	      while (field && TREE_CODE (field) != FIELD_DECL)
		field = TREE_CHAIN (field);
	      if (field
		  && TREE_TYPE (field)
		  && TREE_CODE (TREE_TYPE (field)) == POINTER_TYPE)
		{
		  emit_tree (out, arg);
		  fprintf (out, ".ptr");
		  emitted = true;
		}
	    }
	  /* IPA-SRA：形参和实参都是指针，但指向类型不同。
	     典型场景：callee 形参从 vector* 拆解为 short*（取 _M_start 字段），
	     但 call site 仍传 vector*。
	     修复：加显式 cast `(formal_type)arg`，让 C++ 接受。
	     注意：这是 IPA-SRA 字段路径未传播到 call site 的兜底方案，
	     运行时行为可能不正确（callee 会按 short* 访问 vector 对象的
	     内存起始，而非 _M_start 字段）。  */
	  else if (ftc == POINTER_TYPE && atc == POINTER_TYPE
		   && TYPE_MAIN_VARIANT (TREE_TYPE (formal_type))
		      != TYPE_MAIN_VARIANT (TREE_TYPE (arg_type)))
	    {
	      fprintf (out, "(");
	      emit_type (out, formal_type);
	      fprintf (out, ")");
	      emit_tree (out, arg);
	      emitted = true;
	    }
	}
      if (!emitted)
	emit_tree (out, arg);
    }
  fprintf (out, ")");
  if (rhs_needs_addr)
    fprintf (out, ")");
  if (clone_void_with_lhs)
    fprintf (out, ", nullptr)");
  fprintf (out, ";\n");
}

/* GIMPLE_COND 处理：if (lhs op rhs) goto true_bb; else goto false_bb;
   PHI 赋值按边分组插入。  */
static void
emit_gimple_cond (FILE *out, gcond *stmt, basic_block bb)
{
  tree lhs = gimple_cond_lhs (stmt);
  tree rhs = gimple_cond_rhs (stmt);
  enum tree_code code = gimple_cond_code (stmt);
  const char *op = op_symbol_code (code);

  /* 检测 lhs/rhs 类型不匹配：一边是指针，另一边是聚合值类型或引用到聚合。
     典型场景：IPA-SRA 把 callee 的 vector& 形参改为 vector 值，
     但比较 `__x == _this` 中 _this 仍是 vector*。
     修复策略：
     - 引用(T&) vs 指针(T*)：对引用边加 `&`（取地址），因为 GIMPLE 中
       引用底层是指针，比较的是指针值（地址），不是值。
     - 聚合值(T) vs 指针(T*)：对指针边加 `*`（解引用），因为两边都是值。
     注意：只在两边都是聚合类型（RECORD_TYPE 等）时处理，
     避免影响指针与整数（NULL）的比较。  */
  auto is_agg_or_ref_to_agg = [] (tree t) -> bool {
    if (!t) return false;
    enum tree_code c = TREE_CODE (t);
    if (c == RECORD_TYPE || c == UNION_TYPE || c == ARRAY_TYPE)
      return true;
    if (c == REFERENCE_TYPE)
      {
	tree inner = TREE_TYPE (t);
	if (inner && (TREE_CODE (inner) == RECORD_TYPE
		      || TREE_CODE (inner) == UNION_TYPE
		      || TREE_CODE (inner) == ARRAY_TYPE))
	  return true;
      }
    return false;
  };
  bool lhs_is_ptr = (lhs && TREE_TYPE (lhs)
		     && TREE_CODE (TREE_TYPE (lhs)) == POINTER_TYPE);
  bool rhs_is_ptr = (rhs && TREE_TYPE (rhs)
		     && TREE_CODE (TREE_TYPE (rhs)) == POINTER_TYPE);
  bool lhs_is_ref = (lhs && TREE_TYPE (lhs)
		     && TREE_CODE (TREE_TYPE (lhs)) == REFERENCE_TYPE);
  bool rhs_is_ref = (rhs && TREE_TYPE (rhs)
		     && TREE_CODE (TREE_TYPE (rhs)) == REFERENCE_TYPE);
  bool lhs_is_agg = lhs && is_agg_or_ref_to_agg (TREE_TYPE (lhs));
  bool rhs_is_agg = rhs && is_agg_or_ref_to_agg (TREE_TYPE (rhs));
  /* 引用 vs 指针：对引用边加 &（取地址，比较指针值）  */
  bool addr_lhs = (lhs_is_ref && rhs_is_ptr);
  bool addr_rhs = (rhs_is_ref && lhs_is_ptr);
  /* 聚合值 vs 指针：对指针边加 *（解引用），仅当另一边不是引用时  */
  bool deref_lhs = (lhs_is_ptr && rhs_is_agg && !rhs_is_ref);
  bool deref_rhs = (rhs_is_ptr && lhs_is_agg && !lhs_is_ref);

  /* 偏执括号：cond 中的 lhs/rhs 父上下文设置。
     比较运算优先级 9-10，内联的二元运算（如 PLUS_EXPR 优先级 12）若优先级更高，
     不需外层括号。emit_cond_op 封装 save/restore 逻辑。  */
  auto emit_cond_op = [&] (tree node, bool is_rhs, enum tree_code pcode) {
    int saved_prio = g_parent_op_prio;
    enum tree_code saved_code = g_parent_op_code;
    bool saved_is_rhs = g_parent_is_rhs;
    g_parent_op_prio = op_priority (pcode);
    g_parent_op_code = pcode;
    g_parent_is_rhs = is_rhs;
    emit_binary_operand (out, node);
    g_parent_op_prio = saved_prio;
    g_parent_op_code = saved_code;
    g_parent_is_rhs = saved_is_rhs;
  };

  edge true_edge, false_edge;
  extract_true_false_edges_from_block (bb, &true_edge, &false_edge);

  basic_block true_bb = true_edge ? true_edge->dest : NULL;
  basic_block false_bb = false_edge ? false_edge->dest : NULL;

  /* 判断 true/false 边是否 fall-through 到下一个 BB。
     若是，可输出单分支 goto，减少 else 块和成对 goto。
     使用 RPO 顺序判断（处理嵌套循环时 BB index 顺序与执行顺序不一致）。  */
  bool true_fallthru = (true_edge && true_bb
			&& true_bb != EXIT_BLOCK_PTR_FOR_FN (cfun)
			&& cpp_is_fall_through (bb, true_bb));
  bool false_fallthru = (false_edge && false_bb
			 && false_bb != EXIT_BLOCK_PTR_FOR_FN (cfun)
			 && cpp_is_fall_through (bb, false_bb));

  /* true 是 fall-through：输出 if (!cond) goto false_bb;  */
  if (true_fallthru && false_bb
      && false_bb != EXIT_BLOCK_PTR_FOR_FN (cfun))
    {
      enum tree_code neg_code = invert_tree_comparison (code, false);
      const char *neg_op = (neg_code != ERROR_MARK)
			    ? op_symbol_code (neg_code) : NULL;
      if (neg_op && strcmp (neg_op, "<<< ??? >>>") != 0)
	{
	  /* false 分支 PHI 赋值先输出（goto 之前）  */
	  emit_phi_assignments_for_edge (out, bb, false_bb);
	  fprintf (out, "if (");
	  if (deref_lhs) fprintf (out, "(*");
      if (addr_lhs) fprintf (out, "(&");
      emit_cond_op (lhs, false, neg_code);
      if (deref_lhs) fprintf (out, ")");
      if (addr_lhs) fprintf (out, ")");
      fprintf (out, " %s ", neg_op);
      if (deref_rhs) fprintf (out, "(*");
      if (addr_rhs) fprintf (out, "(&");
      emit_cond_op (rhs, true, neg_code);
      if (deref_rhs) fprintf (out, ")");
      if (addr_rhs) fprintf (out, ")");
	  fprintf (out, ") goto L_%d;\n", false_bb->index);
	  /* true 分支的 PHI 赋值（fall-through 时执行）  */
	  if (true_bb)
	    emit_phi_assignments_for_edge (out, bb, true_bb);
	  return;
	}
    }

  /* false 是 fall-through：输出 if (cond) goto true_bb;  */
  if (false_fallthru && true_bb
      && true_bb != EXIT_BLOCK_PTR_FOR_FN (cfun))
    {
      /* true 分支 PHI 赋值先输出（goto 之前）  */
      if (true_bb)
	emit_phi_assignments_for_edge (out, bb, true_bb);
      fprintf (out, "if (");
      if (deref_lhs) fprintf (out, "(*");
      if (addr_lhs) fprintf (out, "(&");
      emit_cond_op (lhs, false, code);
      if (deref_lhs) fprintf (out, ")");
      if (addr_lhs) fprintf (out, ")");
      fprintf (out, " %s ", op);
      if (deref_rhs) fprintf (out, "(*");
      if (addr_rhs) fprintf (out, "(&");
      emit_cond_op (rhs, true, code);
      if (deref_rhs) fprintf (out, ")");
      if (addr_rhs) fprintf (out, ")");
      fprintf (out, ") goto L_%d;\n", true_bb->index);
      /* false 分支的 PHI 赋值（fall-through 时执行）  */
      if (false_bb)
	emit_phi_assignments_for_edge (out, bb, false_bb);
      return;
    }

  /* 默认：输出完整 if/else  */
  fprintf (out, "if (");
  if (deref_lhs) fprintf (out, "(*");
  if (addr_lhs) fprintf (out, "(&");
  emit_cond_op (lhs, false, code);
  if (deref_lhs) fprintf (out, ")");
  if (addr_lhs) fprintf (out, ")");
  fprintf (out, " %s ", op);
  if (deref_rhs) fprintf (out, "(*");
  if (addr_rhs) fprintf (out, "(&");
  emit_cond_op (rhs, true, code);
  if (deref_rhs) fprintf (out, ")");
  if (addr_rhs) fprintf (out, ")");
  fprintf (out, ") {\n");

  /* true 分支的 PHI 赋值  */
  if (true_bb)
    emit_phi_assignments_for_edge (out, bb, true_bb);

  if (true_bb && true_bb != EXIT_BLOCK_PTR_FOR_FN (cfun))
    fprintf (out, "  goto L_%d;\n", true_bb->index);
  else
    fprintf (out, "  /* true exit */\n");

  fprintf (out, "} else {\n");

  /* false 分支的 PHI 赋值  */
  if (false_bb)
    emit_phi_assignments_for_edge (out, bb, false_bb);

  if (false_bb && false_bb != EXIT_BLOCK_PTR_FOR_FN (cfun))
    fprintf (out, "  goto L_%d;\n", false_bb->index);
  else
    fprintf (out, "  /* false exit */\n");

  fprintf (out, "}\n");
}

/* GIMPLE_RETURN 处理  */
static void
emit_gimple_return (FILE *out, greturn *stmt)
{
  tree t = gimple_return_retval (stmt);
  if (t)
    {
      /* Pattern 2 修复：返回值 SSA 名在 GIMPLE 中是指针/引用类型，
	 emitter 把 REFERENCE_TYPE 的 SSA 名声明为 T*。
	 - 函数返回值类型（T）：return *ptr（RVO 返回槽指针）
	 - 函数返回引用类型（T&）：return *ptr（C++ 中 T* 不能隐式转 T&）
	 - 函数返回指针类型（T*）：return ptr（不需要解引用）  */
      bool need_deref = false;
      /* 扩展：t 可以是 SSA_NAME 或 cast 表达式（CONVERT_EXPR/NOP_EXPR）。
	 GIMPLE 中返回引用类型时常返回 (T*)&var 形式，
	 此时 t 的 TREE_TYPE 是 POINTER_TYPE，但函数返回 T&，
	 需要解引用 *ptr 才能赋给 T&。  */
      if (TREE_TYPE (t)
	  && (TREE_CODE (TREE_TYPE (t)) == POINTER_TYPE
	      || TREE_CODE (TREE_TYPE (t)) == REFERENCE_TYPE)
	  && cfun && cfun->decl)
	{
	  tree fnt = TREE_TYPE (cfun->decl);
	  if (fnt)
	    {
	      tree rt = TREE_TYPE (fnt);
	      if (rt && TREE_CODE (rt) != POINTER_TYPE)
		need_deref = true;
	    }
	}
      fprintf (out, "return ");
      if (need_deref)
	fprintf (out, "(*");
      /* 顶层 return 值：若值是内联 SSA 名，不加外层括号（避免 return (a+b);）  */
      bool saved = cpp_inline_no_paren;
      cpp_inline_no_paren = true;
      emit_tree (out, t);
      cpp_inline_no_paren = saved;
      if (need_deref)
	fprintf (out, ")");
      fprintf (out, ";\n");
    }
  else
    fprintf (out, "return;\n");
}

/* GIMPLE_GOTO 处理：goto bb_<dest>;
   PHI 赋值先输出（单后继）。  */
static void
emit_gimple_goto (FILE *out, ggoto *stmt)
{
  tree label = gimple_goto_dest (stmt);
  basic_block dest = label_to_block (cfun, label);
  if (dest && dest != EXIT_BLOCK_PTR_FOR_FN (cfun))
    fprintf (out, "goto L_%d;\n", dest->index);
  else
    {
      fprintf (out, "goto ");
      emit_label_name (out, label);
      fprintf (out, ";\n");
    }
}

/* GIMPLE_LABEL 处理：输出标签（用作 bb_<index> 的别名）  */
static void
emit_gimple_label (FILE *out, glabel *stmt)
{
  tree label = gimple_label_label (stmt);
  emit_label_name (out, label);
  fprintf (out, ":\n");
}

/* GIMPLE_SWITCH 处理  */
static void
emit_gimple_switch (FILE *out, gswitch *stmt, basic_block bb)
{
  tree index = gimple_switch_index (stmt);
  unsigned n = gimple_switch_num_labels (stmt);

  fprintf (out, "switch (");
  emit_tree (out, index);
  fprintf (out, ") {\n");
  for (unsigned i = 0; i < n; ++i)
    {
      tree elt = gimple_switch_label (stmt, i);
      tree low = CASE_LOW (elt);
      tree high = CASE_HIGH (elt);
      tree lab = CASE_LABEL (elt);
      basic_block case_bb = label_to_block (cfun, lab);

      if (low && high)
	{
	  fprintf (out, "  case ");
	  emit_tree (out, low);
	  fprintf (out, " ... ");
	  emit_tree (out, high);
	  fprintf (out, ": ");
	}
      else if (low)
	{
	  fprintf (out, "  case ");
	  emit_tree (out, low);
	  fprintf (out, ": ");
	}
      else
	fprintf (out, "  default: ");

      /* PHI 赋值  */
      if (case_bb)
	{
	  fprintf (out, "{\n");
	  emit_phi_assignments_for_edge (out, bb, case_bb);
	  if (case_bb != EXIT_BLOCK_PTR_FOR_FN (cfun))
	    fprintf (out, "    goto L_%d;\n", case_bb->index);
	  fprintf (out, "  }\n");
	}
      else
	{
	  fprintf (out, "goto ");
	  emit_label_name (out, lab);
	  fprintf (out, ";\n");
	}
    }
  fprintf (out, "}\n");
}

/* GIMPLE_BIND 处理：嵌套作用域  */
static void
emit_gimple_bind (FILE *out, gbind *stmt)
{
  gimple_seq body = gimple_bind_body (stmt);
  gimple_stmt_iterator gsi;
  for (gsi = gsi_start (body); !gsi_end_p (gsi); gsi_next (&gsi))
    emit_gimple_stmt (out, gsi_stmt (gsi));
}

/* GIMPLE_ASM 处理  */
static void
emit_gimple_asm (FILE *out, gasm *stmt)
{
  const char *s = gimple_asm_string (stmt);
  fprintf (out, "__asm__ __volatile__(\"");
  if (s)
    {
      for (const char *p = s; *p; ++p)
	{
	  if (*p == '"' || *p == '\\')
	    fprintf (out, "\\%c", *p);
	  else if (*p == '\n')
	    fprintf (out, "\\n");
	  else if (*p == '\t')
	    fprintf (out, "\\t");
	  else
	    fputc (*p, out);
	}
    }
  fprintf (out, "\");\n");
}

/* GIMPLE 语句分发器  */
static void
emit_gimple_stmt (FILE *out, gimple *stmt)
{
  if (!stmt) return;

  switch (gimple_code (stmt))
    {
    case GIMPLE_ASSIGN:
      emit_gimple_assign (out, as_a <gassign *> (stmt));
      break;
    case GIMPLE_CALL:
      emit_gimple_call (out, as_a <gcall *> (stmt));
      break;
    case GIMPLE_COND:
      /* GIMPLE_COND 需要 BB 上下文以提取 true/false 边，
	 由 emit_bb_terminator 单独处理  */
      fprintf (out, "/* cond handled elsewhere */\n");
      break;
    case GIMPLE_RETURN:
      emit_gimple_return (out, as_a <greturn *> (stmt));
      break;
    case GIMPLE_GOTO:
      /* GIMPLE_GOTO 通常由 emit_bb_terminator 处理（需 PHI 赋值）。
	 此处仅在 GIMPLE_BIND 体内出现时作为兜底（不含 PHI 赋值）。  */
      emit_gimple_goto (out, as_a <ggoto *> (stmt));
      break;
    case GIMPLE_LABEL:
      emit_gimple_label (out, as_a <glabel *> (stmt));
      break;
    case GIMPLE_SWITCH:
      fprintf (out, "/* switch handled elsewhere */\n");
      break;
    case GIMPLE_BIND:
      emit_gimple_bind (out, as_a <gbind *> (stmt));
      break;
    case GIMPLE_ASM:
      /* ASM 也作为 terminator 处理（避免 PHI 赋值与 asm 顺序问题）  */
      fprintf (out, "/* asm handled elsewhere */\n");
      break;
    case GIMPLE_NOP:
      break;
    case GIMPLE_DEBUG:
      break;
    case GIMPLE_PHI:
      break;
    case GIMPLE_PREDICT:
      break;
    case GIMPLE_EH_DISPATCH:
      fprintf (out, "/* eh_dispatch */\n");
      break;
    case GIMPLE_RESX:
      fprintf (out, "/* resx */ /* throw */\n");
      break;
    case GIMPLE_TRY:
      fprintf (out, "/* gimple_try */\n");
      break;
    case GIMPLE_CATCH:
      fprintf (out, "/* gimple_catch */\n");
      break;
    case GIMPLE_EH_FILTER:
      fprintf (out, "/* eh_filter */\n");
      break;
    case GIMPLE_TRANSACTION:
      fprintf (out, "/* transaction */\n");
      break;
    case GIMPLE_OMP_PARALLEL:
    case GIMPLE_OMP_TASK:
    case GIMPLE_OMP_FOR:
    case GIMPLE_OMP_SECTIONS:
    case GIMPLE_OMP_SINGLE:
    case GIMPLE_OMP_CRITICAL:
    case GIMPLE_OMP_ATOMIC_LOAD:
    case GIMPLE_OMP_ATOMIC_STORE:
    case GIMPLE_OMP_RETURN:
    case GIMPLE_OMP_CONTINUE:
    case GIMPLE_OMP_SECTIONS_SWITCH:
    case GIMPLE_OMP_MASTER:
    case GIMPLE_OMP_TASKGROUP:
    case GIMPLE_OMP_SECTION:
      fprintf (out, "/* omp stmt: %s */\n",
	       gimple_code_name[gimple_code (stmt)]);
      break;
    default:
      fprintf (out, "/* unsupported gimple code: %d */\n",
	       (int) gimple_code (stmt));
      break;
    }
}

/* ------------------------------------------------------------------ */
/* PHI 节点策略 A                                                      */
/* ------------------------------------------------------------------ */

/* 输出从 pred 到 succ 这条边上应执行的 phi 赋值。
   即：对于 succ BB 中的每个非 virtual PHI，
   找到对应 pred 边的 arg，输出 result = arg;  */
static void
emit_phi_assignments_for_edge (FILE *out, basic_block pred,
			       basic_block succ)
{
  if (succ == NULL || succ == EXIT_BLOCK_PTR_FOR_FN (cfun))
    return;

  for (gphi_iterator gsi = gsi_start_phis (succ);
       !gsi_end_p (gsi);
       gsi_next (&gsi))
    {
      gphi *phi = gsi.phi ();
      tree result = gimple_phi_result (phi);
      if (virtual_operand_p (result))
	continue;

      unsigned nargs = gimple_phi_num_args (phi);
      for (unsigned i = 0; i < nargs; ++i)
	{
	  edge e = gimple_phi_arg_edge (phi, i);
	  if (e->src == pred)
	    {
	      tree def = gimple_phi_arg_def (phi, i);
	      /* 跳过 no-op：canonical(result) == canonical(def)。
		 canonical 已使所有 result 引用输出 def 的 canonical，
		 此赋值无需输出（也修复了循环 header 跳过时退出边 PHI 丢失 bug）。  */
	      tree result_c = ssa_canonical (result);
	      tree def_c = (def && TREE_CODE (def) == SSA_NAME)
			     ? ssa_canonical (def) : def;
	      if (result_c != def_c)
	    {
	      /* 跳过已合并到声明的 entry_path 常量 arg
		 （该常量已在 SSA 声明 "T name = const;" 中输出）。
		 merged SSA 名的 PHI 只有一个常量 arg（entry_path），
		 latch arg 是 SSA_NAME（非常量），不会误跳过。  */
	      bool merged = (ssa_decl_merged
			     && bitmap_bit_p (ssa_decl_merged,
					      SSA_NAME_VERSION (result))
			     && def && TREE_CODE (def) != SSA_NAME);
	      if (!merged)
		{
		      fprintf (out, "  ");
		      emit_tree (out, result);
		      fprintf (out, " = ");
		      /* 指针类型不匹配时，对 RHS 加 cast（与 emit_gimple_assign 一致）。
			 PHI 节点可能合并不同指针类型（如 double* 与 Complex2*），
			 需要显式 cast 否则报 "cannot convert X* to Y*" 错误。  */
		      tree result_type = TREE_TYPE (result);
		      tree def_type = def ? TREE_TYPE (def) : NULL_TREE;
		      bool need_ptr_cast = false;
		      /* GIMPLE 中引用类型（REFERENCE_TYPE）行为类似指针，
			 POINTER_PLUS_EXPR 的结果可能声明为 REFERENCE_TYPE 但实际是指针值。
			 emitter 内联 SSA_NAME 时输出其定义表达式（如 (double*)(...)），
			 此时 cast 到 result_type 是合法的。  */
		      if (result_type && def_type
			  && TREE_CODE (result_type) == POINTER_TYPE
			  && (TREE_CODE (def_type) == POINTER_TYPE
			      || TREE_CODE (def_type) == REFERENCE_TYPE)
			  && TYPE_MAIN_VARIANT (TREE_TYPE (result_type))
			       != TYPE_MAIN_VARIANT (TREE_TYPE (def_type)))
			need_ptr_cast = true;
		      bool saved = cpp_inline_no_paren;
		      cpp_inline_no_paren = true;
		      if (need_ptr_cast)
			{
			  fprintf (out, "(");
			  emit_type (out, result_type);
			  fprintf (out, ")(");
			  emit_tree (out, def);
			  fprintf (out, ")");
			}
		      else
			emit_tree (out, def);
		      cpp_inline_no_paren = saved;
		      fprintf (out, ";\n");
		    }
		}
	      break;
	    }
	}
    }
}

/* 判断 stmt 是否是 BB 的终结语句  */
static bool
is_terminator_p (gimple *stmt)
{
  if (!stmt) return false;
  enum gimple_code gc = gimple_code (stmt);
  return (gc == GIMPLE_GOTO
	  || gc == GIMPLE_COND
	  || gc == GIMPLE_RETURN
	  || gc == GIMPLE_SWITCH
	  || gc == GIMPLE_RESX
	  || gc == GIMPLE_ASM);
}

/* 输出 BB 的所有非终结语句（不含 PHI 与 terminator）。
   返回 terminator 语句（若存在），否则 NULL。  */
static gimple *
emit_bb_non_terminator_stmts (FILE *out, basic_block bb)
{
  gimple *terminator = NULL;
  gimple_stmt_iterator gsi;
  for (gsi = gsi_start_bb (bb); !gsi_end_p (gsi); gsi_next (&gsi))
    {
      gimple *stmt = gsi_stmt (gsi);
      enum gimple_code gc = gimple_code (stmt);

      /* 跳过 PHI（已在前驱 BB 处理）  */
      if (gc == GIMPLE_PHI)
	continue;

      /* 跳过 DEBUG  */
      if (gc == GIMPLE_DEBUG)
	continue;

      if (is_terminator_p (stmt))
	{
	  terminator = stmt;
	  /* terminator 不在此处输出  */
	  continue;
	}

      /* 跳过可内联 SSA 名的定义语句（其表达式已内联到使用处）  */
      if (gc == GIMPLE_ASSIGN)
	{
	  gassign *assign = as_a <gassign *> (stmt);
	  tree lhs = gimple_assign_lhs (assign);
	  if (ssa_is_inlined (lhs))
	    continue;
	  /* 跳过已合并到声明的常量初始化（如 "int i_2 = 0;" 已在声明输出）  */
	  if (ssa_decl_merged
	      && TREE_CODE (lhs) == SSA_NAME
	      && bitmap_bit_p (ssa_decl_merged, SSA_NAME_VERSION (lhs)))
	    continue;
	  /* 跳过纯拷贝 no-op：s_x = s_y 且 canonical(s_x) == canonical(s_y)。
	     canonical 已使所有 s_x 引用输出 s_y，此赋值无需输出。  */
	  if (TREE_CODE (lhs) == SSA_NAME
	      && gimple_assign_rhs_code (assign) == SSA_NAME
	      && gimple_num_ops (assign) == 2)
	    {
	      tree rhs = gimple_assign_rhs1 (assign);
	      if (ssa_canonical (lhs) == ssa_canonical (rhs))
		continue;
	    }
	}

      /* 普通语句：直接调用 emit_gimple_stmt。
	 但 emit_gimple_stmt 内部会输出 "\n"，前导缩进需手动加。  */
      fprintf (out, "  ");
      emit_gimple_stmt (out, stmt);
    }
  return terminator;
}

/* 输出 BB 终结语句（含前驱边 PHI 赋值）  */
static void
emit_bb_terminator (FILE *out, basic_block bb)
{
  gimple *terminator = NULL;
  /* 重新找 terminator  */
  gimple_stmt_iterator gsi;
  for (gsi = gsi_start_bb (bb); !gsi_end_p (gsi); gsi_next (&gsi))
    {
      gimple *stmt = gsi_stmt (gsi);
      if (gimple_code (stmt) == GIMPLE_PHI) continue;
      if (gimple_code (stmt) == GIMPLE_DEBUG) continue;
      if (is_terminator_p (stmt))
	{
	  terminator = stmt;
	  break;
	}
    }

  /* ===== 循环结构化处理 =====
     1. latch BB 的 back-edge（succ == header）：输出 '}' 代替 goto/fall-through
     2. 非 latch BB 的 succ == header（init BB 的 goto header）：跳过 goto  */

  /* 判断 succ 是否是循环 header  */
  cpp_loop_info *loop_as_latch = find_loop_by_latch (bb);
  bool succ_is_header = false;
  basic_block succ_bb = NULL;
  int n_succ_check = bb->succs ? bb->succs->length () : 0;
  if (n_succ_check >= 1)
    {
      /* 优先取非 EH 边：GCC 常把 EH 边排在 succs[0]，但 C 中没有 EH 机制，
	 应走 FALLTHRU 边。否则会误判 succ 是 EH landing pad 而非循环 header。  */
      edge eh_skip = NULL;
      for (int i = 0; i < n_succ_check; ++i)
	{
	  edge cand = (*bb->succs)[i];
	  if (!(cand->flags & EDGE_EH))
	    { eh_skip = cand; break; }
	}
      if (!eh_skip)
	eh_skip = (*bb->succs)[0];
      succ_bb = eh_skip->dest;
      if (succ_bb && succ_bb != EXIT_BLOCK_PTR_FOR_FN (cfun)
	  && is_loop_header (succ_bb))
	succ_is_header = true;
    }

  /* 情况 1：latch 的 back-edge → 输出 '}'  */
  if (loop_as_latch && succ_is_header)
    {
      /* latch 的 back-edge 到 header：输出 '}' 结束 while 块。
	 PHI 赋值（如果有）仍需输出。  */
      if (succ_bb)
	emit_phi_assignments_for_edge (out, bb, succ_bb);
      fprintf (out, "  }\n");

      /* while 退出 BB 检查：while 条件为假时退出到 header 的非 body 边目标。
	 若该目标不是 RPO 中 latch 之后的第一个可见 BB（未被 if/else 消费、
	 非循环 header），则需要显式 goto，否则会 fall-through 到错误位置
	 （如循环内的 if-true 分支 BB 被 RPO 排在 latch 之后）。  */
      basic_block header = loop_as_latch->header;
      edge te, fe;
      extract_true_false_edges_from_block (header, &te, &fe);
      basic_block exit_bb = loop_as_latch->cond_inverted
			    ? (te ? te->dest : NULL)
			    : (fe ? fe->dest : NULL);
      /* while 条件为假时控制流从 header 走到 exit_bb，
	 必须在此处（'}' 之后、goto/fall-through 之前）发射该边的 PHI 赋值。
	 否则 exit_bb 中通过 PHI 合并的变量（如 absAdd 第三段循环的 carry_161）
	 在循环从未执行或多迭代后退出时会处于未初始化状态。  */
      if (exit_bb && exit_bb != EXIT_BLOCK_PTR_FOR_FN (cfun))
	emit_phi_assignments_for_edge (out, header, exit_bb);
      if (exit_bb && exit_bb != EXIT_BLOCK_PTR_FOR_FN (cfun)
	  && cpp_rpo_pos && cpp_rpo_order)
	{
	  int latch_pos = ((unsigned) bb->index < cpp_rpo_pos_size)
			  ? cpp_rpo_pos[bb->index] : -1;
	  /* 找 latch 在 RPO 之后的第一个可见 BB（未被消费、非循环 header）  */
	  basic_block next_visible = NULL;
	  for (int j = latch_pos + 1; j >= 0 && j < cpp_rpo_count; ++j)
	    {
	      basic_block nb = BASIC_BLOCK_FOR_FN (cfun, cpp_rpo_order[j]);
	      if (!nb) continue;
	      if (cpp_consumed_bbs
		  && bitmap_bit_p (cpp_consumed_bbs, nb->index))
		continue;
	      if (is_loop_header (nb))
		continue;
	      next_visible = nb;
	      break;
	    }
	  if (next_visible != exit_bb)
	    {
	      fprintf (out, "  goto L_%d;\n", exit_bb->index);
	      if (cpp_goto_targets)
		bitmap_set_bit (cpp_goto_targets, exit_bb->index);
	    }
	}
      return;
    }

  fprintf (out, "  ");

  if (terminator)
    {
      enum gimple_code gc = gimple_code (terminator);
      switch (gc)
	{
	case GIMPLE_COND:
	  emit_gimple_cond (out, as_a <gcond *> (terminator), bb);
	  break;
	case GIMPLE_RETURN:
	  /* return 边到 EXIT，无 PHI  */
	  emit_gimple_return (out, as_a <greturn *> (terminator));
	  break;
	case GIMPLE_GOTO:
	  {
	    ggoto *g = as_a <ggoto *> (terminator);
	    tree label = gimple_goto_dest (g);
	    basic_block dest = label_to_block (cfun, label);

	    /* 情况 2：非 latch 的 goto header（init BB）→ 跳过 goto  */
	    if (dest && dest != EXIT_BLOCK_PTR_FOR_FN (cfun)
		&& is_loop_header (dest) && !loop_as_latch)
	      {
		/* PHI 赋值仍需输出  */
		emit_phi_assignments_for_edge (out, bb, dest);
		/* 不输出 goto header，while 块会接管控制流  */
		break;
	      }

	    /* PHI 赋值先输出  */
	    if (dest && dest != EXIT_BLOCK_PTR_FOR_FN (cfun))
	      emit_phi_assignments_for_edge (out, bb, dest);
	    fprintf (out, "goto ");
	    if (dest && dest != EXIT_BLOCK_PTR_FOR_FN (cfun))
	      fprintf (out, "L_%d", dest->index);
	    else
	      emit_label_name (out, label);
	    fprintf (out, ";\n");
	    break;
	  }
	case GIMPLE_SWITCH:
	  emit_gimple_switch (out, as_a <gswitch *> (terminator), bb);
	  break;
	case GIMPLE_RESX:
	  fprintf (out, "/* resx */ /* throw */\n");
	  break;
	case GIMPLE_ASM:
	  emit_gimple_asm (out, as_a <gasm *> (terminator));
	  break;
	default:
	  fprintf (out, "/* unknown terminator */\n");
	  break;
	}
    }
  else
    {
      /* 无 terminator：可能是 fall-through  */
      /* 输出 PHI 赋值（针对单后继）  */
      int n_succ = bb->succs ? bb->succs->length () : 0;
      if (n_succ >= 1)
	{
	  /* 优先取非 EH 边：以 call 结尾的 BB，GCC 常把 EH 边排在 succs[0]，
	     但 C 中没有 EH 机制，正常控制流应走 FALLTHRU 边。
	     若盲取 succs[0]，会 emit `goto EH_landing_pad`，导致后续代码
	     不可达（如 main 循环体每个 call 后都跳到 EH 块）。  */
	  edge e = NULL;
	  for (int i = 0; i < n_succ; ++i)
	    {
	      edge cand = (*bb->succs)[i];
	      if (!(cand->flags & EDGE_EH))
		{ e = cand; break; }
	    }
	  if (!e)            /* 全是 EH 边（纯异常处理 BB），退回 succs[0]  */
	    e = (*bb->succs)[0];
	  basic_block succ = e->dest;
	  emit_phi_assignments_for_edge (out, bb, succ);

	  /* 情况 2（fall-through 版）：非 latch 的 fall-through 到 header → 跳过 goto  */
	  if (succ_is_header && !loop_as_latch)
	    {
	      /* 不输出 goto header，while 块会接管控制流  */
	    }
	  else if (succ == EXIT_BLOCK_PTR_FOR_FN (cfun))
	    {
	      /* 到 exit：无需 goto（函数自然结束），
		 但若非 fall-through 需 return  */
	      if (!(e->flags & EDGE_FALLTHRU))
		fprintf (out, "return; /* to exit */\n");
	    }
	  else if (cpp_is_fall_through (bb, succ))
	    {
	      /* 自然 fall-through 到下一个 BB（RPO 顺序）：无需 goto  */
	    }
	  else
	    {
	      fprintf (out, "goto L_%d;\n", succ->index);
	    }
	}
    }
}

/* ------------------------------------------------------------------ */
/* if/else 结构化输出（递归）                                          */
/* ------------------------------------------------------------------ */

/* 递归输出 if/else 结构。
   cond_bb 必须是已识别的结构化 cond（在 cpp_ifs 中）。
   递归处理嵌套 cond（if-else-if 链）。
   所有已输出的 BB（cond_bb + 其分支 BB）标记到 consumed_bbs。  */
static void
emit_if_structure (FILE *out, basic_block cond_bb,
		   bitmap consumed_bbs, bitmap if_merge_targets)
{
  cpp_if_info *info = find_if_by_cond (cond_bb);
  if (!info) return;
  basic_block merge_bb = info->merge_bb;

  /* 找到 cond 语句  */
  gcond *cond_stmt = NULL;
  gimple_stmt_iterator gsi;
  for (gsi = gsi_start_bb (cond_bb); !gsi_end_p (gsi); gsi_next (&gsi))
    {
      gimple *s = gsi_stmt (gsi);
      if (gimple_code (s) == GIMPLE_DEBUG) continue;
      if (gimple_code (s) == GIMPLE_PHI) continue;
      if (is_terminator_p (s))
	{
	  cond_stmt = as_a <gcond *> (s);
	  break;
	}
    }
  if (!cond_stmt) return;

  /* 获取 true/false 后继  */
  edge true_edge, false_edge;
  extract_true_false_edges_from_block (cond_bb, &true_edge, &false_edge);
  basic_block true_bb = true_edge ? true_edge->dest : NULL;
  basic_block false_bb = false_edge ? false_edge->dest : NULL;
  if (!true_bb || !false_bb) return;

  /* 输出 cond_bb 的非终结语句（cond 之前的赋值等）  */
  emit_bb_non_terminator_stmts (out, cond_bb);

  /* 输出 if (cond) {  */
  tree lhs = gimple_cond_lhs (cond_stmt);
  tree rhs = gimple_cond_rhs (cond_stmt);
  enum tree_code code = gimple_cond_code (cond_stmt);
  const char *op = op_symbol_code (code);

  fprintf (out, "  if (");
  emit_binary_operand (out, lhs);
  fprintf (out, " %s ", op);
  emit_binary_operand (out, rhs);
  fprintf (out, ") {\n");

  /* true 分支：先输出 cond_bb → true_bb 的 PHI 赋值  */
  emit_phi_assignments_for_edge (out, cond_bb, true_bb);

  if (find_if_by_cond (true_bb))
    {
      /* true_bb 是嵌套结构化 cond，递归  */
      emit_if_structure (out, true_bb, consumed_bbs, if_merge_targets);
    }
  else
    {
      /* 简单分支体  */
      emit_bb_non_terminator_stmts (out, true_bb);
      emit_phi_assignments_for_edge (out, true_bb, merge_bb);
    }

  fprintf (out, "  } else {\n");

  /* false 分支：先输出 cond_bb → false_bb 的 PHI 赋值  */
  emit_phi_assignments_for_edge (out, cond_bb, false_bb);

  if (find_if_by_cond (false_bb))
    {
      emit_if_structure (out, false_bb, consumed_bbs, if_merge_targets);
    }
  else
    {
      emit_bb_non_terminator_stmts (out, false_bb);
      emit_phi_assignments_for_edge (out, false_bb, merge_bb);
    }

  fprintf (out, "  }\n");

  /* 标记已消费：cond_bb + 两个分支 BB。
     嵌套 cond 的分支 BB 在递归中已标记。  */
  bitmap_set_bit (consumed_bbs, cond_bb->index);
  bitmap_set_bit (consumed_bbs, true_bb->index);
  bitmap_set_bit (consumed_bbs, false_bb->index);

  /* 如果 merge_bb 不是下一个未消费的 BB，需要 goto 到 merge_bb。
     （} 后自然 fall-through 只能到紧邻的下一个未消费 BB）  */
  if (merge_bb && merge_bb != EXIT_BLOCK_PTR_FOR_FN (cfun))
    {
      basic_block next_bb = cond_bb->next_bb;
      while (next_bb && next_bb != EXIT_BLOCK_PTR_FOR_FN (cfun))
	{
	  if (!bitmap_bit_p (consumed_bbs, next_bb->index))
	    break;
	  next_bb = next_bb->next_bb;
	}
      if (next_bb != merge_bb)
	{
	  fprintf (out, "  goto L_%d;\n", merge_bb->index);
	  /* 标记 merge_bb 需要输出标签  */
	  bitmap_set_bit (if_merge_targets, merge_bb->index);
	}
    }
}

/* ------------------------------------------------------------------ */
/* 单函数输出                                                          */
/* ------------------------------------------------------------------ */

/* 获取克隆函数的原始（根）返回类型。
   .part./.isra./.constprop. 克隆在 GIMPLE 中可能将返回类型改为 void,
   但调用点仍按原始返回类型（如 T&）使用。需要回溯 clone_of 链
   找到根函数的返回类型，使 C++ 签名与调用点语义一致。
   若根函数 GIMPLE 返回类型也是 void (RVO/NRVO 情况),
   fallback 到 callers 列表查找 lhs 是 POINTER_TYPE 的调用点,
   用 lhs 的 inner type 构造 REFERENCE_TYPE 作为返回类型。  */
static tree
get_clone_original_return_type (tree fndecl)
{
  if (!fndecl) return NULL_TREE;
  cgraph_node *cn = cgraph_node::get (fndecl);
  if (!cn) return NULL_TREE;
  cgraph_node *orig = cn;
  while (orig->clone_of)
    orig = orig->clone_of;
  if (orig == cn) return NULL_TREE;  /* 非克隆  */
  tree orig_fntype = TREE_TYPE (orig->decl);
  if (!orig_fntype) return NULL_TREE;
  tree orig_ret = TREE_TYPE (orig_fntype);

  /* 若根函数 GIMPLE 返回类型是 REFERENCE_TYPE,直接用
     (POINTER_TYPE 不算:GIMPLE 中 T& 实现为 T*,但 orig_ret 应是 REFERENCE_TYPE)  */
  if (orig_ret && TREE_CODE (orig_ret) == REFERENCE_TYPE)
    return orig_ret;

  /* 根函数 GIMPLE 返回类型也是 void (RVO/NRVO 情况):
     遍历 clone 的所有 callers,找到 lhs 是 POINTER_TYPE 的调用点,
     用 lhs 的 inner type 构造 REFERENCE_TYPE 作为返回类型。
     原理:GIMPLE 中返回 T& 被实现为返回 T*,caller 把 T* 存入 lhs
     (lhs 类型是 POINTER_TYPE),所以 lhs 的 inner type 就是引用的
     inner type,构造 REFERENCE_TYPE(inner) 即得原始返回类型。  */
  for (cgraph_edge *e = cn->callers; e; e = e->next_caller)
    {
      if (!e->call_stmt) continue;
      gimple *stmt = e->call_stmt;
      if (gimple_code (stmt) != GIMPLE_CALL) continue;
      tree lhs = gimple_call_lhs (stmt);
      if (!lhs) continue;
      tree lhs_type = TREE_TYPE (lhs);
      if (!lhs_type) continue;
      if (TREE_CODE (lhs_type) == POINTER_TYPE)
	{
	  tree inner = TREE_TYPE (lhs_type);
	  if (!inner) continue;
	  if (getenv ("GTP_DEBUG_CLONERT"))
	    {
	      const char *cn_name = (DECL_NAME (fndecl)
				     ? IDENTIFIER_POINTER (DECL_NAME (fndecl))
				     : "(noname)");
	      fprintf (stderr,
		       "[CLONERT] clone=%s FALLBACK from caller lhs inner_code=%s\n",
		       cn_name,
		       get_tree_code_name (TREE_CODE (inner)));
	    }
	  return build_reference_type (inner);
	}
    }

  if (getenv ("GTP_DEBUG_CLONERT"))
    {
      const char *cn_name = (DECL_NAME (fndecl)
			     ? IDENTIFIER_POINTER (DECL_NAME (fndecl)) : "(noname)");
      const char *orig_name = (DECL_NAME (orig->decl)
			       ? IDENTIFIER_POINTER (DECL_NAME (orig->decl))
			       : "(noname)");
      fprintf (stderr,
	       "[CLONERT] clone=%s orig=%s orig_ret_code=%s FALLBACK_FAILED\n",
	       cn_name, orig_name,
	       orig_ret ? get_tree_code_name (TREE_CODE (orig_ret)) : "(null)");
    }
  return orig_ret;
}

/* 输出函数前向声明：存储类 + 返回类型 + 名字 + 参数类型列表 + ;
   用于解决 main 调用的函数在后面定义导致的未声明错误。
   参数名不输出（前向声明只需类型）。  */
static void
emit_function_forward_decl (FILE *out, tree fndecl)
{
  if (!fndecl || TREE_CODE (fndecl) != FUNCTION_DECL)
    return;

  /* 存储类（与 emit_function 保持一致）  */
  bool is_main_fn = false;
  {
    tree mname = DECL_NAME (fndecl);
    if (mname && IDENTIFIER_POINTER (mname)
	&& strcmp (IDENTIFIER_POINTER (mname), "main") == 0)
      is_main_fn = true;
  }
  if (is_main_fn)
    ;
  else if (TREE_PUBLIC (fndecl) && DECL_EXTERNAL (fndecl))
    fprintf (out, "extern ");
  else if (TREE_STATIC (fndecl))
    fprintf (out, "static ");
  else if (!TREE_PUBLIC (fndecl))
    fprintf (out, "static ");

  /* 返回类型  */
  tree fntype = TREE_TYPE (fndecl);
  tree ret_type = TREE_TYPE (fntype);
  if (ret_type == NULL_TREE)
    ret_type = void_type_node;
  /* 克隆返回类型修正：.part./.isra./.constprop. 克隆的 GIMPLE 返回类型
     可能是 void (RVO) 或 POINTER_TYPE (引用实现为指针),
     但调用点按原始返回类型 (REFERENCE_TYPE) 使用。  */
  if (ret_type == void_type_node
      || TREE_CODE (ret_type) == POINTER_TYPE)
    {
      tree orig_ret = get_clone_original_return_type (fndecl);
      if (orig_ret && TREE_CODE (orig_ret) == REFERENCE_TYPE)
	ret_type = orig_ret;
    }
  emit_type (out, ret_type);

  /* 函数名（与 emit_function 保持一致：只对用户自定义函数用 DECL_ASSEMBLER_NAME）  */
  fprintf (out, " ");
  tree fd_name = DECL_NAME (fndecl);
  const char *fd_name_str = (fd_name && IDENTIFIER_POINTER (fd_name))
			    ? IDENTIFIER_POINTER (fd_name) : NULL;
  bool is_main_fd = (fd_name_str && strcmp (fd_name_str, "main") == 0);
  bool is_fd_builtin = (fd_name_str && strncmp (fd_name_str, "__builtin", 9) == 0);
  bool is_fd_external = (DECL_EXTERNAL (fndecl) && TREE_PUBLIC (fndecl));
  if (is_main_fd || is_fd_builtin || is_fd_external)
    emit_ident_str (out, fd_name_str);
  else if (DECL_ASSEMBLER_NAME_SET_P (fndecl))
    {
      const char *s = IDENTIFIER_POINTER (DECL_ASSEMBLER_NAME (fndecl));
      fprintf (out, "_gcm_");
      emit_ident_str (out, s);
    }
  else if (fd_name_str)
    emit_ident_str (out, fd_name_str);
  else if (flag_o3_pre_expand_stable_anon)
    fprintf (out, "_anon_fn_u%d", DECL_UID (fndecl));
  else
    fprintf (out, "_anon_fn_%p", (void *) fndecl);

  /* 参数类型列表（不输出参数名）  */
  fprintf (out, "(");
  tree arg = DECL_ARGUMENTS (fndecl);
  bool first = true;
  for (; arg; arg = DECL_CHAIN (arg))
    {
      if (!first) fprintf (out, ", ");
      first = false;
      tree atype = TREE_TYPE (arg);
      if (TREE_CODE (atype) == ARRAY_TYPE)
	{
	  emit_type (out, TREE_TYPE (atype));
	  fprintf (out, "*");
	}
      else
	emit_type (out, atype);
    }
  if (first && TREE_CODE (fntype) == METHOD_TYPE)
    {
      tree cls = TYPE_METHOD_BASETYPE (fntype);
      emit_type (out, cls);
      fprintf (out, "*");
      first = false;
    }
  if (first)
    fprintf (out, "void");
  fprintf (out, ");\n");
}

/* 输出单个函数  */
static void
emit_function (FILE *out, tree fndecl)
{
  if (!fndecl || TREE_CODE (fndecl) != FUNCTION_DECL)
    return;

  struct function *fn = DECL_STRUCT_FUNCTION (fndecl);
  if (!fn || !fn->cfg || !gimple_has_body_p (fndecl))
    return;

  push_cfun (fn);

  /* 构建纯 SSA 名的友好名称映射（按定义语句语义命名）  */
  build_ssa_friendly_names ();

  /* 构建 SSA 名使用计数 + 可内联映射（消除单次使用的传递赋值）  */
  build_ssa_use_counts ();
  build_ssa_inline_stmts ();

  /* 构建 SSA 名声明合并映射（消除 "T x; ...; x = const;" 割裂）  */
  auto_bitmap ssa_decl_merged_ab;
  ssa_decl_merged = ssa_decl_merged_ab;
  build_ssa_decl_merged (ssa_decl_merged);

  /* 构建 SSA 名规范名映射（消除简单等号拷贝/PHI 单一前驱）  */
  build_ssa_canonical_map ();

  /* 识别 while 循环结构（用于消除 goto+if 循环模式）  */
  build_loops ();

  /* 构建 RPO 顺序（用于按执行顺序遍历 BB，保证嵌套循环结构正确）  */
  build_rpo_order ();

  /* 识别 if/else 钻石模式（用于消除 goto+if 条件分支模式）  */
  auto_bitmap consumed_bbs;
  auto_bitmap if_merge_targets;
  build_ifs (consumed_bbs, if_merge_targets);
  /* 预标记被 if 结构消费的 BB，供后续 goto_targets 计算排除  */
  mark_consumed_bbs_for_ifs (consumed_bbs);
  /* 设置全局指针供 emit_bb_terminator 访问  */
  cpp_consumed_bbs = consumed_bbs;

  /* 函数属性。
     main 函数必须是外部链接（C++ 标准），不加 static。
     其他函数：根据 TREE_PUBLIC/TREE_STATIC 决定。
     GCC 内部 main 可能被标记为 TREE_STATIC（static+external），需特殊处理。  */
  bool is_main_fn = false;
  {
    tree mname = DECL_NAME (fndecl);
    if (mname && IDENTIFIER_POINTER (mname)
	&& strcmp (IDENTIFIER_POINTER (mname), "main") == 0)
      is_main_fn = true;
  }
  if (is_main_fn)
    {
      /* main：不加存储类，保持外部链接  */
    }
  else if (TREE_PUBLIC (fndecl) && DECL_EXTERNAL (fndecl))
    fprintf (out, "extern ");
  else if (TREE_STATIC (fndecl))
    fprintf (out, "static ");
  else if (!TREE_PUBLIC (fndecl))
    fprintf (out, "static ");

  /* 返回类型  */
  tree fntype = TREE_TYPE (fndecl);
  tree ret_type = TREE_TYPE (fntype);
  if (ret_type == NULL_TREE)
    ret_type = void_type_node;
  /* 克隆返回类型修正：与 emit_function_forward_decl 保持一致  */
  if (ret_type == void_type_node
      || TREE_CODE (ret_type) == POINTER_TYPE)
    {
      tree orig_ret = get_clone_original_return_type (fndecl);
      if (orig_ret && TREE_CODE (orig_ret) == REFERENCE_TYPE)
	ret_type = orig_ret;
    }
  emit_type (out, ret_type);

  /* 函数名。
     只对用户自定义函数（非 main、非 DECL_EXTERNAL、非 __builtin_*）用
     DECL_ASSEMBLER_NAME（mangled name 唯一），避免以下 redefinition 问题：
     1. IPA clone（IPA-CP / IPA-SRA / partial）的 DECL_NAME 是源代码原名
     2. C++ operator 函数（operator+, operator-）经 emit_ident_str 都变成 operator_
     3. 不同 template 实例化（idit<false>, idit<true>）的 DECL_NAME 相同
     库函数（memmove, sin 等）和 __builtin_* 保持原名。  */
  fprintf (out, " ");
  tree fn_name = DECL_NAME (fndecl);
  const char *fn_name_str = (fn_name && IDENTIFIER_POINTER (fn_name))
			    ? IDENTIFIER_POINTER (fn_name) : NULL;
  bool is_main_fn_name = (fn_name_str && strcmp (fn_name_str, "main") == 0);
  bool is_fn_builtin = (fn_name_str && strncmp (fn_name_str, "__builtin", 9) == 0);
  bool is_fn_external = (DECL_EXTERNAL (fndecl) && TREE_PUBLIC (fndecl));
  if (is_main_fn_name || is_fn_builtin || is_fn_external)
    emit_ident_str (out, fn_name_str);
  else if (DECL_ASSEMBLER_NAME_SET_P (fndecl))
    {
      const char *s = IDENTIFIER_POINTER (DECL_ASSEMBLER_NAME (fndecl));
      fprintf (out, "_gcm_");
      emit_ident_str (out, s);
    }
  else if (fn_name_str)
    emit_ident_str (out, fn_name_str);
  else if (flag_o3_pre_expand_stable_anon)
    fprintf (out, "_anon_fn_u%d", DECL_UID (fndecl));
  else
    fprintf (out, "_anon_fn_%p", (void *) fndecl);

  /* 参数列表  */
  fprintf (out, "(");
  tree arg = DECL_ARGUMENTS (fndecl);
  bool first = true;
  for (; arg; arg = DECL_CHAIN (arg))
    {
      if (!first) fprintf (out, ", ");
      first = false;
      tree atype = TREE_TYPE (arg);
      if (TREE_CODE (atype) == ARRAY_TYPE)
	{
	  /* C 风格：T x[] 转为 T* x  */
	  emit_type (out, TREE_TYPE (atype));
	  fprintf (out, "*");
	}
      else
	emit_type (out, atype);
      fprintf (out, " ");
      emit_decl_name (out, arg);
    }
  if (first && TREE_CODE (fntype) == METHOD_TYPE)
    {
      tree cls = TYPE_METHOD_BASETYPE (fntype);
      emit_type (out, cls);
      fprintf (out, "* /* this */");
      first = false;
    }
  if (first)
    fprintf (out, "void");
  fprintf (out, ")\n");

  /* 函数体开始  */
  fprintf (out, "{\n");

  /* 声明 RESULT_DECL：函数返回值插槽。
     当返回类型非 void 时，GIMPLE 中可能用 RESULT_DECL 接收聚合返回值字段赋值，
     emitter 统一用 _result 名字，需在此声明。
     另外，IPA-SRA RVO clone（返回 void 但首参数是返回类型指针）也需声明 _result。  */
  bool result_declared = false;
  {
    tree fntype_rt = TREE_TYPE (fndecl);
    tree rt_type = fntype_rt ? TREE_TYPE (fntype_rt) : NULL_TREE;
    if (rt_type && rt_type != void_type_node
	&& TREE_CODE (rt_type) != FUNCTION_TYPE
	&& TREE_CODE (rt_type) != METHOD_TYPE)
      {
	tree result_decl = DECL_RESULT (fndecl);
	/* 仅当 RESULT_DECL 真的会被引用时输出声明。
	   判据：返回类型为聚合类型（RECORD/UNION/ARRAY），GIMPLE 会通过
	   RESULT_DECL 写字段；标量返回类型用 SSA 名直接 return。  */
	if (result_decl
	    && rt_type
	    && (TREE_CODE (rt_type) == RECORD_TYPE
		|| TREE_CODE (rt_type) == UNION_TYPE
		|| TREE_CODE (rt_type) == QUAL_UNION_TYPE
		|| TREE_CODE (rt_type) == ARRAY_TYPE
		|| TREE_CODE (rt_type) == COMPLEX_TYPE
		|| TREE_CODE (rt_type) == VECTOR_TYPE))
	  {
	    fprintf (out, "  ");
	    emit_type (out, rt_type);
	    fprintf (out, " _result;\n");
	    result_declared = true;
	  }
      }
  }

  /* IPA-SRA RVO 隐式指针参数绑定：
     IPA-SRA 把返回聚合的函数克隆为 void f(T* rvo_ptr, ...)，
     rvo_ptr 指向调用方的返回槽。emitter 声明本地 _result，
     需将 rvo_ptr 绑定到 &_result，使函数体内 rvo_ptr->field
     写入和 return *rvo_ptr 都作用于本地 _result。
     识别启发式：首参数是指向原始返回类型的指针。  */
  if (is_ipa_clone_fn (fndecl))
    {
      tree orig_ret = get_clone_original_return_type (fndecl);
      tree orig_inner = orig_ret;
      if (orig_inner && TREE_CODE (orig_inner) == REFERENCE_TYPE)
	orig_inner = TREE_TYPE (orig_inner);
      if (orig_inner && orig_inner != void_type_node
	  && (TREE_CODE (orig_inner) == RECORD_TYPE
	      || TREE_CODE (orig_inner) == UNION_TYPE
	      || TREE_CODE (orig_inner) == QUAL_UNION_TYPE
	      || TREE_CODE (orig_inner) == ARRAY_TYPE
	      || TREE_CODE (orig_inner) == COMPLEX_TYPE
	      || TREE_CODE (orig_inner) == VECTOR_TYPE))
	{
	  /* 遍历参数，找类型是"指向 orig_inner 的指针"的参数  */
	  for (tree rvo_arg = DECL_ARGUMENTS (fndecl); rvo_arg;
	       rvo_arg = DECL_CHAIN (rvo_arg))
	    {
	      tree atype = TREE_TYPE (rvo_arg);
	      if (atype && TREE_CODE (atype) == POINTER_TYPE
		  && TREE_TYPE (atype) && orig_inner
		  && (TYPE_MAIN_VARIANT (TREE_TYPE (atype))
		      == TYPE_MAIN_VARIANT (orig_inner)))
		{
		  /* clone 返回 void 时 _result 未声明，需用 orig_inner 声明  */
		  if (!result_declared)
		    {
		      fprintf (out, "  ");
		      emit_type (out, orig_inner);
		      fprintf (out, " _result;\n");
		      result_declared = true;
		    }
		  fprintf (out, "  ");
		  emit_decl_name (out, rvo_arg);
		  fprintf (out, " = &(_result);\n");
		  break;  /* 只处理第一个匹配的参数  */
		}
	    }
	}
    }

  /* 预声明所有 SSA 名（跳过可内联的，它们没有变量引用）  */
  if (gimple_in_ssa_p (fn))
    {
      /* 检查参数列表中是否有 this 参数。
	 IPA-SRA 可能移除 this 参数但保留其 SSA 名（默认定义），
	 这种情况下需在函数内声明 _this 变量。  */
      bool has_this_param = false;
      for (tree arg = DECL_ARGUMENTS (fndecl); arg; arg = DECL_CHAIN (arg))
	{
	  tree aname = DECL_NAME (arg);
	  if (aname && IDENTIFIER_POINTER (aname)
	      && strcmp (IDENTIFIER_POINTER (aname), "this") == 0)
	    {
	      has_this_param = true;
	      break;
	    }
	}
      unsigned ix;
      tree ssa;
      FOR_EACH_SSA_NAME (ix, ssa, fn)
	{
	  if (!ssa) continue;
	  if (virtual_operand_p (ssa))
	    continue;
	  /* 跳过可内联 SSA 名（其定义已内联到使用处，无需声明）  */
	  if (ssa_is_inlined (ssa))
	    continue;
	  /* 跳过已被规范名替换的 SSA 名（其所有引用已输出 canonical，无需声明）  */
	  if (ssa_canonical (ssa) != ssa)
	    continue;
	  /* 跳过默认定义  */
	  if (SSA_NAME_IS_DEFAULT_DEF (ssa))
	    {
	      tree var = SSA_NAME_VAR (ssa);
	      if (var
		  && (TREE_CODE (var) == PARM_DECL
		      || TREE_CODE (var) == RESULT_DECL
		      || TREE_CODE (var) == VAR_DECL)
		  && DECL_NAME (var)
		  && IDENTIFIER_POINTER (DECL_NAME (var)))
		{
		  /* this 参数被 IPA-SRA 移除但 SSA 名仍被引用：
		     保留声明（输出 _this 变量），避免 _this not declared。
		     IPA-SRA 可能把 PARM_DECL 转为 VAR_DECL，检查所有 _DECL 类型。  */
		  if (!has_this_param
		      && strcmp (IDENTIFIER_POINTER (DECL_NAME (var)), "this") == 0)
		    {
		      /* 不 continue，继续输出声明  */
		    }
		  else
		    continue;
		}
	    }
	  tree st = TREE_TYPE (ssa);
      if (st == NULL_TREE)
	st = void_type_node;
      fprintf (out, "  ");
      /* 引用类型的 SSA 名：POINTER_PLUS_EXPR 的 lhs 可能是 T&，
	 但 emitter 已用 emit_pointer_type 输出 T*，
	 声明也必须用 T* 才能匹配赋值。  */
      if (TREE_CODE (st) == REFERENCE_TYPE)
	emit_pointer_type (out, st);
      else
	emit_type (out, st);
      fprintf (out, " ");
      emit_ssa_name (out, ssa);
	  /* RESULT_DECL 默认定义 + REFERENCE_TYPE：IPA-SRA RVO 隐式指针。
	     GCC 把返回聚合的函数转为 void f(T* rvo_ptr, ...)，
	     RESULT_DECL 的默认定义 SSA_NAME 类型变为 REFERENCE_TYPE(T&)，
	     emitter 输出为 T*。需绑定到 &_result，使函数体内通过该 SSA 名
	     写入字段都作用于本地 _result。  */
	  bool ssa_is_rvo_result = false;
	  if (SSA_NAME_IS_DEFAULT_DEF (ssa)
	      && TREE_CODE (st) == REFERENCE_TYPE)
	    {
	      tree var = SSA_NAME_VAR (ssa);
	      if (var && TREE_CODE (var) == RESULT_DECL)
		{
		  tree rt = TREE_TYPE (TREE_TYPE (fndecl));
		  if (rt && rt != void_type_node
		      && (TREE_CODE (rt) == RECORD_TYPE
			  || TREE_CODE (rt) == UNION_TYPE
			  || TREE_CODE (rt) == QUAL_UNION_TYPE
			  || TREE_CODE (rt) == ARRAY_TYPE
			  || TREE_CODE (rt) == COMPLEX_TYPE
			  || TREE_CODE (rt) == VECTOR_TYPE))
		    ssa_is_rvo_result = true;
		}
	    }
	  if (ssa_is_rvo_result)
	    {
	      if (!result_declared)
		{
		  /* 理论上 result_declared 已为 true（返回聚合类型会声明 _result），
		     但防御性处理：若未声明则在此声明。  */
		  tree rt = TREE_TYPE (TREE_TYPE (fndecl));
		  fprintf (out, ";\n  ");
		  emit_type (out, rt);
		  fprintf (out, " _result;\n  ");
		  emit_ssa_name (out, ssa);
		  result_declared = true;
		}
	      fprintf (out, " = &(_result);\n");
	    }
	  else if (ssa_decl_merged
	      && bitmap_bit_p (ssa_decl_merged, SSA_NAME_VERSION (ssa)))
	    {
	      gimple *def = SSA_NAME_DEF_STMT (ssa);
	      gphi *phi = dyn_cast<gphi *> (def);
	      if (phi && cpp_entry_bb)
		{
		  /* 找 entry_bb 对应的常量 arg  */
		  for (unsigned i = 0; i < gimple_phi_num_args (phi); ++i)
		    {
		      edge pe = gimple_phi_arg_edge (phi, i);
		      if (pe->src == cpp_entry_bb)
			{
			  tree arg = gimple_phi_arg_def (phi, i);
			  fprintf (out, " = ");
			  emit_tree (out, arg);
			  break;
			}
		    }
		}
	      fprintf (out, ";\n");
	    }
	  else
	    fprintf (out, ";\n");
	}
    }

  /* 输出局部变量（非 SSA）。
     SSA 模式下标量引用都通过 SSA 名（如 i_2, s_26），原始变量名不被引用，
     且 local_decls 里可能有多个同名 DECL（不同作用域的同名变量），
     直接输出会导致 C++ 重复定义错误。故 SSA 模式下只输出数组/聚合类型
     （这些类型不被 SSA 化，仍通过原始变量名引用）。
     按变量名去重：local_decls 中同名 DECL 只输出第一个，
     避免不同作用域同名变量导致的重复定义。  */
  if (fn->local_decls && !vec_safe_is_empty (fn->local_decls))
    {
      hash_set<const char *> emitted_local_names;
      unsigned ix;
      tree var;
      FOR_EACH_LOCAL_DECL (fn, ix, var)
	{
	  if (!var || TREE_CODE (var) != VAR_DECL) continue;
	  /* 跳过 GCC 预定义标识符的物化变量（__PRETTY_FUNCTION__ 等）。
	     这些不是真正的用户变量，不能作为变量名声明  */
	  tree vn = DECL_NAME (var);
	  if (vn && IDENTIFIER_POINTER (vn))
	    {
	      const char *vname = IDENTIFIER_POINTER (vn);
	      if (strcmp (vname, "__PRETTY_FUNCTION__") == 0
		  || strcmp (vname, "__FUNCTION__") == 0
		  || strcmp (vname, "__func__") == 0)
		continue;
	      /* 按变量名去重：移至 SSA 标量跳过之后（见下方），
		 避免标量版占住 name slot 导致聚合版被错误跳过。  */
	    }
	  /* SSA 模式下只输出不被 SSA 化的变量。
	     数组/聚合/复数/向量类型不被 SSA 化，必须输出声明。
	     标量类型被 SSA 化为 SSA_NAME（如 i_2, s_26），原始变量名不被引用，跳过。
	     例外：标量变量被取地址（TREE_ADDRESSABLE，如 difSplit(&r0, ...) 中的 r0）
	     不能被 SSA 化，必须输出声明，否则 &r0 未声明。
	     匿名 VAR_DECL（无 DECL_NAME）是 GIMPLE 引入的临时变量，始终输出声明。
	     例外：匿名引用类型 VAR_DECL 必须初始化，无法满足，跳过。  */
	  if (gimple_in_ssa_p (fn))
	    {
	      tree vt = TREE_TYPE (var);
	      bool is_anon = (DECL_NAME (var) == NULL_TREE);
	      if (is_anon && vt && TREE_CODE (vt) == REFERENCE_TYPE)
		continue;
	      if (!is_anon
		  && vt && TREE_CODE (vt) != ARRAY_TYPE
		  && TREE_CODE (vt) != RECORD_TYPE
		  && TREE_CODE (vt) != UNION_TYPE
		  && TREE_CODE (vt) != QUAL_UNION_TYPE
		  && TREE_CODE (vt) != COMPLEX_TYPE
		  && TREE_CODE (vt) != VECTOR_TYPE
		  && !TREE_ADDRESSABLE (var))
		continue;
	    }
	  /* 按变量名去重（同名只输出第一个）。
	     放在 SSA 标量跳过之后：SRA 会把同一变量拆成多个同名不同类型的
	     VAR_DECL（如 `double omega1` + `struct C2 omega1`），标量版被 SSA
	     化跳过，聚合版需输出。若去重在 SSA 检查之前，标量版会占住 name
	     slot，聚合版被错误跳过，导致 "omega1 was not declared"。  */
	  if (vn && IDENTIFIER_POINTER (vn))
	    {
	      const char *vname = IDENTIFIER_POINTER (vn);
	      if (emitted_local_names.contains (vname))
		continue;
	      emitted_local_names.add (vname);
	    }
	  fprintf (out, "  ");
	  /* 静态局部变量:GIMPLE 中 TREE_STATIC 标记静态存储期,
	     必须输出 static 关键字,否则:
	     1. 变量变成栈上对象,每次调用重建,语义改变
	     2. 返回引用 (&fft) 变成悬垂引用,运行时段错误
	     3. __cxa_guard_acquire/release 机制失效  */
	  if (TREE_STATIC (var))
	    fprintf (out, "static ");
	  tree vt = TREE_TYPE (var);
	  if (TREE_CODE (vt) == ARRAY_TYPE)
	    {
	      /* 多维数组：递归剥开所有 ARRAY_TYPE 层  */
	      tree base = vt;
	      auto_vec<tree, 4> domains;
	      while (base && TREE_CODE (base) == ARRAY_TYPE)
		{
		  domains.safe_push (TYPE_DOMAIN (base));
		  base = TREE_TYPE (base);
		}
	      emit_type (out, base);
	      fprintf (out, " ");
	      emit_decl_name (out, var);
	      for (unsigned i = 0; i < domains.length (); ++i)
		{
		  tree dom = domains[i];
		  if (dom)
		    {
		      tree max = TYPE_MAX_VALUE (dom);
		      if (max && TREE_CODE (max) == INTEGER_CST)
			{
			  unsigned HOST_WIDE_INT sz = tree_to_uhwi (max) + 1;
			  tree min = TYPE_MIN_VALUE (dom);
			  if (min && TREE_CODE (min) == INTEGER_CST
			      && tree_to_uhwi (min) != 0)
			    sz -= tree_to_uhwi (min);
			  fprintf (out, "[%" PRIu64 "]", (uint64_t) sz);
			}
		      else
			fprintf (out, "[]");
		    }
		  else
		    fprintf (out, "[]");
		}
	    }
	  else
	    {
	      emit_type (out, vt);
	      fprintf (out, " ");
	      emit_decl_name (out, var);
	    }
	  if (DECL_INITIAL (var)
	      && TREE_CODE (DECL_INITIAL (var)) != ERROR_MARK)
	    {
	      fprintf (out, " = ");
	      emit_tree (out, DECL_INITIAL (var));
	    }
	  fprintf (out, ";\n");
	}
    }

  fprintf (out, "\n");

  /* 第一遍：收集被 goto 引用的 BB（非 fall-through 到下一个 BB 的目标）。
     只对这些 BB 输出 bb_X:; 标签，减少机器化痕迹。
     使用 RPO 顺序判断 fall-through（处理嵌套循环时 BB index 顺序与执行顺序不一致）。  */
  auto_bitmap goto_targets;
  {
    for (int rpo_i = 0; rpo_i < cpp_rpo_count; ++rpo_i)
      {
	basic_block b = BASIC_BLOCK_FOR_FN (fn, cpp_rpo_order[rpo_i]);
	if (!b) continue;
	/* 被 if/else 结构消费的 BB 不会发出原始 goto（其控制流由 if 结构接管），
	   跳过其边以避免给 merge_bb 输出多余标签。  */
	if (bitmap_bit_p (consumed_bbs, b->index))
	  continue;
	/* 循环 header 和 latch 的边由 while 结构处理（header 跳过不输出，
	   latch 输出 '}'），不会发出 goto，跳过以避免给 exit BB 输出多余标签。  */
	if (is_loop_header (b) || is_loop_latch (b))
	  continue;
	int n_succ = b->succs ? b->succs->length () : 0;
	for (int i = 0; i < n_succ; ++i)
	  {
	    edge e = (*b->succs)[i];
	    basic_block succ = e->dest;
	    if (succ == EXIT_BLOCK_PTR_FOR_FN (fn))
	      continue;
	    /* 不是 fall-through 到下一个 BB（RPO 顺序）的，需要标签  */
	    if (!cpp_is_fall_through (b, succ))
	      bitmap_set_bit (goto_targets, succ->index);
	  }
      }
  }

  /* 循环 body_start BB 不输出标签（while 块入口不需要标签）。
     但仍需在 goto_targets 中记录，因为 header 的 cond 会 goto 到它（虽然被 while 替代）。
     这里从 goto_targets 中清除 body_start，避免输出多余标签。  */
  for (unsigned i = 0; i < cpp_loops.length (); ++i)
    bitmap_clear_bit (goto_targets, cpp_loops[i].body_start->index);

  /* 预先把所有循环的 exit_bb 加入 goto_targets。
     emit_bb_terminator 在 while 退出时会 goto exit_bb，
     若 exit_bb 在 RPO 中位于 latch 之前，主循环已输出过该 BB，
     需预先标记以保证标签被输出（否则报 label used but not defined）。  */
  for (unsigned i = 0; i < cpp_loops.length (); ++i)
    {
      basic_block header = cpp_loops[i].header;
      edge te, fe;
      extract_true_false_edges_from_block (header, &te, &fe);
      basic_block exit_bb = cpp_loops[i].cond_inverted
			    ? (te ? te->dest : NULL)
			    : (fe ? fe->dest : NULL);
      if (exit_bb && exit_bb != EXIT_BLOCK_PTR_FOR_FN (fn))
	bitmap_set_bit (goto_targets, exit_bb->index);
    }

  /* 设置全局指针供 emit_bb_terminator 标记 while 退出 goto 目标  */
  cpp_goto_targets = goto_targets;

  /* 第二遍：按 RPO 顺序遍历 CFG，输出每个 BB。
     RPO 保证外层循环的 body_start 在内层循环 BB 之前输出，
     嵌套循环结构正确。  */
  basic_block bb;
  for (int rpo_i = 0; rpo_i < cpp_rpo_count; ++rpo_i)
    {
      bb = BASIC_BLOCK_FOR_FN (fn, cpp_rpo_order[rpo_i]);
      if (!bb) continue;
      /* 已被 if/else 结构消费的 BB 跳过（已在 if/else 中输出）  */
      if (bitmap_bit_p (consumed_bbs, bb->index))
	continue;

      /* 循环 header BB 跳过（cond 已作为 while 条件输出）  */
      if (is_loop_header (bb))
	continue;

      /* if/else 钻石模式的 cond BB：输出结构化 if/else。
	 若 cond_bb 同时是循环 body_start，先输出 while(...) { 再输出 if/else。
	 若 cond_bb 是 goto 目标，先输出标签。  */
      if (find_if_by_cond (bb))
	{
	  cpp_loop_info *loop_as_bs = find_loop_by_body_start (bb);
	  if (loop_as_bs)
	    {
	      fprintf (out, "  while (");
	      emit_loop_while_cond (out, loop_as_bs);
	      fprintf (out, ") {\n");
	    }
	  else if (bitmap_bit_p (goto_targets, bb->index))
	    fprintf (out, "L_%d:\n", bb->index);
	  emit_if_structure (out, bb, consumed_bbs, if_merge_targets);
	  fprintf (out, "\n");
	  continue;
	}

      /* 循环 body_start BB：先输出 while 头部，不输出标签  */
      cpp_loop_info *loop = find_loop_by_body_start (bb);
      if (loop)
	{
	  fprintf (out, "  while (");
	  emit_loop_while_cond (out, loop);
	  fprintf (out, ") {\n");
	  /* body_start 不输出 L_X:; 标签  */
	}
      else
	{
	  /* BB 标签：在被 goto 引用或 if/else merge 目标时输出  */
	  if (bitmap_bit_p (goto_targets, bb->index)
	      || bitmap_bit_p (if_merge_targets, bb->index))
	    fprintf (out, "L_%d:\n", bb->index);
	}

      /* 输出非终结语句  */
      emit_bb_non_terminator_stmts (out, bb);

      /* 输出终结语句（含 PHI 赋值）。
	 emit_bb_terminator 内部会处理 latch 的 back-edge（输出 '}'）
	 和非 latch 的 goto header（跳过）。  */
      emit_bb_terminator (out, bb);
    }

  fprintf (out, "}\n\n");

  /* 释放 SSA 名友好名称映射  */
  free_ssa_friendly_names ();
  /* 释放 SSA 名使用计数 + 内联映射  */
  free_ssa_inline_stmts ();
  free_ssa_use_counts ();
  /* 释放 SSA 名规范名映射  */
  free_ssa_canonical_map ();
  /* 释放循环信息  */
  free_loops ();
  /* 释放 RPO 顺序  */
  free_rpo_order ();
  /* 释放 if/else 信息  */
  free_ifs ();
  /* 声明合并 bitmap 由 auto_bitmap 自动释放，置空指针避免野引用  */
  ssa_decl_merged = NULL;
  cpp_entry_bb = NULL;
  cpp_consumed_bbs = NULL;
  cpp_goto_targets = NULL;

  pop_cfun ();
}

/* ------------------------------------------------------------------ */
/* 全局变量输出                                                        */
/* ------------------------------------------------------------------ */

/* 输出单个全局变量  */
static void
emit_global_variable (FILE *out, varpool_node *vnode)
{
  if (!vnode) return;
  tree decl = vnode->decl;
  if (!decl || TREE_CODE (decl) != VAR_DECL) return;

  /* 静态局部变量（DECL_CONTEXT 是 FUNCTION_DECL）的 DECL_NAME 是源代码原名，
     不同函数中的同名静态局部变量（如多个函数中的 tv）会发生 redefinition。
     对此类变量用 DECL_ASSEMBLER_NAME（含函数上下文 mangled name 唯一）。  */
  auto emit_gv_name = [&] (tree d) {
    tree ctx = DECL_CONTEXT (d);
    bool is_static_local = (ctx && TREE_CODE (ctx) == FUNCTION_DECL);
    if (is_static_local && DECL_ASSEMBLER_NAME_SET_P (d))
      {
	const char *s = IDENTIFIER_POINTER (DECL_ASSEMBLER_NAME (d));
	fprintf (out, "_gcm_");
	emit_ident_str (out, s);
      }
    else
      emit_decl_name (out, d);
  };

  /* 属性  */
  if (TREE_PUBLIC (decl) && DECL_EXTERNAL (decl))
    fprintf (out, "extern ");
  else if (TREE_STATIC (decl))
    fprintf (out, "static ");

  tree vt = TREE_TYPE (decl);
  if (TREE_CODE (vt) == ARRAY_TYPE)
    {
      /* 多维数组：递归剥开所有 ARRAY_TYPE 层，输出基本类型 + 名字 + 所有维度。
         如 int a[100][100]：vt=int[100][100], elem=int[100], base=int。
         输出 "int a[100][100]" 而非 "int [100] a[100]"。  */
      tree base = vt;
      /* 收集所有维度（从外到内）  */
      auto_vec<tree, 4> domains;
      while (base && TREE_CODE (base) == ARRAY_TYPE)
	{
	  domains.safe_push (TYPE_DOMAIN (base));
	  base = TREE_TYPE (base);
	}
      emit_type (out, base);
      fprintf (out, " ");
      emit_gv_name (decl);
      /* 输出维度（从外到内，即 domains 的存储顺序）  */
      for (unsigned i = 0; i < domains.length (); ++i)
	{
	  tree dom = domains[i];
	  if (dom)
	    {
	      tree max = TYPE_MAX_VALUE (dom);
	      if (max && TREE_CODE (max) == INTEGER_CST)
		{
		  unsigned HOST_WIDE_INT sz = tree_to_uhwi (max) + 1;
		  tree min = TYPE_MIN_VALUE (dom);
		  if (min && TREE_CODE (min) == INTEGER_CST
		      && tree_to_uhwi (min) != 0)
		    sz -= tree_to_uhwi (min);
		  fprintf (out, "[%" PRIu64 "]", (uint64_t) sz);
		}
	      else
		fprintf (out, "[]");
	    }
	  else
	    fprintf (out, "[]");
	}
    }
  else if (TREE_CODE (vt) == POINTER_TYPE
	   && TREE_CODE (TREE_TYPE (vt)) == FUNCTION_TYPE)
    {
      /* 函数指针：ret_type (*name)(arg_types)。
         避免 emit_type 对 FUNCTION_TYPE 产生 "void (*)(...)* name" 的非法语法
         （原 emit_type 输出 "ret_type (*)(...)"，叠加 decl 名字后语法非法）。  */
      tree ftype = TREE_TYPE (vt);
      emit_type (out, TREE_TYPE (ftype));
      fprintf (out, " (*");
      emit_gv_name (decl);
      fprintf (out, ")(");
      tree args = TYPE_ARG_TYPES (ftype);
      if (!args)
	fprintf (out, "...");
      else
	{
	  bool first = true;
	  for (; args && args != void_list_node; args = TREE_CHAIN (args))
	    {
	      if (first) first = false;
	      else fprintf (out, ", ");
	      emit_type (out, TREE_VALUE (args));
	    }
	  if (first)
	    fprintf (out, "void");
	}
      fprintf (out, ")");
    }
  else
    {
      emit_type (out, vt);
      fprintf (out, " ");
      emit_gv_name (decl);
    }

  /* 初始值  */
  if (DECL_INITIAL (decl)
      && TREE_CODE (DECL_INITIAL (decl)) != ERROR_MARK
      && !DECL_EXTERNAL (decl))
    {
      fprintf (out, " = ");
      emit_tree (out, DECL_INITIAL (decl));
    }
  fprintf (out, ";\n");
}

/* ------------------------------------------------------------------ */
/* 全局变量拓扑排序输出                                                  */
/* ------------------------------------------------------------------ */

/* 从 tree node 递归提取所有 VAR_DECL 引用到 deps bitmap（按 DECL_UID）。
   GCC IR 是 DAG，共享子树常见，用 TREE_VISITED flag 避免指数爆炸，
   访问过的节点记录到 visited_cleanup，调用方负责清理 flag。  */
static void
collect_var_refs (tree node, bitmap deps, auto_vec<tree> *visited_cleanup)
{
  if (!node || node == error_mark_node) return;
  if (TREE_VISITED (node)) return;
  TREE_VISITED (node) = 1;
  visited_cleanup->safe_push (node);

  if (TREE_CODE (node) == VAR_DECL)
    bitmap_set_bit (deps, DECL_UID (node));

  /* CONSTRUCTOR 的 elements 不在 TREE_OPERAND 中，单独遍历  */
  if (TREE_CODE (node) == CONSTRUCTOR)
    {
      vec<constructor_elt, va_gc> *elts = CONSTRUCTOR_ELTS (node);
      if (elts)
	for (unsigned i = 0; i < elts->length (); ++i)
	  collect_var_refs ((*elts)[i].value, deps, visited_cleanup);
      return;
    }

  for (int i = 0; i < TREE_OPERAND_LENGTH (node); ++i)
    {
      tree child = TREE_OPERAND (node, i);
      if (child)
	collect_var_refs (child, deps, visited_cleanup);
    }
}

/* 拓扑排序输出全局变量：先输出初始化表达式引用的变量，再输出当前变量。
   visited 记录已输出的变量，emitting 记录正在输出中的变量（检测循环）。
   all_vnodes 是所有 FOR_EACH_DEFINED_VARIABLE 收集的 vnode 列表，
   用于通过 DECL_UID 反查 vnode（避免 O(n) 全表扫描）。  */
static void
emit_global_variable_ordered (FILE *out, varpool_node *vnode,
			      const auto_vec<varpool_node *> *all_vnodes,
			      bitmap visited, bitmap emitting)
{
  if (!vnode || !vnode->definition) return;
  int uid = DECL_UID (vnode->decl);
  if (bitmap_bit_p (visited, uid)) return;
  if (bitmap_bit_p (emitting, uid))
    return;  /* 循环依赖，跳过避免无限递归  */
  bitmap_set_bit (emitting, uid);

  tree decl = vnode->decl;
  if (decl && DECL_INITIAL (decl)
      && TREE_CODE (DECL_INITIAL (decl)) != ERROR_MARK
      && !DECL_EXTERNAL (decl))
    {
      bitmap deps = BITMAP_ALLOC (NULL);
      auto_vec<tree> visited_cleanup;
      collect_var_refs (DECL_INITIAL (decl), deps, &visited_cleanup);

      /* 清理 TREE_VISITED flag  */
      for (unsigned i = 0; i < visited_cleanup.length (); ++i)
	TREE_VISITED (visited_cleanup[i]) = 0;

      /* 遍历 deps 中的每个 DECL_UID，在 all_vnodes 中查找对应 vnode  */
      bitmap_iterator bi;
      unsigned dep_uid;
      EXECUTE_IF_SET_IN_BITMAP (deps, 0, dep_uid, bi)
	{
	  for (unsigned i = 0; i < all_vnodes->length (); ++i)
	    {
	      varpool_node *candidate = (*all_vnodes)[i];
	      if (candidate && candidate->decl
		  && DECL_UID (candidate->decl) == (int) dep_uid)
		{
		  if (candidate != vnode && candidate->definition)
		    emit_global_variable_ordered (out, candidate, all_vnodes,
						  visited, emitting);
		  break;
		}
	    }
	}

      BITMAP_FREE (deps);
    }

  bitmap_clear_bit (emitting, uid);
  bitmap_set_bit (visited, uid);
  emit_global_variable (out, vnode);
}

/* ------------------------------------------------------------------ */
/* 主入口                                                              */
/* ------------------------------------------------------------------ */

void
gimple_to_cpp_emit_all (FILE *file)
{
  if (!file) return;

  /* asm_out_file 在调用前已被 targetm.asm_out.file_start() 写入汇编指令
     （如 .file "xxx.cpp"）。emitter 要产出纯 C++ 源码，必须先清空文件。
     ftruncate + rewind 清除已有内容。对非普通文件（stdout/管道）无副作用。  */
  int fd = fileno (file);
  if (fd >= 0)
    {
      if (ftruncate (fd, 0) == 0)
	{
	  fflush (file);
	  fseek (file, 0, SEEK_SET);
	}
    }

  /* 建立 IPA clone 全局映射表（IPA-SRA / IPA-CP / partial）。
     emit_gimple_call 中 cgraph edge 反查失败时用作回退。  */
  build_clone_map ();

  /* 文件头注释  */
  fprintf (file,
	   "/* Generated by GCC -fo3-pre-expand.  "
	   "Do not edit.  */\n");
  fprintf (file,
	   "/* This C++20 source encodes the program state after all O3 "
	   "GIMPLE passes.  */\n\n");

  /* 标准 include  */
  fprintf (file, "#include <cstdint>\n");
  fprintf (file, "#include <cstdlib>\n");
  fprintf (file, "#include <cstdio>\n");
  fprintf (file, "#include <cstring>\n");
  fprintf (file, "#include <cassert>\n");
  fprintf (file, "#include <algorithm>\n");
  fprintf (file, "#include <utility>\n");
  fprintf (file, "#include <cmath>\n");
  fprintf (file, "#include <new>\n");
  fprintf (file, "#include <bit>\n");
  /* POSIX：用户代码可能调用 fstat/mmap 等系统调用，
     GIMPLE 中作为 extern 函数引用，需提供声明  */
  fprintf (file, "#include <sys/stat.h>\n");
  fprintf (file, "#include <sys/mman.h>\n");
  fprintf (file, "#include <unistd.h>\n\n");

  /* 提供 std::isnan / std::isinf 等所需 <cmath> 已包含。
     提供 _Complex 等内置支持无需 include。  */

  /* ===== 类型定义输出 =====
     原 emitter 只输出变量声明引用类型名（如 "static struct Complex table[6]"），
     但不输出类型定义本身，导致下游编译器报 "incomplete type" 错误。
     这里从全局变量 + 函数签名递归收集所有命名的 record/union/enum 类型，
     先输出前向声明（处理循环引用），再输出完整定义。  */
  fprintf (file, "/* ===== Type definitions ===== */\n\n");
  {
    bitmap seen_types = BITMAP_ALLOC (NULL);
    auto_vec<tree> all_types;

    /* 从全局变量收集类型  */
    varpool_node *vnode;
    FOR_EACH_DEFINED_VARIABLE (vnode)
      if (vnode->decl && TREE_CODE (vnode->decl) == VAR_DECL)
	collect_referenced_types (TREE_TYPE (vnode->decl), seen_types,
				  &all_types);

    /* 从函数签名收集类型（参数和返回值），同时收集函数体内引用的类型  */
    cgraph_node *cnode;
    FOR_EACH_FUNCTION_WITH_GIMPLE_BODY (cnode)
      {
	tree fndecl = cnode->decl;
	if (!fndecl) continue;
	tree ftype = TREE_TYPE (fndecl);
	if (ftype)
	  {
	    collect_referenced_types (TREE_TYPE (ftype), seen_types,
				      &all_types);
	    for (tree a = TYPE_ARG_TYPES (ftype); a && a != void_list_node;
		 a = TREE_CHAIN (a))
	      collect_referenced_types (TREE_VALUE (a), seen_types,
					&all_types);
	  }

	/* 函数体内引用的类型（local_decls + SSA 名 + RESULT_DECL）。
	   原 emitter 只扫函数签名，遗漏了仅在函数体内使用的类型，
	   导致 "aggregate has incomplete type" 错误。  */
	struct function *fn = DECL_STRUCT_FUNCTION (fndecl);
	if (fn)
	  {
	    /* RESULT_DECL 类型  */
	    tree rt = DECL_RESULT (fndecl);
	    if (rt && TREE_TYPE (rt))
	      collect_referenced_types (TREE_TYPE (rt), seen_types,
					&all_types);

	    /* local_decls：包含 VAR_DECL 和 TYPE_DECL  */
	    if (fn->local_decls)
	      {
		unsigned ix;
		tree d;
		FOR_EACH_LOCAL_DECL (fn, ix, d)
		  if (d && TREE_TYPE (d))
		    collect_referenced_types (TREE_TYPE (d), seen_types,
					      &all_types);
	      }

	    /* SSA 名类型  */
	    if (gimple_in_ssa_p (fn))
	      {
		unsigned ix;
		tree ssa;
		FOR_EACH_SSA_NAME (ix, ssa, fn)
		  if (ssa && !virtual_operand_p (ssa) && TREE_TYPE (ssa))
		    collect_referenced_types (TREE_TYPE (ssa), seen_types,
					      &all_types);
	      }
	  }
      }

    /* 先输出所有类型的前向声明（struct/union 可前向声明，enum 不可，
       但 C++20 中 enum 可以前向声明带底层类型，简化为 enum 也前向声明）  */
    for (unsigned i = 0; i < all_types.length (); ++i)
      {
	tree t = all_types[i];
	tree mv = TYPE_MAIN_VARIANT (t);
	if (!TYPE_NAME (mv)) continue;
	const char *kw = (TREE_CODE (t) == RECORD_TYPE) ? "struct" :
			 (TREE_CODE (t) == UNION_TYPE) ? "union" : "enum";
	fprintf (file, "%s ", kw);
	emit_type_name (file, t);
	fprintf (file, ";\n");
      }
    fprintf (file, "\n");

    /* 输出完整定义（拓扑排序：值类型字段引用的类型先定义）  */
    bitmap defined_types = BITMAP_ALLOC (NULL);
    for (unsigned i = 0; i < all_types.length (); ++i)
      emit_type_definition_ordered (file, all_types[i], defined_types);
    BITMAP_FREE (defined_types);

    BITMAP_FREE (seen_types);
  }
  fprintf (file, "\n");

  /* 输出函数前向声明（必须在全局变量之前，因为变量初始化可能引用函数）  */
  fprintf (file, "/* ===== Forward declarations ===== */\n\n");
  auto_bitmap emitted_fns;
  cgraph_node *cnode;
  FOR_EACH_FUNCTION_WITH_GIMPLE_BODY (cnode)
    {
      int uid = DECL_UID (cnode->decl);
      if (bitmap_bit_p (emitted_fns, uid)) continue;
      bitmap_set_bit (emitted_fns, uid);
      emit_function_forward_decl (file, cnode->decl);
    }
  fprintf (file, "\n");

  /* ===== 全局变量输出（拓扑排序）=====
     原 emitter 按 FOR_EACH_DEFINED_VARIABLE 顺序输出，不考虑依赖关系，
     导致 "static char* iEnd = iBuffer;" 在 "static char iBuffer[N];" 之前。
     现在用 DFS 拓扑排序：先输出初始化表达式引用的变量，再输出当前变量。  */
  fprintf (file, "/* ===== Global variables ===== */\n\n");
  {
    auto_vec<varpool_node *> all_vnodes;
    varpool_node *vnode;
    FOR_EACH_DEFINED_VARIABLE (vnode)
      all_vnodes.safe_push (vnode);

    bitmap visited = BITMAP_ALLOC (NULL);
    bitmap emitting = BITMAP_ALLOC (NULL);
    for (unsigned i = 0; i < all_vnodes.length (); ++i)
      emit_global_variable_ordered (file, all_vnodes[i], &all_vnodes,
				    visited, emitting);
    BITMAP_FREE (visited);
    BITMAP_FREE (emitting);
  }
  fprintf (file, "\n");

  /* 输出所有函数  */
  fprintf (file, "/* ===== Functions ===== */\n\n");
  bitmap_clear (emitted_fns);
  FOR_EACH_FUNCTION_WITH_GIMPLE_BODY (cnode)
    {
      int uid = DECL_UID (cnode->decl);
      if (bitmap_bit_p (emitted_fns, uid)) continue;
      bitmap_set_bit (emitted_fns, uid);
      emit_function (file, cnode->decl);
    }

  fprintf (file, "/* End of generated code.  */\n");
}
