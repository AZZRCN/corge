/* O4 Pass 3: Branch Reorder (分支顺序优化)
   Copyright (C) 2026 Free Software Foundation, Inc.
   Contributed by O4 Project.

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

/* 设计来源: CLAUDE GCC-O4-Design/Branch-Reorder.md
   核心思想: 让高频边成为 fall-through, 改善分支预测.
   算法: 遍历 gcond, 若 false 边概率显著高于 true 边,
         negate 条件 + swap successors (交换 flags).
   预期收益: 2-6%.

   实现要点:
   1. 遍历所有基本块, 取最后一条语句, 仅处理 GIMPLE_COND.
   2. 仅处理 6 种简单比较 (LT/LE/GT/GE/EQ/NE).
   3. 获取 true/false 边, 跳过异常边和未知概率.
   4. 若 false_prob - true_prob >= O4_BR_MIN_PROB_DIFF, 执行:
      a. invert_tree_comparison 反转比较码 (EQ/NE 特殊处理).
      b. 交换 EDGE_TRUE_VALUE/EDGE_FALSE_VALUE flags.
   5. 单函数最多 O4_BR_MAX_MODIFICATIONS 处修改.
   6. 返回 TODO_update_ssa (若有修改).

   关键 API 注意 (GCC 15.2.0):
   - gimple_cond_negate 不存在: 用 gimple_cond_set_code + invert_tree_comparison.
   - swap_successors 不存在: 手动交换 EDGE_TRUE_VALUE/EDGE_FALSE_VALUE flags.  */

#include "config.h"
#include "system.h"
#include "coretypes.h"
#include "backend.h"
#include "tree.h"
#include "gimple.h"
#include "gimple-iterator.h"
#include "gimple-ssa.h"
#include "tree-pass.h"
#include "ssa.h"
#include "basic-block.h"
#include "function.h"
#include "cfganal.h"
#include "cfghooks.h"
#include "fold-const.h"  /* invert_tree_comparison */
#include "dumpfile.h"
#include "timevar.h"
#include "gimple-pretty-print.h"

/* O4 总开关: 由命令行 -fo4 设置, 在 opts.h 中为宏
   (#define flag_o4 global_options.x_flag_o4), 无需 extern 声明.
   Pass 1/2a/2b/3 共用.  */

/* 配置常量 */
#define O4_BR_MAX_MODIFICATIONS 50  /* 单函数最大修改数 */
#define O4_BR_MIN_PROB_DIFF 1000    /* 最小概率差 (0-10000 标度) */
#define O4_BR_HOT_THRESHOLD 6000    /* 高频阈值 (60%) */

/* ------------------------------------------------------------------ */
/* 主执行函数                                                          */
/* ------------------------------------------------------------------ */

/* O4 Pass 3 主入口.

   流程:
   1. 遍历所有基本块, 取最后一条语句.
   2. 仅处理 GIMPLE_COND (gcond), 且仅 6 种简单比较.
   3. 获取 true/false 边, 跳过异常边和未知概率.
   4. 若 false 边概率显著高于 true 边 (diff >= O4_BR_MIN_PROB_DIFF):
      a. 用 invert_tree_comparison 反转比较码 (EQ/NE 特殊处理).
      b. 交换 bb->succs 中两个 edge 的 EDGE_TRUE_VALUE/EDGE_FALSE_VALUE
         flags, 保持 gcond 语义与控制流一致.
   5. 单函数最多 O4_BR_MAX_MODIFICATIONS 处修改.
   6. 返回 TODO_update_ssa (若有修改).  */
static unsigned int
o4_branch_reorder_execute (function *fun)
{
  if (!flag_o4)
    return 0;

  int modifications = 0;
  basic_block bb;

  FOR_EACH_BB_FN (bb, fun)
    {
      if (modifications >= O4_BR_MAX_MODIFICATIONS)
	break;

      /* 取块最后一条语句 */
      gimple_stmt_iterator gsi = gsi_last_bb (bb);
      if (gsi_end_p (gsi))
	continue;

      gimple *stmt = gsi_stmt (gsi);
      if (gimple_code (stmt) != GIMPLE_COND)
	continue;

      gcond *cond_stmt = as_a<gcond *> (stmt);
      tree_code code = gimple_cond_code (cond_stmt);

      /* 仅处理 6 种简单比较 */
      if (code != LT_EXPR && code != LE_EXPR
	  && code != GT_EXPR && code != GE_EXPR
	  && code != EQ_EXPR && code != NE_EXPR)
	continue;

      /* 获取 true/false 边.
	 gcond 的两个后继分别带 EDGE_TRUE_VALUE 和 EDGE_FALSE_VALUE.  */
      edge true_edge = NULL;
      edge false_edge = NULL;
      edge e;
      edge_iterator ei;
      FOR_EACH_EDGE (e, ei, bb->succs)
	{
	  if (e->flags & EDGE_TRUE_VALUE)
	    true_edge = e;
	  else if (e->flags & EDGE_FALSE_VALUE)
	    false_edge = e;
	}

      if (!true_edge || !false_edge)
	continue;

      /* 跳过异常边 */
      if ((true_edge->flags & EDGE_EH) || (false_edge->flags & EDGE_EH))
	continue;

      /* 获取概率 (0-10000). GCC 15: edge->probability 是
	 profile_probability 类型, to_reg_br_prob_base () 返回 int.  */
      int true_prob = true_edge->probability.to_reg_br_prob_base ();
      int false_prob = false_edge->probability.to_reg_br_prob_base ();

      /* 跳过未知概率 */
      if (true_prob == 0 && false_prob == 0)
	continue;

      /* 跳过 50/50 分支: false_prob 必须显著高于 true_prob.
	 diff >= O4_BR_MIN_PROB_DIFF (1000 = 10%) 才处理.  */
      int diff = false_prob - true_prob;
      if (diff < O4_BR_MIN_PROB_DIFF)
	continue;

      /* false 边显著高频: negate 条件 + swap successors
	 使原 false 边变成新 true 边 (fall-through) */

      /* 1. Negate 条件: 用 invert_tree_comparison 反转比较码.
	 honor_nans = false: 不考虑 NaN, 标准反转.
	 invert_tree_comparison 对 EQ/NE 在 honor_nans=true 时返回
	 ERROR_MARK, 但 honor_nans=false 时正常; 此处仍做防御处理.  */
      tree_code inv_code = invert_tree_comparison (code, false);
      if (inv_code == ERROR_MARK)
	{
	  if (code == EQ_EXPR)
	    inv_code = NE_EXPR;
	  else if (code == NE_EXPR)
	    inv_code = EQ_EXPR;
	  else
	    continue;  /* 不应发生: 6 种简单比较均有反转 */
	}

      gimple_cond_set_code (cond_stmt, inv_code);
      update_stmt (cond_stmt);

      /* 2. Swap successors: 交换 EDGE_TRUE_VALUE/EDGE_FALSE_VALUE flags.
	 negate 条件后, 原 true 边应变为新 false 边, 原 false 边变为新
	 true 边. 通过交换 flags 保持 gcond 语义与控制流一致.
	 注: gcond 恰好有 2 个非 EH 后继, EDGE_SUCC (bb, 0/1) 安全.  */
      edge e0 = EDGE_SUCC (bb, 0);
      edge e1 = EDGE_SUCC (bb, 1);

      /* 保存原 flags 中的 TRUE_VALUE/FALSE_VALUE 位 */
      bool e0_true = (e0->flags & EDGE_TRUE_VALUE) != 0;
      bool e0_false = (e0->flags & EDGE_FALSE_VALUE) != 0;
      bool e1_true = (e1->flags & EDGE_TRUE_VALUE) != 0;
      bool e1_false = (e1->flags & EDGE_FALSE_VALUE) != 0;

      /* 清除并重新设置 flags */
      e0->flags &= ~(EDGE_TRUE_VALUE | EDGE_FALSE_VALUE);
      e1->flags &= ~(EDGE_TRUE_VALUE | EDGE_FALSE_VALUE);
      if (e1_true)  e0->flags |= EDGE_TRUE_VALUE;
      if (e1_false) e0->flags |= EDGE_FALSE_VALUE;
      if (e0_true)  e1->flags |= EDGE_TRUE_VALUE;
      if (e0_false) e1->flags |= EDGE_FALSE_VALUE;

      modifications++;

      if (dump_file)
	fprintf (dump_file,
		 "O4 Branch Reorder: bb %d cond swapped "
		 "(true_prob=%d false_prob=%d)\n",
		 bb->index, true_prob, false_prob);
    }

  if (dump_file && modifications > 0)
    fprintf (dump_file,
	     "O4 Branch Reorder: %d branches reordered in '%s'\n",
	     modifications, function_name (fun));

  return modifications > 0 ? TODO_update_ssa : 0;
}

/* ------------------------------------------------------------------ */
/* Pass 声明与注册                                                     */
/* ------------------------------------------------------------------ */

const pass_data o4_pass_data_branch_reorder =
{
  GIMPLE_PASS,              /* type */
  "branch_reorder_o4",      /* name */
  OPTGROUP_NONE,            /* optinfo_flags */
  TV_NONE,                  /* tv_id */
  PROP_ssa,                 /* properties_required */
  0,                        /* properties_provided */
  0,                        /* properties_destroyed */
  0,                        /* todo_flags_start */
  TODO_update_ssa,          /* todo_flags_finish */
};

/* O4 Pass 3: Branch Reorder.
   gate: optimize >= 3 && flag_o4 (与 Pass 1/2a/2b 一致).
   execute: 调用 o4_branch_reorder_execute 进行分支顺序优化.  */
class pass_branch_reorder_o4 : public gimple_opt_pass
{
public:
  pass_branch_reorder_o4 (gcc::context *ctxt)
    : gimple_opt_pass (o4_pass_data_branch_reorder, ctxt) {}

  bool gate (function *fun) final override
  {
    (void) fun;  /* 避免 -Wunused-parameter */
    return (optimize >= 3 && flag_o4);
  }

  unsigned int execute (function *fun) final override
  {
    return o4_branch_reorder_execute (fun);
  }
};

/* 工厂函数: 供 passes.def 注册调用.  */
gimple_opt_pass *
make_pass_branch_reorder_o4 (gcc::context *ctxt)
{
  return new pass_branch_reorder_o4 (ctxt);
}
