/* O4 Pass 4d: Carry Chain Optimization (进位链优化)
   Copyright (C) 2026 Free Software Foundation, Inc.

This file is part of GCC.

GCC is free software; you can redistribute it and/or modify it under
the terms of the GNU General Public License as published by the Free
Software Foundation; either version 3, or (at your option) any later
version.

GCC is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or
FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
for more details.  */

/* 设计来源: O4 v2 规范 (MASTER_PLAN.md 3.1.7.6)
   核心思想: 大数运算中的进位传播链 (carry propagation chain) 是串行依赖
            关键路径, 展开因子从 8 提升到 16 可获得 10-11% 加速.
            源码通常已手动 8 路展开, GCC 的 cunroll 不会进一步展开.
            本 pass 在 cunroll 之前检测进位链循环, 设置 loop->unroll=2,
            让 cunroll 做 8x→16x 展开.

   GIMPLE 模式识别 (以 div.cpp fftSqr 为例):
     <bb N>:
       # carry_X = PHI <carry_Y(back_edge), init(preheader)>
       s0 = val0 + carry_X;           // PLUS_EXPR with carry
       q0 = s0 / 10000;               // TRUNC_DIV_EXPR by constant
       s1 = q0 + val1;
       q1 = s1 / 10000;
       ...
       carry_Y = s7 / 10000;          // back-edge value = div by const

   检测条件:
     1. 循环头 PHI 节点的回边参数是 SSA_NAME
     2. 该 SSA_NAME 由 TRUNC_DIV_EXPR by constant (>1) 定义
     3. PHI 结果在循环体内被 PLUS_EXPR 使用

   约束:
     - 仅对最内层循环操作 (避免嵌套循环复杂度)
     - 展开因子=2 (8x→16x, 保守避免 16x→32x 膨胀)
     - 直接调用 tree_unroll_loop 执行部分展开 (GCC 15 无 GIMPLE 层部分展开 pass)
     - 展开后重写 SSA + 清理 CFG
*/

#include "config.h"
#include "system.h"
#include "coretypes.h"
#include "backend.h"
#include "rtl.h"
#include "tree.h"
#include "gimple.h"
#include "cfghooks.h"
#include "tree-pass.h"
#include "ssa.h"
#include "tree-ssa.h"
#include "cfgloop.h"
#include "gimple-iterator.h"
#include "tree-cfg.h"
#include "basic-block.h"
#include "function.h"
#include "cfganal.h"
#include "tree-ssa-loop.h"
#include "tree-ssa-loop-manip.h"
#include "tree-ssa-loop-niter.h"
#include "tree-into-ssa.h"
#include "cfgloopmanip.h"
#include "tree-scalar-evolution.h"
#include "tree-cfgcleanup.h"
#include "tree-inline.h"
#include "dumpfile.h"
#include "wide-int.h"
#include "gimple-pretty-print.h"
#include "print-tree.h"

/* ===== 配置常量 ===== */
#define O4_CC_UNROLL_FACTOR   2     /* 强制展开因子 (8x 源码 → 16x) */

/* 检查 gimple 语句是否为常数除法
   返回 true 并输出被除数和除数 */
static bool
o4_cc_is_div_by_const (gimple *stmt, tree *dividend, tree *divisor_tree)
{
  if (gimple_code (stmt) != GIMPLE_ASSIGN)
    return false;
  tree_code code = gimple_assign_rhs_code (stmt);
  if (code != TRUNC_DIV_EXPR && code != CEIL_DIV_EXPR
      && code != FLOOR_DIV_EXPR && code != EXACT_DIV_EXPR)
    return false;
  tree rhs2 = gimple_assign_rhs2 (stmt);
  if (!rhs2 || TREE_CODE (rhs2) != INTEGER_CST)
    return false;
  wide_int val = wi::to_wide (rhs2);
  if (val == 0 || val == 1)
    return false;
  *dividend = gimple_assign_rhs1 (stmt);
  *divisor_tree = rhs2;
  return true;
}

/* 检查 PHI 结果是否在循环体内被 PLUS_EXPR 使用 */
static bool
o4_cc_phi_used_in_plus (loop_p loop, tree phi_result)
{
  imm_use_iterator iter;
  use_operand_p use_p;
  bool found = false;

  FOR_EACH_IMM_USE_FAST (use_p, iter, phi_result)
    {
      gimple *use_stmt = USE_STMT (use_p);
      basic_block use_bb = gimple_bb (use_stmt);
      if (!use_bb || !flow_bb_inside_loop_p (loop, use_bb))
        continue;
      if (is_gimple_assign (use_stmt)
          && gimple_assign_rhs_code (use_stmt) == PLUS_EXPR)
        {
          tree rhs1 = gimple_assign_rhs1 (use_stmt);
          tree rhs2 = gimple_assign_rhs2 (use_stmt);
          if (rhs1 == phi_result || rhs2 == phi_result)
            {
              found = true;
              break;
            }
        }
    }

  return found;
}

/* 检测循环是否为进位链循环
   模式: carry_X = PHI <carry_Y(back), init(pre)>
         carry_Y = ... / CONST
         carry_X 被 PLUS_EXPR 使用 */
static bool
o4_cc_is_carry_chain_loop (loop_p loop)
{
  basic_block header = loop->header;
  if (!header)
    return false;

  for (gphi_iterator gsi = gsi_start_phis (header);
       !gsi_end_p (gsi); gsi_next (&gsi))
    {
      gphi *phi = gsi.phi ();
      tree result = gimple_phi_result (phi);

      /* 查找回边参数 (来自循环内部的参数) */
      tree back_arg = NULL_TREE;
      for (unsigned i = 0; i < gimple_phi_num_args (phi); i++)
        {
          edge e = gimple_phi_arg_edge (phi, i);
          if (flow_bb_inside_loop_p (loop, e->src))
            {
              back_arg = gimple_phi_arg_def (phi, i);
              break;
            }
        }
      if (!back_arg || TREE_CODE (back_arg) != SSA_NAME)
        continue;

      /* 回边参数应由常数除法定义 */
      gimple *def_stmt = SSA_NAME_DEF_STMT (back_arg);
      if (!def_stmt)
        continue;
      tree dividend = NULL_TREE, divisor_tree = NULL_TREE;
      if (!o4_cc_is_div_by_const (def_stmt, &dividend, &divisor_tree))
        continue;

      /* PHI 结果应在循环体内被 PLUS_EXPR 使用 */
      if (!o4_cc_phi_used_in_plus (loop, result))
        continue;

      if (dump_file)
        {
          fprintf (dump_file,
                   "  [carry-chain-o4] Detected carry chain in loop %d, divisor=",
                   loop->num);
          print_generic_expr (dump_file, divisor_tree);
          fprintf (dump_file, "\n");
        }

      return true;
    }

  return false;
}

/* 主执行函数 */
static unsigned int
o4_cc_carry_chain_execute (function *fun)
{
  if (!flag_o4)
    return 0;

  /* 确保 loop info 可用, 且带 RECORDED_EXITS (scev_initialize 需要) */
  if (!current_loops
      || !loops_state_satisfies_p (cfun, LOOPS_NORMAL | LOOPS_HAVE_RECORDED_EXITS))
    {
      if (current_loops)
        loop_optimizer_finalize (cfun);
      loop_optimizer_init (LOOPS_NORMAL | LOOPS_HAVE_RECORDED_EXITS);
    }

  if (!current_loops || !loops_state_satisfies_p (cfun, LOOPS_NORMAL))
    return 0;

  /* 1. 收集所有进位链循环 (避免在展开过程中遍历被修改的结构) */
  auto_vec<loop_p> carry_loops;
  {
    loops_list loops (fun, LI_ONLY_INNERMOST);
    for (loop_p loop : loops)
      {
        if (o4_cc_is_carry_chain_loop (loop))
          carry_loops.safe_push (loop);
      }
  }

  if (carry_loops.is_empty ())
    return 0;

  /* 2. SCEV 初始化 (can_unroll_loop_p 需要 niter 分析)
     注意: 前序 pass 可能已初始化 SCEV, 不能重复初始化 */
  bool scev_local = false;
  if (!scev_initialized_p ())
    {
      scev_initialize ();
      scev_local = true;
    }

  int detected = carry_loops.length ();
  int unrolled = 0;
  unsigned todo = 0;

  /* 3. 逐个展开 (直接调用 tree_unroll_loop, 不依赖 cunroll)
     临时提高 param_max_unrolled_insns, 因为 8 路展开的进位链循环
     已经很大 (107 insns), factor=2 后 (214) 超过默认上限 200 */
  int saved_max_unrolled = param_max_unrolled_insns;
  param_max_unrolled_insns = INT_MAX;

  for (loop_p loop : carry_loops)
    {
      tree_niter_desc desc;
      if (!can_unroll_loop_p (loop, O4_CC_UNROLL_FACTOR, &desc))
        {
          if (dump_file)
            {
              fprintf (dump_file,
                       "  [carry-chain-o4] Loop %d cannot unroll, skip\n",
                       loop->num);
              edge exit = single_dom_exit (loop);
              if (!exit)
                fprintf (dump_file,
                         "    [diag] no single_dom_exit (multiple exits)\n");
              else
                {
                  fprintf (dump_file,
                           "    [diag] single_dom_exit exists\n");
                  if (desc.cmp == ERROR_MARK)
                    fprintf (dump_file,
                             "    [diag] niter analysis failed\n");
                  if (!can_duplicate_loop_p (loop))
                    fprintf (dump_file,
                             "    [diag] cannot duplicate loop\n");
                }
            }
          continue;
        }

      initialize_original_copy_tables ();
      tree_unroll_loop (loop, O4_CC_UNROLL_FACTOR, &desc);
      free_original_copy_tables ();
      unrolled++;
      todo |= TODO_cleanup_cfg;

      if (dump_file)
        fprintf (dump_file,
                 "  [carry-chain-o4] Unrolled loop %d by factor %d (8x→16x)\n",
                 loop->num, O4_CC_UNROLL_FACTOR);
    }

  param_max_unrolled_insns = saved_max_unrolled;

  /* 4. 清理: SSA 重写 + CFG 清理 + SCEV 重置 */
  if (todo)
    {
      free_dominance_info (CDI_DOMINATORS);
      if (todo & TODO_cleanup_cfg)
        {
          cleanup_tree_cfg ();
          todo &= ~TODO_cleanup_cfg;
        }
      rewrite_into_loop_closed_ssa (NULL, 0);
      scev_reset ();
    }

  /* 仅清理本地初始化的 SCEV, 避免影响后续 pass */
  if (scev_local)
    scev_finalize ();

  if (dump_file && detected > 0)
    fprintf (dump_file,
             "[carry-chain-o4] Detected %d carry chain loops, "
             "unrolled %d of them\n",
             detected, unrolled);

  return todo ? (todo | TODO_update_ssa) : 0;
}

namespace {

const pass_data carry_chain_o4_pass_data = {
  GIMPLE_PASS, "carry_chain_o4", OPTGROUP_LOOP, TV_NONE,
  PROP_cfg | PROP_ssa, 0, 0, 0, 0
};

struct pass_carry_chain_o4 : gimple_opt_pass
{
  pass_carry_chain_o4 (gcc::context *ctxt)
    : gimple_opt_pass (carry_chain_o4_pass_data, ctxt) {}

  /* gate: 仅在 -O3+ 且 -fo4 开启时执行 */
  bool gate (function *fun) final override
  {
    (void) fun;
    return optimize >= 3 && flag_o4;
  }

  unsigned int execute (function *fun) final override
  {
    return o4_cc_carry_chain_execute (fun);
  }
};

} /* anonymous namespace */

gimple_opt_pass *
make_pass_carry_chain_o4 (gcc::context *ctxt)
{
  return new pass_carry_chain_o4 (ctxt);
}
