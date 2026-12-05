/* O4 Pass 2b: Aggressive CCP (激进常量传播)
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

/* 设计来源: CLAUDE GCC-O4-Design/Loop-Analysis-CCP.md Phase 2a
   核心思想: 基于 SCEV 推导循环内条件分支的恒真/恒假性, 删除死分支.
   设计理由: 不做守护版本生成 (SSA 复杂度高), 仅做安全的死分支消除.
   约束: 单函数最多修改 10 处, 仅处理 6 种简单比较, 仅 INTEGER_CST 常数.

   实现要点:
   1. 复用 GCC SCEV: 本 pass 自己初始化 SCEV (先 loop_optimizer_finalize +
      loop_optimizer_init(LOOPS_NORMAL) 重建 loop info, 再 scev_initialize).
   2. 循环界常数识别: 对每个循环调用 number_of_latch_executions(loop) 获取
      niter 表达式, 若是 INTEGER_CST 则记录.
   3. 死分支消除: 遍历循环体内 (非 latch/header) 基本块的 gcond, 若条件为
      "IV OP 常数" 形式, 用 SCEV 推导恒真/恒假, 删除死边.
   4. 安全: 跳过 loop->latch 和 loop->header (避免破坏循环结构);
      仅处理 step=1/base=0 或 step=-1/base=N-1 的简单计数 IV;
      要求 iv.no_overflow == true.
   5. 返回 TODO_update_ssa | TODO_cleanup_cfg 让 GCC 自动更新 SSA 和清理 CFG.  */

#include "config.h"
#include "system.h"
#include "coretypes.h"
#include "backend.h"
#include "tree.h"
#include "gimple.h"
#include "gimple-iterator.h"
#include "gimple-ssa.h"
#include "tree-ssa-loop.h"
#include "cfgloop.h"
#include "tree-scalar-evolution.h"
#include "tree-pass.h"
#include "ssa.h"
#include "fold-const.h"
#include "tree-ssanames.h"
#include "basic-block.h"
#include "function.h"
#include "gimple-fold.h"
#include "wide-int.h"
#include "context.h"
#include "tree-into-ssa.h"
#include "tree-cfg.h"
#include "cfganal.h"
#include "cfghooks.h"
#include "dumpfile.h"
#include "timevar.h"
#include "tree-pretty-print.h"
#include "gimple-pretty-print.h"

/* O4 总开关: 由命令行 -fo4 设置, 在 opts.h 中为宏 (#define flag_o4
   global_options.x_flag_o4), 无需 extern 声明.  Pass 1/2a/2b 共用.  */

/* 配置常量 */
#define O4_CCP_MAX_MODIFICATIONS 10
#define O4_CCP_MIN_LOOP_DEPTH 1

/* 循环分析结果: 记录每个循环的常数界与主归纳变量.  */
struct o4_ccp_loop_info
{
  class loop *target_loop;   /* 目标循环 */
  tree niter_cst;            /* 常数循环界 (INTEGER_CST), NULL_TREE 表示未知 */
  affine_iv main_iv;         /* 主归纳变量 (base/step/no_overflow) */
  bool has_const_bound;      /* niter_cst 是否为有效 INTEGER_CST */
  bool has_simple_iv;        /* 是否找到简单计数 IV */
};

/* 条件推导结果.  */
enum o4_ccp_cond_result
{
  O4_CCP_UNKNOWN,        /* 无法判定 */
  O4_CCP_ALWAYS_TRUE,    /* 条件在循环所有迭代中恒为真 */
  O4_CCP_ALWAYS_FALSE    /* 条件在循环所有迭代中恒为假 */
};

/* ------------------------------------------------------------------ */
/* 辅助函数                                                            */
/* ------------------------------------------------------------------ */

/* 获取循环的迭代次数表达式.
   返回 number_of_latch_executions(loop) 的结果;
   若结果不是 INTEGER_CST 则返回 NULL_TREE.  */
static tree
o4_ccp_get_loop_bound (class loop *loop)
{
  tree niter = number_of_latch_executions (loop);
  if (niter == NULL_TREE
      || niter == chrec_dont_know
      || niter == chrec_not_analyzed_yet
      || TREE_CODE (niter) != INTEGER_CST)
    return NULL_TREE;
  return niter;
}

/* 尝试从循环 header 的 PHI 节点中检测主归纳变量.
   遍历 header 的每个 PHI 结果 (SSA_NAME), 用 simple_iv 检测.
   返回 true 并填充 *iv_out 若找到简单计数 IV; 否则返回 false.  */
static bool
o4_ccp_detect_main_iv (class loop *loop, affine_iv *iv_out)
{
  basic_block header = loop->header;
  for (gphi_iterator gsi = gsi_start_phis (header);
       !gsi_end_p (gsi);
       gsi_next (&gsi))
    {
      gphi *phi = gsi.phi ();
      tree res = gimple_phi_result (phi);
      if (!res || TREE_CODE (res) != SSA_NAME)
	continue;

      affine_iv iv;
      if (simple_iv (loop, loop, res, &iv, false)
	  && iv.no_overflow
	  && TREE_CODE (iv.base) == INTEGER_CST
	  && TREE_CODE (iv.step) == INTEGER_CST)
	{
	  *iv_out = iv;
	  return true;
	}
    }
  return false;
}

/* 检测 IV 是否为简单计数 IV (范围为 [0, N-1]).
   支持两种形态:
     - step == 1,  base == 0:    iv = 0, 1, 2, ..., N-1  (递增)
     - step == -1, base == N-1:  iv = N-1, N-2, ..., 0    (递减)
   两者范围均为 [0, N-1], 条件分析相同.
   N 为 number_of_latch_executions 返回的循环界.  */
static bool
o4_ccp_is_simple_counting_iv (const affine_iv *iv, widest_int niter)
{
  if (!iv->no_overflow)
    return false;
  if (TREE_CODE (iv->base) != INTEGER_CST
      || TREE_CODE (iv->step) != INTEGER_CST)
    return false;

  widest_int base = wi::to_widest (iv->base);
  widest_int step = wi::to_widest (iv->step);

  /* 递增: i = 0, 1, ..., N-1 */
  if (step == 1 && base == 0)
    return true;

  /* 递减: i = N-1, N-2, ..., 0. 要求 N >= 1.  */
  if (step == -1 && niter >= 1 && base == niter - 1)
    return true;

  return false;
}

/* ------------------------------------------------------------------ */
/* 核心分析: 推导条件在循环内是否恒真/恒假                             */
/* ------------------------------------------------------------------ */

/* 推导条件 "op0 code op1" 在循环所有迭代中是否恒为真/恒为假.

   算法:
   1. 识别哪个操作数是 IV (SSA_NAME + simple_iv), 哪个是常数 (INTEGER_CST).
      若 IV 在 RHS, 用 swap_tree_comparison 将条件归一化为 "iv OP const".
   2. 检查 IV 是否为简单计数 IV (范围 [0, N-1]).
   3. 基于 IV 范围 [0, N-1] 与常数值, 推导 6 种比较的恒真/恒假:

      对于 iv in [0, N-1] (iv_min=0, iv_max=N-1):
      - LT (iv < c):  c > N-1 (即 c >= N) -> TRUE;  c <= 0 -> FALSE
      - LE (iv <= c): c >= N-1              -> TRUE;  c < 0  -> FALSE
      - GT (iv > c):  c < 0                 -> TRUE;  c >= N-1 -> FALSE
      - GE (iv >= c): c <= 0                -> TRUE;  c > N-1 (即 c >= N) -> FALSE
      - EQ (iv == c): c < 0 || c > N-1 (即 c >= N) -> FALSE
      - NE (iv != c): c < 0 || c > N-1 (即 c >= N) -> TRUE

   返回 O4_CCP_UNKNOWN 表示无法判定 (含 SCEV 推导失败).  */
static o4_ccp_cond_result
o4_ccp_evaluate_cond_in_loop (o4_ccp_loop_info *info,
			      tree_code code, tree op0, tree op1)
{
  class loop *loop = info->target_loop;
  tree niter_cst = info->niter_cst;
  gcc_assert (niter_cst && TREE_CODE (niter_cst) == INTEGER_CST);

  widest_int N = wi::to_widest (niter_cst);

  /* N <= 0 时循环体不执行, 不处理 (避免 iv_max = N-1 < 0 的异常).  */
  if (N <= 0)
    return O4_CCP_UNKNOWN;

  widest_int iv_min = 0;
  widest_int iv_max = N - 1;

  /* 识别 IV 与常数, 归一化为 "iv effective_code const_val" */
  tree iv_var = NULL_TREE;
  tree const_val_tree = NULL_TREE;
  tree_code effective_code = code;

  if (TREE_CODE (op0) == SSA_NAME && TREE_CODE (op1) == INTEGER_CST)
    {
      iv_var = op0;
      const_val_tree = op1;
      effective_code = code;
    }
  else if (TREE_CODE (op1) == SSA_NAME && TREE_CODE (op0) == INTEGER_CST)
    {
      /* IV 在 RHS: "const code iv" -> "iv swap(code) const" */
      iv_var = op1;
      const_val_tree = op0;
      effective_code = swap_tree_comparison (code);
    }
  else
    return O4_CCP_UNKNOWN;

  /* 用 simple_iv 分析 IV */
  affine_iv iv;
  if (!simple_iv (loop, loop, iv_var, &iv, false))
    return O4_CCP_UNKNOWN;
  if (!iv.no_overflow)
    return O4_CCP_UNKNOWN;
  if (TREE_CODE (iv.base) != INTEGER_CST
      || TREE_CODE (iv.step) != INTEGER_CST)
    return O4_CCP_UNKNOWN;

  /* 仅处理简单计数 IV (范围 [0, N-1]) */
  if (!o4_ccp_is_simple_counting_iv (&iv, N))
    return O4_CCP_UNKNOWN;

  widest_int c = wi::to_widest (const_val_tree);

  switch (effective_code)
    {
    case LT_EXPR:  /* iv < c */
      if (c > iv_max)  return O4_CCP_ALWAYS_TRUE;   /* c >= N */
      if (c <= iv_min) return O4_CCP_ALWAYS_FALSE;  /* c <= 0 */
      return O4_CCP_UNKNOWN;

    case LE_EXPR:  /* iv <= c */
      if (c >= iv_max) return O4_CCP_ALWAYS_TRUE;   /* c >= N-1 */
      if (c < iv_min)  return O4_CCP_ALWAYS_FALSE;  /* c < 0 */
      return O4_CCP_UNKNOWN;

    case GT_EXPR:  /* iv > c */
      if (c < iv_min)  return O4_CCP_ALWAYS_TRUE;   /* c < 0 */
      if (c >= iv_max) return O4_CCP_ALWAYS_FALSE;  /* c >= N-1 */
      return O4_CCP_UNKNOWN;

    case GE_EXPR:  /* iv >= c */
      if (c <= iv_min) return O4_CCP_ALWAYS_TRUE;   /* c <= 0 */
      if (c > iv_max)  return O4_CCP_ALWAYS_FALSE;  /* c >= N */
      return O4_CCP_UNKNOWN;

    case EQ_EXPR:  /* iv == c */
      if (c < iv_min || c > iv_max)
	return O4_CCP_ALWAYS_FALSE;                   /* c < 0 || c >= N */
      return O4_CCP_UNKNOWN;

    case NE_EXPR:  /* iv != c */
      if (c < iv_min || c > iv_max)
	return O4_CCP_ALWAYS_TRUE;                    /* c < 0 || c >= N */
      return O4_CCP_UNKNOWN;

    default:
      return O4_CCP_UNKNOWN;
    }
}

/* ------------------------------------------------------------------ */
/* 主执行函数                                                          */
/* ------------------------------------------------------------------ */

/* O4 Pass 2b 主入口.

   流程:
   1. 保存 SCEV 初始化状态, 重建 loop info (Pass 1 superblock 可能破坏).
   2. 初始化 SCEV.
   3. 遍历所有循环, 收集 has_const_bound && has_simple_iv 的循环.
   4. 对每个合格循环, 遍历循环体内 (非 latch/header) 的 gcond:
      - 仅处理 6 种简单比较
      - 用 o4_ccp_evaluate_cond_in_loop 推导恒真/恒假
      - 恒真: 设条件为 EQ_EXPR(0,0) [总为真], 删除 false 边
      - 恒假: 设条件为 NE_EXPR(0,0) [总为假], 删除 true 边
   5. 单函数最多修改 O4_CCP_MAX_MODIFICATIONS 处.
   6. 若本 pass 初始化了 SCEV, 结束时 finalize.
   7. 返回 TODO_update_ssa | TODO_cleanup_cfg (若有修改).  */
static unsigned int
o4_ccp_execute (function *fun)
{
  /* 1. 保存 SCEV 状态 */
  bool scev_was_initialized = scev_initialized_p ();

  /* 2. loop info 重建 (参考 Pass 2a).
     注意: 若本 pass 位于 pass_tree_loop 内部, loop info 已存在,
     不能盲目重建 (会破坏后续 pass 的状态). */
  if (!current_loops || !loops_state_satisfies_p (cfun, LOOPS_NORMAL))
    {
      if (current_loops)
        loop_optimizer_finalize (cfun);
      loop_optimizer_init (LOOPS_NORMAL);
    }

  /* 3. 初始化 SCEV (依赖 loop info) */
  if (!scev_was_initialized)
    scev_initialize ();

  int modifications = 0;
  int edges_removed = 0;

  /* 4. 收集合格循环信息 (常数界 + 简单 IV).
     先收集再处理, 避免在修改 CFG 时遍历 loop 结构.  */
  auto_vec<o4_ccp_loop_info> loop_infos;

  {
    loops_list loops (fun, 0);
    for (loop_p l : loops)
      {
	if (loop_depth (l) < O4_CCP_MIN_LOOP_DEPTH)
	  continue;

	o4_ccp_loop_info info;
	info.target_loop = l;
	info.niter_cst = o4_ccp_get_loop_bound (l);
	info.has_const_bound = (info.niter_cst != NULL_TREE);
	info.has_simple_iv = o4_ccp_detect_main_iv (l, &info.main_iv);

	if (info.has_const_bound && info.has_simple_iv)
	  loop_infos.safe_push (info);
      }
  }

  /* 5. 对每个合格循环, 扫描循环体内的 gcond 并尝试死分支消除.  */
  for (unsigned int li = 0; li < loop_infos.length (); li++)
    {
      if (modifications >= O4_CCP_MAX_MODIFICATIONS)
	break;

      o4_ccp_loop_info *info = &loop_infos[li];
      class loop *loop = info->target_loop;

      /* 遍历函数内所有基本块, 用 flow_bb_inside_loop_p 过滤循环内块.
         不用 get_loop_body (避免悬空块, 参考 Pass 2a 做法).  */
      basic_block bb;
      FOR_EACH_BB_FN (bb, fun)
	{
	  if (modifications >= O4_CCP_MAX_MODIFICATIONS)
	    break;

	  if (!flow_bb_inside_loop_p (loop, bb))
	    continue;

	  /* 跳过 latch 和 header: 修改 latch 的 gcond 会破坏循环退出条件;
	     header 通常只有 PHI, 跳过以防万一.  */
	  if (bb == loop->latch || bb == loop->header)
	    continue;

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

	  tree op0 = gimple_cond_lhs (cond_stmt);
	  tree op1 = gimple_cond_rhs (cond_stmt);

	  /* 推导条件恒真/恒假 */
	  o4_ccp_cond_result result
	    = o4_ccp_evaluate_cond_in_loop (info, code, op0, op1);

	  if (result == O4_CCP_UNKNOWN)
	    continue;

	  /* 识别 true 边和 false 边.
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

	  if (result == O4_CCP_ALWAYS_TRUE)
	    {
	      /* 条件恒为真: 设为 EQ_EXPR(0, 0) (0==0 总为真), 删除 false 边.
	         注: 设计文档写 NE_EXPR 是错误的 (0!=0 为假), 此处用 EQ_EXPR.  */
	      if (!false_edge)
		continue;

	      gimple_cond_set_condition (cond_stmt, EQ_EXPR,
				    integer_zero_node, integer_zero_node);
	      update_stmt (cond_stmt);
	      remove_edge (false_edge);
	      edges_removed++;
	      modifications++;

	      if (dump_file)
		fprintf (dump_file,
			 "O4 CCP: bb %d cond always-true in loop %d, "
			 "removed false edge\n",
			 bb->index, loop->num);
	    }
	  else  /* O4_CCP_ALWAYS_FALSE */
	    {
	      /* 条件恒为假: 设为 NE_EXPR(0, 0) (0!=0 总为假), 删除 true 边.  */
	      if (!true_edge)
		continue;

	      gimple_cond_set_condition (cond_stmt, NE_EXPR,
				    integer_zero_node, integer_zero_node);
	      update_stmt (cond_stmt);
	      remove_edge (true_edge);
	      edges_removed++;
	      modifications++;

	      if (dump_file)
		fprintf (dump_file,
			 "O4 CCP: bb %d cond always-false in loop %d, "
			 "removed true edge\n",
			 bb->index, loop->num);
	    }
	}
    }

  /* 6. 若本 pass 初始化了 SCEV, 结束时 finalize (避免影响后续 pass).  */
  if (!scev_was_initialized)
    scev_finalize ();

  /* 7. 输出分析报告 */
  if (dump_file)
    {
      fprintf (dump_file,
	       "O4 Pass 2b (Aggressive CCP): %d conditions modified, "
	       "%d edges removed\n",
	       modifications, edges_removed);
    }

  /* 8. 返回 TODO 标志 (仅在有修改时触发 SSA 更新和 CFG 清理) */
  if (modifications > 0)
    return TODO_update_ssa | TODO_cleanup_cfg;
  return 0;
}

/* ------------------------------------------------------------------ */
/* Pass 声明与注册                                                     */
/* ------------------------------------------------------------------ */

const pass_data o4_pass_data_aggressive_ccp =
{
  GIMPLE_PASS,            /* type */
  "aggressive_ccp_o4",    /* name */
  OPTGROUP_LOOP,          /* optinfo_flags */
  TV_TREE_SSA_OTHER,      /* tv_id */
  PROP_cfg | PROP_ssa,    /* properties_required */
  0,                      /* properties_provided */
  0,                      /* properties_destroyed */
  0,                      /* todo_flags_start */
  TODO_update_ssa | TODO_cleanup_cfg,  /* todo_flags_finish */
};

/* O4 Pass 2b: Aggressive CCP.
   gate: optimize >= 3 && flag_o4 (与 Pass 1/2a 一致).
   execute: 调用 o4_ccp_execute 进行基于 SCEV 的死分支消除.  */
class pass_aggressive_ccp_o4 : public gimple_opt_pass
{
public:
  pass_aggressive_ccp_o4 (gcc::context *ctxt)
    : gimple_opt_pass (o4_pass_data_aggressive_ccp, ctxt) {}

  bool gate (function *fun) final override
  {
    (void) fun;
    return (optimize >= 3 && flag_o4);
  }

  unsigned int execute (function *fun) final override
  {
    return o4_ccp_execute (fun);
  }
};

/* 工厂函数: 供 passes.def 注册调用.  */
gimple_opt_pass *
make_pass_aggressive_ccp_o4 (gcc::context *ctxt)
{
  return new pass_aggressive_ccp_o4 (ctxt);
}
