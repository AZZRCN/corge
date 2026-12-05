/* O4 Pass 2a: Loop Analysis (循环分析)
   Copyright (C) 2026 Free Software Foundation, Inc.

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

/* 设计来源: CLAUDE GCC-O4-Design/Loop-Analysis-CCP.md Phase 1
   核心思想: 复用 GCC 自带 SCEV (tree-scalar-evolution.cc) 进行循环分析,
            为 Pass 2b (Aggressive CCP) 提供归纳变量/不变量/循环界数据.
   设计理由: GCC 自带 SCEV 经过多年验证, 比手写不动点迭代更可靠,
            符合"拒绝草台班子"原则.
   约束: 本 pass 仅做分析, 不修改 IR, 不破坏 SSA.
   Pass 1 (superblock) 完成后 loop info 仍可用 (Pass 1 只重排/复制块,
   未改变 loop 结构). 若 loop info 失效则本 pass 自动跳过. */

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
#include "tree-scalar-evolution.h"
#include "tree-ssa-loop.h"
#include "gimple-pretty-print.h"
#include "diagnostic.h"
#include "print-tree.h"
#include "wide-int.h"

/* ===== 配置常量 ===== */
#define O4_LA_MIN_LOOP_DEPTH    1     /* 最小循环深度 (跳过伪循环) */
#define O4_LA_MAX_LOOPS_PER_FN  256   /* 单函数最大分析循环数 (防止爆炸) */

/* ===== 数据结构 ===== */

/* 单个循环的分析结果 (CLAUDE 设计中的 LoopAnalysis 简化版) */
struct o4_loop_info
{
  class loop *target_loop;          /* 目标循环 */
  tree niter_expr;                  /* 迭代次数表达式 (SCEV) */
  tree niter_cst;                   /* 常数迭代次数 (NULL_TREE 若非常数) */
  bool has_constant_bound;          /* 循环界是否常数 */
  bool has_simple_iv;               /* 是否检测到简单归纳变量 */
  struct affine_iv main_iv;         /* 主归纳变量 (base + step * i) */
  unsigned iv_count;                /* 循环内 IV 数量 */
  unsigned invariant_count;         /* 不变量数量 (诊断用) */
  unsigned stmt_count;              /* 循环体语句总数 */
};

/* 函数级分析结果 */
struct o4_loop_analysis_data
{
  auto_vec<o4_loop_info *> infos;   /* 所有循环的分析结果 */
  bool scev_local_init;             /* 是否由本 pass 初始化了 SCEV */
};

/* ===== 全局缓存 (供 Pass 2b 查询; 简化起见单 pass 内有效) ===== */
static o4_loop_analysis_data *o4_la_data = nullptr;

/* ===== 辅助函数 ===== */

/* 判断 tree 是否是常数 (INTEGER_CST) */
static inline bool
o4_is_constant (tree t)
{
  return t && TREE_CODE (t) == INTEGER_CST;
}

/* 统计循环体内语句数
   不用 get_loop_body (可能返回 Pass 1 后未同步的悬空块),
   改用 FOR_EACH_BB_FN + flow_bb_inside_loop_p 只遍历当前有效块. */
static unsigned
o4_count_loop_stmts (class loop *loop)
{
  unsigned count = 0;
  basic_block bb;
  FOR_EACH_BB_FN (bb, cfun)
    {
      if (flow_bb_inside_loop_p (loop, bb))
        {
          for (gimple_stmt_iterator gsi = gsi_start_bb (bb);
               !gsi_end_p (gsi); gsi_next (&gsi))
            ++count;
        }
    }
  return count;
}

/* 尝试用 simple_iv 检测循环的主归纳变量.
   遍历 header 的 PHI 节点, 找第一个能通过 simple_iv 检测的 SSA_NAME. */
static bool
o4_detect_main_iv (class loop *loop, affine_iv *iv_out)
{
  if (!loop->header)
    return false;

  for (gphi_iterator gsi = gsi_start_phis (loop->header);
       !gsi_end_p (gsi); gsi_next (&gsi))
    {
      gphi *phi = gsi.phi ();
      tree res = gimple_phi_result (phi);
      if (TREE_CODE (res) != SSA_NAME)
        continue;

      /* simple_iv 参数: (loop, loop, var, &iv, allow_overflow)
         外层 loop == loop 表示在 loop 自身范围内分析 */
      affine_iv iv;
      if (simple_iv (loop, loop, res, &iv, false))
        {
          *iv_out = iv;
          return true;
        }
    }
  return false;
}

/* 统计循环内的 IV 数量 (用于诊断) */
static unsigned
o4_count_ivs (class loop *loop)
{
  unsigned count = 0;
  if (!loop->header)
    return 0;

  for (gphi_iterator gsi = gsi_start_phis (loop->header);
       !gsi_end_p (gsi); gsi_next (&gsi))
    {
      gphi *phi = gsi.phi ();
      tree res = gimple_phi_result (phi);
      if (TREE_CODE (res) != SSA_NAME)
        continue;
      affine_iv iv;
      if (simple_iv (loop, loop, res, &iv, false))
        ++count;
    }
  return count;
}

/* 分析单个循环 (CLAUDE analyze_loop_variants 的简化版) */
static o4_loop_info *
o4_analyze_one_loop (class loop *loop)
{
  o4_loop_info *info = new o4_loop_info ();
  info->target_loop = loop;
  info->niter_expr = NULL_TREE;
  info->niter_cst = NULL_TREE;
  info->has_constant_bound = false;
  info->has_simple_iv = false;
  info->iv_count = 0;
  info->invariant_count = 0;

  /* 跳过最外层伪循环 (depth=0, 包含整个函数) */
  if (loop_depth (loop) < O4_LA_MIN_LOOP_DEPTH)
    {
      info->stmt_count = 0;
      return info;
    }

  /* 1. 统计语句数 */
  info->stmt_count = o4_count_loop_stmts (loop);

  /* 2. 检测主 IV */
  affine_iv iv;
  if (o4_detect_main_iv (loop, &iv))
    {
      info->has_simple_iv = true;
      info->main_iv = iv;
    }

  /* 3. 统计 IV 数量 */
  info->iv_count = o4_count_ivs (loop);

  /* 4. 提取迭代次数 (SCEV)
     number_of_latch_executions 返回 latch 执行次数表达式,
     若是 INTEGER_CST 则是常数循环界. */
  if (scev_initialized_p ())
    {
      tree niter = number_of_latch_executions (loop);
      if (niter && TREE_CODE (niter) != SSA_NAME
          && !is_gimple_min_invariant (niter))
        {
          /* chrec 可能未实例化, 尝试在 preheader 实例化 */
          edge preheader = loop_preheader_edge (loop);
          if (preheader)
            niter = instantiate_scev (preheader, loop, niter);
        }
      info->niter_expr = niter;
      if (o4_is_constant (niter))
        {
          info->niter_cst = niter;
          info->has_constant_bound = true;
        }
    }

  return info;
}

/* dump 输出单个循环的分析结果 */
static void
o4_dump_loop_info (FILE *f, o4_loop_info *info)
{
  class loop *loop = info->target_loop;
  fprintf (f, "  Loop %d (depth=%d, header=bb_%d, latch=bb_%d):\n",
           loop->num, loop_depth (loop),
           loop->header ? loop->header->index : -1,
           loop->latch ? loop->latch->index : -1);
  fprintf (f, "    stmt_count: %u\n", info->stmt_count);
  fprintf (f, "    iv_count: %u\n", info->iv_count);
  fprintf (f, "    has_simple_iv: %s\n",
           info->has_simple_iv ? "yes" : "no");
  if (info->has_simple_iv)
    {
      fprintf (f, "    main_iv.base: ");
      print_generic_expr (f, info->main_iv.base, TDF_SLIM);
      fprintf (f, "\n    main_iv.step: ");
      print_generic_expr (f, info->main_iv.step, TDF_SLIM);
      fprintf (f, "\n    main_iv.no_overflow: %s\n",
               info->main_iv.no_overflow ? "yes" : "no");
    }
  fprintf (f, "    has_constant_bound: %s\n",
           info->has_constant_bound ? "yes" : "no");
  if (info->niter_expr)
    {
      fprintf (f, "    niter_expr: ");
      print_generic_expr (f, info->niter_expr, TDF_SLIM);
      fprintf (f, "\n");
    }
  if (info->niter_cst)
    {
      fprintf (f, "    niter_cst: ");
      print_dec (wi::to_widest (info->niter_cst), f, SIGNED);
      fprintf (f, "\n");
    }
}

/* ===== 主执行函数 ===== */

static unsigned int
o4_loop_analysis_execute (function *fun)
{
  if (!flag_o4)
    return 0;

  /* Pass 1 (superblock) 的尾复制和块重排可能破坏 loop info:
     - get_loop_body 可能返回已删除的块 (导致段错误)
     - LOOPS_NORMAL 状态可能丢失 (导致 scev_initialize assert 失败)
     修复: 仅当 loop info 不存在或状态不满足时才重建.
     注意: 若本 pass 位于 pass_tree_loop 内部 (scev_cprop 之后),
     loop info 已存在且被后续 pass 依赖, 不能盲目重建. */
  if (!current_loops || !loops_state_satisfies_p (cfun, LOOPS_NORMAL))
    {
      if (current_loops)
        loop_optimizer_finalize (cfun);
      loop_optimizer_init (LOOPS_NORMAL);
    }

  /* 检查 current_loops 是否可用 */
  if (!current_loops || !loops_state_satisfies_p (cfun, LOOPS_NORMAL))
    return 0;

  /* 初始化 SCEV (若未初始化) */
  bool scev_local_init = false;
  if (!scev_initialized_p ())
    {
      scev_initialize ();
      scev_local_init = true;
    }

  o4_loop_analysis_data data;
  data.scev_local_init = scev_local_init;
  o4_la_data = &data;

  /* 遍历所有循环 (GCC 15 新 API: loops_list + range-based for)
     flags=0 表示不包含根循环, 避免直接访问 current_loops->larray
     (GCC 15 中 larray 是 vec<loop*, va_gc>* 指针, 不可直接索引) */
  loops_list loops (fun, 0);
  unsigned analyzed = 0;

  for (loop_p loop : loops)
    {
      if (analyzed >= O4_LA_MAX_LOOPS_PER_FN)
        break;

      if (!loop || !loop->header)
        continue;

      /* 跳过最外层伪循环 (depth=0 是函数根循环) */
      if (loop_depth (loop) < O4_LA_MIN_LOOP_DEPTH)
        continue;

      o4_loop_info *info = o4_analyze_one_loop (loop);
      data.infos.safe_push (info);
      ++analyzed;
    }

  /* dump 输出 (如果 -fdump-tree-loop-analysis-o4) */
  if (dump_file)
    {
      fprintf (dump_file,
               "\n=== O4 Pass 2a: Loop Analysis Report for '%s' ===\n",
               function_name (fun));
      fprintf (dump_file, "Total loops analyzed: %u\n\n",
               (unsigned) data.infos.length ());

      for (o4_loop_info *info : data.infos)
        o4_dump_loop_info (dump_file, info);

      /* 汇总统计 */
      unsigned const_loops = 0;
      unsigned iv_loops = 0;
      for (o4_loop_info *info : data.infos)
        {
          if (info->has_constant_bound)
            ++const_loops;
          if (info->has_simple_iv)
            ++iv_loops;
        }
      fprintf (dump_file, "\nSummary:\n");
      fprintf (dump_file, "  Constant-bound loops: %u / %u\n",
               const_loops, (unsigned) data.infos.length ());
      fprintf (dump_file, "  Loops with simple IV: %u / %u\n",
               iv_loops, (unsigned) data.infos.length ());
      fprintf (dump_file, "=== End O4 Pass 2a ===\n\n");
    }

  /* 清理 */
  for (o4_loop_info *info : data.infos)
    delete info;
  o4_la_data = nullptr;

  /* 仅本 pass 初始化的 SCEV 才 finalize (避免影响后续 pass) */
  if (scev_local_init)
    scev_finalize ();

  /* 本 pass 不修改 IR, 无需更新 SSA */
  return 0;
}

/* ===== Pass 声明与注册 ===== */

const pass_data o4_pass_data_loop_analysis = {
  GIMPLE_PASS,              /* type */
  "loop_analysis_o4",       /* name */
  OPTGROUP_LOOP,            /* optinfo_flags */
  TV_TREE_SSA_OTHER,        /* tv_id */
  PROP_cfg | PROP_ssa,      /* properties_required */
  0,                        /* properties_provided */
  0,                        /* properties_destroyed */
  0,                        /* todo_flags_start */
  0,                        /* todo_flags_finish */
};

class pass_loop_analysis_o4 : public gimple_opt_pass
{
public:
  pass_loop_analysis_o4 (gcc::context *ctxt)
    : gimple_opt_pass (o4_pass_data_loop_analysis, ctxt)
  {}

  /* gate: 仅在 -O3+ 且 -fo4 开启时执行
     pass 位于 pass_superblock_o4 之后, loop info 应已可用 */
  bool gate (function *fun) final override
  {
    (void) fun;  /* 避免 -Wunused-parameter */
    return (optimize >= 3 && flag_o4);
  }

  unsigned int execute (function *fun) final override
  {
    return o4_loop_analysis_execute (fun);
  }
};

gimple_opt_pass *
make_pass_loop_analysis_o4 (gcc::context *ctxt)
{
  return new pass_loop_analysis_o4 (ctxt);
}
