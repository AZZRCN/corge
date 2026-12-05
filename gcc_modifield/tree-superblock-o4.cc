/* O4 Pass 1: Superblock Formation (超级块构造)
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

/* 设计来源: CLAUDE GCC-O4-Design/Superblock.md
   核心思想: 通过 trace 形成和尾复制，重新组织代码的热路径布局。
   预期效果: 8-15% 性能提升
   约束: 单次尾复制 ≤20 stmt, 单函数膨胀 ≤50%, 全局膨胀 ≤30%, 最小块 ≥2 stmt */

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
#include "cfg.h"
#include "cfgloop.h"
#include "gimple-iterator.h"
#include "tree-cfg.h"
#include "basic-block.h"
#include "function.h"
#include "cfganal.h"
#include "cgraph.h"
#include "dumpfile.h"

/* ===== 配置常量 (来自 CLAUDE 设计) ===== */
#define O4_MAX_TAIL_DUP_SIZE    20    /* 单次尾复制块大小上限 (stmt) */
#define O4_MAX_FUNC_EXPANSION   0.5   /* 单函数膨胀上限 (50%) */
#define O4_MIN_BLOCK_SIZE       2     /* 最小有效块大小 */
#define O4_MAX_TAIL_DUP_DEPTH   3     /* 尾复制递归深度上限 */

/* 启发式权重 (CLAUDE Trace Selection) */
#define O4_W_BACK_EDGE          1000
#define O4_W_LOOP_DEPTH_BASE    100
#define O4_W_FALLTHROUGH        200
#define O4_W_INDEGREE_BASE      50
#define O4_W_SMALL_BLOCK        25
#define O4_W_FFT_BUTTERFLY      500   /* FFT butterfly 额外权重 */
#define O4_W_GMP_REDUCTION      150   /* GMP modular reduction 额外权重 */

/* ===== 数据结构 ===== */

/* Trace: 线性基本块序列 */
struct o4_trace {
  auto_vec<basic_block> blocks;   /* Trace 内的基本块序列 */
  basic_block head;               /* 头块 */
  basic_block tail;               /* 尾块 */
  auto_vec<edge> exit_edges;      /* Trace 的出边 */
  int hotness;                    /* 热度评分 */
  int total_stmts;                /* 当前 Trace 的语句总数 */
  int orig_size;                  /* 原始大小 (用于膨胀计算) */
};

/* Superblock pass 工作数据 */
struct o4_superblock_pass {
  function *func;
  hash_map<basic_block, int> hotness_map;  /* 块热度缓存 */
  auto_vec<o4_trace *> traces;             /* 所有 trace */
  hash_set<basic_block> covered_blocks;    /* 已覆盖的块 */
  int orig_total_stmts;                    /* 原始总语句数 */
  int new_total_stmts;                     /* 新总语句数 */
};

/* ===== 辅助函数 ===== */

/* 前置声明 */
static int o4_compute_hotness (o4_superblock_pass *pass, basic_block bb);

/* qsort 比较函数需要函数指针 (lambda 不能转换), 用全局指针传递 pass */
static o4_superblock_pass *o4_qsort_pass = nullptr;

static int
o4_cmp_blocks_by_hotness (const void *a, const void *b)
{
  basic_block ba = *(const basic_block *) a;
  basic_block bb = *(const basic_block *) b;
  int ha = o4_compute_hotness (o4_qsort_pass, ba);
  int hb = o4_compute_hotness (o4_qsort_pass, bb);
  return hb - ha;
}

static int
o4_cmp_traces_by_hotness (const void *a, const void *b)
{
  const o4_trace *ta = *(const o4_trace * const *) a;
  const o4_trace *tb = *(const o4_trace * const *) b;
  return tb->hotness - ta->hotness;
}

/* 统计基本块中的 GIMPLE 语句数 */
static int
o4_count_stmts (basic_block bb)
{
  int count = 0;
  for (gimple_stmt_iterator gsi = gsi_start_bb (bb); !gsi_end_p (gsi);
       gsi_next (&gsi))
    ++count;
  return count;
}

/* 判断边是否是回边 (循环) */
static bool
o4_is_back_edge (edge e)
{
  if (!e || !e->dest || !e->src)
    return false;
  /* GCC 的 loop 结构: 如果 dest 支配 src, 则是回边 */
  return dominated_by_p (CDI_DOMINATORS, e->dest, e->src);
}

/* 判断基本块是否是循环头 */
static bool
o4_is_loop_header (basic_block bb)
{
  if (!bb->loop_father)
    return false;
  return bb == bb->loop_father->header;
}

/* 获取循环嵌套深度 (GCC 15: loop::depth 成员已移除, 用 loop_depth() 函数) */
static int
o4_get_loop_depth (basic_block bb)
{
  if (!bb->loop_father)
    return 0;
  return loop_depth (bb->loop_father);
}

/* ===== Phase 1: 块热度评分 (CLAUDE compute_block_hotness) ===== */

static int
o4_compute_hotness (o4_superblock_pass *pass, basic_block bb)
{
  /* 检查缓存 */
  int *cached = pass->hotness_map.get (bb);
  if (cached)
    return *cached;

  int score = 0;

  /* 启发式 1: 回边检测 (权重 1000) */
  edge e;
  edge_iterator ei;
  FOR_EACH_EDGE (e, ei, bb->preds)
    {
      if (o4_is_back_edge (e))
        score += O4_W_BACK_EDGE;
    }

  /* 启发式 2: 循环嵌套深度 (权重 100*depth) */
  int depth = o4_get_loop_depth (bb);
  score += depth * O4_W_LOOP_DEPTH_BASE;

  /* 启发式 3: 入度 (权重 50*min(in_degree, 5)) */
  int in_degree = EDGE_COUNT (bb->preds);
  score += MIN (in_degree, 5) * O4_W_INDEGREE_BASE;

  /* 启发式 4: 块大小 (小块复制成本低) */
  int block_size = o4_count_stmts (bb);
  if (block_size <= 5)
    score += O4_W_SMALL_BLOCK;
  else if (block_size <= 10)
    score += 10;

  /* 启发式 5: Edge frequency (GCC 15: edge::frequency() 移除, 用 EDGE_FREQUENCY 宏) */
  int total_freq = 0;
  int max_freq = 0;
  FOR_EACH_EDGE (e, ei, bb->preds)
    {
      int freq = EDGE_FREQUENCY (e);
      total_freq += freq;
      if (freq > max_freq)
        max_freq = freq;
    }
  if (max_freq > 0)
    score += (total_freq / (max_freq + 1)) * O4_W_FALLTHROUGH / 100;

  /* FFT/GMP 特殊优化: 检测 butterfly 循环特征 */
  if (depth >= 2)
    {
      bool has_bit_op = false;
      int mul_add_count = 0;
      for (gimple_stmt_iterator gsi = gsi_start_bb (bb); !gsi_end_p (gsi);
           gsi_next (&gsi))
        {
          gimple *stmt = gsi_stmt (gsi);
          tree_code code = gimple_assign_rhs_code (stmt);
          if (code == BIT_AND_EXPR || code == BIT_IOR_EXPR
              || code == BIT_XOR_EXPR
              || code == LSHIFT_EXPR || code == RSHIFT_EXPR)
            has_bit_op = true;
          if (code == MULT_EXPR || code == PLUS_EXPR || code == MINUS_EXPR)
            ++mul_add_count;
        }
      if (has_bit_op || mul_add_count >= 4)
        score += O4_W_FFT_BUTTERFLY;
    }

  /* 缓存结果 */
  pass->hotness_map.put (bb, score);
  return score;
}

/* ===== Phase 2: Trace Formation (CLAUDE extract_trace_from) ===== */

static o4_trace *
o4_extract_trace (o4_superblock_pass *pass, basic_block seed_bb)
{
  o4_trace *trace = new o4_trace ();
  trace->blocks.safe_push (seed_bb);
  trace->head = seed_bb;
  trace->tail = seed_bb;
  trace->hotness = o4_compute_hotness (pass, seed_bb);
  trace->orig_size = o4_count_stmts (seed_bb);
  trace->total_stmts = trace->orig_size;

  /* 向后延伸 (找单后继) - 排除 ENTRY/EXIT 块 */
  basic_block current = seed_bb;
  while (EDGE_COUNT (current->succs) == 1)
    {
      edge succ_edge = EDGE_SUCC (current, 0);
      basic_block succ = succ_edge->dest;

      /* 停止条件 */
      if (succ == ENTRY_BLOCK_PTR_FOR_FN (pass->func))
        break;
      if (succ == EXIT_BLOCK_PTR_FOR_FN (pass->func))
        break;
      if (EDGE_COUNT (succ->preds) > 1)
        break;
      if (pass->covered_blocks.contains (succ))
        break;
      if (o4_is_loop_header (succ))
        break;

      trace->blocks.safe_push (succ);
      trace->tail = succ;
      trace->hotness += o4_compute_hotness (pass, succ);
      int sz = o4_count_stmts (succ);
      trace->total_stmts += sz;
      trace->orig_size += sz;
      current = succ;
    }

  /* 向前延伸 (找单前驱) - 排除 ENTRY/EXIT 块, 它们不能被 move */
  current = seed_bb;
  while (EDGE_COUNT (current->preds) == 1)
    {
      edge pred_edge = EDGE_PRED (current, 0);
      basic_block pred = pred_edge->src;

      if (pred == ENTRY_BLOCK_PTR_FOR_FN (pass->func))
        break;
      if (pred == EXIT_BLOCK_PTR_FOR_FN (pass->func))
        break;
      if (EDGE_COUNT (pred->succs) > 1)
        break;
      if (pass->covered_blocks.contains (pred))
        break;

      trace->blocks.safe_push (pred);
      trace->head = pred;
      trace->hotness += o4_compute_hotness (pass, pred);
      int sz = o4_count_stmts (pred);
      trace->total_stmts += sz;
      trace->orig_size += sz;
      current = pred;
    }

  /* 收集出边 */
  for (basic_block bb : trace->blocks)
    {
      edge e;
      edge_iterator ei;
      FOR_EACH_EDGE (e, ei, bb->succs)
        {
          bool in_trace = false;
          for (basic_block tb : trace->blocks)
            if (tb == e->dest)
              {
                in_trace = true;
                break;
              }
          if (!in_trace)
            trace->exit_edges.safe_push (e);
        }
    }

  return trace;
}

/* ===== Phase 3: Tail Duplication (CLAUDE should_duplicate_tail) ===== */

static bool
o4_should_duplicate_tail (o4_trace *trace, basic_block succ_bb,
                          int func_orig_stmts)
{
  (void) func_orig_stmts;  /* 当前用 trace->orig_size 判断, 参数保留备用 */
  /* 约束 1: 块大小限制 */
  int sz = o4_count_stmts (succ_bb);
  if (sz > O4_MAX_TAIL_DUP_SIZE)
    return false;

  /* 约束 2: 最小块大小 */
  if (sz < O4_MIN_BLOCK_SIZE)
    return false;

  /* 约束 3: 单前驱块无需复制
     实验结论 (2026-07-26, 10M 位稳定测试):
     - preds>=2: add +2.1% 退化, mul +0.2% 持平, div -0.7% 略提速
     - preds>=3: (未用 10M 测,1M 测试 add +5.0% 退化, div -4.1% 提速)
     - 动态门槛(<500用preds>=2): add +2.1% 退化, mul +0.2%, div -0.7%
     结论: 1M 位 add -6.1% 是噪声;10M 位显示 Pass 1 对 add 无提速效果
           保留 preds>=2 (最宽松),收益主要来自 Phase 4 布局重排 */
  if (EDGE_COUNT (succ_bb->preds) <= 1)
    return false;

  /* 约束 4: 单函数膨胀上限 */
  if ((double) (trace->total_stmts + sz)
      > (double) trace->orig_size * (1.0 + O4_MAX_FUNC_EXPANSION))
    return false;

  /* 成本-收益评估 */
  int pred_count = EDGE_COUNT (succ_bb->preds);
  int benefit = pred_count * 50;
  int cost = sz * 10;

  return benefit > cost;
}

/* 执行尾复制 - 使用 GCC 标准的 duplicate_block (cfghooks.cc)
   duplicate_block 内部调用 gimple_duplicate_bb, 会:
   1. 用 create_empty_bb 创建新块
   2. 复制 PHI 节点 (用 create_new_def_for 标记新 SSA def)
   3. 复制普通语句 (gimple_copy)
   4. 复制后继边 (unchecked_make_edge)
   5. 重定向入边 (redirect_edge_and_branch_force, 若传了 e)
   6. 处理 loop_father (add_bb_to_loop)
   注意: duplicate_block 不保留 SSA 形式, 需要后续 update_ssa */
static void
o4_perform_tail_duplication (o4_superblock_pass *pass, o4_trace *trace)
{
  if (trace->exit_edges.is_empty ())
    return;

  int func_orig_stmts = pass->orig_total_stmts;
  int dup_count = 0;

  for (unsigned i = 0; i < trace->exit_edges.length (); ++i)
    {
      edge exit_edge = trace->exit_edges[i];
      basic_block succ_bb = exit_edge->dest;

      if (!o4_should_duplicate_tail (trace, succ_bb, func_orig_stmts))
        continue;

      /* 检查 GCC 是否允许复制此块 (GIMPLE_TRANSACTION, returns_twice 等不可复制) */
      if (!can_duplicate_block_p (succ_bb))
        continue;

      /* 全局膨胀检查 */
      int sz = o4_count_stmts (succ_bb);
      if ((double) (pass->new_total_stmts + sz)
          > (double) pass->orig_total_stmts * (1.0 + 0.30))
        break;  /* 全局膨胀 ≤30% */

      /* 用 GCC 标准的 duplicate_block 复制块
         参数: bb=succ_bb, e=exit_edge (重定向到新块), after=trace->tail (新块位置), id=NULL */
      basic_block new_bb = duplicate_block (succ_bb, exit_edge,
                                            trace->tail);
      if (!new_bb)
        continue;

      /* 刷新 exit_edge 上的 pending stmts (待处理 PHI arg)
         参考 tracer.cc:263 */
      flush_pending_stmts (exit_edge);

      /* 为新块补全 PHI args (duplicate_block 创建 PHI 但不设 incoming arg)
         否则 update_ssa 时 PHI 引用无效触发 get_var_info 段错误
         参考 tracer.cc:262 */
      add_phi_args_after_copy (&new_bb, 1, NULL);

      /* 将 new_bb 加入 trace */
      trace->blocks.safe_push (new_bb);
      trace->tail = new_bb;
      trace->total_stmts += sz;
      pass->new_total_stmts += sz;
      ++dup_count;

      if (dump_file)
        fprintf (dump_file,
                 "O4 Superblock: tail-duplicated bb%d (size=%d, preds=%d) "
                 "-> new bb%d\n",
                 succ_bb->index, sz, EDGE_COUNT (succ_bb->preds),
                 new_bb->index);

      if (dup_count >= O4_MAX_TAIL_DUP_DEPTH)
        break;
    }
}

/* ===== Phase 4: Layout Optimization (CLAUDE optimize_layout) ===== */

static void
o4_optimize_layout (o4_superblock_pass *pass)
{
  /* 按 trace 热度降序重排基本块 */
  auto_vec<o4_trace *> sorted;
  for (o4_trace *t : pass->traces)
    sorted.safe_push (t);

  /* 降序排序 */
  sorted.qsort (o4_cmp_traces_by_hotness);

  /* 构建新块顺序 */
  auto_vec<basic_block> new_order;
  hash_set<basic_block> placed;

  /* 先放热 trace */
  for (o4_trace *t : sorted)
    {
      for (basic_block bb : t->blocks)
        {
          if (!placed.contains (bb))
            {
              new_order.safe_push (bb);
              placed.add (bb);
            }
        }
    }

  /* 再放未覆盖的块 (退化 trace) */
  basic_block bb;
  FOR_EACH_BB_FN (bb, pass->func)
    {
      if (!placed.contains (bb))
        new_order.safe_push (bb);
    }

  /* 应用新顺序 (跳过 ENTRY/EXIT 块, 它们不能被 move) */
  if (new_order.length () > 0)
    {
      basic_block prev = NULL;
      for (basic_block cur : new_order)
        {
          /* 防御: 跳过 ENTRY/EXIT 块 (它们的 next_bb/prev_bb 链特殊) */
          if (cur == ENTRY_BLOCK_PTR_FOR_FN (pass->func)
              || cur == EXIT_BLOCK_PTR_FOR_FN (pass->func))
            continue;
          /* 已经在正确位置则无需 move (避免无意义的链操作) */
          if (prev && prev->next_bb != cur)
            move_block_after (cur, prev);
          if (prev || cur != ENTRY_BLOCK_PTR_FOR_FN (pass->func))
            prev = cur;
        }
    }
}

/* ===== 主执行函数 ===== */

static unsigned int
o4_superblock_execute (function *fun)
{
  if (!flag_o4)
    return 0;

  /* 仅对足够大的函数优化 */
  int total_stmts = 0;
  basic_block bb;
  FOR_EACH_BB_FN (bb, fun)
    total_stmts += o4_count_stmts (bb);

  if (total_stmts < 20)
    return 0;  /* 太小的函数跳过 */

  if (dump_file)
    fprintf (dump_file, "O4 Superblock: function '%s' total_stmts=%d\n",
             function_name (fun), total_stmts);

  /* Phase 3 (尾复制) 已启用 (参考 tracer.cc 安全模式), Phase 4 (布局) 仍禁用.
     Phase 1/2 只做只读分析 (热度 + trace), Phase 3 修改 CFG/SSA. */
  o4_superblock_pass pass;
  pass.func = fun;
  pass.orig_total_stmts = total_stmts;
  pass.new_total_stmts = total_stmts;

  /* Phase 1: 计算所有块热度 */
  FOR_EACH_BB_FN (bb, fun)
    o4_compute_hotness (&pass, bb);

  /* Phase 2: 贪心 Trace 选择 */
  auto_vec<basic_block> sorted_blocks;
  FOR_EACH_BB_FN (bb, fun)
    sorted_blocks.safe_push (bb);

  /* 按热度降序排序 (lambda 不能转函数指针, 用全局指针 + 普通函数) */
  o4_qsort_pass = &pass;
  sorted_blocks.qsort (o4_cmp_blocks_by_hotness);
  o4_qsort_pass = nullptr;

  for (basic_block seed : sorted_blocks)
    {
      if (pass.covered_blocks.contains (seed))
        continue;

      o4_trace *trace = o4_extract_trace (&pass, seed);
      for (basic_block tb : trace->blocks)
        pass.covered_blocks.add (tb);

      pass.traces.safe_push (trace);
    }

  if (dump_file)
    fprintf (dump_file,
             "O4 Superblock: Phase 2 done, %u traces formed\n",
             pass.traces.length ());

  /* Phase 3: 尾复制 (参考 tracer.cc transform_duplicate 安全模式)
     已修复: duplicate_block 后用 flush_pending_stmts + add_phi_args_after_copy
     补全 PHI args, 配合 pass_data 的 TODO_update_ssa 安全更新 SSA. */
  bool changed = false;
  int total_dup_count = 0;
  int total_dup_stmts = 0;
  initialize_original_copy_tables ();
  for (o4_trace *trace : pass.traces)
    {
      int before = pass.new_total_stmts;
      o4_perform_tail_duplication (&pass, trace);
      int delta = pass.new_total_stmts - before;
      if (delta > 0)
        {
          changed = true;
          total_dup_count++;
          total_dup_stmts += delta;
          if (dump_file)
            fprintf (dump_file,
                     "O4 Superblock: trace (head=bb%d) tail-duplicated %d stmts\n",
                     trace->head ? trace->head->index : -1, delta);
        }
    }
  free_original_copy_tables ();

  if (dump_file)
    fprintf (dump_file,
             "O4 Superblock: Phase 3 done, %d traces tail-duplicated, "
             "%d stmts added (orig=%d, new=%d, expansion=%.1f%%)\n",
             total_dup_count, total_dup_stmts,
             pass.orig_total_stmts, pass.new_total_stmts,
             (pass.new_total_stmts - pass.orig_total_stmts) * 100.0
             / pass.orig_total_stmts);

  /* Phase 4: 布局优化 - 按 trace 热度重排基本块
     已修复: pass_data.todo_flags_finish = TODO_update_ssa 自动处理 SSA,
     execute 返回 TODO_cleanup_cfg 触发 cleanup_cfg 合并 fall-through 块. */
  o4_optimize_layout (&pass);
  changed = true;  /* 布局优化改了块顺序 */

  if (dump_file)
    fprintf (dump_file,
             "O4 Superblock: Phase 4 done, layout reordered "
             "(%u traces applied)\n",
             pass.traces.length ());

  /* 清理 */
  for (o4_trace *trace : pass.traces)
    delete trace;

  /* 改了 CFG 后修复 dominance 和 loop state (参考 tracer.cc execute)
     pass_data.todo_flags_finish = TODO_update_ssa 会让 GCC 自动 update_ssa,
     返回 TODO_cleanup_cfg 触发 cleanup_cfg 合并 fall-through 块. */
  if (changed)
    {
      free_dominance_info (CDI_DOMINATORS);
      loops_state_set (LOOPS_NEED_FIXUP);
    }

  return changed ? TODO_cleanup_cfg : 0;
}

/* ===== Pass 声明与注册 ===== */

const pass_data o4_pass_data_superblock = {
  GIMPLE_PASS,              /* type */
  "superblock_o4",          /* name */
  OPTGROUP_LOOP,            /* optinfo_flags (CFG 无独立 OPTGROUP, 用 LOOP) */
  TV_TREE_SSA_OTHER,        /* tv_id */
  PROP_cfg | PROP_ssa,      /* properties_required */
  0,                        /* properties_provided */
  0,                        /* properties_destroyed */
  0,                        /* todo_flags_start */
  TODO_update_ssa,          /* todo_flags_finish (尾复制后自动 update_ssa) */
};

class pass_superblock_o4 : public gimple_opt_pass
{
public:
  pass_superblock_o4 (gcc::context *ctxt)
    : gimple_opt_pass (o4_pass_data_superblock, ctxt)
  {}

  /* gate: 仅在 -O3 及以上且 -fo4 开启时执行
     pass 位于 pass_cleanup_cfg_post_optimizing 之后, loops 已初始化 */
  bool gate (function *fun) final override
  {
    (void) fun;  /* 避免 -Wunused-parameter */
    return (optimize >= 3 && flag_o4);
  }

  unsigned int execute (function *fun) final override
  {
    return o4_superblock_execute (fun);
  }
};

gimple_opt_pass *
make_pass_superblock_o4 (gcc::context *ctxt)
{
  return new pass_superblock_o4 (ctxt);
}
