# optimizer/ml/cycle_predictor.py
#
# ML cycle predictor (tor ch) —— avx2_opt 缺失的一环
#
# 用户 2026-08-23 指令：ML 是优化器中缺失的一环，现在补上。
#
# 设计：
#   输入：GRAPH 子图特征向量（optimizer.graph.ir_graph.feature_vector）
#   输出：预测的 znver3 cycles（标量回归）
#   训练信号：cost_local.estimate_cycles（objdump 静态 cycles，本地可批量生成）
#             + 未来可接 callgrind Ir/cycles 真值
#   用法：
#     python cycle_predictor.py gen-data --out data.pt   # 生成自举数据集
#     python cycle_predictor.py train   --data data.pt   # 训练 MLP
#     python cycle_predictor.py predict --src "..."       # 预测单函数 cycles
#
# 模型：2 隐藏层 MLP（特征维度 -> 64 -> 32 -> 1），MAE/MSE 损失。

from __future__ import annotations
import os
import sys
import argparse
import random
from typing import List, Tuple, Dict

# 路径
HERE = os.path.dirname(os.path.abspath(__file__))   # .../avx2_opt/optimizer/ml
ROOT = os.path.dirname(os.path.dirname(HERE))        # .../avx2_opt/
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "optimizer"))
sys.path.insert(0, os.path.join(ROOT, "profiler"))

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from optimizer.graph.ir_graph import build_graph, feature_vector
import cost_local


FEATURE_KEYS = [
    "n_nodes", "n_load", "n_store", "n_binop", "n_cmp", "n_carry",
    "frac_contig", "frac_stride", "has_accum", "simd_seed", "n_edges",
]
N_FEAT = len(FEATURE_KEYS)


# ---------------------------------------------------------------------------
# 自举数据集生成
# ---------------------------------------------------------------------------
def _gen_hotspot_variants(n: int = 200, seed: int = 0) -> List[Tuple[str, float]]:
    """程序化生成热点函数源码 + cycles 标签。"""
    random.seed(seed)
    samples: List[Tuple[str, float]] = []
    elem_types = ["uint64_t", "int64_t", "double", "uint32_t"]
    ops = ["+", "*", "-", "&", "|", "^"]
    patterns = ["sum", "prod", "assign_zero", "assign_copy",
                "saxpy", "dot", "transpose_1d", "scale"]

    def wrap(fn: str) -> str:
        return ("#include <cstdint>\n#include <cstdlib>\n#include <immintrin.h>\n"
                + "extern \"C\" " + fn + "\n")

    attempts = 0
    while len(samples) < n and attempts < n * 4:
        attempts += 1
        t = random.choice(elem_types)
        p = random.choice(patterns)
        nv = random.choice([8, 16, 32, 64, 128])
        op = random.choice(ops)
        if p == "sum":
            fn = f"{t} f(const {t}* a, size_t n){{ {t} s=0; for(size_t i=0;i<n;++i) s{op}=a[i]; return s; }}"
        elif p == "prod":
            fn = f"{t} f(const {t}* a, size_t n){{ {t} s=1; for(size_t i=0;i<n;++i) s=s{op}a[i]; return s; }}"
        elif p == "assign_zero":
            fn = f"void f({t}* a, size_t n){{ for(size_t i=0;i<n;++i) a[i]=0; }}"
        elif p == "assign_copy":
            fn = f"void f(const {t}* a, {t}* b, size_t n){{ for(size_t i=0;i<n;++i) b[i]=a[i]; }}"
        elif p == "saxpy":
            fn = f"void f(const {t}* a, {t}* b, size_t n){{ for(size_t i=0;i<n;++i) b[i]=b[i]{op}a[i]; }}"
        elif p == "dot":
            fn = f"{t} f(const {t}* a, const {t}* b, size_t n){{ {t} s=0; for(size_t i=0;i<n;++i) s=s{op}(a[i]*b[i]); return s; }}"
        elif p == "transpose_1d":
            fn = f"void f(const {t}* a, {t}* b, int n){{ for(int i=0;i<n;++i) for(int j=0;j<n;++j) b[j*n+i]=a[i*n+j]; }}"
        elif p == "scale":
            fn = f"void f({t}* a, size_t n){{ for(size_t i=0;i<n;++i) a[i]=a[i]{op}a[i]; }}"
        else:
            continue
        src = wrap(fn)
        # GRAPH 特征
        try:
            g = build_graph(src)
        except Exception:
            continue
        if g is None or not g.nodes:
            continue
        feat = feature_vector(g)
        # cycles 标签
        cyc = cost_local.estimate_cycles(src, "znver3")
        if cyc <= 0:
            continue
        x = [feat[k] for k in FEATURE_KEYS]
        samples.append((x, float(cyc)))
    return samples


class CycleDataset(Dataset):
    def __init__(self, samples: List[Tuple[List[float], float]]):
        self.x = torch.tensor([s[0] for s in samples], dtype=torch.float32)
        self.y = torch.tensor([s[1] for s in samples], dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


class CycleMLP(nn.Module):
    def __init__(self, n_feat: int = N_FEAT, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_feat, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)


def gen_data(out_path: str, n: int = 200, seed: int = 0):
    print(f"[gen] 生成 {n} 个自举样本 (seed={seed}) ...")
    samples = _gen_hotspot_variants(n, seed)
    print(f"[gen] 实际得到 {len(samples)} 条")
    torch.save({"samples": samples, "keys": FEATURE_KEYS}, out_path)
    # 统计
    if samples:
        ys = [s[1] for s in samples]
        print(f"[gen] cycles 范围 [{min(ys):.0f}, {max(ys):.0f}], 均值 {sum(ys)/len(ys):.1f}")


def train(data_path: str, epochs: int = 200, batch: int = 32, lr: int = 1e-3,
          model_out: str = ""):
    ckpt = model_out or os.path.join(HERE, "cycle_mlp.pt")
    blob = torch.load(data_path, weights_only=False)
    samples = blob["samples"]
    ds = CycleDataset(samples)
    # 切分
    n = len(ds)
    ntr = int(n * 0.8)
    train_ds = CycleDataset(samples[:ntr])
    test_ds = CycleDataset(samples[ntr:])
    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch, shuffle=False)

    model = CycleMLP()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.MSELoss()

    print(f"[train] 样本 {n} (train {ntr}, test {n-ntr}), epochs={epochs}")
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for x, y in train_loader:
            opt.zero_grad()
            pred = model(x)
            loss = crit(pred, y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(x)
        # 测试
        model.eval()
        te_loss = 0.0; te_n = 0
        with torch.no_grad():
            for x, y in test_loader:
                pred = model(x)
                te_loss += crit(pred, y).item() * len(x)
                te_n += len(x)
        if (ep+1) % 20 == 0 or ep == 0:
            print(f"  ep {ep+1:3d}  train_MSE={tot/ntr:.4f}  test_MSE={te_loss/max(1,te_n):.4f}")
    torch.save(model.state_dict(), ckpt)
    print(f"[train] 模型已存 {ckpt}")


def predict(src: str, model_path: str = ""):
    ckpt = model_path or os.path.join(HERE, "cycle_mlp.pt")
    if not os.path.isfile(ckpt):
        print(f"[predict] 模型不存在 {ckpt}，请先 train")
        return None
    g = build_graph(src)
    if g is None or not g.nodes:
        print("[predict] GRAPH 构建失败")
        return None
    feat = feature_vector(g)
    x = torch.tensor([feat[k] for k in FEATURE_KEYS], dtype=torch.float32).unsqueeze(0)
    model = CycleMLP()
    model.load_state_dict(torch.load(ckpt, weights_only=False))
    model.eval()
    with torch.no_grad():
        pred = model(x).item()
    print(f"[predict] 预测 cycles = {pred:.1f}  (simd_seed={feat['simd_seed']}, n_nodes={feat['n_nodes']:.0f})")
    # 对比静态估算
    cyc = cost_local.estimate_cycles(src, "znver3")
    print(f"[predict] 静态估算 cycles = {cyc}")
    return pred


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    g = sub.add_parser("gen-data"); g.add_argument("--out", default=os.path.join(HERE, "cycle_data.pt"))
    g.add_argument("--n", type=int, default=200); g.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("train"); t.add_argument("--data", default=os.path.join(HERE, "cycle_data.pt"))
    t.add_argument("--epochs", type=int, default=200); t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=1e-3); t.add_argument("--model-out", default="")
    p = sub.add_parser("predict"); p.add_argument("--src", required=True); p.add_argument("--model", default="")
    args = ap.parse_args()
    if args.cmd == "gen-data":
        gen_data(args.out, args.n, args.seed)
    elif args.cmd == "train":
        train(args.data, args.epochs, args.batch, args.lr, args.model_out)
    elif args.cmd == "predict":
        predict(args.src, args.model)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
