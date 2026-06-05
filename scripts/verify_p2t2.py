"""P2T2 验收脚本：在线性可拟合玩具数据上验证 Trainer 收敛与 mse_metrics 输出。

验收标准（coding_plan P2T2）
----------------------------
1. Trainer.fit 在玩具数据上使 mse_norm 显著下降并收敛（下降 > 50%）
2. mse_metrics 返回正确结构：mse_norm（float）、mse_per_joint_raw（list[float]）
3. Early stopping 机制在 patience 轮后触发
4. 最优权重恢复：fit 返回的模型 val_mse == history.best_val_loss

运行方式（从 brain-coreset-vla/ 目录）::

    python scripts/verify_p2t2.py
"""

import sys
sys.path.insert(0, "src")

import dataclasses

import numpy as np
import torch

from bcvla.config import load_config
from bcvla.data.dataset import FeatureRegressionDataset, Normalizer
from bcvla.models.mlp import MLPRegressor
from bcvla.training.trainer import Trainer
from bcvla.training.metrics import mse_metrics
from bcvla.utils.seed import set_seed

print("=" * 65)
print("P2T2 验收：Trainer + mse_metrics")
print("=" * 65)

set_seed(42)

# ── 生成线性可拟合玩具数据 ──────────────────────────────────────────────────
# y = X @ W + ε（小噪声），MLP 应能拟合
IN_DIM, OUT_DIM, N = 64, 7, 2000

rng = np.random.default_rng(42)
W   = rng.standard_normal((IN_DIM, OUT_DIM)).astype(np.float32) * 0.3
X   = rng.standard_normal((N, IN_DIM)).astype(np.float32)
y   = (X @ W + rng.standard_normal((N, OUT_DIM)).astype(np.float32) * 0.05)

# 简单归一化（模拟 build_xy 的输出）
X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
y = (y - y.mean(axis=0)) / (y.std(axis=0) + 1e-8)

n_train = 1600
train_ds = FeatureRegressionDataset(X[:n_train], y[:n_train])
val_ds   = FeatureRegressionDataset(X[n_train:], y[n_train:])
test_ds  = FeatureRegressionDataset(X[n_train:], y[n_train:])   # 简化：val==test

# ── 构造加速用 Config ────────────────────────────────────────────────────────
cfg = load_config()
# 用 dataclasses.replace 安全覆写 train 子配置
cfg = dataclasses.replace(
    cfg,
    train=dataclasses.replace(
        cfg.train,
        max_epochs=100,
        patience=15,
        batch_size=64,
        lr=1e-3,
        weight_decay=1e-4,
    ),
)

# ── [1] 训练收敛测试 ─────────────────────────────────────────────────────────
print("\n[1] Trainer.fit —— 线性可拟合玩具数据收敛测试")
model = MLPRegressor(in_dim=IN_DIM, hidden=(128, 64), out_dim=OUT_DIM, dropout=0.1)

trainer = Trainer()
model, history = trainer.fit(model, train_ds, val_ds, cfg)

initial_val = history.val_losses[0]
best_val    = history.best_val_loss
drop_ratio  = (initial_val - best_val) / (abs(initial_val) + 1e-12)

print(f"  初始 val_mse    : {initial_val:.6f}")
print(f"  最优 val_mse    : {best_val:.6f}  @ epoch {history.best_epoch}")
print(f"  总训练 epochs   : {len(history.val_losses)}")
print(f"  Early stopping  : {history.stopped_early}")
print(f"  loss 下降幅度   : {drop_ratio:.1%}（要求 > 50%）")

assert drop_ratio > 0.50, (
    f"收敛不足：val_mse 仅下降 {drop_ratio:.1%}（期望 > 50%）"
)
print("  [OK] 收敛：loss 下降 > 50%")

# ── [2] Early stopping 触发测试 ─────────────────────────────────────────────
print("\n[2] Early stopping —— patience 设为 3 应快速触发")
cfg_tiny = dataclasses.replace(
    cfg,
    train=dataclasses.replace(cfg.train, max_epochs=200, patience=3),
)
model2 = MLPRegressor(in_dim=IN_DIM, hidden=(128, 64), out_dim=OUT_DIM, dropout=0.1)
_, hist2 = trainer.fit(model2, train_ds, val_ds, cfg_tiny)
assert hist2.stopped_early, "patience=3 应触发 early stopping"
assert len(hist2.val_losses) < 200, "应在 max_epochs 前停止"
print(f"  stopped_early={hist2.stopped_early}  "
      f"在 epoch {len(hist2.val_losses)}/{200} 停止（patience=3）")
print("  [OK] Early stopping 正常触发")

# ── [3] 最优权重恢复验证 ─────────────────────────────────────────────────────
print("\n[3] 最优权重恢复 —— fit 返回模型的 val_mse 应等于 history.best_val_loss")
model3 = MLPRegressor(in_dim=IN_DIM, hidden=(128, 64), out_dim=OUT_DIM, dropout=0.0)
cfg_verif = dataclasses.replace(
    cfg,
    train=dataclasses.replace(cfg.train, max_epochs=50, patience=5),
)
model3, hist3 = trainer.fit(model3, train_ds, val_ds, cfg_verif)

# 手动计算返回模型在验证集上的 MSE
model3.eval()
with torch.no_grad():
    xs, ys = zip(*[val_ds[i] for i in range(len(val_ds))])
    xs = torch.stack(xs)
    ys = torch.stack(ys)
    pred = model3(xs)
    actual_val_mse = float(((pred - ys) ** 2).mean())

assert abs(actual_val_mse - hist3.best_val_loss) < 1e-4, (
    f"最优权重恢复失败：实际 MSE={actual_val_mse:.6f}，"
    f"记录 best={hist3.best_val_loss:.6f}"
)
print(f"  实际 val_mse={actual_val_mse:.6f}  "
      f"记录 best_val_loss={hist3.best_val_loss:.6f}")
print("  [OK] 最优权重已正确恢复")

# ── [4] mse_metrics 输出结构与数值 ─────────────────────────────────────────
print("\n[4] mse_metrics —— 输出结构与数值合法性")
# 构造一个最小归一化器（玩具数据 act_mean=0, act_std=1，反归一化后 raw==norm）
norm_toy = Normalizer(
    feat_mean=np.zeros(512, np.float32),
    feat_std=np.ones(512, np.float32),
    act_mean=np.zeros(14, np.float32),
    act_std=np.ones(14, np.float32),
)
# action_slice 对应 y 的 OUT_DIM=7 维，取全 14 维内的前 7 维
action_slice = slice(0, OUT_DIM)

result = mse_metrics(model, test_ds, norm_toy, action_slice=action_slice)

assert "mse_norm"           in result, "缺少 mse_norm"
assert "mse_per_joint_norm" in result, "缺少 mse_per_joint_norm"
assert "mse_per_joint_raw"  in result, "缺少 mse_per_joint_raw"
assert "n_samples"          in result, "缺少 n_samples"
assert isinstance(result["mse_norm"],           float),       "mse_norm 应为 float"
assert isinstance(result["mse_per_joint_norm"], list),        "mse_per_joint_norm 应为 list"
assert isinstance(result["mse_per_joint_raw"],  list),        "mse_per_joint_raw 应为 list"
assert len(result["mse_per_joint_norm"]) == OUT_DIM,          "维度数应与 out_dim 一致"
assert len(result["mse_per_joint_raw"])  == OUT_DIM,          "维度数应与 out_dim 一致"
assert result["n_samples"]               == len(test_ds),     "n_samples 应与 test_ds 长度一致"
assert result["mse_norm"] >= 0,                               "mse_norm 不应为负"

print(f"  mse_norm           = {result['mse_norm']:.6f}")
print(f"  mse_per_joint_norm = {[f'{v:.4f}' for v in result['mse_per_joint_norm']]}")
print(f"  mse_per_joint_raw  = {[f'{v:.4f}' for v in result['mse_per_joint_raw']]}")
print(f"  n_samples          = {result['n_samples']}")
# act_std=1 时，raw MSE 应等于 norm MSE（每维度）
for vn, vr in zip(result["mse_per_joint_norm"], result["mse_per_joint_raw"]):
    assert abs(vn - vr) < 1e-5, f"act_std=1 时 norm/raw 应相等：{vn:.6f} vs {vr:.6f}"
print("  [OK] act_std=1 时 norm/raw MSE 完全一致")
print("  [OK] mse_metrics 输出结构与数值均合法")

print("\n" + "=" * 65)
print("P2T2 验收全部通过")
print("=" * 65)
