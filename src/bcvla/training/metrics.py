"""bcvla.training.metrics: MSE 评估指标计算。

报告口径
--------
**主指标**：归一化空间 MSE（``mse_norm``）——模型在训练目标空间的误差，
可直接与不同数据集/算法横向比较，不受动作量纲影响。

**辅助指标**：反归一化后逐关节 MSE（``mse_per_joint_raw``，单位：rad 或 m），
用于直观理解误差大小，作为报告补充。

使用示例
--------
::

    metrics = mse_metrics(model, test_ds, normalizer, slice(7, 14))
    print(f"mse_norm={metrics['mse_norm']:.6f}")
    print(f"per_joint_raw={[f'{v:.4f}' for v in metrics['mse_per_joint_raw']]}")
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from bcvla.data.dataset import Normalizer
from bcvla.utils.logging import get_logger

logger = get_logger(__name__)

_NUM_WORKERS: int = 0   # Windows 单进程，与 trainer.py 保持一致


def mse_metrics(
    model:        torch.nn.Module,
    test_ds:      Dataset,
    normalizer:   Normalizer,
    action_slice: slice = slice(7, 14),
    batch_size:   int   = 512,
) -> dict:
    """在测试集上计算归一化 MSE 与反归一化逐关节 MSE。

    Args:
        model:        已训练的 MLP（将自动切换 eval 模式）。
        test_ds:      测试集 Dataset，``__getitem__`` 返回归一化后的 ``(x, y)``。
        normalizer:   仅由训练池拟合的归一化器，用于反归一化动作。
        action_slice: 动作维度切片，与 build_xy 时一致，默认 ``slice(7, 14)``。
        batch_size:   推断时的批大小，不影响结果，仅影响速度。

    Returns:
        ``dict`` 含以下键：

        - ``mse_norm``：归一化空间均值 MSE（float，主要报告口径）。
        - ``mse_per_joint_norm``：归一化空间逐关节 MSE，``list[float]``，长度 out_dim。
        - ``mse_per_joint_raw``：反归一化后逐关节 MSE（rad²/m²），``list[float]``，长度 out_dim。
        - ``n_samples``：测试样本数（int）。
    """
    device = next(model.parameters()).device
    model.eval()

    loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=_NUM_WORKERS,
    )

    # 收集全部预测与标签（归一化空间）
    y_preds: list[np.ndarray] = []
    y_trues: list[np.ndarray] = []

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_pred  = model(X_batch).cpu().numpy()   # [B, out_dim]
            y_true  = y_batch.numpy()                # [B, out_dim]
            y_preds.append(y_pred)
            y_trues.append(y_true)

    y_pred_all = np.concatenate(y_preds, axis=0)   # [N, out_dim]
    y_true_all = np.concatenate(y_trues, axis=0)   # [N, out_dim]
    n_samples  = len(y_pred_all)

    # ── 归一化空间 MSE ────────────────────────────────────────────────────────
    err_norm         = (y_pred_all - y_true_all) ** 2          # [N, out_dim]
    mse_norm         = float(err_norm.mean())                   # 标量
    mse_per_dim_norm = err_norm.mean(axis=0).tolist()           # [out_dim]

    # ── 反归一化 → 原始动作空间 MSE ──────────────────────────────────────────
    act_std  = normalizer.act_std[action_slice].astype(np.float32)   # [out_dim]
    act_mean = normalizer.act_mean[action_slice].astype(np.float32)  # [out_dim]

    # 逆变换：y_raw = y_norm * std + mean
    y_pred_raw = y_pred_all * act_std + act_mean   # [N, out_dim]
    y_true_raw = y_true_all * act_std + act_mean   # [N, out_dim]

    err_raw          = (y_pred_raw - y_true_raw) ** 2   # [N, out_dim]
    mse_per_dim_raw  = err_raw.mean(axis=0).tolist()    # [out_dim]

    result = {
        "mse_norm":           mse_norm,
        "mse_per_joint_norm": mse_per_dim_norm,
        "mse_per_joint_raw":  mse_per_dim_raw,
        "n_samples":          n_samples,
    }

    logger.info(
        "mse_metrics（n=%d）：mse_norm=%.6f  per_joint_raw=%s",
        n_samples,
        mse_norm,
        [f"{v:.4f}" for v in mse_per_dim_raw],
    )
    return result
