"""bcvla.training.trainer: 训练循环 + early stopping。

提供 :class:`Trainer` 与 :class:`TrainHistory`。

训练策略
--------
- 优化器：AdamW（weight_decay 通过 L2 正则稳定训练）
- 损失函数：MSELoss（归一化空间，与 MSE 报告口径一致）
- Early stopping：验证 MSE 连续 ``patience`` 轮不改善则停止
- 最优权重：每次验证 MSE 刷新最低时 ``deepcopy`` 保存；训练结束后自动恢复

使用示例
--------
::

    trainer = Trainer()
    model, history = trainer.fit(model, train_ds, val_ds, cfg)
    print(f"best_val_loss={history.best_val_loss:.6f}  epoch={history.best_epoch}")
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from bcvla.config import Config
from bcvla.utils.logging import get_logger

logger = get_logger(__name__)

# Windows 下 DataLoader 多进程 fork 有坑，强制单进程
_NUM_WORKERS: int = 0


@dataclass
class TrainHistory:
    """训练过程记录。

    Attributes:
        train_losses:  每 epoch 在训练集上的 MSE（归一化空间）
        val_losses:    每 epoch 在验证集上的 MSE（归一化空间）
        best_val_loss: 最优验证 MSE
        best_epoch:    达到 best_val_loss 时的 epoch（1-based）
        stopped_early: 是否因 early stopping 提前终止
    """

    train_losses:  list[float] = field(default_factory=list)
    val_losses:    list[float] = field(default_factory=list)
    best_val_loss: float       = float("inf")
    best_epoch:    int         = 0
    stopped_early: bool        = False


class Trainer:
    """封装训练循环、early stopping 与权重恢复。

    无状态类：每次调用 ``fit`` 均从零开始，互不干扰。
    """

    def fit(
        self,
        model:    nn.Module,
        train_ds: Dataset,
        val_ds:   Dataset,
        cfg:      Config,
    ) -> tuple[nn.Module, TrainHistory]:
        """训练模型并返回最优权重版本与训练历史。

        Args:
            model:    待训练的 MLP（权重就地修改，函数返回时已恢复最优权重）。
            train_ds: 训练集 :class:`~bcvla.data.dataset.FeatureRegressionDataset`。
            val_ds:   验证集（用于 early stopping，**不参与梯度更新**）。
            cfg:      含 ``train``（lr/weight_decay/batch_size/max_epochs/patience）
                      的顶层配置。

        Returns:
            ``(model, history)``：model 已恢复 best_val_loss 时刻的权重；
            history 记录全程 train/val loss 与停止信息。
        """
        tcfg = cfg.train
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)

        train_loader = DataLoader(
            train_ds,
            batch_size=tcfg.batch_size,
            shuffle=True,
            num_workers=_NUM_WORKERS,
            pin_memory=(device.type == "cuda"),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=tcfg.batch_size * 4,   # 验证时无梯度，可用更大 batch
            shuffle=False,
            num_workers=_NUM_WORKERS,
            pin_memory=(device.type == "cuda"),
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=tcfg.lr,
            weight_decay=tcfg.weight_decay,
        )
        criterion = nn.MSELoss()

        history       = TrainHistory()
        best_sd       = copy.deepcopy(model.state_dict())  # 保存最优权重
        no_improve    = 0                                   # 连续未改善轮数

        log_interval = max(1, tcfg.max_epochs // 10)       # 每 10% 进度打一次日志

        for epoch in range(1, tcfg.max_epochs + 1):
            # ── 训练 pass ──────────────────────────────────────────────────────
            model.train()
            train_loss_sum = 0.0
            n_train        = 0
            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)

                optimizer.zero_grad()
                y_pred = model(X_batch)              # [B, out_dim]
                loss   = criterion(y_pred, y_batch)
                loss.backward()
                optimizer.step()

                train_loss_sum += loss.item() * len(X_batch)
                n_train        += len(X_batch)

            train_loss = train_loss_sum / n_train
            history.train_losses.append(train_loss)

            # ── 验证 pass ──────────────────────────────────────────────────────
            model.eval()
            val_loss_sum = 0.0
            n_val        = 0
            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    X_batch = X_batch.to(device)
                    y_batch = y_batch.to(device)
                    y_pred  = model(X_batch)
                    loss    = criterion(y_pred, y_batch)
                    val_loss_sum += loss.item() * len(X_batch)
                    n_val        += len(X_batch)

            val_loss = val_loss_sum / n_val
            history.val_losses.append(val_loss)

            # ── 日志 ───────────────────────────────────────────────────────────
            if epoch % log_interval == 0 or epoch == 1:
                logger.info(
                    "epoch %3d/%d  train_mse=%.6f  val_mse=%.6f%s",
                    epoch, tcfg.max_epochs,
                    train_loss, val_loss,
                    "  *" if val_loss < history.best_val_loss else "",
                )

            # ── Early stopping + 保存最优权重 ──────────────────────────────────
            if val_loss < history.best_val_loss:
                history.best_val_loss = val_loss
                history.best_epoch    = epoch
                best_sd               = copy.deepcopy(model.state_dict())
                no_improve            = 0
            else:
                no_improve += 1
                if no_improve >= tcfg.patience:
                    history.stopped_early = True
                    logger.info(
                        "Early stopping 触发（epoch %d，patience=%d）"
                        "  best_val_mse=%.6f @ epoch %d",
                        epoch, tcfg.patience,
                        history.best_val_loss, history.best_epoch,
                    )
                    break

        # ── 恢复最优权重 ────────────────────────────────────────────────────────
        model.load_state_dict(best_sd)
        model.eval()

        logger.info(
            "训练完成：best_val_mse=%.6f  best_epoch=%d  "
            "总 epochs=%d  early_stop=%s",
            history.best_val_loss,
            history.best_epoch,
            len(history.val_losses),
            history.stopped_early,
        )
        return model, history
