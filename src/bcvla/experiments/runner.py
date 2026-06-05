"""bcvla.experiments.runner: 多种子实验编排器（公平性守门人）。

``ExperimentRunner.run`` 对每个 seed 依次执行
``split → select → build_xy → train → eval``，
收集归一化 MSE，最终输出均值±std 并落盘 JSON。

公平性保证（FR12/C4）
----------------------
同一 seed 下，**两个策略（random / brain_coreset）的以下变量完全相同**：

| 变量               | 保证方式                                               |
|--------------------|------------------------------------------------------|
| 测试集             | ``split_by_episode(seed=seed)`` 确定性输出              |
| 验证集（early stop）| ``np.random.default_rng(seed)`` 同 seed = 同 val 划分 |
| 归一化统计量       | ``fit_normalizer(train_pool_idx)`` 只用训练池           |
| MLP 结构与超参     | 同一 ``cfg``，每 seed 重新初始化权重                    |
| 特征               | 同一冻结缓存（DR4）                                    |

**唯一变量**：``selector.select(...)`` 的选中帧集合。
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from bcvla.config import Config
from bcvla.data.cache import load_cache
from bcvla.data.dataset import (
    FeatureRegressionDataset,
    build_xy,
    fit_normalizer,
    split_by_episode,
)
from bcvla.models.mlp import MLPRegressor
from bcvla.selection.base import Selector, compute_budget
from bcvla.training.metrics import mse_metrics
from bcvla.training.trainer import Trainer
from bcvla.utils.logging import get_logger
from bcvla.utils.seed import set_seed

logger = get_logger(__name__)

# 从训练池中分出的验证集比例（用于 early stopping，不参与梯度更新）
_VAL_RATIO: float = 0.15


@dataclass
class SeedResult:
    """单次种子实验的结果记录。"""

    seed:              int
    mse_norm:          float          # 归一化空间 MSE（主报告口径）
    mse_per_joint_raw: list[float]    # 反归一化后逐关节 MSE [out_dim]
    n_selected:        int            # 实际训练帧数（== budget）
    best_epoch:        int
    stopped_early:     bool
    elapsed_s:         float          # 本 seed 耗时（秒）


@dataclass
class ResultTable:
    """多种子实验汇总结果，可直接 JSON 落盘。"""

    exp_name:       str
    selector_class: str
    budget:         int
    seeds:          list[int]
    mean_mse:       float             # 均值（主比较指标）
    std_mse:        float             # 标准差
    per_seed:       list[SeedResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        """转换为可 JSON 序列化的 dict（SeedResult 也递归展开）。"""
        d = asdict(self)
        return d

    def summary_str(self) -> str:
        """单行人类可读摘要。"""
        return (
            f"[{self.exp_name}] {self.selector_class} | "
            f"budget={self.budget} | "
            f"mse_norm={self.mean_mse:.6f} ± {self.std_mse:.6f} "
            f"(seeds={self.seeds})"
        )


class ExperimentRunner:
    """给定选择器与配置，多种子跑训练 + 评测并汇总结果。

    本类是**公平性守门人**：确保不同 selector 的对比完全控制变量。
    """

    def run(
        self,
        selector: Selector,
        cfg:      Config,
        seeds:    list[int],
        exp_name: str | None = None,
    ) -> ResultTable:
        """执行多种子实验，返回汇总结果并落盘。

        Args:
            selector: 帧选择器（RandomSelector 或 BrainCoresetSelector）。
            cfg:      全局配置（数据/特征/MLP/训练/选择超参）。
            seeds:    随机种子列表，长度决定重复实验次数（建议 ≥5）。
            exp_name: 实验名（用于落盘路径）；None 时从
                      ``cfg.selection.method`` 推断。

        Returns:
            :class:`ResultTable`，含 ``mean_mse``、``std_mse``、``per_seed``。
            同时落盘 ``results/<exp_name>/metrics.json``。
        """
        if exp_name is None:
            exp_name = cfg.selection.method

        selector_class = type(selector).__name__
        action_slice   = slice(*cfg.data.action_slice)          # slice(7, 14)
        out_dim        = cfg.data.action_slice[1] - cfg.data.action_slice[0]  # 7
        in_dim         = 1024 if cfg.feature.use_language else 512

        # ── 一次性加载缓存（DR4：严禁重跑 backbone）─────────────────────────
        bundle = load_cache(cfg.feature.cache_path)
        budget = compute_budget(len(bundle.episode_index), cfg.selection.budget_ratio)

        logger.info(
            "ExperimentRunner 启动：exp=%s  selector=%s  "
            "budget=%d  seeds=%s",
            exp_name, selector_class, budget, seeds,
        )

        trainer     = Trainer()
        seed_results: list[SeedResult] = []

        for seed in seeds:
            t0 = time.perf_counter()
            logger.info("── seed=%d 开始 ──────────────────────────", seed)
            set_seed(seed)

            # ① 按 episode 划分（DR1/DR2）：同 seed 下两策略结果完全一致
            train_pool_idx, test_idx = split_by_episode(
                bundle, cfg.data.n_test_episodes, seed=seed
            )

            # ② 从训练池分出验证集（用于 early stopping，不泄漏到测试集）
            rng_val = np.random.default_rng(seed)
            n_val   = round(_VAL_RATIO * len(train_pool_idx))
            val_idx = rng_val.choice(train_pool_idx, n_val, replace=False)

            # ③ 归一化器：仅用训练池（FR4）
            normalizer = fit_normalizer(bundle, train_pool_idx)

            # ④ 选择器：从完整训练池中选 budget 帧（DR2：不见测试集）
            selected_idx = selector.select(bundle, train_pool_idx, budget, seed=seed)

            # ── 契约后验（DR3 守护）──────────────────────────────────────────
            assert len(selected_idx) == budget, (
                f"DR3 违反：selected={len(selected_idx)} ≠ budget={budget}"
            )

            # ⑤ 构建 (X, y) 矩阵（归一化统计量来自训练池，FR4）
            X_sel, y_sel   = build_xy(bundle, selected_idx, normalizer,
                                      cfg.feature.use_language, action_slice)
            X_val, y_val   = build_xy(bundle, val_idx, normalizer,
                                      cfg.feature.use_language, action_slice)
            X_test, y_test = build_xy(bundle, test_idx, normalizer,
                                      cfg.feature.use_language, action_slice)

            train_ds = FeatureRegressionDataset(X_sel,  y_sel)
            val_ds   = FeatureRegressionDataset(X_val,  y_val)
            test_ds  = FeatureRegressionDataset(X_test, y_test)

            # ⑥ 从头初始化 MLP（同结构/超参，唯一变量 = selected_idx）
            model = MLPRegressor(
                in_dim=in_dim,
                hidden=tuple(cfg.mlp.hidden),
                out_dim=out_dim,
                dropout=cfg.mlp.dropout,
            )

            # ⑦ 训练（early stopping 基于 val_ds，test_ds 对训练不可见）
            model, history = trainer.fit(model, train_ds, val_ds, cfg)

            # ⑧ 在冻结测试集上评测
            metrics = mse_metrics(model, test_ds, normalizer, action_slice)

            elapsed = time.perf_counter() - t0
            sr = SeedResult(
                seed              = seed,
                mse_norm          = metrics["mse_norm"],
                mse_per_joint_raw = metrics["mse_per_joint_raw"],
                n_selected        = int(len(selected_idx)),
                best_epoch        = history.best_epoch,
                stopped_early     = history.stopped_early,
                elapsed_s         = round(elapsed, 2),
            )
            seed_results.append(sr)

            logger.info(
                "seed=%d 完成：mse_norm=%.6f  best_epoch=%d  耗时 %.1f s",
                seed, sr.mse_norm, sr.best_epoch, sr.elapsed_s,
            )

        # ── 汇总统计 ─────────────────────────────────────────────────────────
        mse_values = [r.mse_norm for r in seed_results]
        result = ResultTable(
            exp_name       = exp_name,
            selector_class = selector_class,
            budget         = budget,
            seeds          = list(seeds),
            mean_mse       = float(np.mean(mse_values)),
            std_mse        = float(np.std(mse_values, ddof=1) if len(mse_values) > 1 else 0.0),
            per_seed       = seed_results,
        )

        logger.info(result.summary_str())

        # ── 落盘 ─────────────────────────────────────────────────────────────
        out_dir = Path(cfg.experiment.out_dir) / exp_name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "metrics.json"
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(result.to_dict(), fh, ensure_ascii=False, indent=2)
        logger.info("结果已落盘：%s", out_path)

        return result
