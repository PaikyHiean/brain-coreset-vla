#!/usr/bin/env python
"""脚本02：随机 10% baseline，多种子 MSE±std（AC2）。

从训练池中均匀无放回抽取 budget 帧，训练 MLP 并在冻结测试集上评测。
重复 ≥5 个随机种子，报告均值±标准差，满足 FR7/FR13 可复现要求。

运行方式（从 brain-coreset-vla/ 目录）::

    python scripts/02_run_baseline.py                           # 使用 baseline.yaml
    python scripts/02_run_baseline.py --config configs/baseline.yaml

产物
-----
``results/baseline/metrics.json``：含 mean_mse、std_mse、per_seed 明细。
"""

import argparse
import time

from bcvla.config import load_config
from bcvla.experiments.runner import ExperimentRunner
from bcvla.selection.random_selector import RandomSelector
from bcvla.utils.logging import get_logger
from bcvla.utils.seed import set_seed

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="随机 10% baseline（AC2）")
    parser.add_argument(
        "--config", type=str, default="configs/baseline.yaml",
        help="覆写配置 YAML 路径；默认 configs/baseline.yaml"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)

    logger.info(
        "AC2 随机 baseline 开始  seeds=%s  budget_ratio=%.2f  "
        "max_epochs=%d  patience=%d",
        cfg.experiment.seeds,
        cfg.selection.budget_ratio,
        cfg.train.max_epochs,
        cfg.train.patience,
    )

    t0       = time.perf_counter()
    selector = RandomSelector()
    runner   = ExperimentRunner()
    result   = runner.run(
        selector,
        cfg,
        seeds=cfg.experiment.seeds,
        exp_name="baseline",
    )
    elapsed  = time.perf_counter() - t0

    # ── 控制台汇总输出 ────────────────────────────────────────────────────────
    print()
    print("=" * 65)
    print("AC2  随机 10% Baseline 结果")
    print("=" * 65)
    print(f"  策略       : {result.selector_class}")
    print(f"  budget     : {result.budget} 帧"
          f"  ({cfg.selection.budget_ratio*100:.0f}% of 全量 {round(result.budget / cfg.selection.budget_ratio)})")
    print(f"  种子列表   : {result.seeds}")
    print()
    print(f"  mse_norm   : {result.mean_mse:.6f} ± {result.std_mse:.6f}")
    print()
    print("  逐种子明细：")
    for sr in result.per_seed:
        print(f"    seed={sr.seed}  mse={sr.mse_norm:.6f}  "
              f"best_epoch={sr.best_epoch:3d}  early_stop={sr.stopped_early}")
    print()
    print(f"  总耗时     : {elapsed:.1f} s  ({elapsed/len(result.seeds):.1f} s/seed)")
    print("  落盘路径   : results/baseline/metrics.json")
    print("=" * 65)


if __name__ == "__main__":
    main()
