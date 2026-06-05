#!/usr/bin/env python
"""脚本03：脑启发 Coreset 10%，多种子 MSE±std（AC3）。

从训练池中用四信号加权打分 + k-means 分层采样选出 budget 帧核心集，
训练 MLP 并在冻结测试集上评测。重复 ≥5 个随机种子，报告均值±标准差，
满足 FR7/FR13 可复现要求与 FR12/C4 公平对比要求。

公平对比保证（C4）
------------------
本脚本复用与 ``02_run_baseline.py`` **完全相同**的 ExperimentRunner：
    - 相同的测试集划分（同 seed → split_by_episode 结果一致）
    - 相同的 MLP 结构与超参（来自同一 configs/default.yaml）
    - 相同的归一化统计量（仅用训练池，FR4）
    - 相同的冻结特征缓存（DR4）
唯一变量：选择器由 RandomSelector 换为 BrainCoresetSelector。

运行方式（从 brain-coreset-vla/ 目录）::

    python scripts/03_run_coreset.py                           # 使用 coreset.yaml
    python scripts/03_run_coreset.py --config configs/coreset.yaml

产物
-----
``results/coreset/metrics.json``：含 mean_mse、std_mse、per_seed 明细。
``results/coreset/selected_seed{N}.npz``：每个种子的选中索引与各信号分数。
"""

import argparse
import time

from bcvla.config import load_config
from bcvla.experiments.runner import ExperimentRunner
from bcvla.selection.brain_coreset import BrainCoresetSelector
from bcvla.utils.logging import get_logger
from bcvla.utils.seed import set_seed

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="脑启发 Coreset 10%（AC3）")
    parser.add_argument(
        "--config", type=str, default="configs/coreset.yaml",
        help="覆写配置 YAML 路径；默认 configs/coreset.yaml"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)

    # ── 打印关键配置（便于调试与复现审计）────────────────────────────────
    brain = cfg.selection.brain
    logger.info(
        "AC3 脑启发 coreset 开始  seeds=%s  budget_ratio=%.2f\n"
        "  信号开关：surprise=%s  keyframe=%s  cluster=%s  noise=%s\n"
        "  权重   ：w1=%.2f  w2=%.2f  w3=%.2f  w4=%.2f\n"
        "  k-means：k=%d  coverage_strata=%d\n"
        "  训练   ：max_epochs=%d  patience=%d",
        cfg.experiment.seeds,
        cfg.selection.budget_ratio,
        brain.use_surprise, brain.use_keyframe, brain.use_cluster, brain.use_noise,
        brain.weights["w1"], brain.weights["w2"],
        brain.weights["w3"], brain.weights["w4"],
        brain.kmeans_k, brain.coverage_strata,
        cfg.train.max_epochs, cfg.train.patience,
    )

    t0       = time.perf_counter()
    # BrainCoresetSelector 需要 cfg 以读取 selection.brain 配置
    selector = BrainCoresetSelector(cfg)
    runner   = ExperimentRunner()
    result   = runner.run(
        selector,
        cfg,
        seeds=cfg.experiment.seeds,
        exp_name="coreset",    # 落盘路径：results/coreset/metrics.json
    )
    elapsed  = time.perf_counter() - t0

    # ── 控制台汇总输出 ────────────────────────────────────────────────────
    total_frames_approx = round(result.budget / cfg.selection.budget_ratio)
    print()
    print("=" * 65)
    print("AC3  脑启发 Coreset 10% 结果")
    print("=" * 65)
    print(f"  策略       : {result.selector_class}")
    print(f"  budget     : {result.budget} 帧"
          f"  ({cfg.selection.budget_ratio*100:.0f}% of 全量 {total_frames_approx})")
    print(f"  种子列表   : {result.seeds}")
    print(f"  信号开关   : surprise={brain.use_surprise}  keyframe={brain.use_keyframe}"
          f"  cluster={brain.use_cluster}  noise={brain.use_noise}")
    print(f"  权重       : w1={brain.weights['w1']}  w2={brain.weights['w2']}"
          f"  w3={brain.weights['w3']}  w4={brain.weights['w4']}")
    print()
    print(f"  mse_norm   : {result.mean_mse:.6f} ± {result.std_mse:.6f}")
    print()
    print("  逐种子明细：")
    for sr in result.per_seed:
        print(f"    seed={sr.seed}  mse={sr.mse_norm:.6f}  "
              f"n_selected={sr.n_selected}  "
              f"best_epoch={sr.best_epoch:3d}  early_stop={sr.stopped_early}")
    print()
    print(f"  总耗时     : {elapsed:.1f} s  ({elapsed/len(result.seeds):.1f} s/seed)")
    print("  落盘路径   : results/coreset/metrics.json")
    print("=" * 65)


if __name__ == "__main__":
    main()
