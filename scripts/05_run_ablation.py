#!/usr/bin/env python
"""脚本05：单信号消融实验（P6T2 / AC4 支撑）。

对 ``configs/ablation/`` 下的每个 YAML 配置运行 BrainCoresetSelector，
定量评估各信号的边际贡献，定位 R1 风险（当前等权重下 coreset 不优于 baseline）
的根因信号。

消融变体设计
------------
| 变体             | 开启信号                      | 诊断目标                        |
|------------------|-------------------------------|-------------------------------|
| only_surprise    | surprise                      | 单独时序冗余信号的贡献           |
| only_keyframe    | keyframe                      | 单独关键帧信号的贡献             |
| only_cluster     | cluster_density (负向)        | 纯分布覆盖策略的效果             |
| only_noise       | noise (负向)                  | 纯质量过滤策略的效果             |
| no_cluster       | surprise + keyframe + noise   | 去掉 cluster 负向惩罚后的效果   |
| no_noise         | surprise + keyframe + cluster | 去掉 noise 负向惩罚后的效果     |

以上变体与 baseline（random）和 full_coreset（全部4信号）共同构成对比矩阵。

公平性保证（FR12/C4）
---------------------
所有变体复用同一 ExperimentRunner，测试集划分、MLP 结构、超参完全相同；
唯一变量是 BrainCoresetSelector 内部的信号开关组合。

运行方式（从 brain-coreset-vla/ 目录）::

    python scripts/05_run_ablation.py
    python scripts/05_run_ablation.py --ablation-dir configs/ablation  \\
                                       --seeds 0 1 2 3 4

产物
-----
``results/ablation_{name}/metrics.json``  ：每个变体的逐种子 MSE（落盘路径含名称）。
``results/ablation.csv``                  ：全变体对比汇总表，含 baseline/coreset 对照。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

# Windows GBK 终端强制 UTF-8 输出
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from bcvla.config import load_config
from bcvla.experiments.runner import ExperimentRunner
from bcvla.selection.brain_coreset import BrainCoresetSelector
from bcvla.utils.logging import get_logger
from bcvla.utils.seed import set_seed

logger = get_logger(__name__)


# ══════════════════════════════════════════════════════════════════════════════


def run_ablation_variant(
    yaml_path:  Path,
    exp_name:   str,
    seeds:      list[int],
) -> dict:
    """加载单个消融配置，运行 BrainCoresetSelector，返回 ResultTable.to_dict()。

    Args:
        yaml_path: 消融配置 YAML 路径（覆写 default.yaml）。
        exp_name:  实验名，同时用作落盘目录名（``results/{exp_name}/metrics.json``）。
        seeds:     随机种子列表。

    Returns:
        dict，与 ExperimentRunner 落盘的 metrics.json 结构一致。
    """
    cfg = load_config(yaml_path)
    set_seed(cfg.seed)

    brain = cfg.selection.brain
    active = [
        name for name, flag in [
            ("surprise",  brain.use_surprise),
            ("keyframe",  brain.use_keyframe),
            ("cluster",   brain.use_cluster),
            ("noise",     brain.use_noise),
        ] if flag
    ]
    logger.info(
        "消融变体 %s：active_signals=%s  seeds=%s",
        exp_name, active, seeds,
    )

    selector = BrainCoresetSelector(cfg)
    runner   = ExperimentRunner()
    result   = runner.run(selector, cfg, seeds=seeds, exp_name=exp_name)
    return result.to_dict()


def load_reference(path: str | Path) -> dict | None:
    """加载已有 metrics.json；文件不存在时返回 None（不报错）。"""
    p = Path(path)
    if not p.exists():
        logger.warning("参考结果不存在，跳过：%s", p)
        return None
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _active_signals(metrics: dict) -> str:
    """从 metrics 的 exp_name/selector_class 推导信号摘要字符串。

    对于消融实验，exp_name 形如 ``ablation_only_surprise``，
    从文件名推导比解析 metrics 更稳定。
    """
    name = metrics.get("exp_name", "")
    # baseline / coreset 特殊处理
    sc = metrics.get("selector_class", "")
    if sc == "RandomSelector":
        return "— (random)"
    # 去掉前缀 ablation_ 后保留核心名称
    if name.startswith("ablation_"):
        return name[len("ablation_"):]
    return name  # full coreset 或未知


def build_ablation_csv(
    all_results:    list[dict],   # 包含 baseline / coreset / ablation_* 的所有结果
    baseline_mse:   float | None,
    out_path:       Path,
    common_seeds:   list[int],
) -> None:
    """将所有消融结果写入 CSV，列含逐种子 MSE 与相对 baseline 的 Δ%。

    Args:
        all_results:  各变体的 metrics dict 列表（顺序：baseline → coreset → ablation…）。
        baseline_mse: baseline 均值 MSE，用于计算 Δ%；None 时 Δ% 列为 N/A。
        out_path:     输出 CSV 路径。
        common_seeds: 所有变体共有的种子列表（决定逐种子列数）。
    """
    fieldnames = (
        ["exp_name", "selector_class", "active_signals", "budget",
         "mean_mse", "std_mse"]
        + [f"seed_{s}" for s in common_seeds]
        + ["improvement_pct"]
    )

    rows = []
    for m in all_results:
        seed_mse = {r["seed"]: r["mse_norm"] for r in m.get("per_seed", [])}
        if baseline_mse is not None and m.get("selector_class") != "RandomSelector":
            delta_pct = (m["mean_mse"] - baseline_mse) / baseline_mse * 100.0
            imp_str   = f"{delta_pct:+.2f}"
        else:
            imp_str = "+0.00" if m.get("selector_class") == "RandomSelector" else "N/A"

        row: dict = {
            "exp_name":        m.get("exp_name", ""),
            "selector_class":  m.get("selector_class", ""),
            "active_signals":  _active_signals(m),
            "budget":          m.get("budget", ""),
            "mean_mse":        f"{m['mean_mse']:.6f}",
            "std_mse":         f"{m['std_mse']:.6f}",
        }
        for s in common_seeds:
            row[f"seed_{s}"] = f"{seed_mse[s]:.6f}" if s in seed_mse else "N/A"
        row["improvement_pct"] = imp_str
        rows.append(row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    logger.info("消融汇总 CSV 落盘：%s  (%d 变体)", out_path, len(rows))


def print_ablation_table(all_results: list[dict], baseline_mse: float | None) -> None:
    """在控制台以对齐格式打印消融对比表。"""
    w = 80
    print()
    print("=" * w)
    print("  消融实验汇总  (相对 baseline 的 Δ% 越负越好)")
    print("=" * w)
    print(f"  {'变体':<28}  {'mean_mse':>10}  {'std_mse':>10}  {'Δ%':>8}")
    print(f"  {'-'*28}  {'-'*10}  {'-'*10}  {'-'*8}")

    for m in all_results:
        name   = _active_signals(m)
        mean_s = f"{m['mean_mse']:.6f}"
        std_s  = f"{m['std_mse']:.6f}"
        if baseline_mse is not None and m.get("selector_class") != "RandomSelector":
            dp = (m["mean_mse"] - baseline_mse) / baseline_mse * 100.0
            mark = " ✓" if dp < 0 else " ✗"
            imp_s = f"{dp:+.2f}%{mark}"
        else:
            imp_s = "  (ref)"
        print(f"  {name:<28}  {mean_s:>10}  {std_s:>10}  {imp_s:>10}")

    print("=" * w)
    print()

    # ── 自动诊断 R1 风险 ──────────────────────────────────────────────────
    if baseline_mse is None:
        return

    better = [
        m for m in all_results
        if m.get("selector_class") != "RandomSelector"
        and m["mean_mse"] < baseline_mse
    ]
    if better:
        best = min(better, key=lambda m: m["mean_mse"])
        print(f"  [诊断] 找到优于 baseline 的变体：{_active_signals(best)}"
              f"  MSE={best['mean_mse']:.6f}"
              f"  (Δ={(best['mean_mse']-baseline_mse)/baseline_mse*100:+.2f}%)")
    else:
        print("  [诊断] 所有消融变体均未能优于 baseline，")
        print("         建议在报告中聚焦覆盖度分析与信号设计的局限性讨论。")
    print()


# ══════════════════════════════════════════════════════════════════════════════


def main() -> None:
    parser = argparse.ArgumentParser(description="单信号消融实验（P6T2）")
    parser.add_argument(
        "--ablation-dir", type=str, default="configs/ablation",
        help="消融配置目录；默认 configs/ablation"
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=None,
        help="随机种子列表；默认从 default.yaml 读取（[0,1,2,3,4]）"
    )
    parser.add_argument(
        "--baseline", type=str, default="results/baseline/metrics.json",
        help="baseline metrics.json（作为对照基线）"
    )
    parser.add_argument(
        "--coreset", type=str, default="results/coreset/metrics.json",
        help="full coreset metrics.json（作为对照上限）"
    )
    parser.add_argument(
        "--out", type=str, default="results/ablation.csv",
        help="消融汇总 CSV 输出路径"
    )
    args = parser.parse_args()

    ablation_dir = Path(args.ablation_dir)
    # 找到所有 .yaml（排除 .gitkeep 等非 yaml 文件）
    yaml_files = sorted(ablation_dir.glob("*.yaml"))
    if not yaml_files:
        raise FileNotFoundError(
            f"在 {ablation_dir} 下找不到任何 .yaml 文件，"
            "请先创建消融配置（configs/ablation/only_*.yaml 等）。"
        )

    # 从 default.yaml 获取默认种子列表
    if args.seeds is None:
        from bcvla.config import load_config as _lc
        _default_seeds = _lc().experiment.seeds
    else:
        _default_seeds = args.seeds
    seeds = list(_default_seeds)

    logger.info(
        "P6T2 消融实验开始  变体数=%d  seeds=%s",
        len(yaml_files), seeds,
    )

    t_total = time.perf_counter()
    ablation_results: list[dict] = []

    for yaml_path in yaml_files:
        exp_name = f"ablation_{yaml_path.stem}"   # e.g. ablation_only_surprise
        t0 = time.perf_counter()
        result = run_ablation_variant(yaml_path, exp_name, seeds)
        elapsed = time.perf_counter() - t0
        ablation_results.append(result)
        logger.info(
            "变体 %s 完成：mean_mse=%.6f ± %.6f  耗时 %.1f s",
            yaml_path.stem, result["mean_mse"], result["std_mse"], elapsed,
        )

    total_elapsed = time.perf_counter() - t_total

    # ── 加载参考结果（已有 baseline / coreset） ───────────────────────────
    baseline_metrics = load_reference(args.baseline)
    coreset_metrics  = load_reference(args.coreset)

    baseline_mse = baseline_metrics["mean_mse"] if baseline_metrics else None

    # ── 组合成完整对比列表（顺序：baseline → coreset → 消融变体） ─────────
    all_results: list[dict] = []
    if baseline_metrics:
        all_results.append(baseline_metrics)
    if coreset_metrics:
        all_results.append(coreset_metrics)
    all_results.extend(ablation_results)

    # 取所有变体共有种子
    common_seeds: list[int] = seeds  # 所有变体用同一 seeds 列表

    # ── 打印对比表 ────────────────────────────────────────────────────────
    print_ablation_table(all_results, baseline_mse)

    # ── 落盘汇总 CSV ──────────────────────────────────────────────────────
    build_ablation_csv(all_results, baseline_mse, Path(args.out), common_seeds)

    print(f"  总耗时     : {total_elapsed:.1f} s")
    print(f"  落盘路径   : {args.out}")
    print()


if __name__ == "__main__":
    main()
