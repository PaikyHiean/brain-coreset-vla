#!/usr/bin/env python
"""脚本04：汇总对比 baseline 与 coreset 实验结果（P6T1 / AC4 前置）。

读取 ``results/*/metrics.json``，生成 ``results/comparison.csv`` 统一对比表，
并在控制台以学术规范格式输出 MSE 均值±标准差、逐种子明细与相对提升百分比。

对比口径说明
------------
- 主指标：``mse_norm``（归一化空间 MSE），与 ACT 成功率无直接对应关系。
- Δ%（relative change）定义：``(coreset_mean - baseline_mean) / baseline_mean × 100``。
  负值表示 coreset 优于 baseline；正值表示 coreset 不优于 baseline（R1 风险情况）。
- 逐种子 Δ：``coreset[s] - baseline[s]``（按相同 seed 配对，公平对比 C4）。

运行方式（从 brain-coreset-vla/ 目录）::

    python scripts/04_analyze_results.py
    python scripts/04_analyze_results.py --baseline results/baseline/metrics.json \\
                                          --coreset  results/coreset/metrics.json  \\
                                          --out      results/comparison.csv

产物
-----
``results/comparison.csv``：两行数据（random / brain_coreset）+ 表头；
                            列：strategy, selector_class, budget,
                                mean_mse, std_mse, seed_0 … seed_N,
                                improvement_pct（相对 baseline 的百分比变化）。
``results/comparison_per_joint.csv``：逐关节反归一化 MSE 对比（辅助分析）。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

# Windows GBK 终端无法输出部分 Unicode 字符；强制 UTF-8 输出流
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from bcvla.utils.logging import get_logger

logger = get_logger(__name__)

# 右臂 7-DoF 关节名（来自 CLAUDE.md 数据集关键事实）
_JOINT_NAMES = [
    "right_waist",
    "right_shoulder",
    "right_elbow",
    "right_forearm_roll",
    "right_wrist_angle",
    "right_wrist_rotate",
    "right_gripper",
]


# ══════════════════════════════════════════════════════════════════════════════


def load_metrics(path: str | Path) -> dict:
    """读取单个实验的 metrics.json，做基本校验。

    Args:
        path: ``metrics.json`` 路径。

    Returns:
        dict，与 ExperimentRunner 落盘格式一致。

    Raises:
        FileNotFoundError: 文件不存在时给出友好提示。
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"找不到结果文件：{path}\n"
            "请先运行对应入口脚本生成结果（baseline → 02_run_baseline.py；"
            "coreset → 03_run_coreset.py）。"
        )
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    logger.info("已加载：%s  exp=%s  mean_mse=%.6f ± %.6f",
                path, data["exp_name"], data["mean_mse"], data["std_mse"])
    return data


def _per_seed_mse(metrics: dict) -> dict[int, float]:
    """抽取逐种子 mse_norm 字典 {seed: mse}。"""
    return {r["seed"]: r["mse_norm"] for r in metrics["per_seed"]}


def _per_seed_joint(metrics: dict) -> dict[int, list[float]]:
    """抽取逐种子 mse_per_joint_raw 字典 {seed: [7 values]}。"""
    return {r["seed"]: r["mse_per_joint_raw"] for r in metrics["per_seed"]}


def build_comparison_rows(
    baseline: dict,
    coreset:  dict,
) -> list[dict]:
    """构造 comparison.csv 的行列表（含 diff 行）。

    行顺序：baseline → coreset → diff。

    Args:
        baseline: baseline metrics.json 内容。
        coreset:  coreset  metrics.json 内容。

    Returns:
        list of dict，每个 dict 对应 CSV 一行。
    """
    seeds_b = sorted(_per_seed_mse(baseline).keys())
    seeds_c = sorted(_per_seed_mse(coreset).keys())

    # 取两者共有种子（公平对比前提）
    common_seeds = sorted(set(seeds_b) & set(seeds_c))
    if set(seeds_b) != set(seeds_c):
        logger.warning(
            "baseline seeds=%s 与 coreset seeds=%s 不完全相同，"
            "仅对共有 seeds=%s 做逐种子对比",
            seeds_b, seeds_c, common_seeds,
        )

    mse_b = _per_seed_mse(baseline)
    mse_c = _per_seed_mse(coreset)

    # ── 改进百分比（负 = coreset 更优，正 = coreset 更差）────────────────────
    delta_pct = (coreset["mean_mse"] - baseline["mean_mse"]) / baseline["mean_mse"] * 100.0

    def make_row(m: dict, strategy: str, improvement_pct: float | str) -> dict:
        row: dict = {
            "strategy":         strategy,
            "selector_class":   m["selector_class"],
            "budget":           m["budget"],
            "mean_mse":         f"{m['mean_mse']:.6f}",
            "std_mse":          f"{m['std_mse']:.6f}",
        }
        seed_mse = _per_seed_mse(m)
        for s in common_seeds:
            row[f"seed_{s}"] = f"{seed_mse[s]:.6f}" if s in seed_mse else "N/A"
        row["improvement_pct"] = (
            f"{improvement_pct:+.2f}" if isinstance(improvement_pct, float)
            else improvement_pct
        )
        return row

    rows = [
        make_row(baseline, "baseline",      0.0),
        make_row(coreset,  "brain_coreset", delta_pct),
    ]

    # ── diff 行（coreset - baseline，逐种子）───────────────────────────────
    diff_row: dict = {
        "strategy":         "diff (coreset-baseline)",
        "selector_class":   "—",
        "budget":           "—",
        "mean_mse":         f"{coreset['mean_mse'] - baseline['mean_mse']:+.6f}",
        "std_mse":          "—",
    }
    for s in common_seeds:
        d = mse_c.get(s, float("nan")) - mse_b.get(s, float("nan"))
        diff_row[f"seed_{s}"] = f"{d:+.6f}"
    diff_row["improvement_pct"] = f"{delta_pct:+.2f}"
    rows.append(diff_row)

    return rows, common_seeds


def build_per_joint_rows(
    baseline: dict,
    coreset:  dict,
    common_seeds: list[int],
) -> list[dict]:
    """构造逐关节反归一化 MSE 对比表（辅助分析用）。

    每行代表一个关节，列为 baseline_mean / coreset_mean / delta。
    """
    import numpy as np

    joint_b_all = _per_seed_joint(baseline)
    joint_c_all = _per_seed_joint(coreset)

    # 按共有种子平均逐关节 MSE
    b_arr = np.array([joint_b_all[s] for s in common_seeds if s in joint_b_all])
    c_arr = np.array([joint_c_all[s] for s in common_seeds if s in joint_c_all])

    b_mean = b_arr.mean(axis=0)  # [7]
    c_mean = c_arr.mean(axis=0)  # [7]

    rows = []
    for j, name in enumerate(_JOINT_NAMES):
        delta = c_mean[j] - b_mean[j]
        rows.append({
            "joint":           name,
            "baseline_mean_raw": f"{b_mean[j]:.6f}",
            "coreset_mean_raw":  f"{c_mean[j]:.6f}",
            "delta_raw":         f"{delta:+.6f}",
            "delta_pct":         f"{delta / b_mean[j] * 100.0:+.2f}" if b_mean[j] > 1e-9 else "N/A",
        })
    return rows


def save_csv(rows: list[dict], fieldnames: list[str], out_path: Path) -> None:
    """将 rows 写入 CSV，字段顺序由 fieldnames 决定。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    logger.info("CSV 已落盘：%s  (%d 行)", out_path, len(rows))


def print_comparison_table(
    baseline: dict,
    coreset:  dict,
    common_seeds: list[int],
) -> None:
    """在控制台以对齐表格格式打印对比结果。"""
    mse_b  = _per_seed_mse(baseline)
    mse_c  = _per_seed_mse(coreset)
    delta_abs = coreset["mean_mse"] - baseline["mean_mse"]
    delta_pct = delta_abs / baseline["mean_mse"] * 100.0

    # ── 判断是否触发 R1 风险 ───────────────────────────────────────────────
    r1_triggered = delta_pct > 0

    w = 65
    print()
    print("=" * w)
    print("  baseline vs brain_coreset  对比分析")
    print("=" * w)
    print(f"  {'策略':<22}  {'mean_mse':>10}  {'std_mse':>10}  {'n_seeds':>7}")
    print(f"  {'-'*22}  {'-'*10}  {'-'*10}  {'-'*7}")
    print(f"  {'baseline (random 10%)':<22}  {baseline['mean_mse']:>10.6f}  "
          f"{baseline['std_mse']:>10.6f}  {len(mse_b):>7d}")
    print(f"  {'coreset (brain 10%)':<22}  {coreset['mean_mse']:>10.6f}  "
          f"{coreset['std_mse']:>10.6f}  {len(mse_c):>7d}")
    print()
    print(f"  delta_mse (coreset-baseline): {delta_abs:+.6f}")
    print(f"  相对变化 (Δ%)              : {delta_pct:+.2f}%"
          + ("  ← coreset 更优 ✓" if delta_pct < 0 else "  ← baseline 更优（R1 风险）"))
    print()

    # ── 逐种子明细（配对对比）──────────────────────────────────────────────
    print(f"  {'seed':>5}  {'baseline':>10}  {'coreset':>10}  {'Δ':>9}")
    print(f"  {'-----':>5}  {'--------':>10}  {'-------':>10}  {'---':>9}")
    for s in common_seeds:
        b = mse_b.get(s, float("nan"))
        c = mse_c.get(s, float("nan"))
        d = c - b
        print(f"  {s:>5}  {b:>10.6f}  {c:>10.6f}  {d:>+9.6f}")
    print()

    if r1_triggered:
        print("  ⚠  R1 风险提示：")
        print("     当前权重 (w1=w2=w3=w4=1.0) 下 coreset 未能优于随机 baseline。")
        print("     可能原因：cluster_density / noise 负向惩罚过强，")
        print("     导致高信息量帧被丢弃。建议通过 P6T2 消融实验定位贡献信号，")
        print("     并在研究报告中诚实声明（CLAUDE.md R1 风险说明）。")
    else:
        print("  ✓  coreset 优于 baseline，实验假设成立。")

    print("=" * w)
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="汇总 baseline/coreset 对比（P6T1）")
    parser.add_argument(
        "--baseline", type=str, default="results/baseline/metrics.json",
        help="baseline metrics.json 路径"
    )
    parser.add_argument(
        "--coreset", type=str, default="results/coreset/metrics.json",
        help="coreset metrics.json 路径"
    )
    parser.add_argument(
        "--out", type=str, default="results/comparison.csv",
        help="主对比 CSV 输出路径"
    )
    parser.add_argument(
        "--out_joint", type=str, default="results/comparison_per_joint.csv",
        help="逐关节对比 CSV 输出路径"
    )
    args = parser.parse_args()

    # ── 加载两个结果 ──────────────────────────────────────────────────────
    baseline = load_metrics(args.baseline)
    coreset  = load_metrics(args.coreset)

    # ── 构造对比行 + 打印 ─────────────────────────────────────────────────
    rows, common_seeds = build_comparison_rows(baseline, coreset)
    print_comparison_table(baseline, coreset, common_seeds)

    # ── 保存主 comparison.csv ──────────────────────────────────────────────
    # 列顺序：固定字段 + 逐种子 + improvement_pct
    fieldnames = (
        ["strategy", "selector_class", "budget", "mean_mse", "std_mse"]
        + [f"seed_{s}" for s in common_seeds]
        + ["improvement_pct"]
    )
    save_csv(rows, fieldnames, Path(args.out))

    # ── 保存逐关节 CSV（辅助分析）────────────────────────────────────────
    joint_rows = build_per_joint_rows(baseline, coreset, common_seeds)
    save_csv(
        joint_rows,
        ["joint", "baseline_mean_raw", "coreset_mean_raw", "delta_raw", "delta_pct"],
        Path(args.out_joint),
    )

    print(f"  落盘：{args.out}")
    print(f"  落盘：{args.out_joint}")
    print()

    # ── P6T3：生成可视化图表 ──────────────────────────────────────────────
    try:
        from bcvla.utils import viz as _viz
        _figures_dir = Path("results/figures")
        _docs_figures_dir = Path("docs/figures")
        _figures_dir.mkdir(parents=True, exist_ok=True)
        _docs_figures_dir.mkdir(parents=True, exist_ok=True)

        _ablation_csv  = Path("results/ablation.csv")
        _comparison_csv = Path("results/comparison.csv")
        _cache_path    = Path("cache/features_resnet18.npz")
        _artifact_path = Path("results/coreset/selected_seed0.npz")
        _perjoint_csv  = Path("results/comparison_per_joint.csv")

        # ── 图1：消融对比图 ─────────────────────────────────────────────────
        if _ablation_csv.exists():
            _viz.plot_mse_comparison(_ablation_csv, _figures_dir / "fig1_mse_comparison.png")
            print(f"  图1 已生成：{_figures_dir / 'fig1_mse_comparison.png'}")

        # ── 图2：t-SNE 特征空间散点图（仅在 cache 和 artifact 存在时运行） ────
        if _cache_path.exists() and _artifact_path.exists():
            _viz.plot_tsne_selection(_cache_path, _artifact_path, _figures_dir / "fig2_tsne_selection.png")
            print(f"  图2 已生成：{_figures_dir / 'fig2_tsne_selection.png'}")

        # ── 图3：信号时序曲线（Fix-1+Fix-2 已修复 axvline 污染和全零信号问题） ─
        if _cache_path.exists() and _artifact_path.exists():
            _viz.plot_signal_curves(_cache_path, _artifact_path, _figures_dir / "fig3_signal_curves.png", episode_id=0)
            print(f"  图3 已生成：{_figures_dir / 'fig3_signal_curves.png'}")

        # ── 图4：逐关节 MSE ─────────────────────────────────────────────────
        if _perjoint_csv.exists():
            _fig4_path = _figures_dir / "fig4_per_joint_mse.png"
            _viz.plot_per_joint_mse(_perjoint_csv, _fig4_path)
            import shutil
            shutil.copy2(_fig4_path, _docs_figures_dir / "fig4_per_joint_mse.png")
            print(f"  图4 已生成：{_fig4_path}  （含 docs 副本）")

        # ── 图5（P0-Fix-2）：V4 Coreset vs Baseline 主对比图 ─────────────────
        # 左子图：并排柱状图（均值±std，标注 Δ）；右子图：5 种子逐种子折线图
        if _comparison_csv.exists():
            _fig5_path = _figures_dir / "fig5_v4_comparison.png"
            _viz.plot_v4_comparison(_comparison_csv, _fig5_path)
            # 同步保存到 docs/figures/（报告引用路径）
            import shutil
            shutil.copy2(_fig5_path, _docs_figures_dir / "fig5_v4_comparison.png")
            print(f"  图5 已生成：{_fig5_path}  （含 docs 副本）")

        # ── 图6（P1-Fix-8）：PCA 碎石图（训练池特征累积解释方差）─────────────
        # 该图较快（无需 t-SNE），直接从 cache 计算
        if _cache_path.exists():
            _fig6_path = _figures_dir / "fig6_pca_scree.png"
            _viz.plot_pca_scree(_cache_path, pool_idx=None, out_path=_fig6_path, n_components=50)
            shutil.copy2(_fig6_path, _docs_figures_dir / "fig6_pca_scree.png")
            print(f"  图6 已生成：{_fig6_path}  （含 docs 副本）")

        # ── 图7（P2-Fix-12）：V1→V4 算法版本演进折线图 ──────────────────────
        _fig7_path = _figures_dir / "fig7_version_evolution.png"
        _viz.plot_version_evolution(_fig7_path)
        shutil.copy2(_fig7_path, _docs_figures_dir / "fig7_version_evolution.png")
        print(f"  图7 已生成：{_fig7_path}  （含 docs 副本）")

        print()
        print(f"  可视化图表目录：{_figures_dir}/")
        print(f"  docs 副本目录：{_docs_figures_dir}/")
    except Exception as _e:
        logger.warning("可视化生成失败（不影响 CSV 结果）：%s", _e)
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
