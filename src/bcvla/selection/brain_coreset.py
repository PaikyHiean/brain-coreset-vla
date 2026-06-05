"""bcvla.selection.brain_coreset: 脑启发核心集选择器。

实现 :class:`BrainCoresetSelector`，将四个独立的脑启发信号合并为综合打分，
再通过 ``stratified_sample_by_cluster`` 分层采样恰好 ``budget`` 帧。

四信号语义与打分公式
---------------------
::

    score = w1·surprise + w2·keyframe − w3·cluster_density − w4·noise

各信号在其函数内部均已 min-max 归一化到 [0, 1]，可直接加权合成。
综合打分后再做一次 min-max 归一化，保证最终分数在 [0, 1] 范围内。

流水线（single seed）
---------------------
::

    pool_features[P, 512]
        │
        ├─ fit_kmeans(k) ──────────────────────────────────── labels[P]
        │                                                         │
        ├─ surprise_score(bundle, pool_idx) ──────────────── s1[P]   │
        ├─ keyframe_score(bundle, pool_idx) ──────────────── s2[P]   │
        ├─ cluster_density(bundle, pool_idx, k) ──────────── s3[P]   │（内部再做一次 k-means，
        └─ noise_score(bundle, pool_idx) ─────────────────── s4[P]   │ 同 seed，结果一致）
                                                                      │
        composite = w1·s1 + w2·s2 − w3·s3 − w4·s4 → norm → [P]     │
                                                                      │
        stratified_sample_by_cluster(composite, labels, k, budget) ──┘
                                                                      │
        selected_local[budget] → pool_idx[selected_local] ──► selected[budget] (全局索引)

性能说明
---------
当 ``use_cluster=True`` 时，k-means 被执行两次（本模块一次 + ``cluster_density``
函数内部一次），但两次使用相同 ``seed``，结果完全一致。
在 pool ≈ 16000 帧、k=50 的规模下，每次 MiniBatchKMeans 约 1-2 秒，
两次合计约 2-4 秒额外开销，对于每个 seed 一次的离线选择来说可接受。
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from bcvla.config import Config
from bcvla.data.cache import FeatureBundle
from bcvla.selection.base import Selector
from bcvla.selection.clustering import fit_kmeans, get_cluster_assignments
from bcvla.selection.sampling import stratified_sample_by_cluster
from bcvla.selection.kcenter import kcenter_greedy
from bcvla.selection.signals import (
    cluster_density,
    keyframe_score,
    noise_score,
    surprise_score,
)
from bcvla.utils.logging import get_logger

logger = get_logger(__name__)


# ── 内部辅助（与 signals._minmax_norm 逻辑相同，独立定义避免私有导入）──────────

def _minmax_norm(x: np.ndarray) -> np.ndarray:
    """将数组归一化到 [0, 1]；若为常量序列返回全零数组。"""
    xmin, xmax = float(x.min()), float(x.max())
    if xmax - xmin < 1e-12:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - xmin) / (xmax - xmin)).astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════


class BrainCoresetSelector(Selector):
    """脑启发核心集选择器（BrainCoresetSelector）。

    通过四个独立信号的加权综合打分 + k-means 分层采样，从训练池中
    选出最具信息量、覆盖度最佳的 ``budget`` 帧核心集。

    与 :class:`~bcvla.selection.random_selector.RandomSelector` 共享
    :class:`~bcvla.selection.base.Selector` 接口，由
    :class:`~bcvla.experiments.runner.ExperimentRunner` 统一调用，
    保证公平对比（FR12/C4）。

    Args:
        cfg: 完整配置对象；仅使用 ``cfg.selection.brain`` 和
             ``cfg.experiment.out_dir`` 字段。

    Attributes:
        brain:   :class:`~bcvla.config.BrainConfig` 信号开关与权重配置。
        out_dir: 选中索引与分数的落盘目录（``{cfg.experiment.out_dir}/coreset``）。
    """

    def __init__(self, cfg: Config) -> None:
        self.brain   = cfg.selection.brain
        self.out_dir = Path(cfg.experiment.out_dir) / "coreset"

    # ── 主接口 ────────────────────────────────────────────────────────────────

    def select(
        self,
        bundle:   FeatureBundle,
        pool_idx: np.ndarray,
        budget:   int,
        seed:     int,
    ) -> np.ndarray:
        """四信号加权打分 + k-means 分层采样，选出 budget 帧核心集。

        流程：
        1. k-means 聚类（用于分层采样的簇标签）
        2. 按开关计算各信号分数（各自已归一化到 [0, 1]）
        3. 加权合成综合分数 → min-max 归一化
        4. stratified_sample_by_cluster（大簇少取、小簇保底 + 高分优先）
        5. 落盘选中索引与各信号分数（供可视化）
        6. 契约校验（len==budget，⊆pool_idx）

        Args:
            bundle:   全量特征缓存，包含 ``features[N,512]``、``actions[N,14]``、
                      ``episode_index[N]``（后两者供差分信号使用）。
            pool_idx: 训练池帧的全局位置索引，``[P]`` int64；
                      不包含测试集（DR2）。
            budget:   目标选帧数，输出长度严格 == budget（DR3）。
            seed:     随机种子，影响 k-means 初始化与采样；
                      同 seed 保证可复现（FR7/FR13）。

        Returns:
            ``[budget]`` int64，被选中帧的全局位置索引，值域 ⊆ ``pool_idx``。
        """
        t0    = time.perf_counter()
        brain = self.brain
        P     = len(pool_idx)

        # ── k-center 分支（海马体模式分离机制） ──────────────────────────────
        # 当 use_kcenter=True 时，跳过四信号打分，改用贪心最远点采样（FPS），
        # 保证特征空间最大覆盖度，避免高剪枝率下的覆盖崩塌。
        if brain.use_kcenter:
            logger.info(
                "BrainCoresetSelector (seed=%d)：k-center 模式  "
                "pool=%d  budget=%d  pca_dim=%d  kcenter_ratio=%.2f",
                seed, P, budget, brain.kcenter_pca_dim, brain.kcenter_ratio,
            )
            return self._select_kcenter(bundle, pool_idx, budget, seed)

        logger.info(
            "BrainCoresetSelector (seed=%d)：pool=%d  budget=%d  "
            "signals=[surprise=%s, keyframe=%s, cluster=%s, noise=%s]",
            seed, P, budget,
            brain.use_surprise, brain.use_keyframe, brain.use_cluster, brain.use_noise,
        )

        # ── 步骤1：k-means 聚类 ──────────────────────────────────────────────
        # 聚类标签用于 stratified_sample_by_cluster 的"大簇少取"分层。
        # 若 use_cluster=True，cluster_density 内部会再做一次相同参数的 k-means，
        # 两次结果完全一致（同 seed）。
        pool_feats = bundle.features[pool_idx].astype(np.float32)  # [P, 512]
        kmeans     = fit_kmeans(pool_feats, k=brain.kmeans_k, seed=seed)
        labels, _  = get_cluster_assignments(kmeans, pool_feats)   # [P] int64

        # ── 步骤2：计算各信号分数（各函数输出均已归一化到 [0,1]） ───────────
        # 信号1：surprise（时序冗余，高分=信息量高，正向保留）
        if brain.use_surprise:
            s_surprise = surprise_score(bundle, pool_idx)       # [P] float32
        else:
            s_surprise = np.zeros(P, dtype=np.float32)
            logger.info("  surprise 信号已关闭（消融）")

        # 信号2：keyframe（关键帧，高分=操作关键时刻，正向保留）
        if brain.use_keyframe:
            s_keyframe = keyframe_score(bundle, pool_idx)       # [P] float32
        else:
            s_keyframe = np.zeros(P, dtype=np.float32)
            logger.info("  keyframe 信号已关闭（消融）")

        # 信号3：cluster_density（分布冗余，高分=重复冗余，负向惩罚 -w3）
        # 注：内部独立 fit_kmeans，与步骤1使用相同 seed，结果一致
        if brain.use_cluster:
            s_cluster = cluster_density(
                bundle, pool_idx, k=brain.kmeans_k, seed=seed
            )                                                   # [P] float32
        else:
            s_cluster = np.zeros(P, dtype=np.float32)
            logger.info("  cluster_density 信号已关闭（消融）")

        # 信号4：noise（次优噪声，高分=犹豫/抖动，负向惩罚 -w4）
        if brain.use_noise:
            s_noise = noise_score(bundle, pool_idx)             # [P] float32
        else:
            s_noise = np.zeros(P, dtype=np.float32)
            logger.info("  noise 信号已关闭（消融）")

        # ── 步骤3：加权合成综合打分 → min-max 归一化 ────────────────────────
        # 综合打分公式（CLAUDE.md 约定）：
        #   score = w1·surprise + w2·keyframe − w3·cluster_density − w4·noise
        # 用 float64 中间精度避免 float32 累加误差
        w = brain.weights
        composite = (
            float(w["w1"]) * s_surprise.astype(np.float64)
            + float(w["w2"]) * s_keyframe.astype(np.float64)
            - float(w["w3"]) * s_cluster.astype(np.float64)
            - float(w["w4"]) * s_noise.astype(np.float64)
        )                                                       # [P] float64
        composite_norm = _minmax_norm(composite)               # [P] float32，[0,1]

        logger.info(
            "  综合打分：min=%.4f  max=%.4f  mean=%.4f  std=%.4f",
            float(composite_norm.min()), float(composite_norm.max()),
            float(composite_norm.mean()), float(composite_norm.std()),
        )

        # ── 步骤4：k-means 分层采样 → pool 内相对位置索引 ──────────────────
        # stratified_sample_by_cluster：大簇少取（相对采样率低）、小簇保底，
        # 簇内按综合打分降序选 quota 帧。
        local_idx = stratified_sample_by_cluster(
            composite_norm,        # [P] float32，综合打分
            labels,                # [P] int64，k-means 簇标签
            brain.kmeans_k,        # 簇数 k（显式传入，避免空簇推断错误）
            budget,
            seed=seed,
        )                          # [budget] int64，pool 内相对位置（0..P-1）

        # 相对位置索引 → 全局帧位置索引（DR3：必须 ⊆ pool_idx）
        selected = pool_idx[local_idx]                         # [budget] int64

        # ── 步骤5：落盘选中索引与各信号分数（供 viz.py 可视化） ────────────
        self._save_artifacts(
            seed=seed,
            selected=selected,
            pool_idx=pool_idx,
            labels=labels,
            scores={
                "surprise":  s_surprise,
                "keyframe":  s_keyframe,
                "cluster":   s_cluster,
                "noise":     s_noise,
                "composite": composite_norm,
            },
        )

        # ── 步骤6：契约校验（失败则抛 AssertionError） ──────────────────────
        self._check_output(selected, pool_idx, budget)

        elapsed = time.perf_counter() - t0
        logger.info(
            "BrainCoresetSelector (seed=%d)：从 pool %d 帧中选 %d 帧，耗时 %.1f s",
            seed, P, budget, elapsed,
        )
        return selected

    # ── K-center 路径 ────────────────────────────────────────────────────────

    def _select_kcenter(
        self,
        bundle:   FeatureBundle,
        pool_idx: np.ndarray,
        budget:   int,
        seed:     int,
    ) -> np.ndarray:
        """K-center 贪心覆盖采样 + Keyframe 关键帧补充（海马体模式分离）。

        策略：
        - Part-1（kcenter_ratio × budget 帧）：贪心最远点采样（FPS）在 PCA
          降维后的视觉特征空间中选取覆盖度最大的帧子集。
        - Part-2（剩余预算帧）：若 use_keyframe=True，从未被 k-center 选中
          的帧中取 keyframe_score 最高的帧补充（RAS 显著性机制）；
          否则继续用 FPS 补充剩余预算。
        - 两部分合并，严格等于 budget（DR3）。

        脑机制组合：
        - 海马体 DG/CA3（pattern separation）→ k-center：最大化代表多样性
        - 脑干网状激活系统（RAS）→ keyframe：保留夹爪翻转等任务关键时刻

        Args:
            bundle:   全量特征缓存（使用 features[N,512] 和 actions[N,14]）。
            pool_idx: 训练池全局帧索引 [P]。
            budget:   目标选帧数。
            seed:     随机种子。

        Returns:
            ``[budget]`` int64，全局帧索引，值域 ⊆ pool_idx。
        """
        import time as _time
        from bcvla.selection.kcenter import kcenter_greedy_per_episode
        t0    = _time.perf_counter()
        brain = self.brain
        P     = len(pool_idx)

        # ── 分层 per-episode k-center（优先路径） ──────────────────────────
        # 若 use_kcenter_stratified=True，在每个 episode 内独立做 FPS，
        # 忽略 kcenter_ratio，全部 budget 由 per-episode 分层分配。
        if brain.use_kcenter_stratified:
            pool_feats = bundle.features[pool_idx].astype(np.float32)  # [P, 512]
            ep_idx_pool = bundle.episode_index[pool_idx]               # [P]
            local_idx = kcenter_greedy_per_episode(
                features_pool=pool_feats,
                episode_index_pool=ep_idx_pool,
                budget=budget,
                seed=seed,
                pca_dim=brain.kcenter_pca_dim,
            )
            selected = pool_idx[local_idx]
            self._save_kcenter_artifacts(seed, selected, pool_idx, local_idx)
            self._check_output(selected, pool_idx, budget)
            logger.info(
                "_select_kcenter stratified (seed=%d)：%d 帧，耗时 %.1f s",
                seed, budget, _time.perf_counter() - t0,
            )
            return selected

        # ── Part-1：k-center 贪心 FPS ──────────────────────────────────────
        kc_budget = max(1, min(int(round(brain.kcenter_ratio * budget)), budget))
        pool_feats = bundle.features[pool_idx].astype(np.float32)   # [P, 512]

        kc_local = kcenter_greedy(
            pool_feats,
            budget=kc_budget,
            seed=seed,
            pca_dim=brain.kcenter_pca_dim,
        )                                                           # [kc_budget]

        # ── Part-2：keyframe 补充剩余预算 ─────────────────────────────────
        remaining = budget - kc_budget
        kc_set = set(kc_local.tolist())

        if remaining > 0:
            if brain.use_keyframe:
                # 从未被 k-center 选中的帧中取 keyframe 得分最高的帧
                kf_scores  = keyframe_score(bundle, pool_idx)        # [P] float32
                available  = np.array(
                    [i for i in range(P) if i not in kc_set],
                    dtype=np.int64,
                )                                                    # [P - kc_budget]
                take = min(remaining, len(available))
                if take > 0:
                    kf_order       = np.argsort(-kf_scores[available])
                    keyframe_local = available[kf_order[:take]]      # [take]
                else:
                    keyframe_local = np.empty(0, dtype=np.int64)
            else:
                # 不使用 keyframe：继续用 FPS（从 available 帧中选最远点）
                # 简化：直接取 kc_budget → budget 范围内的 FPS 结果
                kc_local_full = kcenter_greedy(
                    pool_feats,
                    budget=budget,
                    seed=seed,
                    pca_dim=brain.kcenter_pca_dim,
                )
                local_idx = kc_local_full
                selected  = pool_idx[local_idx]
                self._save_kcenter_artifacts(seed, selected, pool_idx, kc_local_full)
                self._check_output(selected, pool_idx, budget)
                logger.info(
                    "_select_kcenter (seed=%d)：纯 k-center %d 帧，耗时 %.1f s",
                    seed, budget, _time.perf_counter() - t0,
                )
                return selected

            local_idx = np.concatenate([kc_local, keyframe_local])
        else:
            local_idx = kc_local

        # ── 保证严格等于 budget（兜底） ────────────────────────────────────
        if len(local_idx) < budget:
            need       = budget - len(local_idx)
            sel_set    = set(local_idx.tolist())
            unselected = np.array(
                [i for i in range(P) if i not in sel_set],
                dtype=np.int64,
            )
            # 从剩余帧中取最高 keyframe 分数的（或直接取前 need 个）
            if brain.use_keyframe and len(unselected) >= need:
                kf_s   = keyframe_score(bundle, pool_idx)
                order  = np.argsort(-kf_s[unselected])
                extra  = unselected[order[:need]]
            else:
                extra  = unselected[:need]
            local_idx = np.concatenate([local_idx, extra])

        local_idx = local_idx[:budget]

        # ── 落盘 artifacts + 契约校验 ─────────────────────────────────────
        selected = pool_idx[local_idx]
        self._save_kcenter_artifacts(seed, selected, pool_idx, local_idx)
        self._check_output(selected, pool_idx, budget)

        logger.info(
            "_select_kcenter (seed=%d)：k-center %d + keyframe %d = %d 帧，耗时 %.1f s",
            seed, kc_budget, budget - kc_budget, budget, _time.perf_counter() - t0,
        )
        return selected

    def _save_kcenter_artifacts(
        self,
        seed:      int,
        selected:  np.ndarray,
        pool_idx:  np.ndarray,
        local_idx: np.ndarray,
    ) -> None:
        """落盘 k-center 模式的选中索引（供 viz.py 可视化用）。

        k-center 模式下无四信号分数，以二值掩码作为 score_composite：
        被选中帧 score_composite=1.0，未选中帧 score_composite=0.0。
        其他 score_* 字段填零，保持与 _save_artifacts 的接口兼容。
        """
        P = len(pool_idx)
        score_composite = np.zeros(P, dtype=np.float32)
        score_composite[local_idx] = 1.0                           # 选中帧标记为 1

        # k-center 模式下不做聚类，labels 全置 0（viz.py 按 selected/not-selected 着色）
        labels = np.zeros(P, dtype=np.int64)

        self._save_artifacts(
            seed=seed,
            selected=selected,
            pool_idx=pool_idx,
            labels=labels,
            scores={
                "surprise":  np.zeros(P, dtype=np.float32),
                "keyframe":  np.zeros(P, dtype=np.float32),
                "cluster":   np.zeros(P, dtype=np.float32),
                "noise":     np.zeros(P, dtype=np.float32),
                "composite": score_composite,
            },
        )

    # ── 辅助方法 ─────────────────────────────────────────────────────────────

    def _save_artifacts(
        self,
        seed:     int,
        selected: np.ndarray,
        pool_idx: np.ndarray,
        labels:   np.ndarray,
        scores:   dict[str, np.ndarray],
    ) -> None:
        """落盘选中索引、聚类标签与各信号分数到 .npz 文件。

        文件路径：``{out_dir}/selected_seed{seed}.npz``
        内容：``selected``、``pool_idx``、``labels``、``score_*``（五项分数）。
        供 ``utils/viz.py`` 做 t-SNE 散点、信号曲线、帧缩略图可视化使用。

        Args:
            seed:     当前实验种子（写入文件名区分多种子）。
            selected: ``[budget]`` int64，被选中的全局帧索引。
            pool_idx: ``[P]`` int64，训练池全局帧索引。
            labels:   ``[P]`` int64，k-means 聚类标签。
            scores:   各信号分数字典，key 对应存储名（如 ``"surprise"``）。
        """
        out_path = self.out_dir / f"selected_seed{seed}.npz"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        save_kwargs: dict[str, np.ndarray] = {
            "selected": selected.astype(np.int64),
            "pool_idx": pool_idx.astype(np.int64),
            "labels":   labels.astype(np.int64),
        }
        # 各信号分数以 score_{name} 键存储
        for name, arr in scores.items():
            save_kwargs[f"score_{name}"] = arr.astype(np.float32)

        np.savez_compressed(out_path, **save_kwargs)
        logger.info(
            "  落盘：%s  selected=%d  pool=%d",
            out_path, len(selected), len(pool_idx),
        )
