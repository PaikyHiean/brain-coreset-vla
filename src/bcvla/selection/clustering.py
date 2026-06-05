"""bcvla.selection.clustering: k-means 聚类封装。

为 ``cluster_density`` 信号和 ``BrainCoresetSelector`` 分层采样提供：

- :func:`fit_kmeans`               — 在 pool 特征上拟合 k-means
- :func:`get_cluster_assignments`  — 获取每帧的簇标签与到中心距离
- :func:`cluster_quota`            — 按簇规模分配选取配额（大簇少取、小簇保底）

实现选择 ``MiniBatchKMeans``（sklearn），在 ≈16000 帧特征上比标准
``KMeans`` 快 3–5×，同时保持足够的聚类质量。
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from bcvla.utils.logging import get_logger

logger = get_logger(__name__)


def fit_kmeans(
    features: np.ndarray,
    k: int,
    seed: int = 0,
    batch_size: int = 6144,
    n_init: int = 10,
    max_iter: int = 150,
) -> MiniBatchKMeans:
    """在特征矩阵上拟合 MiniBatchKMeans 聚类器。

    仅在训练池特征上运行，不使用测试集（避免分布信息泄露）。
    默认参数针对 pool_size ≈ 16000、feature_dim = 512 的场景优化。

    Args:
        features:   ``[N, D]`` float32，待聚类特征矩阵（通常为 pool 特征）。
        k:          簇数，来自 ``cfg.selection.brain.kmeans_k``，默认 50。
        seed:       随机种子，保证可复现。
        batch_size: MiniBatchKMeans 每批处理的样本数，默认 6144
                    （Windows+MKL 要求 ≥6144 以避免内存泄漏警告；
                    实际使用 ``min(batch_size, N)``）。
        n_init:     不同质心初始化的运行次数（取最优 inertia），默认 10。
        max_iter:   最大迭代次数，默认 150。

    Returns:
        已拟合的 :class:`sklearn.cluster.MiniBatchKMeans` 对象，
        可通过 ``.cluster_centers_``、``.labels_``、``.inertia_`` 查看结果。

    Raises:
        ValueError: 若 ``k >= len(features)``（簇数不能超过样本数）。
    """
    N = len(features)
    if k >= N:
        raise ValueError(
            f"k={k} 须严格小于样本数 {N}（k-means 要求每簇至少 1 个样本）"
        )

    km = MiniBatchKMeans(
        n_clusters=k,
        random_state=seed,
        batch_size=min(batch_size, N),
        n_init=n_init,
        max_iter=max_iter,
        verbose=0,
    )
    km.fit(features)

    cluster_sizes = np.bincount(km.labels_, minlength=k)  # [k]
    logger.info(
        "k-means 拟合完成：k=%d  N=%d  inertia=%.2f  "
        "最大簇=%d  最小簇=%d  空簇=%d",
        k, N, float(km.inertia_),
        int(cluster_sizes.max()), int(cluster_sizes.min()),
        int((cluster_sizes == 0).sum()),
    )
    return km


def get_cluster_assignments(
    kmeans: MiniBatchKMeans,
    features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """获取每个样本的簇标签与到所属簇中心的欧氏距离。

    Args:
        kmeans:   已拟合的 :class:`MiniBatchKMeans` 对象。
        features: ``[N, D]`` float32，待分配特征矩阵（与拟合时同维度）。

    Returns:
        labels:    ``[N]`` int，簇标签（0..k-1）。
        distances: ``[N]`` float64，每个样本到其所属簇中心的欧氏距离。
    """
    labels    = kmeans.predict(features).astype(np.int64)  # [N]
    centers   = kmeans.cluster_centers_[labels]            # [N, D]
    distances = np.linalg.norm(
        features.astype(np.float64) - centers.astype(np.float64),
        axis=1,
    )                                                      # [N]
    return labels, distances


def cluster_quota(
    labels: np.ndarray,
    k: int,
    budget: int,
    min_per_cluster: int = 1,
) -> np.ndarray:
    """按簇规模分配选取配额（大簇少取、小簇保底）。

    在 ``BrainCoresetSelector`` 的分层采样阶段使用：避免大量冗余帧
    占据预算（大簇按规模惩罚，小簇保底），保证覆盖度不崩塌（CCS 式）。

    **配额策略**：
    1. 非空簇均匀分配基础配额（``budget // n_nonempty_clusters``）；
    2. 若总量超出 budget，按簇规模降序缩减最大簇的配额至不低于
       ``min_per_cluster``；
    3. 若总量不足 budget，将剩余名额补给最大的非空簇。

    Args:
        labels:           ``[N]`` int，每帧的簇标签（来自 k-means 分配）。
        k:                簇数（需与 k-means 的 ``n_clusters`` 一致）。
        budget:           总选取预算帧数（严格等于最终选帧数，DR3）。
        min_per_cluster:  每个非空簇的最小保底配额，默认 1。

    Returns:
        ``quota``: ``[k]`` int，各簇的配额帧数；空簇配额为 0。

    Raises:
        ValueError: 若 ``budget < n_nonempty * min_per_cluster``（保底无法满足）。
    """
    cluster_sizes = np.bincount(labels, minlength=k)      # [k]
    nonempty_mask = cluster_sizes > 0
    n_nonempty    = int(nonempty_mask.sum())

    if n_nonempty == 0:
        raise ValueError("所有簇均为空，无法分配配额")
    if budget < n_nonempty * min_per_cluster:
        raise ValueError(
            f"budget={budget} < n_nonempty={n_nonempty} × min_per_cluster={min_per_cluster}，"
            "保底配额无法满足"
        )

    # 初始配额：均匀分配，非空簇各得 budget // n_nonempty，但至少 min_per_cluster
    base_quota  = max(min_per_cluster, budget // n_nonempty)
    quota       = np.where(nonempty_mask, base_quota, 0).astype(np.int64)  # [k]
    total_quota = int(quota.sum())

    # ── 过多：按规模降序缩减最大簇 ────────────────────────────────────────
    if total_quota > budget:
        excess      = total_quota - budget
        sorted_desc = np.argsort(-cluster_sizes)   # 规模从大到小
        for idx in sorted_desc:
            if excess <= 0:
                break
            cut = min(excess, int(quota[idx]) - min_per_cluster)
            if cut > 0:
                quota[idx] -= cut
                excess     -= cut

    # ── 不足：将剩余名额补给最大簇 ────────────────────────────────────────
    elif total_quota < budget:
        deficit     = budget - total_quota
        largest_idx = np.argmax(cluster_sizes)
        quota[largest_idx] += deficit

    assert int(quota.sum()) == budget, (
        f"配额合计 {quota.sum()} ≠ budget={budget}（内部错误）"
    )
    return quota
