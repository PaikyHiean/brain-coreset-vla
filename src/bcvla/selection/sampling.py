"""bcvla.selection.sampling: 分层采样与保覆盖度采样。

将"综合打分数组 scores[P]"转化为"恰好 budget 个帧索引"，同时显式保证
特征空间覆盖度，避免高剪枝率下的"覆盖崩塌"现象。

提供两种采样器
--------------

:func:`stratified_sample_by_cluster`
    按 k-means 簇标签分层：非空簇均匀分配配额（大簇相对采样率低 = 少取、
    小簇相对采样率高 = 保底），簇内高分帧优先选取。
    适合 BrainCoresetSelector 主路径：同时利用聚类结构与综合打分。

:func:`coverage_sample`
    CCS 式（Coverage-Consistent Sampling）分层：将 scores 按排名均匀分成
    ``n_strata`` 层，每层分配等额配额，层内高分优先选取。
    适合高剪枝率场景（预算极小）或无聚类信息时的保覆盖度采样。

两个函数均输出 pool 内的 **相对位置索引**（0..P-1）
    调用方用 ``pool_idx[result]`` 转换为全局帧索引。

硬性约束（DR3）
    输出长度严格 == budget；无重复元素；所有索引 ∈ [0, P-1]。
"""

from __future__ import annotations

import numpy as np

from bcvla.utils.logging import get_logger

logger = get_logger(__name__)


# ══════════════════ stratified_sample_by_cluster ═══════════════════════════════


def stratified_sample_by_cluster(
    scores: np.ndarray,
    labels: np.ndarray,
    k: int,
    budget: int,
    seed: int = 0,
) -> np.ndarray:
    """按 k-means 簇标签分层、簇内高分优先采样。

    **核心思路**（"大簇少取、小簇保底"）：
    通过 :func:`~bcvla.selection.clustering.cluster_quota` 为各簇分配配额——
    各非空簇均匀分得 ``budget // n_nonempty`` 的基础配额；超出时从最大簇缩减，
    不足时补给最大簇（保证 ``quota.sum() == budget``）。
    由于大簇的样本数远多于配额，其相对采样率（= 配额 / 簇规模）远低于小簇，
    避免大型冗余簇主导预算，保证特征空间覆盖度。

    在每个簇内，按 ``scores`` 降序取前 ``quota[c]`` 个样本，确保选中的帧
    信息量高（与 BrainCoresetSelector 的综合打分配合使用）。

    **兜底策略**：若某簇内实际样本数 < 配额（在实际 pool≈16000、k=50 时极罕见），
    不足量从 pool 内未选中的高分帧中补充。

    Args:
        scores: ``[P]`` float32，pool 内每帧的综合打分（高分 = 保留价值高）。
        labels: ``[P]`` int64，k-means 聚类标签（0..k-1，允许部分簇为空）。
        k:      聚类器的 ``n_clusters``（不能从 labels 推断，空簇可能缺失标签）。
        budget: 目标选帧数，输出长度严格 == budget（DR3）。
        seed:   随机种子，仅在兜底补充时使用。

    Returns:
        ``[budget]`` int64，pool 内的相对位置索引（0..P-1）。

    Raises:
        ValueError: budget > P（无法采样）或 budget < n_nonempty（保底无法满足）。
    """
    from bcvla.selection.clustering import cluster_quota

    P = len(scores)
    if budget > P:
        raise ValueError(f"budget={budget} > pool_size={P}，无法从 pool 中采样 budget 帧")
    if budget <= 0:
        raise ValueError(f"budget={budget} 须为正整数")

    # ── 计算各簇配额（大簇少取、小簇保底） ──────────────────────────────────
    quota = cluster_quota(labels, k, budget, min_per_cluster=1)  # [k] int64

    # ── 按簇分别选高分帧 ──────────────────────────────────────────────────────
    selected_parts: list[np.ndarray] = []
    shortfall: int = 0                          # 因簇内样本不足累计的缺额

    for c in range(k):
        q = int(quota[c])
        if q == 0:
            continue

        c_local = np.where(labels == c)[0]     # 该簇在 pool 内的相对位置 [Nc]
        nc = len(c_local)

        if nc == 0:
            shortfall += q
            continue

        take = min(q, nc)
        if take < q:
            shortfall += q - take               # 记录实际缺额，稍后补充

        # 簇内按 scores 降序取前 take 个（高信息量帧优先）
        order = np.argsort(-scores[c_local])   # 降序排列的簇内位置
        selected_parts.append(c_local[order[:take]])

    result = (
        np.concatenate(selected_parts)
        if selected_parts
        else np.empty(0, dtype=np.int64)
    )

    # ── 兜底补充：因样本不足导致 len(result) < budget ─────────────────────
    if shortfall > 0 and len(result) < budget:
        need = budget - len(result)
        selected_set = set(result.tolist())
        unselected = np.array(
            [i for i in range(P) if i not in selected_set],
            dtype=np.int64,
        )
        if len(unselected) >= need:
            # 从未选中帧中取最高分（维持质量偏好）
            extra_order = np.argsort(-scores[unselected])
            extra = unselected[extra_order[:need]]
        else:
            extra = unselected              # 极端情况：全取剩余帧
        result = np.concatenate([result, extra])

    # ── 整数舍入精确对齐（cluster_quota 保证 quota.sum()==budget，正常不触发）
    if len(result) > budget:
        result = result[:budget]

    assert int(len(result)) == budget, (
        f"stratified_sample_by_cluster 输出长度 {len(result)} ≠ budget={budget}（内部错误）"
    )

    logger.info(
        "stratified_sample_by_cluster：k=%d  budget=%d  shortfall=%d",
        k, budget, shortfall,
    )
    return result.astype(np.int64)


# ══════════════════ coverage_sample ═══════════════════════════════════════════


def coverage_sample(
    scores: np.ndarray,
    budget: int,
    n_strata: int,
    seed: int = 0,
) -> np.ndarray:
    """CCS 式保覆盖度采样：按分数排名均匀分层，每层等额高分优先选取。

    **核心动机**（Coverage-Consistent Sampling 思路）：
    直接取 top-budget 帧会导致"覆盖崩塌"——所有预算集中在分数最高的少数区域，
    中低分区域（即使包含有价值的多样性样本）完全被忽略，MLP 在对应特征区域
    泛化能力差。

    **分层策略**（防止覆盖崩塌）：

    1. 将 P 帧按 scores 从小到大排序，等量切成 ``n_strata`` 层（最后一层
       含尾数余帧），每层约 ``P // n_strata`` 帧；
    2. 各层分配基础配额 ``budget // n_strata``，余数（``budget % n_strata``）
       分配给最高分的几层（高分层优先，体现对高信息量帧的偏好）；
    3. 每层内按 scores 降序取前 ``quota`` 帧——在保覆盖度的同时，每层最具
       信息量的帧被优先选中。

    若某层帧数 < 配额（``n_strata`` 过大或 budget/n_strata 过小时），
    不足量从全 pool 未选中的高分帧中补充（保证严格等于 budget）。

    Args:
        scores:   ``[P]`` float32，pool 内每帧的综合打分（高分 = 保留价值高）。
        budget:   目标选帧数，输出长度严格 == budget（DR3）。
        n_strata: 分层数，来自 ``cfg.selection.brain.coverage_strata``，默认 10；
                  实际分层数取 ``min(n_strata, P)``（不超过 pool 大小）。
        seed:     随机种子，仅在兜底补充时使用。

    Returns:
        ``[budget]`` int64，pool 内的相对位置索引（0..P-1）。

    Raises:
        ValueError: budget > P 或 n_strata ≤ 0。
    """
    P = len(scores)
    if budget > P:
        raise ValueError(f"budget={budget} > pool_size={P}，无法从 pool 中采样 budget 帧")
    if budget <= 0:
        raise ValueError(f"budget={budget} 须为正整数")
    if n_strata <= 0:
        raise ValueError(f"n_strata={n_strata} 须为正整数")

    n_strata = min(n_strata, P)             # 不超过 pool 大小

    # ── 步骤1：按分数从小到大排序，等量切成 n_strata 层 ─────────────────────
    sorted_local = np.argsort(scores)       # [P]，分数升序排列的 pool 内位置
    stratum_size = P // n_strata
    remainder_p  = P % n_strata             # 前 remainder_p 层各多 1 帧

    strata: list[np.ndarray] = []           # 各层的 pool 内相对位置
    start = 0
    for s in range(n_strata):
        size = stratum_size + (1 if s < remainder_p else 0)
        strata.append(sorted_local[start: start + size])
        start += size

    # ── 步骤2：各层分配配额（余数分给最高分的几层）─────────────────────────
    base_q     = budget // n_strata
    remainder_b = budget % n_strata         # 余数配额数量

    quota_per_stratum = np.full(n_strata, base_q, dtype=np.int64)  # [n_strata]
    # 高分层（索引最大的层）优先获得余数，偏向高分帧
    for s in range(n_strata - 1, n_strata - 1 - remainder_b, -1):
        quota_per_stratum[s] += 1

    # ── 步骤3：每层内按分数降序取前 quota 帧 ────────────────────────────────
    selected_parts: list[np.ndarray] = []

    for s in range(n_strata):
        stratum_idx = strata[s]             # 本层 pool 内相对位置
        q  = int(quota_per_stratum[s])
        ns = len(stratum_idx)

        if q == 0 or ns == 0:
            continue

        take = min(q, ns)
        layer_scores = scores[stratum_idx]
        order = np.argsort(-layer_scores)   # 层内降序
        selected_parts.append(stratum_idx[order[:take]])

    result = (
        np.concatenate(selected_parts)
        if selected_parts
        else np.empty(0, dtype=np.int64)
    )

    # ── 兜底补充：层内样本不足时（n_strata 过大等极端情况） ────────────────
    if len(result) < budget:
        need = budget - len(result)
        selected_set = set(result.tolist())
        unselected = np.array(
            [i for i in range(P) if i not in selected_set],
            dtype=np.int64,
        )
        if len(unselected) > 0:
            extra_order = np.argsort(-scores[unselected])
            extra = unselected[extra_order[:min(need, len(unselected))]]
            result = np.concatenate([result, extra])
    elif len(result) > budget:
        result = result[:budget]

    assert int(len(result)) == budget, (
        f"coverage_sample 输出长度 {len(result)} ≠ budget={budget}（内部错误）"
    )

    logger.info(
        "coverage_sample：n_strata=%d  budget=%d  base_q=%d  P=%d",
        n_strata, budget, base_q, P,
    )
    return result.astype(np.int64)
