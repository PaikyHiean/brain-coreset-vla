"""bcvla.selection.kcenter: 贪心 k-center（最远点采样 / Farthest Point Sampling）。

脑机制映射：**海马体模式分离**（Hippocampal Pattern Separation）
--------------------------------------------------------------
大脑海马体齿状回（DG）与 CA3 区通过正交化编码将高度相似的输入映射到
截然不同的神经表征（pattern separation），使得不同记忆彼此独立可区分。
贪心最远点采样在视觉特征空间中实现了同样的原则：每次选取与已选集合
距离最大的帧，保证记忆库（训练集）中的每个样本都尽可能"独特"，
从而以有限预算覆盖最广的状态-动作分布空间。

k-center 覆盖保证
-----------------
设 P 为训练池大小，budget 为预算帧数。贪心 k-center 输出的最大覆盖半径
    r_greedy ≤ 2 · r_optimal
（2-近似保证；Gonzalez 1985）。在实践中远优于随机采样的覆盖均匀性。

实现细节
--------
1. PCA 降维（D→50）：消除 ResNet-18 512 维特征的维度诅咒，加速距离计算，
   同时保留主要方差（通常 ≥85%）。
2. L2 归一化：在单位球面上运算，使余弦距离等价于欧氏距离的平方，
   避免特征模长差异引入偏差。
3. 增量距离更新：维护 d_min[P]（各帧到当前已选集合的最小距离），
   每步 O(P·d) 更新，总时间 O(P·budget·d)；P=16000, budget=2000, d=50 时
   约 2–8 秒/seed（CPU）。

References
----------
Gonzalez, T. F. (1985). Clustering to minimize the maximum intercluster distance.
*Theoretical Computer Science*, 38, 293–306.
"""

from __future__ import annotations

import time

import numpy as np

from bcvla.utils.logging import get_logger

logger = get_logger(__name__)


# ══════════════════════════════════════════════════════════════════════════════


def kcenter_greedy(
    features: np.ndarray,
    budget: int,
    seed: int = 0,
    pca_dim: int = 50,
) -> np.ndarray:
    """贪心最远点采样（Greedy Farthest Point Sampling / k-center 近似）。

    在 PCA 降维后的视觉特征空间中，迭代选取与当前已选集合余弦距离最大的帧，
    使得选出的 budget 帧对训练池特征分布具有最大覆盖度（最小最大覆盖半径）。

    该算法是 k-medoids 的一种高效近似，直接最小化
    ``max_{i ∈ pool} min_{j ∈ selected} dist(f_i, f_j)``，
    保证 MLP 训练时在整个特征空间都有近邻训练样本，
    从而最小化插值/外推误差。

    Args:
        features: ``[P, D]`` float32，训练池帧的视觉特征矩阵；
                  须为 ``bundle.features[pool_idx]`` 的子集。
        budget:   目标选帧数；输出长度严格 == budget。
        seed:     随机种子（影响初始帧选择）；同种子保证可复现。
        pca_dim:  PCA 降维目标维度（默认 50）；超过实际特征维度时不做降维。

    Returns:
        ``[budget]`` int64，pool 内的相对位置索引（0..P-1）；
        调用方用 ``pool_idx[result]`` 转换为全局帧索引。

    Raises:
        ValueError: budget < 1 时抛出；budget >= P 时发出 logging.warning
                    并返回全部索引（``np.arange(P)``），不抛出异常。
    """
    from sklearn.decomposition import PCA

    P = len(features)
    if budget < 1:
        raise ValueError(f"budget={budget} 须 >= 1")
    if budget >= P:
        # 极端情况：全部选取
        logger.warning("budget=%d >= pool_size=%d，返回全部帧索引", budget, P)
        return np.arange(P, dtype=np.int64)

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # ── 步骤1：PCA 降维（减少维度诅咒，加速余弦距离计算） ──────────────────
    d = min(pca_dim, features.shape[1], P - 1)
    if d < features.shape[1]:
        pca = PCA(n_components=d, random_state=int(seed))
        feat = pca.fit_transform(features.astype(np.float32))   # [P, d]
        var_ratio = float(pca.explained_variance_ratio_.sum())
        logger.info(
            "kcenter_greedy：PCA %d→%d  保留方差比=%.3f",
            features.shape[1], d, var_ratio,
        )
    else:
        feat = features.astype(np.float32)
        d = feat.shape[1]

    # ── 步骤2：L2 归一化（等价于在单位球面上用欧氏距离）─────────────────────
    # 余弦距离 = 2 - 2·cos(a,b)；L2 归一化后欧氏距离² = 2 - 2·cos(a,b)
    norms = np.linalg.norm(feat, axis=1, keepdims=True)    # [P, 1]
    norms = np.where(norms < 1e-8, 1e-8, norms)
    feat_n = (feat / norms).astype(np.float32)             # [P, d]，单位向量

    # ── 步骤3：初始帧随机选取 ────────────────────────────────────────────────
    init_idx = int(rng.integers(P))
    selected: list[int] = [init_idx]

    # d_min[i]：帧 i 到当前已选集合的最小"余弦距离"（= 2 - 2·cos_sim，值域 [0,4]）
    # 初始化：所有帧到 init_idx 的距离
    cos_sim = feat_n @ feat_n[init_idx]                    # [P] float32 dot product
    d_min = (2.0 - 2.0 * cos_sim).astype(np.float64)      # [P] 转 float64 提高数值稳定性
    d_min[init_idx] = -1.0                                 # 已选帧标记为负值（永远不被选中）

    # ── 步骤4：迭代选取最远帧 ────────────────────────────────────────────────
    for step in range(budget - 1):
        # 选当前 d_min 最大的未选帧（覆盖半径最大的"空白区域"最近帧）
        next_idx = int(np.argmax(d_min))
        selected.append(next_idx)

        # 增量更新：各帧到新加入帧的距离，取与已有 d_min 的最小值
        cos_sim_new = feat_n @ feat_n[next_idx]            # [P] float32
        d_new = (2.0 - 2.0 * cos_sim_new).astype(np.float64)
        d_min = np.minimum(d_min, d_new)
        d_min[next_idx] = -1.0                             # 已选标记

        if (step + 1) % 500 == 0:
            # 当前最大覆盖半径（越小越好）
            max_r = float(d_min[d_min >= 0].max()) if (d_min >= 0).any() else 0.0
            logger.debug(
                "kcenter_greedy 进度：%d/%d  最大覆盖半径=%.4f",
                len(selected), budget, max_r,
            )

    elapsed = time.perf_counter() - t0
    # 最终最大覆盖半径（衡量覆盖质量，越小越好）
    valid_mask = d_min >= 0
    final_max_r = float(d_min[valid_mask].max()) if valid_mask.any() else 0.0

    logger.info(
        "kcenter_greedy 完成：pool=%d  budget=%d  seed=%d  "
        "PCA_dim=%d  最大覆盖半径=%.4f  耗时=%.1f s",
        P, budget, seed, d, final_max_r, elapsed,
    )
    return np.array(selected, dtype=np.int64)


# ══════════════════════════════════════════════════════════════════════════════


def kcenter_greedy_per_episode(
    features_pool: np.ndarray,
    episode_index_pool: np.ndarray,
    budget: int,
    seed: int = 0,
    pca_dim: int = 50,
    feat_reduced: "np.ndarray | None" = None,
) -> np.ndarray:
    """按 episode 分层的贪心 k-center（episode-stratified FPS）。

    在全量 pool 上先做一次 PCA 降维，然后在每个 episode 内**独立**运行
    贪心最远点采样，每个 episode 贡献的帧数与其在训练池中所占比例成正比。

    **动机**：全局 k-center 可能因随机初始帧选择偏差导致不同 seed 下 MSE
    方差极大（如 seed3 = 0.1509 vs seed1 = 0.087 差异显著）。
    分 episode 分层后，每条演示轨迹（episode）均贡献恒定数量的代表帧，
    消除 inter-episode 的抽样方差，使 MSE 跨 seed 更稳定。

    **每个 episode 内的 FPS**：
    - 对 episode 内 ~400 帧选 ~50 帧（12.5% 比例）
    - 贪心最远点采样保证均匀覆盖该 episode 的视觉轨迹
    - 初始帧用 seed + episode_id 确定（不同 episode 有独立随机性）

    脑机制映射：
    - 海马体情景记忆（episodic memory）：每次经历（episode）的关键帧
      被独立编码和巩固，而不是跨情景混合采样

    Args:
        features_pool:      ``[P, D]`` float32，训练池帧的原始视觉特征。
        episode_index_pool: ``[P]`` int64，训练池各帧所属 episode 编号。
        budget:             目标选帧总数；输出长度严格 == budget。
        seed:               随机种子（影响各 episode 内初始帧选取）。
        pca_dim:            全局 PCA 降维目标维度（默认 50）。
        feat_reduced:       若已做过全局 PCA，可直接传入 ``[P, pca_dim]``
                            避免重复计算；传 ``None`` 则自动计算。

    Returns:
        ``[budget]`` int64，pool 内的相对位置索引（0..P-1）。
    """
    from sklearn.decomposition import PCA

    P = len(features_pool)
    t0 = time.perf_counter()

    # ── 步骤1：全局 PCA 降维（一次性，所有 episode 共享投影空间） ─────────────
    if feat_reduced is None:
        d = min(pca_dim, features_pool.shape[1], P - 1)
        if d < features_pool.shape[1]:
            pca = PCA(n_components=d, random_state=int(seed))
            feat_red = pca.fit_transform(features_pool.astype(np.float32))  # [P, d]
            logger.info(
                "kcenter_greedy_per_episode：全局 PCA %d→%d  保留方差比=%.3f",
                features_pool.shape[1], d, float(pca.explained_variance_ratio_.sum()),
            )
        else:
            feat_red = features_pool.astype(np.float32)
            d = feat_red.shape[1]
    else:
        feat_red = feat_reduced.astype(np.float32)
        d = feat_red.shape[1]

    # ── 步骤2：各 episode 的 pool 相对位置索引与预算分配 ─────────────────────
    unique_eps = np.unique(episode_index_pool)                    # [E]
    E = len(unique_eps)

    ep_local_indices: dict[int, np.ndarray] = {}
    for ep in unique_eps:
        ep_mask = episode_index_pool == ep
        ep_local_indices[ep] = np.where(ep_mask)[0].astype(np.int64)  # 该 ep 在 pool 内的位置

    # 比例预算：ep_budget[ep] = round(budget × ep_size / P)，总和修正到 budget
    ep_sizes   = {ep: len(ep_local_indices[ep]) for ep in unique_eps}
    ep_budgets = {ep: max(1, int(round(budget * ep_sizes[ep] / P))) for ep in unique_eps}

    total_assigned = sum(ep_budgets.values())
    diff = budget - total_assigned
    if diff != 0:
        # 将误差调整到规模最大的 episode
        largest_ep = max(ep_sizes, key=lambda e: ep_sizes[e])
        ep_budgets[largest_ep] = max(1, ep_budgets[largest_ep] + diff)

    # ── 步骤3：在每个 episode 内独立运行 k-center ───────────────────────────
    selected_local_all: list[np.ndarray] = []

    for ep in unique_eps:
        ep_local = ep_local_indices[ep]       # [ep_size] pool 内相对位置
        ep_budget = ep_budgets[ep]
        ep_size   = len(ep_local)

        if ep_budget < 1 or ep_size < 1:
            continue

        # 注：ep_feat 是 PCA 降维后的特征（feat_red 的子集），此时尚未做 L2 归一化；
        # L2 归一化在 kcenter_greedy 内部第 104-108 行执行（norms = np.linalg.norm(feat, ...)）。
        ep_feat = feat_red[ep_local]          # [ep_size, d]

        # 在该 episode 的特征上运行 greedy FPS
        # 用 seed ^ ep 作为 per-episode 随机种子（不同 episode 有独立初始帧）
        ep_seed = int(seed) ^ int(ep)
        ep_budget_clamped = min(ep_budget, ep_size)

        kc_ep_local = kcenter_greedy(
            ep_feat,
            budget=ep_budget_clamped,
            seed=ep_seed,
            pca_dim=d,                        # 已降维，跳过再次 PCA
        )                                     # [ep_budget_clamped]

        # 转换回 pool 内相对位置
        selected_local_all.append(ep_local[kc_ep_local])

    result = (
        np.concatenate(selected_local_all)
        if selected_local_all
        else np.empty(0, dtype=np.int64)
    )

    # ── 步骤4：边界修正，保证严格等于 budget ────────────────────────────────
    if len(result) > budget:
        result = result[:budget]
    elif len(result) < budget:
        need = budget - len(result)
        sel_set = set(result.tolist())
        unselected = np.array([i for i in range(P) if i not in sel_set], dtype=np.int64)
        result = np.concatenate([result, unselected[:need]])

    elapsed = time.perf_counter() - t0
    logger.info(
        "kcenter_greedy_per_episode 完成：pool=%d  budget=%d  episodes=%d  "
        "seed=%d  PCA_dim=%d  耗时=%.1f s",
        P, budget, E, seed, d, elapsed,
    )
    return result.astype(np.int64)
