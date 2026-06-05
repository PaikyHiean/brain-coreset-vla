"""bcvla.selection.signals: 四个脑启发帧选择信号。

所有函数均为**纯函数**，签名统一为：
    signal_name(bundle, pool_idx, **kwargs) -> np.ndarray[float32, len(pool_idx)]

分数含义约定
------------
- ``surprise_score`` / ``keyframe_score``：高分 = 信息量高，应保留
- ``cluster_density``：高分 = 聚集冗余，应降权（打分公式中取负 w3）
- ``noise_score``：高分 = 疑似次优噪声，应降权（打分公式中取负 w4）

综合打分（由 BrainCoresetSelector 执行）::

    score = w1·surprise + w2·keyframe − w3·cluster_density − w4·noise

差分类指标的 episode 边界约束（CLAUDE.md 硬性约束）
----------------------------------------------------
surprise_score / keyframe_score / noise_score 中的一/二/三阶差分，
**必须在 episode 边界处断开**：每个 episode 的第一帧无前驱帧，
其差分相关分数置零，严禁跨 episode 边界做差分（否则伪变化会污染分数）。
"""

from __future__ import annotations

import numpy as np

from bcvla.data.cache import FeatureBundle
from bcvla.utils.logging import get_logger

logger = get_logger(__name__)


# ═══════════════════════════ 内部辅助函数 ════════════════════════════════════


def _minmax_norm(x: np.ndarray) -> np.ndarray:
    """将数组 x 归一化到 [0, 1]；若范围为 0（常量序列）返回全零数组。

    Args:
        x: 任意形状的 float 数组（float64 或 float32）。

    Returns:
        与 x 同形状的 float32 数组，值域 [0, 1]。
    """
    xmin, xmax = x.min(), x.max()
    if xmax - xmin < 1e-12:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - xmin) / (xmax - xmin)).astype(np.float32)


def _same_episode_mask(episode_index: np.ndarray) -> np.ndarray:
    """构造长度为 N-1 的布尔掩码：True 表示位置 i 与 i+1 属于**同一** episode。

    用于向量化差分中屏蔽跨 episode 边界：将跨界处差分结果置零。
    例如：episode_index = [0, 0, 0, 1, 1] → 掩码 = [True, True, False, True]

    Args:
        episode_index: ``[N]`` int64，按顺序排列的每帧 episode 编号。

    Returns:
        ``[N-1]`` bool 数组。
    """
    # 相邻两帧 episode 编号相同 → 可做差分
    return episode_index[1:] == episode_index[:-1]   # [N-1]


# ═══════════════════════════ P4T1：surprise_score ════════════════════════════


def surprise_score(
    bundle: FeatureBundle,
    pool_idx: np.ndarray,
    *,
    alpha: float = 0.5,
) -> np.ndarray:
    """预测编码：时序冗余信号（surprise）。

    基于"预测编码"脑机制：大脑对可预测（冗余）的刺激产生较弱响应，
    对不可预测（高信息量）的刺激产生较强响应（Rao & Ballard, 1999）。
    "发呆帧"（机械臂静止或极慢运动）与前帧几乎相同，应被降权。

    **度量方式**：对同一 episode 内相邻帧 (t-1, t) 计算：

    1. **视觉余弦距离**：``vis_t = 1 - cos(f_t, f_{t-1})``
       - ``f`` 为 ResNet-18 512 维 avgpool 特征，已做 L2 归一化以去除模长干扰
       - 余弦距离范围 [0, 2]；完全相同=0，正交=1，方向相反=2
    2. **动作 L2 距离**：``act_t = ||action_t - action_{t-1}||_2``
       - 全 14 维原始动作向量（左右双臂）的欧氏距离
       - 越大代表关节运动越剧烈

    两者各自做 min-max 归一化到 [0, 1] 后，按权重 ``alpha`` 加权合成::

        score_t = alpha * vis_norm_t + (1 - alpha) * act_norm_t

    **episode 边界处理**：每个 episode 首帧的 ``vis_t`` 与 ``act_t`` 置零，
    不跨 episode 边界做差分（CLAUDE.md 硬约束）。

    实现策略：先对**全量 N 帧**计算分数数组 ``score_all[N]``，
    再以 ``pool_idx`` 为索引取对应分数（而非在 pool_idx 子集上计算），
    以保证利用原始连续时序信息、不受 pool_idx 稀疏性影响。

    Args:
        bundle:   全量帧缓存，使用字段：
                  ``features [N, 512]``、``actions [N, 14]``、
                  ``episode_index [N]`` int64。
        pool_idx: 训练池帧的全局位置索引，``[pool_size]`` int64；
                  须为 ``bundle.features`` 的行位置索引（0..N-1）。
        alpha:    视觉分量在合成分数中的权重，默认 0.5（视觉与动作等权）；
                  ``1 - alpha`` 为动作分量权重；须在 [0, 1] 范围内。

    Returns:
        ``[pool_size]`` float32，值域 [0, 1]；与 ``pool_idx`` 一一对应。
        高分 → 帧间变化大、信息量高（保留价值大）；
        低分 → 与前帧极相似（"发呆帧"，冗余，可优先丢弃）。

    References:
        - Rao, R. P. & Ballard, D. H. (1999). Predictive coding in the visual
          cortex: a functional interpretation of some extra-classical
          receptive-field effects. *Nature Neuroscience*, 2(1), 79–87.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha={alpha} 须在 [0, 1] 内")

    N = len(bundle.episode_index)                              # 全量帧数 ≈20000

    # ── 步骤1：构造 episode 内相邻帧掩码（[N-1] bool）────────────────────────
    # same_ep[i] = True  → 帧 i+1 与帧 i 同属一个 episode，差分有意义
    # same_ep[i] = False → 跨 episode 边界，差分置零
    same_ep = _same_episode_mask(bundle.episode_index)         # [N-1]

    # ── 步骤2：视觉余弦距离（仅 episode 内相邻帧）────────────────────────────
    # L2 归一化，消除模长对余弦相似度的影响（ResNet avgpool 输出模长不恒定）
    norms    = np.linalg.norm(
        bundle.features, axis=1, keepdims=True)                # [N, 1]
    norms    = np.where(norms < 1e-8, 1e-8, norms)            # 防除零（极罕见的零向量）
    feat_nrm = bundle.features / norms                         # [N, 512]

    # 相邻帧归一化内积 = 余弦相似度；余弦距离 = 1 - 相似度
    cos_sim  = np.einsum("id,id->i", feat_nrm[1:], feat_nrm[:-1])  # [N-1]
    cos_dist = 1.0 - cos_sim                                   # [N-1]，理论 [0, 2]

    # 跨 episode 边界处置零（硬约束）
    cos_dist_ep = np.where(same_ep, cos_dist, 0.0)            # [N-1]

    # 构造全量视觉 surprise 向量；index 0（各 episode 首帧）天然置零
    surprise_vis = np.zeros(N, dtype=np.float64)
    surprise_vis[1:] = cos_dist_ep                             # [N]

    # ── 步骤3：动作 L2 距离（全 14 维，episode 内相邻帧）─────────────────────
    act_diff    = (bundle.actions[1:] - bundle.actions[:-1])   # [N-1, 14]
    act_dist    = np.linalg.norm(act_diff, axis=1)             # [N-1]
    act_dist_ep = np.where(same_ep, act_dist, 0.0)            # [N-1]

    surprise_act = np.zeros(N, dtype=np.float64)
    surprise_act[1:] = act_dist_ep                             # [N]

    # ── 步骤4：各自 min-max 归一化 → [0, 1] ─────────────────────────────────
    vis_norm = _minmax_norm(surprise_vis)                      # [N] float32
    act_norm = _minmax_norm(surprise_act)                      # [N] float32

    # 加权合成（alpha=0 时纯动作信号，alpha=1 时纯视觉信号）
    score_all = (alpha * vis_norm
                 + (1.0 - alpha) * act_norm).astype(np.float32)  # [N]

    # ── 步骤5：取 pool_idx 对应帧的分数 ─────────────────────────────────────
    score = score_all[pool_idx]                                # [pool_size] float32

    logger.info(
        "surprise_score：alpha=%.2f  pool=%d  "
        "mean=%.4f  std=%.4f  min=%.4f  max=%.4f  "
        "zero_frac=%.3f（episode 首帧 + 边界帧）",
        alpha, len(pool_idx),
        float(score.mean()), float(score.std()),
        float(score.min()), float(score.max()),
        float((score == 0).mean()),
    )
    return score


# ═══════════════════════════ P4T2：keyframe_score（占位）═══════════════════


def keyframe_score(
    bundle: FeatureBundle,
    pool_idx: np.ndarray,
    *,
    gripper_idx: int = 13,
    gripper_threshold: float = 0.08,
    window: int = 3,
    beta: float = 0.5,
) -> np.ndarray:
    """RAS 关键帧信号：夹爪翻转 + 动作 jerk 峰值（keyframe）。

    模拟脑干网状激活系统（RAS）的显著性门控机制：对任务进度有决定性意义的
    "关键帧"（夹爪开合、轨迹突变）赋予高分，确保核心集中必然包含这些帧。

    **两类关键帧检测**：

    1. **夹爪状态翻转**（显著性事件）：
       - 提取右夹爪维：``gripper = action[:, gripper_idx]``（默认第 13 维）
       - 计算帧间绝对变化量：``delta = |gripper_t - gripper_{t-1}|``
       - ``delta > gripper_threshold`` 的帧视为翻转中心；
         翻转帧及前后 ``window`` 帧均得满分（1.0）
       - 意义：夹爪抓取/释放瞬间是任务里程碑，其附近帧含丰富因果信息

    2. **动作 jerk（三阶差分范数）**：
       - 全 14 维动作按 episode 分段计算三阶差分 ``d3action``
       - ``jerk = ||d3action||_2``：峰值对应轨迹突变（方向急转、加速度突变）
       - 意义：jerk 峰值往往是机器人调整策略的时刻

    两者各自 min-max 归一化后加权合成：
    ``score = beta * flip_norm + (1 - beta) * jerk_norm``

    **差分按 episode 分段**（CLAUDE.md 硬约束）：每个 episode 独立循环计算，
    夹爪翻转首帧置零，jerk 前 3 帧因阶数不足置零。

    Args:
        bundle:             全量帧缓存，使用 ``actions [N, 14]``、
                            ``episode_index [N]``。
        pool_idx:           训练池帧的全局位置索引，``[pool_size]`` int64。
        gripper_idx:        右夹爪在 14 维动作向量中的列索引（0-based），
                            默认 13（右臂切片第 6 维）。
        gripper_threshold:  夹爪帧间变化量阈值，超过视为翻转，默认 0.08。
        window:             翻转帧前后各延伸提权的帧数，默认 3。
        beta:               夹爪翻转分量权重，默认 0.5；
                            ``1 - beta`` 为 jerk 分量权重。

    Returns:
        ``[pool_size]`` float32，值域 [0, 1]；高分帧对应关键操作时刻。

    References:
        - Moruzzi, G. & Magoun, H. W. (1949). Brain stem reticular formation
          and activation of the EEG. *Electroencephalography and Clinical
          Neurophysiology*, 1(4), 455-473.
    """
    if not (0.0 <= beta <= 1.0):
        raise ValueError(f"beta={beta} 须在 [0, 1] 内")

    N          = len(bundle.episode_index)
    unique_eps = np.unique(bundle.episode_index)     # [E]，E=50

    # ── 步骤1：按 episode 分段计算夹爪翻转分数 ──────────────────────────────
    # flip_score[i] 属于 {0.0, 1.0}：翻转中心及前后 window 帧置 1
    gripper    = bundle.actions[:, gripper_idx]      # [N] 右夹爪关节角
    flip_score = np.zeros(N, dtype=np.float64)

    for ep in unique_eps:
        ep_mask = bundle.episode_index == ep
        ep_idx  = np.where(ep_mask)[0]              # 该 episode 全局帧索引 [T]
        T       = len(ep_idx)
        if T < 2:
            continue

        ep_grip = gripper[ep_idx]                    # [T]
        delta   = np.abs(np.diff(ep_grip))           # [T-1]，帧间绝对变化量

        # diff[i] = gripper[i+1] - gripper[i]，翻转中心帧在 ep_idx 内位置 = i+1
        flip_centers = np.where(delta > gripper_threshold)[0] + 1  # [K]

        ep_flip = np.zeros(T, dtype=np.float64)
        for center in flip_centers:
            lo = max(0, center - window)
            hi = min(T, center + window + 1)
            ep_flip[lo:hi] = 1.0

        flip_score[ep_idx] = ep_flip

    # ── 步骤2：按 episode 分段计算动作 jerk（三阶差分，全 14 维）──────────
    # 每集前 3 帧因差分阶数不足自动为 0（不足以计算三阶差分）
    jerk_score = np.zeros(N, dtype=np.float64)

    for ep in unique_eps:
        ep_mask = bundle.episode_index == ep
        ep_idx  = np.where(ep_mask)[0]              # [T]
        T       = len(ep_idx)
        if T < 4:
            continue

        ep_acts = bundle.actions[ep_idx]             # [T, 14]
        d1 = np.diff(ep_acts, axis=0)               # [T-1, 14]  速度
        d2 = np.diff(d1,      axis=0)               # [T-2, 14]  加速度
        d3 = np.diff(d2,      axis=0)               # [T-3, 14]  jerk

        jerk_ep = np.linalg.norm(d3, axis=1)        # [T-3]
        jerk_score[ep_idx[3:]] = jerk_ep            # 前 3 帧保持 0

    # ── 步骤3：min-max 归一化 + 加权合成 ────────────────────────────────────
    flip_norm = _minmax_norm(flip_score)             # [N] float32
    jerk_norm = _minmax_norm(jerk_score)             # [N] float32

    score_all = (beta * flip_norm
                 + (1.0 - beta) * jerk_norm).astype(np.float32)  # [N]

    # ── 步骤4：取 pool_idx 对应帧分数 ────────────────────────────────────────
    score = score_all[pool_idx]                      # [pool_size] float32

    n_flip = int((flip_score > 0).sum())
    logger.info(
        "keyframe_score：beta=%.2f  pool=%d  翻转帧（含窗口）=%d  "
        "mean=%.4f  std=%.4f  max=%.4f",
        beta, len(pool_idx), n_flip,
        float(score.mean()), float(score.std()), float(score.max()),
    )
    return score


# ═══════════════════════════ P4T3：cluster_density（占位）══════════════════


def cluster_density(
    bundle: FeatureBundle,
    pool_idx: np.ndarray,
    *,
    k: int = 50,
    seed: int = 0,
) -> np.ndarray:
    """分布冗余：聚类密度信号（cluster_density）。

    通过 k-means 聚类识别特征空间中"过度聚集"的帧，赋予高冗余分，
    以便在打分公式中用负权重 ``−w3`` 降权（CLAUDE.md 综合打分约定）。

    **脑机制映射**：感觉适应（Sensory Adaptation）与习惯化（Habituation）——
    大脑对持续重复刺激的响应会逐渐减弱，"习以为常"的样本信息增益小。
    特征空间中密集聚集的帧，彼此高度相似，携带冗余信息，应优先剔除。

    **冗余度度量**（两个因子之积）：

    1. **簇规模因子**：``size_factor[i] = cluster_size[label_i] / pool_size``
       - 该帧所在簇的帧数占训练池总帧数的比例
       - 越大的簇 → 越多重复样本 → 越冗余

    2. **簇内接近度**：``proximity[i] = 1 - dist_i / max_dist_in_cluster``
       - 在各自簇内归一化距离（避免大/小簇间的尺度差异）
       - 越靠近簇中心（最典型代表）→ 与其他帧越相似 → 越冗余

    综合冗余分：``density[i] = size_factor[i] × proximity[i]`` → min-max 归一化

    **注意**：聚类仅在 ``pool_idx`` 特征（训练池）上运行，
    不包含测试集特征，满足 DR2 不可见测试集的约束。

    Args:
        bundle:   全量帧缓存，使用 ``features [N, 512]``。
        pool_idx: 训练池帧的全局位置索引，``[pool_size]`` int64。
        k:        k-means 簇数，来自 ``cfg.selection.brain.kmeans_k``，默认 50。
        seed:     k-means 随机种子，保证可复现。

    Returns:
        ``[pool_size]`` float32，值域 [0, 1]；
        高分 = 聚集冗余（在打分公式中取负权重 ``−w3``）。
    """
    from bcvla.selection.clustering import fit_kmeans, get_cluster_assignments

    pool_features = bundle.features[pool_idx].astype(np.float32)  # [P, 512]
    P = len(pool_idx)

    # ── 步骤1：k-means 聚类（仅在 pool 特征上）────────────────────────────
    kmeans = fit_kmeans(pool_features, k=k, seed=seed)
    labels, distances = get_cluster_assignments(kmeans, pool_features)
    # labels:    [P] int64，簇标签（0..k-1）
    # distances: [P] float64，到所属簇中心的欧氏距离

    # ── 步骤2：簇规模因子（大簇 → 高冗余）────────────────────────────────
    cluster_sizes = np.bincount(labels, minlength=k).astype(np.float64)  # [k]
    size_factor   = cluster_sizes[labels] / P                            # [P]

    # ── 步骤3：簇内接近度（越近中心 → 越冗余）────────────────────────────
    # 在每个簇内独立归一化距离，防止大/小簇尺度不一致
    max_dist_per_cluster = np.zeros(k, dtype=np.float64)
    for c in range(k):
        c_mask = labels == c
        if c_mask.any():
            max_dist_per_cluster[c] = distances[c_mask].max()

    max_dist_c = max_dist_per_cluster[labels]                            # [P]
    # 若簇内所有点与中心重合（max_dist=0），该帧视为完全冗余（proximity=1）
    proximity = np.where(
        max_dist_c > 1e-10,
        1.0 - distances / max_dist_c,
        1.0,
    )                                                                    # [P]

    # ── 步骤4：合成冗余分并归一化 ────────────────────────────────────────
    density      = size_factor * proximity                               # [P]
    density_norm = _minmax_norm(density)                                 # [P] float32

    logger.info(
        "cluster_density：k=%d  pool=%d  mean=%.4f  std=%.4f  max=%.4f",
        k, P,
        float(density_norm.mean()),
        float(density_norm.std()),
        float(density_norm.max()),
    )
    return density_norm


# ═══════════════════════════ P4T4：noise_score（占位）═════════════════════


def noise_score(
    bundle: FeatureBundle,
    pool_idx: np.ndarray,
    *,
    jerk_quantile: float = 0.95,
    reversal_weight: float = 0.5,
) -> np.ndarray:
    """次优噪声信号：异常 jerk + 动作方向反转（noise_score）。

    通过两类特征识别"犹豫/回退/异常抖动"等次优演示帧，赋予高噪声分，
    以便在打分公式中用负权重 ``−w4`` 降权（CLAUDE.md 综合打分约定）。

    .. note::
        完整的"任务进度预测器"（如 SCIZOR 中的 trajectory quality estimator，
        利用 task completion probability 监测次优帧）需要额外的在线 rollout
        反馈，远超课程范围。本实现以纯离线信号（jerk 异常 + 方向反转）近似
        标记次优帧，具有类似的降噪效果。

    **两类噪声信号**：

    1. **异常高 jerk**（超出 episode 内分位阈值的超出量）：
       - 对每个 episode 内计算全 14 维动作三阶差分范数（jerk）
       - 在 episode 内计算 ``jerk_quantile`` 分位阈值 ``q``
       - ``jerk_anomaly = max(0, jerk − q)``：只有超出分布尾部的极端帧才有非零分
       - 意义：偶发极端 jerk 往往对应犹豫修正、碰撞扰动等次优动作

    2. **动作方向反转率**（连续一阶差分符号翻转比例）：
       - 计算连续帧间的动作差分符号序列 ``sign(d1[t])``（14 维）
       - ``reversal_rate[t] = #{ dim : sign(d1[t]) × sign(d1[t−1]) < 0 } / 14``
       - 反转率越高 → 该帧处动作频繁折返，"犹豫/回退"行为越明显

    综合分数（各自 min-max 归一化后加权）：
    ``noise = (1−reversal_weight) · jerk_anomaly_norm + reversal_weight · reversal_rate``
    最后 min-max 归一化到 [0, 1]。

    **帧索引对齐**（per episode，episode 内共 T 帧）：

    - d1[i] 描述帧 i+1 相对帧 i 的变化，差分"属于"帧 i+1
    - 方向反转：从第 2 帧起（需 d1[t] 和 d1[t-1]，各共 T-2 个值）
    - 三阶差分 jerk：从第 3 帧起（共 T-3 个值）
    - 前 2/3 帧因差分阶数不足，置零（CLAUDE.md 硬约束满足）

    所有差分**按 episode 分段**（循环计算），不跨 episode 边界。

    Args:
        bundle:           全量帧缓存，使用 ``actions [N, 14]``、
                          ``episode_index [N]``。
        pool_idx:         训练池帧的全局位置索引，``[pool_size]`` int64。
        jerk_quantile:    episode 内 jerk 异常判定分位数，默认 0.95
                          （即只有 jerk 超过 episode 内 95% 分位才视为异常）。
        reversal_weight:  方向反转分量在合成分数中的权重，默认 0.5；
                          ``1 − reversal_weight`` 为 jerk 异常分量权重。

    Returns:
        ``[pool_size]`` float32，值域 [0, 1]；
        高分 = 次优噪声（在打分公式中取负权重 ``−w4``）。
    """
    if not (0.0 < jerk_quantile < 1.0):
        raise ValueError(f"jerk_quantile={jerk_quantile} 须在 (0, 1) 内")
    if not (0.0 <= reversal_weight <= 1.0):
        raise ValueError(f"reversal_weight={reversal_weight} 须在 [0, 1] 内")

    N          = len(bundle.episode_index)
    unique_eps = np.unique(bundle.episode_index)     # [E]，E=50

    # 全量 noise 累加数组（各 episode 循环填充）
    noise_all = np.zeros(N, dtype=np.float64)

    for ep in unique_eps:
        ep_mask = bundle.episode_index == ep
        ep_idx  = np.where(ep_mask)[0]              # [T]
        T       = len(ep_idx)
        if T < 3:
            continue                                  # 少于 3 帧无法计算任何差分

        ep_acts  = bundle.actions[ep_idx]            # [T, 14]
        d1       = np.diff(ep_acts, axis=0)          # [T-1, 14]  速度

        ep_noise = np.zeros(T, dtype=np.float64)

        # ── 信号2：方向反转率（帧 2..T-1，共 T-2 个）────────────────────
        # sign_d1[i] 对应 d1[i]，描述帧 i+1 处的方向
        # reversals[i] = sign_d1[i+1] * sign_d1[i] < 0 → 在帧 i+2 处发生反转
        # 所以 reversal_rate[i] 归属于 ep_idx[i+2]（从第 2 帧起）
        if T >= 3 and reversal_weight > 0:
            sign_d1   = np.sign(d1)                          # [T-1, 14]
            reversals = (sign_d1[1:] * sign_d1[:-1]) < 0    # [T-2, 14] bool
            rev_rate  = reversals.mean(axis=1)               # [T-2]，值域 [0,1]
            ep_noise[2:] += reversal_weight * rev_rate       # 帧 [2..T-1]

        # ── 信号1：异常高 jerk（帧 3..T-1，共 T-3 个）────────────────────
        # 三阶差分 d3[i] 属于帧 i+3（与 keyframe_score 一致）
        if T >= 4 and reversal_weight < 1.0:
            d2      = np.diff(d1, axis=0)                    # [T-2, 14]  加速度
            d3      = np.diff(d2, axis=0)                    # [T-3, 14]  jerk
            jerk_ep = np.linalg.norm(d3, axis=1)            # [T-3]

            # episode 内分位阈值：超出量 = max(0, jerk - q)
            q            = np.quantile(jerk_ep, jerk_quantile)
            jerk_anomaly = np.maximum(0.0, jerk_ep - q)     # [T-3]

            ep_noise[3:] += (1.0 - reversal_weight) * jerk_anomaly  # 帧 [3..T-1]

        noise_all[ep_idx] = ep_noise

    # ── min-max 归一化 → [0, 1]，取 pool_idx 对应帧 ────────────────────────
    noise_norm = _minmax_norm(noise_all)                     # [N] float32
    score      = noise_norm[pool_idx]                        # [pool_size] float32

    n_nonzero = int((noise_all > 0).sum())
    logger.info(
        "noise_score：jerk_q=%.2f  rev_w=%.2f  pool=%d  "
        "非零帧=%d  mean=%.4f  std=%.4f  max=%.4f",
        jerk_quantile, reversal_weight, len(pool_idx), n_nonzero,
        float(score.mean()), float(score.std()), float(score.max()),
    )
    return score


# ═══════════════════════════ P4T1 验收自检 ═══════════════════════════════════

if __name__ == "__main__":
    """P4T1 验收自检：
    构造"前半段静止、后半段剧变"的合成序列，
    验证 surprise_score 前半段均值 << 后半段均值。
    同时验证 episode 边界处分数置零正确。
    """
    print("=" * 65)
    print("P4T1 验收自检：surprise_score")
    print("=" * 65)

    rng = np.random.default_rng(0)

    # ── 构造合成 FeatureBundle ─────────────────────────────────────────────
    # 50 帧：前 25 帧"静止"（features 微扰，action 微扰），
    #        后 25 帧"剧变"（features 大扰动，action 大变）
    # 全部属于 episode 0（单一 episode，无跨界问题）
    N_half = 25
    N      = N_half * 2

    # 静止段：以基准向量为基础加极小噪声
    base_feat = rng.standard_normal(512).astype(np.float32)
    feats_still = base_feat + rng.standard_normal((N_half, 512)).astype(np.float32) * 0.01
    feats_move  = rng.standard_normal((N_half, 512)).astype(np.float32)  # 完全随机

    # 静止段动作：极小变化；剧变段动作：大幅变化
    acts_still = rng.standard_normal((N_half, 14)).astype(np.float32) * 0.01
    acts_move  = rng.standard_normal((N_half, 14)).astype(np.float32) * 5.0

    # 拼合
    features      = np.vstack([feats_still, feats_move])   # [50, 512]
    actions       = np.vstack([acts_still,  acts_move])    # [50, 14]
    episode_index = np.zeros(N, dtype=np.int64)            # [50]，全 episode 0
    frame_index   = np.arange(N, dtype=np.int64)           # [50]

    # 用 dataclass 构造最小 FeatureBundle（只需要三个字段）
    from dataclasses import dataclass

    @dataclass
    class _MinimalBundle:
        features:      np.ndarray
        actions:       np.ndarray
        episode_index: np.ndarray

    synthetic = _MinimalBundle(
        features=features,
        actions=actions,
        episode_index=episode_index,
    )
    pool_idx = np.arange(N, dtype=np.int64)

    # ── 调用 surprise_score ───────────────────────────────────────────────
    scores = surprise_score(synthetic, pool_idx, alpha=0.5)

    # 验收1：形状与类型
    assert scores.shape == (N,), f"形状异常：{scores.shape}"
    assert scores.dtype == np.float32, f"dtype 异常：{scores.dtype}"
    print(f"[OK] 形状={scores.shape}  dtype={scores.dtype}")

    # 验收2：无 NaN / Inf
    assert not np.any(np.isnan(scores)), "存在 NaN"
    assert not np.any(np.isinf(scores)), "存在 Inf"
    print("[OK] 无 NaN / Inf")

    # 验收3：第 0 帧（episode 首帧）分数为 0
    assert scores[0] == 0.0, f"episode 首帧分数应为 0，实际 {scores[0]}"
    print(f"[OK] 第0帧（episode 首帧）分数 = {scores[0]:.4f}（正确置零）")

    # 验收4：前半段（静止）均值 << 后半段（剧变）均值
    still_mean = float(scores[:N_half].mean())
    move_mean  = float(scores[N_half:].mean())
    print(f"[OK] 前半段（静止）均值 = {still_mean:.4f}")
    print(f"[OK] 后半段（剧变）均值 = {move_mean:.4f}")
    assert still_mean < move_mean * 0.5, (
        f"静止段分数({still_mean:.4f})应远低于剧变段({move_mean:.4f})，"
        "但差距不足（< 2×）"
    )
    print("[OK] 静止段分数显著低于剧变段（surprise 信号区分度验证通过）")

    # ── 跨 episode 边界验收 ───────────────────────────────────────────────
    print()
    print("── 跨 episode 边界测试 ─────────────────────────────────────")
    # 构造两个 episode：前 5 帧 episode 0，后 5 帧 episode 1
    # 帧 4→5 跨界：该处差分应置零（帧 5 分数只反映 episode 1 内的差分，但其前驱不同 episode）
    N2 = 10
    feats2   = rng.standard_normal((N2, 512)).astype(np.float32) * 10.0  # 大变化
    acts2    = rng.standard_normal((N2, 14)).astype(np.float32)  * 10.0
    eps_idx2 = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int64)

    synthetic2 = _MinimalBundle(
        features=feats2, actions=acts2, episode_index=eps_idx2
    )
    pool2  = np.arange(N2, dtype=np.int64)
    sc2    = surprise_score(synthetic2, pool2, alpha=0.5)

    # 帧 0（ep0 首帧）和帧 5（ep1 首帧）应置零
    assert sc2[0] == 0.0, f"ep0 首帧应为 0，实际 {sc2[0]}"
    assert sc2[5] == 0.0, f"ep1 首帧应为 0，实际 {sc2[5]}"
    print(f"[OK] ep0 首帧(frame=0) 分数 = {sc2[0]:.4f}（跨界置零）")
    print(f"[OK] ep1 首帧(frame=5) 分数 = {sc2[5]:.4f}（跨界置零）")

    # 非边界帧分数应 > 0（大扰动下不可能全0）
    interior_ep0 = sc2[1:5]   # ep0 的 frame 1..4
    interior_ep1 = sc2[6:10]  # ep1 的 frame 6..9
    assert interior_ep0.mean() > 0, "episode 0 内帧分数不应全零"
    assert interior_ep1.mean() > 0, "episode 1 内帧分数不应全零"
    print(f"[OK] ep0 内帧(1-4)均值 = {interior_ep0.mean():.4f}  ep1 内帧(6-9)均值 = {interior_ep1.mean():.4f}")

    print()
    print("=" * 65)
    print("P4T1 验收全部通过  [OK]")
    print("=" * 65)

    # ═════════════════════════════════════════════════════════════════════════
    # P4T2 验收：keyframe_score
    # 构造含显式夹爪翻转事件的合成序列，验证翻转帧附近出现分数峰值
    # ═════════════════════════════════════════════════════════════════════════
    print()
    print("=" * 65)
    print("P4T2 验收自检：keyframe_score")
    print("=" * 65)

    rng2 = np.random.default_rng(42)
    T_ep = 30                                          # 每 episode 30 帧

    # 构造单 episode（30 帧）动作：
    # 帧 0-9：夹爪静止（小值，"关闭"），帧间变化 < threshold
    # 帧 10：夹爪翻转（值突变 0.5），帧 10-19：夹爪稳定（大值，"打开"）
    # 帧 20-29：再次翻转（帧 20 突变 -0.5），回到关闭
    acts_kf = np.zeros((T_ep, 14), dtype=np.float32)
    gripper_col = 13                                   # 右夹爪列

    # 基础值：前 10 帧夹爪=0.05，第 10 帧跳至 0.60，第 20 帧跳回 0.10
    for i in range(T_ep):
        if i < 10:
            acts_kf[i, gripper_col] = 0.05
        elif i < 20:
            acts_kf[i, gripper_col] = 0.60
        else:
            acts_kf[i, gripper_col] = 0.10

    eps_kf = np.zeros(T_ep, dtype=np.int64)
    feats_kf = rng2.standard_normal((T_ep, 512)).astype(np.float32) * 0.01

    synthetic_kf = _MinimalBundle(
        features=feats_kf, actions=acts_kf, episode_index=eps_kf
    )
    pool_kf = np.arange(T_ep, dtype=np.int64)

    scores_kf = keyframe_score(
        synthetic_kf, pool_kf,
        gripper_idx=gripper_col,
        gripper_threshold=0.08,
        window=3,
        beta=0.5,
    )

    # 验收1：形状与 dtype
    assert scores_kf.shape == (T_ep,), f"形状异常：{scores_kf.shape}"
    assert scores_kf.dtype == np.float32, f"dtype 异常：{scores_kf.dtype}"
    print(f"[OK] 形状={scores_kf.shape}  dtype={scores_kf.dtype}")

    # 验收2：无 NaN / Inf
    assert not np.any(np.isnan(scores_kf)) and not np.any(np.isinf(scores_kf))
    print("[OK] 无 NaN / Inf")

    # 验收3：翻转帧（10 和 20）及其附近（window=3）的分数应高于静止中段
    # 静止中段：帧 13-17（远离翻转窗口，夹爪稳定，jerk 也应较小）
    flip_region_10 = scores_kf[7:14].mean()    # 帧 10 前后 window=3 → 帧 7..13
    flip_region_20 = scores_kf[17:24].mean()   # 帧 20 前后 window=3 → 帧 17..23
    stable_region  = scores_kf[14:17].mean()   # 静止中段（帧 14-16，远离两次翻转）

    print(f"[OK] 翻转帧10附近（帧7-13）均值 = {flip_region_10:.4f}")
    print(f"[OK] 翻转帧20附近（帧17-23）均值 = {flip_region_20:.4f}")
    print(f"[OK] 静止中段（帧14-16）均值    = {stable_region:.4f}")

    assert flip_region_10 > stable_region, (
        f"翻转帧10附近({flip_region_10:.4f})应高于静止中段({stable_region:.4f})"
    )
    assert flip_region_20 > stable_region, (
        f"翻转帧20附近({flip_region_20:.4f})应高于静止中段({stable_region:.4f})"
    )
    print("[OK] 翻转帧附近分数显著高于静止中段（keyframe 信号区分度验证通过）")

    # 验收4：分数值域在 [0, 1]
    assert float(scores_kf.min()) >= 0.0 and float(scores_kf.max()) <= 1.0, (
        f"分数越界：[{scores_kf.min():.4f}, {scores_kf.max():.4f}]"
    )
    print(f"[OK] 分数值域 [{scores_kf.min():.4f}, {scores_kf.max():.4f}] 在 [0,1] 内")

    # 验收5：多 episode 跨界置零（episode 首帧 jerk 和翻转均为 0）
    N3 = 12
    acts3 = np.zeros((N3, 14), dtype=np.float32)
    # 帧 5 突变夹爪（跨 episode：ep0 第5帧→ep1 第0帧 border，但该处翻转在 ep1 首帧，置零）
    acts3[:6, gripper_col] = 0.05
    acts3[6:, gripper_col] = 0.60   # ep1 首帧即高值，但前一帧属于 ep0，不应计入翻转
    eps3 = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=np.int64)
    feats3 = rng2.standard_normal((N3, 512)).astype(np.float32) * 0.01

    synthetic3 = _MinimalBundle(features=feats3, actions=acts3, episode_index=eps3)
    sc3 = keyframe_score(
        synthetic3, np.arange(N3, dtype=np.int64),
        gripper_idx=gripper_col, gripper_threshold=0.08, window=0, beta=1.0,
    )
    # beta=1.0 → 只看翻转分量；window=0 → 只有翻转帧本身得分
    # ep1 首帧（frame=6）不应因跨界翻转而得分（diff 跨越了 episode 边界）
    assert sc3[6] == 0.0, (
        f"ep1 首帧（跨界翻转）flip_score 应为 0，实际 {sc3[6]:.4f}"
    )
    print(f"[OK] ep1 首帧（跨 episode 翻转）flip_score = {sc3[6]:.4f}（正确置零）")

    print()
    print("=" * 65)
    print("P4T2 验收全部通过  [OK]")
    print("=" * 65)

    # ═════════════════════════════════════════════════════════════════════════
    # P4T3 验收：cluster_density
    # 构造"一大一小"两簇，验证大簇样本冗余分高于小簇
    # ═════════════════════════════════════════════════════════════════════════
    print()
    print("=" * 65)
    print("P4T3 验收自检：cluster_density")
    print("=" * 65)

    rng3 = np.random.default_rng(7)

    # ── 构造两簇特征 ────────────────────────────────────────────────────────
    # 大簇：120 帧，聚集在 (5, 0, ..., 0) 附近，小方差 σ=0.1
    # 小簇：10 帧，聚集在 (-5, 0, ..., 0) 附近，小方差 σ=0.1
    # 两簇中心距离 10 >> 簇内方差，确保 k=2 时能完美分开
    D = 512
    N_large = 120
    N_small = 10
    N_c     = N_large + N_small

    center_large = np.zeros(D, dtype=np.float32)
    center_large[0] = 5.0
    center_small = np.zeros(D, dtype=np.float32)
    center_small[0] = -5.0

    feats_large = center_large + rng3.standard_normal((N_large, D)).astype(np.float32) * 0.1
    feats_small = center_small + rng3.standard_normal((N_small, D)).astype(np.float32) * 0.1
    feats_c     = np.vstack([feats_large, feats_small])    # [130, 512]

    # actions / episode_index 只需满足数组形状（cluster_density 不使用它们）
    acts_c    = np.zeros((N_c, 14), dtype=np.float32)
    eps_c     = np.zeros(N_c, dtype=np.int64)
    pool_c    = np.arange(N_c, dtype=np.int64)

    synthetic_c = _MinimalBundle(features=feats_c, actions=acts_c, episode_index=eps_c)

    density_scores = cluster_density(synthetic_c, pool_c, k=2, seed=0)

    # 验收1：形状与 dtype
    assert density_scores.shape == (N_c,), f"形状异常：{density_scores.shape}"
    assert density_scores.dtype == np.float32, f"dtype 异常：{density_scores.dtype}"
    print(f"[OK] 形状={density_scores.shape}  dtype={density_scores.dtype}")

    # 验收2：无 NaN / Inf
    assert not np.any(np.isnan(density_scores)) and not np.any(np.isinf(density_scores))
    print("[OK] 无 NaN / Inf")

    # 验收3：分数值域 [0, 1]
    assert float(density_scores.min()) >= 0.0 and float(density_scores.max()) <= 1.0
    print(f"[OK] 值域 [{density_scores.min():.4f}, {density_scores.max():.4f}] in [0,1]")

    # 验收4：大簇均值 > 小簇均值（核心验收）
    large_mean = float(density_scores[:N_large].mean())
    small_mean = float(density_scores[N_large:].mean())
    print(f"[OK] 大簇（{N_large}帧）冗余分均值 = {large_mean:.4f}")
    print(f"[OK] 小簇（{N_small}帧）冗余分均值 = {small_mean:.4f}")
    assert large_mean > small_mean, (
        f"大簇冗余分({large_mean:.4f})应高于小簇({small_mean:.4f})"
    )
    print("[OK] 大簇冗余分显著高于小簇（cluster_density 信号区分度验证通过）")

    # 验收5：输出长度 == len(pool_idx)（契约检查）
    assert len(density_scores) == N_c
    print(f"[OK] 输出长度 {len(density_scores)} == pool_size {N_c}")

    print()
    print("=" * 65)
    print("P4T3 验收全部通过  [OK]")
    print("=" * 65)

    # ═════════════════════════════════════════════════════════════════════════
    # P4T4 验收：noise_score
    # 场景A：方向反转分量——正常单调段 vs 全维高频交替段
    # 场景B：jerk 异常分量——低 jerk 基线段 vs 少量 spike 帧
    # ═════════════════════════════════════════════════════════════════════════
    print()
    print("=" * 65)
    print("P4T4 验收自检：noise_score")
    print("=" * 65)

    rng4 = np.random.default_rng(99)

    # ─── 场景A：验证方向反转分量（reversal_weight=1.0）─────────────────────
    # 前 20 帧（正常段）：动作缓慢单调递增，无方向反转，reversal_rate=0
    # 后 20 帧（抖动段）：全 14 维逐帧符号翻转（±2），reversal_rate=1.0
    print("-- 场景A：方向反转分量 --")
    T_A = 40
    t_A = np.arange(T_A, dtype=np.float32)
    acts_A = np.zeros((T_A, 14), dtype=np.float32)
    acts_A[:20, :] = (t_A[:20, None] * 0.05)                     # 单调增，reversal=0
    acts_A[20:, :] = np.where(
        (t_A[20:, None].astype(int) % 2) == 0, 2.0, -2.0        # 全维交替，reversal=1.0
    ).astype(np.float32)

    eps_A      = np.zeros(T_A, dtype=np.int64)
    feats_A    = rng4.standard_normal((T_A, 512)).astype(np.float32) * 0.01
    bundle_A   = _MinimalBundle(features=feats_A, actions=acts_A, episode_index=eps_A)
    pool_A     = np.arange(T_A, dtype=np.int64)

    sc_A = noise_score(bundle_A, pool_A, jerk_quantile=0.95, reversal_weight=1.0)

    assert sc_A.shape == (T_A,) and sc_A.dtype == np.float32
    assert not np.any(np.isnan(sc_A)) and not np.any(np.isinf(sc_A))
    assert float(sc_A.min()) >= 0.0 and float(sc_A.max()) <= 1.0

    normal_A = float(sc_A[:20].mean())
    noisy_A  = float(sc_A[20:].mean())
    print(f"[OK] 正常段（帧0-19）均值 = {normal_A:.4f}")
    print(f"[OK] 抖动段（帧20-39）均值 = {noisy_A:.4f}")
    assert noisy_A > normal_A, (
        f"方向反转分量：抖动段({noisy_A:.4f})应高于正常段({normal_A:.4f})"
    )
    print("[OK] 抖动段（全维反转）噪声分显著高于单调段（reversal 分量有效）")

    # ─── 场景B：验证 jerk 异常分量（reversal_weight=0.0）──────────────────
    # 前 30 帧：线性匀速运动（jerk=0），作为分布主体
    # 后 3 帧：极大幅振荡（jerk 远超 95% 分位），spike 帧
    print()
    print("-- 场景B：jerk 异常分量 --")
    T_B = 33
    acts_B = np.zeros((T_B, 14), dtype=np.float32)
    t_B    = np.linspace(0, 1, 30, dtype=np.float32)
    acts_B[:30, 0] = t_B                                          # 匀速，jerk=0
    acts_B[30, 0]  =  50.0                                        # spike 1
    acts_B[31, 0]  = -50.0                                        # spike 2
    acts_B[32, 0]  =  50.0                                        # spike 3

    eps_B    = np.zeros(T_B, dtype=np.int64)
    feats_B  = rng4.standard_normal((T_B, 512)).astype(np.float32) * 0.01
    bundle_B = _MinimalBundle(features=feats_B, actions=acts_B, episode_index=eps_B)
    pool_B   = np.arange(T_B, dtype=np.int64)

    sc_B = noise_score(bundle_B, pool_B, jerk_quantile=0.80, reversal_weight=0.0)

    assert sc_B.shape == (T_B,) and sc_B.dtype == np.float32
    assert float(sc_B.min()) >= 0.0 and float(sc_B.max()) <= 1.0

    baseline_B = float(sc_B[:27].mean())   # 匀速段（前 27 帧），远离 spike
    spike_B    = float(sc_B[30:].mean())   # spike 帧（帧 30-32）
    print(f"[OK] 匀速段（帧0-26）均值 = {baseline_B:.4f}")
    print(f"[OK] spike 帧（帧30-32）均值 = {spike_B:.4f}")
    assert spike_B > baseline_B, (
        f"jerk 异常分量：spike 帧({spike_B:.4f})应高于匀速段({baseline_B:.4f})"
    )
    print("[OK] spike 帧 jerk 异常分显著高于匀速段（jerk 分量有效）")

    # ─── 场景C：episode 边界处理——跨界差分不得影响 ep 首帧 ───────────────
    print()
    print("-- 场景C：episode 边界置零 --")
    N_C  = 12
    # ep0（帧0-5）：高频抖动；ep1（帧6-11）：低 jerk 静止
    acts_C = np.zeros((N_C, 14), dtype=np.float32)
    t_C    = np.arange(N_C, dtype=np.float32)
    acts_C[:6, 0]  = np.where(t_C[:6] % 2 == 0,  2.0, -2.0)  # ep0 抖动
    acts_C[6:, 0]  = t_C[6:] * 0.001                           # ep1 静止
    eps_C = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=np.int64)
    feats_C  = rng4.standard_normal((N_C, 512)).astype(np.float32) * 0.01
    bundle_C = _MinimalBundle(features=feats_C, actions=acts_C, episode_index=eps_C)

    sc_C = noise_score(bundle_C, np.arange(N_C, dtype=np.int64),
                       jerk_quantile=0.95, reversal_weight=1.0)

    # ep1 首帧（全局帧 6）不应因 ep0 的抖动而产生跨界噪声分
    assert sc_C[6] == 0.0, (
        f"ep1 首帧（跨界）noise_score 应为 0，实际 {sc_C[6]:.4f}"
    )
    print(f"[OK] ep1 首帧（帧6）noise_score = {sc_C[6]:.4f}（跨界边界正确置零）")
    # ep0 内的抖动帧应有非零分数（帧 2 起有 reversal）
    ep0_interior = sc_C[2:6].mean()
    assert ep0_interior > 0.0, "ep0 内帧噪声分不应全零"
    print(f"[OK] ep0 内帧（帧2-5）均值 = {ep0_interior:.4f}（抖动帧有噪声分）")

    print()
    print("=" * 65)
    print("P4T4 验收全部通过  [OK]")
    print("=" * 65)
