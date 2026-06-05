"""tests/test_signals.py: 四个脑启发信号的单元测试（P4T5）。

覆盖验收标准：
  - 输出形状严格 == len(pool_idx)（DR3 前置条件）
  - 输出 dtype == float32，值域 [0, 1]
  - 无 NaN / Inf
  - episode 边界处差分置零（各 episode 首帧 score == 0.0，
    且跨 episode 的差分不污染下一 episode 的首帧）
  - 功能正确性：信号能区分"高信息量"与"低信息量"合成序列

运行::

    pytest tests/test_signals.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

from bcvla.data.cache import FeatureBundle
from bcvla.selection.signals import (
    cluster_density,
    keyframe_score,
    noise_score,
    surprise_score,
)


# ══════════════════════ 合成数据构造工具 ══════════════════════════════════════


def make_bundle(
    features: np.ndarray,
    actions: np.ndarray,
    episode_index: np.ndarray,
) -> FeatureBundle:
    """构造用于测试的最小 FeatureBundle。

    除 features / actions / episode_index 以外的字段（states / frame_index /
    lang_feat / meta）均填充合法占位值，不参与信号计算。
    """
    N = len(features)
    return FeatureBundle(
        features=features.astype(np.float32),
        actions=actions.astype(np.float32),
        states=np.zeros((N, 14), dtype=np.float32),
        episode_index=episode_index.astype(np.int64),
        frame_index=np.arange(N, dtype=np.int64),
        lang_feat=np.zeros(512, dtype=np.float32),
        meta={},
    )


def _rand_features(rng: np.random.Generator, N: int, scale: float = 1.0) -> np.ndarray:
    """构造 [N, 512] float32 随机视觉特征。"""
    return (rng.standard_normal((N, 512)) * scale).astype(np.float32)


def _rand_actions(rng: np.random.Generator, N: int, scale: float = 1.0) -> np.ndarray:
    """构造 [N, 14] float32 随机动作序列。"""
    return (rng.standard_normal((N, 14)) * scale).astype(np.float32)


# ══════════════════════ surprise_score 测试 ═══════════════════════════════════


class TestSurpriseScore:
    """surprise_score：预测编码时序冗余信号的单元测试。

    验收场景：
    A. 形状 / dtype / NaN / 值域
    B. pool_idx 是子集时输出长度 == len(pool_idx)
    C. 功能性：静止段分数显著低于剧变段（信号区分度）
    D. 单 episode 首帧分数 == 0.0
    E. 多 episode 时各 episode 首帧分数均 == 0.0（跨界置零）
    F. 大扰动序列中，episode 内部帧（非首帧）有非零分数
    """

    @pytest.fixture
    def single_ep_bundle(self):
        """单 episode 50 帧：前 25 帧视觉/动作静止，后 25 帧剧变。"""
        rng = np.random.default_rng(0)
        N_half = 25
        N = N_half * 2

        # 静止段：以基准特征为基础加极小噪声（帧间余弦距离接近 0）
        base_feat = rng.standard_normal(512).astype(np.float32)
        feats_still = base_feat + _rand_features(rng, N_half, scale=0.01)
        feats_move = _rand_features(rng, N_half, scale=1.0)   # 完全随机：大余弦距离

        acts_still = _rand_actions(rng, N_half, scale=0.01)   # 极小动作变化
        acts_move = _rand_actions(rng, N_half, scale=5.0)     # 大幅动作变化

        features = np.vstack([feats_still, feats_move])       # [50, 512]
        actions = np.vstack([acts_still, acts_move])          # [50, 14]
        ep_idx = np.zeros(N, dtype=np.int64)

        return make_bundle(features, actions, ep_idx), N

    @pytest.fixture
    def multi_ep_bundle(self):
        """两个 episode（各 5 帧），所有帧特征与动作大幅扰动。"""
        rng = np.random.default_rng(1)
        N = 10
        features = _rand_features(rng, N, scale=10.0)
        actions = _rand_actions(rng, N, scale=10.0)
        ep_idx = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int64)
        return make_bundle(features, actions, ep_idx)

    # ── 场景A：基础契约 ──────────────────────────────────────────────────────

    def test_output_shape_full_pool(self, single_ep_bundle):
        """全量 pool：输出形状 == (N,)。"""
        bundle, N = single_ep_bundle
        pool_idx = np.arange(N, dtype=np.int64)
        scores = surprise_score(bundle, pool_idx)
        assert scores.shape == (N,), f"期望形状 ({N},)，实际 {scores.shape}"

    def test_output_dtype(self, single_ep_bundle):
        """输出 dtype 为 float32。"""
        bundle, N = single_ep_bundle
        scores = surprise_score(bundle, np.arange(N, dtype=np.int64))
        assert scores.dtype == np.float32

    def test_no_nan_inf(self, single_ep_bundle):
        """输出不含 NaN 或 Inf。"""
        bundle, N = single_ep_bundle
        scores = surprise_score(bundle, np.arange(N, dtype=np.int64))
        assert not np.any(np.isnan(scores)), "输出含 NaN"
        assert not np.any(np.isinf(scores)), "输出含 Inf"

    def test_range_zero_to_one(self, single_ep_bundle):
        """输出值域 [0, 1]（min-max 归一化后保证）。"""
        bundle, N = single_ep_bundle
        scores = surprise_score(bundle, np.arange(N, dtype=np.int64))
        assert float(scores.min()) >= 0.0
        assert float(scores.max()) <= 1.0 + 1e-6

    # ── 场景B：pool_idx 子集 ─────────────────────────────────────────────────

    def test_output_shape_subset_pool(self, single_ep_bundle):
        """pool_idx 是全集子集时，输出形状严格 == len(pool_idx)。"""
        bundle, N = single_ep_bundle
        pool_idx = np.arange(5, 20, dtype=np.int64)   # 仅 15 帧
        scores = surprise_score(bundle, pool_idx)
        assert scores.shape == (len(pool_idx),), (
            f"期望 ({len(pool_idx)},)，实际 {scores.shape}"
        )

    # ── 场景C：功能性验证 ────────────────────────────────────────────────────

    def test_static_lower_than_dynamic(self, single_ep_bundle):
        """静止段 surprise 均值应显著低于剧变段（< 50% 倍数关系）。"""
        bundle, N = single_ep_bundle
        scores = surprise_score(bundle, np.arange(N, dtype=np.int64), alpha=0.5)
        still_mean = float(scores[:25].mean())
        move_mean = float(scores[25:].mean())
        assert still_mean < move_mean * 0.5, (
            f"静止段 ({still_mean:.4f}) 应低于剧变段 ({move_mean:.4f}) 的 50%；"
            "surprise 信号区分度验收失败"
        )

    # ── 场景D：单 episode 首帧置零 ──────────────────────────────────────────

    def test_first_frame_is_zero(self, single_ep_bundle):
        """单 episode 首帧（帧 0）无前驱，surprise_score 应为 0.0。"""
        bundle, N = single_ep_bundle
        scores = surprise_score(bundle, np.arange(N, dtype=np.int64))
        assert scores[0] == 0.0, f"episode 首帧分数应为 0.0，实际 {scores[0]}"

    # ── 场景E：多 episode 跨界置零 ──────────────────────────────────────────

    def test_multi_ep_first_frames_zero(self, multi_ep_bundle):
        """各 episode 首帧（帧 0 和帧 5）分数均应为 0.0（跨界差分置零）。"""
        bundle = multi_ep_bundle
        N = len(bundle.episode_index)
        scores = surprise_score(bundle, np.arange(N, dtype=np.int64))
        assert scores[0] == 0.0, f"ep0 首帧应为 0.0，实际 {scores[0]}"
        assert scores[5] == 0.0, f"ep1 首帧应为 0.0，实际 {scores[5]}"

    # ── 场景F：内部帧非零 ────────────────────────────────────────────────────

    def test_interior_frames_nonzero_under_large_perturbation(self, multi_ep_bundle):
        """大扰动序列中，episode 内部帧（非首帧）应有非零 surprise 分数。"""
        bundle = multi_ep_bundle
        N = len(bundle.episode_index)
        scores = surprise_score(bundle, np.arange(N, dtype=np.int64))
        ep0_interior = float(scores[1:5].mean())
        ep1_interior = float(scores[6:10].mean())
        assert ep0_interior > 0.0, "ep0 内部帧均值为 0（大扰动下不合理）"
        assert ep1_interior > 0.0, "ep1 内部帧均值为 0（大扰动下不合理）"


# ══════════════════════ keyframe_score 测试 ════════════════════════════════════


class TestKeyframeScore:
    """keyframe_score：RAS 关键帧信号（夹爪翻转 + jerk）的单元测试。

    验收场景：
    A. 形状 / dtype / NaN / 值域
    B. pool_idx 是子集时输出长度 == len(pool_idx)
    C. 功能性：翻转帧附近分数 > 稳定中段（flip 信号区分度）
    D. 跨 episode 边界的夹爪翻转不污染 ep1 首帧（window=0, beta=1.0）
    """

    @pytest.fixture
    def gripper_flip_bundle(self):
        """单 episode 30 帧：帧 10 和帧 20 各有一次夹爪状态翻转。

        帧 0-9：夹爪值 0.05（关闭）
        帧 10-19：夹爪值 0.60（打开，帧 10 处翻转 Δ=0.55 > 0.08）
        帧 20-29：夹爪值 0.10（半关，帧 20 处翻转 Δ=0.50 > 0.08）
        """
        rng = np.random.default_rng(42)
        T = 30
        acts = np.zeros((T, 14), dtype=np.float32)
        gripper_col = 13  # 右夹爪（14 维第 13 列，0-based）

        for i in range(T):
            if i < 10:
                acts[i, gripper_col] = 0.05
            elif i < 20:
                acts[i, gripper_col] = 0.60
            else:
                acts[i, gripper_col] = 0.10

        ep_idx = np.zeros(T, dtype=np.int64)
        features = _rand_features(rng, T, scale=0.01)
        return make_bundle(features, acts, ep_idx), T, gripper_col

    @pytest.fixture
    def cross_ep_flip_bundle(self):
        """跨 episode 翻转：ep0 末帧夹爪=0.05，ep1 首帧夹爪=0.60，翻转 Δ=0.55。

        翻转横跨 episode 边界，ep1 首帧不应因此获得非零 flip_score。
        """
        rng = np.random.default_rng(10)
        N = 12
        acts = np.zeros((N, 14), dtype=np.float32)
        gripper_col = 13
        acts[:6, gripper_col] = 0.05   # ep0 全段关闭
        acts[6:, gripper_col] = 0.60   # ep1 全段打开（与 ep0 末帧差值 0.55）
        ep_idx = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=np.int64)
        features = _rand_features(rng, N, scale=0.01)
        return make_bundle(features, acts, ep_idx), N, gripper_col

    # ── 场景A：基础契约 ──────────────────────────────────────────────────────

    def test_output_shape_full_pool(self, gripper_flip_bundle):
        bundle, T, _ = gripper_flip_bundle
        scores = keyframe_score(bundle, np.arange(T, dtype=np.int64))
        assert scores.shape == (T,)

    def test_output_dtype(self, gripper_flip_bundle):
        bundle, T, _ = gripper_flip_bundle
        scores = keyframe_score(bundle, np.arange(T, dtype=np.int64))
        assert scores.dtype == np.float32

    def test_no_nan_inf(self, gripper_flip_bundle):
        bundle, T, _ = gripper_flip_bundle
        scores = keyframe_score(bundle, np.arange(T, dtype=np.int64))
        assert not np.any(np.isnan(scores)), "输出含 NaN"
        assert not np.any(np.isinf(scores)), "输出含 Inf"

    def test_range_zero_to_one(self, gripper_flip_bundle):
        bundle, T, _ = gripper_flip_bundle
        scores = keyframe_score(bundle, np.arange(T, dtype=np.int64))
        assert float(scores.min()) >= 0.0
        assert float(scores.max()) <= 1.0 + 1e-6

    # ── 场景B：pool_idx 子集 ─────────────────────────────────────────────────

    def test_output_shape_subset_pool(self, gripper_flip_bundle):
        """pool_idx 是稀疏子集时，输出形状严格 == len(pool_idx)。"""
        bundle, T, _ = gripper_flip_bundle
        pool_idx = np.array([0, 5, 10, 15, 20, 25], dtype=np.int64)
        scores = keyframe_score(bundle, pool_idx)
        assert scores.shape == (len(pool_idx),)

    # ── 场景C：功能性验证 ────────────────────────────────────────────────────

    def test_flip_region_higher_than_stable(self, gripper_flip_bundle):
        """翻转帧附近（window=3）均值应高于两次翻转之间的稳定中段。

        翻转帧10前后窗口：帧7-13；翻转帧20前后窗口：帧17-23；
        稳定中段：帧14-16（夹爪稳定，远离两次翻转）。
        """
        bundle, T, gripper_col = gripper_flip_bundle
        scores = keyframe_score(
            bundle,
            np.arange(T, dtype=np.int64),
            gripper_idx=gripper_col,
            gripper_threshold=0.08,
            window=3,
            beta=0.5,
        )
        flip_10 = float(scores[7:14].mean())    # 翻转帧 10 ±3
        flip_20 = float(scores[17:24].mean())   # 翻转帧 20 ±3
        stable = float(scores[14:17].mean())    # 稳定中段（帧 14-16）

        assert flip_10 > stable, (
            f"翻转帧10附近 ({flip_10:.4f}) 应高于稳定中段 ({stable:.4f})"
        )
        assert flip_20 > stable, (
            f"翻转帧20附近 ({flip_20:.4f}) 应高于稳定中段 ({stable:.4f})"
        )

    # ── 场景D：跨 episode 边界置零 ──────────────────────────────────────────

    def test_cross_episode_flip_suppressed(self, cross_ep_flip_bundle):
        """跨 episode 边界的夹爪翻转不应污染 ep1 首帧。

        配置 window=0（只检测翻转帧本身）、beta=1.0（纯翻转分量），
        以隔离 jerk 分量的干扰。ep1 首帧（全局帧 6）flip_score 应为 0.0。
        """
        bundle, N, gripper_col = cross_ep_flip_bundle
        scores = keyframe_score(
            bundle,
            np.arange(N, dtype=np.int64),
            gripper_idx=gripper_col,
            gripper_threshold=0.08,
            window=0,    # 不扩展窗口
            beta=1.0,    # 纯翻转分量（排除 jerk 影响）
        )
        assert scores[6] == 0.0, (
            f"ep1 首帧（跨界翻转）flip_score 应为 0.0，实际 {scores[6]:.4f}"
        )


# ══════════════════════ cluster_density 测试 ══════════════════════════════════


class TestClusterDensity:
    """cluster_density：分布冗余聚类信号的单元测试。

    验收场景：
    A. 形状 / dtype / NaN / 值域
    B. pool_idx 是子集时输出长度 == len(pool_idx)
    C. 功能性：大簇帧冗余分均值 > 小簇帧（信号区分度）
    """

    @pytest.fixture
    def two_cluster_bundle(self):
        """120 帧大簇 + 10 帧小簇，两中心相距 10 >> 簇内方差，k=2 可完美分开。

        大簇中心：feature[0] = +5.0（σ=0.1 噪声）
        小簇中心：feature[0] = −5.0（σ=0.1 噪声）
        """
        rng = np.random.default_rng(7)
        D = 512
        N_large, N_small = 120, 10
        N = N_large + N_small

        center_large = np.zeros(D, dtype=np.float32)
        center_large[0] = 5.0
        center_small = np.zeros(D, dtype=np.float32)
        center_small[0] = -5.0

        feats = np.vstack([
            center_large + _rand_features(rng, N_large, scale=0.1),
            center_small + _rand_features(rng, N_small, scale=0.1),
        ])  # [130, 512]
        acts = np.zeros((N, 14), dtype=np.float32)
        ep_idx = np.zeros(N, dtype=np.int64)

        return make_bundle(feats, acts, ep_idx), N_large, N_small

    # ── 场景A：基础契约 ──────────────────────────────────────────────────────

    def test_output_shape_full_pool(self, two_cluster_bundle):
        bundle, N_large, N_small = two_cluster_bundle
        N = N_large + N_small
        scores = cluster_density(bundle, np.arange(N, dtype=np.int64), k=2, seed=0)
        assert scores.shape == (N,)

    def test_output_dtype(self, two_cluster_bundle):
        bundle, N_large, N_small = two_cluster_bundle
        N = N_large + N_small
        scores = cluster_density(bundle, np.arange(N, dtype=np.int64), k=2, seed=0)
        assert scores.dtype == np.float32

    def test_no_nan_inf(self, two_cluster_bundle):
        bundle, N_large, N_small = two_cluster_bundle
        N = N_large + N_small
        scores = cluster_density(bundle, np.arange(N, dtype=np.int64), k=2, seed=0)
        assert not np.any(np.isnan(scores)), "输出含 NaN"
        assert not np.any(np.isinf(scores)), "输出含 Inf"

    def test_range_zero_to_one(self, two_cluster_bundle):
        bundle, N_large, N_small = two_cluster_bundle
        N = N_large + N_small
        scores = cluster_density(bundle, np.arange(N, dtype=np.int64), k=2, seed=0)
        assert float(scores.min()) >= 0.0
        assert float(scores.max()) <= 1.0 + 1e-6

    # ── 场景B：pool_idx 子集 ─────────────────────────────────────────────────

    def test_output_shape_subset_pool(self, two_cluster_bundle):
        """只取大簇前 50 帧作为 pool，输出长度应严格 == 50。"""
        bundle, N_large, N_small = two_cluster_bundle
        pool_idx = np.arange(50, dtype=np.int64)   # 仅大簇的前 50 帧
        scores = cluster_density(bundle, pool_idx, k=2, seed=0)
        assert scores.shape == (len(pool_idx),), (
            f"期望 ({len(pool_idx)},)，实际 {scores.shape}"
        )

    # ── 场景C：功能性验证 ────────────────────────────────────────────────────

    def test_large_cluster_higher_redundancy(self, two_cluster_bundle):
        """大簇帧的冗余分均值应显著高于小簇帧。

        大簇（120 帧）：簇规模因子大（120/130）且聚集紧密 → 高冗余分
        小簇（10 帧）：簇规模因子小（10/130）且分布稀疏 → 低冗余分
        """
        bundle, N_large, N_small = two_cluster_bundle
        N = N_large + N_small
        scores = cluster_density(bundle, np.arange(N, dtype=np.int64), k=2, seed=0)

        large_mean = float(scores[:N_large].mean())
        small_mean = float(scores[N_large:].mean())

        assert large_mean > small_mean, (
            f"大簇冗余分均值 ({large_mean:.4f}) 应高于小簇 ({small_mean:.4f})；"
            "cluster_density 信号区分度验收失败"
        )


# ══════════════════════ noise_score 测试 ══════════════════════════════════════


class TestNoiseScore:
    """noise_score：次优噪声信号（方向反转 + 异常 jerk）的单元测试。

    验收场景：
    A. 形状 / dtype / NaN / 值域
    B. pool_idx 是子集时输出长度 == len(pool_idx)
    C. 功能性（reversal 分量）：全维高频反转段均值 > 单调段
    D. 功能性（jerk 分量）：spike 帧均值 > 匀速段
    E. 跨 episode 边界：ep1 首帧 noise_score == 0.0
    F. ep0 内部抖动帧有非零 noise_score（reversal 信号有效）
    """

    @pytest.fixture
    def reversal_bundle(self):
        """单 episode 40 帧：前 20 帧单调递增，后 20 帧全 14 维高频方向反转。

        后 20 帧 acts[i, :] = ±2.0 交替 → 全维 reversal_rate = 1.0
        前 20 帧 acts[i, :] = i * 0.05 → 方向不变，reversal_rate = 0.0
        """
        rng = np.random.default_rng(99)
        T = 40
        t = np.arange(T, dtype=np.float32)
        acts = np.zeros((T, 14), dtype=np.float32)
        acts[:20, :] = t[:20, None] * 0.05             # 单调：reversal=0
        for i in range(20, T):
            acts[i, :] = 2.0 if i % 2 == 0 else -2.0  # 全维交替：reversal=1.0

        ep_idx = np.zeros(T, dtype=np.int64)
        features = _rand_features(rng, T, scale=0.01)
        return make_bundle(features, acts, ep_idx), T

    @pytest.fixture
    def jerk_spike_bundle(self):
        """单 episode 33 帧：前 30 帧匀速（jerk≈0），后 3 帧极端 spike（jerk>>0）。

        acts[:30, 0]  = linspace(0, 1, 30)  匀速 → 三阶差分≈0
        acts[30:, 0]  = ±50 交替          → 三阶差分极大（jerk >> 95% 分位）
        使用 jerk_quantile=0.80 确保 spike 超出阈值。
        """
        rng = np.random.default_rng(88)
        T = 33
        acts = np.zeros((T, 14), dtype=np.float32)
        t = np.linspace(0, 1, 30, dtype=np.float32)
        acts[:30, 0] = t       # 匀速
        acts[30, 0] = 50.0     # spike 1
        acts[31, 0] = -50.0    # spike 2
        acts[32, 0] = 50.0     # spike 3

        ep_idx = np.zeros(T, dtype=np.int64)
        features = _rand_features(rng, T, scale=0.01)
        return make_bundle(features, acts, ep_idx), T

    @pytest.fixture
    def cross_ep_bundle(self):
        """两个 episode：ep0（6 帧）高频抖动；ep1（6 帧）静止。

        验证目标：ep1 首帧（全局帧 6）noise_score 应为 0.0，
        ep0 内部抖动帧（帧 2-5）应有非零 noise_score。
        """
        rng = np.random.default_rng(77)
        N = 12
        acts = np.zeros((N, 14), dtype=np.float32)
        t = np.arange(N, dtype=np.float32)
        # ep0（帧 0-5）：全维高频抖动
        acts[:6, 0] = np.where(t[:6] % 2 == 0, 2.0, -2.0)
        # ep1（帧 6-11）：静止渐进
        acts[6:, 0] = t[6:] * 0.001
        ep_idx = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=np.int64)
        features = _rand_features(rng, N, scale=0.01)
        return make_bundle(features, acts, ep_idx)

    # ── 场景A：基础契约 ──────────────────────────────────────────────────────

    def test_output_shape_full_pool(self, reversal_bundle):
        bundle, T = reversal_bundle
        scores = noise_score(bundle, np.arange(T, dtype=np.int64))
        assert scores.shape == (T,)

    def test_output_dtype(self, reversal_bundle):
        bundle, T = reversal_bundle
        scores = noise_score(bundle, np.arange(T, dtype=np.int64))
        assert scores.dtype == np.float32

    def test_no_nan_inf(self, reversal_bundle):
        bundle, T = reversal_bundle
        scores = noise_score(bundle, np.arange(T, dtype=np.int64))
        assert not np.any(np.isnan(scores)), "输出含 NaN"
        assert not np.any(np.isinf(scores)), "输出含 Inf"

    def test_range_zero_to_one(self, reversal_bundle):
        bundle, T = reversal_bundle
        scores = noise_score(bundle, np.arange(T, dtype=np.int64))
        assert float(scores.min()) >= 0.0
        assert float(scores.max()) <= 1.0 + 1e-6

    # ── 场景B：pool_idx 子集 ─────────────────────────────────────────────────

    def test_output_shape_subset_pool(self, reversal_bundle):
        """pool_idx 是子集时，输出形状严格 == len(pool_idx)。"""
        bundle, T = reversal_bundle
        pool_idx = np.arange(10, 30, dtype=np.int64)   # 20 帧子集
        scores = noise_score(bundle, pool_idx)
        assert scores.shape == (len(pool_idx),)

    # ── 场景C：reversal 分量功能性 ───────────────────────────────────────────

    def test_reversal_signal_functional(self, reversal_bundle):
        """reversal_weight=1.0（纯方向反转分量）：抖动段均值应显著高于单调段。

        前 20 帧方向恒定（单调），后 20 帧全 14 维逐帧翻转（reversal_rate=1.0）。
        """
        bundle, T = reversal_bundle
        scores = noise_score(
            bundle,
            np.arange(T, dtype=np.int64),
            reversal_weight=1.0,
            jerk_quantile=0.95,
        )
        normal_mean = float(scores[:20].mean())
        noisy_mean = float(scores[20:].mean())
        assert noisy_mean > normal_mean, (
            f"抖动段 ({noisy_mean:.4f}) 应高于单调段 ({normal_mean:.4f})；"
            "reversal 分量信号区分度验收失败"
        )

    # ── 场景D：jerk 分量功能性 ──────────────────────────────────────────────

    def test_jerk_anomaly_signal_functional(self, jerk_spike_bundle):
        """reversal_weight=0.0（纯 jerk 异常分量）：spike 帧均值应显著高于匀速段。

        匀速段（帧 0-26，远离 spike）jerk ≈ 0；spike 帧（帧 30-32）jerk >> 分位阈值。
        使用 jerk_quantile=0.80 使 80% 分位阈值低于 spike 的 jerk 值。
        """
        bundle, T = jerk_spike_bundle
        scores = noise_score(
            bundle,
            np.arange(T, dtype=np.int64),
            reversal_weight=0.0,
            jerk_quantile=0.80,
        )
        baseline_mean = float(scores[:27].mean())   # 匀速段（前 27 帧，远离 spike）
        spike_mean = float(scores[30:].mean())      # spike 帧（帧 30-32）
        assert spike_mean > baseline_mean, (
            f"spike 帧 ({spike_mean:.4f}) 应高于匀速段 ({baseline_mean:.4f})；"
            "jerk 异常分量信号区分度验收失败"
        )

    # ── 场景E：跨 episode 边界置零 ──────────────────────────────────────────

    def test_cross_episode_first_frame_zero(self, cross_ep_bundle):
        """ep1 首帧（全局帧 6）noise_score 应为 0.0（跨界差分不污染）。

        ep0 是高频抖动段，ep1 首帧不应因 ep0 的反转行为而获得非零噪声分。
        """
        bundle = cross_ep_bundle
        N = len(bundle.episode_index)
        scores = noise_score(
            bundle,
            np.arange(N, dtype=np.int64),
            reversal_weight=1.0,
        )
        assert scores[6] == 0.0, (
            f"ep1 首帧（跨界）noise_score 应为 0.0，实际 {scores[6]:.4f}"
        )

    # ── 场景F：ep0 内部帧非零 ────────────────────────────────────────────────

    def test_ep0_interior_nonzero(self, cross_ep_bundle):
        """ep0 内部的高频抖动帧（帧 2-5）应有非零 noise_score。

        reversal 信号从第 2 帧起（需要 d1[t] 和 d1[t-1]），帧 0-1 为 0 属正常。
        """
        bundle = cross_ep_bundle
        N = len(bundle.episode_index)
        scores = noise_score(
            bundle,
            np.arange(N, dtype=np.int64),
            reversal_weight=1.0,
        )
        ep0_interior_mean = float(scores[2:6].mean())  # 帧 2-5（reversal 计算起点）
        assert ep0_interior_mean > 0.0, (
            f"ep0 内部抖动帧（帧2-5）均值 {ep0_interior_mean:.4f} 不应为零；"
            "reversal 信号在 episode 内应正常生效"
        )
