"""tests/test_sampling.py: stratified_sample_by_cluster 和 coverage_sample 的单元测试（P5T1）。

覆盖验收标准：
  - 输出长度严格 == budget（DR3）
  - 输出元素 ∈ [0, P-1]，且无重复
  - 每个非空簇都有样本被选中（stratified_sample_by_cluster 覆盖度保证）
  - 每个分层都有样本被选中（coverage_sample 覆盖度保证，budget >= n_strata）
  - 高分帧被优先选中（功能性验证）
  - 边界情况：极小 budget、大 n_strata、簇内样本不足兜底

运行::

    pytest tests/test_sampling.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

from bcvla.selection.sampling import coverage_sample, stratified_sample_by_cluster


# ══════════════════════ 辅助工具 ══════════════════════════════════════════════


def _make_scores(P: int, seed: int = 0) -> np.ndarray:
    """生成 [P] float32 随机分数，值域 [0, 1]。"""
    rng = np.random.default_rng(seed)
    return rng.random(P).astype(np.float32)


def _make_uniform_scores(P: int) -> np.ndarray:
    """生成 [P] float32 均匀递增分数（0, 1/(P-1), 2/(P-1), ..., 1）。"""
    return np.linspace(0.0, 1.0, P, dtype=np.float32)


def _make_labels(P: int, k: int, seed: int = 0) -> np.ndarray:
    """生成 [P] int64 均匀分配的聚类标签（确保每簇非空）。"""
    labels = np.empty(P, dtype=np.int64)
    for i in range(P):
        labels[i] = i % k
    return labels


def _assert_valid(result: np.ndarray, budget: int, P: int) -> None:
    """断言输出满足 DR3 硬性约束：长度、范围、无重复。"""
    assert result.shape == (budget,), (
        f"输出形状 {result.shape} ≠ ({budget},)（DR3 违反）"
    )
    assert result.dtype == np.int64, f"dtype 应为 int64，实际 {result.dtype}"
    assert int(result.min()) >= 0 and int(result.max()) < P, (
        f"输出索引越界：[{result.min()}, {result.max()}]，pool 范围 [0, {P-1}]"
    )
    assert len(np.unique(result)) == budget, (
        f"输出含重复索引：unique={len(np.unique(result))} ≠ budget={budget}"
    )


# ══════════════════════ stratified_sample_by_cluster 测试 ═════════════════════


class TestStratifiedSampleByCluster:
    """stratified_sample_by_cluster 的形状、覆盖度、功能性和边界测试。

    验收场景：
    A. DR3 契约：长度 == budget，索引 ∈ [0, P-1]，无重复
    B. 每个非空簇都有 >= 1 帧被选中（覆盖度保证）
    C. 高分帧被优先选中（功能性验证：高分簇平均排名 > 低分簇）
    D. budget == k 极小值：每簇恰好 1 帧
    E. 不均匀分布（大簇 + 小簇）：大簇相对采样率低于小簇
    F. 单一大簇（k=1）：直接取最高分 budget 帧
    """

    @pytest.fixture
    def uniform_setup(self):
        """均匀 5 簇，每簇 20 帧，budget=25（每簇各 5 帧）。"""
        P, k, budget = 100, 5, 25
        scores = _make_uniform_scores(P)    # 0..1 均匀递增
        labels = _make_labels(P, k)         # 0,1,2,3,4,0,1,2,...（均匀分配）
        return scores, labels, k, budget, P

    @pytest.fixture
    def skewed_setup(self):
        """不均匀 2 簇：大簇 80 帧，小簇 20 帧；budget=20。"""
        P = 100
        k = 2
        budget = 20
        scores = _make_scores(P, seed=1)
        labels = np.zeros(P, dtype=np.int64)
        labels[80:] = 1  # 簇 0：80 帧，簇 1：20 帧
        return scores, labels, k, budget, P

    # ── 场景A：DR3 契约 ─────────────────────────────────────────────────────

    def test_output_length_equals_budget(self, uniform_setup):
        """输出长度严格 == budget（DR3 最重要约束）。"""
        scores, labels, k, budget, P = uniform_setup
        result = stratified_sample_by_cluster(scores, labels, k, budget)
        assert len(result) == budget

    def test_output_dtype_and_range(self, uniform_setup):
        """输出 dtype == int64，所有索引 ∈ [0, P-1]。"""
        scores, labels, k, budget, P = uniform_setup
        result = stratified_sample_by_cluster(scores, labels, k, budget)
        _assert_valid(result, budget, P)

    def test_no_duplicate_indices(self, uniform_setup):
        """输出无重复索引。"""
        scores, labels, k, budget, P = uniform_setup
        result = stratified_sample_by_cluster(scores, labels, k, budget)
        assert len(np.unique(result)) == budget

    def test_indices_are_subset_of_pool(self, uniform_setup):
        """所有输出索引属于 [0, P-1]（pool 有效范围）。"""
        scores, labels, k, budget, P = uniform_setup
        result = stratified_sample_by_cluster(scores, labels, k, budget)
        assert int(result.min()) >= 0
        assert int(result.max()) < P

    # ── 场景B：每个非空簇都有代表 ──────────────────────────────────────────

    def test_each_cluster_represented(self, uniform_setup):
        """每个非空簇（0..4）至少有 1 帧被选中（覆盖度保证）。"""
        scores, labels, k, budget, P = uniform_setup
        result = stratified_sample_by_cluster(scores, labels, k, budget)
        selected_labels = labels[result]    # 被选中帧的簇标签
        for c in range(k):
            assert (selected_labels == c).any(), (
                f"簇 {c} 无任何帧被选中（覆盖度违反）"
            )

    def test_skewed_all_clusters_represented(self, skewed_setup):
        """不均匀分布（大/小簇）时，两个簇均有代表。"""
        scores, labels, k, budget, P = skewed_setup
        result = stratified_sample_by_cluster(scores, labels, k, budget)
        selected_labels = labels[result]
        assert (selected_labels == 0).any(), "大簇（簇0）无代表"
        assert (selected_labels == 1).any(), "小簇（簇1）无代表"

    # ── 场景C：高分帧优先 ────────────────────────────────────────────────────

    def test_high_score_frames_preferred_within_cluster(self):
        """簇内高分帧优先于低分帧被选中。

        构造 1 个簇（k=1）、P=20 帧，scores 从 0 到 1 递增。
        budget=5 时，应选中分数最高的 5 帧（global 位置 15-19）。
        """
        P = 20
        k = 1
        budget = 5
        scores = _make_uniform_scores(P)            # 位置 i → 分数 i/(P-1)
        labels = np.zeros(P, dtype=np.int64)        # 全属于簇 0

        result = stratified_sample_by_cluster(scores, labels, k, budget)
        selected_scores = scores[result]

        # 选中的 5 帧分数均值应高于剩余帧
        unselected = np.array([i for i in range(P) if i not in set(result.tolist())])
        assert float(selected_scores.mean()) > float(scores[unselected].mean()), (
            f"选中帧均分 ({selected_scores.mean():.4f}) 应高于未选中帧 ({scores[unselected].mean():.4f})"
        )

    # ── 场景D：budget == k 极小值 ────────────────────────────────────────────

    def test_budget_equals_k_one_per_cluster(self):
        """budget == k 时，每个非空簇恰好分到 1 帧配额（cluster_quota 均匀分配）。"""
        P = 50
        k = 5
        budget = 5    # == k
        scores = _make_scores(P, seed=3)
        labels = _make_labels(P, k)

        result = stratified_sample_by_cluster(scores, labels, k, budget)
        _assert_valid(result, budget, P)

        # 每个簇都应有代表
        selected_labels = labels[result]
        for c in range(k):
            assert (selected_labels == c).any(), f"簇 {c} 无代表（budget==k 场景）"

    # ── 场景E：大簇相对采样率低于小簇 ──────────────────────────────────────

    def test_large_cluster_lower_sampling_rate(self, skewed_setup):
        """大簇（80 帧）的相对采样率 < 小簇（20 帧）。

        "大簇少取"的核心语义：大簇帧数多，配额/帧数（采样率）应低于小簇。
        """
        scores, labels, k, budget, P = skewed_setup
        result = stratified_sample_by_cluster(scores, labels, k, budget)

        selected_labels = labels[result]
        n_large = int((selected_labels == 0).sum())   # 大簇（80帧）被选数
        n_small = int((selected_labels == 1).sum())   # 小簇（20帧）被选数

        rate_large = n_large / 80.0                   # 大簇采样率
        rate_small = n_small / 20.0                   # 小簇采样率
        assert rate_large < rate_small, (
            f"大簇采样率 ({rate_large:.3f}) 应低于小簇 ({rate_small:.3f})；"
            "\"大簇少取\"语义验证失败"
        )

    # ── 场景F：k=1 单簇退化情况 ─────────────────────────────────────────────

    def test_single_cluster_k1(self):
        """k=1 时退化为"从 pool 取高分帧"，结果长度 == budget。"""
        P = 100
        k = 1
        budget = 30
        scores = _make_scores(P, seed=5)
        labels = np.zeros(P, dtype=np.int64)

        result = stratified_sample_by_cluster(scores, labels, k, budget)
        _assert_valid(result, budget, P)

    # ── 边界：budget > P 应抛出异常 ─────────────────────────────────────────

    def test_budget_exceeds_pool_raises(self):
        """budget > P 时抛出 ValueError。"""
        P = 10
        scores = np.ones(P, dtype=np.float32)
        labels = np.zeros(P, dtype=np.int64)
        with pytest.raises(ValueError, match="budget"):
            stratified_sample_by_cluster(scores, labels, k=1, budget=P + 1)


# ══════════════════════ coverage_sample 测试 ══════════════════════════════════


class TestCoverageSample:
    """coverage_sample 的形状、覆盖度、功能性和边界测试。

    验收场景：
    A. DR3 契约：长度 == budget，索引 ∈ [0, P-1]，无重复
    B. 每个分层（stratum）都有样本被选中（覆盖度保证，budget >= n_strata）
    C. CCS 覆盖性：选中帧的分数分布均匀，不集中在高分段
    D. 不同 n_strata 参数均正确运行
    E. n_strata == 1 退化为取最高分 budget 帧
    F. n_strata > P 时自动截断为 min(n_strata, P)
    """

    @pytest.fixture
    def standard_setup(self):
        """P=1000，budget=100，n_strata=10 的标准配置。"""
        P, budget, n_strata = 1000, 100, 10
        scores = _make_uniform_scores(P)   # 均匀分布，便于验证分层覆盖
        return scores, budget, n_strata, P

    # ── 场景A：DR3 契约 ─────────────────────────────────────────────────────

    def test_output_length_equals_budget(self, standard_setup):
        """输出长度严格 == budget（DR3 核心约束）。"""
        scores, budget, n_strata, P = standard_setup
        result = coverage_sample(scores, budget, n_strata)
        assert len(result) == budget

    def test_output_dtype_and_range(self, standard_setup):
        """输出 dtype == int64，所有索引 ∈ [0, P-1]。"""
        scores, budget, n_strata, P = standard_setup
        result = coverage_sample(scores, budget, n_strata)
        _assert_valid(result, budget, P)

    def test_no_duplicate_indices(self, standard_setup):
        """输出无重复索引。"""
        scores, budget, n_strata, P = standard_setup
        result = coverage_sample(scores, budget, n_strata)
        assert len(np.unique(result)) == budget

    # ── 场景B：每个分层都有代表 ─────────────────────────────────────────────

    def test_each_stratum_represented(self, standard_setup):
        """每个分层（0..n_strata-1）至少有 1 帧被选中（覆盖度核心验证）。

        验证方法：将被选帧按分数排名分到 n_strata 段，检查每段非空。
        对均匀递增分数（arange），分数排名 ∈ [0, P-1]，第 s 层对应
        排名 [s * stratum_size, (s+1) * stratum_size - 1]。
        """
        scores, budget, n_strata, P = standard_setup
        result = coverage_sample(scores, budget, n_strata)

        # 将被选索引转为分数排名（升序排名）
        rank_of = np.argsort(np.argsort(scores))   # [P]，每帧的升序排名
        selected_ranks = rank_of[result]

        stratum_size = P // n_strata
        for s in range(n_strata):
            lo = s * stratum_size
            hi = (s + 1) * stratum_size if s < n_strata - 1 else P
            in_stratum = (selected_ranks >= lo) & (selected_ranks < hi)
            assert in_stratum.any(), (
                f"第 {s} 层（排名 {lo}..{hi-1}）无任何帧被选中（覆盖度崩塌）"
            )

    # ── 场景C：CCS 覆盖性 ────────────────────────────────────────────────────

    def test_coverage_vs_topk(self):
        """CCS 选中帧的分数分布应比 top-k 更均匀。

        比较：coverage_sample 与直接取最高分 budget 帧（top-k）。
        coverage_sample 选出的帧中，低分段的帧比 top-k 多（覆盖度更好）。
        """
        P = 1000
        budget = 100
        n_strata = 10
        scores = _make_uniform_scores(P)   # 0..1 均匀递增

        result_ccs = coverage_sample(scores, budget, n_strata, seed=0)

        # top-k 基线（直接取最高分 budget 帧）
        topk = np.argsort(-scores)[:budget]

        # 验证：CCS 选中的帧的最低分 << top-k 最低分（覆盖低分区）
        ccs_min_score = float(scores[result_ccs].min())
        topk_min_score = float(scores[topk].min())
        assert ccs_min_score < topk_min_score, (
            f"CCS 最低分 ({ccs_min_score:.4f}) 应低于 top-k 最低分 ({topk_min_score:.4f})；"
            "CCS 未能覆盖低分区"
        )

    # ── 场景D：不同 n_strata 均正确运行 ─────────────────────────────────────

    @pytest.mark.parametrize("n_strata", [1, 3, 5, 10, 20])
    def test_various_n_strata(self, n_strata):
        """不同 n_strata 值下输出长度均 == budget。"""
        P = 200
        budget = 40
        scores = _make_scores(P, seed=n_strata)
        result = coverage_sample(scores, budget, n_strata=n_strata)
        _assert_valid(result, budget, P)

    # ── 场景E：n_strata == 1 退化为高分优先 ─────────────────────────────────

    def test_n_strata_1_degenerates_to_topk(self):
        """n_strata=1 时，所有帧在同一层，等价于取最高分 budget 帧。"""
        P = 50
        budget = 10
        scores = _make_uniform_scores(P)   # 0..1 均匀，排名明确

        result = coverage_sample(scores, budget, n_strata=1, seed=0)
        _assert_valid(result, budget, P)

        # n_strata=1 时，单层内取最高分 10 个（位置 40-49）
        selected_scores = scores[result]
        topk_scores = np.sort(scores)[-budget:]
        assert float(selected_scores.mean()) == pytest.approx(
            float(topk_scores.mean()), abs=1e-5
        ), "n_strata=1 时应等价于 top-k 采样"

    # ── 场景F：n_strata > P 自动截断 ────────────────────────────────────────

    def test_n_strata_exceeds_pool_size(self):
        """n_strata > P 时自动截断为 min(n_strata, P)，不抛异常。"""
        P = 10
        budget = 5
        scores = _make_scores(P, seed=7)
        result = coverage_sample(scores, budget, n_strata=100)  # 100 >> P=10
        _assert_valid(result, budget, P)

    # ── 场景G：budget == 1 极端情况 ─────────────────────────────────────────

    def test_budget_one(self):
        """budget=1 时选出 1 帧（最高分帧），不崩溃。"""
        P = 100
        scores = _make_scores(P, seed=9)
        result = coverage_sample(scores, budget=1, n_strata=10)
        assert len(result) == 1
        assert int(result[0]) >= 0 and int(result[0]) < P

    # ── 场景H：budget == P 全取 ──────────────────────────────────────────────

    def test_budget_equals_pool_size(self):
        """budget == P 时选出全部帧（无遗漏）。"""
        P = 50
        scores = _make_scores(P, seed=11)
        result = coverage_sample(scores, budget=P, n_strata=10)
        _assert_valid(result, P, P)
        # 所有 0..P-1 均被选中
        assert set(result.tolist()) == set(range(P))

    # ── 边界：budget > P 应抛出异常 ─────────────────────────────────────────

    def test_budget_exceeds_pool_raises(self):
        """budget > P 时抛出 ValueError。"""
        P = 10
        scores = np.ones(P, dtype=np.float32)
        with pytest.raises(ValueError, match="budget"):
            coverage_sample(scores, budget=P + 1, n_strata=5)

    def test_n_strata_zero_raises(self):
        """n_strata == 0 时抛出 ValueError。"""
        scores = np.ones(20, dtype=np.float32)
        with pytest.raises(ValueError, match="n_strata"):
            coverage_sample(scores, budget=5, n_strata=0)
