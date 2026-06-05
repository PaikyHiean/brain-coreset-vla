"""bcvla.selection.base: Selector 抽象基类，定义统一选择接口。

契约（所有子类必须满足）
------------------------
- ``select`` 返回的数组长度严格等于 ``budget``。
- 返回的所有索引必须属于 ``pool_idx``（⊆ pool_idx）。
- 不得访问测试集数据（``pool_idx`` 仅为训练池子集）。
- 输出类型统一为 ``np.ndarray[int64]``（全局帧位置索引）。

子类实现
--------
- :class:`~bcvla.selection.random_selector.RandomSelector`
- :class:`~bcvla.selection.brain_coreset.BrainCoresetSelector`
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from bcvla.data.cache import FeatureBundle


class Selector(ABC):
    """帧选择器抽象基类。

    所有选择策略（随机、脑启发等）共享此接口，确保
    :class:`~bcvla.experiments.runner.ExperimentRunner` 能对任意策略
    做公平的控制变量对比。
    """

    @abstractmethod
    def select(
        self,
        bundle:   FeatureBundle,
        pool_idx: np.ndarray,
        budget:   int,
        seed:     int,
    ) -> np.ndarray:
        """从 ``pool_idx`` 中选出 ``budget`` 个帧的位置索引。

        Args:
            bundle:   全量特征缓存（BrainCoresetSelector 读取特征/动作计算信号；
                      RandomSelector 不需要但接口保持一致）。
            pool_idx: 训练池帧的位置索引，``int64`` ndarray，⊆ [0, N)。
                      **绝对不包含测试集帧**（DR2：测试集冻结）。
            budget:   要选中的帧数，须严格满足 ``len(output) == budget``。
                      通常为 ``round(budget_ratio × total_frames)``（≈ 2000）。
            seed:     随机种子（保证多次调用同 seed 结果一致，FR7/FR13）。

        Returns:
            ``int64`` ndarray，长度严格等于 ``budget``，所有值 ∈ ``pool_idx``。

        Raises:
            NotImplementedError: 子类未实现此方法。
        """
        ...

    # ── 契约校验工具（供子类在 select 末尾调用）──────────────────────────────

    def _check_output(
        self,
        selected: np.ndarray,
        pool_idx: np.ndarray,
        budget:   int,
    ) -> None:
        """校验 select 输出满足接口契约；校验失败则抛 AssertionError。

        建议各子类在 ``select`` 末尾调用，防止越界或数量不符。
        """
        if len(selected) != budget:
            raise AssertionError(
                f"选中帧数 {len(selected)} ≠ budget {budget}（DR3 违反）"
            )
        pool_set = set(pool_idx.tolist())
        out_of_pool = [int(i) for i in selected if int(i) not in pool_set]
        if out_of_pool:
            raise AssertionError(
                f"选中索引中有 {len(out_of_pool)} 个不属于 pool_idx"
                f"（前几个：{out_of_pool[:5]}）"
            )


def compute_budget(total_frames: int, budget_ratio: float) -> int:
    """计算帧预算（DR3：严格用 round 而非 int/floor，确保两策略预算完全相等）。

    Args:
        total_frames:  全量帧数（通常 20000）。
        budget_ratio:  预算占比（通常 0.10）。

    Returns:
        预算帧数（int），等于 ``round(budget_ratio × total_frames)``。

    Example::

        budget = compute_budget(20000, 0.10)  # → 2000
    """
    return round(budget_ratio * total_frames)
