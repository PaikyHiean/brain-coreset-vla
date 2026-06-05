"""bcvla.selection.random_selector: 均匀随机帧选择器。

作为 baseline 对照：从训练池中等概率无放回抽取 ``budget`` 个帧。
其唯一随机源为 ``np.random.default_rng(seed)``，通过 ``set_seed`` 管理，
保证相同 seed 下结果完全可复现（FR7/FR13）。
"""

from __future__ import annotations

import numpy as np

from bcvla.data.cache import FeatureBundle
from bcvla.selection.base import Selector
from bcvla.utils.logging import get_logger

logger = get_logger(__name__)


class RandomSelector(Selector):
    """从训练池均匀无放回抽样，作为随机 10% baseline（DR3）。

    不使用任何特征或动作信息——纯随机，是所有脑启发策略的对照基线。
    """

    def select(
        self,
        bundle:   FeatureBundle,
        pool_idx: np.ndarray,
        budget:   int,
        seed:     int,
    ) -> np.ndarray:
        """从 ``pool_idx`` 中均匀无放回抽取 ``budget`` 个索引。

        Args:
            bundle:   全量特征缓存（RandomSelector 不使用，但保持接口一致）。
            pool_idx: 训练池帧的位置索引，``int64`` ndarray。
            budget:   要选中的帧数；须 <= ``len(pool_idx)``。
            seed:     随机种子，确保可复现。

        Returns:
            ``int64`` ndarray，长度 == ``budget``，值 ⊆ ``pool_idx``。

        Raises:
            ValueError: ``budget`` > ``len(pool_idx)``（欠采样不可行）。
            AssertionError: 输出不满足契约（由 ``_check_output`` 抛出）。
        """
        if budget > len(pool_idx):
            raise ValueError(
                f"budget={budget} > pool 大小 {len(pool_idx)}，无法无放回采样"
            )

        rng      = np.random.default_rng(seed)
        selected = rng.choice(pool_idx, size=budget, replace=False)
        selected = selected.astype(np.int64)           # [budget]

        self._check_output(selected, pool_idx, budget)

        logger.info(
            "RandomSelector (seed=%d)：从 pool %d 帧中选 %d 帧",
            seed, len(pool_idx), budget,
        )
        return selected
