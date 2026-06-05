"""bcvla.utils.seed: 统一随机种子设定。

使用方式::

    from bcvla.utils.seed import set_seed
    set_seed(42)        # 在每个 seed 迭代开始时调用，保证跨 run 完全可复现

注意：
    cuDNN 确定性模式（deterministic=True, benchmark=False）会关闭 cuDNN
    的自动卷积算法搜索，在 backbone 冻结的情况下几乎无性能损失。
"""

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """同时设定 random / numpy / torch / CUDA / cuDNN 随机种子。

    Args:
        seed: 整数种子。通常取自 ``Config.seed`` 或
              ``ExperimentConfig.seeds[i]``，两者来源不同：
              前者控制 train/test episode 划分，后者控制每次 MLP 初始化。
    """
    # Python 内置随机数
    random.seed(seed)

    # NumPy（信号计算、k-means 等均依赖 numpy 随机性）
    np.random.seed(seed)

    # PyTorch CPU
    torch.manual_seed(seed)

    # PyTorch CUDA（单 GPU / 多 GPU）
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # cuDNN 确定性：牺牲少量速度换取跨 run 完全相同的卷积结果
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
