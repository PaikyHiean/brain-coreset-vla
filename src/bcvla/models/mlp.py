"""bcvla.models.mlp: 轻量 MLP 回归器。

网络结构
--------
``Linear → ReLU → Dropout`` ×len(hidden)，最后接纯线性输出层（无激活）。
默认配置 ``hidden=(512, 256, 128)``，参数量约 69 万（in_dim=1024）/ 16 万（in_dim=512）。

典型用法
--------
::

    model = MLPRegressor(in_dim=1024)        # 视觉 + 语言特征
    model = MLPRegressor(in_dim=512)         # 仅视觉特征
    y = model(x)                             # x: [B, in_dim] → y: [B, out_dim]
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MLPRegressor(nn.Module):
    """轻量多层感知机，用于从视觉（+语言）特征回归机械臂动作。

    网络拓扑：
        ``in_dim → hidden[0] → … → hidden[-1] → out_dim``

    每个隐藏层：``Linear + ReLU + Dropout``；输出层：``Linear``（无激活，支持连续值回归）。

    Args:
        in_dim:  输入特征维度，512（仅视觉）或 1024（视觉 + 语言）。
        hidden:  各隐藏层宽度，默认 ``(512, 256, 128)``。
        out_dim: 输出维度，默认 7（右臂 7-DoF）；双臂全维度可设 14。
        dropout: Dropout 丢弃概率，默认 0.2；训练时随机置零，eval 时关闭。
    """

    def __init__(
        self,
        in_dim:  int,
        hidden:  tuple[int, ...] | list[int] = (512, 256, 128),
        out_dim: int   = 7,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=dropout))
            prev = h
        layers.append(nn.Linear(prev, out_dim))   # 输出层：纯线性，无激活

        self.net = nn.Sequential(*layers)

        # 便于外部查询网络规格
        self.in_dim  = in_dim
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x: 输入特征，``[B, in_dim]`` float32。

        Returns:
            动作预测，``[B, out_dim]`` float32（归一化空间）。
        """
        return self.net(x)   # [B, out_dim]

    @property
    def n_parameters(self) -> int:
        """可训练参数总数（含偏置项）。"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:  # noqa: D105
        return (
            f"MLPRegressor("
            f"in_dim={self.in_dim}, "
            f"hidden={[m.out_features for m in self.net if isinstance(m, nn.Linear)][:-1]}, "
            f"out_dim={self.out_dim}, "
            f"n_params={self.n_parameters:,})"
        )
