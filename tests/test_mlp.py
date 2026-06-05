"""tests/test_mlp.py: MLPRegressor 单元测试（P2T1 验收）。

覆盖场景：
- 前向形状（标准 1024/512 输入）
- 参数量在合理范围（数十万级）
- 输出层无激活（支持负输出）
- eval 模式关闭 dropout（确定性）
- 自定义 hidden / out_dim
"""

import torch

from bcvla.models.mlp import MLPRegressor


# ─────────────────────────── 前向形状 ────────────────────────────────────────

def test_forward_shape_with_language():
    """视觉 + 语言特征输入：[B, 1024] → [B, 7]"""
    model = MLPRegressor(in_dim=1024)
    x = torch.randn(32, 1024)
    y = model(x)
    assert y.shape == (32, 7), f"形状异常：{y.shape}"


def test_forward_shape_vision_only():
    """仅视觉特征输入：[B, 512] → [B, 7]"""
    model = MLPRegressor(in_dim=512)
    x = torch.randn(16, 512)
    y = model(x)
    assert y.shape == (16, 7), f"形状异常：{y.shape}"


def test_forward_batch_size_1():
    """batch_size=1 的边界情况"""
    model = MLPRegressor(in_dim=1024)
    x = torch.randn(1, 1024)
    y = model(x)
    assert y.shape == (1, 7)


# ─────────────────────────── 参数量 ──────────────────────────────────────────

def test_param_count_default_1024():
    """默认配置（in_dim=1024）参数量应在数十万级（100k ~ 10M）"""
    model = MLPRegressor(in_dim=1024)
    n = model.n_parameters
    # 理论值：1024×512+512 + 512×256+256 + 256×128+128 + 128×7+7 = 690,439
    assert 1e5 <= n <= 1e7, f"参数量 {n:,} 不在合理范围内（期望 100k~10M）"


def test_param_count_default_512():
    """默认配置（in_dim=512）参数量应在数万级以上"""
    model = MLPRegressor(in_dim=512)
    n = model.n_parameters
    # 理论值：512×512+512 + 512×256+256 + 256×128+128 + 128×7+7 ≈ 427,143
    assert 1e4 <= n <= 1e7, f"参数量 {n:,} 不在合理范围内"


# ─────────────────────────── 输出层线性（无激活） ─────────────────────────────

def test_output_layer_is_linear():
    """输出层应为纯线性：将最后一层权重设为全 -1，全正输入应产生负输出。"""
    model = MLPRegressor(in_dim=1024, dropout=0.0)
    model.eval()
    with torch.no_grad():
        last_linear = model.net[-1]
        last_linear.weight.fill_(-1.0)
        last_linear.bias.fill_(0.0)
    # 所有中间层 ReLU 输出非负，乘以 -1 权重后输出应为负
    x = torch.ones(4, 1024)
    y = model(x)
    assert (y < 0).all(), "输出层有正激活，疑似加了 ReLU（应为纯线性）"


# ─────────────────────────── Dropout 行为 ────────────────────────────────────

def test_eval_mode_determinism():
    """eval 模式关闭 dropout：同一输入两次前向结果完全一致。"""
    model = MLPRegressor(in_dim=512, dropout=0.5)
    model.eval()
    x = torch.randn(8, 512)
    with torch.no_grad():
        y1 = model(x)
        y2 = model(x)
    assert torch.allclose(y1, y2), "eval 模式下输出不确定（dropout 未正确关闭）"


def test_train_mode_dropout_stochastic():
    """train 模式下高 dropout 应产生随机性（两次前向结果应有差异）。"""
    model = MLPRegressor(in_dim=512, dropout=0.9)
    model.train()
    x = torch.randn(64, 512)
    torch.manual_seed(0)
    y1 = model(x)
    torch.manual_seed(1)
    y2 = model(x)
    # dropout=0.9 + 64 样本，几乎不可能完全相同
    assert not torch.allclose(y1, y2), "train 模式下两次输出完全相同（dropout 未生效？）"


# ─────────────────────────── 自定义配置 ──────────────────────────────────────

def test_custom_hidden_and_out_dim():
    """自定义 hidden 与 out_dim：[B, 256] → [B, 14]（双臂 14-DoF 场景）"""
    model = MLPRegressor(in_dim=256, hidden=(128, 64), out_dim=14, dropout=0.0)
    x = torch.randn(4, 256)
    y = model(x)
    assert y.shape == (4, 14)


def test_single_hidden_layer():
    """最小配置：仅 1 个隐藏层"""
    model = MLPRegressor(in_dim=64, hidden=(32,), out_dim=3, dropout=0.0)
    x = torch.randn(8, 64)
    y = model(x)
    assert y.shape == (8, 3)


# ─────────────────────────── repr / n_parameters ─────────────────────────────

def test_repr_contains_key_info():
    """__repr__ 包含 in_dim、out_dim 与参数量"""
    model = MLPRegressor(in_dim=1024)
    r = repr(model)
    assert "1024" in r
    assert "7"    in r


def test_n_parameters_matches_manual_count():
    """n_parameters 属性与手动统计 numel() 结果一致"""
    model = MLPRegressor(in_dim=512, hidden=(128, 64), out_dim=7)
    expected = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert model.n_parameters == expected
