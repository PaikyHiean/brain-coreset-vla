"""tests/test_config.py: bcvla.config 单元测试。

覆盖验收标准（P0T2）：
  1. 加载默认配置，关键字段值正确
  2. 覆写特定字段，其他字段保持默认
  3. 非法 budget_ratio → ValueError
  4. 非法 kmeans_k → ValueError
  5. 非法 action_slice → ValueError
  6. 非法 backbone → ValueError
"""

import yaml
import pytest
from bcvla.config import (
    Config,
    load_config,
    _deep_merge,
    _DEFAULT_YAML,
)


# ─────────────────────── 基础工具函数测试 ────────────────────────────────


def test_default_yaml_exists():
    """default.yaml 文件必须存在。"""
    assert _DEFAULT_YAML.exists(), f"找不到 default.yaml：{_DEFAULT_YAML}"


def test_deep_merge_scalar_override():
    """标量值：override 覆盖 base。"""
    merged = _deep_merge({"a": 1, "b": 2}, {"b": 99, "c": 3})
    assert merged == {"a": 1, "b": 99, "c": 3}


def test_deep_merge_nested():
    """嵌套 dict：递归合并而非整体覆盖。"""
    base = {"train": {"lr": 1e-3, "weight_decay": 1e-4}}
    override = {"train": {"lr": 5e-4}}
    merged = _deep_merge(base, override)
    assert merged["train"]["lr"] == 5e-4
    assert merged["train"]["weight_decay"] == 1e-4  # base 的值未被丢弃


# ─────────────────────── load_config 正常路径 ────────────────────────────


def test_load_defaults():
    """无覆写时，所有字段取 default.yaml 的值。"""
    cfg = load_config()

    # 顶层
    assert cfg.seed == 42
    assert isinstance(cfg, Config)

    # data
    assert cfg.data.repo_id == "lerobot/aloha_sim_transfer_cube_human"
    assert cfg.data.n_test_episodes == 10
    assert cfg.data.action_slice == [7, 14]

    # feature
    assert cfg.feature.backbone == "resnet18"
    assert cfg.feature.use_language is True

    # mlp
    assert cfg.mlp.hidden == [512, 256, 128]
    assert cfg.mlp.dropout == pytest.approx(0.2)

    # train
    assert cfg.train.lr == pytest.approx(1e-3)
    assert cfg.train.patience == 20

    # selection
    assert cfg.selection.budget_ratio == pytest.approx(0.10)
    assert cfg.selection.method == "random"
    assert cfg.selection.brain.kmeans_k == 50
    assert cfg.selection.brain.coverage_strata == 10
    assert cfg.selection.brain.use_surprise is True
    assert cfg.selection.brain.weights["w1"] == pytest.approx(1.0)

    # experiment
    assert cfg.experiment.seeds == [0, 1, 2, 3, 4]
    assert len(cfg.experiment.seeds) >= 5


def test_override_scalar_field(tmp_path):
    """覆写顶层标量字段，其他字段保持默认。"""
    override_file = tmp_path / "override.yaml"
    override_file.write_text(yaml.dump({"seed": 999}), encoding="utf-8")

    cfg = load_config(str(override_file))
    assert cfg.seed == 999
    # 其他字段保持默认
    assert cfg.data.repo_id == "lerobot/aloha_sim_transfer_cube_human"
    assert cfg.train.patience == 20


def test_override_nested_field(tmp_path):
    """覆写嵌套字段时，同级其他字段保持默认（深合并，非整体替换）。"""
    override_file = tmp_path / "override.yaml"
    override_file.write_text(
        yaml.dump({"train": {"lr": 5e-4}}), encoding="utf-8"
    )

    cfg = load_config(str(override_file))
    assert cfg.train.lr == pytest.approx(5e-4)
    # 同一 TrainConfig 中的其他字段未被清空
    assert cfg.train.weight_decay == pytest.approx(1e-4)
    assert cfg.train.patience == 20


def test_override_brain_signal_switch(tmp_path):
    """可通过覆写关闭单个信号（消融场景）。"""
    override_file = tmp_path / "ablation.yaml"
    override_file.write_text(
        yaml.dump({
            "selection": {
                "method": "brain_coreset",
                "brain": {"use_surprise": False, "use_cluster": False},
            }
        }),
        encoding="utf-8",
    )

    cfg = load_config(str(override_file))
    assert cfg.selection.method == "brain_coreset"
    assert cfg.selection.brain.use_surprise is False
    assert cfg.selection.brain.use_cluster is False
    # 未覆写的信号仍为 True
    assert cfg.selection.brain.use_keyframe is True
    assert cfg.selection.brain.use_noise is True


# ─────────────────────── load_config 校验失败路径 ──────────────────────


def test_invalid_budget_ratio_negative(tmp_path):
    """budget_ratio 为负数 → ValueError。"""
    f = tmp_path / "bad.yaml"
    f.write_text(yaml.dump({"selection": {"budget_ratio": -0.1}}), encoding="utf-8")
    with pytest.raises(ValueError, match="budget_ratio"):
        load_config(str(f))


def test_invalid_budget_ratio_zero(tmp_path):
    """budget_ratio 为 0 → ValueError。"""
    f = tmp_path / "bad.yaml"
    f.write_text(yaml.dump({"selection": {"budget_ratio": 0.0}}), encoding="utf-8")
    with pytest.raises(ValueError, match="budget_ratio"):
        load_config(str(f))


def test_invalid_kmeans_k(tmp_path):
    """kmeans_k ≤ 0 → ValueError。"""
    f = tmp_path / "bad.yaml"
    f.write_text(
        yaml.dump({"selection": {"brain": {"kmeans_k": 0}}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="kmeans_k"):
        load_config(str(f))


def test_invalid_negative_weight(tmp_path):
    """权重为负数 → ValueError。"""
    f = tmp_path / "bad.yaml"
    f.write_text(
        yaml.dump({"selection": {"brain": {"weights": {"w1": -1.0, "w2": 1.0, "w3": 1.0, "w4": 1.0}}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="weights"):
        load_config(str(f))


def test_invalid_action_slice_reversed(tmp_path):
    """action_slice start > stop → ValueError。"""
    f = tmp_path / "bad.yaml"
    f.write_text(yaml.dump({"data": {"action_slice": [14, 7]}}), encoding="utf-8")
    with pytest.raises(ValueError, match="action_slice"):
        load_config(str(f))


def test_invalid_action_slice_out_of_range(tmp_path):
    """action_slice 超出 [0, 14] 范围 → ValueError。"""
    f = tmp_path / "bad.yaml"
    f.write_text(yaml.dump({"data": {"action_slice": [0, 20]}}), encoding="utf-8")
    with pytest.raises(ValueError, match="action_slice"):
        load_config(str(f))


def test_invalid_backbone(tmp_path):
    """未知 backbone → ValueError。"""
    f = tmp_path / "bad.yaml"
    f.write_text(yaml.dump({"feature": {"backbone": "vgg16"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="backbone"):
        load_config(str(f))


def test_invalid_method(tmp_path):
    """未知 selection.method → ValueError。"""
    f = tmp_path / "bad.yaml"
    f.write_text(yaml.dump({"selection": {"method": "greedy"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="method"):
        load_config(str(f))
