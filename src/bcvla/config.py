"""bcvla.config: 分层 dataclass 配置体系 + YAML 加载 / 深合并 / 校验。

使用方式::

    cfg = load_config()                         # 仅使用 default.yaml
    cfg = load_config("configs/baseline.yaml")  # deep-merge 覆写

层级关系::

    Config
    ├── DataConfig       数据集与 train/test 划分
    ├── FeatureConfig    冻结视觉/语言特征提取
    ├── MLPConfig        MLP 回归器结构
    ├── TrainConfig      训练超参
    ├── SelectionConfig  核心集选择
    │   └── BrainConfig  脑启发四信号开关与权重
    └── ExperimentConfig 多种子实验编排
"""

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# default.yaml 绝对路径：config.py 位于 src/bcvla/，上三级到仓库根
_DEFAULT_YAML: Path = Path(__file__).parent.parent.parent / "configs" / "default.yaml"


# ═══════════════════════════ 子配置 dataclass ════════════════════════════


@dataclass
class DataConfig:
    """数据集与 train/test 划分配置。"""

    repo_id: str = "lerobot/aloha_sim_transfer_cube_human"
    n_test_episodes: int = 10
    # action 维度切片 [start, stop)；默认右臂 7-DoF=[7,14]，双臂为 [0,14]
    action_slice: list = field(default_factory=lambda: [7, 14])


@dataclass
class FeatureConfig:
    """冻结视觉 / 语言特征提取配置。"""

    backbone: str = "resnet18"     # "resnet18" | "clip_vitb32"
    # 注意：本数据集仅 1 条固定指令，语言特征为全集常量，对样本区分无信息增量
    use_language: bool = True
    cache_path: str = "cache/features_resnet18.npz"
    # 特征提取时每批加载到内存的帧数（受限于 RAM；64帧≈224MB 原图）
    extract_batch_size: int = 64


@dataclass
class MLPConfig:
    """轻量 MLP 回归器结构配置。"""

    hidden: list = field(default_factory=lambda: [512, 256, 128])
    dropout: float = 0.2


@dataclass
class TrainConfig:
    """训练超参数配置。"""

    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 128
    max_epochs: int = 200
    # 验证集 MSE 连续 patience 轮不改善则触发 early stopping
    patience: int = 20


@dataclass
class BrainConfig:
    """脑启发 coreset 四信号的开关与综合打分权重。

    打分公式：
        score = w1·surprise + w2·keyframe − w3·cluster_density − w4·noise
    """

    # ── 信号开关（设为 False 可单独消融） ──
    use_surprise: bool = True   # 预测编码：帧间特征余弦距离（时序冗余）
    use_keyframe: bool = True   # RAS：夹爪翻转 + jerk（关键帧提权）
    use_cluster: bool = True    # 分布冗余：k-means 簇密度（大簇降权）
    use_noise: bool = True      # 次优噪声：异常 jerk / 动作回退（降权）
    # ── 各信号的加权系数 ──
    weights: dict = field(
        default_factory=lambda: {"w1": 1.0, "w2": 1.0, "w3": 1.0, "w4": 1.0}
    )
    kmeans_k: int = 50           # k-means 聚类簇数
    coverage_strata: int = 10    # CCS 式分层采样层数（保覆盖度）
    # ── k-center 贪心覆盖采样（海马体模式分离机制）──────────────────────────
    # 当 use_kcenter=True 时，跳过四信号打分流程，改用贪心最远点采样（FPS）：
    # 在 PCA 降维后的特征空间中迭代选取距已选集合最远的帧，保证最大覆盖度。
    use_kcenter: bool = False         # False=传统四信号路径；True=k-center路径
    kcenter_pca_dim: int = 50         # FPS 前 PCA 降维维度（减少维度诅咒）
    kcenter_ratio: float = 0.8        # budget 中 k-center 占比；剩余用 keyframe 补充
    # use_kcenter_stratified=True 时在每个 episode 内独立运行 k-center，
    # 忽略 kcenter_ratio（整个 budget 均由 per-episode k-center 分配）
    use_kcenter_stratified: bool = False  # True=按 episode 分层 FPS


@dataclass
class SelectionConfig:
    """核心集选择配置。"""

    # 预算 = round(budget_ratio × total_frames) ≈ 2000 帧（10%）
    budget_ratio: float = 0.10
    method: str = "random"       # "random" | "brain_coreset"
    brain: BrainConfig = field(default_factory=BrainConfig)


@dataclass
class ExperimentConfig:
    """多种子实验编排配置。"""

    seeds: list = field(default_factory=lambda: [0, 1, 2, 3, 4])
    out_dir: str = "results/"


@dataclass
class Config:
    """顶层配置——聚合所有子配置。"""

    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    feature: FeatureConfig = field(default_factory=FeatureConfig)
    mlp: MLPConfig = field(default_factory=MLPConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)


# ═══════════════════════════ 内部辅助函数 ════════════════════════════════


def _deep_merge(base: dict, override: dict) -> dict:
    """递归深合并：override 的标量值覆盖 base；两者均为 dict 时递归合并。"""
    result = base.copy()
    for key, val in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(val, dict):
            result[key] = _deep_merge(result[key], val)
        else:
            result[key] = val
    return result


def _from_dict(cls: type, d: dict) -> Any:
    """从 dict 递归构造 dataclass。

    规则：
    - 遍历 cls 的所有 dataclass 字段；
    - 若字段类型本身也是 dataclass（如 BrainConfig），且对应 YAML 值是 dict，则递归；
    - 其余字段直接赋值；
    - d 中多余的 key 被忽略，缺少的 key 使用字段默认值。

    注意：本函数 **不使用** ``from __future__ import annotations``，
    因此 ``f.type`` 在 Python 3.10+ 中直接是实际类型对象，无需额外解析。
    """
    kwargs: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        if f.name not in d:
            continue  # 使用字段默认值
        val = d[f.name]
        ftype = f.type
        # 仅当 YAML 给了 dict 且字段类型是 dataclass 时才递归构造
        if isinstance(val, dict) and isinstance(ftype, type) and dataclasses.is_dataclass(ftype):
            kwargs[f.name] = _from_dict(ftype, val)
        else:
            kwargs[f.name] = val
    return cls(**kwargs)


def _validate(cfg: Config) -> None:
    """校验 Config 合法性；汇集所有错误后一次性抛出 ValueError。"""
    errors: list[str] = []

    # ── selection ──
    if not (0 < cfg.selection.budget_ratio <= 1.0):
        errors.append(
            f"selection.budget_ratio={cfg.selection.budget_ratio!r} 必须在 (0, 1] 内"
        )
    if cfg.selection.method not in ("random", "brain_coreset"):
        errors.append(
            f"selection.method={cfg.selection.method!r} 不在合法值 ('random', 'brain_coreset') 中"
        )

    # ── brain ──
    if cfg.selection.brain.kmeans_k <= 0:
        errors.append(
            f"selection.brain.kmeans_k={cfg.selection.brain.kmeans_k} 必须 > 0"
        )
    if cfg.selection.brain.coverage_strata <= 0:
        errors.append(
            f"selection.brain.coverage_strata={cfg.selection.brain.coverage_strata} 必须 > 0"
        )
    for wname, wval in cfg.selection.brain.weights.items():
        if wval < 0:
            errors.append(
                f"selection.brain.weights.{wname}={wval} 必须 >= 0"
            )

    # ── data ──
    if len(cfg.data.action_slice) != 2:
        errors.append(
            f"data.action_slice={cfg.data.action_slice} 必须恰好包含 2 个元素 [start, stop]"
        )
    else:
        start, stop = cfg.data.action_slice
        if not (0 <= start < stop <= 14):
            errors.append(
                f"data.action_slice=[{start}, {stop}] 不合法，须满足 0 <= start < stop <= 14"
            )

    # ── feature ──
    if cfg.feature.backbone not in ("resnet18", "clip_vitb32"):
        errors.append(
            f"feature.backbone={cfg.feature.backbone!r} 不在合法值 ('resnet18', 'clip_vitb32') 中"
        )

    if errors:
        raise ValueError("Config 校验失败：\n" + "\n".join(f"  • {e}" for e in errors))


# ═══════════════════════════ 公共接口 ════════════════════════════════════


def load_config(override_path: "str | Path | None" = None) -> Config:
    """加载配置：先读 default.yaml，再用 override_path 深合并覆写，最后校验。

    Args:
        override_path: 覆写 YAML 的路径（如 ``'configs/baseline.yaml'``）。
                       传 ``None`` 时仅使用默认配置。

    Returns:
        校验通过的 :class:`Config` 实例。

    Raises:
        FileNotFoundError: 若 ``configs/default.yaml`` 不存在。
        ValueError: 若校验失败（非法值等）。
    """
    if not _DEFAULT_YAML.exists():
        raise FileNotFoundError(
            f"找不到默认配置文件：{_DEFAULT_YAML}\n"
            "请确认工作目录为 brain-coreset-vla/ 或正确安装了包。"
        )

    with open(_DEFAULT_YAML, "r", encoding="utf-8") as fh:
        merged: dict = yaml.safe_load(fh) or {}

    if override_path is not None:
        with open(override_path, "r", encoding="utf-8") as fh:
            override: dict = yaml.safe_load(fh) or {}
        merged = _deep_merge(merged, override)

    cfg = _from_dict(Config, merged)
    _validate(cfg)
    return cfg
