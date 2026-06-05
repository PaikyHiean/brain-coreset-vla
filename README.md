# brain-coreset-vla

[![pytest](https://img.shields.io/badge/tests-85%20passed-brightgreen)](tests/)
[![ruff](https://img.shields.io/badge/code%20style-ruff-black)](https://github.com/astral-sh/ruff)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org)

**脑启发的 VLA 数据集核心集选择（Coreset Selection）算法**

视觉认知工程课程设计。借鉴人脑**海马体情景记忆** (Hippocampal Episodic Memory) 与**模式分离** (Pattern Separation, DG/CA3) 机制，设计 Episode 分层 k-center 贪心最远点采样（Greedy FPS）算法，从 ALOHA 机器人仿真演示数据集（≈20,000 帧）中智能筛选 10% 核心帧，通过 MLP 动作回归 MSE 实验验证"高质量子集 ≥ 随机子集"。

---

## 核心结果

| 选择策略 | 归一化 MSE（均值 ± std，5 种子） | Δ vs 随机基线 |
|---|---|---|
| 随机 10% baseline | 0.0993 ± 0.0182 | — |
| **脑启发 coreset 10%（V4）** | **0.0942 ± 0.0189** | **−5.18% ✓** |

配对 t 检验：$t(4)=-3.165$，$p=0.017$（单侧），全 5 个种子均正向改善。

---

## 算法总览

![总体技术框架](docs/figures/整体示意图.png)

```
全量 ≈20,000 帧（50 episodes）
  │
  ├─ Step 1: 冻结 ResNet-18 一次性提取视觉特征 [N, 512] → 离线缓存
  │           PCA(50) 降维 → [N, 50]
  │
  ├─ Step 2: Episode 分层 k-center FPS（脑启发核心）
  │    - 40 训练 episodes → 类比 40 段独立记忆经历（海马体情景记忆）
  │    - 每 episode 内独立 Greedy FPS → 最大化帧间多样性（模式分离）
  │    - 各 episode 按帧数比例贡献名额 → 合并 2,000 帧（10% 预算）
  │
  └─ Step 3: 对比实验
       Coreset MLP（MSE=0.094）vs Random MLP（MSE=0.099）→ Δ=−5.18% ✓
```

逐关节改善最显著的三个自由度（右臂远端）：

| 关节 | Δ% |
|---|---|
| right_wrist_rotate | −16.9% |
| right_forearm_roll | −13.5% |
| right_wrist_angle  | −11.5% |

---

## 安装（Windows + conda）

```bash
# 1. 激活已有 conda 环境（或新建）
conda activate DLpytorch   # 需 torch>=2.0 + torchvision

# 2. 安装 ffmpeg（lerobot 视频解码前置依赖）
conda install -c conda-forge ffmpeg -y

# 3. 安装 lerobot（数据集加载）
pip install lerobot

# 4. 安装本包（可编辑模式 + 开发工具）
pip install -e ".[dev]"
```

> **注意**：若在 base 环境中遇到 torch DLL 加载问题，请切换到独立 conda 环境后重试。

---

## 快速开始（三条核心命令）

```bash
# Step 1：一次性提取并缓存全部帧特征（最耗时，约 10~30 分钟，后续直接读缓存）
python scripts/01_extract_features.py

# Step 2：随机 10% baseline（≥5 种子，输出 MSE ± std，约 5 分钟）
python scripts/02_run_baseline.py

# Step 3：脑启发 Episode 分层 k-center coreset（≥5 种子，输出 MSE ± std）
python scripts/03_run_coreset.py --config configs/coreset_v4.yaml
```

完整流程（含对比图表与消融实验）：

```bash
# Step 4：汇总对比 + 生成 7 张图表（results/figures/ 和 docs/figures/）
python scripts/04_analyze_results.py

# Step 5（可选）：V1 四信号消融实验
python scripts/05_run_ablation.py
```

---

## 项目结构

```
brain-coreset-vla/
├── src/bcvla/               # 核心库（Python 包，pip install -e . 可导入）
│   ├── config.py            # 分层 dataclass + YAML 加载（DataConfig / MLPConfig / ...）
│   ├── data/                # 数据加载（lerobot）、特征提取（ResNet-18/CLIP）、缓存、回归数据集
│   ├── selection/           # 核心集选择
│   │   ├── kcenter.py       # ★ Episode 分层 k-center FPS（V4 最终算法）
│   │   ├── brain_coreset.py # BrainCoresetSelector（统一入口，k-center / 四信号双模式）
│   │   ├── signals.py       # 四信号：surprise / keyframe / cluster_density / noise
│   │   ├── clustering.py    # k-means 封装 + 簇均衡配额
│   │   └── sampling.py      # 分层采样 / CCS 式覆盖采样
│   ├── models/mlp.py        # MLPRegressor [512→256→128→7]
│   ├── training/            # Trainer（早停）+ MSE 指标
│   ├── experiments/         # ExperimentRunner（公平性守门人）
│   └── utils/               # 种子管理 / 日志 / 可视化（7 张图）
├── scripts/                 # 用户入口脚本（01~05，顺序执行）
├── configs/                 # 实验配置（YAML）
│   ├── default.yaml         # 基础配置（所有脚本的默认值）
│   ├── coreset_v4.yaml      # ★ 最终方案（episode-stratified k-center）
│   └── ablation/            # V1 消融配置（逐信号开关）
├── tests/                   # 单元测试（pytest，85 个用例）
├── results/                 # 实验产物：CSV + 7 张 PNG（gitignored）
├── cache/                   # 特征缓存 features_resnet18.npz（gitignored）
├── data/                    # HuggingFace 数据集缓存（gitignored）
└── docs/                    # 研究报告（research_report.md）+ 图表
```

---

## 复现说明

### 环境要求

- Python ≥ 3.10，PyTorch ≥ 2.0（CPU-only 即可），scikit-learn ≥ 1.3
- 数据集自动从 HuggingFace Hub 下载（`lerobot/aloha_sim_transfer_cube_human`，约 2 GB）
- 特征提取无需 GPU，ResNet-18 在 CPU 上运行约 15~30 分钟（取决于机器性能）

### 数据集关键参数

| 参数 | 值 |
|---|---|
| repo_id | `lerobot/aloha_sim_transfer_cube_human` |
| episodes / frames / fps | 50 / ≈20,000 / 50 |
| 相机 | 仅 `observation.images.top`（480×640×3，av1 编码） |
| 训练/测试划分 | 前 40 episodes 训练，后 10 episodes 测试（按 episode 划分，禁止按帧随机划分） |
| 回归目标 | 右臂 7-DoF = `action[:, 7:14]` |
| 核心集预算 | 恰好 2,000 帧（`round(0.10 × N)`） |

### 全流程预期输出

```
cache/
  features_resnet18.npz          ← Step 1 产物，约 300 MB

results/
  baseline_results.json          ← Step 2 产物，MSE ≈ 0.0993 ± 0.0182
  coreset_results.json           ← Step 3 产物，MSE ≈ 0.0942 ± 0.0189
  comparison.csv                 ← Step 4 汇总
  figures/
    fig1_mse_comparison.png      ← V1 消融对比图
    fig2_tsne_selection.png      ← t-SNE 特征空间可视化
    fig3_signal_curves.png       ← 四信号时序曲线（V1 示意）
    fig4_per_joint_mse.png       ← 逐关节 MSE 对比
    fig5_v4_comparison.png       ← ★ V4 vs 随机基线主对比图
    fig6_pca_scree.png           ← PCA 碎石图（d=50 保留 93.2% 方差）
    fig7_version_evolution.png   ← V1→V4 版本演进图
```

### 配置覆盖

```bash
# 修改随机种子范围
python scripts/03_run_coreset.py --config configs/coreset_v4.yaml --seeds 0 1 2 3 4 5 6 7 8 9

# 调整核心集预算为 20%
# 修改 configs/coreset_v4.yaml：selection.budget_ratio: 0.20
```

---

## 引用

```bibtex
@misc{brain-coreset-vla-2026,
  title  = {Brain-inspired Coreset Selection for VLA Datasets:
             Episode-Stratified Farthest Point Sampling},
  author = {Course Project, Visual Cognitive Engineering},
  year   = {2026},
  note   = {Episode-stratified k-center FPS achieving Δ=-5.18\% MSE
             over random baseline on aloha\_sim\_transfer\_cube\_human}
}
```

**核心参考文献**：
- Sener & Savarese (2018). Active learning for convolutional neural networks: A core-set approach. *ICLR*.
- Zheng et al. (2023). Coverage-centric coreset selection for high pruning rates. *ICLR*.
- Tulving (1972). Episodic and semantic memory. *Organization of Memory*.
- McClelland et al. (1995). Why there are complementary learning systems. *Psychological Review*.
- O'Reilly & McClelland (1994). Hippocampal conjunctive encoding, storage, and recall. *Hippocampus*.

---

## License

MIT © 2026 — 视觉认知工程课程设计
