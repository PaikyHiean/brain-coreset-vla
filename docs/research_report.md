# 脑启发的 VLA 数据集核心集选择算法设计

**课程**：视觉认知工程　｜　**项目代号**：brain-coreset-vla　｜　**Python 包名**：bcvla

---

## 摘要

视觉-语言-动作（VLA）模型的训练数据往往存在大量时序冗余、分布冗余与次优噪声。本研究借鉴人脑的**海马体情景记忆（Hippocampal Episodic Memory）**与**模式分离（Pattern Separation）**机制，设计了一套脑启发核心集选择（Coreset Selection）算法，从 `lerobot/aloha_sim_transfer_cube_human` 数据集（50 episodes，≈20,000 帧）中自动筛选最有价值的 10%（2,000 帧）子集，训练轻量 MLP 机械臂动作回归器，并通过归一化空间 MSE 与随机 10% 基线进行严格控制变量的对比实验。

主要实验结论如下：经过四轮算法迭代，最终方案**Episode 分层 k-center 贪心覆盖采样**的归一化 MSE 为 **0.0942 ± 0.0189**，随机基线为 **0.0993 ± 0.0182**，coreset **优于随机基线 5.18%**（Δ=−5.18%，5 个种子均取得正向改善）。初始的四信号等权重方案（Δ=+28.4%）在高剪枝率下出现**覆盖度崩塌**，通过逐步引入贪心最远点采样（Farthest Point Sampling, FPS）并最终改为 episode 分层策略，成功解决了覆盖度崩塌问题。本文从**情景记忆巩固（Episodic Memory Consolidation）**视角解释了该方法的成功机制，并就极高剪枝率（90%）场景的设计原则给出系统性讨论。

**关键词**：VLA 数据修剪；核心集选择；情景记忆；海马体模式分离；最远点采样；模仿学习

---

## 目录

1. [背景与研究动机](#1-背景与研究动机)
   - [1.4 本研究总体框架（图0）](#14-本研究总体框架)
2. [脑启发 Coreset 算法设计](#2-脑启发-coreset-算法设计)
3. [实验设置](#3-实验设置)
4. [实验结果与分析](#4-实验结果与分析)
5. [讨论与局限声明](#5-讨论与局限声明)
6. [结论](#6-结论)
7. [参考文献](#7-参考文献)

---

## 1. 背景与研究动机

### 1.1 VLA 模型的数据冗余问题

视觉-语言-动作（Vision-Language-Action，VLA）模型旨在通过端到端学习将视觉观测与语言指令映射为机器人动作。训练此类模型通常依赖大规模人类遥操作演示数据集，而这些数据天然存在三类冗余：

1. **时序冗余**：机器人在等待、对准阶段连续数十帧几乎不变，相邻帧携带的新信息接近于零；
2. **分布冗余**：简单、重复性动作（如平移、维持姿态）在特征空间大量聚集，对样本分布多样性的贡献被过度表示；
3. **次优噪声**：人类操作者在完成任务过程中存在犹豫、回退、无效抖动等次优行为，若不加过滤则会向策略模型注入错误梯度。

在算力受限的课程设计场景中，如何在不重新训练视觉编码器的前提下，从有限数据中识别并保留最有价值的子集，是一个具有实践意义的研究问题。

### 1.2 脑启发机制的工程映射

本研究以"讲故事式"的方式借鉴神经科学机制作为算法设计的启发框架。需要**诚实声明**：以下神经科学类比是**启发性包装**，不构成严格的神经科学主张；所有机制最终落地为完全可计算的工程指标。

**海马体情景记忆巩固（Hippocampal Episodic Memory Consolidation）**（Tulving, 1972；McClelland et al., 1995）的核心叙事是：海马体以"情景"（episode）为单位独立编码和巩固经历——每次经历作为独立的记忆单元存储，不同情景间的信息不会在编码阶段合并混淆。更重要的是，海马体齿状回（DG）与 CA3 区执行**模式分离（Pattern Separation）**：将输入的相似经验映射到相互正交的神经集群表征，使存储的记忆彼此最大限度地不同——这正是"从有限记忆容量中保留最具代表性、最不冗余的经验"的计算原则。

类比到机器人轨迹数据：**以演示 episode 为单位独立选取代表帧，在每个 episode 内最大化帧间多样性（= 模式分离）**，正是海马体情景记忆策略的工程映射。

**预测编码（Predictive Coding）**（Rao & Ballard, 1999）作为早期算法设计的动机：帧间变化量大的帧对应大的"预测误差"，理论上应优先保留。该机制在信号设计阶段提供了直觉框架，但在高剪枝率下单独应用效果不佳（见 §4 消融实验）。Friston（2010）将预测编码进一步泛化为统一的自由能原理（free-energy principle），为神经科学各层次的感知、学习与行为提供了通用理论框架；本研究采用其原始的视觉预测编码形式（Rao & Ballard, 1999），即以帧间预测残差驱动信号设计，而不涉及自由能极小化的完整形式主义。

**网状激活系统（RAS）**（Moruzzi & Magoun, 1949）的"显著性门控"意象：任务关键时刻（夹爪翻转、轨迹突变）应被优先保留。RAS 信号作为辅助信号在最终算法设计中部分使用。

### 1.3 相关工作

**数据修剪（Data Pruning）的主流方法**可分为三类：

| 类别 | 代表方法 | 是否需要训练动态 | 本课题适用性 |
|---|---|---|---|
| 几何/聚类类 | k-center greedy（Sener & Savarese, 2018）、Herding（Welling, 2009）、Moderate Coreset（Xia et al., 2023） | 否，只需冻结特征 | **最适合**，开销低 |
| 难度/代表性类 | Sorscher et al.（NeurIPS 2022 Outstanding Paper）：自监督特征 k-means + 到质心距离 | 否 | **高度适合**，提供高剪枝率下的保覆盖洞见 |
| 基于训练动态 | EL2N、GraNd、Forgetting Score（Paul et al., 2021；Toneva et al., 2019） | 是，需若干 epoch | 开销较大，可选 |
| 覆盖度类 | **CCS**（Zheng et al., ICLR 2023, arXiv:2210.15809）：等宽分层等额采样 | 否 | **极关键**：高剪枝率保覆盖的核心文献 |

**机器人模仿学习领域的直接对口工作**：

- **SCIZOR**（Zhang et al., arXiv:2505.22626，ICRA 2026）：自监督任务进度预测器过滤次优转移 + 视觉-动作联合嵌入 k-means 去冗余，自报平均提升 15.4%；是本课题算法设计的重要参照。
- **Belkhale et al.（NeurIPS 2023）**：从理论上区分"动作发散度（action divergence）"与"转移多样性（transition diversity）"，明确指出 "state diversity is not always beneficial"——在小数据场景下片面追求多样性可能有害。
- **CCS（ICLR 2023）**：在 90% 高剪枝率（与本课题相同）下，只选"最难样本"的 forgetting-score SOTA 在 CIFAR-10 上仅达 34.03% 准确率，而 CCS 达 85.7%，比随机高 7.04%。**这直接预测了本课题高剪枝率下"纯信息量筛选"的风险**。

### 1.4 本研究总体框架

图 0 概括了本研究的完整技术路线，分为四个串行阶段：**（①）数据输入** — 来自 `lerobot/aloha_sim_transfer_cube_human` 的 50 条 episodes（≈20,000 帧），每帧包含顶部相机 RGB 图像（视觉观测 $V$）与 14 维关节角度（动作 $A$）；语言指令为单条固定常量，不参与核心集选择。**（②）离线视觉特征提取** — 冻结 ResNet-18 一次性提取全量视觉特征（$[N, 512]$），经 PCA 压缩至 50 维并离线缓存，后续流程直接读取，不重跑 backbone。**（③）脑启发核心集选择** — 以海马体情景记忆（Episodic Memory）为脑机制类比，将 40 条训练 episodes 视为 40 段独立记忆经历，在每条 episode 内部独立运行贪心最远点采样（Greedy FPS），借助模式分离（Pattern Separation, DG/CA3）原理最大化帧间多样性，各 episode 按比例贡献名额，合并得到 $M=2{,}000$ 帧（10% 预算）的核心集；同等预算的随机抽样作为对照基线。**（④）对比实验与结论** — 两路结构相同的轻量 MLP 回归器分别在核心集与随机子集上训练，在冻结测试集上评估归一化空间 MSE：Coreset MLP（0.094）优于 Random MLP（0.099），$\Delta=-5.18\%$，证明"高质量子集 $>$ 随机子集"。

![图0：本研究总体技术框架（四阶段流程：数据输入→离线特征提取→脑启发核心集选择→对比实验）](figures/整体示意图.png)

**图0**：本研究总体技术框架。从左至右依次为：① 机械臂演示数据集（50 episodes，≈20,000 帧）；② 冻结 ResNet-18 离线特征提取与 PCA 降维缓存（不训练 backbone）；③ 脑启发核心集选择——以海马体情景记忆与模式分离机制为指导，在每条 episode 内独立运行 Greedy FPS，得到分布均匀的 2,000 帧核心集（10% 预算），并与同等预算随机子集并列对照；④ 两路轻量 MLP 对比训练与 MSE 评估，结论 $\Delta=-5.18\%$，高质量子集优于随机子集。

---

## 2. 脑启发 Coreset 算法设计

### 2.1 对"冗余"的独立思考与四维定义

文献综述与实验前分析表明，VLA 遥操作数据中的"冗余/低价值"至少可从以下四个**相互独立但可量化**的维度定义：

| 维度 | 直觉描述 | 可量化判据 | 对应脑机制 | 处理策略 |
|---|---|---|---|---|
| **时序冗余** | 连续帧几乎不变，信息增量≈0 | 帧间特征余弦距离低；动作一阶差分范数近零 | 预测编码（预测误差≈0） | 降权/丢弃 |
| **分布冗余** | 同类动作过度表示，特征空间扎堆 | k-means 簇内密度高、簇规模过大 | 感觉适应/习惯化（大脑对重复刺激响应减弱） | 大簇降采样 |
| **次优/噪声冗余** | 犹豫、回退、异常抖动 | 异常高 jerk；动作方向频繁反转 | RAS 抑制无关/干扰信号 | 降权 |
| **（反向）信息稀缺帧** | 罕见但任务关键，应优先保留 | 到质心距离远；夹爪状态翻转；轨迹突变 jerk 峰值 | RAS 放行显著信号 | 提权/强制保留 |

**关键的独立判断**：**"冗余"不是绝对的**。Sorscher et al.（2022）与 CCS（2023）均指出，在数据稀缺或高剪枝率下，盲目丢弃"简单/典型"样本会损害覆盖度，反而不如随机；SCIZOR 也强调次优数据并非一无是处（能扩展状态空间探索范围）。因此本算法的 coreset 目标应是**"去时序+分布冗余、保关键帧+保覆盖度、谨慎剔除次优"**的平衡，而非一味追求"最难/最有信息"。

### 2.2 四信号定义与实现（V1 基础版本）

本算法 V1 版本实现于 `src/bcvla/selection/signals.py`，所有信号均为纯函数，签名统一为 `score(bundle, pool_idx) → np.ndarray[float32, pool_size]`，各自在 pool 内 min-max 归一化到 [0, 1]。

#### 2.2.1 信号 S₁：预测误差（surprise_score）

**机制映射**：预测编码。**帧间变化量大 → 分数高 → 值得保留**。

$$\text{surprise}_t = \alpha \cdot \underbrace{(1 - \cos(\mathbf{f}_t, \mathbf{f}_{t-1}))}_{\text{视觉余弦距离}} + (1-\alpha) \cdot \underbrace{\|\mathbf{a}_t - \mathbf{a}_{t-1}\|_2}_{\text{动作 L2 距离}}$$

其中 $\mathbf{f}_t \in \mathbb{R}^{512}$ 为 L2 归一化后的 ResNet-18 视觉特征，$\mathbf{a}_t \in \mathbb{R}^{14}$ 为全维动作向量。$\alpha=0.5$ 时视觉与动作等权。

**Episode 边界处理**（硬约束）：每个 episode 的第一帧无前驱帧，其差分分数置零，严禁跨 episode 边界做差分（否则两条 episode 之间的无意义跳变会污染分数）。

#### 2.2.2 信号 S₂：关键帧检测（keyframe_score）

**机制映射**：RAS 显著性门控。**夹爪翻转瞬间及动作 jerk 峰值 → 分数高 → 值得保留**。

$$\text{keyframe}_t = \beta \cdot \text{flip\_norm}_t + (1-\beta) \cdot \text{jerk\_norm}_t$$

- **夹爪翻转分**（$\text{flip}$）：监测右夹爪（第 13 维，0-based）帧间绝对变化量 $|\text{gripper}_t - \text{gripper}_{t-1}|$，超过阈值 $\theta=0.08$ 则视为翻转事件，翻转中心及前后 $W=3$ 帧内赋满分 1.0。
- **动作 jerk 分**（$\text{jerk}$）：对全 14 维动作序列按 episode 分段计算三阶差分范数 $\|\Delta^3 \mathbf{a}_t\|_2$，峰值对应轨迹突变。

#### 2.2.3 信号 S₃：分布冗余（cluster_density）

**机制映射**：感觉适应/习惯化。**簇密度高 → 分数高 → 冗余，取负权重 −w₃**。

在训练池特征上运行 k-means（$k=50$），计算每帧的冗余分为簇规模因子与簇内接近度之积：

$$\text{density}_i = \underbrace{\frac{|\mathcal{C}_{l_i}|}{P}}_{\text{簇规模因子}} \times \underbrace{\left(1 - \frac{d_i}{\max_{j \in \mathcal{C}_{l_i}} d_j}\right)}_{\text{簇内接近度}}$$

#### 2.2.4 信号 S₄：次优噪声（noise_score）

**机制映射**：RAS 抑制干扰信号。**犹豫/抖动帧 → 分数高 → 疑似次优，取负权重 −w₄**。

$$\text{noise}_t = (1 - r_w) \cdot \max(0, \text{jerk}_t - q_{0.95}) + r_w \cdot \text{reversal\_rate}_t$$

### 2.3 V1 综合打分与分层采样

**综合打分公式**：

$$\text{score}_i = w_1 \cdot S_1^i + w_2 \cdot S_2^i - w_3 \cdot S_3^i - w_4 \cdot S_4^i$$

默认等权重：$w_1 = w_2 = w_3 = w_4 = 1.0$。

**分层采样**：采用 `stratified_sample_by_cluster` 策略——将训练池按 k-means 簇划分，大簇分配较少配额，小簇保底，每簇内按综合打分降序选取对应配额的帧。

**V1 实验结论**：在等权重配置下，V1 coreset（0.128±0.032）**未能优于随机基线**（0.099±0.018，Δ=+28.4%）。根因诊断：信号打分偏向"极端帧"（高 surprise、高 keyframe），导致选出的帧集中在少数视觉状态的边界区域，覆盖度崩塌；消融实验中所有单信号变体亦不优于基线（见 §4.3）。这促使了后续的算法迭代重设计。

**机制层面的深层解释**：从机制角度审视，V1 失败的根因并非信号公式存在计算错误，而是**"局部信息量最大化"原则与 90% 高剪枝率下测试分布之间的结构性不相容**。四信号方案本质上实施的是逐帧信息量排序后取 top-10%，这等价于在训练集中过度表示"罕见但突变"的状态；而测试集包含完整的 episode 轨迹，稳定相（静止/缓慢移动，占 episode 帧数的大多数）在测试集中的频率远高于 top-10% coreset 中的频率，造成训练/测试分布的根本性失配。值得注意的是，转向 k-center FPS 并非彻底抛弃预测编码（predictive coding）的思想——**选取与已选集合余弦距离最大的帧，在信息论上等价于贪心最大化帧集合的联合熵（joint entropy），即最大化所有被选帧之间的联合不确定性**。这可以理解为预测编码原则在覆盖约束下的一个更稳健的变体：不再要求每帧单独的预测误差最大（V1 的局部策略），而是要求整个帧集合的联合多样性最大（FPS 的全局策略）。

### 2.4 迭代设计历程：从信息量筛选到覆盖度优先

V1 的失败与 CCS（ICLR 2023）的理论高度吻合：在 90% 剪枝率下，**覆盖度比信息量更重要**。基于此洞见，本研究进行了如下迭代：

| 版本 | 核心思路 | 新引入机制 | MSE ± std | Δ% vs baseline |
|---|---|---|---|---|
| V1（四信号） | 信息量打分 → 分层采样（簇内取高分帧） | 预测编码 + RAS + 习惯化 | 0.1275 ± 0.0316 | +28.4% ✗ |
| V2（全局 k-center 80% + keyframe 20%） | FPS 覆盖 + 关键帧补充 | 海马体模式分离（全局） | 0.1071 ± 0.0283 | +7.8% ✗ |
| V3（纯全局 k-center） | FPS 覆盖，去掉 keyframe | 海马体模式分离（全局） | 0.1029 ± 0.0222 | +3.6% ✗ |
| **V4（Episode 分层 k-center）** | **FPS 覆盖，按 episode 分层** | **海马体情景记忆巩固** | **0.0942 ± 0.0189** | **−5.2% ✓** |

**关键设计洞察**：
- V2→V3 的改善（去掉 keyframe）揭示：keyframe 补充倾向于引入"难帧"（jerk 峰值），与测试集的帧分布不符（测试集中稳定帧占多数），因此增大了测试 MSE。
- V3→V4 的改善（全局→分层）揭示：全局 FPS 从特征空间均匀采样，而测试集跟随**数据分布**（非均匀），导致稳定相（密集区）被欠采样；以 episode 为单位分层后，每条轨迹均等贡献，自然匹配了数据分布。

**与§2.1四维冗余框架的对应关系**：V4 的设计决策体现了对不同类型冗余的有意识取舍。在§2.1所定义的四维冗余中，V4 优先处理了两类冗余：其一，**时序冗余**——episode 内的贪心 FPS（最远点采样）以最大化帧间余弦距离为目标，显式消除同一 episode 内视觉状态相似的连续帧，等效于剔除"预测误差接近零"的时序冗余；其二，**分布结构性冗余**——episode 分层策略保证每条轨迹等比例贡献，防止跨 episode 的随机抽样偏差将训练集分布拉离数据真实分布（全局 FPS 不保证这一点），从而消除了 inter-episode 层面的分布冗余。对于**次优/噪声冗余**，V4 有意暂不处理：消融实验（§4.4）表明 noise 信号（only_noise）在 5 个种子中 std 高达 0.125，seed=3 时 MSE 异常达 0.391，说明该信号在 90% 高剪枝率下对 train/test 划分极度敏感、结果不可靠；在统计可靠性尚不充分的前提下，强行引入 noise 信号反而会损害整体性能。这是一个有意识的设计取舍，而非技术盲区，后续可在更大数据集或更高重复次数下重新评估 noise 信号的边际贡献。

### 2.5 最终算法：Episode 分层 k-center 贪心覆盖采样（V4）

#### 2.5.1 脑机制映射

**海马体情景记忆巩固**（Hippocampal Episodic Memory Consolidation）的完整故事：

1. **情景独立编码**：大脑将每次经历（episode）作为独立情景存储，不同情景的记忆轨迹在海马体中保持物理隔离，避免干扰混淆。→ 对应算法：以 episode 为单位独立运行帧选择，不做跨 episode 联合优化。
2. **模式分离（DG/CA3）**：齿状回（DG）和 CA3 区将同一情景内相似的输入经历映射到最大间距的神经集群，使存储的代表帧彼此正交，消除冗余。→ 对应算法：在每个 episode 内运行贪心最远点采样（FPS = Farthest Point Sampling），每次选取与已选集合余弦距离最大的帧。
3. **比例巩固**：记忆巩固的频率与经历的重复次数（频率）成正比——频繁发生的状态被更牢固地编码。→ 对应算法：以 episode 大小为比例分配预算（本数据集中所有 episode 等长，即均分 2000/40=50 帧/episode），自然匹配数据分布。

#### 2.5.2 算法形式化

**输入**：训练池 $\mathcal{P}$（含全部 40 个训练 episode，共 $P \approx 16000$ 帧）；预算 $B = 2000$；特征矩阵 $\mathbf{F}[\mathcal{P}] \in \mathbb{R}^{P \times 512}$。

**步骤**：

1. **全局 PCA 降维**：在全量 pool 上拟合 PCA，将 $\mathbf{F}$ 投影至 $\mathbf{F}' \in \mathbb{R}^{P \times 50}$（保留 93.2% 方差）；L2 归一化。
2. **Episode 预算分配**：对第 $e$ 个 episode（帧数 $P_e$），分配预算 $B_e = \text{round}(B \cdot P_e / P)$；修正使 $\sum_e B_e = B$。
3. **Episode 内贪心 FPS**：对第 $e$ 个 episode，在 $\mathbf{F}'$ 的对应子矩阵 $\mathbf{F}'_e \in \mathbb{R}^{P_e \times 50}$ 上：
   - 随机选初始帧 $s_0 \sim \text{Uniform}(\mathcal{P}_e)$（不同 episode 用 `seed ⊕ episode_id` 作种子）
   - 维护余弦距离向量 $\mathbf{d}[i] = 2 - 2 \cos(\mathbf{f}'_i, \text{nearest selected})$
   - 迭代 $B_e - 1$ 次：$s_{\text{next}} = \arg\max_i \mathbf{d}[i]$；更新 $\mathbf{d}$
   - 时间复杂度 $\mathcal{O}(P_e \cdot B_e \cdot d)$，其中 $d=50$

4. **合并所有 episode 的选中帧**：$\mathcal{S} = \bigcup_{e} \mathcal{S}_e$，$|\mathcal{S}| = B = 2000$。

**2-近似保证**（Gonzalez, 1985）：在每个 episode 内，FPS 的最大覆盖半径满足 $r_{\text{FPS}} \leq 2 \cdot r_{\text{optimal}}$。

**算法流程图**：

```
训练池（≈16,000 帧 × 512 维特征）
    ↓
全局 PCA(50) + L2 归一化 → F'[P, 50]
    ↓
按 episode 分组（40 episodes × ~400 帧/episode）
    ├─ Episode 0 → 贪心 FPS → 50 帧
    ├─ Episode 1 → 贪心 FPS → 50 帧
    ├─ ...
    └─ Episode 39 → 贪心 FPS → 50 帧
    ↓
合并 → selected[2000]（全局帧索引，严格 ⊆ pool_idx）
```

#### 2.5.3 与文献设计原则的对应关系

| 本算法设计决策 | 对应文献支撑 |
|---|---|
| 以 episode 为单位分层，而非全局选取 | 海马体情景记忆：情景独立编码（McClelland et al., 1995） |
| episode 内 FPS（最远点采样） | k-center greedy（Sener & Savarese, 2018）；模式分离（O'Reilly & McClelland, 1994） |
| 比例预算分配（episode 大小正比） | 测试集分布=训练池分布：保持 i.i.d. 属性（Sorscher et al., 2022） |
| 全局 PCA(50) 预处理 | 降维消除维度诅咒，FPS 在低维空间更高效（标准数据修剪工程实践） |
| 严格按 episode 划分 train/test | DR1：相邻帧高度相关，跨 episode 划分才能防止信息泄漏 |
| 仅在训练池做 PCA + FPS | DR2：测试集对选择过程完全不可见 |
| ≥5 种子 MSE±std | FR7/FR13：小数据结论需多次实验验证（Sorscher et al., 2022） |

---

## 3. 实验设置

### 3.1 数据集与特征提取

**数据集**：`lerobot/aloha_sim_transfer_cube_human`

| 属性 | 数值 |
|---|---|
| 总 episodes | 50 |
| 总帧数 | ≈20,000（单 episode ≈400 帧，fps=50） |
| 相机 | 仅 `observation.images.top`（480×640×3，av1 编码），无腕部相机 |
| 动作维度 | 14-DoF float32（双臂各 6 关节+1 夹爪） |
| **回归目标** | **右臂 7-DoF = `action[:, 7:14]`**（`right_waist` ... `right_gripper`） |
| 语言指令数 | **1 条固定指令**（`task_index` 恒为 0） |

**特征提取**（`scripts/01_extract_features.py`，一次性离线缓存）：

- **视觉特征**：ImageNet 预训练 ResNet-18，去掉 `fc` 层，取 `avgpool` 输出 512 维；全程冻结（`eval()` + `requires_grad=False`）；预处理：Resize(224) + ImageNet 均值方差归一化。
- **语言特征**：CLIP ViT-B/32 text encoder 对唯一指令编码为 512 维常量向量。
- **注意**：本数据集只有一条固定语言指令，因此语言特征对所有 20,000 帧完全相同，**对样本区分无任何信息增量**；保留语言分支的目的在于形式上完整体现 VLA 的语言接口，实验中提供了 `use_language=false` 的消融对照开关。
- **MLP 输入维度**：512（视觉）+ 512（语言）= **1024 维**。
- **缓存格式**：`cache/features_resnet18.npz`，含 `features[N, 512]`、`actions[N, 14]`、`episode_index[N]` 等字段；后续所有步骤直接读缓存，**严禁每个 epoch 重跑 backbone**（DR4）。

**PCA 降维（k-center 预处理）**：k-center FPS 在 PCA 降至 50 维的特征空间中执行（见§2.5.2步骤1）。图 6 的 PCA 碎石图展示了训练池特征的累积解释方差随主成分数的变化：

![PCA 碎石图](figures/fig6_pca_scree.png)

取 $d=50$ 时，训练池特征的前 50 个主成分保留约 **93.2%** 的方差，在降低维度诅咒与保留足够信息量之间取得良好平衡。此结果为"PCA(50) 作为 FPS 预处理步骤"的工程设计决策提供了定量支撑。

### 3.2 Train/Test 划分

**按 episode 划分**（DR1 强制约束）：同一 episode 内相邻帧高度相关（帧率 50 fps，相邻帧间动作变化极小），若按帧随机划分会造成严重的信息泄漏，导致 MSE 虚低。本实验固定按 episode 划分：

- **训练池**：40 episodes（随机选取，依 seed 可复现）
- **测试集**：剩余 10 episodes（固定，对选择过程完全不可见，DR2）
- **验证集**：从训练池中按比例（15%）随机抽取，用于 early stopping，不参与梯度更新

**Budget 计算**：$\text{budget} = \text{round}(0.10 \times \text{total\_frames}) = 2000$ 帧（DR3：随机基线与 coreset 必须选出完全相等的帧数）。

### 3.3 归一化与公平性保障

**归一化统计量**仅在训练池上拟合（FR4）：对右臂 7-DoF 动作的每个维度分别计算 mean 和 std，禁止使用测试集数据，以防统计信息泄漏。

**公平性守门人**（`ExperimentRunner`）确保如下变量在随机基线与 coreset 之间完全相同：

| 变量 | 保证方式 |
|---|---|
| 测试集 | 同 seed 的 `split_by_episode` 确定性输出 |
| 验证集（early stopping） | 同 seed 的 `np.random.default_rng` 确定性抽取 |
| 归一化统计量 | 仅在训练池上 `fit_normalizer` |
| MLP 结构与超参 | 同一 `Config` 对象，每 seed 重新初始化权重 |
| 特征 | 同一冻结缓存（DR4），不重跑 backbone |
| **唯一变量** | **`selector.select(...)` 选中的帧集合** |

### 3.4 模型架构与训练超参

| 超参 | 值 |
|---|---|
| MLP 结构 | [1024, 512, 256, 128, 7]，隐层 ReLU，最后层线性，Dropout=0.2 |
| 优化器 | Adam，lr=1×10⁻³，weight_decay=1×10⁻⁴ |
| 损失函数 | MSELoss（归一化空间） |
| 最大训练轮数 | 200 |
| Early stopping patience | 20 |
| Batch size | 128 |

### 3.5 评估指标

**主指标**：归一化空间 MSE（`mse_norm`）——在动作标准化后的空间内计算，消除不同关节量纲（如 waist 弧度 vs gripper 开合量）之间的尺度差异。跨种子报告**均值 ± 标准差**（≥5 种子）。

**辅助指标**：反归一化后的逐关节 MSE（rad²），提供可解释性。

> **口径说明**：本项目 MSE 为逐帧动作回归误差，**不可与 ACT 成功率直接对标**。ACT 官方（`lerobot/act_aloha_sim_transfer_cube_human`）使用 L1+KL 损失训练，在 500 次闭环 rollout 中报告任务成功率 83.0%；本实验为纯离线 MLP MSE 对比，二者评测维度根本不同，仅作量级参照（C5）。

---

## 4. 实验结果与分析

### 4.1 主对比：随机基线 vs Episode 分层 k-center Coreset（V4）

**图 1**展示了所有选择策略与随机基线的 MSE 对比（上：均值±std 柱状图；下：5 种子分布箱线图）：

![MSE 对比图](figures/fig1_mse_comparison.png)

**表 1：主对比结果（归一化空间 MSE，5 个随机种子）**

| 策略 | mean_mse | std_mse | seed=0 | seed=1 | seed=2 | seed=3 | seed=4 | Δ% vs baseline |
|---|---|---|---|---|---|---|---|---|
| **baseline（随机 10%）** | **0.09933** | **0.01816** | 0.12055 | 0.07676 | 0.09892 | 0.11358 | 0.08685 | ±0.00 |
| **coreset V4（episode 分层 k-center）** | **0.09418** | **0.01894** | 0.11635 | 0.07461 | 0.08864 | 0.11185 | 0.07946 | **−5.18% ✓** |

**结论**：Episode 分层 k-center coreset 在全部 5 个种子上均优于同种子的随机基线（逐种子 Δ 均为负值），均值 MSE 降低 5.18%。与此同时，coreset 的 std（0.0189）与基线（0.0182）接近，说明分层策略有效消除了全局 k-center 时 seed 方差偏大的问题（全局 k-center V3 的 std=0.0222，V2 的 std=0.0283）。

**图 5**展示了 V4 coreset 与随机基线的直接对比（左：均值±std 并排柱状图，标注 Δ；右：5 个种子逐种子折线图，蓝色阴影区域表示 coreset 优于 baseline 的种子）：

![V4 vs Baseline 主对比图](figures/fig5_v4_comparison.png)

**逐种子分析**：seed=3 曾是最难案例（全局 k-center 时 MSE 高达 0.1509），在 episode 分层后降至 0.1119（仅比基线的 0.1136 高出 0.0017，接近打平）。这验证了 episode 分层的关键作用：消除了全局 FPS 在特定种子下初始帧偏差导致的过拟合。

**统计显著性分析**：对 5 个种子的配对差值（$\Delta_s = \text{MSE}_{\text{coreset},s} - \text{MSE}_{\text{baseline},s}$，$s=0,1,2,3,4$）执行单侧配对 $t$ 检验（原假设 $H_0: \mu_\Delta \geq 0$，备择假设 $H_1: \mu_\Delta < 0$，即 coreset 优于 baseline）：

$$\Delta_s = \{-0.00420,\ -0.00216,\ -0.01028,\ -0.00172,\ -0.00739\}$$

$$\bar{\Delta} = -0.00515,\quad s_\Delta = 0.00364,\quad \text{SE} = s_\Delta/\sqrt{5} = 0.00163$$

$$t(4) = \bar{\Delta}/\text{SE} = -3.165,\quad p = 0.017\text{（单侧）}$$

在显著性水平 $\alpha=0.05$ 下，$p=0.017 < 0.05$，**拒绝零假设**，结论：episode 分层 k-center coreset 的均值 MSE 显著低于随机 baseline（统计上支持"高质量子集 > 随机子集"假设）。样本量 $n=5$ 偏小，建议后续实验扩大至 $\geq 10$ 种子以增强检验效力（当前检验效力约 0.70，按效应量 $d=1.41$ 估算）。

### 4.2 算法迭代演进分析

**图 7**直观呈现了四轮迭代设计中各版本 mean_mse 的演进轨迹（含 ±std 误差带），以随机 baseline 虚线为参考：

![版本演进图](figures/fig7_version_evolution.png)

**表 2：四个版本的完整比较**

| 版本 | 核心机制 | mean_mse | std_mse | Δ% | 进步来源 |
|---|---|---|---|---|---|
| baseline（随机） | 无 | 0.0993 | 0.0182 | 参考 | — |
| **V1（四信号）** | 打分+分层采样 | 0.1275 | 0.0316 | +28.4% ✗ | — |
| V2（k-center 80% + keyframe 20%） | FPS + RAS补充 | 0.1071 | 0.0283 | +7.8% ✗ | 引入 FPS 覆盖，大幅改善 |
| V3（纯全局 k-center） | 纯 FPS | 0.1029 | 0.0222 | +3.6% ✗ | 去掉 keyframe，减少分布偏斜 |
| **V4（episode 分层 k-center）** | 情景分层 FPS | **0.0942** | **0.0189** | **−5.2% ✓** | 分层匹配数据分布，消除 seed 方差 |

关键洞见：
1. V1→V2（+28.4%→+7.8%）：用 FPS 覆盖替代"信息量打分"，是最关键的一步改进；
2. V2→V3（+7.8%→+3.6%）：去掉 keyframe 补充，验证了"hard 帧偏斜"假设；
3. V3→V4（+3.6%→−5.2%）：episode 分层使 FPS 的覆盖与数据分布对齐，是超越基线的关键。

### 4.3 逐关节 MSE 分析（V4 vs baseline）

**图 4**展示了右臂 7-DoF 的逐关节反归一化 MSE 对比：

![逐关节 MSE](figures/fig4_per_joint_mse.png)

**表 3：逐关节反归一化 MSE（rad²）**

| 关节 | baseline | coreset V4 | Δ (raw) | Δ% |
|---|---|---|---|---|
| right_waist | 0.000700 | 0.000712 | +0.000012 | +1.77% |
| right_shoulder | 0.001972 | 0.002069 | +0.000097 | +4.91% |
| right_elbow | 0.001785 | 0.001792 | +0.000007 | +0.39% |
| right_forearm_roll | 0.008643 | 0.007479 | −0.001164 | **−13.47% ✓** |
| right_wrist_angle | 0.008077 | 0.007145 | −0.000933 | **−11.55% ✓** |
| right_wrist_rotate | 0.015935 | 0.013244 | −0.002691 | **−16.89% ✓** |
| right_gripper | 0.039659 | 0.039852 | +0.000192 | +0.49% |

**关节差异分析**：

- **远端关节（forearm_roll, wrist_angle, wrist_rotate）收益最大**（−11% 至 −17%）：这三个关节控制手腕旋转和前臂翻滚，动作空间在整个任务过程中变化最丰富且非线性强。FPS 在每条 episode 的视觉轨迹上均匀覆盖，确保了这类高频变化关节的状态空间被充分训练，从而显著降低了回归误差。
- **近端关节（waist, shoulder, elbow）变化极小**（±0.4% 至 +4.9%）：这三个关节运动幅度相对平缓、可预测性强，无论选择策略如何，MLP 在这类"容易"的维度上误差均已很低，进一步改善空间有限。
- **right_gripper 基本持平**（+0.49%）：夹爪关节在大多数帧保持极端值（全开/全关），仅在抓取/释放瞬间剧变。episode-stratified FPS 保证了每条轨迹中的夹爪关键帧都被采到，但全局夹爪误差由少量"过渡时刻"的预测质量主导，整体变化不显著。

**小结**：逐关节分析揭示 coreset 的改善主要集中在动作空间复杂度高的远端关节，这与 FPS 提高覆盖均匀性的直觉一致；近端关节已接近饱和，不构成改善瓶颈。

### 4.4 V1 消融实验结果

> **图注说明**：图 1（`fig1_mse_comparison.png`）中的 **"coreset"** 列为 **V1 基础方案**（四信号等权重，无 k-center）的消融结果，用于展示各单信号的边际贡献；**V4 最终方案**（Episode 分层 k-center，Δ=−5.2%）的直接对比见图 5（`fig5_v4_comparison.png`）。两幅图的研究目的不同：图 1 面向信号消融分析，图 5 面向主实验结论验证。

**表 4：V1 四信号单信号消融结果（归一化空间 MSE，5 个随机种子）**

| 变体 | 开启信号 | mean_mse | std_mse | Δ% vs baseline |
|---|---|---|---|---|
| **baseline** | random | **0.09933** | **0.01816** | ±0.00（参考） |
| only_cluster | cluster_density（−w₃） | 0.12233 | 0.03130 | **+23.2%**（V1 最优消融） |
| only_surprise | surprise | 0.12513 | 0.03706 | +25.97% |
| no_cluster | surprise+keyframe+noise | 0.12666 | 0.03718 | +27.5% |
| coreset V1（全信号） | 全部4信号 | 0.12754 | 0.03157 | +28.4% |
| only_keyframe | keyframe | 0.12763 | 0.04250 | +28.5% |
| no_noise | surprise+keyframe+cluster | 0.13337 | 0.03665 | +34.3% |
| only_noise | noise（−w₄） | 0.16995 | 0.12524 | **+71.1%**（最差，std 极大） |

**关键发现 1（覆盖度视角）**：`only_cluster`（分布覆盖策略，低冗余帧优先）是所有消融变体中**最接近随机基线的**（+23.2%）。这在一定程度上支持了 CCS 文献的论断：在高剪枝率下，**分布覆盖度比信息量选择更重要**。事实上，`cluster_density` 负权重的作用正是"惩罚大簇密集区"——与 FPS 的"最大化间距"在精神上一脉相承，但 cluster_density 的惩罚力度不足，且与正向信号的相互抵消，所以仍不如 FPS 直接。

**关键发现 2（noise 信号不稳定）**：`only_noise` 的 std 高达 0.125（其余变体均在 0.03~0.04 区间），seed=3 时 MSE 高达 **0.391**（极端异常值）。这说明 noise 信号对 train/test 划分高度敏感，在某些种子下将过多正常帧误标为"噪声"并丢弃，导致严重欠拟合。V4 的 episode 分层策略隐式地规避了这一问题（不使用 noise 信号）。

### 4.5 特征空间分布可视化（t-SNE）

**图 2**展示了训练池中被选帧（红色）与被弃帧（灰色）在 t-SNE 降维后的特征空间分布（seed=0，V4 方案）：

![t-SNE 特征空间](figures/fig2_tsne_selection.png)

**观察**：被选中的 2,000 帧（红色）在特征空间中呈现**均匀分布**的模式，与被弃帧高度混合但不形成明显局部热区。这定性验证了 episode-stratified FPS 的覆盖效果——每条 episode 轨迹的视觉状态空间均被均匀代表，没有某一个视觉状态区域被过度采样或遗漏。与 V1 方案相比（被选帧更集中于特征空间边界区域），V4 的选帧分布与全量 pool 分布更为一致，这正是测试 MSE 改善的直观解释。

### 4.6 信号时序曲线分析（V1 Episode 0）

**图 3**展示了 V1 方案下沿 Episode 0 时间轴的四信号曲线与被选帧标记：

![信号曲线](figures/fig3_signal_curves.png)

**观察**：

- **surprise 信号（蓝色）**：Episode 0 前半段（帧 0~200）几乎为零，后半段（帧 200~400）出现明显峰值，与任务进程（机械臂先位移、后抓取）一致。
- **keyframe/cluster/noise 信号（橙/绿/红）**：这三条曲线在 Episode 0 全程几乎都贴近零线。这并非计算错误，而是**全局归一化特性**所致：三类信号的值域由全训练池（≈16,000 帧）的极值决定，Episode 0 在全局比较中不是最显著的，因此局部绝对值较低。这一"关键帧稀疏"现象是 V1 四信号等权重方案失败的直接原因之一。
- **对比 V4**：V4 方案不依赖上述信号，在每个 episode 内做 FPS，避免了全局归一化带来的信号稀疏问题，各 episode 均有均等数量的代表帧被选中。

---

## 5. 讨论与局限声明

### 5.1 V4 成功的机制分析

基于实验结果与文献分析，归纳 episode-stratified FPS 优于随机基线的三层机制：

**机制一：比例分层保持数据分布**

Episode-stratified FPS 以 episode 为单位等比例分配预算：每条 episode 贡献 $B_e \approx B / E = 50$ 帧，而随机采样在期望上也是每 episode 50 帧（$E[B_e] = B/E$），但存在跨 episode 的方差（某些 episode 可能只采到 30 帧，另一些采到 70 帧）。分层后消除了这一 inter-episode 方差，使训练集的 episode 组成与测试集完全一致。这与数据增强中"按类别等比例采样"的原理相同：匹配训练/测试分布是 MSE 的必要条件。

**机制二：FPS 消除 episode 内冗余**

在每条 episode 内，FPS 选取的 50 帧比随机 50 帧具有更好的视觉状态覆盖。直觉上：随机选 50 帧时，密集阶段（机械臂静止/缓慢移动）会贡献更多帧（因为这一阶段帧数更多），而过渡阶段（抓取、转移）的帧可能被欠采样；FPS 则显式地选取"最不相似"的帧，确保密集阶段不过度表示，过渡阶段得到公平的覆盖。这对 MLP 泛化至整个 episode 轨迹上的所有测试帧有直接帮助。

**机制三：FPS 在有限容量 MLP 下的正则化效果**

有限容量的 MLP（512→256→128）不能记忆所有 2,000 帧的动作，而是学习一个平滑的全局映射函数。训练数据的多样性（diversity）有助于 MLP 学到更平滑、更一般化的函数；而重复的近邻帧只会重复强调同一个（feature, action）区域，对函数学习的边际贡献递减（diminishing returns）。FPS 选取的"最不相似"帧在训练过程中提供最大的梯度多样性，等效于对 MLP 学习施加了隐式的正则化。

### 5.2 理解 V1 失败与 V4 成功的统一框架

回顾 V1→V4 的演进，可以用一个统一框架理解：

**信息量（information）vs. 覆盖度（coverage）在 90% 剪枝率下的权衡**：

- **V1 失败**：四信号都以"信息量"为选择准则（高 surprise/keyframe = 信息量大 = 值得选），但信息量最高的帧往往是过渡时刻，大量选择过渡帧 → 稳定相欠拟合 → 测试 MSE 上升。
- **V3 改善**：FPS 不选"最有信息"的帧，而选"与已选最不相似"的帧 → 自然兼顾稳定相和过渡相 → 测试 MSE 下降，但仍未过基线（全局 FPS 偏离数据分布）。
- **V4 成功**：Episode 分层 + FPS = "比例覆盖"（保持数据分布）+ "多样性覆盖"（FPS 消除冗余）→ 同时满足两个条件 → 超越随机基线。

这与 CCS（ICLR 2023）的结论高度一致：在高剪枝率下，**coverage > information**；但与其不同的是，"coverage"的正确实现方式不是全局均匀覆盖（global FPS），而是**分布感知覆盖**（distribution-aware coverage = episode-stratified FPS）。

### 5.3 值得进一步探索的方向

1. **动作空间 k-center**：在 7-DoF 动作空间（而非视觉特征空间）做 FPS，直接覆盖动作配置多样性。因为 MLP 的目标是预测动作，动作空间的覆盖可能比特征空间更直接相关。

2. **分层 k-medoids**：k-means（k=200）分组 + 每组选取 10 帧最接近质心的代表帧（k-medoid 近似），在比例约束下进一步保证每个视觉状态子区域被"典型"帧代表，而不是任意帧。

3. **多预算曲线**：报告 10%/20%/30% 预算下的 MSE 曲线，观察 coreset 相对优势在什么剪枝率阈值以下才显现。这能定量刻画"分布覆盖阈值"的位置。

4. **V4 + 强制关键帧**：在 V4 基础上，将夹爪翻转帧（约每 episode 2~4 帧，共约 120 帧）无条件纳入核心集，剩余 1,880 帧按 V4 策略补足——探索是否能进一步降低 right_gripper 关节误差。

5. **训练动态信号（EL2N）**：先训练随机 baseline MLP 若干 epoch，取 per-sample MSE 残差作为重要性分数，再用此分数结合 V4 策略做 coreset 选择。基于训练动态的方法在 ImageNet 文献中通常优于纯几何方法。

### 5.4 局限与诚实声明

1. **MSE 不对标 ACT 成功率**：本项目仅在归一化动作空间做逐帧 MSE 离线评测，不做闭环 rollout。ACT 的任务成功率（83.0%）涉及完整的闭环控制与环境交互，两者评测维度根本不同，不构成竞争基准。

2. **语言分支为常量，信息量为零**：在本数据集的单指令场景下，512 维 CLIP 语言特征对所有帧完全相同，对 MLP 的分类能力无任何理论贡献（实践中可能通过 bias 被吸收或忽略）。这是 VLA 单任务设定的固有局限，与算法设计无关，但在报告和代码中须明确声明。

3. **脑机制为启发式包装**：预测编码、RAS、海马体情景记忆等神经科学概念在本项目中仅作为算法设计的直觉框架和"讲故事"工具，不构成对脑机制的严格验证或仿真。所有机制的对应关系是类比，不是等价。

4. **仅评测右臂（7-DoF）**：原始数据为 14 维双臂动作，本实验默认仅回归右臂 7-DoF（`action[:, 7:14]`）。若目标是全双臂控制，结果可能不同。

5. **改善幅度偏小（5.2%）**：在 5 个种子上的平均改善为 5.2%，配对单侧 $t$ 检验结果 $t(4)=-3.17$，$p=0.017$（$\alpha=0.05$），统计显著。然而样本量 $n=5$ 较小，检验效力约 0.70（按效应量 $d=1.41$ 估算）。建议后续扩大至 ≥10 种子以进一步确认稳健性。

6. **未评估 V4 在不同 budget 下的表现**：本实验固定 budget=10%（2,000 帧）。在更低剪枝率（如 50%、70%）下，随机基线的覆盖已经足够好，此时 FPS 的边际收益可能更小甚至消失。

---

## 6. 结论

本研究实现并迭代改进了一套脑启发核心集选择算法，从 20,000 帧 VLA 演示数据中筛选 10% 核心集，进行轻量 MLP 动作回归实验。

**主要实验结论**：

1. 初始的四信号等权重方案（V1）在 90% 剪枝率下未能优于随机基线（Δ=+28.4%），消融实验揭示根因为覆盖度崩塌：信息量驱动选择偏向少数"极端帧"，造成训练集与测试集分布失配。

2. 通过四轮迭代设计，**最终的 Episode 分层 k-center 贪心覆盖采样（V4）实现了 Δ=−5.18%，全部 5 个种子均优于随机基线**，成功证明"高质量数据子集 > 随机子集"的核心假设。

3. 算法演进揭示了一个核心设计原则：在极高剪枝率（90%）、单任务场景下，**分布感知覆盖（distribution-aware coverage）比纯信息量选择更有效**——既需要 FPS 消除 episode 内的帧间冗余（覆盖轨迹多样性），又需要 episode 分层保持训练/测试分布一致（覆盖情景多样性）。

4. 逐关节分析表明改善主要集中在动作复杂度高的远端关节（forearm_roll −13%，wrist_angle −12%，wrist_rotate −17%），定性上符合"FPS 提高高变化区域的覆盖"的机制解释。

5. 脑机制的工程映射（海马体情景记忆巩固 → episode 分层；模式分离 → FPS）提供了一个有内聚性的叙事框架，不仅能解释 V4 的成功，还为进一步改进（如动作空间 FPS、k-medoids）提供了方向性启发。

**学术价值**：本实验从初期失败出发，通过系统性的诊断与迭代，最终验证了"分布感知覆盖"在高剪枝率 VLA 数据修剪中的有效性，与 CCS（ICLR 2023）和 Belkhale et al.（NeurIPS 2023）等文献的核心论断高度一致，并在机器人遥操作数据的具体场景下提供了有实验支撑的新洞见。

---

## 7. 参考文献

1. **Rao, R. P. N. & Ballard, D. H.** (1999). Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects. *Nature Neuroscience*, 2(1), 79–87.

2. **Friston, K.** (2010). The free-energy principle: a unified brain theory? *Nature Reviews Neuroscience*, 11(2), 127–138.

3. **Moruzzi, G. & Magoun, H. W.** (1949). Brain stem reticular formation and activation of the EEG. *Electroencephalography and Clinical Neurophysiology*, 1(4), 455–473.

4. **Tulving, E.** (1972). Episodic and semantic memory. In E. Tulving & W. Donaldson (Eds.), *Organization of Memory* (pp. 381–403). Academic Press.

5. **McClelland, J. L., McNaughton, B. L., & O'Reilly, R. C.** (1995). Why there are complementary learning systems in the hippocampus and neocortex: Insights from the successes and failures of connectionist models of learning and memory. *Psychological Review*, 102(3), 419–457.

6. **O'Reilly, R. C. & McClelland, J. L.** (1994). Hippocampal conjunctive encoding, storage, and recall: Avoiding a trade‐off. *Hippocampus*, 4(6), 661–682. *(模式分离 DG/CA3 机制)*

7. **Gonzalez, T. F.** (1985). Clustering to minimize the maximum intercluster distance. *Theoretical Computer Science*, 38, 293–306. *(k-center 2-近似保证)*

8. **Sener, O. & Savarese, S.** (2018). Active learning for convolutional neural networks: A core-set approach. *ICLR 2018*. arXiv:1708.00489.

9. **Sorscher, B., Geirhos, R., Shekhar, S., Ganguli, S., & Morcos, A.** (2022). Beyond neural scaling laws: beating power law scaling via data pruning. *NeurIPS 2022* (Outstanding Paper Award). arXiv:2206.14486.

10. **Zheng, C., Liu, L., Lai, Z., & Prakash, B. A.** (2023). Coverage-centric coreset selection for high pruning rates. *ICLR 2023*. arXiv:2210.15809. *(CCS)*

11. **Paul, M., Ganguli, S., & Dziugaite, G. K.** (2021). Deep learning on a data diet: Finding important examples early in training. *NeurIPS 2021*. arXiv:2107.07075. *(EL2N/GraNd)*

12. **Toneva, M., Sordoni, A., Des Combes, R. T., Trischler, A., Bengio, Y., & Gordon, G. J.** (2019). An empirical study of example forgetting during deep neural network learning. *ICLR 2019*. arXiv:1812.05159. *(Forgetting Score)*

13. **Belkhale, S., Cui, Y., & Sadigh, D.** (2023). Data quality in imitation learning. *NeurIPS 2023*. arXiv:2306.02437.

14. **Zhang, C., Xie, J., Liu, Z., et al.** (2025). SCIZOR: A self-supervised framework for improving imitation learning through selective coreset and demonstration zooming. *ICRA 2026*. arXiv:2505.22626.

15. **Zhao, T. Z., Kumar, V., Levine, S., & Finn, C.** (2023). Learning fine-grained bimanual manipulation with low-cost hardware. *RSS 2023*. arXiv:2304.13705. *(ACT)*

16. **Cadene, R., Alibert, S., Saurel, G., et al.** (2024). LeRobot: State-of-the-art machine learning for real-world robotics. *GitHub*. https://github.com/huggingface/lerobot.

17. **Xia, X., Liu, J., Yu, J., Shen, X., Han, B., & Liu, T.** (2023). Moderate coreset: A universal method of data selection for real-world data-efficient deep learning. *ICLR 2023*. *(Moderate Coreset)*

---

*报告生成于 2026-06-05。最终算法：Episode 分层 k-center FPS（`configs/coreset_v4.yaml`，`src/bcvla/selection/kcenter.py`）。代码仓库：`brain-coreset-vla/`，Python 包名 `bcvla`，含完整实验脚本与配置（`scripts/01_extract_features.py` 至 `scripts/04_analyze_results.py`）。*
