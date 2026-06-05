#!/usr/bin/env python
"""脚本01：从 LeRobot 数据集提取视觉+语言特征并缓存到磁盘。

**只需运行一次（DR4）**：backbone 特征离线缓存，后续所有步骤直接读缓存，
严禁每个 epoch 重跑 backbone。

运行方式（从 brain-coreset-vla/ 目录）::

    python scripts/01_extract_features.py               # 使用 default.yaml
    python scripts/01_extract_features.py --config configs/clip.yaml

产物
-----
``cfg.feature.cache_path``（默认 ``cache/features_resnet18.npz``）

内存策略
---------
每次缓存 ``extract_batch_size``（默认 64）帧原图（[3,480,640] float32），
调用一次 ``encode_images`` 后立即释放原图张量，只保留 [B,512] 特征向量。
全程峰值内存约为 64 × 3.5 MB ≈ 224 MB（单批原图）+ 少量特征缓存。
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from bcvla.config import load_config
from bcvla.data.cache import save_cache
from bcvla.data.features import build_visual_encoder, encode_images, encode_language
from bcvla.data.loader import iter_frames, load_lerobot
from bcvla.utils.logging import get_logger
from bcvla.utils.seed import set_seed

logger = get_logger(__name__)


def _get_task_instruction(ds) -> str:
    """从数据集元数据中读取 task_index=0 对应的语言指令。

    lerobot 0.5.1 将指令存在 ``ds.meta.tasks`` DataFrame 的索引列；
    若结构不符则回退到硬编码的数据集描述。
    """
    try:
        tasks_df = ds.meta.tasks  # pandas.DataFrame，index=指令文本, col=task_index
        instruction = tasks_df[tasks_df["task_index"] == 0].index[0]
        logger.info("从数据集元数据读取指令：%r", instruction[:80])
        return str(instruction)
    except Exception as exc:
        fallback = "Pick up the cube with the right arm and transfer it to the other arm."
        logger.warning(
            "无法从 ds.meta.tasks 读取指令（%s），使用回退字符串：%r",
            exc,
            fallback,
        )
        return fallback


def main() -> None:
    parser = argparse.ArgumentParser(description="提取视觉/语言特征并缓存（只需运行一次）")
    parser.add_argument(
        "--config", type=str, default=None,
        help="覆写配置 YAML 路径（相对于项目根）；未指定则使用 configs/default.yaml"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)

    t_total = time.perf_counter()
    logger.info(
        "P1T3 特征提取开始  backbone=%s  extract_batch=%d  use_language=%s",
        cfg.feature.backbone,
        cfg.feature.extract_batch_size,
        cfg.feature.use_language,
    )

    # ── 1. 加载数据集 ──────────────────────────────────────────────────────────
    ds = load_lerobot(repo_id=cfg.data.repo_id)

    # ── 2. 构建冻结的视觉编码器 ────────────────────────────────────────────────
    encoder = build_visual_encoder(cfg.feature.backbone)
    logger.info("视觉编码器：%r", encoder)

    # ── 3. 遍历全量帧，分批编码（内存高效策略）────────────────────────────────
    n_total = ds.num_frames
    batch_sz = cfg.feature.extract_batch_size

    # 收集中间结果的列表
    all_features:      list[np.ndarray] = []  # 每批 [B, 512]
    all_actions:       list[np.ndarray] = []  # 每帧 [14]
    all_states:        list[np.ndarray] = []  # 每帧 [14]
    all_episode_index: list[int] = []
    all_frame_index:   list[int] = []

    # 批缓冲区（暂存原图；满 batch_sz 或到末尾则编码后清空）
    buf_imgs:    list[torch.Tensor] = []  # 每帧 [3, H, W] float32

    def _flush_buffer() -> None:
        """将缓冲区中的图像批量编码，结果追加到 all_features，然后清空缓冲区。"""
        if not buf_imgs:
            return
        imgs_tensor = torch.stack(buf_imgs)                       # [B, 3, H, W]
        feats = encode_images(encoder, imgs_tensor, batch_size=len(buf_imgs))  # [B, 512]
        all_features.append(feats)
        buf_imgs.clear()

    t_iter = time.perf_counter()
    with tqdm(total=n_total, desc="提取特征", unit="帧", dynamic_ncols=True) as pbar:
        for frame in iter_frames(ds):
            buf_imgs.append(frame.image)                  # [3, H, W] float32, [0,1]
            all_actions.append(frame.action.numpy())      # [14]
            all_states.append(frame.state.numpy())        # [14]
            all_episode_index.append(frame.episode_index)
            all_frame_index.append(frame.frame_index)

            if len(buf_imgs) >= batch_sz:
                _flush_buffer()

            pbar.update(1)

    _flush_buffer()  # 处理最后不满一批的帧

    elapsed_iter = time.perf_counter() - t_iter
    logger.info(
        "帧遍历 + 特征编码完毕，耗时 %.1f s  (%.1f 帧/s)",
        elapsed_iter,
        n_total / elapsed_iter,
    )

    # ── 4. 合并所有批次结果 ────────────────────────────────────────────────────
    features      = np.concatenate(all_features, axis=0).astype(np.float32)  # [N, 512]
    actions       = np.stack(all_actions).astype(np.float32)                 # [N, 14]
    states        = np.stack(all_states).astype(np.float32)                  # [N, 14]
    episode_index = np.array(all_episode_index, dtype=np.int64)              # [N]
    frame_index   = np.array(all_frame_index,   dtype=np.int64)              # [N]

    assert features.shape == (n_total, 512),     f"特征形状异常: {features.shape}"
    assert actions.shape  == (n_total, 14),      f"动作形状异常: {actions.shape}"
    assert len(np.unique(episode_index)) == 50,  f"episode 数量异常: {np.unique(episode_index)}"
    logger.info(
        "数组合并完毕  features=%s  actions=%s  episodes=0..%d",
        features.shape, actions.shape, episode_index.max(),
    )

    # ── 5. 语言特征（单指令=常量，DR4：只计算一次）────────────────────────────
    if cfg.feature.use_language:
        instruction = _get_task_instruction(ds)
        lang_feat = encode_language(instruction)  # [512] float32, L2 归一化
        logger.info(
            "语言特征已编码（常量，对 %d 帧相同）：[%s...]",
            n_total,
            ", ".join(f"{x:.3f}" for x in lang_feat[:4]),
        )
    else:
        lang_feat = np.zeros(512, dtype=np.float32)
        logger.info("use_language=false，语言特征置零 [512]")

    # ── 6. 保存缓存 ────────────────────────────────────────────────────────────
    cache_path = Path(cfg.feature.cache_path)
    meta = {
        "backbone":    cfg.feature.backbone,
        "use_language": cfg.feature.use_language,
        "n_frames":    int(n_total),
        "n_episodes":  int(ds.num_episodes),
        "action_dim":  14,
        "repo_id":     cfg.data.repo_id,
    }
    save_cache(
        cache_path,
        features=features,
        actions=actions,
        states=states,
        episode_index=episode_index,
        frame_index=frame_index,
        lang_feat=lang_feat,
        meta=meta,
    )

    elapsed_total = time.perf_counter() - t_total
    logger.info(
        "P1T3 完成  缓存路径：%s  总耗时 %.1f s",
        cache_path, elapsed_total,
    )


if __name__ == "__main__":
    main()
