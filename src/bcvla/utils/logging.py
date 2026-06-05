"""bcvla.utils.logging: 统一日志配置。

使用方式::

    from bcvla.utils.logging import get_logger
    logger = get_logger(__name__)
    logger.info("特征缓存加载完毕，shape=%s", features.shape)

设计说明：
    - 所有模块通过 ``get_logger(__name__)`` 获取独立 Logger，名称即模块路径
      （如 ``bcvla.data.features``），方便按模块过滤日志。
    - 同名重复调用返回同一 Logger 实例，避免重复添加 handler 导致日志重复打印。
    - 不向 root logger 传播（propagate=False），避免与用户自定义日志配置冲突。
"""

# 注意：此文件名为 logging.py，但 ``import logging`` 使用绝对导入，
# 指向 Python 标准库的 logging，与本模块路径（bcvla.utils.logging）无冲突。
import logging
import sys

# ─────────────────────── 全局配置 ────────────────────────────────────────

# 统一格式：时间戳 + 级别 + 模块名 + 消息
_FORMATTER = logging.Formatter(
    fmt="%(asctime)s [%(levelname)-8s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# 已创建的 Logger 缓存（name → Logger）
_loggers: dict[str, logging.Logger] = {}


# ─────────────────────── 公共接口 ────────────────────────────────────────

def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """返回已配置好 StreamHandler 的 Logger，同名调用共享同一实例。

    Args:
        name:  Logger 名称。推荐传 ``__name__``（即模块路径）。
        level: 日志级别，默认 ``logging.INFO``。
               可用值：``logging.DEBUG / INFO / WARNING / ERROR``。

    Returns:
        配置好 stdout StreamHandler 与格式化器的 :class:`logging.Logger`。
    """
    if name in _loggers:
        return _loggers[name]

    logger = logging.getLogger(name)
    logger.setLevel(level)

    # 仅在还没有 handler 时添加，防止重复调用导致日志重复输出
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)
        handler.setFormatter(_FORMATTER)
        logger.addHandler(handler)

    # 不向 root logger 传播，避免与外部日志配置产生双份输出
    logger.propagate = False

    _loggers[name] = logger
    return logger
