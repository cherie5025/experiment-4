# utils/logger.py（如果不存在则创建）
"""
日志配置模块
"""
import logging
import sys
from pathlib import Path
import config


def setup_logger(name: str = None, log_file: str = None, level: int = logging.INFO):
    """
    设置日志记录器

    Args:
        name: 日志记录器名称
        log_file: 日志文件路径
        level: 日志级别

    Returns:
        logging.Logger 实例
    """
    logger = logging.getLogger(name or __name__)
    logger.setLevel(level)

    # 清除现有处理器
    logger.handlers.clear()

    # 控制台处理器
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)

    # 文件处理器（如果提供了日志文件）
    if log_file:
        log_path = Path(config.LOG_DIR) / log_file
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_path, encoding='utf-8')
        file_handler.setLevel(level)

    # 格式化器
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    console_handler.setFormatter(formatter)
    if log_file:
        file_handler.setFormatter(formatter)

    # 添加处理器
    logger.addHandler(console_handler)
    if log_file:
        logger.addHandler(file_handler)

    return logger


# 默认日志记录器
default_logger = setup_logger()


# 日志装饰器
def log_function_call(logger=None):
    """
    函数调用日志装饰器

    Args:
        logger: 日志记录器，如果为None则使用默认记录器
    """
    if logger is None:
        logger = default_logger

    def decorator(func):
        def wrapper(*args, **kwargs):
            logger.debug(f"调用函数: {func.__name__}")
            try:
                result = func(*args, **kwargs)
                logger.debug(f"函数完成: {func.__name__}")
                return result
            except Exception as e:
                logger.error(f"函数 {func.__name__} 失败: {e}", exc_info=True)
                raise

        return wrapper

    return decorator


# 彩色日志（可选）
class ColoredFormatter(logging.Formatter):
    """彩色日志格式化器"""

    COLORS = {
        'DEBUG': '\033[94m',  # 蓝色
        'INFO': '\033[92m',  # 绿色
        'WARNING': '\033[93m',  # 黄色
        'ERROR': '\033[91m',  # 红色
        'CRITICAL': '\033[95m',  # 紫色
        'RESET': '\033[0m'  # 重置
    }

    def format(self, record):
        levelname = record.levelname
        if levelname in self.COLORS:
            record.levelname = f"{self.COLORS[levelname]}{levelname}{self.COLORS['RESET']}"
            record.msg = f"{self.COLORS[levelname]}{record.msg}{self.COLORS['RESET']}"
        return super().format(record)


def setup_colored_logger(name: str = None):
    """
    设置彩色日志记录器

    Args:
        name: 日志记录器名称

    Returns:
        logging.Logger 实例
    """
    logger = logging.getLogger(name or __name__)
    logger.setLevel(logging.INFO)

    # 清除现有处理器
    if logger.handlers:
        logger.handlers.clear()

    # 控制台处理器
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)

    # 彩色格式化器
    formatter = ColoredFormatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    return logger


# 测试
if __name__ == "__main__":
    logger = setup_logger("test_logger", "test.log")

    logger.debug("这是一条调试信息")
    logger.info("这是一条普通信息")
    logger.warning("这是一条警告信息")
    logger.error("这是一条错误信息")
    logger.critical("这是一条严重信息")

    # 测试彩色日志
    colored_logger = setup_colored_logger("colored_logger")
    colored_logger.info("这是一条彩色信息")