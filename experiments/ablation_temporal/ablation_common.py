from __future__ import annotations

"""消融实验公共工具。

这里放路径创建、随机种子、日志、JSON 读写和模型名称映射等通用逻辑。
"""

import json
import logging
from pathlib import Path
import random

import numpy as np
import torch

from ablation_settings import ABLATION_OUTPUT_ROOT


OUTPUT_ROOT = ABLATION_OUTPUT_ROOT

SUPPORTED_MODEL_TYPES = ("mstcn", "mstcn_transformer", "mstcn_mamba")
PAPER_MODEL_NAMES = {
    "mstcn": "MS-TCN",
    "mstcn_transformer": "MS-TCN + Transformer",
    "mstcn_mamba": "MS-TCN + Mamba",
}
REPORT_LABELS = [
    "gaze_deviation",
    "unauthorized_person_presence",
    "leave_seat",
    "face_not_visible",
]


def ensure_dir(path: str | Path) -> Path:
    """确保目录存在，并返回标准化后的 Path 对象。"""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_seed(seed: int):
    """固定 Python / NumPy / PyTorch 的随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_json(payload: dict, path: str | Path):
    """以 UTF-8 JSON 形式保存结果字典。"""
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def load_json(path: str | Path) -> dict:
    """读取 JSON 文件并返回字典。"""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def model_display_name(model_type: str) -> str:
    """把内部模型名映射成论文展示名。"""
    return PAPER_MODEL_NAMES.get(model_type, model_type)


def setup_logger(log_path: str | Path, logger_name: str) -> logging.Logger:
    """创建同时输出到控制台和文件的 logger。"""
    logger = logging.getLogger(logger_name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    log_path = Path(log_path)
    ensure_dir(log_path.parent)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)

    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)
    logger.propagate = False
    return logger


def numeric_or_none(value):
    """把字符串数值安全转换为 float，TODO/missing 则返回 None。"""
    if value in (None, "", "TODO", "missing"):
        return None
    try:
        return float(value)
    except Exception:
        return None


def device_string() -> str:
    """根据当前环境返回默认运行设备字符串。"""
    return "cuda" if torch.cuda.is_available() else "cpu"
