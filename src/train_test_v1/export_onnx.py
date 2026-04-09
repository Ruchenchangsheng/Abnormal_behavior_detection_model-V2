# -*- coding: utf-8 -*-
from __future__ import annotations

"""V2 ONNX 导出脚本。

用于把训练好的 PyTorch 权重导出为部署侧可用的 ONNX 文件。
"""

from pathlib import Path

import numpy as np
import torch

from config import EXPORT_DIR, FEATURE_DIR, LABELS_NPZ_PATH, MODEL_DIR, TARGET_FPS, WIN_SEC
from dataset import load_labels_pack
from model_seq import HybridSeqModel
from run_settings import EXPORT_ONNX_INPUT_MODEL_PATH, EXPORT_ONNX_OUTPUT_PATH


SEQ = int(round(WIN_SEC * TARGET_FPS))


def load_model(ckpt_path: str | Path, in_dim: int, n_classes: int):
    """加载训练权重，构建与训练端一致的网络结构。

    输入可以是：
    - .ckpt：Lightning checkpoint
    - .pth：纯 state_dict
    - .pt：纯 state_dict 或自定义保存包
    """
    model = HybridSeqModel(in_dim, n_classes)
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    cleaned = {}
    for key, value in state_dict.items():
        cleaned[key.replace("model.", "", 1) if key.startswith("model.") else key] = value
    model.load_state_dict(cleaned, strict=False)
    model.eval()
    return model


def main():
    """导出入口：自动读取一个样本确定输入维度。

    这里的“输入模型文件”建议优先使用 .pth；
    导出的“结果文件”必须是 .onnx，因为目标是生成 ONNX 计算图。
    """
    ckpt_path = Path(EXPORT_ONNX_INPUT_MODEL_PATH) if EXPORT_ONNX_INPUT_MODEL_PATH.strip() else Path(MODEL_DIR / "best_state.pth")
    output = Path(EXPORT_ONNX_OUTPUT_PATH) if EXPORT_ONNX_OUTPUT_PATH.strip() else Path(EXPORT_DIR / "best_v2.onnx")

    feature_files = sorted(Path(FEATURE_DIR).glob("*.npz"))
    if not feature_files:
        raise FileNotFoundError(f"no feature npz found in {FEATURE_DIR}")
    sample = np.load(str(feature_files[0]), allow_pickle=True)
    in_dim = int(sample["norm_feats"].shape[1] if "norm_feats" in sample else sample["feats"].shape[1])
    _, labels_key = load_labels_pack(LABELS_NPZ_PATH)

    model = load_model(ckpt_path, in_dim=in_dim, n_classes=len(labels_key))
    dummy = torch.randn(1, SEQ, in_dim)

    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(output),
        input_names=["x"],
        output_names=["logits"],
        dynamic_axes={"x": {0: "B"}, "logits": {0: "B"}},
        opset_version=17,
    )
    print(f"[onnx] saved {output}")


if __name__ == "__main__":
    main()
