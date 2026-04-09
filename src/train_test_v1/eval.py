# -*- coding: utf-8 -*-
from __future__ import annotations

"""V2 模型评估脚本。

支持读取训练得到的 checkpoint，在 train/val 划分上输出：
- frame mAP
- frame F1
- event Precision / Recall / F1
- 每类近似 AP 和 PR 曲线
"""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from config import FEATURE_DIR, LABELS_NPZ_PATH, MODEL_DIR, REPORT_DIR
from dataset import load_labels_pack, split_train_val_ids
from metrics_events import evaluate_model_on_videos
from model_seq import HybridSeqModel
from run_settings import EVAL_MODEL_PATH, EVAL_SPLIT


def load_model(ckpt_path: str | Path, in_dim: int, n_classes: int):
    """加载模型权重。

    这里兼容三种输入：
    - .ckpt：PyTorch Lightning 完整 checkpoint
    - .pth：纯 state_dict
    - .pt：纯 state_dict 或自定义保存包
    """
    model = HybridSeqModel(in_dim, n_classes)
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    cleaned = {}
    for key, value in state_dict.items():
        cleaned[key.replace("model.", "", 1) if key.startswith("model.") else key] = value
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    if missing or unexpected:
        print(f"[warn] missing={missing} unexpected={unexpected}")
    model.eval()
    return model


def main():
    """评估入口：读取 run_settings.py 中配置的 checkpoint 和划分。"""
    ckpt_path = Path(EVAL_MODEL_PATH) if EVAL_MODEL_PATH.strip() else Path(MODEL_DIR / "best_state.pth")
    split_name = EVAL_SPLIT.strip().lower() if EVAL_SPLIT else "val"
    if split_name not in {"train", "val"}:
        raise ValueError(f"EVAL_SPLIT must be 'train' or 'val', got: {EVAL_SPLIT}")

    pack, labels_key = load_labels_pack(LABELS_NPZ_PATH)
    train_ids, val_ids = split_train_val_ids()
    video_ids = train_ids if split_name == "train" else val_ids
    if not video_ids:
        raise RuntimeError(f"{split_name} split is empty")

    sample_path = Path(FEATURE_DIR) / f"{video_ids[0]}.npz"
    sample = np.load(str(sample_path), allow_pickle=True)
    in_dim = int(sample["norm_feats"].shape[1] if "norm_feats" in sample else sample["feats"].shape[1])

    model = load_model(ckpt_path, in_dim=in_dim, n_classes=len(labels_key))
    metrics = evaluate_model_on_videos(
        model,
        video_ids,
        labels_key,
        labels_npz_path=str(LABELS_NPZ_PATH),
        feature_dir=str(FEATURE_DIR),
        device="cpu",
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = REPORT_DIR / f"summary_{split_name}.json"
    summary = {
        "frame_mAP": metrics["frame_mAP"],
        "frame_F1": metrics["frame_F1"],
        "event_precision": metrics["event_precision"],
        "event_recall": metrics["event_recall"],
        "event_F1": metrics["event_F1"],
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    with (REPORT_DIR / f"per_class_ap_{split_name}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "approx_AP"])
        for idx, label in enumerate(labels_key):
            writer.writerow([label, f"{metrics['per_class_ap'][idx]:.6f}"])

    for label, (precision, recall, _thresholds) in metrics["pr"].items():
        plt.figure(figsize=(5, 4))
        plt.plot(recall, precision)
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title(label)
        plt.tight_layout()
        plt.savefig(REPORT_DIR / f"pr_{label}_{split_name}.png")
        plt.close()

    print(
        f"[eval] split={split_name} frame_mAP={metrics['frame_mAP']:.4f} "
        f"frame_F1={metrics['frame_F1']:.4f} event_F1={metrics['event_F1']:.4f}"
    )
    print(f"[eval] summary={summary_path}")


if __name__ == "__main__":
    main()
