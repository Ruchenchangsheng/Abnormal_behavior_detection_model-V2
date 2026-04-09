from __future__ import annotations

"""消融实验统一评估工具。

在主项目事件评估逻辑之上，补充：
- 逐类别事件 F1
- 参数量统计
- 推理时延估计
"""

import time

import numpy as np
import torch

from ablation_common import REPORT_LABELS, model_display_name
from ablation_models import count_parameters
from ablation_runtime import evaluate_model_on_videos, event_counts, split_train_val_ids


def compute_per_label_event_f1(pred_by_video: dict, gt_by_video: dict, labels: list[str]) -> dict[str, dict[str, float]]:
    """分别统计每个类别的事件级 Precision / Recall / F1。"""
    out = {}
    for label in labels:
        tp = 0
        pred_total = 0
        gt_total = 0
        for vid, gt_events in gt_by_video.items():
            pred_events = pred_by_video.get(vid, {})
            part_tp, part_pred, part_gt = event_counts(
                {label: pred_events.get(label, [])},
                {label: gt_events.get(label, [])},
                iou_thr=0.5,
            )
            tp += part_tp
            pred_total += part_pred
            gt_total += part_gt

        precision = tp / max(1, pred_total)
        recall = tp / max(1, gt_total)
        f1 = 2 * precision * recall / max(1e-9, precision + recall)
        out[label] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "tp": int(tp),
            "pred_total": int(pred_total),
            "gt_total": int(gt_total),
        }
    return out


def measure_latency_ms(model, seq_len: int, in_dim: int, device: str, repeats: int = 20, warmup: int = 5) -> float:
    """粗略估计单样本前向推理时延，单位为毫秒。"""
    model.eval()
    x = torch.randn(1, seq_len, in_dim, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(repeats):
            _ = model(x)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        end = time.perf_counter()
    return float((end - start) * 1000.0 / max(1, repeats))


def split_video_ids(split_name: str):
    """复用主项目的 cross-subject 划分结果。"""
    train_ids, val_ids = split_train_val_ids()
    if split_name == "train":
        return train_ids
    if split_name == "val":
        return val_ids
    raise ValueError(f"unsupported split={split_name}")


def evaluate_ablation_model(model, cfg, labels_key: list[str], in_dim: int, split_name: str = "val") -> dict:
    """对单个消融模型执行统一评估，并输出结构化结果。"""
    video_ids = split_video_ids(split_name)
    metrics = evaluate_model_on_videos(
        model,
        video_ids,
        labels_key,
        labels_npz_path=cfg.labels_npz_path,
        feature_dir=cfg.feature_dir,
        device=cfg.device,
    )
    per_label = compute_per_label_event_f1(metrics["pred_by_video"], metrics["gt_by_video"], labels_key)
    latency_ms = measure_latency_ms(
        model,
        seq_len=int(round(cfg.win_sec * cfg.target_fps)),
        in_dim=in_dim,
        device=cfg.device,
    )

    per_video_counts = {}
    for vid, gt_events in metrics["gt_by_video"].items():
        pred_events = metrics["pred_by_video"].get(vid, {})
        per_video_counts[vid] = {
            "pred_event_count": int(sum(len(v) for v in pred_events.values())),
            "gt_event_count": int(sum(len(v) for v in gt_events.values())),
        }

    return {
        "model_type": cfg.model_type,
        "model_name": model_display_name(cfg.model_type),
        "seed": cfg.seed,
        "split": split_name,
        "event_f1": float(metrics["event_F1"]),
        "precision": float(metrics["event_precision"]),
        "recall": float(metrics["event_recall"]),
        "frame_mAP": float(metrics["frame_mAP"]),
        "frame_f1": float(metrics["frame_F1"]),
        "per_label_event_f1": per_label,
        "reported_label_event_f1": {label: per_label[label]["f1"] for label in REPORT_LABELS},
        "params": int(count_parameters(model)),
        "inference_latency_ms": float(latency_ms),
        "per_video_event_counts": per_video_counts,
    }
