# -*- coding: utf-8 -*-
from __future__ import annotations

"""V2 评估逻辑。

同时提供逐帧指标和事件级指标：
- 逐帧 mAP / F1
- 基于 enter/exit 阈值和最小时长约束的事件级 Precision / Recall / F1
"""

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve
import torch

from config import ENTER_THR, EXIT_THR, FEATURE_DIR, LABELS_NPZ_PATH, MIN_DUR, STEP_SEC, TARGET_FPS, WIN_SEC
from dataset import load_labels_pack, load_video_arrays


def probs_to_events(
    probs: np.ndarray,
    labels_key: list[str],
    enter_thr: float = ENTER_THR,
    exit_thr: float = EXIT_THR,
    min_dur: dict | None = None,
    fps: int = TARGET_FPS,
    class_mask: np.ndarray | None = None,
):
    """把逐帧概率序列转换成事件段列表。"""
    min_dur = min_dur or MIN_DUR
    probs = np.asarray(probs, dtype=np.float32)
    if class_mask is not None:
        valid = np.asarray(class_mask, dtype=np.float32) > 0.5
        probs = np.where(valid, probs, 0.0)

    T, C = probs.shape
    events = {lb: [] for lb in labels_key}
    for j, label in enumerate(labels_key):
        on = False
        start = 0
        for t in range(T):
            p = float(probs[t, j])
            if not on and p >= enter_thr:
                on = True
                start = t
            elif on and p < exit_thr:
                end = t
                dur = (end - start) / float(fps)
                if dur >= float(min_dur.get(label, 0.3)):
                    events[label].append((start / float(fps), end / float(fps)))
                on = False
        if on:
            end = T
            dur = (end - start) / float(fps)
            if dur >= float(min_dur.get(label, 0.3)):
                events[label].append((start / float(fps), end / float(fps)))
    return events


def iou_1d(a, b):
    """计算两个一维时间段的 IoU。"""
    start = max(a[0], b[0])
    end = min(a[1], b[1])
    inter = max(0.0, end - start)
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def event_counts(pred: dict, gt: dict, iou_thr: float = 0.5):
    """统计事件级 TP、预测总数和标注总数。"""
    tp = 0
    pred_total = 0
    gt_total = 0
    for label in gt.keys():
        pred_events = pred.get(label, [])
        gt_events = gt.get(label, [])
        pred_total += len(pred_events)
        gt_total += len(gt_events)
        used = set()
        for event in pred_events:
            for idx, gt_event in enumerate(gt_events):
                if idx in used:
                    continue
                if iou_1d(event, gt_event) >= iou_thr:
                    tp += 1
                    used.add(idx)
                    break
    return tp, pred_total, gt_total


def event_f1(pred: dict, gt: dict, iou_thr: float = 0.5):
    """计算单个视频或单组事件的 Precision / Recall / F1。"""
    tp, pred_total, gt_total = event_counts(pred, gt, iou_thr=iou_thr)
    precision = tp / max(1, pred_total)
    recall = tp / max(1, gt_total)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return precision, recall, f1


def aggregate_event_f1(pred_by_video: dict[str, dict], gt_by_video: dict[str, dict], iou_thr: float = 0.5):
    """在多段视频上汇总事件级指标。"""
    tp = 0
    pred_total = 0
    gt_total = 0
    for vid, gt in gt_by_video.items():
        pred = pred_by_video.get(vid, {label: [] for label in gt.keys()})
        part_tp, part_pred, part_gt = event_counts(pred, gt, iou_thr=iou_thr)
        tp += part_tp
        pred_total += part_pred
        gt_total += part_gt
    precision = tp / max(1, pred_total)
    recall = tp / max(1, gt_total)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return precision, recall, f1


def frame_metrics(probs: np.ndarray, y_true: np.ndarray, class_mask: np.ndarray):
    """计算逐帧 mAP 和固定阈值下的逐帧 F1。"""
    probs = np.asarray(probs, dtype=np.float32)
    y_true = np.asarray(y_true, dtype=np.float32)
    class_mask = np.asarray(class_mask, dtype=np.float32) > 0.5

    aps = []
    per_class_ap = {}
    for c in range(probs.shape[1]):
        valid = class_mask[:, c]
        if valid.sum() == 0:
            ap = 0.0
        else:
            y_c = y_true[valid, c]
            p_c = probs[valid, c]
            if np.all(y_c == y_c[0]):
                ap = 0.0
            else:
                ap = float(average_precision_score(y_c, p_c))
        aps.append(ap)
        per_class_ap[c] = ap

    pred = probs >= 0.5
    tp = np.logical_and.reduce((pred == 1, y_true == 1, class_mask)).sum()
    fp = np.logical_and.reduce((pred == 1, y_true == 0, class_mask)).sum()
    fn = np.logical_and.reduce((pred == 0, y_true == 1, class_mask)).sum()
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return float(np.mean(aps)), float(f1), per_class_ap


def pr_curve_data(probs: np.ndarray, y_true: np.ndarray, label_names: list[str], class_mask: np.ndarray):
    """为每个类别生成 PR 曲线数据，方便画图。"""
    out = {}
    probs = np.asarray(probs, dtype=np.float32)
    y_true = np.asarray(y_true, dtype=np.float32)
    class_mask = np.asarray(class_mask, dtype=np.float32) > 0.5
    for i, name in enumerate(label_names):
        valid = class_mask[:, i]
        if valid.sum() == 0 or np.all(y_true[valid, i] == y_true[valid, i][0]):
            out[name] = (np.asarray([1.0]), np.asarray([0.0]), np.asarray([0.5]))
            continue
        p, r, th = precision_recall_curve(y_true[valid, i], probs[valid, i])
        out[name] = (p, r, th)
    return out


@torch.no_grad()
def infer_full_sequence(
    model,
    feats: np.ndarray,
    win: int = int(round(WIN_SEC * TARGET_FPS)),
    step: int = int(round(STEP_SEC * TARGET_FPS)),
    batch_size: int = 8,
    device: str | torch.device = "cpu",
):
    """用滑窗方式对整段视频推理，再把重叠区域做平均融合。"""
    feats = np.asarray(feats, dtype=np.float32)
    T = feats.shape[0]
    if T == 0:
        raise ValueError("empty feature sequence")

    if T <= win:
        starts = [0]
    else:
        starts = list(range(0, T - win + 1, step))
        last = T - win
        if starts[-1] != last:
            starts.append(last)

    accum = None
    counts = np.zeros((T, 1), dtype=np.float32)

    for offset in range(0, len(starts), batch_size):
        batch_starts = starts[offset : offset + batch_size]
        batch_items = []
        valid_lengths = []
        for start in batch_starts:
            end = min(T, start + win)
            clip = feats[start:end]
            valid_len = clip.shape[0]
            if valid_len < win:
                clip = np.pad(clip, ((0, win - valid_len), (0, 0)), mode="constant", constant_values=0)
            batch_items.append(clip)
            valid_lengths.append(valid_len)

        x = torch.from_numpy(np.stack(batch_items, axis=0)).float().to(device)
        probs = torch.sigmoid(model(x)).detach().cpu().numpy()
        if accum is None:
            accum = np.zeros((T, probs.shape[-1]), dtype=np.float32)

        for start, valid_len, seq_probs in zip(batch_starts, valid_lengths, probs):
            end = start + valid_len
            accum[start:end] += seq_probs[:valid_len]
            counts[start:end] += 1.0

    return accum / np.maximum(counts, 1.0)


@torch.no_grad()
def evaluate_model_on_videos(
    model,
    video_ids: list[str],
    labels_key: list[str],
    labels_npz_path: str = str(LABELS_NPZ_PATH),
    feature_dir: str = str(FEATURE_DIR),
    device: str | torch.device = "cpu",
):
    """在给定视频列表上执行完整评估，并返回统一指标字典。"""
    model.eval()
    labels_pack, _ = load_labels_pack(labels_npz_path)
    probs_all = []
    labels_all = []
    masks_all = []
    pred_by_video = {}
    gt_by_video = {}

    for vid in video_ids:
        arrays = load_video_arrays(vid, labels_pack=labels_pack, labels_npz_path=labels_npz_path, feature_dir=feature_dir)
        probs = infer_full_sequence(model, arrays["norm_feats"], device=device)
        valid_mask = arrays["class_mask"]
        labels = arrays["labels"]
        fps = int(arrays["fps"] or TARGET_FPS)

        probs_all.append(probs)
        labels_all.append(labels)
        masks_all.append(valid_mask)

        pred_by_video[vid] = probs_to_events(
            probs,
            labels_key,
            enter_thr=ENTER_THR,
            exit_thr=EXIT_THR,
            min_dur=MIN_DUR,
            fps=fps,
            class_mask=valid_mask,
        )
        gt_by_video[vid] = probs_to_events(
            labels,
            labels_key,
            enter_thr=0.5,
            exit_thr=0.5,
            min_dur=MIN_DUR,
            fps=fps,
            class_mask=valid_mask,
        )

    probs_flat = np.concatenate(probs_all, axis=0)
    labels_flat = np.concatenate(labels_all, axis=0)
    masks_flat = np.concatenate(masks_all, axis=0)
    mAP, f1_frame, per_class_ap = frame_metrics(probs_flat, labels_flat, masks_flat)
    precision, recall, f1_event = aggregate_event_f1(pred_by_video, gt_by_video, iou_thr=0.5)
    pr = pr_curve_data(probs_flat, labels_flat, labels_key, masks_flat)
    return {
        "frame_mAP": mAP,
        "frame_F1": f1_frame,
        "event_precision": precision,
        "event_recall": recall,
        "event_F1": f1_event,
        "per_class_ap": per_class_ap,
        "probs_flat": probs_flat,
        "labels_flat": labels_flat,
        "class_mask_flat": masks_flat,
        "pr": pr,
        "pred_by_video": pred_by_video,
        "gt_by_video": gt_by_video,
    }
