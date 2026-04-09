# -*- coding: utf-8 -*-
from __future__ import annotations

"""V2 自动打标脚本。

核心约束：
- 一律基于 raw_feats 做阈值判断
- 频繁嘴动只作为弱候选，不直接当强标签
- 可融合旧标签包作为 bootstrap 信号
"""

import json
from pathlib import Path

import numpy as np

from config import FEATURE_DIR, HIGH_CONF_NEG_TH, HIGH_CONF_POS_TH, LABELS_DIR, LABELS_NPZ_PATH, LEGACY_LABELS_NPZ_PATH, NORMAL_MIN_SEC
from dataset import load_feature_npz
from label_schema import DEFAULT_LABELS, LABEL_TO_INDEX, LEGACY_LABEL_GROUPS
from run_settings import AUTO_LABEL_FEATURE_DIR, AUTO_LABEL_LEGACY_LABELS_PATH, AUTO_LABEL_OUTPUT_NPZ_PATH


def _clip01(x):
    """把数值裁剪到 [0, 1] 区间，便于组合为启发式分数。"""
    return np.clip(x, 0.0, 1.0).astype(np.float32)


def smooth1d(x: np.ndarray, win: int) -> np.ndarray:
    """用均值卷积做一维平滑，降低逐帧启发式抖动。"""
    if win <= 1:
        return x.astype(np.float32)
    kernel = np.ones(win, dtype=np.float32) / float(win)
    return np.convolve(x.astype(np.float32), kernel, mode="same")


def keep_min_run(mask: np.ndarray, min_len: int) -> np.ndarray:
    """只保留持续长度达到阈值的连续片段。"""
    mask = mask.astype(bool)
    out = np.zeros_like(mask, dtype=bool)
    start = None
    for idx, val in enumerate(mask):
        if val and start is None:
            start = idx
        elif not val and start is not None:
            if idx - start >= min_len:
                out[start:idx] = True
            start = None
    if start is not None and len(mask) - start >= min_len:
        out[start:] = True
    return out


def heuristic_scores(raw_feats: np.ndarray, fps: int) -> dict[str, np.ndarray]:
    """基于原始特征生成各类别的启发式置信分数。"""
    yaw_abs = np.abs(raw_feats[:, 5])
    pitch = np.maximum(raw_feats[:, 6], 0.0)
    face_quality = raw_feats[:, 11]
    face_none = raw_feats[:, 13]
    face_multi = raw_feats[:, 15]
    people_none = raw_feats[:, 16]
    people_multi = raw_feats[:, 18]
    torso_vis = raw_feats[:, 19]
    other_area_ratio = raw_feats[:, 20]
    ear = (raw_feats[:, 21] + raw_feats[:, 22]) * 0.5
    mar = raw_feats[:, 23]
    mar_delta = np.abs(np.diff(mar, prepend=mar[:1]))

    short_win = max(3, int(round(fps * 0.4)))
    medium_win = max(3, int(round(fps * 0.8)))

    gaze = np.maximum(
        smooth1d(_clip01((yaw_abs - 18.0) / 14.0), short_win),
        smooth1d(_clip01((pitch - 12.0) / 10.0), short_win),
    )
    gaze = np.maximum(gaze, smooth1d(_clip01((yaw_abs - 25.0) / 10.0), short_win) * 0.9)

    face_not_visible = np.maximum(
        smooth1d(_clip01(face_none), medium_win),
        smooth1d(_clip01((0.18 - face_quality) / 0.18), medium_win),
    )
    face_not_visible = np.maximum(face_not_visible, smooth1d(_clip01((0.18 - ear) / 0.12), medium_win) * 0.35)

    unauthorized = np.maximum(
        smooth1d(_clip01(face_multi), short_win),
        smooth1d(_clip01(people_multi), short_win),
    )
    unauthorized = np.maximum(unauthorized, smooth1d(_clip01((other_area_ratio - 0.06) / 0.18), short_win))

    leave_seat = np.maximum(
        smooth1d(_clip01(people_none), medium_win),
        smooth1d(_clip01((0.30 - torso_vis) / 0.24), medium_win),
    )
    leave_seat = np.maximum(leave_seat, smooth1d(_clip01(face_none * 0.8 + (0.22 - face_quality) / 0.22), medium_win))

    frequent_mouth = 0.55 * smooth1d(_clip01((mar_delta - 0.018) / 0.05), short_win)
    frequent_mouth += 0.45 * smooth1d(_clip01((mar - 0.32) / 0.16), short_win)
    frequent_mouth = _clip01(frequent_mouth)

    return {
        "gaze_deviation": gaze.astype(np.float32),
        "frequent_mouth_movement": frequent_mouth.astype(np.float32),
        "unauthorized_person_presence": unauthorized.astype(np.float32),
        "leave_seat": leave_seat.astype(np.float32),
        "face_not_visible": face_not_visible.astype(np.float32),
    }


def load_legacy_bootstrap(vid: str, target_len: int, legacy_pack) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """把旧标签体系映射到新体系，作为自动打标的初始种子。"""
    labels = np.zeros((target_len, len(DEFAULT_LABELS)), dtype=np.float32)
    class_mask = np.zeros_like(labels)
    weak_labels = np.zeros_like(labels)
    if legacy_pack is None:
        return labels, class_mask, weak_labels

    key = f"{vid}__labels"
    if key not in legacy_pack.files:
        return labels, class_mask, weak_labels

    legacy_labels_key = [str(x) for x in legacy_pack["labels_key"].tolist()]
    legacy_index = {name: idx for idx, name in enumerate(legacy_labels_key)}
    legacy_labels = np.asarray(legacy_pack[key], dtype=np.float32)
    legacy_mask = np.asarray(legacy_pack[f"{vid}__mask"], dtype=np.float32)
    T = min(target_len, legacy_labels.shape[0], legacy_mask.shape[0])

    for new_label, old_labels in LEGACY_LABEL_GROUPS.items():
        idx = LABEL_TO_INDEX[new_label]
        mapped = [legacy_index[name] for name in old_labels if name in legacy_index]
        if not mapped:
            continue
        merged = legacy_labels[:T, mapped].max(axis=1)
        if new_label == "frequent_mouth_movement":
            weak_labels[:T, idx] = np.maximum(weak_labels[:T, idx], merged)
            continue
        labels[:T, idx] = np.maximum(labels[:T, idx], merged)
        class_mask[:T, idx] = np.maximum(class_mask[:T, idx], legacy_mask[:T])

    return labels, class_mask, weak_labels


def mine_labels_for_video(vid: str, feature_path: Path, legacy_pack=None):
    """为单个视频自动挖掘强标签、弱标签和正常片段。"""
    feat_data = load_feature_npz(feature_path)
    raw_feats = np.asarray(feat_data["raw_feats"], dtype=np.float32)
    fps = int(feat_data["fps"])
    T = raw_feats.shape[0]

    labels, class_mask, weak_labels = load_legacy_bootstrap(vid, T, legacy_pack)
    frame_mask = np.ones(T, dtype=np.float32)
    scores = heuristic_scores(raw_feats, fps)

    gaze_mask = keep_min_run(
        (scores["gaze_deviation"] >= HIGH_CONF_POS_TH)
        & (scores["face_not_visible"] < 0.65)
        & (scores["leave_seat"] < 0.65),
        max(1, int(round(0.5 * fps))),
    )
    face_mask = keep_min_run(
        (scores["face_not_visible"] >= HIGH_CONF_POS_TH) & (scores["leave_seat"] < 0.75),
        max(1, int(round(0.8 * fps))),
    )
    unauthorized_mask = keep_min_run(
        scores["unauthorized_person_presence"] >= HIGH_CONF_POS_TH,
        max(1, int(round(0.4 * fps))),
    )
    leave_mask = keep_min_run(
        scores["leave_seat"] >= HIGH_CONF_POS_TH,
        max(1, int(round(2.0 * fps))),
    )
    mouth_candidate_mask = keep_min_run(
        (scores["frequent_mouth_movement"] >= HIGH_CONF_POS_TH)
        & (scores["gaze_deviation"] < 0.70)
        & (scores["leave_seat"] < 0.70)
        & (scores["face_not_visible"] < 0.65),
        max(1, int(round(0.8 * fps))),
    )

    all_strong_scores = np.maximum.reduce(
        [
            scores["gaze_deviation"],
            scores["unauthorized_person_presence"],
            scores["leave_seat"],
            scores["face_not_visible"],
            scores["frequent_mouth_movement"] * 0.5,
        ]
    )
    normal_mask = keep_min_run(
        (all_strong_scores <= HIGH_CONF_NEG_TH)
        & (scores["leave_seat"] < 0.20)
        & (scores["face_not_visible"] < 0.20),
        max(1, int(round(NORMAL_MIN_SEC * fps))),
    )

    strong_masks = {
        "gaze_deviation": gaze_mask,
        "unauthorized_person_presence": unauthorized_mask,
        "leave_seat": leave_mask,
        "face_not_visible": face_mask,
    }

    for label, mask in strong_masks.items():
        idx = LABEL_TO_INDEX[label]
        labels[mask, idx] = 1.0
        class_mask[mask, idx] = 1.0
        weak_labels[mask, idx] = np.maximum(weak_labels[mask, idx], 1.0)

    mouth_idx = LABEL_TO_INDEX["frequent_mouth_movement"]
    weak_labels[mouth_candidate_mask, mouth_idx] = 1.0

    normal_mask = np.logical_and(normal_mask, labels.max(axis=1) < 0.5)
    labels[normal_mask, :] = 0.0
    class_mask[normal_mask, :] = 1.0

    score_matrix = np.stack([scores[label] for label in DEFAULT_LABELS], axis=1).astype(np.float32)
    summary = {
        "frames": int(T),
        "normal_frames": int(normal_mask.sum()),
        "gaze_frames": int(gaze_mask.sum()),
        "unauthorized_frames": int(unauthorized_mask.sum()),
        "leave_frames": int(leave_mask.sum()),
        "face_not_visible_frames": int(face_mask.sum()),
        "mouth_candidate_frames": int(mouth_candidate_mask.sum()),
    }

    return {
        "labels": labels.astype(np.float32),
        "frame_mask": frame_mask,
        "class_mask": class_mask.astype(np.float32),
        "weak_labels": weak_labels.astype(np.float32),
        "scores": score_matrix,
        "fps": fps,
        "summary": summary,
    }


def main():
    """自动打标入口：批量扫描特征目录并生成 all_labels_v2.npz。"""
    feature_dir = Path(AUTO_LABEL_FEATURE_DIR) if AUTO_LABEL_FEATURE_DIR.strip() else Path(FEATURE_DIR)
    output = Path(AUTO_LABEL_OUTPUT_NPZ_PATH) if AUTO_LABEL_OUTPUT_NPZ_PATH.strip() else Path(LABELS_NPZ_PATH)
    output.parent.mkdir(parents=True, exist_ok=True)

    legacy_pack = None
    legacy_path = Path(AUTO_LABEL_LEGACY_LABELS_PATH) if AUTO_LABEL_LEGACY_LABELS_PATH.strip() else Path(LEGACY_LABELS_NPZ_PATH)
    if legacy_path.exists():
        legacy_pack = np.load(str(legacy_path), allow_pickle=True)

    feature_files = sorted(feature_dir.glob("*.npz"))
    if not feature_files:
        raise FileNotFoundError(f"no feature npz found in {feature_dir}")

    payload = {"labels_key": np.asarray(DEFAULT_LABELS)}
    report = {}

    for feature_path in feature_files:
        vid = feature_path.stem
        mined = mine_labels_for_video(vid, feature_path, legacy_pack=legacy_pack)
        payload[f"{vid}__labels"] = mined["labels"]
        payload[f"{vid}__mask"] = mined["frame_mask"]
        payload[f"{vid}__class_mask"] = mined["class_mask"]
        payload[f"{vid}__weak_labels"] = mined["weak_labels"]
        payload[f"{vid}__scores"] = mined["scores"]
        payload[f"{vid}__fps"] = np.asarray([mined["fps"]], dtype=np.int32)
        report[vid] = mined["summary"]
        print(f"[auto-label] {vid}: {json.dumps(mined['summary'], ensure_ascii=False)}")

    np.savez_compressed(output, **payload)
    report_path = LABELS_DIR / "all_labels_v2_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"[auto-label] saved {output}")
    print(f"[auto-label] report {report_path}")


if __name__ == "__main__":
    main()
