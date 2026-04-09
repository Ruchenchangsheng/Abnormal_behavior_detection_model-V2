# -*- coding: utf-8 -*-
from __future__ import annotations

"""DAiSEE 专用自动打标脚本。

规则重点：
- 正常片段：yaw/pitch 波动很小、torso_vis 稳定、people_ohe 持续单人
- gaze_deviation：yaw 或 pitch 绝对值持续超阈值
- leave_seat：face_ohe 持续无人脸，同时 torso_vis 发生明显下降

其余类别只做弱候选，避免伪标签过强。
"""

import json
from pathlib import Path

import numpy as np

from config import LABELS_DIR
from daisee_settings import (
    AUTO_LABEL_GAZE_MIN_PITCH_ABS,
    AUTO_LABEL_GAZE_MIN_SEC,
    AUTO_LABEL_GAZE_MIN_YAW_ABS,
    AUTO_LABEL_LEAVE_MAX_TORSO_VIS,
    AUTO_LABEL_LEAVE_MIN_SEC,
    AUTO_LABEL_LEAVE_MIN_TORSO_DROP,
    AUTO_LABEL_NORMAL_MAX_PITCH_ABS,
    AUTO_LABEL_NORMAL_MAX_TORSO_DELTA,
    AUTO_LABEL_NORMAL_MAX_YAW_ABS,
    AUTO_LABEL_NORMAL_MIN_SEC,
    AUTO_LABEL_NORMAL_MIN_SINGLE_PERSON,
    AUTO_LABEL_NORMAL_MIN_TORSO_VIS,
    DAISEE_AUTO_LABEL_REPORT_PATH,
    DAISEE_FEATURE_DIR,
    DAISEE_LABELS_NPZ_PATH,
)
from dataset import load_feature_npz
from label_schema import DEFAULT_LABELS, LABEL_TO_INDEX


def _clip01(x):
    """把数值裁剪到 [0, 1]，方便组合成置信分数。"""
    return np.clip(x, 0.0, 1.0).astype(np.float32)


def smooth1d(x: np.ndarray, win: int) -> np.ndarray:
    """用均值卷积做平滑。"""
    if win <= 1:
        return x.astype(np.float32)
    kernel = np.ones(win, dtype=np.float32) / float(win)
    return np.convolve(x.astype(np.float32), kernel, mode="same")


def keep_min_run(mask: np.ndarray, min_len: int) -> np.ndarray:
    """只保留持续长度达到要求的连续片段。"""
    mask = mask.astype(bool)
    out = np.zeros_like(mask, dtype=bool)
    start = None
    for idx, value in enumerate(mask):
        if value and start is None:
            start = idx
        elif not value and start is not None:
            if idx - start >= min_len:
                out[start:idx] = True
            start = None
    if start is not None and len(mask) - start >= min_len:
        out[start:] = True
    return out


def compute_daisee_scores(raw_feats: np.ndarray, fps: int) -> dict[str, np.ndarray]:
    """根据 DAiSEE 特征生成强规则分数和弱候选分数。"""
    yaw = raw_feats[:, 5]
    pitch = raw_feats[:, 6]
    face_quality = raw_feats[:, 11]
    face_none = raw_feats[:, 13]
    face_single = raw_feats[:, 14]
    people_none = raw_feats[:, 16]
    people_single = raw_feats[:, 17]
    people_multi = raw_feats[:, 18]
    torso_vis = raw_feats[:, 19]
    other_area_ratio = raw_feats[:, 20]
    mar = raw_feats[:, 23]

    yaw_abs = np.abs(yaw)
    pitch_abs = np.abs(pitch)
    yaw_delta = np.abs(np.diff(yaw, prepend=yaw[:1]))
    pitch_delta = np.abs(np.diff(pitch, prepend=pitch[:1]))
    torso_delta = np.abs(np.diff(torso_vis, prepend=torso_vis[:1]))
    prev_torso = np.concatenate([torso_vis[:1], torso_vis[:-1]])
    torso_drop = np.maximum(0.0, prev_torso - torso_vis)

    short_win = max(3, int(round(fps * 0.4)))
    medium_win = max(3, int(round(fps * 0.8)))

    people_single_score = smooth1d(people_single, medium_win)
    face_single_score = smooth1d(face_single, medium_win)
    torso_score = smooth1d(torso_vis, medium_win)
    torso_drop_score = smooth1d(_clip01((torso_drop - AUTO_LABEL_LEAVE_MIN_TORSO_DROP) / 0.20), short_win)

    gaze_score = np.maximum(
        smooth1d(_clip01((yaw_abs - AUTO_LABEL_GAZE_MIN_YAW_ABS) / 10.0), short_win),
        smooth1d(_clip01((pitch_abs - AUTO_LABEL_GAZE_MIN_PITCH_ABS) / 8.0), short_win),
    )
    gaze_score = np.minimum(gaze_score, _clip01((people_single_score - 0.50) / 0.35 + (face_single_score - 0.45) / 0.35))

    leave_score = np.maximum(
        smooth1d(face_none, short_win) * 0.55 + torso_drop_score * 0.45,
        smooth1d(face_none, short_win) * 0.45 + smooth1d(_clip01((AUTO_LABEL_LEAVE_MAX_TORSO_VIS - torso_vis) / 0.25), short_win) * 0.55,
    )
    leave_score = _clip01(leave_score)

    normal_score = (
        _clip01((AUTO_LABEL_NORMAL_MAX_YAW_ABS - smooth1d(yaw_abs, medium_win)) / AUTO_LABEL_NORMAL_MAX_YAW_ABS)
        * _clip01((AUTO_LABEL_NORMAL_MAX_PITCH_ABS - smooth1d(pitch_abs, medium_win)) / AUTO_LABEL_NORMAL_MAX_PITCH_ABS)
        * _clip01((AUTO_LABEL_NORMAL_MAX_TORSO_DELTA - smooth1d(torso_delta, medium_win)) / AUTO_LABEL_NORMAL_MAX_TORSO_DELTA)
        * _clip01((torso_score - AUTO_LABEL_NORMAL_MIN_TORSO_VIS) / 0.25)
        * _clip01((people_single_score - AUTO_LABEL_NORMAL_MIN_SINGLE_PERSON) / 0.15)
    )

    face_not_visible_weak = _clip01(
        smooth1d(face_none, medium_win) * 0.70
        + smooth1d(_clip01((0.22 - face_quality) / 0.22), medium_win) * 0.30
    )
    unauthorized_weak = _clip01(
        smooth1d(people_multi, short_win) * 0.65
        + smooth1d(_clip01((other_area_ratio - 0.05) / 0.15), short_win) * 0.35
    )
    mouth_weak = _clip01(
        smooth1d(_clip01((mar - 0.30) / 0.18), short_win) * 0.55
        + smooth1d(_clip01((np.abs(np.diff(mar, prepend=mar[:1])) - 0.015) / 0.05), short_win) * 0.45
    )

    return {
        "normal": normal_score.astype(np.float32),
        "gaze_deviation": gaze_score.astype(np.float32),
        "leave_seat": leave_score.astype(np.float32),
        "face_not_visible_weak": face_not_visible_weak.astype(np.float32),
        "unauthorized_person_presence_weak": unauthorized_weak.astype(np.float32),
        "frequent_mouth_movement_weak": mouth_weak.astype(np.float32),
        "people_single_score": people_single_score.astype(np.float32),
        "face_single_score": face_single_score.astype(np.float32),
        "torso_score": torso_score.astype(np.float32),
        "yaw_delta": smooth1d(yaw_delta, medium_win).astype(np.float32),
        "pitch_delta": smooth1d(pitch_delta, medium_win).astype(np.float32),
        "torso_drop_score": torso_drop_score.astype(np.float32),
        "people_none": smooth1d(people_none, short_win).astype(np.float32),
    }


def mine_labels_for_video(vid: str, feature_path: Path) -> dict:
    """为单个 DAiSEE 视频自动挖掘标签。"""
    feat_data = load_feature_npz(feature_path)
    raw_feats = np.asarray(feat_data["raw_feats"], dtype=np.float32)
    fps = int(feat_data["fps"])
    T = raw_feats.shape[0]

    scores = compute_daisee_scores(raw_feats, fps)
    labels = np.zeros((T, len(DEFAULT_LABELS)), dtype=np.float32)
    class_mask = np.zeros_like(labels)
    weak_labels = np.zeros_like(labels)
    frame_mask = np.ones(T, dtype=np.float32)

    face_none = raw_feats[:, 13]
    torso_vis = raw_feats[:, 19]

    normal_mask = keep_min_run(
        (scores["normal"] >= 0.80)
        & (scores["yaw_delta"] <= 2.0)
        & (scores["pitch_delta"] <= 1.6)
        & (scores["people_single_score"] >= AUTO_LABEL_NORMAL_MIN_SINGLE_PERSON)
        & (scores["face_single_score"] >= 0.75),
        max(1, int(round(AUTO_LABEL_NORMAL_MIN_SEC * fps))),
    )

    gaze_mask = keep_min_run(
        (scores["gaze_deviation"] >= 0.78)
        & (scores["face_single_score"] >= 0.60)
        & (scores["people_single_score"] >= 0.65)
        & (scores["torso_score"] >= 0.35),
        max(1, int(round(AUTO_LABEL_GAZE_MIN_SEC * fps))),
    )

    leave_mask = keep_min_run(
        (smooth1d(face_none, max(3, int(round(0.4 * fps)))) >= 0.75)
        & (
            (scores["torso_drop_score"] >= 0.55)
            | (smooth1d(_clip01((AUTO_LABEL_LEAVE_MAX_TORSO_VIS - torso_vis) / 0.25), max(3, int(round(0.4 * fps)))) >= 0.60)
        ),
        max(1, int(round(AUTO_LABEL_LEAVE_MIN_SEC * fps))),
    )

    face_not_visible_mask = keep_min_run(
        (scores["face_not_visible_weak"] >= 0.82)
        & (scores["torso_score"] >= 0.45)
        & (scores["torso_drop_score"] < 0.35)
        & (leave_mask == 0),
        max(1, int(round(0.8 * fps))),
    )

    unauthorized_mask = keep_min_run(
        scores["unauthorized_person_presence_weak"] >= 0.88,
        max(1, int(round(0.5 * fps))),
    )

    normal_mask = np.logical_and(normal_mask, ~(gaze_mask | leave_mask | face_not_visible_mask | unauthorized_mask))

    strong_masks = {
        "gaze_deviation": gaze_mask,
        "unauthorized_person_presence": unauthorized_mask,
        "leave_seat": leave_mask,
        "face_not_visible": face_not_visible_mask,
    }

    for label, mask in strong_masks.items():
        idx = LABEL_TO_INDEX[label]
        labels[mask, idx] = 1.0
        class_mask[mask, idx] = 1.0
        weak_labels[mask, idx] = 1.0

    labels[normal_mask, :] = 0.0
    class_mask[normal_mask, :] = 1.0

    weak_labels[:, LABEL_TO_INDEX["frequent_mouth_movement"]] = np.maximum(
        weak_labels[:, LABEL_TO_INDEX["frequent_mouth_movement"]],
        (scores["frequent_mouth_movement_weak"] >= 0.82).astype(np.float32),
    )
    weak_labels[:, LABEL_TO_INDEX["face_not_visible"]] = np.maximum(
        weak_labels[:, LABEL_TO_INDEX["face_not_visible"]],
        (scores["face_not_visible_weak"] >= 0.78).astype(np.float32),
    )
    weak_labels[:, LABEL_TO_INDEX["unauthorized_person_presence"]] = np.maximum(
        weak_labels[:, LABEL_TO_INDEX["unauthorized_person_presence"]],
        (scores["unauthorized_person_presence_weak"] >= 0.80).astype(np.float32),
    )

    score_matrix = np.stack(
        [
            scores["gaze_deviation"],
            scores["frequent_mouth_movement_weak"],
            scores["unauthorized_person_presence_weak"],
            scores["leave_seat"],
            scores["face_not_visible_weak"],
        ],
        axis=1,
    ).astype(np.float32)

    summary = {
        "frames": int(T),
        "normal_frames": int(normal_mask.sum()),
        "gaze_frames": int(gaze_mask.sum()),
        "leave_frames": int(leave_mask.sum()),
        "face_not_visible_frames": int(face_not_visible_mask.sum()),
        "unauthorized_frames": int(unauthorized_mask.sum()),
        "mouth_candidate_frames": int((weak_labels[:, LABEL_TO_INDEX["frequent_mouth_movement"]] > 0.5).sum()),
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
    """批量扫描 DAiSEE 特征目录并生成 all_labels_daisee_v2.npz。"""
    feature_files = sorted(DAISEE_FEATURE_DIR.glob("*.npz"))
    if not feature_files:
        raise FileNotFoundError(f"no feature npz found in {DAISEE_FEATURE_DIR}")

    payload = {"labels_key": np.asarray(DEFAULT_LABELS)}
    report = {}

    for feature_path in feature_files:
        vid = feature_path.stem
        mined = mine_labels_for_video(vid, feature_path)
        payload[f"{vid}__labels"] = mined["labels"]
        payload[f"{vid}__mask"] = mined["frame_mask"]
        payload[f"{vid}__class_mask"] = mined["class_mask"]
        payload[f"{vid}__weak_labels"] = mined["weak_labels"]
        payload[f"{vid}__scores"] = mined["scores"]
        payload[f"{vid}__fps"] = np.asarray([mined["fps"]], dtype=np.int32)
        report[vid] = mined["summary"]
        print(f"[daisee-auto-label] {vid}: {json.dumps(mined['summary'], ensure_ascii=False)}")

    np.savez_compressed(DAISEE_LABELS_NPZ_PATH, **payload)
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    with DAISEE_AUTO_LABEL_REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"[daisee-auto-label] saved {DAISEE_LABELS_NPZ_PATH}")
    print(f"[daisee-auto-label] report {DAISEE_AUTO_LABEL_REPORT_PATH}")


if __name__ == "__main__":
    main()
