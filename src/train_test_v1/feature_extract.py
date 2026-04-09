# -*- coding: utf-8 -*-
"""
V2 特征提取脚本。

作用：
- 从单视频或语料索引中读取视频
- 逐帧提取视觉统计特征、头部姿态、嘴部/眼部动态、人体区域信息
- 同时保存 raw_feats 和 norm_feats

每个输出 npz 至少包含：
- raw_feats：原始特征
- norm_feats：标准化特征
- feats：兼容旧代码的别名，等于 norm_feats
- mu / sigma：标准化参数
- fps / vid：元数据
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from config import CLEAN_CORPUS, FEATURE_DIR, TARGET_FPS
from run_settings import (
    FEATURE_EXTRACT_CORPUS_JSON_PATH,
    FEATURE_EXTRACT_LIMIT,
    FEATURE_EXTRACT_OUTPUT_DIR,
    FEATURE_EXTRACT_OVERWRITE,
    FEATURE_EXTRACT_SINGLE_VIDEO_ID,
    FEATURE_EXTRACT_SINGLE_VIDEO_PATH,
)


def _ensure_mediapipe(cache: dict) -> bool:
    """懒加载 MediaPipe 组件，避免模块导入阶段就失败。"""
    if cache.get("mp_inited"):
        if cache.get("mp_ready"):
            return True
        raise RuntimeError(cache.get("mp_error", "mediapipe backend unavailable"))
    cache["mp_ok"] = {"fd": False, "fd_close": False, "fd_far": False, "fm": False, "pose": False, "seg": False}
    try:
        import mediapipe as mp

        cache["mp"] = mp
    except Exception as exc:
        cache["mp_inited"] = True
        cache["mp_ready"] = False
        cache["mp_error"] = f"import mediapipe failed: {exc}"
        raise RuntimeError(cache["mp_error"]) from exc

    cache["mp_version"] = getattr(cache["mp"], "__version__", "unknown")
    if not hasattr(cache["mp"], "solutions"):
        cache["mp_inited"] = True
        cache["mp_ready"] = False
        visible_attrs = [name for name in dir(cache["mp"]) if not name.startswith("_")]
        preview = ", ".join(visible_attrs[:8])
        cache["mp_error"] = (
            f"mediapipe {cache['mp_version']} does not expose mp.solutions "
            f"(visible attrs: {preview}). Install a solutions-compatible build."
        )
        raise RuntimeError(cache["mp_error"])

    try:
        cache["mp_fd_close"] = cache["mp"].solutions.face_detection.FaceDetection(
            model_selection=0,
            min_detection_confidence=0.35,
        )
        cache["mp_ok"]["fd_close"] = True
    except Exception as exc:
        cache["mp_fd_close"] = None
        cache["mp_ok"]["fd_close_err"] = str(exc)

    try:
        cache["mp_fd_far"] = cache["mp"].solutions.face_detection.FaceDetection(
            model_selection=1,
            min_detection_confidence=0.30,
        )
        cache["mp_ok"]["fd_far"] = True
    except Exception as exc:
        cache["mp_fd_far"] = None
        cache["mp_ok"]["fd_far_err"] = str(exc)

    cache["mp_fd"] = cache.get("mp_fd_far") or cache.get("mp_fd_close")
    cache["mp_ok"]["fd"] = cache["mp_fd"] is not None

    try:
        cache["mp_fm"] = cache["mp"].solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        cache["mp_ok"]["fm"] = True
    except Exception as exc:
        cache["mp_fm"] = None
        cache["mp_ok"]["fm_err"] = str(exc)

    try:
        cache["mp_pose"] = cache["mp"].solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        cache["mp_ok"]["pose"] = True
    except Exception as exc:
        cache["mp_pose"] = None
        cache["mp_ok"]["pose_err"] = str(exc)

    try:
        cache["mp_seg"] = cache["mp"].solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
        cache["mp_ok"]["seg"] = True
    except Exception as exc:
        cache["mp_seg"] = None
        cache["mp_ok"]["seg_err"] = str(exc)

    cache["mp_inited"] = True
    cache["mp_ready"] = any(cache["mp_ok"][name] for name in ("fd", "fm", "pose", "seg"))
    if not cache["mp_ready"]:
        cache["mp_error"] = (
            f"mediapipe {cache['mp_version']} initialized but no vision solution is available: {cache['mp_ok']}"
        )
        raise RuntimeError(cache["mp_error"])
    if not cache.get("mp_logged"):
        print(f"[extract] mediapipe version={cache['mp_version']} backends={cache['mp_ok']}")
        cache["mp_logged"] = True
    return True


def _summarize_detector_features(raw_feats: np.ndarray) -> dict[str, float | bool]:
    """汇总关键语义特征，便于识别“整段都停留在默认值”的坏结果。"""
    raw_feats = np.asarray(raw_feats, dtype=np.float32)
    face_none = raw_feats[:, 13]
    face_single = raw_feats[:, 14]
    people_single = raw_feats[:, 17]
    torso_vis = raw_feats[:, 19]

    return {
        "face_none_mean": float(face_none.mean()),
        "face_single_mean": float(face_single.mean()),
        "people_single_mean": float(people_single.mean()),
        "torso_vis_mean": float(torso_vis.mean()),
        "all_default_semantics": bool(
            np.allclose(face_none, 1.0)
            and np.allclose(face_single, 0.0)
            and np.allclose(people_single, 0.0)
            and np.allclose(torso_vis, 0.0)
        ),
    }


def _resample_indices(n_src: int, fps_src: float, fps_tgt: int) -> np.ndarray:
    """把原始视频帧率重采样到目标帧率，返回需要抽取的帧索引。"""
    dur = n_src / max(1e-6, fps_src)
    n_tgt = max(1, int(round(dur * fps_tgt)))
    t = np.linspace(0.0, dur, num=n_tgt, endpoint=False)
    idx = np.clip((t * fps_src).round().astype(int), 0, max(0, n_src - 1))
    return idx


def _letterbox_square(bgr: np.ndarray, dst_size: int = 256) -> np.ndarray:
    """把任意分辨率帧缩放并填充为正方形，便于稳定提取特征。"""
    h, w = bgr.shape[:2]
    scale = dst_size / max(h, w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((dst_size, dst_size, 3), dtype=bgr.dtype)
    top = (dst_size - nh) // 2
    left = (dst_size - nw) // 2
    out[top : top + nh, left : left + nw] = resized
    return out


def _clip_box(box: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int] | None:
    """把矩形裁剪到图像范围内。"""
    x1, y1, x2, y2 = [int(v) for v in box]
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width))
    y2 = max(0, min(y2, height))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _box_area(box: tuple[int, int, int, int]) -> int:
    """返回矩形面积。"""
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def _box_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """计算两个矩形框的 IoU。"""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    union = _box_area(box_a) + _box_area(box_b) - inter
    return float(inter / union) if union > 0 else 0.0


def _merge_face_boxes(
    detections: list[tuple[float, tuple[int, int, int, int]]],
    iou_thr: float = 0.35,
) -> list[tuple[int, int, int, int]]:
    """把多个 detector 的重复脸框合并。"""
    merged: list[tuple[float, tuple[int, int, int, int]]] = []
    for score, box in sorted(detections, key=lambda item: item[0], reverse=True):
        keep = True
        for kept_score, kept_box in merged:
            if _box_iou(box, kept_box) >= iou_thr:
                keep = False
                break
        if keep:
            merged.append((score, box))
    return [box for _score, box in merged]


def _detect_faces_in_region(
    detector,
    rgb: np.ndarray,
    region: tuple[int, int, int, int],
    width: int,
    height: int,
) -> list[tuple[float, tuple[int, int, int, int]]]:
    """在局部区域放大后做人脸检测，并映射回整图坐标。"""
    if detector is None:
        return []
    region = _clip_box(region, width=width, height=height)
    if region is None:
        return []
    x1, y1, x2, y2 = region
    crop = rgb[y1:y2, x1:x2]
    if crop.size == 0:
        return []

    detections: list[tuple[float, tuple[int, int, int, int]]] = []
    try:
        result = detector.process(crop)
        crop_h, crop_w = crop.shape[:2]
        for det in result.detections or []:
            bb = det.location_data.relative_bounding_box
            box = _clip_box(
                (
                    x1 + int(bb.xmin * crop_w),
                    y1 + int(bb.ymin * crop_h),
                    x1 + int((bb.xmin + bb.width) * crop_w),
                    y1 + int((bb.ymin + bb.height) * crop_h),
                ),
                width=width,
                height=height,
            )
            if box is None:
                continue
            score = float(det.score[0]) if det.score else 0.0
            detections.append((score, box))
    except Exception:
        return []
    return detections


def _detect_face_boxes(rgb: np.ndarray, width: int, height: int, cache: dict) -> list[tuple[int, int, int, int]]:
    """同时运行近距和远距人脸检测，尽量召回第二人脸。"""
    detectors = []
    for key in ("mp_fd_close", "mp_fd_far", "mp_fd"):
        detector = cache.get(key)
        if detector is None or detector in detectors:
            continue
        detectors.append(detector)

    detections: list[tuple[float, tuple[int, int, int, int]]] = []
    for detector in detectors:
        try:
            result = detector.process(rgb)
            for det in result.detections or []:
                bb = det.location_data.relative_bounding_box
                box = _clip_box(
                    (
                        int(bb.xmin * width),
                        int(bb.ymin * height),
                        int((bb.xmin + bb.width) * width),
                        int((bb.ymin + bb.height) * height),
                    ),
                    width=width,
                    height=height,
                )
                if box is None:
                    continue
                score = float(det.score[0]) if det.score else 0.0
                detections.append((score, box))
        except Exception:
            continue

    # 如果整图只检测到 0/1 张脸，再对局部区域放大补一轮远处小脸。
    merged_full = _merge_face_boxes(detections)
    if len(merged_full) <= 1:
        far_detector = cache.get("mp_fd_far") or cache.get("mp_fd_close") or cache.get("mp_fd")
        focus_regions = [
            (0, 0, int(round(width * 0.62)), height),
            (int(round(width * 0.38)), 0, width, height),
            (0, 0, width, int(round(height * 0.72))),
        ]
        for region in focus_regions:
            detections.extend(_detect_faces_in_region(far_detector, rgb, region, width=width, height=height))

    return _merge_face_boxes(detections)


def _choose_primary_face_box(
    face_boxes: list[tuple[int, int, int, int]],
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    """优先选择更靠近画面中心且面积更大的主考生人脸。"""
    if not face_boxes:
        return None
    target_x = width * 0.5
    target_y = height * 0.48

    def score(box: tuple[int, int, int, int]) -> float:
        x1, y1, x2, y2 = box
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        dist = np.hypot((cx - target_x) / max(1.0, width), (cy - target_y) / max(1.0, height))
        area = float(_box_area(box))
        return area * (1.25 - min(dist, 1.0))

    return max(face_boxes, key=score)


def _expand_box(
    box: tuple[int, int, int, int] | None,
    width: int,
    height: int,
    pad_x: float,
    pad_top: float,
    pad_bottom: float,
) -> tuple[int, int, int, int] | None:
    """按比例扩张矩形框。"""
    if box is None:
        return None
    x1, y1, x2, y2 = box
    bw = x2 - x1
    bh = y2 - y1
    expanded = (
        int(round(x1 - bw * pad_x)),
        int(round(y1 - bh * pad_top)),
        int(round(x2 + bw * pad_x)),
        int(round(y2 + bh * pad_bottom)),
    )
    return _clip_box(expanded, width=width, height=height)


def _merge_union_box(boxes: list[tuple[int, int, int, int]], width: int, height: int) -> tuple[int, int, int, int] | None:
    """把多个矩形并成一个总框。"""
    boxes = [box for box in boxes if box is not None]
    if not boxes:
        return None
    x1 = min(box[0] for box in boxes)
    y1 = min(box[1] for box in boxes)
    x2 = max(box[2] for box in boxes)
    y2 = max(box[3] for box in boxes)
    return _clip_box((x1, y1, x2, y2), width=width, height=height)


def _pose_bbox(pose_landmarks, width: int, height: int) -> tuple[int, int, int, int] | None:
    """根据头肩髋关键点求一个更稳定的主体包围框。"""
    if pose_landmarks is None:
        return None
    points = []
    for landmark_idx in (0, 11, 12, 23, 24):
        landmark = pose_landmarks.landmark[landmark_idx]
        visibility = float(getattr(landmark, "visibility", 0.0))
        if visibility < 0.35:
            continue
        x = int(round(landmark.x * width))
        y = int(round(landmark.y * height))
        points.append((x, y))
    if not points:
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return _clip_box((min(xs), min(ys), max(xs), max(ys)), width=width, height=height)


def _intersect_area(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> int:
    """返回两个矩形的相交面积。"""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    return max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))


def _pose_anchor_points(pose_landmarks, width: int, height: int, min_vis: float = 0.35) -> dict[str, tuple[int, int] | None]:
    """取出主躯干锚点。"""
    anchors = {"nose": None, "l_shoulder": None, "r_shoulder": None, "l_hip": None, "r_hip": None}
    if pose_landmarks is None:
        return anchors
    index_map = {"nose": 0, "l_shoulder": 11, "r_shoulder": 12, "l_hip": 23, "r_hip": 24}
    for name, idx in index_map.items():
        landmark = pose_landmarks.landmark[idx]
        visibility = float(getattr(landmark, "visibility", 0.0))
        if visibility < min_vis:
            continue
        anchors[name] = (int(round(landmark.x * width)), int(round(landmark.y * height)))
    return anchors


def _limit_subject_box(
    subject_box: tuple[int, int, int, int] | None,
    primary_face: tuple[int, int, int, int] | None,
    pose_box: tuple[int, int, int, int] | None,
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    """限制主体框过度扩张，避免把旁人吞进主区域。"""
    if subject_box is None:
        return None
    x1, y1, x2, y2 = subject_box
    box_w = x2 - x1
    box_h = y2 - y1

    face_w = face_h = 0
    anchor_cx = (x1 + x2) * 0.5
    anchor_cy = (y1 + y2) * 0.5
    if primary_face is not None:
        face_w = primary_face[2] - primary_face[0]
        face_h = primary_face[3] - primary_face[1]
        anchor_cx = (primary_face[0] + primary_face[2]) * 0.5
        anchor_cy = (primary_face[1] + primary_face[3]) * 0.5 + face_h * 1.25

    pose_w = pose_h = 0
    if pose_box is not None:
        pose_w = pose_box[2] - pose_box[0]
        pose_h = pose_box[3] - pose_box[1]
        anchor_cx = (anchor_cx + (pose_box[0] + pose_box[2]) * 0.5) * 0.5
        anchor_cy = max(anchor_cy, (pose_box[1] + pose_box[3]) * 0.5)

    max_w = int(min(width * 0.58, max(face_w * 3.2, pose_w * 1.45, width * 0.28)))
    max_h = int(min(height * 0.82, max(face_h * 4.6, pose_h * 1.35, height * 0.34)))
    if box_w <= max_w and box_h <= max_h:
        return subject_box

    half_w = max_w * 0.5
    half_h = max_h * 0.5
    limited = (
        int(round(anchor_cx - half_w)),
        int(round(anchor_cy - half_h)),
        int(round(anchor_cx + half_w)),
        int(round(anchor_cy + half_h)),
    )
    return _clip_box(limited, width=width, height=height)


def _build_subject_core_mask(
    mask_shape: tuple[int, int],
    primary_face: tuple[int, int, int, int] | None,
    pose_landmarks,
    width: int,
    height: int,
    subject_box: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """构造主考生的核心区域掩码，用于主体内部异常检测。"""
    core = np.zeros(mask_shape, dtype=np.uint8)
    anchors = _pose_anchor_points(pose_landmarks, width=width, height=height)

    if primary_face is not None:
        x1, y1, x2, y2 = primary_face
        cx = int(round((x1 + x2) * 0.5))
        cy = int(round((y1 + y2) * 0.5))
        axes = (
            max(8, int(round((x2 - x1) * 0.72))),
            max(10, int(round((y2 - y1) * 0.95))),
        )
        cv2.ellipse(core, (cx, cy), axes, 0, 0, 360, 1, -1)
        neck_box = _clip_box(
            (
                int(round(x1 - (x2 - x1) * 0.18)),
                int(round(cy)),
                int(round(x2 + (x2 - x1) * 0.18)),
                int(round(y2 + (y2 - y1) * 0.70)),
            ),
            width=width,
            height=height,
        )
        if neck_box is not None:
            nx1, ny1, nx2, ny2 = neck_box
            cv2.rectangle(core, (nx1, ny1), (nx2, ny2), 1, -1)

    shoulder_left = anchors.get("l_shoulder")
    shoulder_right = anchors.get("r_shoulder")
    hip_left = anchors.get("l_hip")
    hip_right = anchors.get("r_hip")
    if all(point is not None for point in (shoulder_left, shoulder_right, hip_left, hip_right)):
        polygon = np.asarray([shoulder_left, shoulder_right, hip_right, hip_left], dtype=np.int32)
        cv2.fillConvexPoly(core, polygon, 1)
        cv2.line(core, shoulder_left, hip_left, 1, thickness=max(6, int(round(width * 0.018))))
        cv2.line(core, shoulder_right, hip_right, 1, thickness=max(6, int(round(width * 0.018))))
        cv2.line(core, shoulder_left, shoulder_right, 1, thickness=max(8, int(round(width * 0.022))))

    if primary_face is not None and shoulder_left is not None and shoulder_right is not None:
        face_cx = int(round((primary_face[0] + primary_face[2]) * 0.5))
        face_bottom = int(round(primary_face[3]))
        neck_poly = np.asarray(
            [
                (int(round(face_cx - (primary_face[2] - primary_face[0]) * 0.18)), face_bottom),
                (int(round(face_cx + (primary_face[2] - primary_face[0]) * 0.18)), face_bottom),
                shoulder_right,
                shoulder_left,
            ],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(core, neck_poly, 1)

    if subject_box is not None:
        sx1, sy1, sx2, sy2 = subject_box
        subject_w = max(1, sx2 - sx1)
        subject_h = max(1, sy2 - sy1)
        center_x = int(round((sx1 + sx2) * 0.5))
        if primary_face is not None:
            center_x = int(round((primary_face[0] + primary_face[2]) * 0.5))
        shoulder_points = [point for point in (shoulder_left, shoulder_right) if point is not None]
        shoulder_y = int(round(sum(point[1] for point in shoulder_points) / len(shoulder_points))) if shoulder_points else int(round(sy1 + subject_h * 0.36))
        torso_half_w = max(14, int(round(subject_w * 0.18)))
        torso_box = _clip_box(
            (
                int(round(center_x - torso_half_w)),
                int(round(shoulder_y - subject_h * 0.02)),
                int(round(center_x + torso_half_w)),
                sy2,
            ),
            width=width,
            height=height,
        )
        if torso_box is not None:
            tx1, ty1, tx2, ty2 = torso_box
            cv2.rectangle(core, (tx1, ty1), (tx2, ty2), 1, -1)

    kernel = np.ones((7, 7), dtype=np.uint8)
    core = cv2.dilate(core, kernel, iterations=1)
    return core


def _detect_internal_anomaly_boxes(
    mask: np.ndarray,
    subject_box: tuple[int, int, int, int] | None,
    primary_face: tuple[int, int, int, int] | None,
    pose_landmarks,
    width: int,
    height: int,
    person_area: int,
) -> dict:
    """检测主体框内部不符合主考生头肩躯干结构的残余区域。"""
    result = {"internal_boxes": [], "internal_pixels": 0, "internal_area_ratio": 0.0}
    if subject_box is None or person_area <= 0:
        return result

    sx1, sy1, sx2, sy2 = subject_box
    subject_mask = np.zeros_like(mask, dtype=np.uint8)
    subject_mask[sy1:sy2, sx1:sx2] = mask[sy1:sy2, sx1:sx2]
    core_mask = _build_subject_core_mask(
        mask.shape,
        primary_face=primary_face,
        pose_landmarks=pose_landmarks,
        width=width,
        height=height,
        subject_box=subject_box,
    )

    residual = subject_mask.copy()
    residual[core_mask > 0] = 0
    kernel = np.ones((5, 5), dtype=np.uint8)
    residual = cv2.morphologyEx(residual, cv2.MORPH_OPEN, kernel)
    residual = cv2.morphologyEx(residual, cv2.MORPH_CLOSE, kernel)

    subject_w = max(1, sx2 - sx1)
    subject_h = max(1, sy2 - sy1)
    subject_cx = (sx1 + sx2) * 0.5
    anchors = _pose_anchor_points(pose_landmarks, width=width, height=height)
    shoulder_points = [point for point in (anchors.get("l_shoulder"), anchors.get("r_shoulder")) if point is not None]
    shoulder_y = int(round(sum(point[1] for point in shoulder_points) / len(shoulder_points))) if shoulder_points else int(round(sy1 + (sy2 - sy1) * 0.35))

    subject_area = max(1, _box_area(subject_box))
    face_area = _box_area(primary_face) if primary_face is not None else 0
    min_area = max(35, int(subject_area * 0.006), int(face_area * 0.08) if face_area > 0 else 0)

    n_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(residual, connectivity=8)
    internal_candidates: list[dict[str, float | tuple[int, int, int, int] | bool]] = []

    for label_idx in range(1, n_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[label_idx, cv2.CC_STAT_LEFT])
        y = int(stats[label_idx, cv2.CC_STAT_TOP])
        w = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        h = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        box = _clip_box((x, y, x + w, y + h), width=width, height=height)
        if box is None:
            continue

        cx = (box[0] + box[2]) * 0.5
        cy = (box[1] + box[3]) * 0.5
        fill_ratio = area / max(1, w * h)
        aspect = w / max(1.0, float(h))
        width_ratio = w / max(1.0, float(subject_w))
        height_ratio = h / max(1.0, float(subject_h))
        area_ratio_subject = area / max(1.0, float(subject_area))
        edge_margin = max(8, int(round(subject_w * 0.08)))
        touches_left = box[0] <= sx1 + edge_margin
        touches_right = box[2] >= sx2 - edge_margin
        edge_hugging = touches_left or touches_right
        touches_both_sides = touches_left and touches_right
        near_center = abs(cx - subject_cx) <= subject_w * 0.14

        if cy > sy1 + (sy2 - sy1) * 0.72 and area < max(face_area * 0.18, subject_area * 0.015):
            continue
        if cy > shoulder_y + max(22, int(round((sy2 - sy1) * 0.18))) and area < max(face_area * 0.22, subject_area * 0.018):
            continue
        if touches_both_sides:
            continue
        if near_center and width_ratio >= 0.30:
            continue
        if area_ratio_subject >= 0.16 and not edge_hugging:
            continue
        if cy >= sy1 + subject_h * 0.56 and not edge_hugging:
            continue
        if near_center and cy >= shoulder_y + subject_h * 0.08 and width_ratio >= 0.22:
            continue
        if near_center and width_ratio >= 0.18 and height_ratio >= 0.30:
            continue
        if fill_ratio < 0.18:
            continue
        if not (0.22 <= aspect <= 3.2):
            continue
        if primary_face is not None and _box_iou(box, primary_face) >= 0.08:
            continue

        internal_candidates.append(
            {
                "box": box,
                "area": area,
                "touches_left": touches_left,
                "touches_right": touches_right,
                "cy": cy,
                "width_ratio": width_ratio,
                "height_ratio": height_ratio,
            }
        )

    left_low = [
        item
        for item in internal_candidates
        if bool(item["touches_left"]) and float(item["cy"]) >= sy1 + subject_h * 0.54 and not bool(item["touches_right"])
    ]
    right_low = [
        item
        for item in internal_candidates
        if bool(item["touches_right"]) and float(item["cy"]) >= sy1 + subject_h * 0.54 and not bool(item["touches_left"])
    ]
    suppressed_ids: set[int] = set()
    for left_item in left_low:
        left_box = left_item["box"]
        left_area = int(left_item["area"])
        for right_item in right_low:
            right_box = right_item["box"]
            right_area = int(right_item["area"])
            area_ratio = left_area / max(1.0, float(right_area))
            side_span = (left_box[2] - sx1) + (sx2 - right_box[0])
            reaches_bottom = left_box[3] >= sy2 - max(10, int(round(subject_h * 0.06))) and right_box[3] >= sy2 - max(10, int(round(subject_h * 0.06)))
            if reaches_bottom and 0.35 <= area_ratio <= 2.8 and side_span >= subject_w * 0.42:
                suppressed_ids.add(id(left_item))
                suppressed_ids.add(id(right_item))

    internal_boxes = [tuple(item["box"]) for item in internal_candidates if id(item) not in suppressed_ids]
    internal_pixels = int(sum(int(item["area"]) for item in internal_candidates if id(item) not in suppressed_ids))

    result["internal_boxes"] = internal_boxes
    result["internal_pixels"] = internal_pixels
    result["internal_area_ratio"] = float(internal_pixels / max(1, person_area))
    return result


def _extract_person_context(
    mask: np.ndarray,
    face_boxes: list[tuple[int, int, int, int]],
    pose_landmarks,
    width: int,
    height: int,
) -> dict:
    """从人物分割结果中拆出主体区域和额外人员区域。"""
    mask = np.asarray(mask, dtype=np.uint8)
    person_area = int(mask.sum())
    result = {
        "subject_box": None,
        "other_boxes": [],
        "other_pixels": 0,
        "internal_boxes": [],
        "internal_pixels": 0,
        "person_area": person_area,
        "other_area_ratio": 0.0,
        "internal_area_ratio": 0.0,
        "other_presence": False,
    }
    if person_area <= 0:
        return result

    primary_face = _choose_primary_face_box(face_boxes, width=width, height=height)
    ordered_faces = []
    if primary_face is not None:
        ordered_faces.append(primary_face)
        ordered_faces.extend(box for box in face_boxes if box != primary_face)
    else:
        ordered_faces = list(face_boxes)

    pose_box = _pose_bbox(pose_landmarks, width=width, height=height)
    subject_candidates: list[tuple[int, int, int, int]] = []
    face_subject_box = _expand_box(primary_face, width=width, height=height, pad_x=0.80, pad_top=0.38, pad_bottom=1.85)
    if face_subject_box is not None:
        subject_candidates.append(face_subject_box)
    pose_subject_box = _expand_box(pose_box, width=width, height=height, pad_x=0.08, pad_top=0.06, pad_bottom=0.10)
    if pose_subject_box is not None:
        subject_candidates.append(pose_subject_box)
    subject_box = _merge_union_box(subject_candidates, width=width, height=height)
    subject_box = _limit_subject_box(subject_box, primary_face=primary_face, pose_box=pose_box, width=width, height=height)

    n_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    total_pixels = float(width * height)
    min_area = max(50, int(total_pixels * 0.0012))
    other_boxes: list[tuple[int, int, int, int]] = []
    other_pixels = 0
    fallback_components: list[tuple[int, tuple[int, int, int, int]]] = []

    for label_idx in range(1, n_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[label_idx, cv2.CC_STAT_LEFT])
        y = int(stats[label_idx, cv2.CC_STAT_TOP])
        w = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        h = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        box = _clip_box((x, y, x + w, y + h), width=width, height=height)
        if box is None:
            continue
        fallback_components.append((area, box))

        if subject_box is None:
            continue

        overlap = _intersect_area(box, subject_box)
        overlap_ratio = overlap / max(1, area)
        cx = (box[0] + box[2]) * 0.5
        cy = (box[1] + box[3]) * 0.5
        inside_subject = subject_box[0] <= cx <= subject_box[2] and subject_box[1] <= cy <= subject_box[3]
        if overlap_ratio >= 0.35 or (inside_subject and overlap_ratio >= 0.12):
            continue
        other_boxes.append(box)
        other_pixels += area

    if subject_box is None and fallback_components:
        target_x = width * 0.5
        target_y = height * 0.55

        def comp_score(item: tuple[int, tuple[int, int, int, int]]) -> float:
            area, box = item
            cx = (box[0] + box[2]) * 0.5
            cy = (box[1] + box[3]) * 0.5
            dist = np.hypot((cx - target_x) / max(1.0, width), (cy - target_y) / max(1.0, height))
            return area * (1.2 - min(dist, 1.0))

        primary_component = max(fallback_components, key=comp_score)[1]
        subject_box = _expand_box(primary_component, width=width, height=height, pad_x=0.08, pad_top=0.08, pad_bottom=0.08)
        other_boxes = [box for _area, box in fallback_components if box != primary_component]
        other_pixels = sum(_area for _area, box in fallback_components if box != primary_component)

    internal_context = _detect_internal_anomaly_boxes(
        mask=mask,
        subject_box=subject_box,
        primary_face=primary_face,
        pose_landmarks=pose_landmarks,
        width=width,
        height=height,
        person_area=person_area,
    )

    other_area_ratio = float(other_pixels / max(1, person_area))
    internal_area_ratio = float(internal_context["internal_area_ratio"])
    combined_other_area_ratio = min(1.0, max(other_area_ratio, internal_area_ratio * 1.25, other_area_ratio + internal_area_ratio))
    result["subject_box"] = subject_box
    result["other_boxes"] = other_boxes
    result["other_pixels"] = other_pixels
    result["internal_boxes"] = internal_context["internal_boxes"]
    result["internal_pixels"] = internal_context["internal_pixels"]
    result["other_area_ratio"] = combined_other_area_ratio
    result["external_area_ratio"] = other_area_ratio
    result["internal_area_ratio"] = internal_area_ratio
    result["other_presence"] = bool(
        len(ordered_faces) > 1
        or other_boxes
        or internal_context["internal_boxes"]
        or combined_other_area_ratio >= 0.015
    )
    result["face_boxes"] = ordered_faces
    result["primary_face"] = primary_face
    return result


def _extract_frame_features(frame: np.ndarray, cache: dict) -> np.ndarray:
    """提取单帧的 24 维左右视觉特征。"""
    sq_bgr = _letterbox_square(frame, dst_size=256)
    rgb = cv2.cvtColor(sq_bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(sq_bgr, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]

    mean = gray.mean() / 255.0
    std = gray.std() / 255.0
    lap = cv2.Laplacian(gray, cv2.CV_64F).var() / 1000.0

    motion = 0.0
    hist_sim = 1.0
    if cache.get("prev_gray") is not None:
        diff = cv2.absdiff(gray, cache["prev_gray"])
        motion = float(diff.mean()) / 255.0
        h1 = cv2.calcHist([gray], [0], None, [32], [0, 256])
        h2 = cv2.calcHist([cache["prev_gray"]], [0], None, [32], [0, 256])
        cv2.normalize(h1, h1)
        cv2.normalize(h2, h2)
        hist_sim = float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
    cache["prev_gray"] = gray

    yaw = pitch = roll = 0.0
    dyaw = dpitch = droll = 0.0
    face_quality = 0.0
    liveness_score = 0.0
    face_ohe = [1.0, 0.0, 0.0]
    people_ohe = [1.0, 0.0, 0.0]
    torso_vis = 0.0
    other_area_ratio = 0.0
    ear_left = 0.0
    ear_right = 0.0
    mar = 0.0
    main_box = None
    face_boxes: list[tuple[int, int, int, int]] = []
    pose_landmarks = None

    if _ensure_mediapipe(cache):
        try:
            face_boxes = _detect_face_boxes(rgb, width=width, height=height, cache=cache)
            n_face = len(face_boxes)
            if n_face == 0:
                face_ohe = [1.0, 0.0, 0.0]
            elif n_face == 1:
                face_ohe = [0.0, 1.0, 0.0]
            else:
                face_ohe = [0.0, 0.0, 1.0]
                people_ohe = [0.0, 0.0, 1.0]

            main_box = _choose_primary_face_box(face_boxes, width=width, height=height)
            if main_box is not None:
                x1, y1, x2, y2 = main_box
                crop = gray[y1:y2, x1:x2]
                if crop.size > 0:
                    face_quality = float(cv2.Laplacian(crop, cv2.CV_64F).var() / 1000.0)
        except Exception:
            pass

        fm = cache.get("mp_fm")
        if fm is not None:
            try:
                fm_res = fm.process(rgb)
                if fm_res.multi_face_landmarks:
                    lm = fm_res.multi_face_landmarks[0].landmark
                    idx = {"nose": 1, "chin": 152, "eye_l": 33, "eye_r": 263, "mouth_l": 61, "mouth_r": 291}
                    pts2d = np.asarray(
                        [
                            [lm[idx["nose"]].x * width, lm[idx["nose"]].y * height],
                            [lm[idx["chin"]].x * width, lm[idx["chin"]].y * height],
                            [lm[idx["eye_l"]].x * width, lm[idx["eye_l"]].y * height],
                            [lm[idx["eye_r"]].x * width, lm[idx["eye_r"]].y * height],
                            [lm[idx["mouth_l"]].x * width, lm[idx["mouth_l"]].y * height],
                            [lm[idx["mouth_r"]].x * width, lm[idx["mouth_r"]].y * height],
                        ],
                        dtype=np.float32,
                    )
                    pts3d = np.asarray(
                        [
                            [0.0, 0.0, 0.0],
                            [0.0, -63.6, -12.5],
                            [-43.3, 32.7, -26.0],
                            [43.3, 32.7, -26.0],
                            [-28.9, -28.9, -24.1],
                            [28.9, -28.9, -24.1],
                        ],
                        dtype=np.float32,
                    )
                    focal = float(width)
                    cam = np.asarray([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], dtype=np.float32)
                    dist = np.zeros((4, 1), dtype=np.float32)
                    ok, rvec, _ = cv2.solvePnP(pts3d, pts2d, cam, dist, flags=cv2.SOLVEPNP_ITERATIVE)
                    if ok:
                        rot, _ = cv2.Rodrigues(rvec)
                        sy = np.sqrt(rot[0, 0] ** 2 + rot[1, 0] ** 2)
                        pitch = float(np.degrees(np.arctan2(rot[2, 1], rot[2, 2])))
                        yaw = float(np.degrees(np.arctan2(-rot[2, 0], sy)))
                        roll = float(np.degrees(np.arctan2(rot[1, 0], rot[0, 0])))
                        if "prev_pose" in cache:
                            pyaw, ppitch, proll = cache["prev_pose"]
                            dyaw = yaw - pyaw
                            dpitch = pitch - ppitch
                            droll = roll - proll
                        cache["prev_pose"] = (yaw, pitch, roll)

                    def calc_ear(landmarks, idxs):
                        pts = np.asarray([[landmarks[i].x * width, landmarks[i].y * height] for i in idxs], dtype=np.float32)
                        horiz = 2.0 * np.linalg.norm(pts[0] - pts[3]) + 1e-6
                        return float((np.linalg.norm(pts[1] - pts[5]) + np.linalg.norm(pts[2] - pts[4])) / horiz)

                    ear_left = calc_ear(lm, [33, 160, 158, 133, 153, 144])
                    ear_right = calc_ear(lm, [263, 387, 385, 362, 380, 373])
                    p13 = np.asarray([lm[13].x * width, lm[13].y * height], dtype=np.float32)
                    p14 = np.asarray([lm[14].x * width, lm[14].y * height], dtype=np.float32)
                    p61 = np.asarray([lm[61].x * width, lm[61].y * height], dtype=np.float32)
                    p291 = np.asarray([lm[291].x * width, lm[291].y * height], dtype=np.float32)
                    mar = float(np.linalg.norm(p13 - p14) / (np.linalg.norm(p61 - p291) + 1e-6))

                    prev_ear_mar = cache.get("prev_ear_mar")
                    if prev_ear_mar is not None:
                        ple, pre, pmar = prev_ear_mar
                        dyn = abs(ear_left - ple) + abs(ear_right - pre) + 0.5 * abs(mar - pmar)
                    else:
                        dyn = 0.0
                    cache["prev_ear_mar"] = (ear_left, ear_right, mar)
                    # 这里只是简化版活体动态分数，不是完整 PAD/FAS 模型。
                    liveness_score = float(
                        0.4 * np.clip((ear_left + ear_right) * 0.5 * 2.0, 0.0, 1.0)
                        + 0.3 * np.clip(mar * 2.0, 0.0, 1.0)
                        + 0.3 * np.clip((abs(dyaw) + abs(dpitch) + abs(droll) + dyn * 10.0) / 60.0, 0.0, 1.0)
                    )
            except Exception:
                pass

        pose = cache.get("mp_pose")
        if pose is not None:
            try:
                pose_res = pose.process(rgb)
                if pose_res.pose_landmarks:
                    pose_landmarks = pose_res.pose_landmarks
                    lm = pose_landmarks.landmark
                    ids = [0, 11, 12, 23, 24]
                    torso_vis = float(np.mean([lm[i].visibility for i in ids]))
            except Exception:
                pass

        seg = cache.get("mp_seg")
        if seg is not None:
            try:
                seg_res = seg.process(rgb)
                if seg_res.segmentation_mask is not None:
                    mask = (seg_res.segmentation_mask > 0.5).astype(np.uint8)
                    person_area = int(mask.sum())
                    person_context = _extract_person_context(
                        mask=mask,
                        face_boxes=face_boxes,
                        pose_landmarks=pose_landmarks,
                        width=width,
                        height=height,
                    )
                    other_area_ratio = float(person_context["other_area_ratio"])

                    if face_ohe == [0.0, 0.0, 1.0] or person_context["other_presence"]:
                        people_ohe = [0.0, 0.0, 1.0]
                    elif face_ohe == [0.0, 1.0, 0.0] or person_area > 0.2 * height * width:
                        people_ohe = [0.0, 1.0, 0.0]
                    else:
                        people_ohe = [1.0, 0.0, 0.0]
            except Exception:
                pass

    feat = [
        mean,
        std,
        lap,
        motion,
        hist_sim,
        yaw,
        pitch,
        roll,
        dyaw,
        dpitch,
        droll,
        face_quality,
        liveness_score,
        *face_ohe,
        *people_ohe,
        torso_vis,
        other_area_ratio,
        ear_left,
        ear_right,
        mar,
    ]
    return np.asarray(feat, dtype=np.float32)


def extract_video_to_npz(video_path: str | Path, vid: str, out_dir: str | Path = FEATURE_DIR, target_fps: int = TARGET_FPS):
    """提取整段视频的特征并保存为单个 npz。"""
    video_path = Path(video_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    fps_src = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if n_src <= 0:
        cap.release()
        raise RuntimeError(f"empty video: {video_path}")

    idx_map = _resample_indices(n_src, fps_src, target_fps)
    feats = []
    cache = {"prev_gray": None}
    last_idx = -1

    print(f"[extract] {vid} src_frames={n_src} target_frames={len(idx_map)} fps_src={fps_src:.3f}")
    for i, idx in enumerate(idx_map):
        if idx != last_idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                feats.append(feats[-1] if feats else np.zeros(24, dtype=np.float32))
                continue
            feats.append(_extract_frame_features(frame, cache))
            last_idx = idx
        else:
            feats.append(feats[-1].copy())

        if (i + 1) % 300 == 0 or i + 1 == len(idx_map):
            print(f"[extract] {vid} progress={i + 1}/{len(idx_map)}")

    cap.release()

    raw_feats = np.stack(feats, axis=0).astype(np.float32)
    detector_summary = _summarize_detector_features(raw_feats)
    print(
        f"[extract] {vid} face_none_mean={detector_summary['face_none_mean']:.3f} "
        f"face_single_mean={detector_summary['face_single_mean']:.3f} "
        f"people_single_mean={detector_summary['people_single_mean']:.3f} "
        f"torso_vis_mean={detector_summary['torso_vis_mean']:.3f}"
    )
    if detector_summary["all_default_semantics"]:
        raise RuntimeError(
            f"{vid} semantic features stayed at default values for the whole clip; "
            "feature backend is not producing usable detections"
        )

    mu = raw_feats.mean(axis=0, keepdims=True).astype(np.float32)
    sigma = (raw_feats.std(axis=0, keepdims=True) + 1e-6).astype(np.float32)
    norm_feats = ((raw_feats - mu) / sigma).astype(np.float32)

    out_path = out_dir / f"{vid}.npz"
    np.savez_compressed(
        out_path,
        raw_feats=raw_feats,
        norm_feats=norm_feats,
        feats=norm_feats,
        mu=mu,
        sigma=sigma,
        fps=np.asarray([target_fps], dtype=np.int32),
        vid=np.asarray([vid]),
    )
    print(f"[extract] saved {out_path}")
    return out_path


def iter_corpus_videos(corpus_path: str | Path):
    """从语料索引 JSON 中遍历所有可用视频。"""
    with Path(corpus_path).open("r", encoding="utf-8") as f:
        corpus = json.load(f)
    labels = corpus.get("labels", {})
    for vid, entry in labels.items():
        video_path = entry.get("video_path")
        if not video_path:
            continue
        yield vid, Path(video_path)


def main():
    """提取入口：支持单视频模式和批量语料模式。"""
    tasks = []
    single_video = FEATURE_EXTRACT_SINGLE_VIDEO_PATH.strip()
    if single_video:
        video_path = Path(single_video)
        vid = FEATURE_EXTRACT_SINGLE_VIDEO_ID.strip() or video_path.stem
        tasks.append((vid, video_path))
    else:
        corpus_path = FEATURE_EXTRACT_CORPUS_JSON_PATH.strip() or str(CLEAN_CORPUS)
        tasks.extend(iter_corpus_videos(corpus_path))

    if FEATURE_EXTRACT_LIMIT > 0:
        tasks = tasks[: FEATURE_EXTRACT_LIMIT]

    output_dir = Path(FEATURE_EXTRACT_OUTPUT_DIR) if FEATURE_EXTRACT_OUTPUT_DIR.strip() else Path(FEATURE_DIR)
    for vid, video_path in tasks:
        out_path = output_dir / f"{vid}.npz"
        if out_path.exists() and not FEATURE_EXTRACT_OVERWRITE:
            print(f"[skip] exists {out_path}")
            continue
        if not video_path.exists():
            print(f"[skip] missing video {video_path}")
            continue
        try:
            extract_video_to_npz(video_path, vid, out_dir=output_dir)
        except Exception as exc:
            print(f"[error] {vid}: {exc}")


if __name__ == "__main__":
    main()
