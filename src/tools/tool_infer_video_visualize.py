# -*- coding: utf-8 -*-
from __future__ import annotations

"""
单视频推理可视化工具。

这个工具的用途是：
1. 读取你自己录制的单个视频
2. 按训练时相同的特征方式提取整段视频特征
3. 加载训练好的模型做逐帧推理
4. 把人体骨架、头部关键点、头姿方向、异常行为类型和置信度画到视频上
5. 同时导出一份中文 JSON，方便你查看每个异常段的起止时间

这个脚本不依赖命令行参数，直接修改 run_settings.py 里的 TOOL_INFER_* 配置即可。
"""

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

TRAIN_TEST_DIR = Path(__file__).resolve().parents[1] / "train_test_v1"
if str(TRAIN_TEST_DIR) not in sys.path:
    sys.path.append(str(TRAIN_TEST_DIR))

from config import MIN_DUR, TARGET_FPS
from feature_extract import (
    _detect_face_boxes,
    _ensure_mediapipe,
    _extract_frame_features,
    _extract_person_context,
    _resample_indices,
)
from label_schema import DEFAULT_LABELS
from metrics_events import infer_full_sequence, probs_to_events
from model_seq import HybridSeqModel
from run_settings import (
    TOOL_INFER_DISPLAY_THR,
    TOOL_INFER_FEATURE_NPZ_PATH,
    TOOL_INFER_MODEL_PATH,
    TOOL_INFER_MODEL_TYPE,
    TOOL_INFER_OUTPUT_JSON_PATH,
    TOOL_INFER_OUTPUT_VIDEO_PATH,
    TOOL_INFER_SAVE_FEATURE_NPZ,
    TOOL_INFER_TOPK,
    TOOL_INFER_VIDEO_PATH,
)


# 这是中文标签映射，用于导出 JSON 和视频上的异常摘要说明。
LABEL_NAME_CN = {
    "gaze_deviation": "视线偏移",
    "frequent_mouth_movement": "频繁嘴部动作",
    "unauthorized_person_presence": "异常他人出现",
    "leave_seat": "离座",
    "face_not_visible": "人脸不可见",
}

# 这是每个类别在视频里显示时使用的颜色，方便肉眼快速区分。
LABEL_COLORS = {
    "gaze_deviation": (52, 152, 219),
    "frequent_mouth_movement": (46, 204, 113),
    "unauthorized_person_presence": (155, 89, 182),
    "leave_seat": (231, 76, 60),
    "face_not_visible": (241, 196, 15),
}

_FONT_CACHE: dict[int, object | None] = {}


def _project_root() -> Path:
    """返回项目根目录，用于补充导入消融实验模型时的路径。"""
    return Path(__file__).resolve().parents[2]


def _ablation_dir() -> Path:
    """返回消融实验目录，便于按需导入三种对比模型。"""
    return _project_root() / "experiments" / "ablation_temporal"


def _safe_float(value, default: float = 0.0) -> float:
    """把 numpy 或 Python 标量安全转成 float。"""
    try:
        return float(value)
    except Exception:
        return default


def _try_load_font(size: int = 24):
    """尽量加载 Windows 常见中文字体；失败时回退为 OpenCV 英文文字。"""
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]

    try:
        from PIL import ImageFont
    except Exception:
        _FONT_CACHE[size] = None
        return None

    for font_path in (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
    ):
        path = Path(font_path)
        if path.exists():
            try:
                _FONT_CACHE[size] = ImageFont.truetype(str(path), size=size)
                return _FONT_CACHE[size]
            except Exception:
                continue
    _FONT_CACHE[size] = None
    return None


def draw_text(frame: np.ndarray, text: str, origin: tuple[int, int], color=(255, 255, 255), font_size: int = 24):
    """
    在画面上写文字。

    - 如果 Pillow 和中文字体可用，就画中文
    - 否则退回 OpenCV 的英文/ASCII 文字，避免脚本因为字体问题直接失败
    """
    font = _try_load_font(size=font_size)
    if font is None:
        safe_text = text.encode("ascii", errors="ignore").decode("ascii")
        safe_text = safe_text if safe_text.strip() else "N/A"
        cv2.putText(frame, safe_text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
        return frame

    from PIL import Image, ImageDraw

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    draw.text(origin, text, font=font, fill=(int(color[2]), int(color[1]), int(color[0])))
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def prefer_cn_text() -> bool:
    """判断当前环境是否能稳定在视频上绘制中文。"""
    return _try_load_font(size=20) is not None


def load_state_dict(ckpt_path: str | Path) -> dict:
    """兼容 .ckpt / .pth / .pt 三种格式，统一取出可加载的 state_dict。"""
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    cleaned = {}
    for key, value in state_dict.items():
        new_key = key
        if new_key.startswith("model."):
            new_key = new_key.replace("model.", "", 1)
        cleaned[new_key] = value
    return cleaned


def build_model_for_inference(model_type: str, in_dim: int, n_classes: int):
    """
    根据配置的模型类型构建推理模型。

    支持两类来源：
    - main_hybrid：主训练链路的 HybridSeqModel
    - mstcn / mstcn_transformer / mstcn_mamba：消融实验模型
    """
    model_type = str(model_type).strip().lower()
    if model_type == "main_hybrid":
        return HybridSeqModel(in_dim=in_dim, n_classes=n_classes)

    ablation_dir = _ablation_dir()
    if str(ablation_dir) not in sys.path:
        sys.path.append(str(ablation_dir))

    from ablation_models import build_ablation_model

    cfg = SimpleNamespace(
        tcn_channels=128,
        tcn_blocks=8,
        dropout=0.1,
        transformer_d_model=128,
        transformer_nhead=4,
        transformer_layers=2,
        mamba_d_model=128,
        mamba_layers=2,
    )
    return build_ablation_model(model_type=model_type, in_dim=in_dim, n_classes=n_classes, cfg=cfg)


def load_inference_model(model_path: str | Path, model_type: str, in_dim: int, n_classes: int):
    """构建模型并加载权重。"""
    model = build_model_for_inference(model_type=model_type, in_dim=in_dim, n_classes=n_classes)
    state_dict = load_state_dict(model_path)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        print(f"[warn] model load mismatch missing={missing} unexpected={unexpected}")
    model.eval()
    return model


def iter_sampled_frames(video_path: str | Path, target_fps: int = TARGET_FPS):
    """
    按目标帧率对单视频抽帧。

    返回：
    - cap：已经打开的视频对象
    - fps_src：原视频帧率
    - n_src：原视频总帧数
    - idx_map：抽样后的原始帧索引列表
    """
    cap = cv2.VideoCapture(str(video_path))
    fps_src = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if n_src <= 0:
        cap.release()
        raise RuntimeError(f"empty video: {video_path}")
    idx_map = _resample_indices(n_src=n_src, fps_src=fps_src, fps_tgt=target_fps)
    return cap, fps_src, n_src, idx_map


def extract_features_for_video(video_path: str | Path, save_npz_path: str | Path | None = None):
    """
    对单视频抽取整段特征。

    这里和训练时保持一致：
    - 同样的目标 fps
    - 同样的 24 维左右视觉特征
    - 同样的标准化方式
    """
    cap, fps_src, n_src, idx_map = iter_sampled_frames(video_path, target_fps=TARGET_FPS)
    feats = []
    cache = {"prev_gray": None}
    last_idx = -1

    print(f"[infer] extract src_frames={n_src} sampled_frames={len(idx_map)} fps_src={fps_src:.3f}")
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
            print(f"[infer] feature progress={i + 1}/{len(idx_map)}")

    cap.release()

    raw_feats = np.stack(feats, axis=0).astype(np.float32)
    mu = raw_feats.mean(axis=0, keepdims=True).astype(np.float32)
    sigma = (raw_feats.std(axis=0, keepdims=True) + 1e-6).astype(np.float32)
    norm_feats = ((raw_feats - mu) / sigma).astype(np.float32)

    payload = {
        "raw_feats": raw_feats,
        "norm_feats": norm_feats,
        "feats": norm_feats,
        "mu": mu,
        "sigma": sigma,
        "fps": np.asarray([TARGET_FPS], dtype=np.int32),
        "vid": np.asarray([Path(video_path).stem]),
    }
    if save_npz_path:
        save_npz_path = Path(save_npz_path)
        save_npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_npz_path, **payload)
        print(f"[infer] saved feature npz: {save_npz_path}")

    return payload, idx_map, fps_src


def analyze_frame_for_overlay(frame: np.ndarray, cache: dict) -> dict:
    """
    重新对当前帧做关键点分析，用于画可视化。

    这一段不参与模型训练，只负责把“人能看懂的骨架/关键点/头姿”画出来。
    """
    info = {
        "face_box": None,
        "face_boxes": [],
        "n_faces": 0,
        "face_state": "none",
        "subject_box": None,
        "other_person_boxes": [],
        "other_area_ratio": 0.0,
        "external_area_ratio": 0.0,
        "internal_person_boxes": [],
        "internal_area_ratio": 0.0,
        "other_presence": False,
        "face_points": {},
        "pose_landmarks": None,
        "yaw": 0.0,
        "pitch": 0.0,
        "roll": 0.0,
        "head_pose_axis": None,
    }
    if not _ensure_mediapipe(cache):
        return info

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = frame.shape[:2]

    fd = cache.get("mp_fd")
    if fd is not None:
        try:
            face_boxes = _detect_face_boxes(rgb, width=w, height=h, cache=cache)
            info["n_faces"] = len(face_boxes)
            if info["n_faces"] == 0:
                info["face_state"] = "none"
            elif info["n_faces"] == 1:
                info["face_state"] = "single"
            else:
                info["face_state"] = "multi"
            info["face_boxes"] = face_boxes
            if face_boxes:
                info["face_box"] = face_boxes[0]
        except Exception:
            pass

    fm = cache.get("mp_fm")
    if fm is not None:
        try:
            result = fm.process(rgb)
            if result.multi_face_landmarks:
                lm = result.multi_face_landmarks[0].landmark
                index_map = {
                    "nose": 1,
                    "chin": 152,
                    "eye_l": 33,
                    "eye_r": 263,
                    "mouth_l": 61,
                    "mouth_r": 291,
                }
                face_points = {}
                for name, idx in index_map.items():
                    x = int(lm[idx].x * w)
                    y = int(lm[idx].y * h)
                    face_points[name] = (x, y)
                info["face_points"] = face_points

                pts2d = np.asarray(
                    [
                        face_points["nose"],
                        face_points["chin"],
                        face_points["eye_l"],
                        face_points["eye_r"],
                        face_points["mouth_l"],
                        face_points["mouth_r"],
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
                focal = float(w)
                cam = np.asarray([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]], dtype=np.float32)
                dist = np.zeros((4, 1), dtype=np.float32)
                ok, rvec, tvec = cv2.solvePnP(pts3d, pts2d, cam, dist, flags=cv2.SOLVEPNP_ITERATIVE)
                if ok:
                    rot, _ = cv2.Rodrigues(rvec)
                    sy = math.sqrt(rot[0, 0] ** 2 + rot[1, 0] ** 2)
                    info["pitch"] = float(np.degrees(np.arctan2(rot[2, 1], rot[2, 2])))
                    info["yaw"] = float(np.degrees(np.arctan2(-rot[2, 0], sy)))
                    info["roll"] = float(np.degrees(np.arctan2(rot[1, 0], rot[0, 0])))

                    axis = np.float32([[45, 0, 0], [0, 45, 0], [0, 0, 45]])
                    axis_points, _ = cv2.projectPoints(axis, rvec, tvec, cam, dist)
                    nose = tuple(int(v) for v in face_points["nose"])
                    info["head_pose_axis"] = {
                        "origin": nose,
                        "x": tuple(int(v) for v in axis_points[0].reshape(-1)),
                        "y": tuple(int(v) for v in axis_points[1].reshape(-1)),
                        "z": tuple(int(v) for v in axis_points[2].reshape(-1)),
                    }
        except Exception:
            pass

    pose = cache.get("mp_pose")
    if pose is not None:
        try:
            result = pose.process(rgb)
            if result.pose_landmarks:
                info["pose_landmarks"] = result.pose_landmarks
        except Exception:
            pass

    seg = cache.get("mp_seg")
    if seg is not None:
        try:
            seg_res = seg.process(rgb)
            if seg_res.segmentation_mask is not None:
                mask = (seg_res.segmentation_mask > 0.5).astype(np.uint8)
                person_context = _extract_person_context(
                    mask=mask,
                    face_boxes=info["face_boxes"],
                    pose_landmarks=info.get("pose_landmarks"),
                    width=w,
                    height=h,
                )
                if person_context.get("face_boxes"):
                    info["face_boxes"] = person_context["face_boxes"]
                    info["face_box"] = person_context["face_boxes"][0]
                info["subject_box"] = person_context.get("subject_box")
                info["other_person_boxes"] = person_context.get("other_boxes", [])
                info["other_area_ratio"] = float(person_context.get("other_area_ratio", 0.0))
                info["external_area_ratio"] = float(person_context.get("external_area_ratio", 0.0))
                info["internal_person_boxes"] = person_context.get("internal_boxes", [])
                info["internal_area_ratio"] = float(person_context.get("internal_area_ratio", 0.0))
                info["other_presence"] = bool(person_context.get("other_presence", False))
        except Exception:
            pass

    return info


def draw_pose_and_face(frame: np.ndarray, overlay_info: dict, cache: dict) -> np.ndarray:
    """把骨架、头部关键点、头姿坐标轴画到当前帧上。"""
    mp = cache.get("mp")
    pose_landmarks = overlay_info.get("pose_landmarks")
    if pose_landmarks is not None and mp is not None:
        try:
            drawer = mp.solutions.drawing_utils
            style = mp.solutions.drawing_styles
            drawer.draw_landmarks(
                frame,
                pose_landmarks,
                mp.solutions.pose.POSE_CONNECTIONS,
                landmark_drawing_spec=style.get_default_pose_landmarks_style(),
            )
        except Exception:
            pass

    face_boxes = overlay_info.get("face_boxes") or ([] if overlay_info.get("face_box") is None else [overlay_info["face_box"]])
    for idx, face_box in enumerate(face_boxes):
        x1, y1, x2, y2 = face_box
        color = (0, 255, 255) if idx == 0 else (0, 165, 255)
        thickness = 2 if idx == 0 else 1
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    subject_box = overlay_info.get("subject_box")
    if subject_box is not None:
        x1, y1, x2, y2 = subject_box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 120), 1)

    for idx, other_box in enumerate(overlay_info.get("other_person_boxes", []), start=1):
        x1, y1, x2, y2 = other_box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
        cv2.putText(frame, f"OTHER-{idx}", (x1, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1, cv2.LINE_AA)

    for idx, other_box in enumerate(overlay_info.get("internal_person_boxes", []), start=1):
        x1, y1, x2, y2 = other_box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 90, 255), 2)
        cv2.putText(frame, f"INSIDE-{idx}", (x1, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 90, 255), 1, cv2.LINE_AA)

    for _name, point in overlay_info.get("face_points", {}).items():
        cv2.circle(frame, point, 3, (255, 255, 0), -1)

    axis = overlay_info.get("head_pose_axis")
    if axis is not None:
        origin = axis["origin"]
        cv2.line(frame, origin, axis["x"], (0, 0, 255), 2)
        cv2.line(frame, origin, axis["y"], (0, 255, 0), 2)
        cv2.line(frame, origin, axis["z"], (255, 0, 0), 2)

    return frame


def build_event_summary(probs: np.ndarray, labels_key: list[str], fps: int):
    """把逐帧概率转换成中文事件时间段，便于 JSON 输出和人工阅读。"""
    events = probs_to_events(probs, labels_key, fps=fps, min_dur=MIN_DUR)
    summary = {}
    for label in labels_key:
        segments = []
        for start_sec, end_sec in events.get(label, []):
            s = max(0, int(round(start_sec * fps)))
            e = min(probs.shape[0], int(round(end_sec * fps)))
            segment_probs = probs[s:e, DEFAULT_LABELS.index(label)] if e > s else np.asarray([], dtype=np.float32)
            segments.append(
                {
                    "起始秒": round(float(start_sec), 3),
                    "结束秒": round(float(end_sec), 3),
                    "持续秒": round(float(end_sec - start_sec), 3),
                    "区间最大置信度": round(float(segment_probs.max()) if segment_probs.size else 0.0, 4),
                    "区间平均置信度": round(float(segment_probs.mean()) if segment_probs.size else 0.0, 4),
                }
            )
        summary[LABEL_NAME_CN.get(label, label)] = segments
    return events, summary


def active_labels_at_time(events: dict[str, list[tuple[float, float]]], t_sec: float) -> list[str]:
    """查询当前时间点有哪些后处理后的异常事件处于激活状态。"""
    active = []
    for label, segments in events.items():
        for start_sec, end_sec in segments:
            if start_sec <= t_sec < end_sec:
                active.append(label)
                break
    return active


def choose_feature_save_path(video_path: str | Path) -> Path | None:
    """根据配置决定是否保存本次推理提取到的特征。"""
    if not TOOL_INFER_SAVE_FEATURE_NPZ:
        return None
    if TOOL_INFER_FEATURE_NPZ_PATH.strip():
        return Path(TOOL_INFER_FEATURE_NPZ_PATH)
    return Path(TOOL_INFER_OUTPUT_VIDEO_PATH).with_name(f"{Path(video_path).stem}_infer_feats.npz")


def draw_prediction_panel(
    frame: np.ndarray,
    probs_row: np.ndarray,
    active_labels: list[str],
    t_sec: float,
    frame_idx: int,
    total_frames: int,
) -> np.ndarray:
    """把异常类别和置信度画到右侧信息面板上。"""
    h, w = frame.shape[:2]
    panel_w = min(420, max(300, int(w * 0.38)))
    x1 = max(0, w - panel_w)
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, 0), (w, h), (20, 20, 20), -1)
    frame = cv2.addWeighted(overlay, 0.28, frame, 0.72, 0)

    use_cn = prefer_cn_text()
    status_text = "当前状态：正常" if use_cn else "Status: Normal"
    status_color = (80, 220, 120)
    if active_labels:
        active_name = "、".join(LABEL_NAME_CN.get(label, label) for label in active_labels) if use_cn else ", ".join(active_labels)
        status_text = f"当前异常：{active_name}" if use_cn else f"Active: {active_name}"
        status_color = (60, 80, 240)

    frame = draw_text(frame, status_text, (x1 + 18, 24), status_color, font_size=24)
    frame = draw_text(
        frame,
        f"时间 {t_sec:.2f}s    帧 {frame_idx + 1}/{total_frames}" if use_cn else f"Time {t_sec:.2f}s   Frame {frame_idx + 1}/{total_frames}",
        (x1 + 18, 58),
        (255, 255, 255),
        font_size=20,
    )

    order = np.argsort(-probs_row)[: max(1, int(TOOL_INFER_TOPK))]
    base_y = 110
    for rank, label_idx in enumerate(order):
        label = DEFAULT_LABELS[int(label_idx)]
        prob = _safe_float(probs_row[int(label_idx)])
        label_text = LABEL_NAME_CN.get(label, label) if use_cn else label
        color = LABEL_COLORS.get(label, (200, 200, 200))
        row_y = base_y + rank * 68

        cv2.rectangle(frame, (x1 + 18, row_y + 24), (w - 24, row_y + 42), (60, 60, 60), -1)
        cv2.rectangle(
            frame,
            (x1 + 18, row_y + 24),
            (x1 + 18 + int((w - x1 - 42) * np.clip(prob, 0.0, 1.0)), row_y + 42),
            color,
            -1,
        )
        prefix = "高亮" if prob >= TOOL_INFER_DISPLAY_THR else "观察"
        display_prefix = prefix if use_cn else ("Alert" if prob >= TOOL_INFER_DISPLAY_THR else "Watch")
        conf_prefix = "置信度" if use_cn else "Score"
        frame = draw_text(frame, f"{display_prefix}：{label_text}" if use_cn else f"{display_prefix}: {label_text}", (x1 + 18, row_y), color, font_size=22)
        frame = draw_text(frame, f"{conf_prefix} {prob:.3f}", (x1 + 18, row_y + 46), (255, 255, 255), font_size=18)

    return frame


def save_prediction_json(
    video_path: str | Path,
    model_path: str | Path,
    output_video_path: str | Path,
    feature_npz_path: str | Path | None,
    probs: np.ndarray,
    events_cn: dict,
):
    """把本次推理摘要保存成中文 JSON，便于后续人工查看。"""
    output_json_path = Path(TOOL_INFER_OUTPUT_JSON_PATH)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)

    label_stats = {}
    for label_idx, label in enumerate(DEFAULT_LABELS):
        class_probs = probs[:, label_idx]
        label_stats[LABEL_NAME_CN.get(label, label)] = {
            "最大置信度": round(float(class_probs.max()), 4),
            "平均置信度": round(float(class_probs.mean()), 4),
            "高于显示阈值的帧数": int((class_probs >= TOOL_INFER_DISPLAY_THR).sum()),
        }

    payload = {
        "视频路径": str(video_path),
        "模型路径": str(model_path),
        "模型类型": str(TOOL_INFER_MODEL_TYPE),
        "输出视频路径": str(output_video_path),
        "特征文件路径": str(feature_npz_path) if feature_npz_path else "",
        "目标fps": int(TARGET_FPS),
        "标签顺序": list(DEFAULT_LABELS),
        "中文标签": {label: LABEL_NAME_CN.get(label, label) for label in DEFAULT_LABELS},
        "类别置信度统计": label_stats,
        "预测事件时间段": events_cn,
    }
    with output_json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"[infer] saved summary json: {output_json_path}")


def write_overlay_video(video_path: str | Path, idx_map: np.ndarray, fps_src: float, probs: np.ndarray, events: dict):
    """把关键点、骨架和异常置信度写入导出视频。"""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")

    # 这里先读取一帧，拿到输出视频的分辨率。
    first_idx = int(idx_map[0])
    cap.set(cv2.CAP_PROP_POS_FRAMES, first_idx)
    ok, first_frame = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError(f"cannot read first sampled frame from: {video_path}")

    h, w = first_frame.shape[:2]
    out_path = Path(TOOL_INFER_OUTPUT_VIDEO_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(TARGET_FPS),
        (w, h),
    )

    cache = {}
    last_idx = -1
    use_cn = prefer_cn_text()
    print(f"[infer] writing overlay video: {out_path}")
    for i, idx in enumerate(idx_map):
        idx = int(idx)
        if idx != last_idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                frame = first_frame.copy()
            last_idx = idx
        else:
            frame = frame.copy()

        t_sec = i / float(TARGET_FPS)
        overlay_info = analyze_frame_for_overlay(frame, cache)
        frame = draw_pose_and_face(frame, overlay_info, cache)

        head_pose_text = (
            f"Yaw {overlay_info['yaw']:.1f}  Pitch {overlay_info['pitch']:.1f}  Roll {overlay_info['roll']:.1f}"
        )
        cv2.rectangle(frame, (12, 10), (520, 74), (20, 20, 20), -1)
        title_text = "骨架/头部关键点可视化" if use_cn else "Pose and head landmarks"
        frame = draw_text(frame, title_text, (24, 18), (255, 255, 255), font_size=24)
        frame = draw_text(frame, head_pose_text, (24, 46), (180, 220, 255), font_size=18)

        active = active_labels_at_time(events, t_sec=t_sec)
        frame = draw_prediction_panel(frame, probs[i], active_labels=active, t_sec=t_sec, frame_idx=i, total_frames=len(idx_map))
        writer.write(frame)

        if (i + 1) % 300 == 0 or i + 1 == len(idx_map):
            print(f"[infer] overlay progress={i + 1}/{len(idx_map)}")

    writer.release()
    cap.release()
    print(f"[infer] saved overlay video: {out_path}")
    return out_path


def main():
    """单视频推理入口。"""
    video_path_text = TOOL_INFER_VIDEO_PATH.strip()
    if not video_path_text:
        raise ValueError("TOOL_INFER_VIDEO_PATH is empty, please set your local test video path in run_settings.py")
    video_path = Path(video_path_text)
    if not video_path.exists():
        raise FileNotFoundError(f"video not found: {video_path}")

    model_path = Path(TOOL_INFER_MODEL_PATH.strip())
    if not model_path.exists():
        raise FileNotFoundError(f"model not found: {model_path}")

    feature_npz_path = choose_feature_save_path(video_path)
    feat_payload, idx_map, fps_src = extract_features_for_video(video_path, save_npz_path=feature_npz_path)
    norm_feats = np.asarray(feat_payload["norm_feats"], dtype=np.float32)

    model = load_inference_model(
        model_path=model_path,
        model_type=TOOL_INFER_MODEL_TYPE,
        in_dim=int(norm_feats.shape[1]),
        n_classes=len(DEFAULT_LABELS),
    )
    probs = infer_full_sequence(model, norm_feats, device="cpu")
    events, events_cn = build_event_summary(probs=probs, labels_key=DEFAULT_LABELS, fps=TARGET_FPS)

    output_video_path = write_overlay_video(video_path, idx_map=idx_map, fps_src=fps_src, probs=probs, events=events)
    save_prediction_json(
        video_path=video_path,
        model_path=model_path,
        output_video_path=output_video_path,
        feature_npz_path=feature_npz_path,
        probs=probs,
        events_cn=events_cn,
    )


if __name__ == "__main__":
    main()
