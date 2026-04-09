# # -*- coding: utf-8 -*-
# from __future__ import annotations
#
# """DAiSEE 手动时序标注工具。
#
# 用途：
# 1. 逐个播放 DAiSEE 视频
# 2. 用数字键 1-5 标记训练所需的 5 类异常标签
# 3. 保存为训练端可直接读取的 NPZ 标签包
#
# 交互方式：
# - `1`-`5`：开始 / 结束当前类别的一个时间段
#     "1": "gaze_deviation",视线偏移
#     "2": "frequent_mouth_movement",频繁嘴部动作
#     "3": "unauthorized_person_presence",异常他人出现
#     "4": "leave_seat",离座
#     "5": "face_not_visible",人脸不可见
# - `0`：把当前视频直接保存为“全程正常”，并自动进入下一个视频
# - `Enter` / `n`：保存当前视频标注，并自动进入下一个视频
# - `Space`：播放 / 暂停
# - `a` / `d`：后退 / 前进 2 秒
# - `,` / `.`：后退 / 前进 1 帧
# - `r`：回到开头
# - `c`：清空当前视频全部标注
# - `u`：撤销最近一次已闭合的时间段
# - `q` / `Esc`：保存进度并退出
#
# 输出：
# - `outputs/labels_npz/manual_daisee_segments_v2.json`
# - `outputs/labels_npz/manual_labels_daisee_v2.npz`
# - `outputs/features_daisee_v2/<video_id>.npz`
# """
#
# import argparse
# import json
# import sys
# from copy import deepcopy
# from dataclasses import dataclass
# from datetime import datetime
# from pathlib import Path
#
# import cv2
# import numpy as np
#
# TRAIN_TEST_DIR = Path(__file__).resolve().parents[1] / "train_test_v1"
# if str(TRAIN_TEST_DIR) not in sys.path:
#     sys.path.append(str(TRAIN_TEST_DIR))
#
# from build_daisee_corpus_v2 import choose_video_file, load_daisee_labels
# from config import TARGET_FPS
# from daisee_settings import DAISEE_ALL_LABELS_CSV, DAISEE_DATASET_ROOT
# from feature_extract import _resample_indices, extract_video_to_npz
# from label_schema import DEFAULT_LABELS, LABEL_TO_INDEX
# from tool_infer_video_visualize import analyze_frame_for_overlay, draw_pose_and_face
#
#
# PROJECT_ROOT = Path(__file__).resolve().parents[2]
# DEFAULT_CORPUS_JSON = PROJECT_ROOT / "outputs" / "metadata" / "corpus_daisee_v2.json"
# DEFAULT_FEATURE_DIR = PROJECT_ROOT / "outputs" / "features_daisee_v2"
# DEFAULT_OUTPUT_JSON = PROJECT_ROOT / "outputs" / "labels_npz" / "manual_daisee_segments_v2.json"
# DEFAULT_OUTPUT_NPZ = PROJECT_ROOT / "outputs" / "labels_npz" / "manual_labels_daisee_v2.npz"
# DEFAULT_DATASET_ROOT = Path(DAISEE_DATASET_ROOT)
# DEFAULT_LABELS_CSV = Path(DAISEE_ALL_LABELS_CSV)
# DATASET_ROOT = DEFAULT_DATASET_ROOT
# WINDOW_NAME = "DAiSEE Manual Labeler"
# PANEL_BG = (24, 24, 24)
# TIMELINE_BG = (18, 18, 18)
# HELP_LINES = [
#     "1-5: start/stop label segment",
#     "0: save as normal and next",
#     "Enter/n: save and next",
#     "Space: play/pause",
#     "a/d: -/+2 sec, ,/. : -/+1 frame",
#     "r: restart, c: clear, u: undo, q: quit",
# ]
#
# LABEL_NAME_CN = {
#     "gaze_deviation": "视线偏移",
#     "frequent_mouth_movement": "频繁嘴部动作",
#     "unauthorized_person_presence": "异常他人出现",
#     "leave_seat": "离座",
#     "face_not_visible": "人脸不可见",
# }
#
# LABEL_COLORS = {
#     "gaze_deviation": (52, 152, 219),
#     "frequent_mouth_movement": (46, 204, 113),
#     "unauthorized_person_presence": (155, 89, 182),
#     "leave_seat": (231, 76, 60),
#     "face_not_visible": (241, 196, 15),
# }
#
# KEY_LABEL_MAP = {
#     "1": "gaze_deviation",
#     "2": "frequent_mouth_movement",
#     "3": "unauthorized_person_presence",
#     "4": "leave_seat",
#     "5": "face_not_visible",
# }
#
# _FONT_CACHE: dict[int, object | None] = {}
#
#
# @dataclass
# class VideoItem:
#     """单个待标注视频的基本信息。"""
#
#     vid: str
#     video_path: Path
#     split: str
#     subject_id: str
#     official_labels: dict
#     clip_file_name: str
#     relative_path: str
#
#
# @dataclass
# class VideoAnnotation:
#     """当前视频在界面中的临时标注状态。"""
#
#     segments: dict[str, list[list[int]]]
#     active_starts: dict[str, int | None]
#     undo_stack: list[tuple[str, int, int]]
#
#
# def now_iso() -> str:
#     """返回当前本地时间字符串。"""
#     return datetime.now().isoformat(timespec="seconds")
#
#
# def _try_load_font(size: int):
#     """优先使用 Windows 常见中文字体；失败时回退到 OpenCV 英文文字。"""
#     if size in _FONT_CACHE:
#         return _FONT_CACHE[size]
#     try:
#         from PIL import ImageFont
#     except Exception:
#         _FONT_CACHE[size] = None
#         return None
#
#     for font_path in (
#         r"C:\Windows\Fonts\msyh.ttc",
#         r"C:\Windows\Fonts\simhei.ttf",
#         r"C:\Windows\Fonts\simsun.ttc",
#     ):
#         path = Path(font_path)
#         if path.exists():
#             try:
#                 _FONT_CACHE[size] = ImageFont.truetype(str(path), size=size)
#                 return _FONT_CACHE[size]
#             except Exception:
#                 continue
#     _FONT_CACHE[size] = None
#     return None
#
#
# def draw_text(frame: np.ndarray, text: str, origin: tuple[int, int], color=(255, 255, 255), font_size: int = 20):
#     """在画面上写字，支持中文字体回退。"""
#     font = _try_load_font(size=font_size)
#     if font is None:
#         safe_text = text.encode("ascii", errors="ignore").decode("ascii")
#         safe_text = safe_text if safe_text.strip() else "N/A"
#         cv2.putText(frame, safe_text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
#         return frame
#
#     from PIL import Image, ImageDraw
#
#     rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#     image = Image.fromarray(rgb)
#     draw = ImageDraw.Draw(image)
#     draw.text(origin, text, font=font, fill=(int(color[2]), int(color[1]), int(color[0])))
#     return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
#
#
# def put_line(canvas: np.ndarray, text: str, x: int, y: int, color=(255, 255, 255), font_size: int = 20):
#     """简化的多行文字绘制包装。"""
#     draw_text(canvas, text, (x, y), color=color, font_size=font_size)
#
#
# def resize_for_display(frame: np.ndarray, max_width: int = 960, max_height: int = 720) -> np.ndarray:
#     """把预览帧缩放到更合适的窗口尺寸。"""
#     h, w = frame.shape[:2]
#     scale = min(max_width / max(1, w), max_height / max(1, h), 1.0)
#     if scale >= 0.999:
#         return frame
#     return cv2.resize(frame, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
#
#
# def unique_paths(paths: list[Path]) -> list[Path]:
#     """按顺序去重候选路径。"""
#     seen = set()
#     output: list[Path] = []
#     for path in paths:
#         normalized = str(path).lower()
#         if normalized in seen:
#             continue
#         seen.add(normalized)
#         output.append(path)
#     return output
#
#
# def resolve_video_path(entry: dict) -> Path | None:
#     """兼容旧绝对路径和当前副本路径，尽量定位到真实视频文件。"""
#     metadata = entry.get("metadata", {})
#     raw_video_path = str(entry.get("video_path", "")).strip()
#     raw_relative_path = str(metadata.get("relative_path", "")).strip()
#     candidates: list[Path] = []
#
#     if raw_video_path:
#         candidates.append(Path(raw_video_path))
#
#     if raw_relative_path:
#         candidates.append(DATASET_ROOT / Path(raw_relative_path))
#
#     normalized_video = raw_video_path.replace("/", "\\")
#     if "DataSet\\" in normalized_video:
#         dataset_tail = normalized_video.split("DataSet\\", 1)[1]
#         candidates.append(DATASET_ROOT / Path(dataset_tail))
#
#     if "DAiSEE\\" in normalized_video:
#         daisee_tail = normalized_video.split("DAiSEE\\", 1)[1]
#         candidates.append(PROJECT_ROOT / "DAiSEE" / Path(daisee_tail))
#
#     for path in unique_paths(candidates):
#         if path.exists():
#             return path
#     return None
#
#
# def load_video_items(corpus_json: Path, splits: set[str]) -> list[VideoItem]:
#     """从语料索引 JSON 里读取待标注视频列表。"""
#     if not corpus_json.exists():
#         raise FileNotFoundError(f"missing corpus json: {corpus_json}")
#
#     with corpus_json.open("r", encoding="utf-8") as f:
#         corpus = json.load(f)
#
#     items: list[VideoItem] = []
#     missing = 0
#     for vid, entry in sorted(corpus.get("labels", {}).items()):
#         metadata = entry.get("metadata", {})
#         split = str(metadata.get("split", "")).strip().lower()
#         if splits and split not in splits:
#             continue
#         video_path = resolve_video_path(entry)
#         if video_path is None:
#             missing += 1
#             continue
#         items.append(
#             VideoItem(
#                 vid=vid,
#                 video_path=video_path,
#                 split=split,
#                 subject_id=str(metadata.get("subject_id", "")),
#                 official_labels=metadata.get("daisee_labels", {}),
#                 clip_file_name=str(metadata.get("clip_file_name", "")),
#                 relative_path=str(metadata.get("relative_path", "")),
#             )
#         )
#     print(f"[manual-label] loaded videos={len(items)} missing_paths={missing}")
#     return items
#
#
# def load_video_items_from_dataset(dataset_root: Path, labels_csv: Path, splits: set[str]) -> list[VideoItem]:
#     """在没有 corpus json 时，直接从 DAiSEE 原始目录扫描视频。"""
#     split_name_map = {
#         "Train": "train",
#         "Validation": "val",
#         "Test": "test",
#     }
#     official_labels = load_daisee_labels(labels_csv) if labels_csv.exists() else {}
#     items: list[VideoItem] = []
#
#     for split_dir_name, split_name in split_name_map.items():
#         if splits and split_name not in splits:
#             continue
#         split_dir = dataset_root / split_dir_name
#         if not split_dir.exists():
#             continue
#
#         for subject_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
#             for clip_dir in sorted(path for path in subject_dir.iterdir() if path.is_dir()):
#                 video_path = choose_video_file(clip_dir)
#                 if video_path is None:
#                     continue
#                 clip_stem = video_path.stem
#                 items.append(
#                     VideoItem(
#                         vid=clip_stem,
#                         video_path=video_path,
#                         split=split_name,
#                         subject_id=subject_dir.name,
#                         official_labels=official_labels.get(video_path.name, official_labels.get(clip_stem, {})),
#                         clip_file_name=video_path.name,
#                         relative_path=str(video_path.relative_to(dataset_root)),
#                     )
#                 )
#
#     print(f"[manual-label] scanned dataset videos={len(items)} from {dataset_root}")
#     return items
#
#
# def load_annotation_store(output_json: Path) -> dict:
#     """读取已有标注进度，没有就初始化一个空结构。"""
#     if output_json.exists():
#         with output_json.open("r", encoding="utf-8") as f:
#             payload = json.load(f)
#     else:
#         payload = {"meta": {}, "videos": {}}
#
#     payload.setdefault("meta", {})
#     payload.setdefault("videos", {})
#     payload["meta"]["project_root"] = str(PROJECT_ROOT)
#     payload["meta"]["labels_key"] = list(DEFAULT_LABELS)
#     payload["meta"]["target_fps"] = int(TARGET_FPS)
#     payload["meta"]["updated_at"] = now_iso()
#     return payload
#
#
# def save_annotation_store(store: dict, output_json: Path):
#     """把人工标注进度写回 JSON。"""
#     output_json.parent.mkdir(parents=True, exist_ok=True)
#     store["meta"]["updated_at"] = now_iso()
#     with output_json.open("w", encoding="utf-8") as f:
#         json.dump(store, f, indent=2, ensure_ascii=False)
#
#
# def normalize_segment(start: int, end: int, total_frames: int) -> list[int]:
#     """把区间标准化为闭开区间 [start, end)。"""
#     start = int(np.clip(start, 0, max(0, total_frames - 1)))
#     end = int(np.clip(end, 0, total_frames))
#     if end <= start:
#         end = min(total_frames, start + 1)
#     return [start, end]
#
#
# def merge_segments(segments: list[list[int]], total_frames: int) -> list[list[int]]:
#     """合并重叠或相邻的时间段。"""
#     if not segments:
#         return []
#     normalized = sorted(normalize_segment(seg[0], seg[1], total_frames) for seg in segments)
#     merged: list[list[int]] = [normalized[0]]
#     for start, end in normalized[1:]:
#         prev = merged[-1]
#         if start <= prev[1]:
#             prev[1] = max(prev[1], end)
#         else:
#             merged.append([start, end])
#     return merged
#
#
# def annotation_from_store(entry: dict | None, total_frames: int) -> VideoAnnotation:
#     """把 JSON 里的结构转成界面内部状态。"""
#     segments: dict[str, list[list[int]]] = {label: [] for label in DEFAULT_LABELS}
#     if entry:
#         for label in DEFAULT_LABELS:
#             raw_segments = entry.get("segments", {}).get(label, [])
#             segments[label] = merge_segments([[int(seg[0]), int(seg[1])] for seg in raw_segments], total_frames)
#     return VideoAnnotation(
#         segments=segments,
#         active_starts={label: None for label in DEFAULT_LABELS},
#         undo_stack=[],
#     )
#
#
# def close_open_segments(annotation: VideoAnnotation, current_frame: int, total_frames: int):
#     """在保存前，把仍然打开的区间都自动闭合到当前帧。"""
#     for label in DEFAULT_LABELS:
#         start = annotation.active_starts.get(label)
#         if start is None:
#             continue
#         segment = normalize_segment(start, current_frame + 1, total_frames)
#         annotation.segments[label].append(segment)
#         annotation.segments[label] = merge_segments(annotation.segments[label], total_frames)
#         annotation.undo_stack.append((label, segment[0], segment[1]))
#         annotation.active_starts[label] = None
#
#
# def build_store_entry(item: VideoItem, annotation: VideoAnnotation, total_frames: int, fps: int) -> dict:
#     """把当前视频的标注状态序列化成 JSON 可保存结构。"""
#     clean_segments: dict[str, list[list[int]]] = {}
#     for label in DEFAULT_LABELS:
#         clean_segments[label] = merge_segments(annotation.segments[label], total_frames)
#
#     return {
#         "video_path": str(item.video_path),
#         "split": item.split,
#         "subject_id": item.subject_id,
#         "clip_file_name": item.clip_file_name,
#         "relative_path": item.relative_path,
#         "official_daisee_labels": item.official_labels,
#         "fps": int(fps),
#         "total_frames": int(total_frames),
#         "annotated_at": now_iso(),
#         "segments": clean_segments,
#     }
#
#
# def mask_from_segments(total_frames: int, segments: list[list[int]]) -> np.ndarray:
#     """把时间段列表转成逐帧二值序列。"""
#     mask = np.zeros(total_frames, dtype=np.float32)
#     for start, end in segments:
#         start, end = normalize_segment(start, end, total_frames)
#         mask[start:end] = 1.0
#     return mask
#
#
# def export_store_to_npz(store: dict, output_npz: Path):
#     """把 JSON 标注导出成训练可直接读取的 NPZ 标签包。"""
#     output_npz.parent.mkdir(parents=True, exist_ok=True)
#     payload: dict[str, np.ndarray] = {"labels_key": np.asarray(DEFAULT_LABELS)}
#
#     for vid, entry in sorted(store.get("videos", {}).items()):
#         total_frames = int(entry.get("total_frames", 0))
#         fps = int(entry.get("fps", TARGET_FPS))
#         if total_frames <= 0:
#             continue
#
#         labels = np.zeros((total_frames, len(DEFAULT_LABELS)), dtype=np.float32)
#         weak_labels = np.zeros_like(labels, dtype=np.float32)
#         scores = np.zeros_like(labels, dtype=np.float32)
#         class_mask = np.ones_like(labels, dtype=np.float32)
#         frame_mask = np.ones(total_frames, dtype=np.float32)
#
#         for label in DEFAULT_LABELS:
#             idx = LABEL_TO_INDEX[label]
#             mask = mask_from_segments(total_frames, entry.get("segments", {}).get(label, []))
#             labels[:, idx] = mask
#             weak_labels[:, idx] = mask
#             scores[:, idx] = mask
#
#         payload[f"{vid}__labels"] = labels
#         payload[f"{vid}__mask"] = frame_mask
#         payload[f"{vid}__class_mask"] = class_mask
#         payload[f"{vid}__weak_labels"] = weak_labels
#         payload[f"{vid}__scores"] = scores
#         payload[f"{vid}__fps"] = np.asarray([fps], dtype=np.int32)
#
#     np.savez_compressed(output_npz, **payload)
#
#
# def feature_frame_count(feature_dir: Path, vid: str) -> int | None:
#     """如果特征文件已经存在，就优先用它的帧数对齐标签长度。"""
#     feature_path = feature_dir / f"{vid}.npz"
#     if not feature_path.exists():
#         return None
#     data = np.load(str(feature_path), allow_pickle=True)
#     if "norm_feats" in data:
#         return int(np.asarray(data["norm_feats"]).shape[0])
#     if "feats" in data:
#         return int(np.asarray(data["feats"]).shape[0])
#     return None
#
#
# def load_sampled_frames(video_path: Path, feature_len: int | None = None) -> tuple[list[np.ndarray], int]:
#     """按训练时一致的 30 FPS 抽样，加载当前视频的预览帧。"""
#     cap = cv2.VideoCapture(str(video_path))
#     if not cap.isOpened():
#         raise RuntimeError(f"cannot open video: {video_path}")
#
#     fps_src = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
#     n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
#     if n_src <= 0:
#         cap.release()
#         raise RuntimeError(f"empty video: {video_path}")
#
#     idx_map = _resample_indices(n_src=n_src, fps_src=fps_src, fps_tgt=TARGET_FPS)
#     last_idx = -1
#     last_frame = None
#     frames: list[np.ndarray] = []
#     for idx in idx_map.tolist():
#         idx = int(idx)
#         if idx != last_idx:
#             cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
#             ok, frame = cap.read()
#             if not ok:
#                 frame = last_frame.copy() if last_frame is not None else np.zeros((360, 640, 3), dtype=np.uint8)
#             last_frame = frame
#             last_idx = idx
#         frames.append(last_frame.copy())
#     cap.release()
#
#     if feature_len is not None and feature_len > 0:
#         if len(frames) > feature_len:
#             frames = frames[:feature_len]
#         elif len(frames) < feature_len and frames:
#             frames.extend(frames[-1].copy() for _ in range(feature_len - len(frames)))
#
#     return frames, int(TARGET_FPS)
#
#
# def ensure_feature_npz(item: VideoItem, feature_dir: Path, overwrite: bool = False) -> Path:
#     """确保当前视频对应的特征 npz 已经生成。"""
#     feature_dir.mkdir(parents=True, exist_ok=True)
#     feature_path = feature_dir / f"{item.vid}.npz"
#     if feature_path.exists() and not overwrite:
#         return feature_path
#     return extract_video_to_npz(item.video_path, item.vid, out_dir=feature_dir)
#
#
# def total_labeled_frames(annotation: VideoAnnotation, label: str) -> int:
#     """统计某一类当前累计已标注帧数。"""
#     return int(sum(end - start for start, end in annotation.segments[label]))
#
#
# def summarize_label_entry(entry: dict) -> str:
#     """把当前视频标签摘要压成一行控制台文字。"""
#     fps = max(1, int(entry.get("fps", TARGET_FPS)))
#     summaries = []
#     for label in DEFAULT_LABELS:
#         segments = entry.get("segments", {}).get(label, [])
#         if not segments:
#             continue
#         total_frames = sum(int(end) - int(start) for start, end in segments)
#         total_sec = total_frames / float(fps)
#         summaries.append(f"{label}={len(segments)}seg/{total_sec:.2f}s")
#     return "normal(no positive segments)" if not summaries else ", ".join(summaries)
#
#
# def summarize_feature_npz(feature_path: Path) -> str:
#     """读取特征 npz 并生成便于核对的摘要。"""
#     data = np.load(str(feature_path), allow_pickle=True)
#     raw_feats = np.asarray(data["raw_feats"], dtype=np.float32)
#     frames, dims = raw_feats.shape
#     multi_face_frames = int((raw_feats[:, 15] > 0.5).sum()) if dims > 15 else 0
#     extra_people_frames = int((raw_feats[:, 18] > 0.5).sum()) if dims > 18 else 0
#     other_area_max = float(raw_feats[:, 20].max()) if dims > 20 else 0.0
#     other_area_mean = float(raw_feats[:, 20].mean()) if dims > 20 else 0.0
#     return (
#         f"frames={frames} dims={dims} "
#         f"multi_face_frames={multi_face_frames} "
#         f"other_people_frames={extra_people_frames} "
#         f"other_area_max={other_area_max:.4f} "
#         f"other_area_mean={other_area_mean:.4f}"
#     )
#
#
# def remove_last_segment(annotation: VideoAnnotation, total_frames: int) -> bool:
#     """撤销最近一次闭合成功的时间段。"""
#     if not annotation.undo_stack:
#         return False
#     label, start, end = annotation.undo_stack.pop()
#     kept: list[list[int]] = []
#     removed = False
#     for seg in annotation.segments[label]:
#         if not removed and int(seg[0]) == int(start) and int(seg[1]) == int(end):
#             removed = True
#             continue
#         kept.append(seg)
#     annotation.segments[label] = merge_segments(kept, total_frames)
#     return removed
#
#
# def official_labels_to_text(labels: dict) -> str:
#     """把官方 DAiSEE 四维标签压成一行文字。"""
#     if not labels:
#         return "DAiSEE: N/A"
#     return (
#         f"DAiSEE boredom={labels.get('boredom', 'N/A')} "
#         f"engagement={labels.get('engagement', 'N/A')} "
#         f"confusion={labels.get('confusion', 'N/A')} "
#         f"frustration={labels.get('frustration', 'N/A')}"
#     )
#
#
# def timeline_x(total_width: int, current_frame: int, total_frames: int) -> int:
#     """把帧下标映射到时间轴像素位置。"""
#     if total_frames <= 1:
#         return 0
#     return int(round(np.clip(current_frame / float(total_frames - 1), 0.0, 1.0) * total_width))
#
#
# def render_annotation_canvas(
#     raw_frame: np.ndarray,
#     item: VideoItem,
#     annotation: VideoAnnotation,
#     current_frame: int,
#     total_frames: int,
#     progress_text: str,
#     playing: bool,
# ) -> np.ndarray:
#     """渲染标注界面。"""
#     preview = resize_for_display(raw_frame)
#     ph, pw = preview.shape[:2]
#     panel_w = 520
#     timeline_h = 190
#     canvas = np.full((ph + timeline_h, pw + panel_w, 3), PANEL_BG, dtype=np.uint8)
#     canvas[:ph, :pw] = preview
#     canvas[ph:, :] = TIMELINE_BG
#
#     header_color = (120, 220, 255)
#     put_line(canvas, f"Video {item.vid}", pw + 20, 18, header_color, 24)
#     put_line(canvas, progress_text, pw + 20, 50, (255, 255, 255), 20)
#     put_line(canvas, f"split={item.split} subject={item.subject_id}", pw + 20, 82, (200, 200, 200), 18)
#     put_line(canvas, official_labels_to_text(item.official_labels), pw + 20, 110, (200, 200, 200), 18)
#
#     t_sec = current_frame / float(max(1, TARGET_FPS))
#     status = "PLAYING" if playing else "PAUSED"
#     status_color = (80, 220, 120) if playing else (80, 180, 255)
#     put_line(canvas, f"{status}  frame={current_frame + 1}/{total_frames}  time={t_sec:.2f}s", pw + 20, 146, status_color, 22)
#
#     info_y = 188
#     for digit, label in KEY_LABEL_MAP.items():
#         cn_name = LABEL_NAME_CN[label]
#         active = annotation.active_starts[label]
#         labeled_frames = total_labeled_frames(annotation, label)
#         label_color = LABEL_COLORS[label]
#         state_text = f"recording from {active / float(TARGET_FPS):.2f}s" if active is not None else "idle"
#         put_line(
#             canvas,
#             f"[{digit}] {label} | {cn_name}",
#             pw + 20,
#             info_y,
#             label_color,
#             21,
#         )
#         put_line(
#             canvas,
#             f"segments={len(annotation.segments[label])} labeled={labeled_frames}f state={state_text}",
#             pw + 44,
#             info_y + 26,
#             (220, 220, 220),
#             18,
#         )
#         info_y += 58
#
#     help_y = min(ph - 150, info_y + 8)
#     for line in HELP_LINES:
#         put_line(canvas, line, pw + 20, help_y, (190, 190, 190), 17)
#         help_y += 24
#
#     timeline_left = 180
#     timeline_right = canvas.shape[1] - 40
#     bar_w = max(200, timeline_right - timeline_left)
#     base_y = ph + 28
#     playhead_x = timeline_left + timeline_x(bar_w, current_frame, total_frames)
#
#     put_line(canvas, "Timeline", 20, ph + 16, (255, 255, 255), 22)
#     cv2.line(canvas, (playhead_x, ph + 18), (playhead_x, canvas.shape[0] - 24), (255, 255, 255), 1, cv2.LINE_AA)
#
#     for idx, label in enumerate(DEFAULT_LABELS):
#         row_y = base_y + idx * 30
#         label_color = LABEL_COLORS[label]
#         put_line(canvas, f"{idx + 1}. {label}", 20, row_y - 10, label_color, 18)
#         cv2.rectangle(canvas, (timeline_left, row_y - 4), (timeline_left + bar_w, row_y + 12), (70, 70, 70), 1)
#
#         for start, end in annotation.segments[label]:
#             x1 = timeline_left + timeline_x(bar_w, start, total_frames)
#             x2 = timeline_left + timeline_x(bar_w, max(start, end - 1), total_frames)
#             cv2.rectangle(canvas, (x1, row_y - 3), (max(x1 + 1, x2), row_y + 11), label_color, -1)
#
#         active_start = annotation.active_starts[label]
#         if active_start is not None:
#             x1 = timeline_left + timeline_x(bar_w, active_start, total_frames)
#             x2 = timeline_left + timeline_x(bar_w, current_frame, total_frames)
#             cv2.rectangle(canvas, (min(x1, x2), row_y - 3), (max(x1 + 1, x2), row_y + 11), label_color, 2)
#
#     cv2.rectangle(canvas, (0, 0), (canvas.shape[1] - 1, canvas.shape[0] - 1), (45, 45, 45), 1)
#     return canvas
#
#
# def key_to_char(key_code: int) -> str | None:
#     """把 waitKeyEx 返回值转换为常见单字符。"""
#     if 0 <= key_code <= 255:
#         ch = chr(key_code)
#         if ch.isprintable():
#             return ch.lower()
#     return None
#
#
# def annotate_video(
#     item: VideoItem,
#     existing_entry: dict | None,
#     feature_dir: Path,
#     progress_text: str,
# ) -> tuple[str, dict | None]:
#     """打开单个视频进行交互标注。"""
#     feature_len = feature_frame_count(feature_dir, item.vid)
#     frames, fps = load_sampled_frames(item.video_path, feature_len=feature_len)
#     if not frames:
#         raise RuntimeError(f"video has no sampled frames: {item.video_path}")
#
#     annotation = annotation_from_store(existing_entry, total_frames=len(frames))
#     current_frame = 0
#     playing = True
#     overlay_runtime_cache: dict = {}
#     overlay_info_cache: dict[int, dict] = {}
#     overlay_error: str | None = None
#
#     while True:
#         display_frame = frames[current_frame].copy()
#         if overlay_error is None:
#             try:
#                 overlay_info = overlay_info_cache.get(current_frame)
#                 if overlay_info is None:
#                     overlay_info = analyze_frame_for_overlay(display_frame, overlay_runtime_cache)
#                     overlay_info_cache[current_frame] = overlay_info
#                 display_frame = draw_pose_and_face(display_frame, overlay_info, overlay_runtime_cache)
#                 cv2.rectangle(display_frame, (10, 10), (860, 154), (20, 20, 20), -1)
#                 display_frame = draw_text(display_frame, "Overlay: face/pose/head", (18, 18), (255, 255, 255), 20)
#                 display_frame = draw_text(
#                     display_frame,
#                     (
#                         f"Yaw {overlay_info.get('yaw', 0.0):.1f}  "
#                         f"Pitch {overlay_info.get('pitch', 0.0):.1f}  "
#                         f"Roll {overlay_info.get('roll', 0.0):.1f}"
#                     ),
#                     (18, 44),
#                     (180, 220, 255),
#                     18,
#                 )
#                 face_state = str(overlay_info.get("face_state", "unknown")).upper()
#                 face_count = int(overlay_info.get("n_faces", 0))
#                 face_color = (80, 220, 120) if face_count == 1 else ((0, 180, 255) if face_count > 1 else (80, 80, 255))
#                 display_frame = draw_text(
#                     display_frame,
#                     f"Faces {face_count}  State {face_state}  FacePts {len(overlay_info.get('face_points', {}))}",
#                     (18, 70),
#                     face_color,
#                     18,
#                 )
#                 other_boxes = len(overlay_info.get("other_person_boxes", []))
#                 other_ratio = float(overlay_info.get("other_area_ratio", 0.0))
#                 external_ratio = float(overlay_info.get("external_area_ratio", 0.0))
#                 internal_boxes = len(overlay_info.get("internal_person_boxes", []))
#                 internal_ratio = float(overlay_info.get("internal_area_ratio", 0.0))
#                 other_presence = bool(overlay_info.get("other_presence", False))
#                 other_color = (255, 0, 255) if other_presence else (180, 180, 180)
#                 display_frame = draw_text(
#                     display_frame,
#                     f"OutsideBoxes {other_boxes}  OutsideRatio {external_ratio:.3f}  OTHER {'YES' if other_presence else 'NO'}",
#                     (18, 96),
#                     other_color,
#                     18,
#                 )
#                 internal_color = (0, 90, 255) if internal_boxes > 0 or internal_ratio > 0.0 else (180, 180, 180)
#                 display_frame = draw_text(
#                     display_frame,
#                     f"InsideBoxes {internal_boxes}  InsideRatio {internal_ratio:.3f}  CombinedOther {other_ratio:.3f}",
#                     (18, 122),
#                     internal_color,
#                     18,
#                 )
#             except Exception as exc:
#                 overlay_error = str(exc)
#                 print(f"[manual-label][warn] overlay disabled for {item.vid}: {overlay_error}")
#
#         if overlay_error:
#             cv2.rectangle(display_frame, (10, 10), (450, 48), (20, 20, 20), -1)
#             display_frame = draw_text(display_frame, "Overlay unavailable", (18, 18), (0, 180, 255), 20)
#
#         canvas = render_annotation_canvas(
#             raw_frame=display_frame,
#             item=item,
#             annotation=annotation,
#             current_frame=current_frame,
#             total_frames=len(frames),
#             progress_text=progress_text,
#             playing=playing,
#         )
#         cv2.imshow(WINDOW_NAME, canvas)
#
#         window_state = cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE)
#         if window_state < 1:
#             close_open_segments(annotation, current_frame=current_frame, total_frames=len(frames))
#             return "quit", build_store_entry(item, annotation, total_frames=len(frames), fps=fps)
#
#         delay = max(1, int(round(1000.0 / float(fps)))) if playing else 30
#         key_code = cv2.waitKeyEx(delay)
#         key_char = key_to_char(key_code) if key_code != -1 else None
#
#         if key_code in (13, 10) or key_char == "n":
#             close_open_segments(annotation, current_frame=current_frame, total_frames=len(frames))
#             return "save", build_store_entry(item, annotation, total_frames=len(frames), fps=fps)
#
#         if key_char == "0":
#             annotation = annotation_from_store(None, total_frames=len(frames))
#             return "save", build_store_entry(item, annotation, total_frames=len(frames), fps=fps)
#
#         if key_code in (27,) or key_char == "q":
#             close_open_segments(annotation, current_frame=current_frame, total_frames=len(frames))
#             return "quit", build_store_entry(item, annotation, total_frames=len(frames), fps=fps)
#
#         if key_char == " ":
#             playing = not playing
#             continue
#
#         if key_char in KEY_LABEL_MAP:
#             label = KEY_LABEL_MAP[key_char]
#             start = annotation.active_starts.get(label)
#             if start is None:
#                 annotation.active_starts[label] = current_frame
#             else:
#                 segment = normalize_segment(start, current_frame + 1, len(frames))
#                 annotation.segments[label].append(segment)
#                 annotation.segments[label] = merge_segments(annotation.segments[label], len(frames))
#                 annotation.undo_stack.append((label, segment[0], segment[1]))
#                 annotation.active_starts[label] = None
#             continue
#
#         if key_char == "c":
#             annotation = annotation_from_store(None, total_frames=len(frames))
#             playing = False
#             continue
#
#         if key_char == "u":
#             remove_last_segment(annotation, total_frames=len(frames))
#             playing = False
#             continue
#
#         if key_char == "r":
#             current_frame = 0
#             playing = False
#             continue
#
#         if key_char == "a":
#             current_frame = max(0, current_frame - int(round(2 * fps)))
#             playing = False
#             continue
#
#         if key_char == "d":
#             current_frame = min(len(frames) - 1, current_frame + int(round(2 * fps)))
#             playing = False
#             continue
#
#         if key_char == ",":
#             current_frame = max(0, current_frame - 1)
#             playing = False
#             continue
#
#         if key_char == ".":
#             current_frame = min(len(frames) - 1, current_frame + 1)
#             playing = False
#             continue
#
#         if key_code == -1 and playing:
#             if current_frame < len(frames) - 1:
#                 current_frame += 1
#             else:
#                 playing = False
#
#
# def parse_args() -> argparse.Namespace:
#     """解析命令行参数。"""
#     parser = argparse.ArgumentParser(description="DAiSEE 手动时序标注工具")
#     parser.add_argument("--corpus-json", default=str(DEFAULT_CORPUS_JSON), help="语料索引 JSON 路径")
#     parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT), help="DAiSEE 原始 DataSet 根目录")
#     parser.add_argument("--labels-csv", default=str(DEFAULT_LABELS_CSV), help="DAiSEE 官方 AllLabels.csv 路径")
#     parser.add_argument("--feature-dir", default=str(DEFAULT_FEATURE_DIR), help="特征 npz 目录，用于帧数对齐")
#     parser.add_argument("--output-json", default=str(DEFAULT_OUTPUT_JSON), help="手动标注 JSON 输出路径")
#     parser.add_argument("--output-npz", default=str(DEFAULT_OUTPUT_NPZ), help="训练标签 NPZ 输出路径")
#     parser.add_argument("--splits", default="train,val,test", help="需要标注的数据划分，用逗号分隔")
#     parser.add_argument("--start-from", default="", help="从指定 video id 开始")
#     parser.add_argument("--limit", type=int, default=0, help="最多处理多少个视频，0 表示不限制")
#     parser.add_argument("--relabel", action="store_true", help="即使已标注过，也重新进入这些视频")
#     parser.add_argument("--overwrite-feature", action="store_true", help="保存视频后强制重提当前视频特征")
#     parser.add_argument("--export-only", action="store_true", help="只把现有 JSON 进度导出为 NPZ，不打开标注窗口")
#     return parser.parse_args()
#
#
# def filter_items(items: list[VideoItem], start_from: str, limit: int) -> list[VideoItem]:
#     """根据开始视频和数量上限裁剪待处理列表。"""
#     if start_from:
#         matching_indices = [idx for idx, item in enumerate(items) if item.vid == start_from]
#         if not matching_indices:
#             raise ValueError(f"start video id not found: {start_from}")
#         items = items[matching_indices[0] :]
#     if limit > 0:
#         items = items[:limit]
#     return items
#
#
# def main():
#     """工具入口。"""
#     args = parse_args()
#     corpus_json = Path(args.corpus_json)
#     dataset_root = Path(args.dataset_root)
#     labels_csv = Path(args.labels_csv)
#     feature_dir = Path(args.feature_dir)
#     output_json = Path(args.output_json)
#     output_npz = Path(args.output_npz)
#     splits = {item.strip().lower() for item in str(args.splits).split(",") if item.strip()}
#
#     store = load_annotation_store(output_json)
#     if args.export_only:
#         export_store_to_npz(store, output_npz)
#         print(f"[manual-label] exported npz: {output_npz}")
#         return
#
#     if corpus_json.exists():
#         items = load_video_items(corpus_json=corpus_json, splits=splits)
#     else:
#         print(f"[manual-label] corpus not found, fallback to dataset scan: {dataset_root}")
#         items = load_video_items_from_dataset(dataset_root=dataset_root, labels_csv=labels_csv, splits=splits)
#     items = filter_items(items=items, start_from=args.start_from, limit=args.limit)
#
#     if not items:
#         raise RuntimeError("no videos matched the current filters")
#
#     cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
#     total = len(items)
#     processed = 0
#     try:
#         for idx, item in enumerate(items, start=1):
#             existing_entry = store.get("videos", {}).get(item.vid)
#             if existing_entry is not None and not args.relabel:
#                 processed += 1
#                 continue
#
#             progress_text = f"progress {idx}/{total} | labeled={len(store.get('videos', {}))}"
#             print(f"[manual-label] open {item.vid} ({idx}/{total})")
#             action, entry = annotate_video(
#                 item=item,
#                 existing_entry=existing_entry,
#                 feature_dir=feature_dir,
#                 progress_text=progress_text,
#             )
#
#             if entry is not None:
#                 store.setdefault("videos", {})[item.vid] = deepcopy(entry)
#                 save_annotation_store(store, output_json)
#                 export_store_to_npz(store, output_npz)
#                 feature_path = ensure_feature_npz(item=item, feature_dir=feature_dir, overwrite=args.overwrite_feature)
#                 feature_frames = feature_frame_count(feature_dir, item.vid)
#                 if feature_frames is not None and feature_frames != int(entry["total_frames"]):
#                     raise RuntimeError(
#                         f"feature/label length mismatch for {item.vid}: "
#                         f"feature_frames={feature_frames} label_frames={entry['total_frames']}"
#                     )
#                 store["videos"][item.vid]["feature_npz_path"] = str(feature_path)
#                 save_annotation_store(store, output_json)
#                 print(f"[manual-label] saved {item.vid} label_npz={output_npz} feature_npz={feature_path}")
#                 print(f"[manual-label] labels {item.vid}: {summarize_label_entry(store['videos'][item.vid])}")
#                 print(f"[manual-label] features {item.vid}: {summarize_feature_npz(feature_path)}")
#
#             processed += 1
#             if action == "quit":
#                 break
#     finally:
#         cv2.destroyAllWindows()
#
#     print(
#         f"[manual-label] done processed={processed} "
#         f"annotated_total={len(store.get('videos', {}))} "
#         f"json={output_json} npz={output_npz}"
#     )
#
#
# if __name__ == "__main__":
#     main()



"""
无关键点版本
"""

# -*- coding: utf-8 -*-
from __future__ import annotations

"""DAiSEE 手动时序标注工具。

用途：
1. 逐个播放 DAiSEE 视频
2. 用数字键 1-5 标记训练所需的 5 类异常标签
3. 保存为训练端可直接读取的 NPZ 标签包

交互方式：
- `1`-`5`：开始 / 结束当前类别的一个时间段
    "1": "gaze_deviation",视线偏移
    "2": "frequent_mouth_movement",频繁嘴部动作
    "3": "unauthorized_person_presence",异常他人出现
    "4": "leave_seat",离座
    "5": "face_not_visible",人脸不可见
- `0`：把当前视频直接保存为“全程正常”，并自动进入下一个视频
- `Enter` / `n`：保存当前视频标注，并自动进入下一个视频
- `Space`：播放 / 暂停
- `a` / `d`：后退 / 前进 2 秒
- `,` / `.`：后退 / 前进 1 帧
- `r`：回到开头
- `c`：清空当前视频全部标注
- `u`：撤销最近一次已闭合的时间段
- `q` / `Esc`：保存进度并退出

输出：
- `outputs/labels_npz/manual_daisee_segments_v2.json`
- `outputs/labels_npz/manual_labels_daisee_v2.npz`
- `outputs/features_daisee_v2/<video_id>.npz`
"""

import argparse
import json
import sys
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

TRAIN_TEST_DIR = Path(__file__).resolve().parents[1] / "train_test_v1"
if str(TRAIN_TEST_DIR) not in sys.path:
    sys.path.append(str(TRAIN_TEST_DIR))

from build_daisee_corpus_v2 import choose_video_file, load_daisee_labels
from config import TARGET_FPS
from daisee_settings import DAISEE_ALL_LABELS_CSV, DAISEE_DATASET_ROOT
from feature_extract import _resample_indices, extract_video_to_npz
from label_schema import DEFAULT_LABELS, LABEL_TO_INDEX
from tool_infer_video_visualize import analyze_frame_for_overlay


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS_JSON = PROJECT_ROOT / "outputs" / "metadata" / "corpus_daisee_v2.json"
DEFAULT_FEATURE_DIR = PROJECT_ROOT / "outputs" / "features_daisee_v2"
DEFAULT_OUTPUT_JSON = PROJECT_ROOT / "outputs" / "labels_npz" / "manual_daisee_segments_v2.json"
DEFAULT_OUTPUT_NPZ = PROJECT_ROOT / "outputs" / "labels_npz" / "manual_labels_daisee_v2.npz"
DEFAULT_DATASET_ROOT = Path(DAISEE_DATASET_ROOT)
DEFAULT_LABELS_CSV = Path(DAISEE_ALL_LABELS_CSV)
DATASET_ROOT = DEFAULT_DATASET_ROOT
WINDOW_NAME = "DAiSEE Manual Labeler"
PANEL_BG = (24, 24, 24)
TIMELINE_BG = (18, 18, 18)
HELP_LINES = [
    "1-5: start/stop label segment",
    "0: save as normal and next",
    "Enter/n: save and next",
    "Space: play/pause",
    "a/d: -/+2 sec, ,/. : -/+1 frame",
    "r: restart, c: clear, u: undo, q: quit",
]

LABEL_NAME_CN = {
    "gaze_deviation": "视线偏移",
    "frequent_mouth_movement": "频繁嘴部动作",
    "unauthorized_person_presence": "异常他人出现",
    "leave_seat": "离座",
    "face_not_visible": "人脸不可见",
}

LABEL_COLORS = {
    "gaze_deviation": (52, 152, 219),
    "frequent_mouth_movement": (46, 204, 113),
    "unauthorized_person_presence": (155, 89, 182),
    "leave_seat": (231, 76, 60),
    "face_not_visible": (241, 196, 15),
}

KEY_LABEL_MAP = {
    "1": "gaze_deviation",
    "2": "frequent_mouth_movement",
    "3": "unauthorized_person_presence",
    "4": "leave_seat",
    "5": "face_not_visible",
}

_FONT_CACHE: dict[int, object | None] = {}


@dataclass
class VideoItem:
    """单个待标注视频的基本信息。"""

    vid: str
    video_path: Path
    split: str
    subject_id: str
    official_labels: dict
    clip_file_name: str
    relative_path: str


@dataclass
class VideoAnnotation:
    """当前视频在界面中的临时标注状态。"""

    segments: dict[str, list[list[int]]]
    active_starts: dict[str, int | None]
    undo_stack: list[tuple[str, int, int]]


def now_iso() -> str:
    """返回当前本地时间字符串。"""
    return datetime.now().isoformat(timespec="seconds")


def _try_load_font(size: int):
    """优先使用 Windows 常见中文字体；失败时回退到 OpenCV 英文文字。"""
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


def draw_text(frame: np.ndarray, text: str, origin: tuple[int, int], color=(255, 255, 255), font_size: int = 20):
    """在画面上写字，支持中文字体回退。"""
    font = _try_load_font(size=font_size)
    if font is None:
        safe_text = text.encode("ascii", errors="ignore").decode("ascii")
        safe_text = safe_text if safe_text.strip() else "N/A"
        cv2.putText(frame, safe_text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        return frame

    from PIL import Image, ImageDraw

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    draw.text(origin, text, font=font, fill=(int(color[2]), int(color[1]), int(color[0])))
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def put_line(canvas: np.ndarray, text: str, x: int, y: int, color=(255, 255, 255), font_size: int = 20):
    """简化的多行文字绘制包装。"""
    draw_text(canvas, text, (x, y), color=color, font_size=font_size)


def resize_for_display(frame: np.ndarray, max_width: int = 960, max_height: int = 720) -> np.ndarray:
    """把预览帧缩放到更合适的窗口尺寸。"""
    h, w = frame.shape[:2]
    scale = min(max_width / max(1, w), max_height / max(1, h), 1.0)
    if scale >= 0.999:
        return frame
    return cv2.resize(frame, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)


def unique_paths(paths: list[Path]) -> list[Path]:
    """按顺序去重候选路径。"""
    seen = set()
    output: list[Path] = []
    for path in paths:
        normalized = str(path).lower()
        if normalized in seen:
            continue
        seen.add(normalized)
        output.append(path)
    return output


def resolve_video_path(entry: dict) -> Path | None:
    """兼容旧绝对路径和当前副本路径，尽量定位到真实视频文件。"""
    metadata = entry.get("metadata", {})
    raw_video_path = str(entry.get("video_path", "")).strip()
    raw_relative_path = str(metadata.get("relative_path", "")).strip()
    candidates: list[Path] = []

    if raw_video_path:
        candidates.append(Path(raw_video_path))

    if raw_relative_path:
        candidates.append(DATASET_ROOT / Path(raw_relative_path))

    normalized_video = raw_video_path.replace("/", "\\")
    if "DataSet\\" in normalized_video:
        dataset_tail = normalized_video.split("DataSet\\", 1)[1]
        candidates.append(DATASET_ROOT / Path(dataset_tail))

    if "DAiSEE\\" in normalized_video:
        daisee_tail = normalized_video.split("DAiSEE\\", 1)[1]
        candidates.append(PROJECT_ROOT / "DAiSEE" / Path(daisee_tail))

    for path in unique_paths(candidates):
        if path.exists():
            return path
    return None


def load_video_items(corpus_json: Path, splits: set[str]) -> list[VideoItem]:
    """从语料索引 JSON 里读取待标注视频列表。"""
    if not corpus_json.exists():
        raise FileNotFoundError(f"missing corpus json: {corpus_json}")

    with corpus_json.open("r", encoding="utf-8") as f:
        corpus = json.load(f)

    items: list[VideoItem] = []
    missing = 0
    for vid, entry in sorted(corpus.get("labels", {}).items()):
        metadata = entry.get("metadata", {})
        split = str(metadata.get("split", "")).strip().lower()
        if splits and split not in splits:
            continue
        video_path = resolve_video_path(entry)
        if video_path is None:
            missing += 1
            continue
        items.append(
            VideoItem(
                vid=vid,
                video_path=video_path,
                split=split,
                subject_id=str(metadata.get("subject_id", "")),
                official_labels=metadata.get("daisee_labels", {}),
                clip_file_name=str(metadata.get("clip_file_name", "")),
                relative_path=str(metadata.get("relative_path", "")),
            )
        )
    print(f"[manual-label] loaded videos={len(items)} missing_paths={missing}")
    return items


def load_video_items_from_dataset(dataset_root: Path, labels_csv: Path, splits: set[str]) -> list[VideoItem]:
    """在没有 corpus json 时，直接从 DAiSEE 原始目录扫描视频。"""
    split_name_map = {
        "Train": "train",
        "Validation": "val",
        "Test": "test",
    }
    official_labels = load_daisee_labels(labels_csv) if labels_csv.exists() else {}
    items: list[VideoItem] = []

    for split_dir_name, split_name in split_name_map.items():
        if splits and split_name not in splits:
            continue
        split_dir = dataset_root / split_dir_name
        if not split_dir.exists():
            continue

        for subject_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
            for clip_dir in sorted(path for path in subject_dir.iterdir() if path.is_dir()):
                video_path = choose_video_file(clip_dir)
                if video_path is None:
                    continue
                clip_stem = video_path.stem
                items.append(
                    VideoItem(
                        vid=clip_stem,
                        video_path=video_path,
                        split=split_name,
                        subject_id=subject_dir.name,
                        official_labels=official_labels.get(video_path.name, official_labels.get(clip_stem, {})),
                        clip_file_name=video_path.name,
                        relative_path=str(video_path.relative_to(dataset_root)),
                    )
                )

    print(f"[manual-label] scanned dataset videos={len(items)} from {dataset_root}")
    return items


def load_annotation_store(output_json: Path) -> dict:
    """读取已有标注进度，没有就初始化一个空结构。"""
    if output_json.exists():
        with output_json.open("r", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        payload = {"meta": {}, "videos": {}}

    payload.setdefault("meta", {})
    payload.setdefault("videos", {})
    payload["meta"]["project_root"] = str(PROJECT_ROOT)
    payload["meta"]["labels_key"] = list(DEFAULT_LABELS)
    payload["meta"]["target_fps"] = int(TARGET_FPS)
    payload["meta"]["updated_at"] = now_iso()
    return payload


def save_annotation_store(store: dict, output_json: Path):
    """把人工标注进度写回 JSON。"""
    output_json.parent.mkdir(parents=True, exist_ok=True)
    store["meta"]["updated_at"] = now_iso()
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(store, f, indent=2, ensure_ascii=False)


def normalize_segment(start: int, end: int, total_frames: int) -> list[int]:
    """把区间标准化为闭开区间 [start, end)。"""
    start = int(np.clip(start, 0, max(0, total_frames - 1)))
    end = int(np.clip(end, 0, total_frames))
    if end <= start:
        end = min(total_frames, start + 1)
    return [start, end]


def merge_segments(segments: list[list[int]], total_frames: int) -> list[list[int]]:
    """合并重叠或相邻的时间段。"""
    if not segments:
        return []
    normalized = sorted(normalize_segment(seg[0], seg[1], total_frames) for seg in segments)
    merged: list[list[int]] = [normalized[0]]
    for start, end in normalized[1:]:
        prev = merged[-1]
        if start <= prev[1]:
            prev[1] = max(prev[1], end)
        else:
            merged.append([start, end])
    return merged


def annotation_from_store(entry: dict | None, total_frames: int) -> VideoAnnotation:
    """把 JSON 里的结构转成界面内部状态。"""
    segments: dict[str, list[list[int]]] = {label: [] for label in DEFAULT_LABELS}
    if entry:
        for label in DEFAULT_LABELS:
            raw_segments = entry.get("segments", {}).get(label, [])
            segments[label] = merge_segments([[int(seg[0]), int(seg[1])] for seg in raw_segments], total_frames)
    return VideoAnnotation(
        segments=segments,
        active_starts={label: None for label in DEFAULT_LABELS},
        undo_stack=[],
    )


def close_open_segments(annotation: VideoAnnotation, current_frame: int, total_frames: int):
    """在保存前，把仍然打开的区间都自动闭合到当前帧。"""
    for label in DEFAULT_LABELS:
        start = annotation.active_starts.get(label)
        if start is None:
            continue
        segment = normalize_segment(start, current_frame + 1, total_frames)
        annotation.segments[label].append(segment)
        annotation.segments[label] = merge_segments(annotation.segments[label], total_frames)
        annotation.undo_stack.append((label, segment[0], segment[1]))
        annotation.active_starts[label] = None


def build_store_entry(item: VideoItem, annotation: VideoAnnotation, total_frames: int, fps: int) -> dict:
    """把当前视频的标注状态序列化成 JSON 可保存结构。"""
    clean_segments: dict[str, list[list[int]]] = {}
    for label in DEFAULT_LABELS:
        clean_segments[label] = merge_segments(annotation.segments[label], total_frames)

    return {
        "video_path": str(item.video_path),
        "split": item.split,
        "subject_id": item.subject_id,
        "clip_file_name": item.clip_file_name,
        "relative_path": item.relative_path,
        "official_daisee_labels": item.official_labels,
        "fps": int(fps),
        "total_frames": int(total_frames),
        "annotated_at": now_iso(),
        "segments": clean_segments,
    }


def mask_from_segments(total_frames: int, segments: list[list[int]]) -> np.ndarray:
    """把时间段列表转成逐帧二值序列。"""
    mask = np.zeros(total_frames, dtype=np.float32)
    for start, end in segments:
        start, end = normalize_segment(start, end, total_frames)
        mask[start:end] = 1.0
    return mask


def export_store_to_npz(store: dict, output_npz: Path):
    """把 JSON 标注导出成训练可直接读取的 NPZ 标签包。"""
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {"labels_key": np.asarray(DEFAULT_LABELS)}

    for vid, entry in sorted(store.get("videos", {}).items()):
        total_frames = int(entry.get("total_frames", 0))
        fps = int(entry.get("fps", TARGET_FPS))
        if total_frames <= 0:
            continue

        labels = np.zeros((total_frames, len(DEFAULT_LABELS)), dtype=np.float32)
        weak_labels = np.zeros_like(labels, dtype=np.float32)
        scores = np.zeros_like(labels, dtype=np.float32)
        class_mask = np.ones_like(labels, dtype=np.float32)
        frame_mask = np.ones(total_frames, dtype=np.float32)

        for label in DEFAULT_LABELS:
            idx = LABEL_TO_INDEX[label]
            mask = mask_from_segments(total_frames, entry.get("segments", {}).get(label, []))
            labels[:, idx] = mask
            weak_labels[:, idx] = mask
            scores[:, idx] = mask

        payload[f"{vid}__labels"] = labels
        payload[f"{vid}__mask"] = frame_mask
        payload[f"{vid}__class_mask"] = class_mask
        payload[f"{vid}__weak_labels"] = weak_labels
        payload[f"{vid}__scores"] = scores
        payload[f"{vid}__fps"] = np.asarray([fps], dtype=np.int32)

    np.savez_compressed(output_npz, **payload)


def feature_frame_count(feature_dir: Path, vid: str) -> int | None:
    """如果特征文件已经存在，就优先用它的帧数对齐标签长度。"""
    feature_path = feature_dir / f"{vid}.npz"
    if not feature_path.exists():
        return None
    data = np.load(str(feature_path), allow_pickle=True)
    if "norm_feats" in data:
        return int(np.asarray(data["norm_feats"]).shape[0])
    if "feats" in data:
        return int(np.asarray(data["feats"]).shape[0])
    return None


def load_sampled_frames(video_path: Path, feature_len: int | None = None) -> tuple[list[np.ndarray], int]:
    """按训练时一致的 30 FPS 抽样，加载当前视频的预览帧。"""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")

    fps_src = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if n_src <= 0:
        cap.release()
        raise RuntimeError(f"empty video: {video_path}")

    idx_map = _resample_indices(n_src=n_src, fps_src=fps_src, fps_tgt=TARGET_FPS)
    last_idx = -1
    last_frame = None
    frames: list[np.ndarray] = []
    for idx in idx_map.tolist():
        idx = int(idx)
        if idx != last_idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                frame = last_frame.copy() if last_frame is not None else np.zeros((360, 640, 3), dtype=np.uint8)
            last_frame = frame
            last_idx = idx
        frames.append(last_frame.copy())
    cap.release()

    if feature_len is not None and feature_len > 0:
        if len(frames) > feature_len:
            frames = frames[:feature_len]
        elif len(frames) < feature_len and frames:
            frames.extend(frames[-1].copy() for _ in range(feature_len - len(frames)))

    return frames, int(TARGET_FPS)


def ensure_feature_npz(item: VideoItem, feature_dir: Path, overwrite: bool = False) -> Path:
    """确保当前视频对应的特征 npz 已经生成。"""
    feature_dir.mkdir(parents=True, exist_ok=True)
    feature_path = feature_dir / f"{item.vid}.npz"
    if feature_path.exists() and not overwrite:
        return feature_path
    return extract_video_to_npz(item.video_path, item.vid, out_dir=feature_dir)


def total_labeled_frames(annotation: VideoAnnotation, label: str) -> int:
    """统计某一类当前累计已标注帧数。"""
    return int(sum(end - start for start, end in annotation.segments[label]))


def summarize_label_entry(entry: dict) -> str:
    """把当前视频标签摘要压成一行控制台文字。"""
    fps = max(1, int(entry.get("fps", TARGET_FPS)))
    summaries = []
    for label in DEFAULT_LABELS:
        segments = entry.get("segments", {}).get(label, [])
        if not segments:
            continue
        total_frames = sum(int(end) - int(start) for start, end in segments)
        total_sec = total_frames / float(fps)
        summaries.append(f"{label}={len(segments)}seg/{total_sec:.2f}s")
    return "normal(no positive segments)" if not summaries else ", ".join(summaries)


def summarize_feature_npz(feature_path: Path) -> str:
    """读取特征 npz 并生成便于核对的摘要。"""
    data = np.load(str(feature_path), allow_pickle=True)
    raw_feats = np.asarray(data["raw_feats"], dtype=np.float32)
    frames, dims = raw_feats.shape
    multi_face_frames = int((raw_feats[:, 15] > 0.5).sum()) if dims > 15 else 0
    extra_people_frames = int((raw_feats[:, 18] > 0.5).sum()) if dims > 18 else 0
    other_area_max = float(raw_feats[:, 20].max()) if dims > 20 else 0.0
    other_area_mean = float(raw_feats[:, 20].mean()) if dims > 20 else 0.0
    return (
        f"frames={frames} dims={dims} "
        f"multi_face_frames={multi_face_frames} "
        f"other_people_frames={extra_people_frames} "
        f"other_area_max={other_area_max:.4f} "
        f"other_area_mean={other_area_mean:.4f}"
    )


def remove_last_segment(annotation: VideoAnnotation, total_frames: int) -> bool:
    """撤销最近一次闭合成功的时间段。"""
    if not annotation.undo_stack:
        return False
    label, start, end = annotation.undo_stack.pop()
    kept: list[list[int]] = []
    removed = False
    for seg in annotation.segments[label]:
        if not removed and int(seg[0]) == int(start) and int(seg[1]) == int(end):
            removed = True
            continue
        kept.append(seg)
    annotation.segments[label] = merge_segments(kept, total_frames)
    return removed


def official_labels_to_text(labels: dict) -> str:
    """把官方 DAiSEE 四维标签压成一行文字。"""
    if not labels:
        return "DAiSEE: N/A"
    return (
        f"DAiSEE boredom={labels.get('boredom', 'N/A')} "
        f"engagement={labels.get('engagement', 'N/A')} "
        f"confusion={labels.get('confusion', 'N/A')} "
        f"frustration={labels.get('frustration', 'N/A')}"
    )


def timeline_x(total_width: int, current_frame: int, total_frames: int) -> int:
    """把帧下标映射到时间轴像素位置。"""
    if total_frames <= 1:
        return 0
    return int(round(np.clip(current_frame / float(total_frames - 1), 0.0, 1.0) * total_width))


def render_annotation_canvas(
    raw_frame: np.ndarray,
    item: VideoItem,
    annotation: VideoAnnotation,
    current_frame: int,
    total_frames: int,
    progress_text: str,
    playing: bool,
) -> np.ndarray:
    """渲染标注界面。"""
    preview = resize_for_display(raw_frame)
    ph, pw = preview.shape[:2]
    panel_w = 520
    timeline_h = 190
    canvas = np.full((ph + timeline_h, pw + panel_w, 3), PANEL_BG, dtype=np.uint8)
    canvas[:ph, :pw] = preview
    canvas[ph:, :] = TIMELINE_BG

    header_color = (120, 220, 255)
    put_line(canvas, f"Video {item.vid}", pw + 20, 18, header_color, 24)
    put_line(canvas, progress_text, pw + 20, 50, (255, 255, 255), 20)
    put_line(canvas, f"split={item.split} subject={item.subject_id}", pw + 20, 82, (200, 200, 200), 18)
    put_line(canvas, official_labels_to_text(item.official_labels), pw + 20, 110, (200, 200, 200), 18)

    t_sec = current_frame / float(max(1, TARGET_FPS))
    status = "PLAYING" if playing else "PAUSED"
    status_color = (80, 220, 120) if playing else (80, 180, 255)
    put_line(canvas, f"{status}  frame={current_frame + 1}/{total_frames}  time={t_sec:.2f}s", pw + 20, 146, status_color, 22)

    info_y = 188
    for digit, label in KEY_LABEL_MAP.items():
        cn_name = LABEL_NAME_CN[label]
        active = annotation.active_starts[label]
        labeled_frames = total_labeled_frames(annotation, label)
        label_color = LABEL_COLORS[label]
        state_text = f"recording from {active / float(TARGET_FPS):.2f}s" if active is not None else "idle"
        put_line(
            canvas,
            f"[{digit}] {label} | {cn_name}",
            pw + 20,
            info_y,
            label_color,
            21,
        )
        put_line(
            canvas,
            f"segments={len(annotation.segments[label])} labeled={labeled_frames}f state={state_text}",
            pw + 44,
            info_y + 26,
            (220, 220, 220),
            18,
        )
        info_y += 58

    help_y = min(ph - 150, info_y + 8)
    for line in HELP_LINES:
        put_line(canvas, line, pw + 20, help_y, (190, 190, 190), 17)
        help_y += 24

    timeline_left = 180
    timeline_right = canvas.shape[1] - 40
    bar_w = max(200, timeline_right - timeline_left)
    base_y = ph + 28
    playhead_x = timeline_left + timeline_x(bar_w, current_frame, total_frames)

    put_line(canvas, "Timeline", 20, ph + 16, (255, 255, 255), 22)
    cv2.line(canvas, (playhead_x, ph + 18), (playhead_x, canvas.shape[0] - 24), (255, 255, 255), 1, cv2.LINE_AA)

    for idx, label in enumerate(DEFAULT_LABELS):
        row_y = base_y + idx * 30
        label_color = LABEL_COLORS[label]
        put_line(canvas, f"{idx + 1}. {label}", 20, row_y - 10, label_color, 18)
        cv2.rectangle(canvas, (timeline_left, row_y - 4), (timeline_left + bar_w, row_y + 12), (70, 70, 70), 1)

        for start, end in annotation.segments[label]:
            x1 = timeline_left + timeline_x(bar_w, start, total_frames)
            x2 = timeline_left + timeline_x(bar_w, max(start, end - 1), total_frames)
            cv2.rectangle(canvas, (x1, row_y - 3), (max(x1 + 1, x2), row_y + 11), label_color, -1)

        active_start = annotation.active_starts[label]
        if active_start is not None:
            x1 = timeline_left + timeline_x(bar_w, active_start, total_frames)
            x2 = timeline_left + timeline_x(bar_w, current_frame, total_frames)
            cv2.rectangle(canvas, (min(x1, x2), row_y - 3), (max(x1 + 1, x2), row_y + 11), label_color, 2)

    cv2.rectangle(canvas, (0, 0), (canvas.shape[1] - 1, canvas.shape[0] - 1), (45, 45, 45), 1)
    return canvas


def key_to_char(key_code: int) -> str | None:
    """把 waitKeyEx 返回值转换为常见单字符。"""
    if 0 <= key_code <= 255:
        ch = chr(key_code)
        if ch.isprintable():
            return ch.lower()
    return None


def annotate_video(
    item: VideoItem,
    existing_entry: dict | None,
    feature_dir: Path,
    progress_text: str,
) -> tuple[str, dict | None]:
    """打开单个视频进行交互标注。"""
    feature_len = feature_frame_count(feature_dir, item.vid)
    frames, fps = load_sampled_frames(item.video_path, feature_len=feature_len)
    if not frames:
        raise RuntimeError(f"video has no sampled frames: {item.video_path}")

    annotation = annotation_from_store(existing_entry, total_frames=len(frames))
    current_frame = 0
    playing = True
    overlay_runtime_cache: dict = {}
    overlay_info_cache: dict[int, dict] = {}
    overlay_error: str | None = None

    while True:
        display_frame = frames[current_frame].copy()
        if overlay_error is None:
            try:
                overlay_info = overlay_info_cache.get(current_frame)
                if overlay_info is None:
                    overlay_info = analyze_frame_for_overlay(display_frame, overlay_runtime_cache)
                    overlay_info_cache[current_frame] = overlay_info

                # 已注释：不再绘制骨架 / 人脸 / 关键点
                # display_frame = draw_pose_and_face(display_frame, overlay_info, overlay_runtime_cache)

                cv2.rectangle(display_frame, (10, 10), (860, 154), (20, 20, 20), -1)
                display_frame = draw_text(display_frame, "Overlay: face/pose/head", (18, 18), (255, 255, 255), 20)
                display_frame = draw_text(
                    display_frame,
                    (
                        f"Yaw {overlay_info.get('yaw', 0.0):.1f}  "
                        f"Pitch {overlay_info.get('pitch', 0.0):.1f}  "
                        f"Roll {overlay_info.get('roll', 0.0):.1f}"
                    ),
                    (18, 44),
                    (180, 220, 255),
                    18,
                )
                face_state = str(overlay_info.get("face_state", "unknown")).upper()
                face_count = int(overlay_info.get("n_faces", 0))
                face_color = (80, 220, 120) if face_count == 1 else ((0, 180, 255) if face_count > 1 else (80, 80, 255))
                display_frame = draw_text(
                    display_frame,
                    f"Faces {face_count}  State {face_state}  FacePts {len(overlay_info.get('face_points', {}))}",
                    (18, 70),
                    face_color,
                    18,
                )
                other_boxes = len(overlay_info.get("other_person_boxes", []))
                other_ratio = float(overlay_info.get("other_area_ratio", 0.0))
                external_ratio = float(overlay_info.get("external_area_ratio", 0.0))
                internal_boxes = len(overlay_info.get("internal_person_boxes", []))
                internal_ratio = float(overlay_info.get("internal_area_ratio", 0.0))
                other_presence = bool(overlay_info.get("other_presence", False))
                other_color = (255, 0, 255) if other_presence else (180, 180, 180)
                display_frame = draw_text(
                    display_frame,
                    f"OutsideBoxes {other_boxes}  OutsideRatio {external_ratio:.3f}  OTHER {'YES' if other_presence else 'NO'}",
                    (18, 96),
                    other_color,
                    18,
                )
                internal_color = (0, 90, 255) if internal_boxes > 0 or internal_ratio > 0.0 else (180, 180, 180)
                display_frame = draw_text(
                    display_frame,
                    f"InsideBoxes {internal_boxes}  InsideRatio {internal_ratio:.3f}  CombinedOther {other_ratio:.3f}",
                    (18, 122),
                    internal_color,
                    18,
                )
            except Exception as exc:
                overlay_error = str(exc)
                print(f"[manual-label][warn] overlay disabled for {item.vid}: {overlay_error}")

        if overlay_error:
            cv2.rectangle(display_frame, (10, 10), (450, 48), (20, 20, 20), -1)
            display_frame = draw_text(display_frame, "Overlay unavailable", (18, 18), (0, 180, 255), 20)

        canvas = render_annotation_canvas(
            raw_frame=display_frame,
            item=item,
            annotation=annotation,
            current_frame=current_frame,
            total_frames=len(frames),
            progress_text=progress_text,
            playing=playing,
        )
        cv2.imshow(WINDOW_NAME, canvas)

        window_state = cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE)
        if window_state < 1:
            close_open_segments(annotation, current_frame=current_frame, total_frames=len(frames))
            return "quit", build_store_entry(item, annotation, total_frames=len(frames), fps=fps)

        delay = max(1, int(round(1000.0 / float(fps)))) if playing else 30
        key_code = cv2.waitKeyEx(delay)
        key_char = key_to_char(key_code) if key_code != -1 else None

        if key_code in (13, 10) or key_char == "n":
            close_open_segments(annotation, current_frame=current_frame, total_frames=len(frames))
            return "save", build_store_entry(item, annotation, total_frames=len(frames), fps=fps)

        if key_char == "0":
            annotation = annotation_from_store(None, total_frames=len(frames))
            return "save", build_store_entry(item, annotation, total_frames=len(frames), fps=fps)

        if key_code in (27,) or key_char == "q":
            close_open_segments(annotation, current_frame=current_frame, total_frames=len(frames))
            return "quit", build_store_entry(item, annotation, total_frames=len(frames), fps=fps)

        if key_char == " ":
            playing = not playing
            continue

        if key_char in KEY_LABEL_MAP:
            label = KEY_LABEL_MAP[key_char]
            start = annotation.active_starts.get(label)
            if start is None:
                annotation.active_starts[label] = current_frame
            else:
                segment = normalize_segment(start, current_frame + 1, len(frames))
                annotation.segments[label].append(segment)
                annotation.segments[label] = merge_segments(annotation.segments[label], len(frames))
                annotation.undo_stack.append((label, segment[0], segment[1]))
                annotation.active_starts[label] = None
            continue

        if key_char == "c":
            annotation = annotation_from_store(None, total_frames=len(frames))
            playing = False
            continue

        if key_char == "u":
            remove_last_segment(annotation, total_frames=len(frames))
            playing = False
            continue

        if key_char == "r":
            current_frame = 0
            playing = False
            continue

        if key_char == "a":
            current_frame = max(0, current_frame - int(round(2 * fps)))
            playing = False
            continue

        if key_char == "d":
            current_frame = min(len(frames) - 1, current_frame + int(round(2 * fps)))
            playing = False
            continue

        if key_char == ",":
            current_frame = max(0, current_frame - 1)
            playing = False
            continue

        if key_char == ".":
            current_frame = min(len(frames) - 1, current_frame + 1)
            playing = False
            continue

        if key_code == -1 and playing:
            if current_frame < len(frames) - 1:
                current_frame += 1
            else:
                playing = False


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="DAiSEE 手动时序标注工具")
    parser.add_argument("--corpus-json", default=str(DEFAULT_CORPUS_JSON), help="语料索引 JSON 路径")
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT), help="DAiSEE 原始 DataSet 根目录")
    parser.add_argument("--labels-csv", default=str(DEFAULT_LABELS_CSV), help="DAiSEE 官方 AllLabels.csv 路径")
    parser.add_argument("--feature-dir", default=str(DEFAULT_FEATURE_DIR), help="特征 npz 目录，用于帧数对齐")
    parser.add_argument("--output-json", default=str(DEFAULT_OUTPUT_JSON), help="手动标注 JSON 输出路径")
    parser.add_argument("--output-npz", default=str(DEFAULT_OUTPUT_NPZ), help="训练标签 NPZ 输出路径")
    parser.add_argument("--splits", default="train,val,test", help="需要标注的数据划分，用逗号分隔")
    parser.add_argument("--start-from", default="", help="从指定 video id 开始")
    parser.add_argument("--limit", type=int, default=0, help="最多处理多少个视频，0 表示不限制")
    parser.add_argument("--relabel", action="store_true", help="即使已标注过，也重新进入这些视频")
    parser.add_argument("--overwrite-feature", action="store_true", help="保存视频后强制重提当前视频特征")
    parser.add_argument("--export-only", action="store_true", help="只把现有 JSON 进度导出为 NPZ，不打开标注窗口")
    return parser.parse_args()


def filter_items(items: list[VideoItem], start_from: str, limit: int) -> list[VideoItem]:
    """根据开始视频和数量上限裁剪待处理列表。"""
    if start_from:
        matching_indices = [idx for idx, item in enumerate(items) if item.vid == start_from]
        if not matching_indices:
            raise ValueError(f"start video id not found: {start_from}")
        items = items[matching_indices[0] :]
    if limit > 0:
        items = items[:limit]
    return items


def main():
    """工具入口。"""
    args = parse_args()
    corpus_json = Path(args.corpus_json)
    dataset_root = Path(args.dataset_root)
    labels_csv = Path(args.labels_csv)
    feature_dir = Path(args.feature_dir)
    output_json = Path(args.output_json)
    output_npz = Path(args.output_npz)
    splits = {item.strip().lower() for item in str(args.splits).split(",") if item.strip()}

    store = load_annotation_store(output_json)
    if args.export_only:
        export_store_to_npz(store, output_npz)
        print(f"[manual-label] exported npz: {output_npz}")
        return

    if corpus_json.exists():
        items = load_video_items(corpus_json=corpus_json, splits=splits)
    else:
        print(f"[manual-label] corpus not found, fallback to dataset scan: {dataset_root}")
        items = load_video_items_from_dataset(dataset_root=dataset_root, labels_csv=labels_csv, splits=splits)
    items = filter_items(items=items, start_from=args.start_from, limit=args.limit)

    if not items:
        raise RuntimeError("no videos matched the current filters")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    total = len(items)
    processed = 0
    try:
        for idx, item in enumerate(items, start=1):
            existing_entry = store.get("videos", {}).get(item.vid)
            if existing_entry is not None and not args.relabel:
                processed += 1
                continue

            progress_text = f"progress {idx}/{total} | labeled={len(store.get('videos', {}))}"
            print(f"[manual-label] open {item.vid} ({idx}/{total})")
            action, entry = annotate_video(
                item=item,
                existing_entry=existing_entry,
                feature_dir=feature_dir,
                progress_text=progress_text,
            )

            if entry is not None:
                store.setdefault("videos", {})[item.vid] = deepcopy(entry)
                save_annotation_store(store, output_json)
                export_store_to_npz(store, output_npz)
                feature_path = ensure_feature_npz(item=item, feature_dir=feature_dir, overwrite=args.overwrite_feature)
                feature_frames = feature_frame_count(feature_dir, item.vid)
                if feature_frames is not None and feature_frames != int(entry["total_frames"]):
                    raise RuntimeError(
                        f"feature/label length mismatch for {item.vid}: "
                        f"feature_frames={feature_frames} label_frames={entry['total_frames']}"
                    )
                store["videos"][item.vid]["feature_npz_path"] = str(feature_path)
                save_annotation_store(store, output_json)
                print(f"[manual-label] saved {item.vid} label_npz={output_npz} feature_npz={feature_path}")
                print(f"[manual-label] labels {item.vid}: {summarize_label_entry(store['videos'][item.vid])}")
                print(f"[manual-label] features {item.vid}: {summarize_feature_npz(feature_path)}")

            processed += 1
            if action == "quit":
                break
    finally:
        cv2.destroyAllWindows()

    print(
        f"[manual-label] done processed={processed} "
        f"annotated_total={len(store.get('videos', {}))} "
        f"json={output_json} npz={output_npz}"
    )


if __name__ == "__main__":
    main()
