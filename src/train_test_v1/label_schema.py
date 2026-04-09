from __future__ import annotations

"""V2 标签体系定义与兼容映射。

这个文件保证训练端、评估端、线上服务端使用完全一致的 5 类标签顺序。
同时提供从旧标签体系合并到新标签体系的映射关系。
"""

import re


# 新主模型固定的标签顺序，任何地方都不允许打乱。
DEFAULT_LABELS = [
    "gaze_deviation",
    "frequent_mouth_movement",
    "unauthorized_person_presence",
    "leave_seat",
    "face_not_visible",
]

LABEL_TO_INDEX = {label: idx for idx, label in enumerate(DEFAULT_LABELS)}

DEFAULT_MIN_DUR_SEC = {
    "gaze_deviation": 0.5,
    "frequent_mouth_movement": 0.9,
    "unauthorized_person_presence": 0.4,
    "leave_seat": 2.5,
    "face_not_visible": 0.8,
}

LEGACY_LABEL_GROUPS = {
    "gaze_deviation": ["look_left", "look_right", "look_down", "look_offscreen"],
    "frequent_mouth_movement": ["talking"],
    "unauthorized_person_presence": ["other_person_present", "other_limb_present", "multi_face"],
    "leave_seat": ["leave_seat"],
    "face_not_visible": ["face_not_visible"],
}


def ensure_label_order(labels: list[str] | tuple[str, ...]) -> list[str]:
    """校验外部读取到的标签顺序是否和 V2 固定顺序一致。"""
    ordered = list(labels)
    if ordered != DEFAULT_LABELS:
        raise ValueError(f"label order mismatch: expected {DEFAULT_LABELS}, got {ordered}")
    return ordered


def infer_subject_id(video_id: str, meta: dict | None = None) -> str:
    """优先从元数据推断受试者 ID，回退到视频名规则解析。"""
    if meta:
        for key in ("subject_id", "student_id", "user_id", "owner_id"):
            value = meta.get(key)
            if value not in (None, ""):
                return str(value)

    match = re.match(r"^(.*?)(?:_\d+)?$", str(video_id))
    if match:
        return match.group(1)
    return str(video_id)
