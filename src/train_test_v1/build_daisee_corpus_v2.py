# -*- coding: utf-8 -*-
from __future__ import annotations

"""根据 DAiSEE 原始目录和官方列表文件构建 corpus_daisee_v2.json。"""

import csv
import json
from pathlib import Path

from daisee_settings import (
    DAISEE_ALL_LABELS_CSV,
    DAISEE_CORPUS_JSON_PATH,
    DAISEE_DATASET_ROOT,
    DAISEE_TEST_LIST_TXT,
    DAISEE_TRAIN_LIST_TXT,
    DAISEE_VAL_LIST_TXT,
    DAISEE_VIDEO_EXTS,
)


def load_split_list(path: Path) -> set[str]:
    """读取官方 split 列表，返回 clip 文件名集合。"""
    if not path.exists():
        return set()
    with path.open("r", encoding="utf-8") as f:
        out = set()
        for line in f:
            value = line.strip()
            if not value:
                continue
            out.add(value)
            out.add(Path(value).stem)
        return out


def load_daisee_labels(csv_path: Path) -> dict[str, dict]:
    """读取官方 AllLabels.csv，并按 clip 文件名建立索引。"""
    if not csv_path.exists():
        return {}

    out: dict[str, dict] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            clean_row = {(key or "").strip(): (value or "").strip() for key, value in row.items()}
            clip_name = clean_row.get("ClipID", "")
            if not clip_name:
                continue
            label_item = {
                "boredom": int(clean_row.get("Boredom", "0") or 0),
                "engagement": int(clean_row.get("Engagement", "0") or 0),
                "confusion": int(clean_row.get("Confusion", "0") or 0),
                "frustration": int(clean_row.get("Frustration", "0") or 0),
            }
            out[clip_name] = label_item
            out[Path(clip_name).stem] = label_item
    return out


def choose_video_file(clip_dir: Path) -> Path | None:
    """在单个 clip 目录里选择一个原始视频文件，优先选 .mp4。"""
    candidates = [path for path in clip_dir.iterdir() if path.is_file() and path.suffix.lower() in DAISEE_VIDEO_EXTS]
    if not candidates:
        return None
    candidates.sort(key=lambda path: (0 if path.suffix.lower() == ".mp4" else 1, path.name.lower()))
    return candidates[0]


def build_daisee_corpus() -> dict:
    """扫描 DAiSEE 原始目录，生成统一语料索引。"""
    split_name_map = {
        "Train": "train",
        "Validation": "val",
        "Test": "test",
    }
    split_lists = {
        "train": load_split_list(DAISEE_TRAIN_LIST_TXT),
        "val": load_split_list(DAISEE_VAL_LIST_TXT),
        "test": load_split_list(DAISEE_TEST_LIST_TXT),
    }
    official_labels = load_daisee_labels(DAISEE_ALL_LABELS_CSV)

    payload = {
        "meta": {
            "dataset": "DAiSEE",
            "source_root": str(DAISEE_DATASET_ROOT),
            "labels_csv": str(DAISEE_ALL_LABELS_CSV),
        },
        "labels": {},
    }
    stats = {"train": 0, "val": 0, "test": 0, "missing_video": 0}

    for split_dir_name, split_name in split_name_map.items():
        split_dir = DAISEE_DATASET_ROOT / split_dir_name
        if not split_dir.exists():
            continue

        allowlist = split_lists.get(split_name, set())
        for subject_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
            subject_id = subject_dir.name
            for clip_dir in sorted(path for path in subject_dir.iterdir() if path.is_dir()):
                video_path = choose_video_file(clip_dir)
                if video_path is None:
                    stats["missing_video"] += 1
                    continue

                clip_file_name = video_path.name
                if allowlist and clip_file_name not in allowlist and video_path.stem not in allowlist:
                    continue

                clip_stem = video_path.stem
                payload["labels"][clip_stem] = {
                    "video_path": str(video_path),
                    "metadata": {
                        "dataset": "DAiSEE",
                        "split": split_name,
                        "subject_id": subject_id,
                        "clip_id": clip_stem,
                        "clip_file_name": clip_file_name,
                        "relative_path": str(video_path.relative_to(DAISEE_DATASET_ROOT)),
                        "daisee_labels": official_labels.get(clip_file_name, official_labels.get(clip_stem, {})),
                    },
                }
                stats[split_name] += 1

    payload["meta"]["stats"] = stats
    DAISEE_CORPUS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with DAISEE_CORPUS_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"[daisee-corpus] saved {DAISEE_CORPUS_JSON_PATH}")
    print(f"[daisee-corpus] stats={json.dumps(stats, ensure_ascii=False)}")
    return payload


def main():
    """PyCharm 直接运行入口。"""
    build_daisee_corpus()


if __name__ == "__main__":
    main()
