# -*- coding: utf-8 -*-
from __future__ import annotations

"""全量提取 DAiSEE 原始视频特征。

这个脚本不会自己重新实现特征提取，而是直接调用 feature_extract.py 里的 extract_video_to_npz。
"""

import json
from pathlib import Path

from build_daisee_corpus_v2 import build_daisee_corpus
from daisee_settings import (
    DAISEE_CORPUS_JSON_PATH,
    DAISEE_EXTRACT_LIMIT,
    DAISEE_EXTRACT_OVERWRITE,
    DAISEE_EXTRACT_REPORT_PATH,
    DAISEE_FEATURE_DIR,
)
from feature_extract import extract_video_to_npz


def load_corpus_entries() -> list[tuple[str, str, str]]:
    """读取 corpus JSON，并返回 (split, vid, video_path) 列表。"""
    if not DAISEE_CORPUS_JSON_PATH.exists():
        build_daisee_corpus()

    with DAISEE_CORPUS_JSON_PATH.open("r", encoding="utf-8") as f:
        corpus = json.load(f)

    entries = []
    for vid, entry in corpus.get("labels", {}).items():
        meta = entry.get("metadata", {})
        entries.append((str(meta.get("split", "")), str(vid), str(entry.get("video_path", ""))))
    entries.sort(key=lambda item: (item[0], item[1]))
    return entries


def main():
    """全量提取入口。"""
    entries = load_corpus_entries()
    if DAISEE_EXTRACT_LIMIT > 0:
        entries = entries[:DAISEE_EXTRACT_LIMIT]

    report = {
        "total_entries": len(entries),
        "saved": 0,
        "skipped_exists": 0,
        "skipped_missing_video": 0,
        "failed": 0,
        "errors": [],
    }

    for split_name, vid, video_path_str in entries:
        video_path = Path(video_path_str)
        output_path = DAISEE_FEATURE_DIR / f"{vid}.npz"

        if output_path.exists() and not DAISEE_EXTRACT_OVERWRITE:
            report["skipped_exists"] += 1
            print(f"[daisee-extract][skip-exists] split={split_name} vid={vid}")
            continue

        if not video_path.exists():
            report["skipped_missing_video"] += 1
            report["errors"].append({"vid": vid, "reason": f"missing video: {video_path}"})
            print(f"[daisee-extract][skip-missing] split={split_name} vid={vid} path={video_path}")
            continue

        try:
            extract_video_to_npz(video_path, vid, out_dir=DAISEE_FEATURE_DIR)
            report["saved"] += 1
        except Exception as exc:
            report["failed"] += 1
            report["errors"].append({"vid": vid, "reason": str(exc)})
            print(f"[daisee-extract][error] split={split_name} vid={vid} exc={exc}")

    DAISEE_EXTRACT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with DAISEE_EXTRACT_REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"[daisee-extract] report={DAISEE_EXTRACT_REPORT_PATH}")
    print(f"[daisee-extract] summary={json.dumps({k: v for k, v in report.items() if k != 'errors'}, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
