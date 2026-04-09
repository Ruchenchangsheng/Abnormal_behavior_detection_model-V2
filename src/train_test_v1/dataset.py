from __future__ import annotations

"""V2 数据读取与窗口切分逻辑。

这里负责：
- 读取特征 npz
- 读取标签 npz
- 按受试者做 cross-subject 划分
- 生成训练所需的滑窗样本
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from config import CLEAN_CORPUS, FEATURE_DIR, LABELS_NPZ_PATH, SEED, STEP_SEC, TARGET_FPS, VAL_RATIO, WIN_SEC
from label_schema import DEFAULT_LABELS, ensure_label_order, infer_subject_id


def load_labels_pack(labels_npz_path: str | Path = LABELS_NPZ_PATH):
    """读取标签包，并强制校验标签顺序是否符合 V2 规范。"""
    pack = np.load(str(labels_npz_path), allow_pickle=True)
    labels_key = [str(k) for k in pack["labels_key"].tolist()]
    ensure_label_order(labels_key)
    return pack, labels_key


def list_video_ids(labels_npz_path: str | Path = LABELS_NPZ_PATH) -> list[str]:
    """从标签包里枚举所有视频 ID。"""
    pack, _ = load_labels_pack(labels_npz_path)
    return sorted({key.split("__")[0] for key in pack.files if key.endswith("__labels")})


def load_corpus_index(corpus_path: str | Path = CLEAN_CORPUS) -> dict[str, dict]:
    """读取语料索引 JSON，拿到视频和元数据的映射。"""
    corpus_path = Path(corpus_path)
    if not corpus_path.exists():
        return {}
    with corpus_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("labels", {})


def infer_subject_groups(video_ids: list[str], corpus_path: str | Path = CLEAN_CORPUS) -> dict[str, list[str]]:
    """把视频按受试者分组，供 cross-subject 划分使用。"""
    corpus = load_corpus_index(corpus_path)
    groups: dict[str, list[str]] = {}
    for vid in video_ids:
        entry = corpus.get(vid, {})
        subject = infer_subject_id(vid, entry.get("metadata", {}))
        groups.setdefault(subject, []).append(vid)
    return groups


def split_train_val_ids(
    labels_npz_path: str | Path = LABELS_NPZ_PATH,
    corpus_path: str | Path = CLEAN_CORPUS,
    val_ratio: float = VAL_RATIO,
    seed: int = SEED,
):
    """按受试者而不是按视频随机划分训练/验证集。"""
    video_ids = list_video_ids(labels_npz_path)
    corpus = load_corpus_index(corpus_path)

    # 如果 corpus 元数据里已经带了官方 split，就优先尊重官方划分。
    explicit_train_ids: list[str] = []
    explicit_val_ids: list[str] = []
    for vid in video_ids:
        meta = corpus.get(vid, {}).get("metadata", {})
        split_name = str(meta.get("split", "")).strip().lower()
        if split_name == "train":
            explicit_train_ids.append(vid)
        elif split_name in {"val", "validation"}:
            explicit_val_ids.append(vid)

    if explicit_train_ids and explicit_val_ids:
        return sorted(explicit_train_ids), sorted(explicit_val_ids)

    subject_groups = infer_subject_groups(video_ids, corpus_path)
    subjects = sorted(subject_groups)
    rng = np.random.RandomState(seed)
    rng.shuffle(subjects)
    n_val = max(1, int(round(len(subjects) * val_ratio)))
    val_subjects = set(subjects[:n_val])

    train_ids: list[str] = []
    val_ids: list[str] = []
    for subject, vids in subject_groups.items():
        target = val_ids if subject in val_subjects else train_ids
        target.extend(sorted(vids))
    return train_ids, val_ids


def load_feature_npz(feature_path: str | Path) -> dict:
    """读取单个特征文件，并同时返回标准化与原始特征。"""
    data = np.load(str(feature_path), allow_pickle=True)
    if "norm_feats" in data:
        norm_feats = np.asarray(data["norm_feats"], dtype=np.float32)
    elif "feats" in data:
        norm_feats = np.asarray(data["feats"], dtype=np.float32)
    else:
        raise KeyError(f"{feature_path} missing norm_feats/feats")

    if "raw_feats" in data:
        raw_feats = np.asarray(data["raw_feats"], dtype=np.float32)
    elif "mu" in data and "sigma" in data:
        raw_feats = np.asarray(norm_feats * data["sigma"] + data["mu"], dtype=np.float32)
    else:
        raw_feats = np.asarray(norm_feats, dtype=np.float32)

    fps = int(np.asarray(data["fps"]).reshape(-1)[0]) if "fps" in data else TARGET_FPS
    vid = str(np.asarray(data["vid"]).reshape(-1)[0]) if "vid" in data else Path(feature_path).stem
    return {
        "norm_feats": norm_feats,
        "raw_feats": raw_feats,
        "fps": fps,
        "vid": vid,
    }


def load_video_arrays(
    vid: str,
    labels_pack=None,
    feature_dir: str | Path = FEATURE_DIR,
    labels_npz_path: str | Path = LABELS_NPZ_PATH,
):
    """读取单个视频的全部时序数组，并对长度做安全对齐。"""
    if labels_pack is None:
        labels_pack, _ = load_labels_pack(labels_npz_path)

    feature_path = Path(feature_dir) / f"{vid}.npz"
    feat_data = load_feature_npz(feature_path)
    labels = np.asarray(labels_pack[f"{vid}__labels"], dtype=np.float32)
    frame_mask = np.asarray(labels_pack[f"{vid}__mask"], dtype=np.float32)

    class_mask_key = f"{vid}__class_mask"
    if class_mask_key in labels_pack.files:
        class_mask = np.asarray(labels_pack[class_mask_key], dtype=np.float32)
    else:
        class_mask = np.repeat(frame_mask[:, None], len(DEFAULT_LABELS), axis=1).astype(np.float32)

    weak_key = f"{vid}__weak_labels"
    if weak_key in labels_pack.files:
        weak_labels = np.asarray(labels_pack[weak_key], dtype=np.float32)
    else:
        weak_labels = np.zeros_like(labels, dtype=np.float32)

    T = min(feat_data["norm_feats"].shape[0], labels.shape[0], frame_mask.shape[0], class_mask.shape[0], weak_labels.shape[0])
    return {
        "vid": vid,
        "fps": feat_data["fps"],
        "norm_feats": feat_data["norm_feats"][:T],
        "raw_feats": feat_data["raw_feats"][:T],
        "labels": labels[:T],
        "frame_mask": frame_mask[:T],
        "class_mask": class_mask[:T],
        "weak_labels": weak_labels[:T],
    }


def make_window_starts(length: int, win: int, step: int) -> list[int]:
    """给定总长度、窗口和步长，生成覆盖全序列的起始下标。"""
    if length <= 0:
        return []
    if length <= win:
        return [0]
    starts = list(range(0, length - win + 1, step))
    last = length - win
    if starts[-1] != last:
        starts.append(last)
    return starts


class WindowDataset(Dataset):
    """把整段视频切成固定窗口，供训练阶段按 batch 读取。"""

    def __init__(
        self,
        video_ids: list[str],
        labels_npz_path: str | Path = LABELS_NPZ_PATH,
        feature_dir: str | Path = FEATURE_DIR,
        win_sec: float = WIN_SEC,
        step_sec: float = STEP_SEC,
    ):
        """初始化窗口索引，不在这里做重计算以外的复杂预处理。"""
        self.vids = list(video_ids)
        self.labels_pack, self.labels_key = load_labels_pack(labels_npz_path)
        self.feature_dir = Path(feature_dir)
        self.win = int(round(win_sec * TARGET_FPS))
        self.step = int(round(step_sec * TARGET_FPS))
        self.index: list[tuple[str, int, int]] = []

        for vid in self.vids:
            feature_path = self.feature_dir / f"{vid}.npz"
            if not feature_path.exists():
                print(f"[warn] missing feature file: {feature_path}")
                continue
            try:
                arrays = load_video_arrays(vid, labels_pack=self.labels_pack, feature_dir=self.feature_dir)
            except Exception as exc:
                print(f"[warn] skip {vid}: {exc}")
                continue

            T = arrays["norm_feats"].shape[0]
            for start in make_window_starts(T, self.win, self.step):
                end = min(T, start + self.win)
                self.index.append((vid, start, end))

        print(
            f"[data] window dataset videos={len(self.vids)} windows={len(self.index)} win={self.win} step={self.step}"
        )

    def __len__(self):
        """返回滑窗后的样本数。"""
        return len(self.index)

    def __getitem__(self, idx):
        """读取指定窗口，并在末尾不足时做零填充。"""
        vid, start, end = self.index[idx]
        arrays = load_video_arrays(vid, labels_pack=self.labels_pack, feature_dir=self.feature_dir)

        x = arrays["norm_feats"][start:end]
        y = arrays["labels"][start:end]
        frame_mask = arrays["frame_mask"][start:end]
        class_mask = arrays["class_mask"][start:end]

        current_len = x.shape[0]
        if current_len < self.win:
            pad_len = self.win - current_len
            x = np.pad(x, ((0, pad_len), (0, 0)), mode="constant", constant_values=0)
            y = np.pad(y, ((0, pad_len), (0, 0)), mode="constant", constant_values=0)
            frame_mask = np.pad(frame_mask, (0, pad_len), mode="constant", constant_values=0)
            class_mask = np.pad(class_mask, ((0, pad_len), (0, 0)), mode="constant", constant_values=0)

        return (
            torch.from_numpy(x).float(),
            torch.from_numpy(y).float(),
            torch.from_numpy(frame_mask).float(),
            torch.from_numpy(class_mask).float(),
        )
