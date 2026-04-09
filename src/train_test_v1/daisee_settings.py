# -*- coding: utf-8 -*-
from __future__ import annotations

"""DAiSEE 原始数据集接入配置。"""

from pathlib import Path


# 这是 Abnormal_behavior_detection_model-V2 项目根目录。
# 改成相对当前文件解析，避免复制项目目录后路径失效。
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 这是 DAiSEE 原始数据根目录，里面应包含 DataSet、Labels、GenderClips 等子目录。
DAISEE_ROOT = PROJECT_ROOT / "DAiSEE"

# 这是 DAiSEE 原始视频目录，结构为 DataSet / Train|Validation|Test / Subject / Clip / video.avi|mp4。
DAISEE_DATASET_ROOT = DAISEE_ROOT / "DataSet"

# 这是 DAiSEE 官方标签目录，包含 AllLabels.csv、TrainLabels.csv、ValidationLabels.csv、TestLabels.csv。
DAISEE_LABELS_ROOT = DAISEE_ROOT / "Labels"

# 这是 DAiSEE 全量标签 CSV，会被写入 corpus 元数据中，供后续分析使用。
DAISEE_ALL_LABELS_CSV = DAISEE_LABELS_ROOT / "AllLabels.csv"

# 这是官方训练集 clip 列表。
DAISEE_TRAIN_LIST_TXT = DAISEE_DATASET_ROOT / "Train.txt"

# 这是官方验证集 clip 列表。
DAISEE_VAL_LIST_TXT = DAISEE_DATASET_ROOT / "Validation.txt"

# 这是官方测试集 clip 列表。
DAISEE_TEST_LIST_TXT = DAISEE_DATASET_ROOT / "Test.txt"

# 这是根据 DAiSEE 原始目录生成的语料索引 JSON。
DAISEE_CORPUS_JSON_PATH = PROJECT_ROOT / "outputs" / "metadata" / "corpus_daisee_v2.json"

# 这是 DAiSEE 全量特征提取输出目录。
DAISEE_FEATURE_DIR = PROJECT_ROOT / "outputs" / "features_daisee_v2"

# 这是 DAiSEE 自动打标输出的标签包路径。
DAISEE_LABELS_NPZ_PATH = PROJECT_ROOT / "outputs" / "labels_npz" / "all_labels_daisee_v2.npz"

# 这是 DAiSEE 特征提取的统计报告路径。
DAISEE_EXTRACT_REPORT_PATH = PROJECT_ROOT / "outputs" / "metadata" / "extract_daisee_v2_report.json"

# 这是 DAiSEE 自动打标统计报告路径。
DAISEE_AUTO_LABEL_REPORT_PATH = PROJECT_ROOT / "outputs" / "labels_npz" / "all_labels_daisee_v2_report.json"

# 这是面向人工核验的中文标签时间段总文件。
DAISEE_LABEL_TIMELINE_CN_JSON_PATH = PROJECT_ROOT / "outputs" / "labels_npz" / "all_labels_daisee_v2_timeline_cn.json"

# 这是全量提取时是否覆盖已存在特征文件。
DAISEE_EXTRACT_OVERWRITE = False

# 这是全量提取时最多处理多少个视频；填 0 表示全量处理。
DAISEE_EXTRACT_LIMIT = 0

# 这是允许读取的原始视频扩展名；DAiSEE 里实际同时有 .avi 和 .mp4。
DAISEE_VIDEO_EXTS = (".mp4", ".avi")


# 这是“正常片段”里允许的最大头部左右偏转绝对值。
AUTO_LABEL_NORMAL_MAX_YAW_ABS = 8.0

# 这是“正常片段”里允许的最大头部上下偏转绝对值。
AUTO_LABEL_NORMAL_MAX_PITCH_ABS = 6.0

# 这是“正常片段”里允许的最大 torso 可见度波动。
AUTO_LABEL_NORMAL_MAX_TORSO_DELTA = 0.05

# 这是“正常片段”里要求的最小 torso 可见度。
AUTO_LABEL_NORMAL_MIN_TORSO_VIS = 0.60

# 这是“正常片段”里要求的最小单人得分。
AUTO_LABEL_NORMAL_MIN_SINGLE_PERSON = 0.85

# 这是 gaze_deviation 触发时的最小 yaw 绝对值。
AUTO_LABEL_GAZE_MIN_YAW_ABS = 20.0

# 这是 gaze_deviation 触发时的最小 pitch 绝对值。
AUTO_LABEL_GAZE_MIN_PITCH_ABS = 12.0

# 这是 leave_seat 触发时允许的最大 torso 可见度。
AUTO_LABEL_LEAVE_MAX_TORSO_VIS = 0.25

# 这是 leave_seat 触发时需要达到的 torso 可见度下降幅度。
AUTO_LABEL_LEAVE_MIN_TORSO_DROP = 0.18

# 这是自动挖“正常片段”时最少连续持续多少秒。
AUTO_LABEL_NORMAL_MIN_SEC = 1.5

# 这是自动挖 gaze_deviation 时最少连续持续多少秒。
AUTO_LABEL_GAZE_MIN_SEC = 0.6

# 这是自动挖 leave_seat 时最少连续持续多少秒。
AUTO_LABEL_LEAVE_MIN_SEC = 1.5


for directory in (
    DAISEE_CORPUS_JSON_PATH.parent,
    DAISEE_FEATURE_DIR,
    DAISEE_LABELS_NPZ_PATH.parent,
    DAISEE_LABEL_TIMELINE_CN_JSON_PATH.parent,
):
    directory.mkdir(parents=True, exist_ok=True)
