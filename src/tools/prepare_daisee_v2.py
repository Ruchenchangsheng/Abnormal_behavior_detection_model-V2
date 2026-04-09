# -*- coding: utf-8 -*-
from __future__ import annotations

"""DAiSEE 新数据集准备总入口。

按顺序执行：
1. 构建 corpus_daisee_v2.json
2. 全量提取 DAiSEE 视频特征
3. 自动生成 all_labels_daisee_v2.npz
4. 导出中文标签时间段总文件
"""

import sys
from pathlib import Path

TRAIN_TEST_DIR = Path(__file__).resolve().parents[1] / "train_test_v1"
if str(TRAIN_TEST_DIR) not in sys.path:
    sys.path.append(str(TRAIN_TEST_DIR))

from auto_label_daisee_v2 import main as run_auto_label_daisee
from build_daisee_corpus_v2 import main as run_build_daisee_corpus
from export_daisee_label_timeline_cn import main as run_export_daisee_timeline_cn
from extract_daisee_all_v2 import main as run_extract_daisee_features


# 这是是否先重建 DAiSEE 语料索引。
RUN_BUILD_DAISEE_CORPUS = True

# 这是是否全量提取 DAiSEE 原始视频特征。
RUN_EXTRACT_DAISEE_FEATURES = True

# 这是是否在特征提取完成后自动生成 all_labels_daisee_v2.npz。
RUN_AUTO_LABEL_DAISEE = True

# 这是是否把所有视频的标签时间段导出成一个中文 JSON 总文件。
RUN_EXPORT_DAISEE_TIMELINE_CN = True


def main():
    """按开关顺序执行 DAiSEE 数据准备流程。"""
    if RUN_BUILD_DAISEE_CORPUS:
        run_build_daisee_corpus()

    if RUN_EXTRACT_DAISEE_FEATURES:
        run_extract_daisee_features()

    if RUN_AUTO_LABEL_DAISEE:
        run_auto_label_daisee()

    if RUN_EXPORT_DAISEE_TIMELINE_CN:
        run_export_daisee_timeline_cn()


if __name__ == "__main__":
    main()
