from __future__ import annotations

"""消融实验与主训练工程之间的桥接层。

这里集中处理 sys.path，并把主项目中复用的类和函数重新导出，
避免在消融脚本里出现零散且不直观的导入语句。
"""

import sys

from ablation_settings import PROJECT_ROOT, TRAIN_V1_ROOT


for path in (str(TRAIN_V1_ROOT), str(PROJECT_ROOT / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)


# 统一转发主项目能力，避免在实验脚本里出现“from dataset import ...”这类来源不清晰的导入。
from dataset import WindowDataset, load_labels_pack, split_train_val_ids  # noqa: E402
from label_schema import DEFAULT_LABELS  # noqa: E402
from losses import AsymmetricLoss, temporal_tv_loss  # noqa: E402
from metrics_events import evaluate_model_on_videos, event_counts  # noqa: E402
from model_seq import MSBlock  # noqa: E402
