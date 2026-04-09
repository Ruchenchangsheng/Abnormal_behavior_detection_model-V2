from __future__ import annotations

"""PyCharm 直接运行：训练 MS-TCN + Transformer 消融模型。"""

from ablation_config import build_ablation_config
from ablation_settings import MODEL_MSTCN_TRANSFORMER
from train_ablation import run_train


if __name__ == "__main__":
    # 直接使用默认配置训练 MS-TCN + Transformer。
    run_train(build_ablation_config(MODEL_MSTCN_TRANSFORMER))
