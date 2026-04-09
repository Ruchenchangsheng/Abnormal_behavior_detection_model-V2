from __future__ import annotations

"""PyCharm 直接运行：评估 MS-TCN + Transformer 消融模型。"""

from ablation_config import build_ablation_config
from ablation_settings import MODEL_MSTCN_TRANSFORMER
from eval_ablation import run_eval


if __name__ == "__main__":
    # 默认评估验证集。
    result = run_eval(build_ablation_config(MODEL_MSTCN_TRANSFORMER), split_name="val")
    print(result)
