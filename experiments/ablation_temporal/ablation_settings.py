from __future__ import annotations

"""消融实验的本地固定路径与全局超参数。

这是 PyCharm 直接运行的首选修改点：
- 数据路径
- 输出路径
- 随机种子
- 训练 epoch / batch size / lr
"""

from pathlib import Path
import sys


# 这是消融实验项目根目录；如果你把项目整体移动到别的位置，优先改这一行。
PROJECT_ROOT = Path(r"C:\Users\ocean\Desktop\proctor_project\Abnormal_behavior_detection_model-V2")
# 这是主训练链路代码目录，消融实验会从这里复用 dataset / losses / metrics / label_schema。
TRAIN_V1_ROOT = PROJECT_ROOT / "src" / "train_test_v1"

# 这是消融实验读取的特征目录，当前默认使用 DAiSEE 全量提取得到的特征。
FEATURE_DIR = PROJECT_ROOT / "outputs" / "features_daisee_v2"
# 这是消融实验读取的标签包路径，当前默认使用 DAiSEE 自动打标后的 all_labels_daisee_v2.npz。
LABELS_NPZ_PATH = PROJECT_ROOT / "outputs" / "labels_npz" / "all_labels_daisee_v2.npz"
# 这是三组时序消融实验统一输出目录。
ABLATION_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "ablation_temporal"


# 这是三组消融实验共同使用的随机种子。
GLOBAL_SEED = 42
# 这是三组消融实验共同使用的 batch size。
BATCH_SIZE = 16
# 这是三组消融实验共同使用的学习率。
LR = 3e-4
# 这是三组消融实验共同使用的训练 epoch 数。
EPOCHS = 30
# 数据划分方式固定为 cross_subject，保证只比较时序模块。
DATA_SPLIT = "cross_subject"
# 评估方式固定为整段视频事件评估，保证后处理规则一致。
EVAL_MODE = "full_sequence_event"


# 纯 MS-TCN 模型类型名。
MODEL_MSTCN = "mstcn"
# MS-TCN + Transformer 模型类型名。
MODEL_MSTCN_TRANSFORMER = "mstcn_transformer"
# MS-TCN + Mamba-style block 模型类型名。
MODEL_MSTCN_MAMBA = "mstcn_mamba"


# 把主训练链路目录插入 sys.path，方便消融实验直接复用原有模块。
for path in (str(TRAIN_V1_ROOT), str(PROJECT_ROOT / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)
