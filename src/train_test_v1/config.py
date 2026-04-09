from __future__ import annotations

"""V2 训练链路的集中配置文件。

这里统一维护数据路径、输出目录、训练超参数、后处理阈值和自动打标阈值。
PyCharm 直接运行时，优先修改这里和 run_settings.py。
"""

from pathlib import Path

from daisee_settings import DAISEE_CORPUS_JSON_PATH, DAISEE_FEATURE_DIR, DAISEE_LABELS_NPZ_PATH, DAISEE_ROOT
from label_schema import DEFAULT_LABELS, DEFAULT_MIN_DUR_SEC


# 项目根目录。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# 这是新的 DAiSEE 原始数据集根目录。
DAISEE_DATA_ROOT = DAISEE_ROOT
# 旧语料和参考标签所在目录。
DATA_ROOT = PROJECT_ROOT / "vid"
# 当前 V2 的统一输出根目录。
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
# 特征提取输出目录，每个视频一个 npz。
FEATURE_DIR = DAISEE_FEATURE_DIR
# 新版标签包输出目录。
LABELS_DIR = OUTPUT_ROOT / "labels_npz"
# 训练权重和 checkpoint 输出目录。
MODEL_DIR = OUTPUT_ROOT / "runs" / "hseq_v2"
# 训练曲线、PR 图等可视化输出目录。
PLOTS_DIR = OUTPUT_ROOT / "plots"
# 部署导出文件目录，比如 ONNX。
EXPORT_DIR = OUTPUT_ROOT / "export"
# 评估结果 JSON / CSV 输出目录。
REPORT_DIR = OUTPUT_ROOT / "eval_report"

# 语料索引 JSON，里面记录了视频路径和元数据。
CLEAN_CORPUS = DAISEE_CORPUS_JSON_PATH
# 旧版标签包路径，主要给 auto_label_v2.py 做 bootstrap。
LEGACY_LABELS_NPZ_PATH = DATA_ROOT / "all_labels_v1.npz"
# 新版标签包路径，训练和评估默认都读这个文件。
LABELS_NPZ_PATH = DAISEE_LABELS_NPZ_PATH

# 启动时自动确保核心输出目录存在，避免后续保存时报错。
for directory in (FEATURE_DIR, LABELS_DIR, MODEL_DIR, PLOTS_DIR, EXPORT_DIR, REPORT_DIR):
    directory.mkdir(parents=True, exist_ok=True)


# 特征抽帧后的统一目标帧率。
TARGET_FPS = 30
# 单个训练窗口覆盖多少秒。
WIN_SEC = 8.0
# 相邻训练窗口之间前进多少秒。
STEP_SEC = 2.0
# 训练 batch size。
BATCH_SIZE = 16
# 最大训练 epoch 数。
MAX_EPOCHS = 30
# AdamW 学习率。
LR = 3e-4
# AdamW 权重衰减系数。
WEIGHT_DECAY = 1e-2

# 是否启用 SWA。
USE_SWA = True
# 从第几个 epoch 开始做 SWA。
SWA_EPOCH_START = 20
# SWA 阶段使用的学习率。
SWA_LR = LR * 0.1

# 是否启用 Asymmetric Loss。
USE_ASL = True
# ASL 对正样本的聚焦系数。
ASL_GAMMA_POS = 0.0
# ASL 对负样本的聚焦系数。
ASL_GAMMA_NEG = 2.0
# ASL 的概率截断值，避免极端数值。
ASL_CLIP = 0.05
# 是否启用时间平滑正则。
USE_TEMP_SMOOTH = True
# 时间平滑正则的权重。
TEMP_SMOOTH_W = 0.02

# 是否在 MS-TCN 后追加 Transformer。
USE_TRANSFORMER = True
# TCN 隐藏通道数。
TCN_CHANNELS = 128
# MS-TCN 堆叠块数。
TCN_BLOCKS = 8

# 当逐帧概率高于这个阈值时，事件进入 active 状态。
ENTER_THR = 0.55
# 当逐帧概率低于这个阈值时，事件退出 active 状态。
EXIT_THR = 0.40
# 各类别最短事件时长，短于这个值的片段会被过滤掉。
MIN_DUR = dict(DEFAULT_MIN_DUR_SEC)

# 数据划分的随机种子。
SEED = 42
# 验证集按 subject 划分时占总 subject 的比例。
VAL_RATIO = 0.34

# 自动打标时，超过这个分数会更倾向认为是高置信正样本。
HIGH_CONF_POS_TH = 0.78
# 自动打标时，低于这个分数会更倾向认为是高置信正常样本。
HIGH_CONF_NEG_TH = 0.20
# 自动挖“正常片段”时，连续正常最少需要维持多少秒。
NORMAL_MIN_SEC = 1.0
