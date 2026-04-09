# -*- coding: utf-8 -*-
from __future__ import annotations

"""PyCharm 直接运行时的本地启动配置。

这个文件只存放路径和少量运行参数，不承载训练逻辑。
如果你要换视频、换输出目录或换 checkpoint，优先修改这里。
"""

from pathlib import Path


# 如果这里留空，feature_extract.py 会走“批量语料模式”而不是“单视频模式”。
FEATURE_EXTRACT_SINGLE_VIDEO_PATH = r""
# 当你只抽取一个视频时，这个值就是输出 npz 的视频 ID；留空则默认取视频文件名。
FEATURE_EXTRACT_SINGLE_VIDEO_ID = r""
# 这是批量特征提取时读取的语料索引 JSON；对 DAiSEE 来说，这个文件需要先由 build_daisee_corpus_v2.py 生成。
FEATURE_EXTRACT_CORPUS_JSON_PATH = r"C:\Users\ocean\Desktop\proctor_project\Abnormal_behavior_detection_model-V2\outputs\metadata\corpus_daisee_v2.json"
# 这是 DAiSEE 特征输出目录，feature_extract.py 或 extract_daisee_all_v2.py 会把每个视频保存成一个 npz 到这里。
FEATURE_EXTRACT_OUTPUT_DIR = r"C:\Users\ocean\Desktop\proctor_project\Abnormal_behavior_detection_model-V2\outputs\features_daisee_v2"
# 这是批量模式下最多处理多少个视频；填 0 表示不限制，全部处理。
FEATURE_EXTRACT_LIMIT = 0
# 这是是否覆盖已存在的特征文件；False 表示已有同名 npz 就跳过，True 表示重跑覆盖。
FEATURE_EXTRACT_OVERWRITE = False


# 这是自动打标读取 DAiSEE 特征的目录。
AUTO_LABEL_FEATURE_DIR = r"C:\Users\ocean\Desktop\proctor_project\Abnormal_behavior_detection_model-V2\outputs\features_daisee_v2"
# 这是自动打标最终输出的 DAiSEE 标签包路径，训练和消融实验都会读取它。
AUTO_LABEL_OUTPUT_NPZ_PATH = r"C:\Users\ocean\Desktop\proctor_project\Abnormal_behavior_detection_model-V2\outputs\labels_npz\all_labels_daisee_v2.npz"
# 这是旧版 bootstrap 标签路径；对 DAiSEE 专用脚本来说默认不需要，所以这里留空。
AUTO_LABEL_LEGACY_LABELS_PATH = r""


# 这是 eval.py 读取的模型权重路径。
# 这里默认用 best_state.pth，因为它是纯 PyTorch state_dict，日常读写比 .ckpt 更直观。
EVAL_MODEL_PATH = r"C:\Users\ocean\Desktop\proctor_project\Abnormal_behavior_detection_model-V2\outputs\runs\hseq_v2\best_state.pth"
# 这是评估哪个数据划分，可选 "train" 或 "val"。
EVAL_SPLIT = "val"


# 这是 export_onnx.py 读取的 PyTorch 权重路径；输入可以是 .pth / .pt / .ckpt。
EXPORT_ONNX_INPUT_MODEL_PATH = r"C:\Users\ocean\Desktop\proctor_project\Abnormal_behavior_detection_model-V2\outputs\runs\hseq_v2\best_state.pth"
# 这是导出的 ONNX 文件路径。
# 注意这里必须是 .onnx，因为它导出的不是 PyTorch 权重，而是跨框架可部署的 ONNX 计算图。
EXPORT_ONNX_OUTPUT_PATH = r"C:\Users\ocean\Desktop\proctor_project\Abnormal_behavior_detection_model-V2\outputs\export\best_v2.onnx"


# 这是你想测试的本地视频路径；把这里改成你自己录制的视频 mp4/avi。
TOOL_INFER_VIDEO_PATH = r""
# 这是本次推理要加载的模型权重；默认读取主训练输出的 best_state.pth。
TOOL_INFER_MODEL_PATH = r"C:\Users\ocean\Desktop\proctor_project\Abnormal_behavior_detection_model-V2\outputs\runs\hseq_v2\best_state.pth"
# 这是当前权重对应的模型类型：
# - main_hybrid：主训练链路的 MS-TCN + Transformer
# - mstcn：消融实验里的纯 MS-TCN
# - mstcn_transformer：消融实验里的 MS-TCN + Transformer
# - mstcn_mamba：消融实验里的 MS-TCN + Mamba
TOOL_INFER_MODEL_TYPE = "main_hybrid"
# 这是导出可视化视频的路径；脚本会把骨架/头部关键点/异常置信度写到这个视频里。
TOOL_INFER_OUTPUT_VIDEO_PATH = r"C:\Users\ocean\Desktop\proctor_project\Abnormal_behavior_detection_model-V2\outputs\demo\single_video_infer_overlay.mp4"
# 这是导出中文预测摘要 JSON 的路径；里面会保存每类异常的时间段和置信度摘要。
TOOL_INFER_OUTPUT_JSON_PATH = r"C:\Users\ocean\Desktop\proctor_project\Abnormal_behavior_detection_model-V2\outputs\demo\single_video_infer_overlay.json"
# 这是是否把本次单视频推理用到的特征另存成 npz；True 方便复查，False 只保留视频和 json。
TOOL_INFER_SAVE_FEATURE_NPZ = True
# 这是保存单视频推理特征的 npz 路径；留空时脚本会自动按视频名生成到 outputs\\demo 下。
TOOL_INFER_FEATURE_NPZ_PATH = r""
# 这是视频上高亮“当前异常”的显示阈值；低于这个值的类别仍会显示，但不会作为主异常强调。
TOOL_INFER_DISPLAY_THR = 0.35
# 这是右侧面板最多显示多少个高概率类别，避免画面过于拥挤。
TOOL_INFER_TOPK = 3


# 这里提前创建几个常用输出目录，避免第一次运行时报目录不存在。
for directory in (
    Path(FEATURE_EXTRACT_OUTPUT_DIR),
    Path(AUTO_LABEL_OUTPUT_NPZ_PATH).parent,
    Path(EXPORT_ONNX_OUTPUT_PATH).parent,
    Path(TOOL_INFER_OUTPUT_VIDEO_PATH).parent,
    Path(TOOL_INFER_OUTPUT_JSON_PATH).parent,
):
    directory.mkdir(parents=True, exist_ok=True)
