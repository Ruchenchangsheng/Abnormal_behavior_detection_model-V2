from __future__ import annotations

"""消融实验配置对象。

目标是把三组实验的公共条件固定下来，只暴露时序模块类型作为核心变量。
"""

from dataclasses import asdict, dataclass
from pathlib import Path

from ablation_common import OUTPUT_ROOT, SUPPORTED_MODEL_TYPES, device_string, ensure_dir
from ablation_settings import (
    BATCH_SIZE,
    DATA_SPLIT,
    EPOCHS,
    EVAL_MODE,
    FEATURE_DIR,
    GLOBAL_SEED,
    LABELS_NPZ_PATH,
    LR,
)
from config import (
    ASL_CLIP,
    ASL_GAMMA_NEG,
    ASL_GAMMA_POS,
    STEP_SEC,
    TARGET_FPS,
    TCN_BLOCKS,
    TCN_CHANNELS,
    TEMP_SMOOTH_W,
    USE_ASL,
    USE_TEMP_SMOOTH,
    WEIGHT_DECAY,
    WIN_SEC,
)


@dataclass
class AblationConfig:
    """单次消融实验运行所需的完整配置。"""

    model_type: str
    seed: int = GLOBAL_SEED
    batch_size: int = BATCH_SIZE
    lr: float = LR
    epochs: int = EPOCHS
    output_dir: str = str(OUTPUT_ROOT)
    data_split: str = DATA_SPLIT
    eval_mode: str = EVAL_MODE

    labels_npz_path: str = str(LABELS_NPZ_PATH)
    feature_dir: str = str(FEATURE_DIR)
    target_fps: int = TARGET_FPS
    win_sec: float = WIN_SEC
    step_sec: float = STEP_SEC
    weight_decay: float = WEIGHT_DECAY

    use_asl: bool = USE_ASL
    asl_gamma_pos: float = ASL_GAMMA_POS
    asl_gamma_neg: float = ASL_GAMMA_NEG
    asl_clip: float = ASL_CLIP
    use_temporal_smooth: bool = USE_TEMP_SMOOTH
    temporal_smooth_weight: float = TEMP_SMOOTH_W

    tcn_channels: int = TCN_CHANNELS
    tcn_blocks: int = TCN_BLOCKS
    dropout: float = 0.1

    transformer_d_model: int = 128
    transformer_nhead: int = 4
    transformer_layers: int = 2

    mamba_d_model: int = 128
    mamba_layers: int = 2

    device: str = device_string()

    def __post_init__(self):
        """对关键配置做约束检查，避免跑偏实验条件。"""
        if self.model_type not in SUPPORTED_MODEL_TYPES:
            raise ValueError(f"unsupported model_type={self.model_type}")
        if self.data_split != "cross_subject":
            raise ValueError("only cross_subject split is supported for this ablation")
        if self.eval_mode != "full_sequence_event":
            raise ValueError("only full_sequence_event eval_mode is supported for this ablation")

    @property
    def run_dir(self) -> Path:
        """当前实验的统一输出目录。"""
        return ensure_dir(Path(self.output_dir) / self.model_type / f"seed{self.seed}")

    @property
    def checkpoint_path(self) -> Path:
        """最佳模型权重路径。"""
        return self.run_dir / "best.pt"

    @property
    def last_checkpoint_path(self) -> Path:
        """最近一次 epoch 保存的权重路径。"""
        return self.run_dir / "last.pt"

    @property
    def config_path(self) -> Path:
        """配置快照保存路径。"""
        return self.run_dir / "config.json"

    @property
    def history_csv_path(self) -> Path:
        """训练历史 CSV 路径。"""
        return self.run_dir / "history.csv"

    @property
    def train_summary_path(self) -> Path:
        """训练阶段摘要 JSON 路径。"""
        return self.run_dir / "train_summary.json"

    @property
    def eval_metrics_path(self) -> Path:
        """统一评估结果 JSON 路径。"""
        return self.run_dir / "eval_metrics.json"

    @property
    def per_video_metrics_path(self) -> Path:
        """逐视频事件计数结果路径。"""
        return self.run_dir / "per_video_event_metrics.json"

    @property
    def train_log_path(self) -> Path:
        """训练日志文件路径。"""
        return self.run_dir / "train.log"

    @property
    def eval_log_path(self) -> Path:
        """评估日志文件路径。"""
        return self.run_dir / "eval.log"

    def to_dict(self) -> dict:
        """导出为可落盘的字典，便于结果复现。"""
        data = asdict(self)
        data["run_dir"] = str(self.run_dir)
        data["checkpoint_path"] = str(self.checkpoint_path)
        return data


def build_ablation_config(model_type: str, seed: int = GLOBAL_SEED) -> AblationConfig:
    """根据模型类型快速构建一份默认消融配置。"""
    return AblationConfig(model_type=model_type, seed=seed)
