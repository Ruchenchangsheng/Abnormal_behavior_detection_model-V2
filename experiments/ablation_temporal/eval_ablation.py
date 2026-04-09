from __future__ import annotations

"""消融实验统一评估入口。"""

from pathlib import Path

import torch

from ablation_common import save_json, setup_logger
from ablation_config import AblationConfig
from ablation_metrics import evaluate_ablation_model
from ablation_models import build_ablation_model


def run_eval(cfg: AblationConfig, split_name: str = "val", checkpoint_path: str | Path | None = None):
    """读取指定 checkpoint，执行统一评估并保存 JSON。"""
    checkpoint_path = Path(checkpoint_path) if checkpoint_path else cfg.checkpoint_path
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")

    logger = setup_logger(cfg.eval_log_path, f"ablation.eval.{cfg.model_type}.seed{cfg.seed}")
    payload = torch.load(str(checkpoint_path), map_location=cfg.device)
    in_dim = int(payload["in_dim"])
    n_classes = int(payload["n_classes"])
    labels_key = [str(item) for item in payload["labels_key"]]

    model = build_ablation_model(cfg.model_type, in_dim=in_dim, n_classes=n_classes, cfg=cfg).to(cfg.device)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()

    eval_result = evaluate_ablation_model(model, cfg, labels_key=labels_key, in_dim=in_dim, split_name=split_name)
    eval_result["checkpoint"] = str(checkpoint_path)
    eval_result["best_epoch"] = int(payload.get("epoch", 0))

    save_json(eval_result, cfg.eval_metrics_path)
    save_json(eval_result["per_video_event_counts"], cfg.per_video_metrics_path)

    logger.info(
        "eval completed split=%s event_f1=%.4f precision=%.4f recall=%.4f checkpoint=%s",
        split_name,
        eval_result["event_f1"],
        eval_result["precision"],
        eval_result["recall"],
        checkpoint_path,
    )
    return eval_result
