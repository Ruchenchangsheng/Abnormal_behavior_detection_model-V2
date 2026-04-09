from __future__ import annotations

"""消融实验统一训练入口。

这个文件负责在完全一致的数据、损失、优化器和评估规则下，
只切换时序模块类型来训练三组模型。
"""

import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ablation_common import REPORT_LABELS, ensure_dir, save_json, set_seed, setup_logger
from ablation_config import AblationConfig
from ablation_metrics import evaluate_ablation_model
from ablation_models import build_ablation_model
from ablation_runtime import AsymmetricLoss, DEFAULT_LABELS, WindowDataset, load_labels_pack, split_train_val_ids, temporal_tv_loss


def compute_pos_weight(labels_npz_path: str):
    """按标签分布估计正样本权重，缓解类别不平衡。"""
    pack, labels_key = load_labels_pack(labels_npz_path)
    pos = np.zeros(len(labels_key), dtype=np.float64)
    neg = np.zeros(len(labels_key), dtype=np.float64)
    video_ids = sorted({key.split("__")[0] for key in pack.files if key.endswith("__labels")})

    for vid in video_ids:
        labels = np.asarray(pack[f"{vid}__labels"], dtype=np.float32)
        class_mask_key = f"{vid}__class_mask"
        if class_mask_key in pack.files:
            class_mask = np.asarray(pack[class_mask_key], dtype=np.float32)
        else:
            frame_mask = np.asarray(pack[f"{vid}__mask"], dtype=np.float32)
            class_mask = np.repeat(frame_mask[:, None], len(labels_key), axis=1).astype(np.float32)
        pos += (labels * class_mask).sum(axis=0)
        neg += ((1.0 - labels) * class_mask).sum(axis=0)
    return torch.from_numpy((neg / np.maximum(1.0, pos)).astype(np.float32)), labels_key


def discover_in_dim(feature_dir: str) -> int:
    """自动读取一个特征样本，确定输入维度。"""
    feature_files = sorted(Path(feature_dir).glob("*.npz"))
    if not feature_files:
        raise FileNotFoundError(f"no feature npz found in {feature_dir}")
    sample = np.load(str(feature_files[0]), allow_pickle=True)
    if "norm_feats" in sample:
        return int(sample["norm_feats"].shape[1])
    return int(sample["feats"].shape[1])


def build_loss_fns(cfg: AblationConfig, pos_weight: torch.Tensor):
    """构建训练使用的损失函数集合。"""
    bce = nn.BCEWithLogitsLoss(reduction="none")
    asl = AsymmetricLoss(cfg.asl_gamma_pos, cfg.asl_gamma_neg, cfg.asl_clip, reduction="none") if cfg.use_asl else None
    return bce, asl, pos_weight


def compute_loss(cfg: AblationConfig, loss_fns, logits, labels, frame_mask, class_mask):
    """统一计算主损失和时间平滑正则。"""
    bce, asl, pos_weight = loss_fns
    if asl is not None:
        loss = asl(logits, labels)
    else:
        loss = bce(logits, labels)
        if pos_weight is not None:
            pw = pos_weight.to(logits.device)[None, None, :]
            pos_mask = (labels > 0.5).float()
            loss = loss * (1 + (pw - 1) * pos_mask)

    valid = frame_mask.unsqueeze(-1) * class_mask
    loss_main = (loss * valid).sum() / torch.clamp(valid.sum(), min=1.0)
    loss_tv = temporal_tv_loss(
        logits,
        frame_mask,
        weight=cfg.temporal_smooth_weight if cfg.use_temporal_smooth else 0.0,
    )
    total = loss_main + loss_tv
    return total, loss_main.detach(), loss_tv.detach()


def run_epoch(model, loader, cfg: AblationConfig, loss_fns, optimizer=None):
    """运行一个 epoch；传入 optimizer 时为训练，否则为验证。"""
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_items = 0

    for batch in loader:
        x, y, frame_mask, class_mask = [item.to(cfg.device) for item in batch]
        logits = model(x)
        loss, _, _ = compute_loss(cfg, loss_fns, logits, y, frame_mask, class_mask)

        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        total_loss += float(loss.detach().cpu()) * x.shape[0]
        total_items += int(x.shape[0])

    return total_loss / max(1, total_items)


def save_checkpoint(path: Path, model, cfg: AblationConfig, labels_key: list[str], in_dim: int, epoch: int, best_event_f1: float):
    """保存消融实验 checkpoint，并附带必要元数据。"""
    payload = {
        "model_type": cfg.model_type,
        "state_dict": model.state_dict(),
        "labels_key": labels_key,
        "in_dim": in_dim,
        "n_classes": len(labels_key),
        "epoch": epoch,
        "best_event_f1": best_event_f1,
        "config": cfg.to_dict(),
    }
    torch.save(payload, path)


def run_train(cfg: AblationConfig):
    """消融训练主入口。"""
    set_seed(cfg.seed)
    ensure_dir(cfg.run_dir)
    logger = setup_logger(cfg.train_log_path, f"ablation.train.{cfg.model_type}.seed{cfg.seed}")
    save_json(cfg.to_dict(), cfg.config_path)

    pos_weight, labels_key = compute_pos_weight(cfg.labels_npz_path)
    if labels_key != DEFAULT_LABELS:
        raise ValueError(f"label order mismatch: expected {DEFAULT_LABELS}, got {labels_key}")

    in_dim = discover_in_dim(cfg.feature_dir)
    model = build_ablation_model(cfg.model_type, in_dim=in_dim, n_classes=len(labels_key), cfg=cfg).to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    loss_fns = build_loss_fns(cfg, pos_weight)

    train_ids, val_ids = split_train_val_ids(labels_npz_path=cfg.labels_npz_path)
    train_ds = WindowDataset(train_ids, labels_npz_path=cfg.labels_npz_path, feature_dir=cfg.feature_dir)
    val_ds = WindowDataset(val_ids, labels_npz_path=cfg.labels_npz_path, feature_dir=cfg.feature_dir)

    generator = torch.Generator()
    generator.manual_seed(cfg.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=False,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    best_event_f1 = -1.0
    best_epoch = 0
    history_rows = []

    logger.info(
        "start ablation training model_type=%s seed=%s train_videos=%s val_videos=%s in_dim=%s classes=%s",
        cfg.model_type,
        cfg.seed,
        len(train_ids),
        len(val_ids),
        in_dim,
        len(labels_key),
    )

    for epoch in range(1, cfg.epochs + 1):
        train_loss = run_epoch(model, train_loader, cfg, loss_fns, optimizer=optimizer)
        val_loss = run_epoch(model, val_loader, cfg, loss_fns, optimizer=None)
        eval_result = evaluate_ablation_model(model, cfg, labels_key=labels_key, in_dim=in_dim, split_name="val")

        scheduler.step()
        current_lr = float(optimizer.param_groups[0]["lr"])
        current_event_f1 = float(eval_result["event_f1"])
        if current_event_f1 > best_event_f1:
            best_event_f1 = current_event_f1
            best_epoch = epoch
            save_checkpoint(cfg.checkpoint_path, model, cfg, labels_key, in_dim, epoch=epoch, best_event_f1=best_event_f1)

        save_checkpoint(cfg.last_checkpoint_path, model, cfg, labels_key, in_dim, epoch=epoch, best_event_f1=best_event_f1)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "event_f1": eval_result["event_f1"],
            "precision": eval_result["precision"],
            "recall": eval_result["recall"],
            "frame_mAP": eval_result["frame_mAP"],
            "frame_f1": eval_result["frame_f1"],
            "gaze_deviation_f1": eval_result["per_label_event_f1"]["gaze_deviation"]["f1"],
            "unauthorized_person_presence_f1": eval_result["per_label_event_f1"]["unauthorized_person_presence"]["f1"],
            "leave_seat_f1": eval_result["per_label_event_f1"]["leave_seat"]["f1"],
            "face_not_visible_f1": eval_result["per_label_event_f1"]["face_not_visible"]["f1"],
            "lr": current_lr,
            "best_event_f1": best_event_f1,
        }
        history_rows.append(row)

        logger.info(
            "epoch=%s/%s train_loss=%.6f val_loss=%.6f event_f1=%.4f precision=%.4f recall=%.4f best=%.4f",
            epoch,
            cfg.epochs,
            train_loss,
            val_loss,
            row["event_f1"],
            row["precision"],
            row["recall"],
            best_event_f1,
        )

    with cfg.history_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history_rows[0].keys()))
        writer.writeheader()
        writer.writerows(history_rows)

    summary = {
        "model_type": cfg.model_type,
        "seed": cfg.seed,
        "best_epoch": best_epoch,
        "best_event_f1": best_event_f1,
        "history_csv": str(cfg.history_csv_path),
        "best_checkpoint": str(cfg.checkpoint_path),
        "last_checkpoint": str(cfg.last_checkpoint_path),
        "report_labels": REPORT_LABELS,
    }
    save_json(summary, cfg.train_summary_path)
    logger.info("training completed best_epoch=%s best_event_f1=%.4f", best_epoch, best_event_f1)
    return summary
