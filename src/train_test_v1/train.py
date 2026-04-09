# -*- coding: utf-8 -*-
from __future__ import annotations

"""V2 主训练入口。

这个版本不再依赖 pytorch_lightning，只使用纯 torch 完成：
- 训练集 / 验证集构建
- HybridSeqModel 训练
- 每个 epoch 的整段视频事件级验证
- 最佳权重、最后权重、曲线和摘要保存
"""

import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, SWALR
from torch.utils.data import DataLoader

from config import (
    ASL_CLIP,
    ASL_GAMMA_NEG,
    ASL_GAMMA_POS,
    BATCH_SIZE,
    FEATURE_DIR,
    LABELS_NPZ_PATH,
    LR,
    MAX_EPOCHS,
    MODEL_DIR,
    PLOTS_DIR,
    SWA_EPOCH_START,
    SWA_LR,
    TEMP_SMOOTH_W,
    TARGET_FPS,
    USE_ASL,
    USE_SWA,
    USE_TEMP_SMOOTH,
    WEIGHT_DECAY,
    WIN_SEC,
    STEP_SEC,
    SEED,
)
from dataset import WindowDataset, load_labels_pack, split_train_val_ids
from losses import AsymmetricLoss, temporal_tv_loss
from metrics_events import evaluate_model_on_videos
from model_seq import HybridSeqModel


# 这是早停容忍轮数；连续这么多轮 event-F1 没提升，就提前结束训练。
EARLY_STOP_PATIENCE = 8
# 这是梯度裁剪阈值，避免少数 batch 梯度过大导致训练不稳定。
GRAD_CLIP_NORM = 5.0
# 训练很慢时每隔多少个 batch 打一次进度，避免长时间无输出。
PROGRESS_LOG_EVERY = 50


def set_seed(seed: int = SEED):
    """固定随机种子，尽量让结果可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device() -> torch.device:
    """优先使用 CUDA；如果不可用，就打印原因并回退到其他后端。"""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        device_name = torch.cuda.get_device_name(torch.cuda.current_device())
        print(f"[device] using cuda name={device_name} torch={torch.__version__} cuda={torch.version.cuda}")
        return device

    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        print(f"[device] using mps torch={torch.__version__}")
        return torch.device("mps")

    if torch.version.cuda is None:
        print(f"[device] CUDA unavailable because this PyTorch build is CPU-only: torch={torch.__version__}")
    else:
        print(f"[device] CUDA build detected (cuda={torch.version.cuda}) but no usable GPU is visible; falling back to CPU")
    return torch.device("cpu")


def compute_pos_weight(labels_npz_path=LABELS_NPZ_PATH):
    """根据标签分布估计每个类别的正样本权重。"""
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

    pos_weight = (neg / np.maximum(1.0, pos)).astype(np.float32)
    return torch.from_numpy(pos_weight), labels_key


def discover_in_dim(feature_dir: str | Path = FEATURE_DIR) -> int:
    """自动读取一个特征样本，确定模型输入维度。"""
    feature_files = sorted(Path(feature_dir).glob("*.npz"))
    if not feature_files:
        raise FileNotFoundError(f"no feature npz found in {feature_dir}")

    sample = np.load(str(feature_files[0]), allow_pickle=True)
    if "norm_feats" in sample:
        return int(sample["norm_feats"].shape[1])
    return int(sample["feats"].shape[1])


def build_loss_fns(pos_weight: torch.Tensor):
    """构建训练损失函数。"""
    bce = nn.BCEWithLogitsLoss(reduction="none")
    asl = AsymmetricLoss(ASL_GAMMA_POS, ASL_GAMMA_NEG, ASL_CLIP, reduction="none") if USE_ASL else None
    return bce, asl, pos_weight


def compute_loss(loss_fns, logits, labels, frame_mask, class_mask):
    """组合主损失和时间平滑正则，并只统计有效标注位置。"""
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
    loss_tv = temporal_tv_loss(logits, frame_mask, weight=TEMP_SMOOTH_W if USE_TEMP_SMOOTH else 0.0)
    total = loss_main + loss_tv
    return total, loss_main.detach(), loss_tv.detach()


def run_epoch(model, loader, loss_fns, device: torch.device, optimizer=None, phase: str = "train", epoch: int | None = None):
    """运行一个 epoch；有 optimizer 时执行训练，否则执行验证。"""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_loss_main = 0.0
    total_loss_tv = 0.0
    total_items = 0
    total_batches = len(loader)

    for batch_idx, batch in enumerate(loader, start=1):
        x, y, frame_mask, class_mask = [item.to(device) for item in batch]

        with torch.set_grad_enabled(is_train):
            logits = model(x)
            loss, loss_main, loss_tv = compute_loss(loss_fns, logits, y, frame_mask, class_mask)

        if is_train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)
            optimizer.step()

        batch_size = int(x.shape[0])
        total_loss += float(loss.detach().cpu()) * batch_size
        total_loss_main += float(loss_main.detach().cpu()) * batch_size
        total_loss_tv += float(loss_tv.detach().cpu()) * batch_size
        total_items += batch_size

        if batch_idx % PROGRESS_LOG_EVERY == 0 or batch_idx == total_batches:
            running_loss = total_loss / max(1, total_items)
            epoch_text = f" epoch={epoch:02d}" if epoch is not None else ""
            print(f"[{phase}]{epoch_text} batch={batch_idx}/{total_batches} running_loss={running_loss:.6f}")

    denom = max(1, total_items)
    return {
        "loss": total_loss / denom,
        "loss_main": total_loss_main / denom,
        "loss_tv": total_loss_tv / denom,
    }


def save_training_checkpoint(path: str | Path, model, labels_key: list[str], in_dim: int, epoch: int, best_event_f1: float):
    """保存训练 checkpoint。

    这里仍然保留 .ckpt 文件名，方便和现有脚本兼容；
    但文件内容已经是纯 torch 保存包，不再依赖 lightning。
    """
    base_model = model.module if hasattr(model, "module") else model
    payload = {
        "state_dict": base_model.state_dict(),
        "labels_key": labels_key,
        "in_dim": int(in_dim),
        "n_classes": len(labels_key),
        "epoch": int(epoch),
        "best_event_f1": float(best_event_f1),
        "backend": "torch",
        "model_name": "HybridSeqModel",
    }
    torch.save(payload, str(path))


def save_best_state(best_ckpt_path: str | Path):
    """把 checkpoint 精简成纯 state_dict，方便推理、评估和导出 ONNX。"""
    best_ckpt_path = Path(best_ckpt_path)
    if not best_ckpt_path.exists():
        return

    ckpt = torch.load(str(best_ckpt_path), map_location="cpu")
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    cleaned = {}
    for key, value in state_dict.items():
        cleaned[key.replace("model.", "", 1) if key.startswith("model.") else key] = value

    torch.save(cleaned, MODEL_DIR / "best_state.pth")
    torch.save(cleaned, MODEL_DIR / "best_state.pt")


def save_plots_and_history(history: dict, last_pr_data: dict | None):
    """保存训练曲线、PR 曲线和历史 JSON。"""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6, 4))
    plt.plot(history["train_loss"], label="train_loss")
    plt.plot(history["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "loss_curve_v2.png")
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.plot(history["val_F1_frame"], label="val_F1_frame")
    plt.plot(history["val_mAP"], label="val_mAP")
    plt.plot(history["val_F1_event"], label="val_F1_event")
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "metrics_curve_v2.png")
    plt.close()

    if last_pr_data is not None:
        for label, (precision, recall, _thresholds) in last_pr_data["pr"].items():
            plt.figure(figsize=(5, 4))
            plt.plot(recall, precision)
            plt.xlabel("Recall")
            plt.ylabel("Precision")
            plt.title(f"PR: {label}")
            plt.tight_layout()
            plt.savefig(PLOTS_DIR / f"pr_{label}_v2.png")
            plt.close()

    history_path = PLOTS_DIR / "history_v2.json"
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)


def main():
    """训练入口：构建数据、训练模型并保存最佳权重。"""
    set_seed(SEED)
    device = pick_device()

    pos_weight, labels_key = compute_pos_weight()
    train_ids, val_ids = split_train_val_ids()
    if not train_ids:
        raise RuntimeError("train split is empty")
    if not val_ids:
        raise RuntimeError("val split is empty")

    in_dim = discover_in_dim(FEATURE_DIR)
    model = HybridSeqModel(in_dim=in_dim, n_classes=len(labels_key)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)
    loss_fns = build_loss_fns(pos_weight)

    swa_model = AveragedModel(model).to(device) if USE_SWA else None
    swa_scheduler = SWALR(optimizer, swa_lr=SWA_LR, anneal_epochs=1, anneal_strategy="cos") if USE_SWA else None

    train_ds = WindowDataset(train_ids)
    val_ds = WindowDataset(val_ids)
    generator = torch.Generator()
    generator.manual_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, drop_last=False, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, drop_last=False)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    best_ckpt_path = MODEL_DIR / "best.ckpt"
    last_ckpt_path = MODEL_DIR / "last.ckpt"
    best_event_f1 = -1.0
    best_epoch = 0
    no_improve_epochs = 0
    last_pr_data = None

    history = {
        "train_loss": [],
        "train_loss_main": [],
        "train_loss_tv": [],
        "val_loss": [],
        "val_loss_main": [],
        "val_loss_tv": [],
        "val_mAP": [],
        "val_F1_frame": [],
        "val_F1_event": [],
        "lr": [],
    }

    print(
        f"[train] device={device} train_videos={len(train_ids)} val_videos={len(val_ids)} "
        f"in_dim={in_dim} classes={len(labels_key)} window={WIN_SEC}s step={STEP_SEC}s fps={TARGET_FPS}"
    )

    for epoch in range(1, MAX_EPOCHS + 1):
        train_stats = run_epoch(model, train_loader, loss_fns, device=device, optimizer=optimizer, phase="train", epoch=epoch)
        val_stats = run_epoch(model, val_loader, loss_fns, device=device, optimizer=None, phase="val", epoch=epoch)

        if USE_SWA and epoch >= SWA_EPOCH_START:
            swa_model.update_parameters(model)
            swa_scheduler.step()
            eval_model = swa_model
        else:
            scheduler.step()
            eval_model = model

        print(f"[eval] epoch={epoch:02d}/{MAX_EPOCHS} running full-video validation on {len(val_ids)} videos")
        metrics = evaluate_model_on_videos(
            eval_model,
            val_ids,
            labels_key,
            labels_npz_path=str(LABELS_NPZ_PATH),
            feature_dir=str(FEATURE_DIR),
            device=device,
        )
        last_pr_data = metrics

        current_lr = float(optimizer.param_groups[0]["lr"])
        current_event_f1 = float(metrics["event_F1"])

        history["train_loss"].append(train_stats["loss"])
        history["train_loss_main"].append(train_stats["loss_main"])
        history["train_loss_tv"].append(train_stats["loss_tv"])
        history["val_loss"].append(val_stats["loss"])
        history["val_loss_main"].append(val_stats["loss_main"])
        history["val_loss_tv"].append(val_stats["loss_tv"])
        history["val_mAP"].append(float(metrics["frame_mAP"]))
        history["val_F1_frame"].append(float(metrics["frame_F1"]))
        history["val_F1_event"].append(current_event_f1)
        history["lr"].append(current_lr)

        save_training_checkpoint(last_ckpt_path, eval_model, labels_key, in_dim=in_dim, epoch=epoch, best_event_f1=best_event_f1)

        improved = current_event_f1 > best_event_f1
        if improved:
            best_event_f1 = current_event_f1
            best_epoch = epoch
            no_improve_epochs = 0
            save_training_checkpoint(best_ckpt_path, eval_model, labels_key, in_dim=in_dim, epoch=epoch, best_event_f1=best_event_f1)
            save_best_state(best_ckpt_path)
        else:
            no_improve_epochs += 1

        print(
            f"[train] epoch={epoch:02d}/{MAX_EPOCHS} "
            f"train_loss={train_stats['loss']:.6f} val_loss={val_stats['loss']:.6f} "
            f"frame_mAP={metrics['frame_mAP']:.4f} frame_F1={metrics['frame_F1']:.4f} "
            f"event_F1={current_event_f1:.4f} best={best_event_f1:.4f} lr={current_lr:.6g}"
        )

        if no_improve_epochs >= EARLY_STOP_PATIENCE:
            print(f"[train] early stop at epoch={epoch} because event_F1 has not improved for {EARLY_STOP_PATIENCE} epochs")
            break

    save_plots_and_history(history, last_pr_data)

    summary = {
        "backend": "torch",
        "device": str(device),
        "best_epoch": best_epoch,
        "best_event_f1": best_event_f1,
        "best_ckpt": str(best_ckpt_path),
        "last_ckpt": str(last_ckpt_path),
        "best_state_pth": str(MODEL_DIR / "best_state.pth"),
        "best_state_pt": str(MODEL_DIR / "best_state.pt"),
        "plots_dir": str(PLOTS_DIR),
        "model_dir": str(MODEL_DIR),
        "window_sec": WIN_SEC,
        "step_sec": STEP_SEC,
        "target_fps": TARGET_FPS,
    }
    with (MODEL_DIR / "train_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"[train] best_ckpt={best_ckpt_path}")
    print(f"[train] model_dir={MODEL_DIR}")
    print(f"[train] plots_dir={PLOTS_DIR}")


if __name__ == "__main__":
    main()
