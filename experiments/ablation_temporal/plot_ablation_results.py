from __future__ import annotations

"""消融实验结果绘图脚本。

读取汇总 CSV 后，生成：
- Event-F1 对比图
- 各类别事件 F1 对比图
"""

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt

from ablation_common import OUTPUT_ROOT, ensure_dir, numeric_or_none
from ablation_settings import GLOBAL_SEED


CLASS_COLUMNS = [
    "Gaze-Deviation F1",
    "Unauthorized-Person F1",
    "Leave-Seat F1",
    "Face-Not-Visible F1",
]


def load_rows(csv_path: Path):
    """读取汇总 CSV 中的所有结果行。"""
    with csv_path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_event_f1(rows, out_dir: Path):
    """绘制三种模型的 Event-F1 柱状图。"""
    names = []
    values = []
    for row in rows:
        value = numeric_or_none(row["Event-F1"])
        if value is None:
            continue
        names.append(row["Model"])
        values.append(value)

    if not values:
        print("[plot] no real Event-F1 values found, skip event plot")
        return None

    plt.figure(figsize=(8, 4))
    plt.bar(names, values)
    plt.ylabel("Event-F1")
    plt.title("Temporal Module Ablation: Event-F1")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    out_path = out_dir / "event_f1_comparison.png"
    plt.savefig(out_path, dpi=200)
    plt.close()
    return out_path


def plot_class_f1(rows, out_dir: Path):
    """绘制关键类别事件 F1 的分组柱状图。"""
    if not any(any(numeric_or_none(row[column]) is not None for column in CLASS_COLUMNS) for row in rows):
        print("[plot] no real class F1 values found, skip class plot")
        return None

    plt.figure(figsize=(10, 5))
    width = 0.22
    xs = list(range(len(CLASS_COLUMNS)))
    for idx, row in enumerate(rows):
        values = [numeric_or_none(row[column]) if numeric_or_none(row[column]) is not None else math.nan for column in CLASS_COLUMNS]
        offsets = [x + (idx - (len(rows) - 1) / 2.0) * width for x in xs]
        plt.bar(offsets, values, width=width, label=row["Model"])

    plt.xticks(xs, CLASS_COLUMNS, rotation=15, ha="right")
    plt.ylabel("Event-Level F1")
    plt.title("Temporal Module Ablation: Per-Class F1")
    plt.legend()
    plt.tight_layout()
    out_path = out_dir / "per_class_f1_comparison.png"
    plt.savefig(out_path, dpi=200)
    plt.close()
    return out_path


def run_plot_results(csv_path: Path | None = None, output_dir: Path = OUTPUT_ROOT, seed: int = GLOBAL_SEED):
    """绘图入口：读取汇总表并生成图片文件。"""
    csv_path = csv_path or (output_dir / f"ablation_summary_seed{seed}.csv")
    if not csv_path.exists():
        raise FileNotFoundError(f"summary csv not found: {csv_path}")

    out_dir = ensure_dir(output_dir / "plots")
    rows = load_rows(csv_path)
    event_path = plot_event_f1(rows, out_dir)
    class_path = plot_class_f1(rows, out_dir)
    return {
        "event_plot": str(event_path) if event_path else None,
        "class_plot": str(class_path) if class_path else None,
    }
