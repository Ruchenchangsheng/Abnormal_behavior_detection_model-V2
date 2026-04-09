from __future__ import annotations

"""消融实验结果汇总脚本。

会自动读取三组模型的评估结果，输出：
- 论文可直接粘贴的 Markdown 表格
- 可供绘图脚本继续读取的 CSV
"""

import csv
from pathlib import Path

from ablation_common import OUTPUT_ROOT, model_display_name
from ablation_settings import GLOBAL_SEED, MODEL_MSTCN, MODEL_MSTCN_MAMBA, MODEL_MSTCN_TRANSFORMER
from ablation_common import load_json


TABLE_COLUMNS = [
    "Model",
    "Event-F1",
    "Precision",
    "Recall",
    "Gaze-Deviation F1",
    "Unauthorized-Person F1",
    "Leave-Seat F1",
    "Face-Not-Visible F1",
]

CSV_COLUMNS = TABLE_COLUMNS + ["Params", "Inference Latency(ms)", "Status", "Run Dir"]
MODEL_TYPES = [MODEL_MSTCN, MODEL_MSTCN_TRANSFORMER, MODEL_MSTCN_MAMBA]


def format_metric(value):
    """把数值格式化成四位小数；缺失结果保持 TODO。"""
    if value is None:
        return "TODO"
    return f"{value:.4f}"


def load_result(run_dir: Path):
    """读取单次实验的评估结果 JSON。"""
    metrics_path = run_dir / "eval_metrics.json"
    if not metrics_path.exists():
        return None
    return load_json(metrics_path)


def build_rows(output_dir: Path = OUTPUT_ROOT, seed: int = GLOBAL_SEED):
    """构建最终汇总表的所有行。"""
    rows = []
    for model_type in MODEL_TYPES:
        run_dir = output_dir / model_type / f"seed{seed}"
        result = load_result(run_dir)
        if result is None:
            rows.append(
                {
                    "Model": model_display_name(model_type),
                    "Event-F1": "TODO",
                    "Precision": "TODO",
                    "Recall": "TODO",
                    "Gaze-Deviation F1": "TODO",
                    "Unauthorized-Person F1": "TODO",
                    "Leave-Seat F1": "TODO",
                    "Face-Not-Visible F1": "TODO",
                    "Params": "TODO",
                    "Inference Latency(ms)": "TODO",
                    "Status": "missing",
                    "Run Dir": str(run_dir),
                }
            )
            continue

        per_label = result.get("per_label_event_f1", {})
        rows.append(
            {
                "Model": model_display_name(model_type),
                "Event-F1": format_metric(result.get("event_f1")),
                "Precision": format_metric(result.get("precision")),
                "Recall": format_metric(result.get("recall")),
                "Gaze-Deviation F1": format_metric(per_label.get("gaze_deviation", {}).get("f1")),
                "Unauthorized-Person F1": format_metric(per_label.get("unauthorized_person_presence", {}).get("f1")),
                "Leave-Seat F1": format_metric(per_label.get("leave_seat", {}).get("f1")),
                "Face-Not-Visible F1": format_metric(per_label.get("face_not_visible", {}).get("f1")),
                "Params": str(result.get("params", "TODO")),
                "Inference Latency(ms)": format_metric(result.get("inference_latency_ms")),
                "Status": "done",
                "Run Dir": str(run_dir),
            }
        )
    return rows


def markdown_table(rows):
    """把结果行渲染成 Markdown 表格。"""
    lines = [
        "| Model | Event-F1 | Precision | Recall | Gaze-Deviation F1 | Unauthorized-Person F1 | Leave-Seat F1 | Face-Not-Visible F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['Model']} | {row['Event-F1']} | {row['Precision']} | {row['Recall']} | "
            f"{row['Gaze-Deviation F1']} | {row['Unauthorized-Person F1']} | {row['Leave-Seat F1']} | {row['Face-Not-Visible F1']} |"
        )
    return "\n".join(lines)


def run_collect_results(output_dir: Path = OUTPUT_ROOT, seed: int = GLOBAL_SEED):
    """执行汇总，并把 Markdown 和 CSV 都落盘。"""
    rows = build_rows(output_dir, seed)
    summary_csv = output_dir / f"ablation_summary_seed{seed}.csv"
    summary_md = output_dir / f"ablation_summary_seed{seed}.md"

    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    md = markdown_table(rows)
    summary_md.write_text(md, encoding="utf-8")
    return {
        "rows": rows,
        "markdown": md,
        "summary_csv": summary_csv,
        "summary_md": summary_md,
    }
