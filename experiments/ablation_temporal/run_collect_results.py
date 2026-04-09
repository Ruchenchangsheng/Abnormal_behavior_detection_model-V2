from __future__ import annotations

"""PyCharm 直接运行：汇总三组消融实验结果。"""

from collect_ablation_results import run_collect_results


if __name__ == "__main__":
    # 输出 Markdown 表和 CSV 汇总文件。
    result = run_collect_results()
    print(result["markdown"])
    print(f"\n[csv] {result['summary_csv']}")
    print(f"[md] {result['summary_md']}")
