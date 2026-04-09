from __future__ import annotations

"""PyCharm 直接运行：根据汇总 CSV 画对比图。"""

from plot_ablation_results import run_plot_results


if __name__ == "__main__":
    # 没有真实数值时脚本会安全跳过绘图。
    result = run_plot_results()
    print(result)
