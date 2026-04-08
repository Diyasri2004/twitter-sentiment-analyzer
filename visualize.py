"""
visualize.py
------------
Generates comparison charts for all trained models.
"""

import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


METRICS = ['accuracy', 'precision', 'recall', 'f1']
COLORS  = ['#4C72B0', '#DD8452', '#55A868']   # Blue, Orange, Green


def plot_model_comparison(results: list, save_path: str = None):
    """
    Create a grouped bar chart comparing all models across all metrics.

    Args:
        results (list[dict]): List of dicts with keys: model, accuracy, precision, recall, f1.
        save_path (str, optional): File path to save the figure.
    """
    if not results:
        print("[WARN] No results to plot.")
        return

    model_names = [r['model'] for r in results]
    n_models    = len(model_names)
    n_metrics   = len(METRICS)
    x           = np.arange(n_metrics)
    bar_width   = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, (result, color) in enumerate(zip(results, COLORS)):
        values = [result[m] for m in METRICS]
        offset = (i - n_models / 2 + 0.5) * bar_width
        bars = ax.bar(x + offset, values, width=bar_width, label=result['model'],
                      color=color, alpha=0.85, edgecolor='white', linewidth=0.8)

        # Annotate bar tops with values
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f'{val:.3f}',
                ha='center', va='bottom', fontsize=8.5, fontweight='bold'
            )

    ax.set_xlabel('Metric', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Comparison — Sentiment140 Twitter Dataset', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['Accuracy', 'Precision', 'Recall', 'F1-Score'], fontsize=11)
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda val, _: f'{val:.2f}'))
    ax.legend(fontsize=10, loc='lower right')
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.spines[['top', 'right']].set_visible(False)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"[INFO] Comparison chart saved to: {save_path}")
    plt.show()


def print_summary_table(results: list):
    """
    Print a formatted summary table of all model metrics to stdout.

    Args:
        results (list[dict]): List of evaluation metric dicts.
    """
    header = f"{'Model':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}"
    sep    = '-' * len(header)
    print(f"\n{sep}\n{header}\n{sep}")
    for r in results:
        print(
            f"{r['model']:<25} "
            f"{r['accuracy']:>10.4f} "
            f"{r['precision']:>10.4f} "
            f"{r['recall']:>10.4f} "
            f"{r['f1']:>10.4f}"
        )
    print(sep)
