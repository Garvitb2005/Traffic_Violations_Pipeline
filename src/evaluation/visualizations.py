"""Generate report figures for duplicate ratios, data leakage, dataset distributions, and model metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.utils.logger import get_logger

logger = get_logger(__name__)

sns.set_theme(style="whitegrid", context="notebook")


def plot_sampling_rate_vs_duplicate_ratio(
    comparison_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot sampling interval (s) vs duplicate ratio (%) and frame counts."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    df = comparison_df.sort_values("sampling_interval_sec")
    x_labels = [f"{v}s" for v in df["sampling_interval_sec"]]

    # Left panel: Duplicate Ratio line + markers
    ax1.plot(
        x_labels,
        df["duplicate_ratio_pct"],
        marker="o",
        linewidth=2.5,
        markersize=8,
        color="#d9534f",
    )
    for x, y in zip(x_labels, df["duplicate_ratio_pct"]):
        ax1.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax1.set_title("Sampling Interval vs. Duplicate Ratio", fontweight="bold")
    ax1.set_xlabel("Frame Sampling Interval (seconds)")
    ax1.set_ylabel("Duplicate Ratio (%)")
    ax1.set_ylim(0, max(100.0, float(df["duplicate_ratio_pct"].max()) + 12.0))

    # Right panel: Stacked unique vs redundant frames
    ax2.bar(x_labels, df["unique_frames"], label="Unique Frames", color="#2b8cbe")
    ax2.bar(
        x_labels,
        df["redundant_frames"],
        bottom=df["unique_frames"],
        label="Redundant Frames",
        color="#f0ad4e",
    )
    ax2.set_title("Unique vs. Redundant Frames by Sampling Rate", fontweight="bold")
    ax2.set_xlabel("Frame Sampling Interval (seconds)")
    ax2.set_ylabel("Frame Count")
    ax2.legend()

    plt.tight_layout()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved sampling-rate figure to %s", target)
    return target


def plot_leakage_comparison(
    leakage_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Compare Random Frame Split vs Video-Level Split on overlap and contamination."""
    metrics = [
        ("source_video_overlap_pct", "Source-Video Overlap (%)"),
        ("val_contamination_pct", "Val Contamination (%)"),
        ("test_contamination_pct", "Test Contamination (%)"),
        ("overall_cross_split_contamination_pct", "Overall Eval Contamination (%)"),
    ]

    strategies = leakage_df["strategy"].tolist()
    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#d9534f", "#2ca25f"]

    for idx, strat in enumerate(strategies):
        row = leakage_df[leakage_df["strategy"] == strat].iloc[0]
        vals = [float(row[m[0]]) for m in metrics]
        offset = (idx - (len(strategies) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width, label=strat, color=colors[idx % len(colors)])
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in metrics], rotation=12, ha="right")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 112)
    ax.set_title("Data Leakage Comparison: Random Frame Split vs. Video-Level Split", fontweight="bold")
    ax.legend(title="Split Strategy")

    plt.tight_layout()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved leakage comparison figure to %s", target)
    return target


def plot_model_comparison(
    eval_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Compare YOLO test metrics across Random Split vs Video-Level Split."""
    metric_cols = [
        ("mAP50", "mAP@50"),
        ("mAP50_95", "mAP@50-95"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1_score", "F1-Score"),
    ]
    labels = eval_df["experiment_label"].tolist()
    x = np.arange(len(metric_cols))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#e6550d", "#3182bd"]

    for idx, lbl in enumerate(labels):
        row = eval_df[eval_df["experiment_label"] == lbl].iloc[0]
        vals = [float(row[col[0]]) for col in metric_cols]
        offset = (idx - (len(labels) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width, label=lbl, color=colors[idx % len(colors)])
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in metric_cols])
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.12)
    ax.set_title("Model Evaluation Comparison (Random Split vs. Leakage-Corrected Video Split)", fontweight="bold")
    ax.legend(title="Experiment")

    plt.tight_layout()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved model comparison figure to %s", target)
    return target


def plot_dataset_distribution(
    dataset_stats: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Plot split image/box counts and per-class instance distribution."""
    splits_info = dataset_stats.get("splits", {})
    split_names = ["train", "val", "test"]
    img_counts = [splits_info.get(s, {}).get("num_images", 0) for s in split_names]
    box_counts = [splits_info.get(s, {}).get("num_boxes", 0) for s in split_names]

    class_names = sorted(
        {
            cname
            for s in split_names
            for cname in splits_info.get(s, {}).get("class_counts", {}).keys()
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    x = np.arange(len(split_names))
    w = 0.35
    ax1.bar(x - w / 2, img_counts, w, label="Images", color="#4c72b0")
    ax1.bar(x + w / 2, box_counts, w, label="Bounding Boxes", color="#55a868")
    ax1.set_xticks(x)
    ax1.set_xticklabels([s.upper() for s in split_names])
    ax1.set_title("Images & Bounding Boxes per Split", fontweight="bold")
    ax1.set_ylabel("Count")
    ax1.legend()

    if class_names:
        cx = np.arange(len(class_names))
        cw = 0.25
        split_colors = ["#4c72b0", "#dd8452", "#55a868"]
        for i, s in enumerate(split_names):
            c_vals = [splits_info.get(s, {}).get("class_counts", {}).get(cn, 0) for cn in class_names]
            ax2.bar(cx + (i - 1) * cw, c_vals, cw, label=s, color=split_colors[i])
        ax2.set_xticks(cx)
        ax2.set_xticklabels(class_names)
        ax2.set_title("Class Instance Distribution Across Splits", fontweight="bold")
        ax2.set_ylabel("Bounding Box Count")
        ax2.legend(title="Split")

    plt.tight_layout()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved dataset distribution figure to %s", target)
    return target
