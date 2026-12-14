"""Random frame-level split vs leakage-free video-level split experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.preprocessing.duplicate_detection import compute_phash_hex, hamming_distance_hex
from src.utils.config import load_config, resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    total = train_ratio + val_ratio + test_ratio
    if not np.isclose(total, 1.0, atol=1e-4):
        raise ValueError(f"Split ratios must sum to 1.0, got {total:.4f}")
    if min(train_ratio, val_ratio, test_ratio) <= 0:
        raise ValueError("All split ratios (train, val, test) must be > 0.")


def _allocate_counts(n_items: int, train_ratio: float, val_ratio: float, test_ratio: float) -> tuple[int, int, int]:
    """Allocate integer counts guaranteeing at least 1 item per split when n_items >= 3."""
    if n_items < 3:
        raise ValueError(
            f"Need at least 3 items (videos or frames) to create non-empty train/val/test splits; got {n_items}."
        )

    n_val = max(1, int(round(n_items * val_ratio)))
    n_test = max(1, int(round(n_items * test_ratio)))
    n_train = n_items - n_val - n_test

    # Adjust if rounding squeezed train below 1
    while n_train < 1:
        if n_val >= n_test and n_val > 1:
            n_val -= 1
        elif n_test > 1:
            n_test -= 1
        n_train = n_items - n_val - n_test

    return n_train, n_val, n_test


def random_frame_split(
    frames_df: pd.DataFrame,
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Experiment A (INCORRECT for video data): Randomly split individual frames across partitions."""
    _validate_ratios(train_ratio, val_ratio, test_ratio)
    if len(frames_df) < 3:
        raise ValueError(f"Need at least 3 frames to split; got {len(frames_df)}")

    df = frames_df.copy().reset_index(drop=True)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(df))

    n_train, n_val, _ = _allocate_counts(len(df), train_ratio, val_ratio, test_ratio)
    split_labels = np.empty(len(df), dtype=object)
    split_labels[perm[:n_train]] = "train"
    split_labels[perm[n_train : n_train + n_val]] = "val"
    split_labels[perm[n_train + n_val :]] = "test"

    df["split"] = split_labels
    df["split_strategy"] = "random_frame"
    return df


def video_level_split(
    frames_df: pd.DataFrame,
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Experiment B (CORRECT): Split by source video_id so no video spans multiple splits."""
    _validate_ratios(train_ratio, val_ratio, test_ratio)
    if "video_id" not in frames_df.columns:
        raise KeyError("DataFrame must contain 'video_id' column for video-level splitting.")

    df = frames_df.copy().reset_index(drop=True)
    unique_videos = sorted(df["video_id"].astype(str).unique().tolist())
    n_videos = len(unique_videos)

    if n_videos < 3:
        raise ValueError(
            f"Video-level 3-way split requires at least 3 distinct videos, found {n_videos}: {unique_videos}. "
            "Add more source videos or combine clips before splitting."
        )

    rng = np.random.default_rng(seed)
    shuffled_videos = [unique_videos[i] for i in rng.permutation(n_videos)]

    n_train_v, n_val_v, n_test_v = _allocate_counts(n_videos, train_ratio, val_ratio, test_ratio)
    if n_videos < 6:
        logger.warning(
            "Small video count (%d): adjusted video allocation to train=%d, val=%d, test=%d "
            "(differs slightly from nominal %.2f/%.2f/%.2f ratios to keep all splits non-empty).",
            n_videos,
            n_train_v,
            n_val_v,
            n_test_v,
            train_ratio,
            val_ratio,
            test_ratio,
        )

    video_to_split: dict[str, str] = {}
    for vid in shuffled_videos[:n_train_v]:
        video_to_split[vid] = "train"
    for vid in shuffled_videos[n_train_v : n_train_v + n_val_v]:
        video_to_split[vid] = "val"
    for vid in shuffled_videos[n_train_v + n_val_v :]:
        video_to_split[vid] = "test"

    df["split"] = df["video_id"].astype(str).map(video_to_split)
    df["split_strategy"] = "video_level"
    return df


def _ensure_phashes(df: pd.DataFrame, hash_size: int = 8) -> pd.DataFrame:
    if "phash" in df.columns and df["phash"].notna().all():
        return df
    out = df.copy()
    out["phash"] = [compute_phash_hex(p, hash_size=hash_size) for p in out["filepath"]]
    return out


def measure_split_leakage(
    split_df: pd.DataFrame,
    *,
    hamming_threshold: int = 6,
    hash_size: int = 8,
) -> dict[str, Any]:
    """Quantify source-video overlap and cross-split near-duplicate contamination."""
    df = _ensure_phashes(split_df, hash_size=hash_size)

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]

    train_vids = set(train_df["video_id"].astype(str))
    val_vids = set(val_df["video_id"].astype(str))
    test_vids = set(test_df["video_id"].astype(str))
    all_vids = train_vids | val_vids | test_vids

    train_val_overlap = sorted(train_vids & val_vids)
    train_test_overlap = sorted(train_vids & test_vids)
    val_test_overlap = sorted(val_vids & test_vids)
    overlapping_videos = sorted(
        (train_vids & val_vids) | (train_vids & test_vids) | (val_vids & test_vids)
    )

    train_hashes = train_df["phash"].astype(str).tolist()

    def _count_contaminated(eval_df: pd.DataFrame) -> tuple[int, list[int]]:
        contaminated = 0
        min_dists: list[int] = []
        for h_eval in eval_df["phash"].astype(str):
            if not train_hashes:
                min_dists.append(64)
                continue
            d_min = min(hamming_distance_hex(h_eval, h_tr) for h_tr in train_hashes)
            min_dists.append(d_min)
            if d_min <= hamming_threshold:
                contaminated += 1
        return contaminated, min_dists

    val_contam, val_min_dists = _count_contaminated(val_df)
    test_contam, test_min_dists = _count_contaminated(test_df)
    eval_total = len(val_df) + len(test_df)
    total_contam = val_contam + test_contam

    val_contam_pct = round((val_contam / len(val_df)) * 100.0, 2) if len(val_df) > 0 else 0.0
    test_contam_pct = round((test_contam / len(test_df)) * 100.0, 2) if len(test_df) > 0 else 0.0
    overall_contam_pct = round((total_contam / eval_total) * 100.0, 2) if eval_total > 0 else 0.0
    vid_overlap_pct = round((len(overlapping_videos) / len(all_vids)) * 100.0, 2) if all_vids else 0.0

    # Also measure cross-split duplicate group leakage if group_id exists
    cross_split_groups = 0
    total_groups = 0
    if "group_id" in df.columns:
        total_groups = int(df["group_id"].nunique())
        grp_splits = df.groupby("group_id")["split"].nunique()
        cross_split_groups = int((grp_splits > 1).sum())

    return {
        "strategy": str(df["split_strategy"].iloc[0]) if "split_strategy" in df.columns and len(df) else "unknown",
        "total_frames": len(df),
        "train_frames": len(train_df),
        "val_frames": len(val_df),
        "test_frames": len(test_df),
        "total_videos": len(all_vids),
        "train_videos": len(train_vids),
        "val_videos": len(val_vids),
        "test_videos": len(test_vids),
        "overlapping_videos_count": len(overlapping_videos),
        "source_video_overlap_pct": vid_overlap_pct,
        "train_val_video_overlap": len(train_val_overlap),
        "train_test_video_overlap": len(train_test_overlap),
        "val_test_video_overlap": len(val_test_overlap),
        "val_contaminated_frames": val_contam,
        "val_contamination_pct": val_contam_pct,
        "test_contaminated_frames": test_contam,
        "test_contamination_pct": test_contam_pct,
        "overall_cross_split_contamination_pct": overall_contam_pct,
        "mean_min_hamming_val_to_train": round(float(np.mean(val_min_dists)), 2) if val_min_dists else None,
        "mean_min_hamming_test_to_train": round(float(np.mean(test_min_dists)), 2) if test_min_dists else None,
        "cross_split_duplicate_groups": cross_split_groups,
        "total_duplicate_groups": total_groups,
        "hamming_threshold": hamming_threshold,
    }


def compare_split_strategies(
    frames_df: pd.DataFrame,
    output_dir: str | Path,
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    hamming_threshold: int = 6,
    hash_size: int = 8,
) -> dict[str, Any]:
    """Run Experiment A (random frame split) vs Experiment B (video-level split) and log leakage metrics."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    df_hashed = _ensure_phashes(frames_df, hash_size=hash_size)

    random_df = random_frame_split(
        df_hashed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    video_df = video_level_split(
        df_hashed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    random_metrics = measure_split_leakage(random_df, hamming_threshold=hamming_threshold, hash_size=hash_size)
    video_metrics = measure_split_leakage(video_df, hamming_threshold=hamming_threshold, hash_size=hash_size)

    random_df.to_csv(out / "split_random_frame.csv", index=False)
    video_df.to_csv(out / "split_video_level.csv", index=False)

    comparison_df = pd.DataFrame([random_metrics, video_metrics])
    comparison_df.to_csv(out / "split_leakage_comparison.csv", index=False)
    with (out / "split_leakage_comparison.json").open("w", encoding="utf-8") as fh:
        json.dump({"random_frame": random_metrics, "video_level": video_metrics}, fh, indent=2)

    logger.info(
        "Split Comparison | Random: video_overlap=%.1f%%, test_contam=%.1f%% | Video-level: video_overlap=%.1f%%, test_contam=%.1f%%",
        random_metrics["source_video_overlap_pct"],
        random_metrics["test_contamination_pct"],
        video_metrics["source_video_overlap_pct"],
        video_metrics["test_contamination_pct"],
    )

    return {
        "random_df": random_df,
        "video_df": video_df,
        "random_metrics": random_metrics,
        "video_metrics": video_metrics,
        "comparison_df": comparison_df,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Random vs Video-Level dataset split leakage experiment.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--metadata", type=str, required=True, help="Frames metadata or duplicate report CSV.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for split CSVs and comparison metrics.")
    parser.add_argument("--seed", type=int, default=None, help="Deterministic random seed.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    split_cfg = cfg.get("splitting", {})
    dup_cfg = cfg.get("duplicate_detection", {})
    ratios = split_cfg.get("ratios", {"train": 0.70, "val": 0.15, "test": 0.15})

    df = pd.read_csv(resolve_path(args.metadata))
    out_dir = resolve_path(args.output_dir or "data/processed/splits")

    compare_split_strategies(
        df,
        output_dir=out_dir,
        train_ratio=float(ratios.get("train", 0.70)),
        val_ratio=float(ratios.get("val", 0.15)),
        test_ratio=float(ratios.get("test", 0.15)),
        seed=args.seed if args.seed is not None else int(split_cfg.get("seed", 42)),
        hamming_threshold=int(dup_cfg.get("hamming_threshold", 6)),
        hash_size=int(dup_cfg.get("hash_size", 8)),
    )


if __name__ == "__main__":
    main()
