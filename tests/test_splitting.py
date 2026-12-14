"""Tests for random frame-level split vs leakage-free video-level split."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.splitting.dataset_split import (
    compare_split_strategies,
    measure_split_leakage,
    random_frame_split,
    video_level_split,
)


def _make_dummy_frames(tmp_path: Path, n_videos: int = 6, frames_per_video: int = 10) -> pd.DataFrame:
    rows = []
    for v in range(n_videos):
        vid = f"vid_{v:02d}"
        base_color = (30 + v * 30, 80, 160 - v * 15)
        for f in range(frames_per_video):
            p = tmp_path / f"{vid}_f{f:03d}.jpg"
            arr = np.full((64, 64, 3), base_color, dtype=np.uint8)
            arr[10:25, 5 + f * 3 : 20 + f * 3] = (240, 240, 240)
            Image.fromarray(arr).save(p)
            rows.append(
                {
                    "video_id": vid,
                    "frame_id": f,
                    "timestamp": float(f),
                    "filename": p.name,
                    "filepath": str(p),
                }
            )
    return pd.DataFrame(rows)


def test_video_level_split_has_zero_source_overlap(tmp_path: Path):
    df = _make_dummy_frames(tmp_path, n_videos=8, frames_per_video=6)
    split_df = video_level_split(df, seed=42)

    train_v = set(split_df.loc[split_df["split"] == "train", "video_id"])
    val_v = set(split_df.loc[split_df["split"] == "val", "video_id"])
    test_v = set(split_df.loc[split_df["split"] == "test", "video_id"])

    assert len(train_v) >= 1 and len(val_v) >= 1 and len(test_v) >= 1
    assert (train_v & val_v) == set()
    assert (train_v & test_v) == set()
    assert (val_v & test_v) == set()

    metrics = measure_split_leakage(split_df, hamming_threshold=6)
    assert metrics["overlapping_videos_count"] == 0
    assert metrics["source_video_overlap_pct"] == 0.0


def test_random_frame_split_exhibits_video_leakage(tmp_path: Path):
    df = _make_dummy_frames(tmp_path, n_videos=4, frames_per_video=15)
    res = compare_split_strategies(df, output_dir=tmp_path / "splits", seed=42)

    rand_m = res["random_metrics"]
    vid_m = res["video_metrics"]

    assert rand_m["overlapping_videos_count"] > 0
    assert rand_m["source_video_overlap_pct"] > 0.0
    assert vid_m["overlapping_videos_count"] == 0
    assert vid_m["source_video_overlap_pct"] == 0.0


def test_video_level_split_too_few_videos_raises(tmp_path: Path):
    df = _make_dummy_frames(tmp_path, n_videos=2, frames_per_video=5)
    with pytest.raises(ValueError, match="at least 3 distinct videos"):
        video_level_split(df)


def test_video_level_split_three_videos_edge_case(tmp_path: Path):
    df = _make_dummy_frames(tmp_path, n_videos=3, frames_per_video=5)
    split_df = video_level_split(df, seed=42)
    assert set(split_df["split"].unique()) == {"train", "val", "test"}


def test_random_split_deterministic_seed(tmp_path: Path):
    df = _make_dummy_frames(tmp_path, n_videos=4, frames_per_video=8)
    s1 = random_frame_split(df, seed=123)
    s2 = random_frame_split(df, seed=123)
    assert s1["split"].tolist() == s2["split"].tolist()
