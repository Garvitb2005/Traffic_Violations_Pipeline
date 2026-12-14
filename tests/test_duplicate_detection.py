"""Tests for perceptual hash duplicate detection and image preservation."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from src.preprocessing.duplicate_detection import compute_phash_hex, detect_duplicates, hamming_distance_hex


def _save_scene(path: Path, box_x: int, box_y: int) -> None:
    img = Image.new("RGB", (256, 256), color=(60, 60, 70))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 90, 256, 200], fill=(40, 40, 45))
    draw.rectangle([box_x, box_y, box_x + 50, box_y + 30], fill=(220, 60, 40))
    draw.rectangle([20, 20, 90, 60], fill=(200, 200, 200))
    img.save(path, format="PNG")


def test_phash_exact_vs_near_vs_distinct(tmp_path: Path):
    f1 = tmp_path / "v1_f0.png"
    f2 = tmp_path / "v1_f1.png"  # byte-identical copy
    f3 = tmp_path / "v1_f2.png"  # slight 1px shift -> near duplicate
    f4 = tmp_path / "v2_f0.png"  # very different scene

    _save_scene(f1, 40, 120)
    f2.write_bytes(f1.read_bytes())
    _save_scene(f3, 54, 120)

    # Distinct high-contrast checkerboard for f4
    arr = np.zeros((256, 256, 3), dtype=np.uint8)
    arr[::16, :, :] = 255
    arr[:, ::16, 1] = 255
    Image.fromarray(arr).save(f4)

    h1 = compute_phash_hex(f1)
    h2 = compute_phash_hex(f2)
    h3 = compute_phash_hex(f3)
    h4 = compute_phash_hex(f4)

    assert hamming_distance_hex(h1, h2) == 0
    assert hamming_distance_hex(h1, h3) <= 6
    assert hamming_distance_hex(h1, h4) > 10

    meta_csv = tmp_path / "meta.csv"
    pd.DataFrame(
        [
            {"video_id": "v1", "frame_id": 0, "timestamp": 0.0, "filename": f1.name, "filepath": str(f1)},
            {"video_id": "v1", "frame_id": 1, "timestamp": 0.5, "filename": f2.name, "filepath": str(f2)},
            {"video_id": "v1", "frame_id": 2, "timestamp": 1.0, "filename": f3.name, "filepath": str(f3)},
            {"video_id": "v2", "frame_id": 0, "timestamp": 0.0, "filename": f4.name, "filepath": str(f4)},
        ]
    ).to_csv(meta_csv, index=False)

    out_dir = tmp_path / "processed"
    filt_dir = tmp_path / "filtered"
    res = detect_duplicates(
        meta_csv,
        output_dir=out_dir,
        filtered_frames_dir=filt_dir,
        hamming_threshold=6,
        comparison_mode="pairwise",
    )

    s = res["summary"]
    assert s["total_frames"] == 4
    assert s["exact_duplicates"] == 1
    assert s["near_duplicates"] == 1
    assert s["redundant_frames"] == 2
    assert s["unique_frames"] == 2
    assert s["duplicate_ratio_pct"] == 50.0

    # Original files must NEVER be deleted
    assert f1.exists() and f2.exists() and f3.exists() and f4.exists()
    assert len(list(filt_dir.glob("*.png"))) == 2
