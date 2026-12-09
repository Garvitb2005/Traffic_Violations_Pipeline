"""Image integrity and quality validation for extracted video frames."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def validate_single_image(image_path: str | Path, min_std_threshold: float = 2.0) -> dict[str, Any]:
    """Validate that an image is readable, non-empty, and non-uniform."""
    path = Path(image_path)
    if not path.exists() or not path.is_file():
        return {"valid": False, "reason": "missing_file", "width": 0, "height": 0, "std_intensity": 0.0}

    img = cv2.imread(str(path))
    if img is None or img.size == 0:
        return {"valid": False, "reason": "unreadable_or_corrupt", "width": 0, "height": 0, "std_intensity": 0.0}

    h, w = img.shape[:2]
    std_val = float(np.std(img))
    if std_val < min_std_threshold:
        return {
            "valid": False,
            "reason": "uniform_blank_frame",
            "width": w,
            "height": h,
            "std_intensity": round(std_val, 3),
        }

    return {
        "valid": True,
        "reason": "ok",
        "width": w,
        "height": h,
        "std_intensity": round(std_val, 3),
    }


def validate_extracted_images(
    metadata_csv: str | Path,
    *,
    output_csv: str | Path | None = None,
    min_std_threshold: float = 2.0,
) -> pd.DataFrame:
    """Validate all frames listed in a frame extraction metadata CSV."""
    df = pd.read_csv(metadata_csv)
    if df.empty:
        logger.warning("Metadata CSV %s is empty; nothing to validate.", metadata_csv)
        return df

    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        res = validate_single_image(row["filepath"], min_std_threshold=min_std_threshold)
        records.append({**row.to_dict(), **res})

    out_df = pd.DataFrame(records)
    valid_count = int(out_df["valid"].sum())
    invalid_count = len(out_df) - valid_count
    logger.info("Image validation complete: %d valid, %d invalid", valid_count, invalid_count)

    if output_csv:
        target = Path(output_csv)
        target.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(target, index=False)

    return out_df
