"""Pre-training verification script for exported YOLO datasets."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from src.annotation.annotation_validation import validate_yolo_label_file
from src.utils.config import resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def validate_yolo_dataset(dataset_dir: str | Path) -> dict[str, Any]:
    """Verify folder structure, data.yaml, image-label pairing, and split disjointness."""
    root = Path(dataset_dir)
    errors: list[str] = []

    yaml_path = root / "data.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"Missing data.yaml in YOLO dataset: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as fh:
        data_cfg = yaml.safe_load(fh) or {}

    names = data_cfg.get("names", {})
    if isinstance(names, list):
        valid_ids = set(range(len(names)))
    elif isinstance(names, dict):
        valid_ids = {int(k) for k in names.keys()}
    else:
        valid_ids = set()
        errors.append("Invalid 'names' field in data.yaml")

    split_stems: dict[str, set[str]] = {}
    split_counts: dict[str, dict[str, int]] = {}

    for split_name in ("train", "val", "test"):
        img_dir = root / "images" / split_name
        lbl_dir = root / "labels" / split_name
        if not img_dir.exists() or not lbl_dir.exists():
            errors.append(f"Missing images/{split_name} or labels/{split_name}")
            continue

        images = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        stems = {p.stem for p in images}
        split_stems[split_name] = stems

        missing_labels = 0
        invalid_labels = 0
        boxes = 0

        for img_path in images:
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            res = validate_yolo_label_file(lbl_path, valid_class_ids=valid_ids, allow_empty=True)
            if not res["exists"]:
                missing_labels += 1
            elif not res["valid"]:
                invalid_labels += 1
            boxes += res["num_boxes"]

        if len(images) == 0:
            errors.append(f"Split '{split_name}' has 0 images.")
        if missing_labels > 0:
            errors.append(f"Split '{split_name}' has {missing_labels} images missing label files.")
        if invalid_labels > 0:
            errors.append(f"Split '{split_name}' has {invalid_labels} invalid label files.")

        split_counts[split_name] = {
            "images": len(images),
            "boxes": boxes,
            "missing_labels": missing_labels,
            "invalid_labels": invalid_labels,
        }

    # Check filename stem overlap across splits
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = split_stems.get(a, set()) & split_stems.get(b, set())
        if overlap:
            errors.append(f"Image stem overlap between {a} and {b}: {len(overlap)} files")

    ok = len(errors) == 0
    result = {
        "valid": ok,
        "dataset_dir": str(root),
        "splits": split_counts,
        "errors": errors,
    }
    if ok:
        logger.info("YOLO dataset validation PASSED for %s", root)
    else:
        logger.error("YOLO dataset validation FAILED for %s: %s", root, errors)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate an exported YOLO dataset prior to training.")
    parser.add_argument("--dataset-dir", type=str, required=True, help="Path to YOLO dataset root.")
    args = parser.parse_args()

    res = validate_yolo_dataset(resolve_path(args.dataset_dir))
    print(res)
    if not res["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
