"""Validate YOLO bounding box annotations, class IDs, image dimensions, and missing/empty labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

from src.utils.config import load_classes, load_config, resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def bbox_xyxy_to_yolo(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    img_width: int,
    img_height: int,
) -> tuple[float, float, float, float]:
    """Convert pixel [xmin, ymin, xmax, ymax] box to normalized YOLO (xc, yc, w, h)."""
    if img_width <= 0 or img_height <= 0:
        raise ValueError(f"Invalid image dimensions: {img_width}x{img_height}")
    if xmax <= xmin or ymax <= ymin:
        raise ValueError(f"Invalid box coordinates: ({xmin}, {ymin}, {xmax}, {ymax})")

    xc = ((xmin + xmax) / 2.0) / img_width
    yc = ((ymin + ymax) / 2.0) / img_height
    w = (xmax - xmin) / img_width
    h = (ymax - ymin) / img_height
    return round(xc, 6), round(yc, 6), round(w, 6), round(h, 6)


def bbox_xywh_to_yolo(
    left: float,
    top: float,
    width: float,
    height: float,
    img_width: int,
    img_height: int,
) -> tuple[float, float, float, float]:
    """Convert pixel [left, top, width, height] box to normalized YOLO (xc, yc, w, h)."""
    return bbox_xyxy_to_yolo(left, top, left + width, top + height, img_width, img_height)


def validate_yolo_label_file(
    label_path: str | Path,
    valid_class_ids: set[int],
    *,
    allow_empty: bool = True,
    min_box_area_norm: float = 0.0001,
) -> dict[str, Any]:
    """Validate syntax, class IDs, and normalized bounds of a single YOLO .txt file."""
    path = Path(label_path)
    errors: list[str] = []
    class_counts: dict[int, int] = {}

    if not path.exists():
        return {
            "exists": False,
            "is_empty": False,
            "num_boxes": 0,
            "valid": False,
            "errors": ["missing_label_file"],
            "class_counts": class_counts,
        }

    content = path.read_text(encoding="utf-8").strip()
    if not content:
        if not allow_empty:
            errors.append("empty_label_file_not_allowed")
        return {
            "exists": True,
            "is_empty": True,
            "num_boxes": 0,
            "valid": len(errors) == 0,
            "errors": errors,
            "class_counts": class_counts,
        }

    num_boxes = 0
    for line_no, raw_line in enumerate(content.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"line {line_no}: expected 5 fields, got {len(parts)}")
            continue

        try:
            cls_id = int(parts[0])
            xc, yc, w, h = (float(v) for v in parts[1:5])
        except ValueError:
            errors.append(f"line {line_no}: non-numeric token in '{line}'")
            continue

        if cls_id not in valid_class_ids:
            errors.append(f"line {line_no}: unknown class_id {cls_id}")

        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0):
            errors.append(f"line {line_no}: center ({xc}, {yc}) out of [0, 1]")

        if not (0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            errors.append(f"line {line_no}: width/height ({w}, {h}) out of (0, 1]")

        # Check box corners don't exceed normalized frame by large margin
        if (xc - w / 2.0) < -0.01 or (xc + w / 2.0) > 1.01 or (yc - h / 2.0) < -0.01 or (yc + h / 2.0) > 1.01:
            errors.append(f"line {line_no}: box extends outside normalized [0, 1] image bounds")

        if (w * h) < min_box_area_norm:
            errors.append(f"line {line_no}: degenerate box area {w * h:.6f} < {min_box_area_norm}")

        class_counts[cls_id] = class_counts.get(cls_id, 0) + 1
        num_boxes += 1

    return {
        "exists": True,
        "is_empty": num_boxes == 0,
        "num_boxes": num_boxes,
        "valid": len(errors) == 0,
        "errors": errors,
        "class_counts": class_counts,
    }


def validate_annotations(
    frames_df: pd.DataFrame,
    labels_dir: str | Path,
    *,
    classes_config: str | Path | None = None,
    allow_empty_labels: bool = True,
    min_box_area_norm: float = 0.0001,
    output_report_json: str | Path | None = None,
) -> dict[str, Any]:
    """Cross-validate extracted frames against YOLO annotation files."""
    cls_info = load_classes(classes_config)
    class_map: dict[int, str] = cls_info["classes"]
    valid_ids = set(class_map.keys())
    lbl_root = Path(labels_dir)

    records: list[dict[str, Any]] = []
    aggregate_class_counts: dict[str, int] = {name: 0 for name in class_map.values()}
    missing_label_files = 0
    empty_label_files = 0
    invalid_label_files = 0
    invalid_images = 0
    total_boxes = 0

    for _, row in frames_df.iterrows():
        img_path = Path(str(row["filepath"]))
        stem = img_path.stem
        label_path = lbl_root / f"{stem}.txt"

        img_ok = True
        img_w, img_h = 0, 0
        img_err = ""
        if not img_path.exists():
            img_ok = False
            img_err = "missing_image"
        else:
            try:
                with Image.open(img_path) as im:
                    img_w, img_h = im.size
                if img_w <= 0 or img_h <= 0:
                    img_ok = False
                    img_err = "zero_image_dimensions"
            except Exception as exc:
                img_ok = False
                img_err = f"corrupt_image: {exc}"

        if not img_ok:
            invalid_images += 1

        lbl_res = validate_yolo_label_file(
            label_path,
            valid_class_ids=valid_ids,
            allow_empty=allow_empty_labels,
            min_box_area_norm=min_box_area_norm,
        )

        if not lbl_res["exists"]:
            missing_label_files += 1
        elif lbl_res["is_empty"]:
            empty_label_files += 1

        if not lbl_res["valid"] and lbl_res["exists"]:
            invalid_label_files += 1

        total_boxes += lbl_res["num_boxes"]
        for cid, cnt in lbl_res["class_counts"].items():
            cname = class_map.get(cid, f"class_{cid}")
            aggregate_class_counts[cname] = aggregate_class_counts.get(cname, 0) + cnt

        all_errors = ([] if img_ok else [img_err]) + lbl_res["errors"]
        records.append(
            {
                "filename": img_path.name,
                "filepath": str(img_path),
                "label_path": str(label_path),
                "image_valid": img_ok,
                "width": img_w,
                "height": img_h,
                "label_exists": lbl_res["exists"],
                "label_empty": lbl_res["is_empty"],
                "num_boxes": lbl_res["num_boxes"],
                "valid": img_ok and lbl_res["valid"],
                "errors": "; ".join(all_errors),
            }
        )

    is_dataset_valid = (
        missing_label_files == 0
        and invalid_label_files == 0
        and invalid_images == 0
    )

    report = {
        "total_images_checked": len(frames_df),
        "valid_pairs": sum(1 for r in records if r["valid"]),
        "invalid_images": invalid_images,
        "missing_label_files": missing_label_files,
        "empty_label_files": empty_label_files,
        "invalid_label_files": invalid_label_files,
        "total_bounding_boxes": total_boxes,
        "class_distribution": aggregate_class_counts,
        "dataset_ready_for_export": is_dataset_valid,
    }

    if output_report_json:
        target = Path(output_report_json)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)

    logger.info(
        "Annotation validation: checked=%d, valid=%d, missing=%d, invalid_labels=%d, boxes=%d",
        report["total_images_checked"],
        report["valid_pairs"],
        missing_label_files,
        invalid_label_files,
        total_boxes,
    )

    return {"summary": report, "details_df": pd.DataFrame(records)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate YOLO annotations against extracted frames.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    parser.add_argument("--metadata", type=str, required=True, help="Metadata CSV listing frames.")
    parser.add_argument("--labels-dir", type=str, default=None, help="Directory containing YOLO .txt labels.")
    parser.add_argument("--report-json", type=str, default=None, help="Output JSON report path.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ann_cfg = cfg.get("annotation", {})
    paths_cfg = cfg.get("paths", {})

    df = pd.read_csv(resolve_path(args.metadata))
    labels_dir = resolve_path(args.labels_dir or paths_cfg.get("annotations_dir", "data/annotations"))
    classes_cfg = resolve_path(paths_cfg.get("classes_config", "configs/classes.yaml"))

    validate_annotations(
        frames_df=df,
        labels_dir=labels_dir,
        classes_config=classes_cfg,
        allow_empty_labels=bool(ann_cfg.get("allow_empty_labels", True)),
        min_box_area_norm=float(ann_cfg.get("min_box_area_norm", 0.0001)),
        output_report_json=resolve_path(args.report_json) if args.report_json else None,
    )


if __name__ == "__main__":
    main()
