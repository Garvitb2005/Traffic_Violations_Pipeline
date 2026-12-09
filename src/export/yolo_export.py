"""Automated YOLO-format dataset exporter with leakage safeguards and manifest tracking."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.annotation.annotation_validation import validate_annotations, validate_yolo_label_file
from src.utils.config import load_classes, load_config, resolve_path
from src.utils.logger import get_logger
from src.utils.versioning import create_manifest

logger = get_logger(__name__)


def _check_split_leakage(split_df: pd.DataFrame) -> dict[str, Any]:
    """Verify whether any source video_id appears in more than one split."""
    split_videos: dict[str, set[str]] = {}
    for split_name in ("train", "val", "test"):
        split_videos[split_name] = set(split_df.loc[split_df["split"] == split_name, "video_id"].astype(str))

    overlaps = sorted(
        (split_videos["train"] & split_videos["val"])
        | (split_videos["train"] & split_videos["test"])
        | (split_videos["val"] & split_videos["test"])
    )
    return {
        "has_video_leakage": len(overlaps) > 0,
        "overlapping_videos": overlaps,
    }


def export_yolo_dataset(
    split_df: pd.DataFrame,
    labels_dir: str | Path,
    export_dir: str | Path,
    *,
    classes_config: str | Path | None = None,
    enforce_no_video_leakage: bool = True,
    allow_empty_labels: bool = True,
    min_box_area_norm: float = 0.0001,
    dataset_version: str = "v1.0.0",
    dataset_source: str = "unknown",
    annotation_version: str = "v1.0.0",
    sampling_interval_sec: float | None = None,
    split_seed: int = 42,
    experiment_id: str = "yolo_export",
    clean_existing: bool = True,
) -> dict[str, Any]:
    """Export split frames and YOLO labels into Ultralytics directory layout.

    Args:
        split_df: DataFrame containing at least 'video_id', 'filepath', 'split'.
        labels_dir: Directory holding source YOLO .txt files named by image stem.
        export_dir: Target YOLO dataset root directory.
        enforce_no_video_leakage: Raise ValueError if any video_id spans multiple splits.
    """
    required_cols = {"video_id", "filepath", "split"}
    missing_cols = required_cols - set(split_df.columns)
    if missing_cols:
        raise KeyError(f"split_df missing required columns: {sorted(missing_cols)}")

    leak_info = _check_split_leakage(split_df)
    if enforce_no_video_leakage and leak_info["has_video_leakage"]:
        raise ValueError(
            "Train-test leakage detected during YOLO export! Overlapping video_ids across splits: "
            f"{leak_info['overlapping_videos']}. Use video-level splitting or set enforce_no_video_leakage=False "
            "explicitly for leakage ablation experiments."
        )

    cls_info = load_classes(classes_config)
    class_map: dict[int, str] = cls_info["classes"]
    valid_ids = set(class_map.keys())

    # Validate source images and annotations before exporting
    ann_check = validate_annotations(
        frames_df=split_df,
        labels_dir=labels_dir,
        classes_config=classes_config,
        allow_empty_labels=allow_empty_labels,
        min_box_area_norm=min_box_area_norm,
    )
    if not ann_check["summary"]["dataset_ready_for_export"]:
        raise ValueError(
            f"Annotation validation failed prior to export: {ann_check['summary']}"
        )

    out_root = Path(export_dir)
    if clean_existing and out_root.exists():
        shutil.rmtree(out_root)

    for split_name in ("train", "val", "test"):
        (out_root / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    src_labels_root = Path(labels_dir)
    split_stats: dict[str, dict[str, Any]] = {}

    for split_name in ("train", "val", "test"):
        sub = split_df[split_df["split"] == split_name]
        box_count = 0
        per_class: dict[str, int] = {name: 0 for name in class_map.values()}

        for _, row in sub.iterrows():
            src_img = Path(str(row["filepath"]))
            src_lbl = src_labels_root / f"{src_img.stem}.txt"

            dst_img = out_root / "images" / split_name / src_img.name
            dst_lbl = out_root / "labels" / split_name / f"{src_img.stem}.txt"

            shutil.copy2(src_img, dst_img)
            # Re-verify and write normalized clean lines
            lbl_res = validate_yolo_label_file(
                src_lbl,
                valid_class_ids=valid_ids,
                allow_empty=allow_empty_labels,
                min_box_area_norm=min_box_area_norm,
            )
            if not lbl_res["valid"]:
                raise ValueError(f"Invalid label file {src_lbl}: {lbl_res['errors']}")

            shutil.copy2(src_lbl, dst_lbl)
            box_count += lbl_res["num_boxes"]
            for cid, cnt in lbl_res["class_counts"].items():
                cname = class_map[cid]
                per_class[cname] = per_class.get(cname, 0) + cnt

        split_stats[split_name] = {
            "num_images": len(sub),
            "num_videos": int(sub["video_id"].nunique()),
            "num_boxes": box_count,
            "class_counts": per_class,
        }

    # Write Ultralytics data.yaml
    data_yaml = {
        "path": str(out_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(class_map),
        "names": {int(k): str(v) for k, v in sorted(class_map.items())},
    }
    yaml_path = out_root / "data.yaml"
    with yaml_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data_yaml, fh, sort_keys=False)

    # Save export statistics and dataset manifest
    stats_payload = {
        "export_dir": str(out_root.resolve()),
        "data_yaml": str(yaml_path.resolve()),
        "leakage_check": leak_info,
        "splits": split_stats,
        "total_images": len(split_df),
        "total_boxes": sum(s["num_boxes"] for s in split_stats.values()),
    }
    with (out_root / "dataset_stats.json").open("w", encoding="utf-8") as fh:
        json.dump(stats_payload, fh, indent=2)

    strategy = str(split_df["split_strategy"].iloc[0]) if "split_strategy" in split_df.columns and len(split_df) else "unknown"
    manifest_path = create_manifest(
        out_root / "dataset_manifest.json",
        experiment_id=experiment_id,
        dataset_version=dataset_version,
        dataset_source=dataset_source,
        sampling_interval_sec=sampling_interval_sec,
        annotation_version=annotation_version,
        split_seed=split_seed,
        split_strategy=strategy,
        extra={"dataset_stats": stats_payload},
    )

    logger.info(
        "Exported YOLO dataset to %s (train=%d, val=%d, test=%d images; %d total boxes)",
        out_root,
        split_stats["train"]["num_images"],
        split_stats["val"]["num_images"],
        split_stats["test"]["num_images"],
        stats_payload["total_boxes"],
    )

    return {
        "export_dir": str(out_root),
        "data_yaml": str(yaml_path),
        "manifest_path": str(manifest_path),
        "stats": stats_payload,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export split dataset to Ultralytics YOLO format.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    parser.add_argument("--split-csv", type=str, required=True, help="CSV with 'split' column.")
    parser.add_argument("--labels-dir", type=str, default=None, help="Directory with YOLO .txt files.")
    parser.add_argument("--export-dir", type=str, default=None, help="Target YOLO dataset directory.")
    parser.add_argument("--allow-leakage", action="store_true", help="Allow cross-split video overlap (Experiment A).")
    parser.add_argument("--experiment-id", type=str, default="yolo_export", help="Experiment identifier.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths_cfg = cfg.get("paths", {})
    ann_cfg = cfg.get("annotation", {})
    ver_cfg = cfg.get("versioning", {})
    split_cfg = cfg.get("splitting", {})

    split_df = pd.read_csv(resolve_path(args.split_csv))
    labels_dir = resolve_path(args.labels_dir or paths_cfg.get("annotations_dir", "data/annotations"))
    export_dir = resolve_path(args.export_dir or paths_cfg.get("yolo_dataset_dir", "data/yolo_dataset"))
    classes_cfg = resolve_path(paths_cfg.get("classes_config", "configs/classes.yaml"))

    export_yolo_dataset(
        split_df=split_df,
        labels_dir=labels_dir,
        export_dir=export_dir,
        classes_config=classes_cfg,
        enforce_no_video_leakage=not args.allow_leakage,
        allow_empty_labels=bool(ann_cfg.get("allow_empty_labels", True)),
        min_box_area_norm=float(ann_cfg.get("min_box_area_norm", 0.0001)),
        dataset_version=str(ver_cfg.get("dataset_version", "v1.0.0")),
        dataset_source=str(ver_cfg.get("dataset_source", "unknown")),
        annotation_version=str(ver_cfg.get("annotation_version", "v1.0.0")),
        split_seed=int(split_cfg.get("seed", 42)),
        experiment_id=args.experiment_id,
    )


if __name__ == "__main__":
    main()
