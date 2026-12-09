"""Dataset setup & ingestion utilities for UA-DETRAC and faculty traffic videos."""

from __future__ import annotations

import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2
import pandas as pd

from src.utils.config import load_classes, load_config, resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def validate_video_directory(videos_dir: str | Path) -> dict[str, Any]:
    """Inspect a directory of faculty-supplied videos (.mp4, .avi, .mov, .mkv)."""
    root = Path(videos_dir)
    if not root.exists():
        raise FileNotFoundError(f"Video directory not found: {root}")

    supported = {".mp4", ".avi", ".mov", ".mkv"}
    valid_videos: list[dict[str, Any]] = []
    invalid_videos: list[dict[str, Any]] = []

    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in supported:
            continue
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            invalid_videos.append({"path": str(path), "reason": "cv2.VideoCapture failed to open"})
            cap.release()
            continue
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        cap.release()
        valid_videos.append(
            {
                "path": str(path),
                "video_id": path.stem,
                "fps": round(fps, 3),
                "frame_count": frames,
                "resolution": f"{width}x{height}",
            }
        )

    return {
        "directory": str(root),
        "valid_count": len(valid_videos),
        "invalid_count": len(invalid_videos),
        "valid_videos": valid_videos,
        "invalid_videos": invalid_videos,
    }


def parse_ua_detrac_xml(
    xml_path: str | Path,
    image_width: int,
    image_height: int,
    class_mapping: dict[str, int],
) -> dict[int, list[str]]:
    """Parse one UA-DETRAC sequence XML file into per-frame YOLO label lines.

    UA-DETRAC XML stores <frame num="1"><target_list><target id="..."><box left="" top="" width="" height=""/>
    <attribute vehicle_type="car" .../></target></target_list></frame>.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    frame_labels: dict[int, list[str]] = {}

    for frame_elem in root.findall("frame"):
        frame_num = int(frame_elem.attrib["num"])
        lines: list[str] = []
        target_list = frame_elem.find("target_list")
        if target_list is None:
            frame_labels[frame_num] = lines
            continue

        for target in target_list.findall("target"):
            box = target.find("box")
            attr = target.find("attribute")
            if box is None or attr is None:
                continue

            raw_type = str(attr.attrib.get("vehicle_type", "car")).strip().lower()
            if raw_type not in class_mapping:
                continue
            cls_id = int(class_mapping[raw_type])

            left = float(box.attrib["left"])
            top = float(box.attrib["top"])
            w = float(box.attrib["width"])
            h = float(box.attrib["height"])

            x_center = (left + w / 2.0) / image_width
            y_center = (top + h / 2.0) / image_height
            w_norm = w / image_width
            h_norm = h / image_height

            # Clip to valid [0, 1] bounds
            x_center = min(max(x_center, 0.0), 1.0)
            y_center = min(max(y_center, 0.0), 1.0)
            w_norm = min(max(w_norm, 0.0), 1.0)
            h_norm = min(max(h_norm, 0.0), 1.0)

            if w_norm > 0 and h_norm > 0:
                lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}")

        frame_labels[frame_num] = lines
    return frame_labels


def ingest_ua_detrac(
    ua_detrac_dir: str | Path,
    output_frames_dir: str | Path,
    output_labels_dir: str | Path,
    *,
    sampling_interval_sec: float = 1.0,
    assumed_fps: float = 25.0,
    copy_images: bool = True,
    classes_config: str | Path | None = None,
) -> pd.DataFrame:
    """Ingest a user-supplied UA-DETRAC directory into the pipeline's standard CSV + YOLO label layout.

    Expected UA-DETRAC layout (standard benchmark or subset):
      <ua_detrac_dir>/
        MVI_Train/ or Insight-MVT_Annotation_Train/ (or sequence folders directly)
    """
    src_root = Path(ua_detrac_dir)
    if not src_root.exists():
        raise FileNotFoundError(
            f"UA-DETRAC directory not found at {src_root}. "
            "See docs/DATASET_ACQUISITION.md for manual download instructions."
        )

    out_frames = Path(output_frames_dir)
    out_labels = Path(output_labels_dir)
    out_frames.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    cls_cfg = load_classes(classes_config)
    mapping = {k.lower(): int(v) for k, v in cls_cfg.get("ua_detrac_mapping", {}).items()}

    # Locate XML annotations and sequence image folders
    xml_files = {p.stem: p for p in src_root.rglob("*.xml")}
    seq_dirs = [p for p in src_root.rglob("MVI_*") if p.is_dir()]
    if not seq_dirs:
        raise FileNotFoundError(
            f"No MVI_* image sequence directories found under {src_root}. "
            "Verify that UA-DETRAC frames were extracted."
        )

    frame_step = max(1, int(round(assumed_fps * sampling_interval_sec)))
    rows: list[dict[str, Any]] = []

    for seq_dir in sorted(seq_dirs):
        seq_id = seq_dir.name
        images = sorted(list(seq_dir.glob("*.jpg")) + list(seq_dir.glob("*.png")))
        if not images:
            continue

        sample_img = cv2.imread(str(images[0]))
        if sample_img is None:
            continue
        img_h, img_w = sample_img.shape[:2]

        xml_path = xml_files.get(seq_id)
        parsed_xml = (
            parse_ua_detrac_xml(xml_path, img_w, img_h, mapping)
            if xml_path is not None
            else {}
        )

        for idx, img_path in enumerate(images):
            # UA-DETRAC frames are 1-indexed (img00001.jpg -> frame 1)
            frame_num = idx + 1
            if (idx % frame_step) != 0:
                continue

            new_name = f"{seq_id}_f{frame_num:06d}{img_path.suffix.lower()}"
            dest_img = out_frames / new_name
            if copy_images:
                shutil.copy2(img_path, dest_img)

            if frame_num in parsed_xml:
                label_file = out_labels / f"{Path(new_name).stem}.txt"
                label_file.write_text("\n".join(parsed_xml[frame_num]) + ("\n" if parsed_xml[frame_num] else ""), encoding="utf-8")

            rows.append(
                {
                    "video_id": seq_id,
                    "frame_id": frame_num,
                    "timestamp": round(idx / assumed_fps, 3),
                    "filename": new_name,
                    "filepath": str(dest_img if copy_images else img_path),
                    "source_video": str(seq_dir),
                    "fps": assumed_fps,
                    "width": img_w,
                    "height": img_h,
                    "sampling_interval_sec": sampling_interval_sec,
                }
            )

    df = pd.DataFrame(rows)
    meta_csv = out_frames / f"ua_detrac_metadata_{str(sampling_interval_sec).replace('.', 'p')}s.csv"
    df.to_csv(meta_csv, index=False)
    logger.info("Ingested %d frames across %d UA-DETRAC sequences into %s", len(df), len(seq_dirs), meta_csv)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Setup and ingest UA-DETRAC or faculty traffic videos.")
    parser.add_argument("--mode", choices=["ua-detrac", "validate-videos"], required=True)
    parser.add_argument("--source-dir", type=str, required=True, help="Path to user-downloaded UA-DETRAC or video directory.")
    parser.add_argument("--interval", type=float, default=1.0, help="Sampling interval in seconds.")
    parser.add_argument("--config", type=str, default=None, help="Optional path to config.yaml.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = cfg.get("paths", {})

    if args.mode == "validate-videos":
        report = validate_video_directory(args.source_dir)
        logger.info("Video validation: %d valid, %d invalid", report["valid_count"], report["invalid_count"])
        print(report)
    elif args.mode == "ua-detrac":
        ingest_ua_detrac(
            ua_detrac_dir=args.source_dir,
            output_frames_dir=resolve_path(paths.get("extracted_dir", "data/extracted")) / "ua_detrac",
            output_labels_dir=resolve_path(paths.get("annotations_dir", "data/annotations")),
            sampling_interval_sec=args.interval,
            classes_config=resolve_path(paths.get("classes_config", "configs/classes.yaml")),
        )


if __name__ == "__main__":
    main()
