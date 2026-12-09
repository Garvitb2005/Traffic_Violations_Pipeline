"""Modular video frame extraction pipeline using OpenCV."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import pandas as pd

from src.utils.config import load_config, resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class VideoExtractionStats:
    """Summary statistics for a single processed video."""

    video_id: str
    source_path: str
    status: str
    fps: float
    total_frames: int
    duration_sec: float
    extracted_frames: int
    sampling_interval_sec: float
    error_message: str = ""


def _sanitize_video_id(video_path: Path, root_dir: Path | None = None) -> str:
    """Build a collision-free video identifier from relative path stem."""
    if root_dir is not None:
        try:
            rel = video_path.resolve().relative_to(root_dir.resolve())
            parts = list(rel.with_suffix("").parts)
            return "_".join(p.replace(" ", "_") for p in parts)
        except ValueError:
            pass
    return video_path.stem.replace(" ", "_")


def extract_frames_from_video(
    video_path: str | Path,
    output_dir: str | Path,
    sampling_interval_sec: float = 1.0,
    *,
    video_id: str | None = None,
    image_format: str = "jpg",
    jpeg_quality: int = 95,
    max_frames: int | None = None,
) -> tuple[list[dict[str, Any]], VideoExtractionStats]:
    """Extract frames from a single video at a fixed time interval.

    Args:
        video_path: Path to the input video (.mp4, .avi, .mov, .mkv).
        output_dir: Directory where extracted frame images are saved.
        sampling_interval_sec: Time gap in seconds between sampled frames (e.g. 0.5, 1.0, 2.0).
        video_id: Optional explicit identifier for the source video.
        image_format: Image extension ('jpg' or 'png').
        jpeg_quality: JPEG quality (1-100) to preserve visual detail.
        max_frames: Optional cap on number of saved frames per video.

    Returns:
        Tuple of (frame metadata rows, VideoExtractionStats).
    """
    if sampling_interval_sec <= 0:
        raise ValueError(f"sampling_interval_sec must be > 0, got {sampling_interval_sec}")

    src_path = Path(video_path)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    vid_id = video_id or _sanitize_video_id(src_path)

    if not src_path.exists() or not src_path.is_file():
        msg = f"Video file not found: {src_path}"
        logger.warning(msg)
        return [], VideoExtractionStats(
            video_id=vid_id,
            source_path=str(src_path),
            status="missing",
            fps=0.0,
            total_frames=0,
            duration_sec=0.0,
            extracted_frames=0,
            sampling_interval_sec=sampling_interval_sec,
            error_message=msg,
        )

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        msg = f"Failed to open video (corrupted or unsupported codec): {src_path}"
        logger.error(msg)
        cap.release()
        return [], VideoExtractionStats(
            video_id=vid_id,
            source_path=str(src_path),
            status="corrupted",
            fps=0.0,
            total_frames=0,
            duration_sec=0.0,
            extracted_frames=0,
            sampling_interval_sec=sampling_interval_sec,
            error_message=msg,
        )

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    if fps <= 0 or fps > 240:
        logger.warning("Invalid FPS (%s) reported for %s; falling back to 25.0 FPS.", fps, src_path.name)
        fps = 25.0

    frame_step = max(1, int(round(fps * sampling_interval_sec)))
    duration_sec = round(total_frames / fps, 3) if total_frames > 0 else 0.0

    rows: list[dict[str, Any]] = []
    frame_idx = 0
    saved_count = 0
    read_failures = 0

    encode_params = []
    ext = image_format.lower().lstrip(".")
    if ext in {"jpg", "jpeg"}:
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)]

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                # End of stream or unreadable frame
                if frame_idx == 0:
                    read_failures += 1
                break

            if frame is None or frame.size == 0:
                read_failures += 1
                frame_idx += 1
                continue

            if frame_idx % frame_step == 0:
                timestamp_sec = round(frame_idx / fps, 3)
                interval_tag = str(sampling_interval_sec).replace(".", "p")
                filename = f"{vid_id}_int{interval_tag}s_f{frame_idx:06d}.{ext}"
                save_file = out_path / filename

                ok = cv2.imwrite(str(save_file), frame, encode_params)
                if ok:
                    h, w = frame.shape[:2]
                    rows.append(
                        {
                            "video_id": vid_id,
                            "frame_id": frame_idx,
                            "timestamp": timestamp_sec,
                            "filename": filename,
                            "filepath": str(save_file),
                            "source_video": str(src_path),
                            "fps": round(fps, 3),
                            "width": int(w),
                            "height": int(h),
                            "sampling_interval_sec": sampling_interval_sec,
                        }
                    )
                    saved_count += 1
                    if max_frames is not None and saved_count >= max_frames:
                        break
                else:
                    logger.warning("cv2.imwrite failed for %s", save_file)

            frame_idx += 1
    finally:
        cap.release()

    if saved_count == 0 and read_failures > 0:
        status = "corrupted"
        err = f"No readable frames extracted from {src_path.name}"
        logger.error(err)
    else:
        status = "success"
        err = ""
        logger.info(
            "Extracted %d frames from %s (fps=%.2f, total_frames=%d, step=%d, interval=%.2fs)",
            saved_count,
            vid_id,
            fps,
            total_frames,
            frame_step,
            sampling_interval_sec,
        )

    stats = VideoExtractionStats(
        video_id=vid_id,
        source_path=str(src_path),
        status=status,
        fps=round(fps, 3),
        total_frames=total_frames if total_frames > 0 else frame_idx,
        duration_sec=duration_sec,
        extracted_frames=saved_count,
        sampling_interval_sec=sampling_interval_sec,
        error_message=err,
    )
    return rows, stats


def discover_videos(input_dir: str | Path, extensions: list[str] | None = None) -> list[Path]:
    """Recursively discover supported video files inside input_dir."""
    root = Path(input_dir)
    if not root.exists():
        return []
    allowed = {ext.lower() for ext in (extensions or [".mp4", ".avi", ".mov", ".mkv"])}
    videos = [p for p in sorted(root.rglob("*")) if p.is_file() and p.suffix.lower() in allowed]
    return videos


def run_frame_extraction(
    input_path: str | Path,
    output_dir: str | Path,
    sampling_interval_sec: float = 1.0,
    *,
    metadata_csv: str | Path | None = None,
    stats_json: str | Path | None = None,
    extensions: list[str] | None = None,
    image_format: str = "jpg",
    jpeg_quality: int = 95,
    max_frames_per_video: int | None = None,
) -> tuple[pd.DataFrame, list[VideoExtractionStats]]:
    """Run frame extraction over a single video file or a directory of videos.

    Args:
        input_path: Path to a video file or directory containing videos.
        output_dir: Destination folder for extracted frames.
        sampling_interval_sec: Sampling interval in seconds.
        metadata_csv: Optional CSV path to persist frame metadata.
        stats_json: Optional JSON path to persist per-video extraction statistics.
    """
    src = Path(input_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if src.is_file():
        video_files = [src]
        root_dir = src.parent
    elif src.is_dir():
        video_files = discover_videos(src, extensions=extensions)
        root_dir = src
    else:
        raise FileNotFoundError(f"Input path does not exist: {src}")

    if not video_files:
        logger.warning("No supported video files found in %s", src)

    all_rows: list[dict[str, Any]] = []
    all_stats: list[VideoExtractionStats] = []

    for vpath in video_files:
        vid_id = _sanitize_video_id(vpath, root_dir=root_dir)
        rows, stats = extract_frames_from_video(
            video_path=vpath,
            output_dir=out / f"interval_{str(sampling_interval_sec).replace('.', 'p')}s",
            sampling_interval_sec=sampling_interval_sec,
            video_id=vid_id,
            image_format=image_format,
            jpeg_quality=jpeg_quality,
            max_frames=max_frames_per_video,
        )
        all_rows.extend(rows)
        all_stats.append(stats)

    columns = [
        "video_id",
        "frame_id",
        "timestamp",
        "filename",
        "filepath",
        "source_video",
        "fps",
        "width",
        "height",
        "sampling_interval_sec",
    ]
    df = pd.DataFrame(all_rows, columns=columns)

    csv_target = Path(metadata_csv) if metadata_csv else out / f"frames_metadata_{str(sampling_interval_sec).replace('.', 'p')}s.csv"
    csv_target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_target, index=False)
    logger.info("Saved frame metadata (%d rows) to %s", len(df), csv_target)

    if stats_json:
        stats_target = Path(stats_json)
        stats_target.parent.mkdir(parents=True, exist_ok=True)
        summary = {
            "sampling_interval_sec": sampling_interval_sec,
            "videos_discovered": len(video_files),
            "videos_succeeded": sum(1 for s in all_stats if s.status == "success"),
            "videos_failed": sum(1 for s in all_stats if s.status != "success"),
            "total_frames_extracted": len(df),
            "per_video": [s.__dict__ for s in all_stats],
        }
        with stats_target.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)

    return df, all_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frames from traffic videos at configurable intervals.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--input", type=str, default=None, help="Path to video file or raw videos directory.")
    parser.add_argument("--output", type=str, default=None, help="Directory to store extracted frames.")
    parser.add_argument("--interval", type=float, default=None, help="Sampling interval in seconds (e.g., 0.5, 1.0, 2.0).")
    parser.add_argument("--all-intervals", action="store_true", help="Extract for all configured sampling_intervals_sec.")
    parser.add_argument("--metadata-csv", type=str, default=None, help="Output metadata CSV path.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ext_cfg = cfg.get("extraction", {})
    paths_cfg = cfg.get("paths", {})

    input_path = resolve_path(args.input or paths_cfg.get("raw_videos_dir", "data/raw"))
    output_dir = resolve_path(args.output or paths_cfg.get("extracted_dir", "data/extracted"))

    intervals = (
        ext_cfg.get("sampling_intervals_sec", [0.5, 1.0, 2.0])
        if args.all_intervals
        else [args.interval or ext_cfg.get("default_sampling_interval_sec", 1.0)]
    )

    for interval in intervals:
        tag = str(interval).replace(".", "p")
        csv_path = Path(args.metadata_csv) if (args.metadata_csv and not args.all_intervals) else output_dir / f"frames_metadata_{tag}s.csv"
        stats_path = output_dir / f"extraction_stats_{tag}s.json"
        run_frame_extraction(
            input_path=input_path,
            output_dir=output_dir,
            sampling_interval_sec=float(interval),
            metadata_csv=csv_path,
            stats_json=stats_path,
            extensions=ext_cfg.get("supported_extensions"),
            image_format=ext_cfg.get("image_format", "jpg"),
            jpeg_quality=int(ext_cfg.get("jpeg_quality", 95)),
            max_frames_per_video=ext_cfg.get("max_frames_per_video"),
        )


if __name__ == "__main__":
    main()
