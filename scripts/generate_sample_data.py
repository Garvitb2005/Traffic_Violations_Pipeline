"""Generate clearly labeled synthetic traffic videos for pipeline testing (sample-data mode).

IMPORTANT: These videos and bounding boxes are strictly synthetic test artifacts
designed to verify end-to-end execution of extraction, hashing, splitting, export,
and YOLO training without requiring manual UA-DETRAC download. They must NEVER be
represented as real traffic surveillance or UA-DETRAC experimental data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.utils.config import resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Deterministic synthetic vehicle templates: (class_id, label, BGR_color, width, height)
VEHICLE_TEMPLATES = [
    (0, "car", (40, 110, 220), 86, 46),
    (1, "motorcycle", (40, 200, 220), 46, 28),
    (2, "bus", (210, 140, 40), 150, 62),
    (3, "truck", (120, 120, 180), 130, 58),
]


def _draw_road_scene(width: int, height: int, scene_seed: int) -> np.ndarray:
    """Render a deterministic road junction background with static scenery."""
    rng = np.random.default_rng(scene_seed)
    bg = np.zeros((height, width, 3), dtype=np.uint8)

    # Distinct sky/sidewalk tint per camera/video so video-level visual domain differs naturally
    tint = rng.integers(35, 95, size=3, dtype=np.uint8)
    bg[:, :] = tint

    # Asphalt road band
    road_top = int(height * 0.25)
    road_bottom = int(height * 0.85)
    bg[road_top:road_bottom, :] = (55, 55, 60)

    # Lane divider dashes
    mid_y = (road_top + road_bottom) // 2
    for x in range(10, width, 60):
        cv2.rectangle(bg, (x, mid_y - 3), (x + 30, mid_y + 3), (230, 230, 230), -1)

    # Stop line
    cv2.line(bg, (int(width * 0.18), road_top), (int(width * 0.18), road_bottom), (240, 240, 240), 4)
    return bg


def _draw_vehicle(frame: np.ndarray, x: int, y: int, w: int, h: int, color: tuple[int, int, int], cls_id: int) -> None:
    """Draw a stylized vehicle with windshield/wheels so perceptual hash & YOLO features detect edges."""
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (20, 20, 20), 2)
    # Windshield
    cv2.rectangle(frame, (x + int(w * 0.6), y + 5), (x + int(w * 0.85), y + h - 5), (190, 215, 235), -1)
    # Wheels
    wheel_r = max(4, h // 6)
    cv2.circle(frame, (x + int(w * 0.22), y + h), wheel_r, (15, 15, 15), -1)
    cv2.circle(frame, (x + int(w * 0.78), y + h), wheel_r, (15, 15, 15), -1)
    if cls_id == 2:  # Bus windows
        for wx in range(x + 10, x + int(w * 0.55), 22):
            cv2.rectangle(frame, (wx, y + 8), (wx + 14, y + h // 2), (210, 230, 245), -1)


def generate_synthetic_traffic_dataset(
    videos_dir: str | Path,
    annotations_dir: str | Path | None = None,
    *,
    num_videos: int = 8,
    duration_sec: float = 6.0,
    fps: int = 10,
    width: int = 640,
    height: int = 384,
    seed: int = 42,
) -> dict[str, Any]:
    """Create synthetic traffic videos and optional frame-indexed ground truth JSON.

    Includes stationary pauses + slow motion segments so near-duplicate frames naturally occur.
    """
    out_videos = Path(videos_dir)
    out_videos.mkdir(parents=True, exist_ok=True)
    if annotations_dir:
        Path(annotations_dir).mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    total_frames = int(duration_sec * fps)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    manifest: dict[str, Any] = {
        "note": "SYNTHETIC SAMPLE DATA FOR PIPELINE TESTING ONLY — NOT REAL TRAFFIC FOOTAGE",
        "seed": seed,
        "fps": fps,
        "duration_sec": duration_sec,
        "resolution": [width, height],
        "videos": {},
    }

    for v_idx in range(num_videos):
        video_id = f"sample_junction_{v_idx + 1:02d}"
        video_path = out_videos / f"{video_id}.mp4"
        writer = cv2.VideoWriter(str(video_path), fourcc, float(fps), (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Could not open VideoWriter for {video_path}")

        bg = _draw_road_scene(width, height, scene_seed=seed + v_idx * 100)

        # Spawn 2-3 vehicles per video with different speeds (including red-light stop pause)
        n_vehicles = int(rng.integers(2, 4))
        vehicles = []
        for k in range(n_vehicles):
            cls_id, label, color, vw, vh = VEHICLE_TEMPLATES[(v_idx + k) % len(VEHICLE_TEMPLATES)]
            lane_y = int(height * (0.32 + 0.25 * (k % 2)))
            start_x = int(rng.integers(20, 140))
            speed_px = float(rng.uniform(3.0, 9.0))
            vehicles.append(
                {
                    "cls_id": cls_id,
                    "label": label,
                    "color": color,
                    "w": vw,
                    "h": vh,
                    "y": lane_y,
                    "start_x": start_x,
                    "speed_px": speed_px,
                }
            )

        frame_boxes: dict[str, list[list[float]]] = {}

        for f_idx in range(total_frames):
            frame = bg.copy()
            boxes_norm: list[list[float]] = []

            # Simulate a 2-second red-light pause in the middle of the clip (creates near-duplicate frames!)
            effective_step = f_idx
            pause_start = int(total_frames * 0.30)
            pause_end = int(total_frames * 0.65)
            if pause_start <= f_idx <= pause_end:
                effective_step = pause_start
            elif f_idx > pause_end:
                effective_step = f_idx - (pause_end - pause_start)

            for veh in vehicles:
                x = int((veh["start_x"] + effective_step * veh["speed_px"]) % (width - veh["w"] - 10))
                y = veh["y"]
                vw, vh = veh["w"], veh["h"]
                _draw_vehicle(frame, x, y, vw, vh, veh["color"], veh["cls_id"])

                xc = (x + vw / 2.0) / width
                yc = (y + vh / 2.0) / height
                wn = vw / width
                hn = vh / height
                boxes_norm.append([float(veh["cls_id"]), round(xc, 6), round(yc, 6), round(wn, 6), round(hn, 6)])

            writer.write(frame)
            frame_boxes[str(f_idx)] = boxes_norm

        writer.release()
        manifest["videos"][video_id] = {
            "path": str(video_path),
            "frames": frame_boxes,
        }
        logger.info("Generated synthetic sample video: %s (%d frames)", video_path.name, total_frames)

    if annotations_dir:
        gt_path = Path(annotations_dir) / "sample_ground_truth.json"
        with gt_path.open("w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)
        logger.info("Saved synthetic sample ground truth manifest to %s", gt_path)

    return manifest


def materialize_sample_yolo_labels(
    metadata_csv: str | Path,
    ground_truth_json: str | Path,
    labels_dir: str | Path,
) -> int:
    """Create YOLO .txt annotation files matching extracted sample frames from ground truth JSON."""
    import pandas as pd

    df = pd.read_csv(metadata_csv)
    with Path(ground_truth_json).open("r", encoding="utf-8") as fh:
        gt = json.load(fh)

    out_dir = Path(labels_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0

    videos = gt.get("videos", {})
    for _, row in df.iterrows():
        vid = str(row["video_id"])
        fid = str(int(row["frame_id"]))
        stem = Path(str(row["filename"])).stem
        boxes = videos.get(vid, {}).get("frames", {}).get(fid, [])
        lines = [f"{int(b[0])} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}" for b in boxes]
        (out_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        written += 1

    logger.info("Generated %d sample YOLO label files in %s", written, out_dir)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic sample traffic videos for pipeline testing.")
    parser.add_argument("--videos-dir", type=str, default="data/raw/sample_videos", help="Output video folder.")
    parser.add_argument("--annotations-dir", type=str, default="data/annotations", help="Ground truth folder.")
    parser.add_argument("--num-videos", type=int, default=8, help="Number of synthetic videos to generate.")
    parser.add_argument("--duration", type=float, default=6.0, help="Duration of each clip in seconds.")
    parser.add_argument("--fps", type=int, default=10, help="Frames per second.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    generate_synthetic_traffic_dataset(
        videos_dir=resolve_path(args.videos_dir),
        annotations_dir=resolve_path(args.annotations_dir),
        num_videos=args.num_videos,
        duration_sec=args.duration,
        fps=args.fps,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
