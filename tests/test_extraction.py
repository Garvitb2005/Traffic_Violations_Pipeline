"""Tests for video frame extraction module."""

from pathlib import Path

import cv2
import numpy as np

from src.extraction.extract_frames import extract_frames_from_video, run_frame_extraction


def _create_test_video(path: Path, fps: int = 10, n_frames: int = 30) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (160, 120))
    assert writer.isOpened()
    for i in range(n_frames):
        frame = np.full((120, 160, 3), (i * 7) % 255, dtype=np.uint8)
        cv2.rectangle(frame, (10 + i * 2, 20), (50 + i * 2, 60), (0, 200, 255), -1)
        writer.write(frame)
    writer.release()


def test_extract_frames_intervals(tmp_path: Path):
    vid = tmp_path / "clip_01.mp4"
    _create_test_video(vid, fps=10, n_frames=40)  # 4.0 seconds

    rows_05, stats_05 = extract_frames_from_video(vid, tmp_path / "out_05", sampling_interval_sec=0.5)
    rows_10, stats_10 = extract_frames_from_video(vid, tmp_path / "out_10", sampling_interval_sec=1.0)
    rows_20, stats_20 = extract_frames_from_video(vid, tmp_path / "out_20", sampling_interval_sec=2.0)

    assert stats_05.status == "success"
    assert len(rows_05) == 8  # every 5 frames of 40
    assert len(rows_10) == 4  # every 10 frames of 40
    assert len(rows_20) == 2  # every 20 frames of 40
    assert all(Path(r["filepath"]).exists() for r in rows_10)


def test_extract_corrupted_and_missing_video(tmp_path: Path):
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not a real video stream")

    rows_c, stats_c = extract_frames_from_video(corrupt, tmp_path / "out_c", sampling_interval_sec=1.0)
    assert rows_c == []
    assert stats_c.status == "corrupted"

    rows_m, stats_m = extract_frames_from_video(tmp_path / "does_not_exist.mp4", tmp_path / "out_m")
    assert rows_m == []
    assert stats_m.status == "missing"


def test_run_frame_extraction_directory_metadata_csv(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    _create_test_video(raw_dir / "v1.mp4", fps=10, n_frames=20)
    _create_test_video(raw_dir / "v2.mp4", fps=10, n_frames=20)

    meta_csv = tmp_path / "extracted" / "meta.csv"
    df, stats_list = run_frame_extraction(
        raw_dir,
        tmp_path / "extracted",
        sampling_interval_sec=1.0,
        metadata_csv=meta_csv,
    )
    assert meta_csv.exists()
    assert len(stats_list) == 2
    assert set(["video_id", "frame_id", "timestamp", "filename", "filepath"]).issubset(df.columns)
    assert len(df) == 4
