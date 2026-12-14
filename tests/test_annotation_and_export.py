"""Tests for annotation validation, coordinate conversion, and YOLO dataset export."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from src.annotation.annotation_validation import (
    bbox_xywh_to_yolo,
    bbox_xyxy_to_yolo,
    validate_annotations,
    validate_yolo_label_file,
)
from src.export.validate_yolo_dataset import validate_yolo_dataset
from src.export.yolo_export import export_yolo_dataset
from src.splitting.dataset_split import random_frame_split, video_level_split


def test_bbox_normalization():
    xc, yc, w, h = bbox_xyxy_to_yolo(100, 50, 300, 150, img_width=1000, img_height=500)
    assert xc == 0.2
    assert yc == 0.2
    assert w == 0.2
    assert h == 0.2

    xc2, yc2, w2, h2 = bbox_xywh_to_yolo(100, 50, 200, 100, img_width=1000, img_height=500)
    assert (xc2, yc2, w2, h2) == (xc, yc, w, h)


def test_validate_yolo_label_file_cases(tmp_path: Path):
    valid_ids = {0, 1, 2, 3}

    good = tmp_path / "good.txt"
    good.write_text("0 0.500000 0.500000 0.200000 0.150000\n", encoding="utf-8")
    res_good = validate_yolo_label_file(good, valid_ids)
    assert res_good["valid"] and res_good["num_boxes"] == 1

    bad_cls = tmp_path / "bad_cls.txt"
    bad_cls.write_text("9 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    res_bad = validate_yolo_label_file(bad_cls, valid_ids)
    assert not res_bad["valid"]

    empty_lbl = tmp_path / "empty.txt"
    empty_lbl.write_text("", encoding="utf-8")
    assert validate_yolo_label_file(empty_lbl, valid_ids, allow_empty=True)["valid"]
    assert not validate_yolo_label_file(empty_lbl, valid_ids, allow_empty=False)["valid"]


def test_yolo_export_and_leakage_guard(tmp_path: Path):
    img_dir = tmp_path / "imgs"
    lbl_dir = tmp_path / "lbls"
    img_dir.mkdir()
    lbl_dir.mkdir()

    rows = []
    for v in range(4):
        for f in range(4):
            img_p = img_dir / f"v{v}_f{f}.jpg"
            Image.fromarray(np.full((128, 128, 3), 80 + v * 20, dtype=np.uint8)).save(img_p)
            (lbl_dir / f"v{v}_f{f}.txt").write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
            rows.append({"video_id": f"v{v}", "frame_id": f, "filepath": str(img_p)})

    df = pd.DataFrame(rows)
    ann_res = validate_annotations(df, lbl_dir)
    assert ann_res["summary"]["dataset_ready_for_export"]

    # Leakage guard should block random split unless allow_leakage is enabled
    rand_df = random_frame_split(df, seed=42)
    with pytest.raises(ValueError, match="Train-test leakage detected"):
        export_yolo_dataset(rand_df, lbl_dir, tmp_path / "yolo_blocked", enforce_no_video_leakage=True)

    # Clean video-level split exports and validates cleanly
    vid_df = video_level_split(df, seed=42)
    export_res = export_yolo_dataset(
        vid_df,
        lbl_dir,
        tmp_path / "yolo_clean",
        enforce_no_video_leakage=True,
        experiment_id="test_clean_export",
    )
    yaml_data = yaml.safe_load(Path(export_res["data_yaml"]).read_text(encoding="utf-8"))
    assert yaml_data["nc"] == 4
    assert (Path(export_res["export_dir"]) / "dataset_manifest.json").exists()

    val_check = validate_yolo_dataset(export_res["export_dir"])
    assert val_check["valid"]
