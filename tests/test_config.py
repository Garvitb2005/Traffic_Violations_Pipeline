"""Tests for YAML configuration, class schema, and versioning utilities."""

from pathlib import Path

from src.utils.config import load_classes, load_config, resolve_path
from src.utils.versioning import create_manifest


def test_load_default_config():
    cfg = load_config()
    assert "paths" in cfg
    assert "extraction" in cfg
    assert "duplicate_detection" in cfg
    assert "splitting" in cfg
    assert cfg["splitting"]["ratios"]["train"] == 0.70
    assert cfg["extraction"]["sampling_intervals_sec"] == [0.5, 1.0, 2.0]


def test_load_classes_schema():
    cls_info = load_classes()
    classes = cls_info["classes"]
    assert classes == {0: "car", 1: "motorcycle", 2: "bus", 3: "truck"}
    assert "car" in cls_info["ua_detrac_mapping"]


def test_resolve_path_relative_and_absolute(tmp_path: Path):
    abs_p = tmp_path / "file.txt"
    assert resolve_path(abs_p) == abs_p
    rel_p = resolve_path("configs/config.yaml")
    assert rel_p.is_absolute()
    assert rel_p.exists()


def test_create_manifest(tmp_path: Path):
    out = tmp_path / "manifest.json"
    res = create_manifest(
        out,
        experiment_id="unit_test_exp",
        dataset_version="v1.0.0",
        dataset_source="unit-test",
        sampling_interval_sec=1.0,
        split_seed=42,
        split_strategy="video_level",
        metrics={"mAP50": 0.85},
    )
    assert res.exists()
    content = res.read_text(encoding="utf-8")
    assert "unit_test_exp" in content
    assert "video_level" in content
