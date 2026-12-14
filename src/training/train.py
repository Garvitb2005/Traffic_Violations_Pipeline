"""Configurable and reproducible Ultralytics YOLO training pipeline."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.export.validate_yolo_dataset import validate_yolo_dataset
from src.utils.config import load_config, resolve_path
from src.utils.logger import get_logger
from src.utils.versioning import create_manifest

logger = get_logger(__name__)


def resolve_device(requested: str = "auto") -> str:
    """Resolve compute device ('cpu', '0' CUDA, or 'mps' Apple Silicon)."""
    req = str(requested).strip().lower()
    if req != "auto":
        return str(requested)
    if torch.cuda.is_available():
        return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def set_reproducibility_seed(seed: int = 42) -> None:
    """Fix Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_yolo_model(
    data_yaml: str | Path,
    *,
    experiment_name: str = "yolo11n_video_split",
    project_dir: str | Path = "reports/experiments",
    model_weights: str = "yolo11n.pt",
    epochs: int = 20,
    batch_size: int = 16,
    image_size: int = 640,
    device: str = "auto",
    workers: int = 2,
    patience: int = 10,
    lr0: float = 0.01,
    seed: int = 42,
    deterministic: bool = True,
    dataset_version: str = "v1.0.0",
    dataset_source: str = "unknown",
    split_strategy: str = "video_level",
    sampling_interval_sec: float | None = None,
) -> dict[str, Any]:
    """Validate dataset, train Ultralytics YOLO, and save logs/manifests/metrics."""
    os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")
    from ultralytics import YOLO

    yaml_path = Path(data_yaml).resolve()
    if not yaml_path.exists():
        raise FileNotFoundError(f"YOLO data.yaml not found: {yaml_path}")

    validation = validate_yolo_dataset(yaml_path.parent)
    if not validation["valid"]:
        raise ValueError(f"Pre-training dataset validation failed: {validation['errors']}")

    # Prefer locally cached weights under models/ if bare filename is specified
    resolved_weights = model_weights
    if not Path(model_weights).exists():
        local_candidate = resolve_path(Path("models") / Path(model_weights).name)
        if local_candidate.exists():
            resolved_weights = str(local_candidate)

    set_reproducibility_seed(seed)
    chosen_device = resolve_device(device)
    out_project = Path(project_dir).resolve()
    out_project.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Starting YOLO training | exp=%s | weights=%s | epochs=%d | imgsz=%d | batch=%d | device=%s",
        experiment_name,
        resolved_weights,
        epochs,
        image_size,
        batch_size,
        chosen_device,
    )

    model = YOLO(resolved_weights)
    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        batch=batch_size,
        imgsz=image_size,
        device=chosen_device,
        workers=workers,
        patience=patience,
        lr0=lr0,
        seed=seed,
        deterministic=deterministic,
        project=str(out_project),
        name=experiment_name,
        exist_ok=True,
        verbose=True,
        plots=True,
    )

    exp_dir = out_project / experiment_name
    best_weights = exp_dir / "weights" / "best.pt"
    last_weights = exp_dir / "weights" / "last.pt"

    val_metrics: dict[str, Any] = {}
    if hasattr(results, "results_dict") and isinstance(results.results_dict, dict):
        val_metrics = {str(k): float(v) for k, v in results.results_dict.items()}

    summary = {
        "experiment_name": experiment_name,
        "split_strategy": split_strategy,
        "model_architecture": model_weights,
        "device_used": chosen_device,
        "epochs": epochs,
        "batch_size": batch_size,
        "image_size": image_size,
        "seed": seed,
        "data_yaml": str(yaml_path),
        "save_dir": str(exp_dir),
        "best_weights": str(best_weights) if best_weights.exists() else None,
        "last_weights": str(last_weights) if last_weights.exists() else None,
        "val_metrics": val_metrics,
    }

    with (exp_dir / "training_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    create_manifest(
        exp_dir / "experiment_manifest.json",
        experiment_id=experiment_name,
        dataset_version=dataset_version,
        dataset_source=dataset_source,
        sampling_interval_sec=sampling_interval_sec,
        split_seed=seed,
        split_strategy=split_strategy,
        model_architecture=model_weights,
        training_config={
            "epochs": epochs,
            "batch_size": batch_size,
            "image_size": image_size,
            "device": chosen_device,
            "lr0": lr0,
            "patience": patience,
            "deterministic": deterministic,
        },
        metrics=val_metrics,
    )

    logger.info("Training finished for %s. Artifacts saved in %s", experiment_name, exp_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Ultralytics YOLO model on exported dataset.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    parser.add_argument("--data-yaml", type=str, required=True, help="Path to YOLO data.yaml.")
    parser.add_argument("--experiment-name", type=str, default="yolo11n_run", help="Experiment folder name.")
    parser.add_argument("--split-strategy", type=str, default="video_level", help="Split strategy label for tracking.")
    parser.add_argument("--weights", type=str, default=None, help="Pretrained YOLO weights (e.g., yolo11n.pt).")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size.")
    parser.add_argument("--imgsz", type=int, default=None, help="Input image size.")
    parser.add_argument("--device", type=str, default=None, help="Device: auto, cpu, 0, mps.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    tr_cfg = cfg.get("training", {})
    paths_cfg = cfg.get("paths", {})
    ver_cfg = cfg.get("versioning", {})

    train_yolo_model(
        data_yaml=resolve_path(args.data_yaml),
        experiment_name=args.experiment_name,
        project_dir=resolve_path(paths_cfg.get("experiments_dir", "reports/experiments")),
        model_weights=args.weights or str(tr_cfg.get("model_architecture", "yolo11n.pt")),
        epochs=args.epochs if args.epochs is not None else int(tr_cfg.get("epochs", 20)),
        batch_size=args.batch_size if args.batch_size is not None else int(tr_cfg.get("batch_size", 16)),
        image_size=args.imgsz if args.imgsz is not None else int(tr_cfg.get("image_size", 640)),
        device=args.device or str(tr_cfg.get("device", "auto")),
        workers=int(tr_cfg.get("workers", 2)),
        patience=int(tr_cfg.get("patience", 10)),
        lr0=float(tr_cfg.get("lr0", 0.01)),
        seed=int(tr_cfg.get("seed", 42)),
        deterministic=bool(tr_cfg.get("deterministic", True)),
        dataset_version=str(ver_cfg.get("dataset_version", "v1.0.0")),
        dataset_source=str(ver_cfg.get("dataset_source", "unknown")),
        split_strategy=args.split_strategy,
    )


if __name__ == "__main__":
    main()
