"""Evaluate trained YOLO models on held-out test splits and compare leakage impact."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from src.training.train import resolve_device
from src.utils.config import load_config, resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def compute_f1(precision: float, recall: float) -> float:
    """Compute harmonic mean F1-score from precision and recall."""
    denom = precision + recall
    if denom <= 0.0:
        return 0.0
    return round((2.0 * precision * recall) / denom, 4)


def evaluate_yolo_model(
    weights_path: str | Path,
    data_yaml: str | Path,
    *,
    split: str = "test",
    imgsz: int = 640,
    batch_size: int = 16,
    conf: float = 0.25,
    iou: float = 0.50,
    device: str = "auto",
    project_dir: str | Path = "reports/experiments",
    eval_name: str = "eval_run",
    experiment_label: str = "video_level",
) -> dict[str, Any]:
    """Run Ultralytics YOLO validation on the designated split (default: held-out 'test')."""
    os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")
    from ultralytics import YOLO

    w_path = Path(weights_path).resolve()
    yaml_path = Path(data_yaml).resolve()
    if not w_path.exists():
        raise FileNotFoundError(f"Model weights not found: {w_path}")
    if not yaml_path.exists():
        raise FileNotFoundError(f"YOLO data.yaml not found: {yaml_path}")

    chosen_device = resolve_device(device)
    out_project = Path(project_dir).resolve()
    out_project.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Evaluating %s on split='%s' (imgsz=%d, conf=%.2f, iou=%.2f, device=%s)",
        w_path.name,
        split,
        imgsz,
        conf,
        iou,
        chosen_device,
    )

    model = YOLO(str(w_path))
    val_res = model.val(
        data=str(yaml_path),
        split=split,
        imgsz=imgsz,
        batch=batch_size,
        conf=conf,
        iou=iou,
        device=chosen_device,
        project=str(out_project),
        name=eval_name,
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    precision = float(getattr(val_res.box, "mp", 0.0) or 0.0)
    recall = float(getattr(val_res.box, "mr", 0.0) or 0.0)
    map50 = float(getattr(val_res.box, "map50", 0.0) or 0.0)
    map50_95 = float(getattr(val_res.box, "map", 0.0) or 0.0)
    f1 = compute_f1(precision, recall)

    metrics = {
        "experiment_label": experiment_label,
        "split_evaluated": split,
        "weights_path": str(w_path),
        "data_yaml": str(yaml_path),
        "mAP50": round(map50, 4),
        "mAP50_95": round(map50_95, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": f1,
        "eval_dir": str(out_project / eval_name),
    }

    eval_dir = out_project / eval_name
    eval_dir.mkdir(parents=True, exist_ok=True)
    with (eval_dir / "evaluation_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    logger.info(
        "Evaluation (%s | %s): mAP50=%.4f, mAP50-95=%.4f, P=%.4f, R=%.4f, F1=%.4f",
        experiment_label,
        split,
        metrics["mAP50"],
        metrics["mAP50_95"],
        metrics["precision"],
        metrics["recall"],
        metrics["f1_score"],
    )
    return metrics


def compare_model_experiments(
    experiment_metrics: list[dict[str, Any]],
    output_csv: str | Path,
) -> pd.DataFrame:
    """Save side-by-side model evaluation metrics table (e.g., random vs video split)."""
    df = pd.DataFrame(experiment_metrics)
    target = Path(output_csv)
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False)
    logger.info("Saved model comparison table to %s", target)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained YOLO checkpoint on a held-out split.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained .pt weights.")
    parser.add_argument("--data-yaml", type=str, required=True, help="Path to YOLO data.yaml.")
    parser.add_argument("--split", type=str, default=None, help="Split to evaluate (default: test).")
    parser.add_argument("--eval-name", type=str, default="eval_test", help="Output folder name under experiments.")
    parser.add_argument("--label", type=str, default="video_level", help="Experiment label.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ev_cfg = cfg.get("evaluation", {})
    tr_cfg = cfg.get("training", {})
    paths_cfg = cfg.get("paths", {})

    evaluate_yolo_model(
        weights_path=resolve_path(args.weights),
        data_yaml=resolve_path(args.data_yaml),
        split=args.split or str(ev_cfg.get("split_to_evaluate", "test")),
        imgsz=int(tr_cfg.get("image_size", 640)),
        batch_size=int(tr_cfg.get("batch_size", 16)),
        conf=float(ev_cfg.get("conf_threshold", 0.25)),
        iou=float(ev_cfg.get("iou_threshold", 0.50)),
        device=str(tr_cfg.get("device", "auto")),
        project_dir=resolve_path(paths_cfg.get("experiments_dir", "reports/experiments")),
        eval_name=args.eval_name,
        experiment_label=args.label,
    )


if __name__ == "__main__":
    main()
