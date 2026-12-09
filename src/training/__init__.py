"""Ultralytics YOLO model training pipeline."""

from src.training.train import resolve_device, train_yolo_model

__all__ = [
    "resolve_device",
    "train_yolo_model",
]
