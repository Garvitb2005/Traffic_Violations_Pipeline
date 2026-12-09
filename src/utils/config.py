"""Configuration loading and path resolution utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(path_value: str | Path, root: Path = PROJECT_ROOT) -> Path:
    """Resolve a relative path against the project root or return absolute paths unchanged."""
    p = Path(path_value)
    if p.is_absolute():
        return p
    return (root / p).resolve()


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load the master YAML configuration file.

    Args:
        config_path: Optional path to YAML config. Defaults to configs/config.yaml.

    Returns:
        Parsed configuration dictionary.
    """
    target = resolve_path(config_path) if config_path else PROJECT_ROOT / "configs" / "config.yaml"
    if not target.exists():
        raise FileNotFoundError(f"Configuration file not found: {target}")
    with target.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Configuration at {target} must be a YAML mapping.")
    return data


def load_classes(classes_path: str | Path | None = None) -> dict[str, Any]:
    """Load class schema YAML and normalize integer class IDs.

    Args:
        classes_path: Optional path to classes.yaml.

    Returns:
        Dictionary containing active 'classes', 'ua_detrac_mapping', and optional violation classes.
    """
    target = resolve_path(classes_path) if classes_path else PROJECT_ROOT / "configs" / "classes.yaml"
    if not target.exists():
        raise FileNotFoundError(f"Classes config file not found: {target}")
    with target.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}

    raw_classes = data.get("classes", {})
    active_classes: dict[int, str] = {int(k): str(v) for k, v in raw_classes.items()}

    violation_cfg = data.get("optional_violation_classes", {})
    if violation_cfg.get("enabled", False):
        for k, v in violation_cfg.get("classes", {}).items():
            active_classes[int(k)] = str(v)

    return {
        "classes": dict(sorted(active_classes.items())),
        "ua_detrac_mapping": data.get("ua_detrac_mapping", {}),
        "optional_violation_classes": violation_cfg,
    }
