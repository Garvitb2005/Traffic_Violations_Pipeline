"""End-to-end orchestrator for the Video-to-Dataset Traffic Violation Pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from scripts.generate_sample_data import generate_synthetic_traffic_dataset, materialize_sample_yolo_labels
from src.evaluation.evaluate import compare_model_experiments, evaluate_yolo_model
from src.evaluation.visualizations import (
    plot_dataset_distribution,
    plot_leakage_comparison,
    plot_model_comparison,
    plot_sampling_rate_vs_duplicate_ratio,
)
from src.export.yolo_export import export_yolo_dataset
from src.extraction.extract_frames import run_frame_extraction
from src.preprocessing.duplicate_detection import (
    analyze_sampling_rates,
    detect_duplicates,
    save_duplicate_visual_comparisons,
)
from src.preprocessing.image_validation import validate_extracted_images
from src.splitting.dataset_split import compare_split_strategies
from src.training.train import train_yolo_model
from src.utils.config import load_config, resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def run_pipeline(
    *,
    config_path: str | Path | None = None,
    use_sample_data: bool = False,
    epochs: int | None = None,
    batch_size: int | None = None,
    imgsz: int | None = None,
    skip_training: bool = False,
) -> dict[str, Any]:
    """Execute the full pipeline from video ingestion through evaluation and charts."""
    cfg = load_config(config_path)
    paths = cfg.get("paths", {})
    ext_cfg = cfg.get("extraction", {})
    dup_cfg = cfg.get("duplicate_detection", {})
    split_cfg = cfg.get("splitting", {})
    tr_cfg = cfg.get("training", {})
    ev_cfg = cfg.get("evaluation", {})
    ver_cfg = cfg.get("versioning", {})

    raw_dir = resolve_path(paths.get("raw_videos_dir", "data/raw"))
    extracted_dir = resolve_path(paths.get("extracted_dir", "data/extracted"))
    processed_dir = resolve_path(paths.get("processed_dir", "data/processed"))
    annotations_dir = resolve_path(paths.get("annotations_dir", "data/annotations"))
    yolo_base_dir = resolve_path(paths.get("yolo_dataset_dir", "data/yolo_dataset"))
    figures_dir = resolve_path(paths.get("figures_dir", "reports/figures"))
    tables_dir = resolve_path(paths.get("tables_dir", "reports/tables"))
    experiments_dir = resolve_path(paths.get("experiments_dir", "reports/experiments"))
    classes_cfg = resolve_path(paths.get("classes_config", "configs/classes.yaml"))

    dataset_source = str(ver_cfg.get("dataset_source", "user-supplied"))
    if use_sample_data:
        raw_dir = resolve_path("data/sample_generated/videos")
        extracted_dir = resolve_path("data/sample_generated/extracted")
        processed_dir = resolve_path("data/sample_generated/processed")
        annotations_dir = resolve_path("data/sample_generated/annotations")
        yolo_base_dir = resolve_path("data/sample_generated/yolo_dataset")
        dataset_source = "sample-synthetic-traffic"
        logger.info("Sample-data mode enabled: generating synthetic traffic clips in %s", raw_dir)
        generate_synthetic_traffic_dataset(
            videos_dir=raw_dir,
            annotations_dir=annotations_dir,
            num_videos=10,
            duration_sec=8.0,
            fps=10,
            seed=int(cfg.get("project", {}).get("seed", 42)),
        )

    # 1. Multi-interval frame extraction (0.5s, 1.0s, 2.0s)
    intervals = [float(v) for v in ext_cfg.get("sampling_intervals_sec", [0.5, 1.0, 2.0])]
    default_interval = float(ext_cfg.get("default_sampling_interval_sec", 1.0))
    metadata_by_interval: dict[float, Path] = {}

    for interval in intervals:
        tag = str(interval).replace(".", "p")
        meta_csv = extracted_dir / f"frames_metadata_{tag}s.csv"
        stats_json = extracted_dir / f"extraction_stats_{tag}s.json"
        run_frame_extraction(
            input_path=raw_dir,
            output_dir=extracted_dir,
            sampling_interval_sec=interval,
            metadata_csv=meta_csv,
            stats_json=stats_json,
            extensions=ext_cfg.get("supported_extensions"),
            image_format=str(ext_cfg.get("image_format", "jpg")),
            jpeg_quality=int(ext_cfg.get("jpeg_quality", 95)),
            max_frames_per_video=ext_cfg.get("max_frames_per_video"),
        )
        metadata_by_interval[interval] = meta_csv

    default_meta_csv = metadata_by_interval[default_interval]
    validate_extracted_images(
        default_meta_csv,
        output_csv=processed_dir / "image_validation_report.csv",
    )

    # 2. Sampling rate vs duplicate ratio analysis
    hamming_thresh = int(dup_cfg.get("hamming_threshold", 6))
    hash_size = int(dup_cfg.get("hash_size", 8))
    sampling_comp_df = analyze_sampling_rates(
        metadata_csvs_by_interval=metadata_by_interval,
        output_dir=processed_dir / "sampling_analysis",
        hash_size=hash_size,
        hamming_threshold=hamming_thresh,
    )
    sampling_comp_df.to_csv(tables_dir / "sampling_rate_duplicate_comparison.csv", index=False)
    plot_sampling_rate_vs_duplicate_ratio(
        sampling_comp_df,
        figures_dir / "sampling_rate_vs_duplicate_ratio.png",
    )

    # Run duplicate detection on default interval & materialize filtered copy
    dup_res = detect_duplicates(
        default_meta_csv,
        output_dir=processed_dir / "default_duplicate_report",
        filtered_frames_dir=processed_dir / "filtered_frames",
        hash_size=hash_size,
        hamming_threshold=hamming_thresh,
        comparison_mode=str(dup_cfg.get("comparison_mode", "hybrid")),
        window_size=int(dup_cfg.get("window_size", 25)),
    )
    save_duplicate_visual_comparisons(
        dup_res["frames_df"],
        figures_dir / "duplicate_frame_examples.png",
        max_pairs=6,
    )

    # 3. Leakage experiment (Experiment A: Random Frame vs Experiment B: Video-Level)
    # Run leakage measurement on extracted frames (demonstrating correlation leakage)
    ratios = split_cfg.get("ratios", {"train": 0.70, "val": 0.15, "test": 0.15})
    split_seed = int(split_cfg.get("seed", 42))
    split_res = compare_split_strategies(
        frames_df=dup_res["frames_df"],
        output_dir=processed_dir / "splits_raw",
        train_ratio=float(ratios.get("train", 0.70)),
        val_ratio=float(ratios.get("val", 0.15)),
        test_ratio=float(ratios.get("test", 0.15)),
        seed=split_seed,
        hamming_threshold=hamming_thresh,
        hash_size=hash_size,
    )
    split_res["comparison_df"].to_csv(tables_dir / "split_leakage_comparison.csv", index=False)
    plot_leakage_comparison(
        split_res["comparison_df"],
        figures_dir / "random_vs_video_leakage.png",
    )

    # Also compute deduplicated video-level split for clean model training
    dedup_split_res = compare_split_strategies(
        frames_df=dup_res["filtered_df"],
        output_dir=processed_dir / "splits_deduplicated",
        train_ratio=float(ratios.get("train", 0.70)),
        val_ratio=float(ratios.get("val", 0.15)),
        test_ratio=float(ratios.get("test", 0.15)),
        seed=split_seed,
        hamming_threshold=hamming_thresh,
        hash_size=hash_size,
    )

    # 4. Prepare / validate labels
    if use_sample_data:
        materialize_sample_yolo_labels(
            metadata_csv=default_meta_csv,
            ground_truth_json=annotations_dir / "sample_ground_truth.json",
            labels_dir=annotations_dir,
        )

    # Export Experiment A (Random Frame Split) and Experiment B (Leakage-Free Video Split)
    exp_a_export = export_yolo_dataset(
        split_df=split_res["random_df"],
        labels_dir=annotations_dir,
        export_dir=yolo_base_dir / "exp_a_random_split",
        classes_config=classes_cfg,
        enforce_no_video_leakage=False,  # Explicit ablation for Experiment A
        dataset_version=str(ver_cfg.get("dataset_version", "v1.0.0")),
        dataset_source=dataset_source,
        sampling_interval_sec=default_interval,
        split_seed=split_seed,
        experiment_id="exp_a_random_split",
    )
    exp_b_export = export_yolo_dataset(
        split_df=dedup_split_res["video_df"],
        labels_dir=annotations_dir,
        export_dir=yolo_base_dir / "exp_b_video_split",
        classes_config=classes_cfg,
        enforce_no_video_leakage=True,
        dataset_version=str(ver_cfg.get("dataset_version", "v1.0.0")),
        dataset_source=dataset_source,
        sampling_interval_sec=default_interval,
        split_seed=split_seed,
        experiment_id="exp_b_video_split",
    )
    plot_dataset_distribution(
        exp_b_export["stats"],
        figures_dir / "dataset_distribution.png",
    )

    results_bundle: dict[str, Any] = {
        "dataset_source": dataset_source,
        "sampling_comparison": sampling_comp_df.to_dict(orient="records"),
        "duplicate_summary": dup_res["summary"],
        "leakage_comparison": split_res["comparison_df"].to_dict(orient="records"),
        "exp_a_export": exp_a_export["stats"],
        "exp_b_export": exp_b_export["stats"],
        "model_evaluation": [],
    }

    if not skip_training:
        n_epochs = epochs if epochs is not None else int(tr_cfg.get("epochs", 20))
        b_size = batch_size if batch_size is not None else int(tr_cfg.get("batch_size", 16))
        img_sz = imgsz if imgsz is not None else int(tr_cfg.get("image_size", 640))
        weights_name = str(tr_cfg.get("model_architecture", "yolo11n.pt"))

        tr_a = train_yolo_model(
            data_yaml=exp_a_export["data_yaml"],
            experiment_name="exp_a_random_split",
            project_dir=experiments_dir,
            model_weights=weights_name,
            epochs=n_epochs,
            batch_size=b_size,
            image_size=img_sz,
            device=str(tr_cfg.get("device", "auto")),
            workers=int(tr_cfg.get("workers", 2)),
            patience=int(tr_cfg.get("patience", 10)),
            lr0=float(tr_cfg.get("lr0", 0.01)),
            seed=int(tr_cfg.get("seed", 42)),
            dataset_version=str(ver_cfg.get("dataset_version", "v1.0.0")),
            dataset_source=dataset_source,
            split_strategy="random_frame",
            sampling_interval_sec=default_interval,
        )
        tr_b = train_yolo_model(
            data_yaml=exp_b_export["data_yaml"],
            experiment_name="exp_b_video_split",
            project_dir=experiments_dir,
            model_weights=weights_name,
            epochs=n_epochs,
            batch_size=b_size,
            image_size=img_sz,
            device=str(tr_cfg.get("device", "auto")),
            workers=int(tr_cfg.get("workers", 2)),
            patience=int(tr_cfg.get("patience", 10)),
            lr0=float(tr_cfg.get("lr0", 0.01)),
            seed=int(tr_cfg.get("seed", 42)),
            dataset_version=str(ver_cfg.get("dataset_version", "v1.0.0")),
            dataset_source=dataset_source,
            split_strategy="video_level",
            sampling_interval_sec=default_interval,
        )

        ev_a = evaluate_yolo_model(
            weights_path=tr_a["best_weights"] or tr_a["last_weights"],
            data_yaml=exp_a_export["data_yaml"],
            split=str(ev_cfg.get("split_to_evaluate", "test")),
            imgsz=img_sz,
            batch_size=b_size,
            conf=float(ev_cfg.get("conf_threshold", 0.25)),
            iou=float(ev_cfg.get("iou_threshold", 0.50)),
            device=str(tr_cfg.get("device", "auto")),
            project_dir=experiments_dir,
            eval_name="eval_exp_a_random_split",
            experiment_label="Exp A: Random Frame Split (Leaky)",
        )
        ev_b = evaluate_yolo_model(
            weights_path=tr_b["best_weights"] or tr_b["last_weights"],
            data_yaml=exp_b_export["data_yaml"],
            split=str(ev_cfg.get("split_to_evaluate", "test")),
            imgsz=img_sz,
            batch_size=b_size,
            conf=float(ev_cfg.get("conf_threshold", 0.25)),
            iou=float(ev_cfg.get("iou_threshold", 0.50)),
            device=str(tr_cfg.get("device", "auto")),
            project_dir=experiments_dir,
            eval_name="eval_exp_b_video_split",
            experiment_label="Exp B: Video-Level Split (Leakage-Corrected)",
        )

        eval_comp_df = compare_model_experiments(
            [ev_a, ev_b],
            tables_dir / "model_evaluation_comparison.csv",
        )
        plot_model_comparison(
            eval_comp_df,
            figures_dir / "model_evaluation_comparison.png",
        )
        results_bundle["model_evaluation"] = eval_comp_df.to_dict(orient="records")

    summary_json = tables_dir / "pipeline_run_summary.json"
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    with summary_json.open("w", encoding="utf-8") as fh:
        json.dump(results_bundle, fh, indent=2)

    logger.info("Full pipeline run complete! Summary written to %s", summary_json)
    return results_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Video-to-Dataset Traffic Violation pipeline.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    parser.add_argument("--sample-data", action="store_true", help="Generate and run on synthetic sample traffic videos.")
    parser.add_argument("--epochs", type=int, default=None, help="Override YOLO training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--imgsz", type=int, default=None, help="Override image size.")
    parser.add_argument("--skip-training", action="store_true", help="Run up to YOLO export without model training.")
    args = parser.parse_args()

    run_pipeline(
        config_path=args.config,
        use_sample_data=args.sample_data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        imgsz=args.imgsz,
        skip_training=args.skip_training,
    )


if __name__ == "__main__":
    main()
