# Video-to-Dataset Pipeline for Traffic Violations

**Case Study No. 19 — Feature Engineering & MLOps (B.Tech CSE)**  
**Course:** Applied Data Science & Emerging Technologies

---

## 1. Project Introduction & Problem Statement
Training object detectors directly on raw traffic surveillance videos introduces two silent failure modes:
1. **Temporal Redundancy:** Fixed junction cameras capture 10–30 frames per second, causing consecutive frames (especially during red-light stops or congestion) to be nearly identical. Labeling redundant frames wastes human annotation budget and biases training loss toward static scenes.
2. **Data Leakage & Train-Test Contamination:** Randomly shuffling extracted frames across `train`, `val`, and `test` partitions places adjacent frames from the **same video clip** in both training and test sets. The model memorizes clip-specific backgrounds, lighting, and vehicle trajectories, producing artificially inflated `mAP` scores that collapse when deployed on unseen traffic junctions.

This repository implements an end-to-end, reproducible **Video → Frame Extraction → Perceptual Deduplication → Leakage-Free Splitting → Annotation Validation → YOLO Export → Model Training & Evaluation** pipeline with strict GitFlow MLOps practices.

---

## 2. Objectives
- Extract frames from traffic videos (`.mp4`, `.avi`, `.mov`, `.mkv`) at configurable sampling intervals (`0.5s`, `1.0s`, `2.0s`) with full CSV metadata tracking.
- Detect exact and near-duplicate frames using 64-bit perceptual hashing (**pHash**) and Hamming distance without deleting original frames.
- Empirically compare **Experiment A (Random Frame-Level Split)** vs. **Experiment B (Leakage-Corrected Video-Level Split)** via source-video overlap, cross-split duplicate contamination, and held-out test `mAP`.
- Enforce annotation validation (YOLO normalized bounds, class IDs, image dimensions, missing/empty labels) and export Ultralytics-ready YOLO datasets with versioned manifests.
- Maintain a clean, verifiable Git branching history (`main`, `develop`, and dedicated `feature/*` branches).

---

## 3. Technology Stack
- **Language & Core:** Python 3.12 (`>=3.10`), PyYAML, NumPy, Pandas
- **Computer Vision:** OpenCV (`opencv-python`), Pillow, ImageHash (pHash)
- **Deep Learning:** PyTorch, Ultralytics YOLO (`yolo11n.pt`)
- **Evaluation & Visualization:** Scikit-learn, Matplotlib, Seaborn
- **Annotation Tools:** CVAT / Roboflow (documented manual workflow)
- **MLOps & Testing:** Git / GitHub, JSON experiment manifests, `pytest`
- **Optional Demo UI:** Streamlit (`app/streamlit_app.py`)

---

## 4. Dataset Information & Scope Clarification
- **UA-DETRAC:** 100 real-world traffic surveillance sequences (~140,000 frames, 960×540, 25 FPS) with XML vehicle bounding boxes (`car`, `bus`, `van`, `others`). **Important:** UA-DETRAC does **not** include traffic violation labels; vehicle detection alone does not establish that a violation occurred. See [docs/DATASET_ACQUISITION.md](docs/DATASET_ACQUISITION.md) for mirror sources, license terms, and setup commands.
- **Faculty-Recorded Junction Clips:** Supported directly via `data/raw/` (`.mp4`, `.avi`, `.mov`, `.mkv`). Optional violation classes in `configs/classes.yaml` should only be enabled when footage provides unambiguous visual evidence.
- **Sample-Data Mode:** Built-in synthetic generator (`scripts/generate_sample_data.py`) enables deterministic end-to-end verification without manual downloads. Synthetic sample results are clearly distinguished from real-world dataset evaluations.

---

## 5. Installation Instructions

### Local Setup (macOS / Linux)
```bash
cd traffic-violation-pipeline
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Google Colab GPU Execution (Recommended for Full UA-DETRAC Training)
```python
!git clone <YOUR_GITHUB_REPO_URL>
%cd traffic-violation-pipeline
!pip install -r requirements.txt
# Upload or mount UA-DETRAC / faculty videos from Google Drive into data/raw/
!python -m src.extraction.dataset_setup --mode ua-detrac --source-dir data/raw/UA-DETRAC --interval 1.0
!python scripts/run_full_pipeline.py --epochs 30 --batch-size 16 --imgsz 640
```

---

## 6. Dataset Preparation & Annotation
1. **Option A — Faculty Videos:** Place `.mp4`/`.avi`/`.mov` files inside `data/raw/` and run:
   ```bash
   python -m src.extraction.dataset_setup --mode validate-videos --source-dir data/raw
   python -m src.extraction.extract_frames --input data/raw --all-intervals
   ```
2. **Option B — UA-DETRAC:** Download manually per [docs/DATASET_ACQUISITION.md](docs/DATASET_ACQUISITION.md) and ingest XML annotations:
   ```bash
   python -m src.extraction.dataset_setup --mode ua-detrac --source-dir data/raw/UA-DETRAC --interval 1.0
   ```
3. **Annotation Workflow (CVAT / Roboflow):** Follow [docs/ANNOTATION_GUIDE.md](docs/ANNOTATION_GUIDE.md) to label deduplicated frames (`0: car`, `1: motorcycle`, `2: bus`, `3: truck`) and validate labels:
   ```bash
   python -m src.annotation.annotation_validation \
     --metadata data/processed/default_duplicate_report/filtered_frames_metadata.csv \
     --labels-dir data/annotations \
     --report-json reports/tables/annotation_validation_report.json
   ```

---

## 7. Pipeline Execution

### Quick End-to-End Verification (Sample-Data Mode)
```bash
python scripts/run_full_pipeline.py --sample-data --epochs 25 --batch-size 4 --imgsz 320
```

### Step-by-Step Modular Execution (Real Data)
```bash
# 1. Extract frames at 0.5s, 1.0s, and 2.0s
python -m src.extraction.extract_frames --input data/raw --all-intervals

# 2. Run pHash duplicate detection (preserves originals, copies unique frames to data/processed/filtered_frames)
python -m src.preprocessing.duplicate_detection \
  --metadata data/extracted/frames_metadata_1p0s.csv \
  --output-dir data/processed/default_duplicate_report \
  --filtered-dir data/processed/filtered_frames \
  --visual-out reports/figures/duplicate_frame_examples.png

# 3. Run leakage comparison (Experiment A vs Experiment B)
python -m src.splitting.dataset_split \
  --metadata data/processed/default_duplicate_report/filtered_frames_metadata.csv \
  --output-dir data/processed/splits

# 4. Export YOLO dataset (leakage guard enforced by default)
python -m src.export.yolo_export \
  --split-csv data/processed/splits/split_video_level.csv \
  --labels-dir data/annotations \
  --export-dir data/yolo_dataset/exp_b_video_split

# 5. Validate exported YOLO dataset
python -m src.export.validate_yolo_dataset --dataset-dir data/yolo_dataset/exp_b_video_split

# 6. Train YOLO11n
python -m src.training.train \
  --data-yaml data/yolo_dataset/exp_b_video_split/data.yaml \
  --experiment-name exp_b_video_split \
  --split-strategy video_level

# 7. Evaluate strictly on held-out test split
python -m src.evaluation.evaluate \
  --weights reports/experiments/exp_b_video_split/weights/best.pt \
  --data-yaml data/yolo_dataset/exp_b_video_split/data.yaml \
  --split test \
  --eval-name eval_exp_b_video_split
```

### Automated Tests & Optional Streamlit UI
```bash
pytest
streamlit run app/streamlit_app.py
```

---

## 8. Git Workflow & MLOps Versioning
The repository implements full GitFlow branching (`main`, `develop`, and 8 `feature/*` branches) with `--no-ff` merge commits, JSON dataset/experiment manifests, and `.gitignore` exclusions for heavy binaries. See [docs/GIT_WORKFLOW.md](docs/GIT_WORKFLOW.md) and [reports/git/git_branch_history.txt](reports/git/git_branch_history.txt).

---

## 9. Expected Outputs
- **Tables (`reports/tables/`):** `sampling_rate_duplicate_comparison.csv`, `split_leakage_comparison.csv`, `model_evaluation_comparison.csv`, `pipeline_run_summary.json`
- **Figures (`reports/figures/`):** `sampling_rate_vs_duplicate_ratio.png`, `duplicate_frame_examples.png`, `random_vs_video_leakage.png`, `dataset_distribution.png`, `model_evaluation_comparison.png`
- **Training & Evaluation (`reports/experiments/`):** Training curves, `confusion_matrix.png`, `experiment_manifest.json`, `evaluation_metrics.json`

---

## 10. Key Limitations
1. UA-DETRAC lacks traffic violation labels; real violation detection requires annotated junction-specific clips with signal/lane context.
2. Synthetic sample-data results verify pipeline behavior but do not substitute for real-world traffic generalization metrics.
3. Perceptual hashing detects visual frame redundancy but does not incorporate camera-geometry or vehicle-tracking trajectory features.
4. Local CPU training is limited to small subsets/image sizes; full UA-DETRAC training requires GPU execution (e.g., Google Colab T4).
