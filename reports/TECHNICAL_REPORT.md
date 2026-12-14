# Technical Report: Video-to-Dataset Pipeline for Traffic Violations

**Course:** Applied Data Science & Emerging Technologies  
**Subject:** Feature Engineering & MLOps (Case Study No. 19)  
**Project:** Video-to-Dataset Pipeline for Traffic Violations  

---

## 1. Abstract
Modern computer vision pipelines frequently fail in production not because of weak neural architectures, but due to poor data engineering: unlabeled temporal redundancy, train-test contamination, and irreproducible ad-hoc workflows. This project implements a modular, configuration-driven **Video-to-Dataset Pipeline for Traffic Violations** that converts raw traffic videos into validated, leakage-free Ultralytics YOLO datasets. Using OpenCV frame sampling across multiple intervals (`0.5s`, `1.0s`, `2.0s`), 64-bit perceptual hashing (**pHash**) for near-duplicate removal, and strict video-level dataset partitioning, the system eliminates cross-split source-video overlap. On a controlled 10-clip synthetic traffic verification dataset (sample-data mode), random frame splitting suffered **80.0% source-video overlap** and **50.0% test contamination**, inflating YOLO11n test `mAP@50` to **0.9950**, whereas leakage-corrected video-level splitting achieved **0.0% source-video overlap** and revealed a realistic unseen-clip `mAP@50` of **0.8150** (F1 = **0.8841**). All code, experiments, tests, and manifests are version-controlled using GitFlow branching (`main`, `develop`, and eight `feature/*` branches). Experiments on the full real-world UA-DETRAC benchmark are documented and marked **pending manual dataset acquisition and annotation**.

---

## 2. Introduction
Traffic surveillance cameras continuously record road intersections, producing thousands of correlated frames per minute. Converting raw video streams into reliable training datasets for vehicle and violation detection requires careful Feature Engineering and MLOps discipline. Unlike static image benchmarks where each image originates from an independent scene, consecutive video frames share identical camera viewpoints, lighting conditions, road geometry, and nearly static vehicles waiting at signals. Treating video frames as independent and identically distributed (i.i.d.) samples violates fundamental statistical assumptions of supervised learning and invalidates offline evaluation metrics.

---

## 3. Problem Statement
Building a trustworthy object detection pipeline from traffic videos requires solving four coupled engineering problems:
1. **Sampling & Redundancy:** High-frequency frame extraction produces high duplicate ratios, inflating storage and manual labeling costs.
2. **Data Leakage & Look-Ahead Bias:** Frame-level random splitting leaks frames from the same video clip across training, validation, and test partitions.
3. **Dataset Scope & Integrity:** Public benchmarks such as UA-DETRAC provide vehicle bounding boxes, not traffic violation annotations; claiming violation detection without visual evidence introduces invalid labels.
4. **Reproducibility:** Manual notebook execution without configuration management, manifests, or Git branching breaks auditability.

---

## 4. Objectives
- Build an automated OpenCV frame extraction module supporting `.mp4`, `.avi`, `.mov`, `.mkv` clips and configurable sampling rates (`0.5s`, `1.0s`, `2.0s`).
- Implement perceptual hash (`pHash`) duplicate detection separating exact byte duplicates from near-duplicates without deleting original frames.
- Quantify source-video overlap, duplicate contamination, and model `mAP` differences between random frame splitting (Experiment A) and video-level splitting (Experiment B).
- Establish a validated CVAT/Roboflow annotation workflow and automated YOLO dataset exporter with built-in leakage safeguards.
- Train and evaluate Ultralytics `YOLO11n` strictly holding out the `test` split from training and tuning.
- Implement full GitFlow version control, automated `pytest` tests, and lightweight JSON experiment manifests.

---

## 5. Methodology & System Architecture
The pipeline is structured into seven decoupled Python packages under `src/`:
- `src/utils`: YAML configuration loader (`configs/config.yaml`, `configs/classes.yaml`), logging, and JSON manifest versioning (`get_git_revision()`, `create_manifest()`).
- `src/extraction`: OpenCV frame extractor (`extract_frames.py`) and UA-DETRAC XML parser / video validator (`dataset_setup.py`).
- `src/preprocessing`: Image integrity checks (`image_validation.py`) and pHash near-duplicate clustering (`duplicate_detection.py`).
- `src/splitting`: Random frame-level vs. deterministic video-level splitting and leakage auditing (`dataset_split.py`).
- `src/annotation`: Coordinate conversion and YOLO bounding box validator (`annotation_validation.py`).
- `src/export`: Ultralytics folder exporter, `data.yaml` generator, leakage guard, and pre-training validator (`yolo_export.py`, `validate_yolo_dataset.py`).
- `src/training` & `src/evaluation`: Reproducible `YOLO11n` training (`train.py`), held-out test evaluation (`evaluate.py`), and Seaborn/Matplotlib visualization (`visualizations.py`).

### Dataset Scope Investigation (UA-DETRAC)
Inspection of the **UA-DETRAC** benchmark confirms it contains 100 traffic surveillance sequences (~140,000 pre-extracted JPEG frames at 960×540, 25 FPS) with custom XML annotations (`Insight-MVT_Annotation_Train/` and `Insight-MVT_Annotation_Test/`) covering vehicle categories (`car`, `bus`, `van`, `others`). Because the original institutional server (`detrac-db.rit.albany.edu`) is inactive and community mirrors (Kaggle/Hugging Face) require manual access, automatic unauthenticated downloading is not assumed. Instead, `dataset_setup.py` processes any user-supplied UA-DETRAC directory and maps vehicle categories to the four configurable classes (`0: car`, `1: motorcycle`, `2: bus`, `3: truck`). Crucially, UA-DETRAC contains **no traffic violation labels**; therefore, optional violation classes remain disabled unless faculty-recorded junction videos supply verifiable visual evidence.

---

## 6. Feature Engineering Implementation

### Sampling Rate & Temporal Autocorrelation
Video frames extracted at short intervals (e.g., `0.5s`) exhibit strong temporal correlation—especially when vehicles queue at red signals. Using `imagehash.phash` (8×8 DCT, 64-bit signature) and SHA-256 checksums, the pipeline distinguishes:
- **Exact Duplicates:** Identical SHA-256 byte digests.
- **Near-Duplicates:** Distinct files with Hamming distance $d \le 6$ (configurable).

Redundancy is quantified as:
$$\text{Duplicate Ratio (\%)} = \frac{\text{Number of Redundant Frames}}{\text{Total Extracted Frames}} \times 100$$

To accelerate comparison on larger datasets, `detect_duplicates()` pairs $O(N)$ SHA-256 indexing with a hybrid temporal-window + 4×16-bit LSH band candidate index and Disjoint-Set (Union-Find) grouping. Original extracted images are strictly preserved; unique representative frames are copied to a separate `data/processed/filtered_frames/` directory.

### Preventing Target Leakage & Look-Ahead Bias
1. **Look-Ahead Bias:** In frame-level random splits, frame $t+k$ from a video can enter training while frame $t$ is evaluated in testing, giving the model future temporal knowledge of vehicle positions and lighting. Video-level grouping guarantees all frames of a video stay in one split.
2. **Target Leakage & Contamination:** By hashing every frame and computing minimum cross-split Hamming distances between evaluation frames and training frames, `measure_split_leakage()` directly flags memorized frames prior to training.
3. **Held-Out Test Isolation:** `YOLO11n` validation during training uses only `val`, while `evaluate.py` evaluates `best.pt` strictly once on `split="test"`.

---

## 7. MLOps & Computer Vision Implementation
- **Git Branching:** The repository was initialized on `main`, branched to `develop`, and developed across eight dedicated branches (`feature/frame-extraction`, `feature/duplicate-detection`, `feature/data-splitting`, `feature/annotation`, `feature/yolo-export`, `feature/model-training`, `feature/evaluation`, `feature/documentation`), each integrated via `--no-ff` merges.
- **Configuration & Version Tracking:** All paths, thresholds, split seeds (`42`), and hyperparameters live in `configs/config.yaml` and `configs/classes.yaml`. Every export and training run emits a JSON manifest recording Git branch/commit hash, dataset version, sampling interval, split strategy, and metrics.
- **Automated Verification:** Sixteen `pytest` unit/integration tests validate extraction, corrupted video handling, pHash grouping, zero video-overlap invariants, coordinate conversion, and leakage-blocking export guards.

---

## 8. Experimental Results & Leakage Analysis

> **Important Disclosure:** The quantitative metrics reported below were measured by executing the complete pipeline on the **10-clip Synthetic Sample Verification Dataset** (`sample-synthetic-traffic`, 8.0s/clip at 10 FPS, 4 vehicle classes). **Real-world UA-DETRAC / faculty junction video model training and evaluation remain PENDING manual dataset download/annotation.**

### A. Sampling Rate vs. Duplicate Ratio (Sample-Data Mode)
| Sampling Interval | Total Frames | Unique Frames | Redundant Frames | Exact Duplicates | Near-Duplicates | Duplicate Ratio (%) |
|---:|---:|---:|---:|---:|---:|---:|
| **0.5 s** | 160 | 69 | 91 | 30 | 61 | **56.88%** |
| **1.0 s** | 80 | 43 | 37 | 12 | 25 | **46.25%** |
| **2.0 s** | 40 | 27 | 13 | 0 | 13 | **32.50%** |

Increasing the sampling interval from `0.5s` to `2.0s` monotonically lowered redundancy from **56.88%** to **32.50%**, confirming that `1.0s` offers a practical balance between vehicle state coverage (43 unique frames) and deduplication savings (37 redundant frames removed before labeling).

### B. Data Leakage Comparison (at 1.0s Interval, 80 Frames Across 10 Videos)
| Split Strategy | Train / Val / Test Frames | Source-Video Overlap (%) | Val Contamination (%) | Test Contamination (%) | Overall Eval Contamination (%) |
|---|---|---:|---:|---:|---:|
| **Experiment A: Random Frame Split (Leaky)** | 56 / 12 / 12 | **80.0%** (8/10 videos) | 41.67% | **50.0%** | **45.83%** |
| **Experiment B: Video-Level Split** | 48 / 16 / 16 | **0.0%** (0/10 videos) | 25.0% | **12.5%** | **18.75%** |

Random splitting placed frames from 8 out of 10 source videos across multiple splits (`train∩test = 6` videos), resulting in **50.0% test contamination** (mean minimum Hamming distance to train = `7.0`). Video-level splitting completely eliminated source-video overlap (**0.0%**) and raised mean test-to-train Hamming distance to `13.88`. Note that after deduplication (`43` unique frames), Experiment B exported `25` train (6 videos), `7` val (2 videos), and `11` test (2 videos) images with **0.0% video overlap**.

### C. YOLO11n Model Evaluation on Held-Out Test Split (25 Epochs, `imgsz=320`, CPU)
| Experiment | Test Images / Boxes | mAP@50 | mAP@50-95 | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|---:|---:|
| **Exp A: Random Frame Split (Leaky)** | 12 / 48 | **0.9950** | **0.9394** | 1.0000 | 1.0000 | 1.0000 |
| **Exp B: Video-Level Split (Leakage-Corrected)** | 11 / 44 | **0.8150** | **0.6900** | 0.9615 | 0.8182 | 0.8841 |

**Leakage Analysis:** Experiment A achieved near-perfect scores (`mAP@50 = 0.9950`, `mAP@50-95 = 0.9394`) because 50% of its test frames were near-duplicates of training frames from the same 6 overlapping videos. When evaluated on completely unseen videos in Experiment B, `mAP@50` dropped by **0.1800** (to `0.8150`) and `mAP@50-95` dropped by **0.2494** (to `0.6900`), driven mainly by lower recall on `truck` (`0.636`) and `car` (`0.727`) in unseen scene colorings. This proves why leakage-corrected video-level splitting is essential for realistic generalization estimates.

### D. Real-World Dataset Status
- **UA-DETRAC / Faculty Clips:** **Pending Manual Acquisition & Annotation.** Once raw clips or UA-DETRAC folders are placed in `data/raw/`, running `scripts/run_full_pipeline.py` updates all tables and figures automatically.

---

## 9. Limitations
1. **Violation Evidence Gap:** Standard vehicle datasets (including UA-DETRAC) lack signal-state, lane-geometry, and helmet metadata needed to classify traffic violations without custom multi-stage logic or junction-specific annotations.
2. **Sample-Data Domain Gap:** Synthetic sample runs verify pipeline correctness and leakage mechanics, but rendered shapes lack real-world occlusion, motion blur, headlights, and weather variation.
3. **Hardware & Dataset Scale:** Local CPU training is practical only for lightweight verification runs; full-scale UA-DETRAC training requires GPU resources (e.g., Google Colab T4).
4. **Small Video Count Sensitivity:** With few source videos (`<10`), video-level splits can exhibit class or scene imbalance depending on which clips land in `val` or `test`.

---

## 10. Future Scope
- Integrate **ByteTrack / BoT-SORT** multi-object tracking with virtual stop-line polygons and traffic-light state detectors to infer red-light jumping and wrong-way violations dynamically.
- Add **DVC (Data Version Control)** or cloud object storage hooks alongside JSON manifests for large video archives.
- Implement scene-stratified video splitting (balancing weather, lighting, and vehicle density across `train`/`val`/`test`).
- Export trained models to ONNX/TensorRT for real-time edge deployment on roadside units.

---

## 11. Conclusion
This project demonstrates that rigorous Feature Engineering and MLOps practices directly govern computer vision trustworthiness. By combining configurable OpenCV sampling, perceptual-hash deduplication, strict video-level partitioning, automated YOLO validation, and GitFlow branch discipline, the pipeline prevents silent data leakage and provides honest, reproducible evaluation metrics suitable for real-world traffic analytics.
