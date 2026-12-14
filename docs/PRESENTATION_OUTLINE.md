# 10-Minute Presentation Outline & Live Git Viva Guide

**Title:** Video-to-Dataset Pipeline for Traffic Violations (Case Study No. 19)  
**Target Duration:** 10 Minutes (8 slides + 2-minute live Git/code demo)

---

## Slide-by-Slide Outline

### Slide 1: Title & Problem Statement (1.0 min)
- **Title:** Video-to-Dataset Pipeline for Traffic Violations — Feature Engineering & MLOps.
- **Core Problem:** Raw surveillance videos cannot be fed blindly into random train/test splits; frame redundancy and source-video overlap inflate `mAP` and break deployment generalization.

### Slide 2: End-to-End Pipeline Architecture (1.0 min)
- Show flow: `Video (.mp4/.avi/.mov / UA-DETRAC) → OpenCV Frame Extraction → pHash Deduplication → Video-Level Splitting → CVAT/Roboflow Validation → YOLO Export → YOLO11n Training → Held-Out Test Evaluation`.
- Highlight modular `src/` package layout and YAML config management (`configs/config.yaml`, `configs/classes.yaml`).

### Slide 3: Dataset Investigation & Scope Honesty (1.0 min)
- **UA-DETRAC:** 100 sequences, ~140k frames, XML bounding boxes (`car`, `bus`, `van`, `others`).
- **Key Distinction:** UA-DETRAC has vehicle labels, **not** violation labels. Optional violation classes remain disabled unless footage provides clear visual evidence.
- Three ingestion modes: UA-DETRAC XML setup, faculty clips, and synthetic sample-data verification mode.

### Slide 4: Feature Engineering — Sampling Rates & pHash Deduplication (1.5 min)
- Show `reports/figures/sampling_rate_vs_duplicate_ratio.png` and `duplicate_frame_examples.png`.
- Explain exact (SHA-256) vs. near-duplicate (64-bit pHash, Hamming distance `<= 6`).
- Present measured sample-mode redundancy: **56.88%** (`0.5s`) → **46.25%** (`1.0s`) → **32.50%** (`2.0s`).
- Emphasize non-destructive filtering (originals preserved; unique frames copied separately).

### Slide 5: Data Leakage Experiment — Random vs. Video-Level Split (1.5 min)
- Show `reports/figures/random_vs_video_leakage.png`.
- **Experiment A (Random Frame Split):** **80.0%** source-video overlap, **50.0%** test contamination.
- **Experiment B (Video-Level Split):** **0.0%** source-video overlap, **12.5%** raw / **0.0%** post-dedup overlap.
- Explain look-ahead bias and target leakage conceptually.

### Slide 6: YOLO11n Results & Leakage-Corrected mAP (1.5 min)
- Show `reports/figures/model_evaluation_comparison.png` and `confusion_matrix.png`.
- **Sample-Mode Results (25 epochs, CPU):**
  - Exp A (Leaky): `mAP@50 = 0.9950`, `mAP@50-95 = 0.9394`, `F1 = 1.0000`
  - Exp B (Leakage-Corrected): `mAP@50 = 0.8150`, `mAP@50-95 = 0.6900`, `F1 = 0.8841`
- Clearly label these as synthetic sample-mode verification metrics; real UA-DETRAC training runs via Google Colab GPU after manual download.

### Slide 7: MLOps, GitFlow Branching & Versioning (1.5 min)
- Show Mermaid GitFlow diagram (`main`, `develop`, 8 `feature/*` branches).
- Highlight `.gitignore`, 16 passing `pytest` tests, and `experiment_manifest.json` tracking Git commit + dataset version + seed.
- **Live Terminal Viva Demo (Commands below).**

### Slide 8: Limitations, Future Scope & Conclusion (1.0 min)
- Limitations: Violation evidence requirement, synthetic vs. real domain gap, local CPU compute limits.
- Future Scope: ByteTrack trajectory tracking + virtual stop-line + signal state logic + ONNX export.

---

## Live Viva Demonstration Commands (Run in Terminal During Q&A)

```bash
# 1. Navigate to project root
cd traffic-violation-pipeline

# 2. Prove clean working tree and inspect all branches
git status
git branch -a

# 3. Display visual commit & merge DAG
git log --oneline --graph --decorate --all

# 4. Run automated unit & integration tests (16 tests)
.venv/bin/pytest

# 5. Show leakage-guard test or saved evidence
cat reports/git/git_branch_history.txt
cat reports/tables/model_evaluation_comparison.csv
```
