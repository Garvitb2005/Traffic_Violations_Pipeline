# Dataset Acquisition Guide

## 1. UA-DETRAC Dataset Investigation

### Overview
**UA-DETRAC** (University at Albany DEtection and TRACking) is an open academic benchmark containing **100 real-world traffic surveillance sequences** (~140,000 frames at 960×540 resolution, 25 FPS) with ~1.21 million labeled vehicle bounding boxes.

### Important Scope Clarification
- **What UA-DETRAC Provides:** Vehicle detection bounding boxes (`[left, top, width, height]`), tracking IDs, occlusion/truncation metadata, weather/illumination tags, and vehicle categories (`car`, `bus`, `van`, `others` / `truck`).
- **What UA-DETRAC Does NOT Provide:** Traffic violation annotations (e.g., red-light jumping, helmet violations, wrong-way driving, speed limits).
- **Project Scope Implication:** Vehicle detection alone does **not** prove a traffic violation occurred. On UA-DETRAC, this pipeline trains and evaluates **multi-class traffic vehicle detection** (`car`, `motorcycle`, `bus`, `truck`). Violation-specific classes in `configs/classes.yaml` (`optional_violation_classes`) are kept disabled by default and should only be enabled when faculty-recorded junction videos show unambiguous visual evidence of violations.

### Download Sources & Access Status
- **Original Institutional Host (`detrac-db.rit.albany.edu`):** The original University at Albany hosting site is no longer reliably active, so automatic unauthenticated downloading from the original host is unavailable.
- **Community Mirrors:**
  - **Kaggle:** Search for `UA-DETRAC` (requires a free Kaggle account / `kaggle.json` API token).
  - **Hugging Face Datasets:** Mirrors such as `abhineet123/ua_detrac` or `xujiazhen/ua_detrac`.
- **Format Provided:** UA-DETRAC distributes **pre-extracted JPEG image frames** organized by sequence (`MVI_20011/img00001.jpg`, etc.) plus **XML annotation files** (`Insight-MVT_Annotation_Train/`, `Insight-MVT_Annotation_Test/`), rather than raw `.mp4` videos.

### Expected Directory Layout
```text
UA-DETRAC/
├── Insight-MVT_Annotation_Train/
│   ├── MVI_20011.xml
│   └── ...
├── Insight-MVT_Annotation_Test/
│   └── ...
├── MVI_Train/
│   ├── MVI_20011/
│   │   ├── img00001.jpg
│   │   └── ...
│   └── ...
└── MVI_Test/
    └── ...
```

### Licensing & Citation
UA-DETRAC is released for **academic research and non-commercial educational use**. If used in your report or paper, cite:
> Longyin Wen, Dawei Du, Zhaowei Cai, Zhen Lei, Ming-Ching Chang, Honggang Qi, Jongwoo Lim, Ming-Hsuan Yang, Siwei Lyu, *"UA-DETRAC: A New Benchmark and Protocol for Multi-Object Detection and Tracking"*, Computer Vision and Image Understanding (CVIU), 2020.

---

## 2. Using UA-DETRAC in This Pipeline (Manual Download + Setup Script)
1. Download UA-DETRAC from Kaggle or Hugging Face and extract it to a local folder (for example, `data/raw/UA-DETRAC`).
2. Run the ingestion script to sample frames at your desired interval and parse the XML annotations into YOLO `.txt` labels:
   ```bash
   python -m src.extraction.dataset_setup --mode ua-detrac --source-dir data/raw/UA-DETRAC --interval 1.0
   ```

---

## 3. Using Faculty-Recorded Traffic Videos (`.mp4`, `.avi`, `.mov`, `.mkv`)
1. Place raw traffic clips inside `data/raw/` (never commit large video files to Git).
2. Validate codecs and readability:
   ```bash
   python -m src.extraction.dataset_setup --mode validate-videos --source-dir data/raw
   ```
3. Extract frames at 0.5s, 1.0s, and 2.0s sampling intervals:
   ```bash
   python -m src.extraction.extract_frames --input data/raw --all-intervals
   ```

---

## 4. Sample-Data Mode (Pipeline Verification Without Full Dataset)
To verify and test the entire pipeline end-to-end without manual downloads, run:
```bash
python scripts/generate_sample_data.py --videos-dir data/raw/sample_videos --num-videos 8 --duration 6.0
```
**Note:** Sample mode generates clearly labeled synthetic road scenes for functional testing and demonstration only; synthetic results must never be reported as real-world UA-DETRAC accuracy.
