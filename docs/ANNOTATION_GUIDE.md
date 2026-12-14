# Image Annotation Workflow Guide (CVAT / Roboflow)

## 1. Object Detection Classes
Configured in `configs/classes.yaml`:
- `0`: `car`
- `1`: `motorcycle`
- `2`: `bus`
- `3`: `truck`

> **Evidence Rule:** Do **not** invent traffic violation labels (e.g., `red_light_violation`, `no_helmet`) unless the video frame provides clear, unambiguous visual evidence (visible signal phase, stop line, or rider headgear). Keep `optional_violation_classes.enabled: false` when annotating general vehicle datasets such as UA-DETRAC.

---

## 2. Option A: Annotating with CVAT (Open-Source)
1. **Launch CVAT** (free Community Edition at `https://app.cvat.ai` or local Docker setup).
2. **Create Project:**
   - Name: `Traffic_Violation_Detection`
   - Add Labels: `car`, `motorcycle`, `bus`, `truck` (in exact order `0, 1, 2, 3`).
3. **Create Task & Import Images:**
   - Upload **only deduplicated frames** from `data/processed/filtered_<interval>/` (or `filtered_frames_metadata.csv`) so annotators do not waste time labeling near-duplicate frames.
   - Set **Image Quality** to `95` and disable automatic splitting inside CVAT (we enforce leakage-free video-level splitting in Python).
4. **Draw Bounding Boxes:**
   - Use the **Rectangle (Box)** tool (`N` shortcut in CVAT).
   - Draw tight bounding boxes around every visible vehicle > 15 px wide.
   - Label occluded vehicles only if at least ~30% of the vehicle body is visible.
5. **Export Annotations:**
   - Click **Menu → Export task dataset**.
   - Format: **YOLO 1.1**.
   - Extract the downloaded `.zip` and copy all `.txt` files into `data/annotations/`.

---

## 3. Option B: Annotating with Roboflow (Free Tier)
1. Create a free account at `https://app.roboflow.com`.
2. Create an **Object Detection** project with classes `car`, `motorcycle`, `bus`, `truck`.
3. Upload filtered images from `data/processed/filtered_<interval>/`.
4. Annotate bounding boxes using the Box tool.
5. Generate a dataset version **without** Roboflow random split or augmentations (assign 100% to a single bucket and let our pipeline perform deterministic video-level splitting).
6. Export as **YOLOv8 / YOLO11** format and place `.txt` label files in `data/annotations/`.

---

## 4. Automated Post-Annotation Validation
Before exporting to the final YOLO folder structure, validate every image-label pair:
```bash
python -m src.annotation.annotation_validation \
  --metadata data/processed/filtered_frames_metadata.csv \
  --labels-dir data/annotations \
  --report-json reports/tables/annotation_validation_report.json
```
This checks:
- Matching `.txt` file existence for every image.
- Valid integer class IDs matching `configs/classes.yaml`.
- Normalized `[0, 1]` coordinates and minimum bounding box area.
- Image readability and dimensions.
- Empty label counts (background frames without vehicles).
