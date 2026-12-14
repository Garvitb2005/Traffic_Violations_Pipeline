# Git Workflow & MLOps Collaboration Guide

This document describes the actual Git branching, committing, merging, and GitHub publishing workflow implemented in `traffic-violation-pipeline`.

---

## 1. Git Installation & Initial Setup
Verify Git is installed and configure your author identity:
```bash
git --version
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"
```

---

## 2. Branching Architecture
The repository follows a structured **GitFlow-inspired** branching model:

```mermaid
gitGraph
    commit id: "chore: init project & configs"
    branch develop
    checkout develop
    branch feature/frame-extraction
    commit id: "feat: frame extraction & UA-DETRAC setup"
    checkout develop
    merge feature/frame-extraction
    branch feature/duplicate-detection
    commit id: "feat: pHash duplicate detection"
    checkout develop
    merge feature/duplicate-detection
    branch feature/data-splitting
    commit id: "feat: random vs video split"
    checkout develop
    merge feature/data-splitting
    branch feature/annotation
    commit id: "feat: annotation validation & guide"
    checkout develop
    merge feature/annotation
    branch feature/yolo-export
    commit id: "feat: YOLO export & validator"
    checkout develop
    merge feature/yolo-export
    branch feature/model-training
    commit id: "feat: YOLO11n training pipeline"
    checkout develop
    merge feature/model-training
    branch feature/evaluation
    commit id: "feat: evaluation, tests, UI & experiments"
    checkout develop
    merge feature/evaluation
    branch feature/documentation
    commit id: "docs: README, report, viva & git docs"
    checkout develop
    merge feature/documentation
    checkout main
    merge develop
```

### Active Branches in Repository
- `main`: Production-ready, stable release branch.
- `develop`: Integration branch where completed features are merged and tested.
- `feature/frame-extraction`: OpenCV frame extractor, UA-DETRAC XML parser, sample generator.
- `feature/duplicate-detection`: Perceptual hashing (pHash), Hamming clustering, image validation.
- `feature/data-splitting`: Experiment A (random) vs. Experiment B (video-level) splitting and leakage quantification.
- `feature/annotation`: YOLO label validator, coordinate normalizer, CVAT/Roboflow guide.
- `feature/yolo-export`: Automated YOLO dataset export, leakage guard, `data.yaml`, dataset manifest.
- `feature/model-training`: Ultralytics YOLO11n training loop, device resolution, experiment manifests.
- `feature/evaluation`: Held-out test evaluation, plots, notebooks, pytest suite, Streamlit app, pipeline runner.
- `feature/documentation`: README, technical report, viva Q&A, presentation outline, Git verification logs.

---

## 3. Commands Used in Actual Workflow

### Repository Initialization & `develop` Setup
```bash
git init
git branch -M main
git add .gitignore requirements.txt LICENSE pyproject.toml README.md configs/ data/ models/ reports/ src/__init__.py src/utils/
git commit -m "chore: initialize project structure, configs, and core utilities"
git checkout -b develop
```

### Feature Branch Development Pattern
Each module was implemented on an isolated branch created from `develop`:
```bash
git checkout -b feature/frame-extraction
# Implement src/extraction/*, scripts/generate_sample_data.py, docs/DATASET_ACQUISITION.md
git add src/extraction/ scripts/generate_sample_data.py docs/DATASET_ACQUISITION.md
git commit -m "feat: implement video frame extraction, UA-DETRAC setup, and sample generator"
git checkout develop
git merge --no-ff feature/frame-extraction -m "merge: integrate feature/frame-extraction into develop"
```

Using `--no-ff` preserves explicit merge commits so the feature branch topology remains visible in `git log --graph`.

### Conflict Resolution Procedure
If two feature branches edit the same lines (for example, `configs/config.yaml` or `.gitignore`):
1. Pull or merge `develop` into the feature branch: `git merge develop`.
2. Inspect conflicted files (`git status`), locate `<<<<<<<`, `=======`, `>>>>>>>` markers, and retain the valid configuration.
3. Re-run `pytest` to confirm integration passes.
4. Stage resolved files (`git add <file>`) and finalize (`git commit`).

---

## 4. Actual Commit History (Captured Prior to Final Documentation Merge)
```text
*   2fe0fff (develop) merge: integrate feature/evaluation into develop
|\
| * 5df9304 (feature/evaluation) feat: implement evaluation, visualizations, tests, Streamlit UI, and sample experiments
|/
*   a7106e3 merge: integrate feature/model-training into develop
|\
| * 692f1d1 (feature/model-training) feat: implement reproducible Ultralytics YOLO training pipeline
|/
*   51a9b99 merge: integrate feature/yolo-export into develop
|\
| * 5925a9d (feature/yolo-export) feat: implement automated YOLO format exporter and dataset validator
|/
*   58312c2 merge: integrate feature/annotation into develop
|\
| * 7b91860 (feature/annotation) feat: implement annotation validation and CVAT/Roboflow annotation guide
|/
*   581b133 merge: integrate feature/data-splitting into develop
|\
| * 5a0a6cc (feature/data-splitting) feat: implement random frame vs video-level splitting and leakage metrics
|/
*   b30df23 merge: integrate feature/duplicate-detection into develop
|\
| * 1f3b6c8 (feature/duplicate-detection) feat: implement perceptual hash near-duplicate detection and image validation
|/
*   94c2692 merge: integrate feature/frame-extraction into develop
|\
| * 41a57d3 (feature/frame-extraction) feat: implement video frame extraction, UA-DETRAC setup, and sample generator
|/
* 337ddd6 (main) chore: initialize project structure, configs, and core utilities
```
*(The complete post-merge log including `feature/documentation` → `develop` → `main` is archived in `reports/git/git_branch_history.txt`.)*

---

## 5. GitHub Publishing & Pull Request Workflow
Local Git history is complete; remote GitHub publishing requires an empty repository on GitHub and user authentication.

### Step 1: Create Remote Repository & Push All Branches
```bash
git remote add origin https://github.com/<USERNAME>/traffic-violation-pipeline.git
git push -u origin main
git push -u origin develop
git push --all origin
```

### Step 2: Collaborator Pull Request Workflow
1. Fork or clone the repository and check out `develop`: `git checkout develop && git pull origin develop`.
2. Create a feature branch: `git checkout -b feature/<my-task>`.
3. Commit incremental changes with conventional prefixes (`feat:`, `fix:`, `docs:`, `test:`, `chore:`).
4. Run `pytest` locally before pushing: `git push -u origin feature/<my-task>`.
5. Open a Pull Request on GitHub targeting `develop` (never directly to `main`), attach test outputs/metrics, and squash or merge (`--no-ff`) after review.
6. Periodically promote tested `develop` milestones into `main` via release PRs.
