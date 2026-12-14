# Viva Preparation: Questions & Answers (Case Study No. 19)

### Section 1: Video Processing, OpenCV & Sampling Rates

**Q1. Why do we extract frames at fixed time intervals (0.5s, 1s, 2s) instead of processing every frame of a 25–30 FPS traffic video?**  
**A:** At 30 FPS, a 10-second clip contains 300 frames where adjacent frames differ by only 33 milliseconds. Processing all frames creates massive storage overhead, redundant manual labeling effort, and severe overfitting to static backgrounds without adding meaningful vehicle diversity.

**Q2. How does OpenCV calculate which frames to save for a given sampling interval?**  
**A:** Using `cap.get(cv2.CAP_PROP_FPS)`, we compute `frame_step = max(1, round(fps * sampling_interval_sec))`. Every frame where `frame_idx % frame_step == 0` is saved with its exact timestamp `frame_idx / fps`.

**Q3. How does your pipeline handle corrupted videos or missing FPS metadata?**  
**A:** `extract_frames_from_video()` checks `cap.isOpened()` and verifies readable frames. Corrupted/missing videos are logged with status `"corrupted"` or `"missing"` in the extraction stats JSON without crashing the batch job. If a container reports `fps <= 0` or `> 240`, it safely falls back to `25.0 FPS`.

**Q4. Why do we preserve original image quality (`jpeg_quality=95`) and store source metadata (`video_id`, `frame_id`, `timestamp`)?**  
**A:** High compression degrades small bounding box edges (e.g., distant motorcycles), hurting YOLO recall. Storing `video_id` and `frame_id` in CSV enables video-level grouping, temporal ordering, and full auditability back to the raw footage.

**Q5. What trade-off did your experiments observe between 0.5s, 1.0s, and 2.0s sampling intervals?**  
**A:** On our 10-clip sample run, `0.5s` yielded 160 frames with a **56.88%** duplicate ratio, `1.0s` yielded 80 frames with **46.25%**, and `2.0s` yielded 40 frames with **32.50%**. Faster sampling increases redundancy; slower sampling reduces duplicates but risks missing brief violation events.

---

### Section 2: Perceptual Hashing (pHash) & Duplicate Detection

**Q6. What is perceptual hashing (pHash), and how does it differ from cryptographic hashing (MD5/SHA-256)?**  
**A:** Cryptographic hashes (SHA-256) exhibit an avalanche effect—changing a single pixel or JPEG compression byte completely changes the digest. Perceptual hash (pHash) applies a Discrete Cosine Transform (DCT) to a grayscale resized image and encodes low-frequency structural bits into a 64-bit fingerprint, so visually similar frames produce nearly identical hashes.

**Q7. What is Hamming distance in the context of 64-bit pHash?**  
**A:** Hamming distance is the number of bit positions at which two equal-length binary hashes differ (`(hash_a ^ hash_b).bit_count()`). A distance of `0` means identical perceptual structure, while small distances (e.g., `<= 6`) indicate near-duplicate frames.

**Q8. How does your pipeline distinguish exact duplicates from near-duplicates?**  
**A:** We compute both SHA-256 byte digests and 64-bit pHash. Frames matching an earlier frame's SHA-256 are classified as `exact_duplicate`, whereas distinct files whose pHash Hamming distance is `<= threshold` (e.g., `<= 6`) are classified as `near_duplicate`.

**Q9. How is Duplicate Ratio defined mathematically?**  
**A:** $\text{Duplicate Ratio (\%)} = (\text{Number of Redundant Frames} / \text{Total Extracted Frames}) \times 100$, where redundant frames equal total frames minus unique group representatives.

**Q10. Why do you never delete original frames automatically during deduplication?**  
**A:** Deleting original frames is irreversible and breaks reproducibility if we later change the Hamming threshold or need temporal sequences for tracking. Instead, we preserve `data/extracted/` untouched and materialize unique frames into `data/processed/filtered_frames/`.

**Q11. How do you make near-duplicate comparison efficient on large datasets?**  
**A:** Brute-force pairwise comparison is $O(N^2)$. Our `hybrid` mode uses $O(N)$ SHA-256 lookup, a temporal sliding window within each `video_id`, and 4×16-bit LSH band buckets alongside vectorized `uint64` XOR popcount lookup tables.

---

### Section 3: Data Leakage, Look-Ahead Bias & Splitting

**Q12. What is data leakage in a video-based computer vision pipeline?**  
**A:** Data leakage occurs when information from the validation or test distribution contaminates training—most commonly when frames from the same video clip appear in both `train` and `test`.

**Q13. What is look-ahead bias, and how can it happen in traffic video datasets?**  
**A:** Look-ahead bias happens when future observations leak into training before predicting earlier frames (e.g., training on frame `t=10s` and testing on frame `t=9s` of the same clip where the same vehicle and background appear). Video-level splitting prevents this completely.

**Q14. Why does random frame-level splitting produce artificially high mAP?**  
**A:** Neighboring frames share identical road textures, camera perspective, lighting, and nearly identical vehicle pixels. The detector memorizes clip-specific patterns rather than learning generalizable vehicle features. In our experiment, random splitting inflated `mAP@50` to **0.9950** with **80% source-video overlap** and **50% test contamination**, whereas unseen-video evaluation gave **0.8150**.

**Q15. How does video-level splitting guarantee zero train-test contamination by source?**  
**A:** It partitions the unique set of `video_id`s into disjoint `train`, `val`, and `test` sets first, and then maps every frame to its video's assigned split. `export_yolo_dataset()` enforces a strict check raising a `ValueError` if any `video_id` overlaps across splits.

**Q16. What happens in video-level splitting if there are very few videos (e.g., 2 or 3 videos)?**  
**A:** If `< 3` videos exist, a 3-way (`train`/`val`/`test`) video-level split is impossible without overlap, so our code raises an explicit `ValueError`. If `3–5` videos exist, `_allocate_counts()` ensures at least 1 video per split and logs a warning explaining the adjusted proportions.

**Q17. Why should the final test set NEVER be used for hyperparameter tuning or early stopping?**  
**A:** Using test metrics to select epochs, confidence thresholds, or architectures leaks test information into model design decisions, turning the test set into a second validation set and invalidating its unbiased generalization estimate.

---

### Section 4: Computer Vision, Annotation & YOLO

**Q18. What is UA-DETRAC, and why can't we claim it directly solves traffic violation detection?**  
**A:** UA-DETRAC is a vehicle detection and multi-object tracking benchmark (100 sequences, XML bounding boxes for `car`, `bus`, `van`, `others`). It contains **no** traffic signal states, helmet labels, or violation annotations. Detecting a vehicle alone does not establish a traffic violation.

**Q19. When is it valid to include violation classes like `red_light_violation` or `no_helmet_rider`?**  
**A:** Only when footage provides clear visual evidence (e.g., visible red signal + stop line + vehicle crossing, or clear rider head visibility). Otherwise, `optional_violation_classes.enabled` must stay `false` so labels are never fabricated.

**Q20. Explain the YOLO label `.txt` format.**  
**A:** Each line represents one object as `class_id x_center y_center width height`, where all four spatial coordinates are normalized to `[0, 1]` relative to image width and height.

**Q21. What checks does `annotation_validation.py` perform before YOLO export?**  
**A:** It checks matching `.txt` file existence, readable non-zero image dimensions, valid integer `class_id` against `configs/classes.yaml`, `[0, 1]` coordinate bounds, minimum box area, malformed lines, and empty label counts.

**Q22. Why did we choose Ultralytics YOLO11n?**  
**A:** `YOLO11n` (nano) has ~2.58M parameters and ~6.4 GFLOPs, making it fast enough for edge traffic cameras, CPU verification, and quick Google Colab GPU experimentation while maintaining strong detection accuracy.

**Q23. Define Precision, Recall, and F1-Score in object detection.**  
**A:** Precision $= TP / (TP + FP)$ measures how many predicted boxes are correct; Recall $= TP / (TP + FN)$ measures how many ground-truth vehicles were detected; F1-Score $= 2 \cdot P \cdot R / (P + R)$ is their harmonic mean.

**Q24. What is the difference between `mAP@50` and `mAP@50-95`?**  
**A:** `mAP@50` evaluates mean Average Precision across classes at an Intersection-over-Union (IoU) threshold of `0.50`. `mAP@50-95` averages AP across 10 IoU thresholds from `0.50` to `0.95` (step `0.05`), penalizing loose bounding box localization.

**Q25. What is a Confusion Matrix in YOLO evaluation?**  
**A:** It tabulates predicted classes vs. ground-truth classes (including a `background` row/column for false positives and missed detections), showing which vehicle classes get confused (e.g., `bus` vs. `truck`).

---

### Section 5: MLOps, Git Branching & Versioning

**Q26. Why did we separate `main`, `develop`, and `feature/*` branches instead of committing everything to `main`?**  
**A:** Keeping `main` stable, integrating features into `develop` first, and isolating each module in a `feature/*` branch allows parallel development, clean code review via Pull Requests, easy rollback, and clear milestone traceability.

**Q27. Why did we use `git merge --no-ff` when merging feature branches into `develop`?**  
**A:** `--no-ff` (no fast-forward) always creates an explicit merge commit even when linear history is possible, preserving the visual branch topology in `git log --graph`.

**Q28. What should NEVER be committed to Git in an ML project, and how did you enforce it?**  
**A:** Raw videos, extracted frame dumps, `.pt` model weights, `.venv/`, and temporary caches bloat Git history. Our `.gitignore` excludes `data/raw/*`, `data/extracted/*`, `data/processed/*`, `models/*.pt`, and `weights/` while keeping `.gitkeep`, configs, scripts, tests, and lightweight manifests tracked.

**Q29. How do you version datasets and experiments without committing gigabytes of images to Git?**  
**A:** Using lightweight JSON manifests (`dataset_manifest.json`, `experiment_manifest.json`) created by `src/utils/versioning.py` that capture the Git branch/commit hash, dataset version/source, sampling interval, split seed, split strategy, training config, and metrics.

**Q30. How would you resolve a merge conflict if two teammates modified `configs/config.yaml`?**  
**A:** Pull `develop` into the feature branch, inspect the `<<<<<<< / ======= / >>>>>>>` conflict markers, keep the required settings from both changes, re-run `pytest` to confirm valid YAML parsing, stage the file with `git add`, and commit the merge.

**Q31. What are the main limitations of this project?**  
**A:** (1) UA-DETRAC lacks violation annotations; (2) synthetic sample data cannot replace real-world lighting/occlusion generalization; (3) local CPU hardware restricts full-scale dataset training; (4) static frame-level pHash ignores multi-frame tracking geometry.

**Q32. How can this pipeline be extended to detect actual traffic violations?**  
**A:** By pairing YOLO vehicle/helmet detection with a multi-object tracker (e.g., ByteTrack), homography-calibrated speed estimation, virtual stop-line polygons, and traffic-light state classification.
