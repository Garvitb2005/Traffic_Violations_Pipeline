"""Optional interactive Streamlit interface for the Video-to-Dataset Traffic Violation Pipeline."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.extraction.extract_frames import extract_frames_from_video
from src.preprocessing.duplicate_detection import detect_duplicates
from src.splitting.dataset_split import random_frame_split, video_level_split

st.set_page_config(page_title="Traffic Video-to-Dataset Pipeline", layout="wide")
st.title("🚦 Video-to-Dataset Pipeline for Traffic Violations")
st.caption("Case Study No. 19 — Feature Engineering, Leakage-Free Splitting & MLOps")

with st.sidebar:
    st.header("Pipeline Controls")
    sampling_interval = st.select_slider("Sampling Interval (sec)", options=[0.5, 1.0, 2.0], value=1.0)
    hamming_thresh = st.slider("pHash Hamming Threshold", min_value=0, max_value=16, value=6)
    split_strategy = st.selectbox("Splitting Strategy", ["video_level (Leakage-Free)", "random_frame (Leaky)"])
    weights_path = st.text_input("YOLO Weights Path (optional)", value="reports/experiments/exp_b_video_split/weights/best.pt")

tab1, tab2, tab3, tab4 = st.tabs(
    ["1. Video Upload & Extraction", "2. Duplicate Detection", "3. Splitting & Leakage", "4. YOLO Detection"]
)

if "frames_df" not in st.session_state:
    st.session_state["frames_df"] = pd.DataFrame()
if "dup_res" not in st.session_state:
    st.session_state["dup_res"] = None

with tab1:
    st.subheader("Upload Traffic Video(s) & Extract Frames")
    uploaded_files = st.file_uploader(
        "Upload traffic video clips (.mp4, .avi, .mov)",
        type=["mp4", "avi", "mov"],
        accept_multiple_files=True,
    )
    if uploaded_files and st.button("Extract Frames"):
        work_dir = Path(tempfile.mkdtemp(prefix="tvp_ui_"))
        all_rows = []
        for uf in uploaded_files:
            vid_path = work_dir / uf.name
            vid_path.write_bytes(uf.read())
            rows, stats = extract_frames_from_video(
                vid_path,
                work_dir / "extracted",
                sampling_interval_sec=float(sampling_interval),
            )
            all_rows.extend(rows)
            st.info(f"{uf.name}: {stats.extracted_frames} frames extracted (status={stats.status}, fps={stats.fps})")
        st.session_state["frames_df"] = pd.DataFrame(all_rows)

    df_frames = st.session_state["frames_df"]
    if not df_frames.empty:
        st.dataframe(df_frames[["video_id", "frame_id", "timestamp", "filename"]].head(25), use_container_width=True)
        cols = st.columns(4)
        for idx, (_, row) in enumerate(df_frames.head(8).iterrows()):
            with cols[idx % 4]:
                st.image(str(row["filepath"]), caption=f"{row['filename']} ({row['timestamp']}s)", use_container_width=True)

with tab2:
    st.subheader("Perceptual Hash (pHash) Near-Duplicate Detection")
    df_frames = st.session_state["frames_df"]
    if df_frames.empty:
        st.info("Extract frames in Tab 1 first.")
    elif st.button("Run Duplicate Detection"):
        work_dir = Path(df_frames.iloc[0]["filepath"]).parent.parent
        meta_csv = work_dir / "ui_metadata.csv"
        df_frames.to_csv(meta_csv, index=False)
        res = detect_duplicates(
            meta_csv,
            output_dir=work_dir / "processed",
            hamming_threshold=int(hamming_thresh),
        )
        st.session_state["dup_res"] = res

    if st.session_state["dup_res"] is not None:
        s = st.session_state["dup_res"]["summary"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Frames", s["total_frames"])
        c2.metric("Unique Frames", s["unique_frames"])
        c3.metric("Redundant Frames", s["redundant_frames"])
        c4.metric("Duplicate Ratio", f"{s['duplicate_ratio_pct']}%")
        st.json(s)

with tab3:
    st.subheader("Dataset Splitting & Leakage Inspection")
    df_frames = st.session_state["frames_df"]
    if df_frames.empty:
        st.info("Extract frames in Tab 1 first.")
    else:
        n_vids = df_frames["video_id"].nunique()
        if split_strategy.startswith("video_level") and n_vids < 3:
            st.warning(f"Video-level 3-way split requires at least 3 distinct videos (currently {n_vids}). Upload 3+ clips.")
        elif st.button("Compute Split"):
            split_df = (
                video_level_split(df_frames, seed=42)
                if split_strategy.startswith("video_level")
                else random_frame_split(df_frames, seed=42)
            )
            st.bar_chart(split_df["split"].value_counts())
            st.dataframe(split_df.groupby(["split", "video_id"]).size().reset_index(name="frames"), use_container_width=True)

with tab4:
    st.subheader("YOLO Inference Preview")
    df_frames = st.session_state["frames_df"]
    sample_img = st.file_uploader("Or upload a single traffic frame for YOLO detection", type=["jpg", "jpeg", "png"])
    target_path = None
    if sample_img is not None:
        tmp_img = Path(tempfile.gettempdir()) / sample_img.name
        tmp_img.write_bytes(sample_img.read())
        target_path = tmp_img
    elif not df_frames.empty:
        chosen_file = st.selectbox("Select an extracted frame", df_frames["filename"].tolist())
        target_path = Path(df_frames.loc[df_frames["filename"] == chosen_file, "filepath"].iloc[0])

    if target_path and st.button("Run YOLO Detection"):
        w_file = Path(weights_path)
        if not w_file.is_absolute():
            w_file = PROJECT_ROOT / w_file
        if not w_file.exists():
            st.error(f"Weights not found at {w_file}. Train a model first or provide a valid .pt path.")
        else:
            from ultralytics import YOLO

            model = YOLO(str(w_file))
            preds = model.predict(source=str(target_path), conf=0.25, verbose=False)
            annotated_bgr = preds[0].plot()
            annotated_rgb = annotated_bgr[:, :, ::-1]
            st.image(Image.fromarray(annotated_rgb), caption="YOLO Detections", use_container_width=True)
