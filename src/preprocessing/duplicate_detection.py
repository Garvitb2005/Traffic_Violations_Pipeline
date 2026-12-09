"""Perceptual hash (pHash) near-duplicate frame detection and redundancy analysis."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import imagehash
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.utils.config import load_config, resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Precomputed popcount lookup table for 8-bit integers (fast vectorized Hamming distance)
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def compute_sha256(file_path: str | Path) -> str:
    """Compute SHA-256 digest of image bytes for exact-file duplicate detection."""
    h = hashlib.sha256()
    with Path(file_path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_phash_hex(image_path: str | Path, hash_size: int = 8) -> str:
    """Compute perceptual hash (pHash) as a hex string using ImageHash."""
    with Image.open(image_path) as img:
        ph = imagehash.phash(img.convert("RGB"), hash_size=hash_size)
    return str(ph)


def hamming_distance_hex(hex_a: str, hex_b: str) -> int:
    """Compute Hamming distance between two equal-length hex hash strings."""
    int_a = int(hex_a, 16)
    int_b = int(hex_b, 16)
    return (int_a ^ int_b).bit_count()


def _hex_list_to_uint64(hex_hashes: list[str]) -> np.ndarray:
    """Convert 64-bit hex strings into uint64 array for vectorized Hamming distance."""
    return np.array([int(h, 16) for h in hex_hashes], dtype=np.uint64)


def _vectorized_hamming_to_target(arr: np.ndarray, target: np.uint64) -> np.ndarray:
    """Compute Hamming distances from a uint64 array to one 64-bit hash."""
    xor_bytes = np.bitwise_xor(arr, target).view(np.uint8).reshape(-1, 8)
    return _POPCOUNT_LUT[xor_bytes].sum(axis=1)


class _UnionFind:
    """Disjoint-set structure for grouping duplicate frames."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # Always keep the earlier frame index as group representative
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _candidate_indices_hybrid(
    i: int,
    hashes_u64: np.ndarray,
    video_ids: list[str],
    buckets: list[dict[int, list[int]]],
    window_size: int,
) -> set[int]:
    """Retrieve candidate match indices j < i via temporal window + 4x16-bit LSH bands."""
    candidates: set[int] = set()
    # 1. Temporal window inside the same video
    start = max(0, i - window_size)
    vid_i = video_ids[i]
    for j in range(start, i):
        if video_ids[j] == vid_i:
            candidates.add(j)

    # 2. Multi-band LSH (4 bands of 16 bits): pigeonhole principle guarantees
    # any pair with Hamming distance <= 3 shares at least one exact 16-bit band,
    # and larger thresholds are caught with high recall + temporal window.
    h_val = int(hashes_u64[i])
    for band_idx in range(4):
        band_key = (h_val >> (band_idx * 16)) & 0xFFFF
        for j in buckets[band_idx].get(band_key, []):
            candidates.add(j)

    return candidates


def detect_duplicates(
    metadata_csv: str | Path,
    *,
    output_dir: str | Path | None = None,
    filtered_frames_dir: str | Path | None = None,
    hash_size: int = 8,
    hamming_threshold: int = 6,
    comparison_mode: str = "hybrid",
    window_size: int = 25,
    preserve_originals: bool = True,
) -> dict[str, Any]:
    """Detect exact and near-duplicate frames using perceptual hashing (pHash).

    Never deletes original frames; writes a separate cleaned CSV and optional
    filtered image directory when `filtered_frames_dir` is provided.
    """
    df = pd.read_csv(metadata_csv)
    if df.empty:
        raise ValueError(f"Metadata CSV is empty: {metadata_csv}")

    # Deterministic order: by video_id, frame_id
    df = df.sort_values(["video_id", "frame_id"]).reset_index(drop=True)
    n = len(df)

    phashes: list[str] = []
    sha256s: list[str] = []
    for fpath in df["filepath"]:
        phashes.append(compute_phash_hex(fpath, hash_size=hash_size))
        sha256s.append(compute_sha256(fpath))

    df["phash"] = phashes
    df["sha256"] = sha256s

    use_vectorized = (hash_size == 8)
    hashes_u64 = _hex_list_to_uint64(phashes) if use_vectorized else None
    video_ids = df["video_id"].astype(str).tolist()

    uf = _UnionFind(n)
    pair_rows: list[dict[str, Any]] = []

    # Exact byte-hash index for O(N) exact file duplicate detection
    sha_first_idx: dict[str, int] = {}
    # LSH buckets for hybrid mode (4 bands x 16 bits for 64-bit hash)
    lsh_buckets: list[dict[int, list[int]]] = [defaultdict(list) for _ in range(4)]

    for i in range(n):
        sha_i = sha256s[i]
        if sha_i in sha_first_idx:
            rep = sha_first_idx[sha_i]
            uf.union(rep, i)
            pair_rows.append(
                {
                    "anchor_idx": rep,
                    "duplicate_idx": i,
                    "anchor_filename": df.loc[rep, "filename"],
                    "duplicate_filename": df.loc[i, "filename"],
                    "anchor_video_id": video_ids[rep],
                    "duplicate_video_id": video_ids[i],
                    "hamming_distance": 0,
                    "match_type": "exact_duplicate",
                }
            )
        else:
            sha_first_idx[sha_i] = i

        if i > 0:
            if comparison_mode == "pairwise" or not use_vectorized or n <= 500:
                if use_vectorized and hashes_u64 is not None:
                    dists = _vectorized_hamming_to_target(hashes_u64[:i], hashes_u64[i])
                    matches = np.where(dists <= hamming_threshold)[0]
                    for j in matches.tolist():
                        d = int(dists[j])
                        uf.union(j, i)
                        if sha256s[j] != sha_i:
                            mtype = "exact_duplicate" if d == 0 else "near_duplicate"
                            pair_rows.append(
                                {
                                    "anchor_idx": j,
                                    "duplicate_idx": i,
                                    "anchor_filename": df.loc[j, "filename"],
                                    "duplicate_filename": df.loc[i, "filename"],
                                    "anchor_video_id": video_ids[j],
                                    "duplicate_video_id": video_ids[i],
                                    "hamming_distance": d,
                                    "match_type": mtype,
                                }
                            )
                else:
                    for j in range(i):
                        d = hamming_distance_hex(phashes[j], phashes[i])
                        if d <= hamming_threshold:
                            uf.union(j, i)
                            if sha256s[j] != sha_i:
                                mtype = "exact_duplicate" if d == 0 else "near_duplicate"
                                pair_rows.append(
                                    {
                                        "anchor_idx": j,
                                        "duplicate_idx": i,
                                        "anchor_filename": df.loc[j, "filename"],
                                        "duplicate_filename": df.loc[i, "filename"],
                                        "anchor_video_id": video_ids[j],
                                        "duplicate_video_id": video_ids[i],
                                        "hamming_distance": d,
                                        "match_type": mtype,
                                    }
                                )
            else:
                assert hashes_u64 is not None
                candidates = _candidate_indices_hybrid(i, hashes_u64, video_ids, lsh_buckets, window_size)
                for j in sorted(candidates):
                    d = hamming_distance_hex(phashes[j], phashes[i])
                    if d <= hamming_threshold:
                        uf.union(j, i)
                        if sha256s[j] != sha_i:
                            mtype = "exact_duplicate" if d == 0 else "near_duplicate"
                            pair_rows.append(
                                {
                                    "anchor_idx": j,
                                    "duplicate_idx": i,
                                    "anchor_filename": df.loc[j, "filename"],
                                    "duplicate_filename": df.loc[i, "filename"],
                                    "anchor_video_id": video_ids[j],
                                    "duplicate_video_id": video_ids[i],
                                    "hamming_distance": d,
                                    "match_type": mtype,
                                }
                            )

        if use_vectorized and hashes_u64 is not None:
            h_val = int(hashes_u64[i])
            for band_idx in range(4):
                band_key = (h_val >> (band_idx * 16)) & 0xFFFF
                lsh_buckets[band_idx][band_key].append(i)

    # Assign group IDs and label each frame relative to its group representative
    group_reps = [uf.find(i) for i in range(n)]
    rep_to_gid: dict[int, int] = {}
    group_ids: list[int] = []
    duplicate_types: list[str] = []
    hamming_to_rep: list[int] = []
    is_redundant: list[bool] = []
    rep_filenames: list[str] = []

    for i in range(n):
        rep = group_reps[i]
        if rep not in rep_to_gid:
            rep_to_gid[rep] = len(rep_to_gid)
        group_ids.append(rep_to_gid[rep])
        rep_filenames.append(str(df.loc[rep, "filename"]))

        if i == rep:
            duplicate_types.append("unique")
            hamming_to_rep.append(0)
            is_redundant.append(False)
        else:
            d_rep = hamming_distance_hex(phashes[rep], phashes[i])
            hamming_to_rep.append(d_rep)
            is_redundant.append(True)
            if sha256s[i] == sha256s[rep] or d_rep == 0:
                duplicate_types.append("exact_duplicate")
            else:
                duplicate_types.append("near_duplicate")

    df["group_id"] = group_ids
    df["representative_filename"] = rep_filenames
    df["hamming_to_rep"] = hamming_to_rep
    df["duplicate_type"] = duplicate_types
    df["is_redundant"] = is_redundant

    exact_count = int((df["duplicate_type"] == "exact_duplicate").sum())
    near_count = int((df["duplicate_type"] == "near_duplicate").sum())
    redundant_count = int(df["is_redundant"].sum())
    unique_count = n - redundant_count
    duplicate_ratio_pct = round((redundant_count / n) * 100.0, 2) if n > 0 else 0.0

    summary = {
        "total_frames": n,
        "unique_frames": unique_count,
        "redundant_frames": redundant_count,
        "exact_duplicates": exact_count,
        "near_duplicates": near_count,
        "duplicate_ratio_pct": duplicate_ratio_pct,
        "hamming_threshold": hamming_threshold,
        "hash_size": hash_size,
        "comparison_mode": comparison_mode,
        "num_groups": len(rep_to_gid),
        "preserve_originals": preserve_originals,
    }

    pairs_df = pd.DataFrame(
        pair_rows,
        columns=[
            "anchor_idx",
            "duplicate_idx",
            "anchor_filename",
            "duplicate_filename",
            "anchor_video_id",
            "duplicate_video_id",
            "hamming_distance",
            "match_type",
        ],
    )
    filtered_df = df[~df["is_redundant"]].copy().reset_index(drop=True)

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path / "duplicate_report.csv", index=False)
        pairs_df.to_csv(out_path / "duplicate_pairs.csv", index=False)
        filtered_df.to_csv(out_path / "filtered_frames_metadata.csv", index=False)
        with (out_path / "duplicate_summary.json").open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)

    if filtered_frames_dir is not None:
        filt_dir = Path(filtered_frames_dir)
        filt_dir.mkdir(parents=True, exist_ok=True)
        copied_paths: list[str] = []
        for _, row in filtered_df.iterrows():
            src_file = Path(str(row["filepath"]))
            dst_file = filt_dir / src_file.name
            shutil.copy2(src_file, dst_file)
            copied_paths.append(str(dst_file))
        filtered_df["filtered_filepath"] = copied_paths
        if output_dir is not None:
            filtered_df.to_csv(Path(output_dir) / "filtered_frames_metadata.csv", index=False)

    logger.info(
        "Duplicate analysis: total=%d, unique=%d, redundant=%d (exact=%d, near=%d), duplicate_ratio=%.2f%%",
        n,
        unique_count,
        redundant_count,
        exact_count,
        near_count,
        duplicate_ratio_pct,
    )

    return {
        "summary": summary,
        "frames_df": df,
        "filtered_df": filtered_df,
        "pairs_df": pairs_df,
    }


def save_duplicate_visual_comparisons(
    frames_df: pd.DataFrame,
    output_image_path: str | Path,
    *,
    max_pairs: int = 6,
) -> Path | None:
    """Create a side-by-side contact sheet comparing representative vs duplicate frames."""
    redundant = frames_df[frames_df["is_redundant"]].copy()
    if redundant.empty:
        logger.info("No duplicate frames found to visualize.")
        return None

    # Prefer showing a mix of exact and near-duplicates
    redundant = redundant.sort_values(["hamming_to_rep", "video_id", "frame_id"], ascending=[False, True, True])
    sample_rows = redundant.head(max_pairs)
    rep_lookup = frames_df.set_index("filename")["filepath"].to_dict()

    n_rows = len(sample_rows)
    fig, axes = plt.subplots(n_rows, 2, figsize=(10, 3.2 * n_rows))
    if n_rows == 1:
        axes = np.array([axes])

    for row_idx, (_, dup_row) in enumerate(sample_rows.iterrows()):
        rep_name = str(dup_row["representative_filename"])
        rep_path = rep_lookup.get(rep_name)
        dup_path = str(dup_row["filepath"])

        with Image.open(rep_path) as im_rep:
            axes[row_idx, 0].imshow(im_rep.convert("RGB"))
        axes[row_idx, 0].set_title(f"Representative: {rep_name}", fontsize=9)
        axes[row_idx, 0].axis("off")

        with Image.open(dup_path) as im_dup:
            axes[row_idx, 1].imshow(im_dup.convert("RGB"))
        axes[row_idx, 1].set_title(
            f"{dup_row['duplicate_type']} | d={dup_row['hamming_to_rep']} | {dup_row['filename']}",
            fontsize=9,
        )
        axes[row_idx, 1].axis("off")

    plt.suptitle("Perceptual Hash (pHash) Duplicate Frame Comparisons", fontsize=12, fontweight="bold")
    plt.tight_layout()
    target = Path(output_image_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved duplicate visual comparison figure to %s", target)
    return target


def analyze_sampling_rates(
    metadata_csvs_by_interval: dict[float, str | Path],
    output_dir: str | Path,
    *,
    hash_size: int = 8,
    hamming_threshold: int = 6,
) -> pd.DataFrame:
    """Run duplicate detection across multiple sampling intervals and save comparison CSV."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for interval_sec, csv_path in sorted(metadata_csvs_by_interval.items()):
        tag = str(interval_sec).replace(".", "p")
        res = detect_duplicates(
            csv_path,
            output_dir=out / f"interval_{tag}s",
            hash_size=hash_size,
            hamming_threshold=hamming_threshold,
        )
        s = res["summary"]
        rows.append(
            {
                "sampling_interval_sec": interval_sec,
                "total_frames": s["total_frames"],
                "unique_frames": s["unique_frames"],
                "redundant_frames": s["redundant_frames"],
                "exact_duplicates": s["exact_duplicates"],
                "near_duplicates": s["near_duplicates"],
                "duplicate_ratio_pct": s["duplicate_ratio_pct"],
            }
        )

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(out / "sampling_rate_duplicate_comparison.csv", index=False)
    logger.info("Saved sampling-rate comparison table to %s", out / "sampling_rate_duplicate_comparison.csv")
    return comp_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pHash near-duplicate detection on extracted frames.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--metadata", type=str, required=True, help="Input frame metadata CSV.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to store duplicate reports.")
    parser.add_argument("--filtered-dir", type=str, default=None, help="Optional directory to copy unique frames.")
    parser.add_argument("--threshold", type=int, default=None, help="Hamming distance threshold.")
    parser.add_argument("--visual-out", type=str, default=None, help="Optional path to save comparison contact sheet.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dup_cfg = cfg.get("duplicate_detection", {})
    paths_cfg = cfg.get("paths", {})

    out_dir = resolve_path(args.output_dir or paths_cfg.get("processed_dir", "data/processed"))
    threshold = args.threshold if args.threshold is not None else int(dup_cfg.get("hamming_threshold", 6))

    res = detect_duplicates(
        metadata_csv=resolve_path(args.metadata),
        output_dir=out_dir,
        filtered_frames_dir=resolve_path(args.filtered_dir) if args.filtered_dir else None,
        hash_size=int(dup_cfg.get("hash_size", 8)),
        hamming_threshold=threshold,
        comparison_mode=str(dup_cfg.get("comparison_mode", "hybrid")),
        window_size=int(dup_cfg.get("window_size", 25)),
    )

    if args.visual_out:
        save_duplicate_visual_comparisons(res["frames_df"], resolve_path(args.visual_out))


if __name__ == "__main__":
    main()
