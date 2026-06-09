"""
pipeline.py — Master orchestrator for the full INSAT preprocessing pipeline.

Run this script to go from raw MOSDAC HDF5 files -> ready-to-train .npy sequences.

Usage:
    python pipeline.py --raw_dir data/raw --split train
    python pipeline.py --raw_dir data/raw --all_splits
    python pipeline.py --compute_stats          # after processing train split

Full pipeline:
    1. Discover all .h5 files in raw_dir
    2. For each file:
        a. Read channels + lat/lon via INSATReader
        b. Reproject to target grid via INSATGeoref
        c. Clip, impute NaN, save raw .npy to processed/
    3. Compute dataset stats (mean/std) over training split
    4. Build sequence index (input->target pairs) for train/val/test
    5. Log pipeline summary to logs/
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
from tqdm import tqdm

from config import (
    ACTIVE_CHANNELS,
    LOGS_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    SEQ_CFG,
    SEQUENCES_DIR,
    SPLIT_MONTHS,
    TARGET_RESOLUTION,
)
from dataset import SequenceBuilder
from georef import INSATGeoref
from insat_reader import INSATReader
from preprocess import INSATPreprocessor, compute_dataset_stats

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(os.path.join(LOGS_DIR, "pipeline.log")),
    ],
)
logger = logging.getLogger("pipeline")


# ─────────────────────────────────────────────────────────────────────────────
# Step 1: Discover raw HDF5 files
# ─────────────────────────────────────────────────────────────────────────────

def discover_raw_files(raw_dir: str = RAW_DIR) -> List[str]:
    """
    Find all INSAT HDF5 files in raw_dir.
    MOSDAC files typically have extension .h5 or .hdf5.
    """
    patterns = ["*.h5", "*.hdf5", "*.HDF5", "*.H5"]
    files = []
    for pat in patterns:
        files.extend(Path(raw_dir).glob(pat))
    files = sorted(set(files))

    if not files:
        logger.warning(
            f"No HDF5 files found in {raw_dir}. "
            f"Download INSAT-3DR Level-1C data from https://mosdac.gov.in "
            f"and place .h5 files there."
        )
    else:
        logger.info(f"Discovered {len(files)} HDF5 files in {raw_dir}")

    return [str(f) for f in files]


# ─────────────────────────────────────────────────────────────────────────────
# Step 2: Process a single HDF5 file -> .npy
# ─────────────────────────────────────────────────────────────────────────────

def process_single_file(
    h5_path:      str,
    georef:       INSATGeoref,
    preprocessor: INSATPreprocessor,
    out_dir:      str = PROCESSED_DIR,
    channels:     List[str] = ACTIVE_CHANNELS,
    overwrite:    bool = False,
) -> Optional[str]:
    """
    Full processing pipeline for one HDF5 file.

    Returns the path to the saved .npy file, or None if skipped/failed.
    """
    try:
        reader   = INSATReader(h5_path, channels=channels)
        dt       = reader.get_timestamp()

        if dt is None:
            logger.warning(f"Skipping {h5_path}: could not parse timestamp")
            return None

        # Output filename: YYYYMMDD_HHMM.npy
        out_name = dt.strftime("%Y%m%d_%H%M") + ".npy"
        out_path = os.path.join(out_dir, out_name)

        if os.path.exists(out_path) and not overwrite:
            return out_path   # already processed

        # ── Read ──────────────────────────────────────────────────────────────
        raw_frame = reader.read_frame(channels=channels)
        reader.close()

        # ── Reproject ─────────────────────────────────────────────────────────
        reprojected = georef.reproject_frame(raw_frame)

        # ── Preprocess (clip + NaN fill, no normalisation yet) ────────────────
        # Note: normalisation is applied AFTER computing dataset stats.
        # Save the clipped+imputed (unnormalised) array here.
        data     = reprojected["data"]
        channels_ = reprojected["channels"]

        # Clip to valid range
        from config import CHANNEL_VALID_RANGE
        for c_idx, ch in enumerate(channels_):
            if ch in CHANNEL_VALID_RANGE:
                vmin, vmax = CHANNEL_VALID_RANGE[ch]
                data[c_idx] = np.clip(data[c_idx], vmin, vmax)

        # NaN imputation (channel median)
        from preprocess import impute_nan
        data = impute_nan(data, strategy="channel_median")

        # ── Save ──────────────────────────────────────────────────────────────
        np.save(out_path, data.astype(np.float32))
        return out_path

    except Exception as e:
        logger.error(f"Failed to process {h5_path}: {e}", exc_info=True)
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Step 3: Batch process all files
# ─────────────────────────────────────────────────────────────────────────────

def batch_process(
    raw_dir:   str  = RAW_DIR,
    out_dir:   str  = PROCESSED_DIR,
    channels:  List = ACTIVE_CHANNELS,
    overwrite: bool = False,
) -> List[str]:
    """Process all HDF5 files in raw_dir and save to out_dir."""

    raw_files = discover_raw_files(raw_dir)
    if not raw_files:
        return []

    georef       = INSATGeoref()
    preprocessor = INSATPreprocessor()
    processed    = []

    logger.info(f"Processing {len(raw_files)} files -> {out_dir}")

    for fpath in tqdm(raw_files, desc="Processing HDF5 files"):
        out = process_single_file(
            fpath, georef, preprocessor,
            out_dir=out_dir, channels=channels, overwrite=overwrite
        )
        if out:
            processed.append(out)

    logger.info(
        f"Batch processing complete: {len(processed)}/{len(raw_files)} files saved"
    )
    return processed


# ─────────────────────────────────────────────────────────────────────────────
# Step 4: Normalise using computed stats
# ─────────────────────────────────────────────────────────────────────────────

def apply_normalisation(
    processed_files: List[str],
    stats_path:      str,
    norm_dir:        str,
    channels:        List[str] = ACTIVE_CHANNELS,
):
    """
    Load computed stats and save normalised versions of all processed files.

    Separate raw (unnormalised) and normalised directories are maintained
    so you can easily recompute normalisation if stats change.
    """
    import json
    os.makedirs(norm_dir, exist_ok=True)

    with open(stats_path) as f:
        stats = json.load(f)

    preprocessor = INSATPreprocessor(stats=stats, channels=channels)

    logger.info(f"Normalising {len(processed_files)} files -> {norm_dir}")
    for fpath in tqdm(processed_files, desc="Normalising"):
        data = np.load(fpath).astype(np.float32)
        norm_data = preprocessor.normalize(data, channels)
        out_path  = os.path.join(norm_dir, os.path.basename(fpath))
        np.save(out_path, norm_data)

    logger.info("Normalisation complete.")


# ─────────────────────────────────────────────────────────────────────────────
# Step 5: Build sequence index
# ─────────────────────────────────────────────────────────────────────────────

def build_all_sequence_indices(processed_dir: str = PROCESSED_DIR):
    """Build and save train / val / test sequence indices."""
    builder = SequenceBuilder(processed_dir=processed_dir)

    for split in ["train", "val", "test"]:
        seqs = builder.build(split=split)
        builder.save_index(seqs, split=split)
        logger.info(f"  {split}: {len(seqs)} sequences")


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline summary report
# ─────────────────────────────────────────────────────────────────────────────

def print_summary(raw_dir: str, processed_dir: str):
    """Print a summary of the pipeline state."""
    raw_files  = discover_raw_files(raw_dir)
    proc_files = list(Path(processed_dir).glob("*.npy"))
    idx_files  = list(Path(SEQUENCES_DIR).glob("*.txt"))

    print("\n" + "=" * 60)
    print("  INSAT Pipeline Summary")
    print("=" * 60)
    print(f"  Raw HDF5 files found   : {len(raw_files)}")
    print(f"  Processed .npy files   : {len(proc_files)}")
    print(f"  Sequence index files   : {len(idx_files)}")

    stats_path = os.path.join(processed_dir, "channel_stats.json")
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            stats = json.load(f)
        print(f"\n  Channel statistics (from {stats_path}):")
        for ch, s in stats.items():
            print(f"    {ch:5s}  mean={s['mean']:8.3f}  std={s['std']:8.3f}")
    else:
        print(f"\n  Channel stats NOT computed yet. Run: python pipeline.py --compute_stats")

    for idx_path in idx_files:
        with open(idx_path) as f:
            n = sum(1 for _ in f)
        print(f"  {idx_path.stem:20s}: {n} sequences")
    print("=" * 60 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="INSAT Cloud Motion Prediction — Data Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Step 1: Process all raw HDF5 files
  python pipeline.py --process

  # Step 2: Compute channel statistics (run ONCE on training files)
  python pipeline.py --compute_stats

  # Step 3: Apply normalisation
  python pipeline.py --normalize

  # Step 4: Build sequence indices for all splits
  python pipeline.py --build_index

  # Run everything end-to-end
  python pipeline.py --all

  # Summary of current pipeline state
  python pipeline.py --summary
        """,
    )
    parser.add_argument("--raw_dir",     default=RAW_DIR,       help="Input HDF5 directory")
    parser.add_argument("--proc_dir",    default=PROCESSED_DIR, help="Processed .npy directory")
    parser.add_argument("--process",     action="store_true",   help="Process raw HDF5 -> .npy")
    parser.add_argument("--compute_stats", action="store_true", help="Compute per-channel stats")
    parser.add_argument("--normalize",   action="store_true",   help="Apply normalisation")
    parser.add_argument("--build_index", action="store_true",   help="Build sequence indices")
    parser.add_argument("--all",         action="store_true",   help="Run full pipeline")
    parser.add_argument("--summary",     action="store_true",   help="Print pipeline summary")
    parser.add_argument("--overwrite",   action="store_true",   help="Reprocess existing files")

    args = parser.parse_args()

    if args.summary or (not any([args.process, args.compute_stats,
                                  args.normalize, args.build_index, args.all])):
        print_summary(args.raw_dir, args.proc_dir)
        return

    NORM_DIR    = os.path.join(args.proc_dir, "normalised")
    STATS_PATH  = os.path.join(args.proc_dir, "channel_stats.json")

    if args.all or args.process:
        logger.info("=" * 50)
        logger.info("STEP 1: Processing raw HDF5 files")
        logger.info("=" * 50)
        batch_process(args.raw_dir, args.proc_dir, overwrite=args.overwrite)

    if args.all or args.compute_stats:
        logger.info("=" * 50)
        logger.info("STEP 2: Computing dataset channel statistics")
        logger.info("=" * 50)
        # Import split config — use day-split for 7-day dataset, month-split otherwise
        from config import USE_DAY_SPLIT, SPLIT_DAYS, SPLIT_MONTHS
        from datetime import datetime as DT
        proc_files = sorted(Path(args.proc_dir).glob("*.npy"))
        train_files = []
        for f in proc_files:
            try:
                dt = DT.strptime(f.stem, "%Y%m%d_%H%M")
                if USE_DAY_SPLIT:
                    if dt.day in SPLIT_DAYS["train"]:
                        train_files.append(str(f))
                else:
                    if dt.month in SPLIT_MONTHS["train"]:
                        train_files.append(str(f))
            except ValueError:
                pass
        logger.info(
            f"Computing stats from {len(train_files)} training files "
            f"({'day' if USE_DAY_SPLIT else 'month'}-split)"
        )
        if not train_files:
            logger.error(
                "No training files found for stats computation. "
                "Check USE_DAY_SPLIT and SPLIT_DAYS in config.py match your dataset dates."
            )
            sys.exit(1)
        compute_dataset_stats(train_files, save_path=STATS_PATH)

    if args.all or args.normalize:
        logger.info("=" * 50)
        logger.info("STEP 3: Applying normalisation")
        logger.info("=" * 50)
        if not os.path.exists(STATS_PATH):
            logger.error("Stats file not found. Run --compute_stats first.")
            sys.exit(1)
        # Glob only raw unnormalised frames — exclude the normalised/ subdir
        proc_files = sorted(
            str(f) for f in Path(args.proc_dir).glob("*.npy")
            if "normalised" not in str(f)
        )
        logger.info(f"Normalising {len(proc_files)} raw .npy files -> {NORM_DIR}")
        apply_normalisation(proc_files, STATS_PATH, NORM_DIR)

    if args.all or args.build_index:
        logger.info("=" * 50)
        logger.info("STEP 4: Building sequence indices")
        logger.info("=" * 50)
        norm_dir = NORM_DIR if os.path.isdir(NORM_DIR) else args.proc_dir
        build_all_sequence_indices(processed_dir=norm_dir)

    print_summary(args.raw_dir, args.proc_dir)
    logger.info("Pipeline complete.")


if __name__ == "__main__":
    main()