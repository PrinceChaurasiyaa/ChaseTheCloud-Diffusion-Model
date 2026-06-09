"""
preprocess.py — Normalisation, NaN handling, and quality checks for INSAT frames.

Pipeline order:
  raw frame -> NaN imputation -> physical clip -> z-score normalise -> save .npy

Usage:
    preprocessor = INSATPreprocessor()
    norm_data, stats = preprocessor.process(reprojected_frame)
"""

import json
import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from config import (
    ACTIVE_CHANNELS,
    CHANNEL_NORM_STATS,
    CHANNEL_VALID_RANGE,
    PROCESSED_DIR,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Stats accumulator — run ONCE over training set
# ─────────────────────────────────────────────────────────────────────────────

class ChannelStatsAccumulator:
    """
    Online (single-pass) computation of per-channel mean and std
    over a large collection of frames. Uses Welford's algorithm for
    numerically stable streaming statistics — no need to load all
    data into memory at once.
    """

    def __init__(self, channels: List[str] = ACTIVE_CHANNELS):
        self.channels = channels
        self.n    = {ch: 0     for ch in channels}
        self.mean = {ch: 0.0   for ch in channels}
        self.M2   = {ch: 0.0   for ch in channels}

    def update(self, data: np.ndarray, channels: List[str]):
        """
        Update statistics with a single frame.

        Parameters
        ----------
        data     : (C, H, W) float32
        channels : channel names corresponding to axis 0
        """
        for c_idx, ch in enumerate(channels):
            if ch not in self.channels:
                continue
            vals = data[c_idx].ravel()
            vals = vals[~np.isnan(vals)]  # exclude NaN pixels
            for v in vals:
                self.n[ch] += 1
                delta = v - self.mean[ch]
                self.mean[ch] += delta / self.n[ch]
                delta2 = v - self.mean[ch]
                self.M2[ch] += delta * delta2

    def finalize(self) -> Dict:
        """
        Compute final mean and std for each channel.

        Returns dict: {channel: {"mean": float, "std": float, "n_pixels": int}}
        """
        results = {}
        for ch in self.channels:
            if self.n[ch] < 2:
                logger.warning(f"Channel {ch}: too few samples for stats ({self.n[ch]})")
                results[ch] = {"mean": 0.0, "std": 1.0, "n_pixels": self.n[ch]}
                continue
            variance = self.M2[ch] / (self.n[ch] - 1)
            results[ch] = {
                "mean":     round(float(self.mean[ch]), 4),
                "std":      round(float(np.sqrt(variance)), 4),
                "n_pixels": self.n[ch],
            }
        return results

    def save(self, path: str):
        stats = self.finalize()
        with open(path, "w") as f:
            json.dump(stats, f, indent=2)
        logger.info(f"Saved channel stats to {path}")
        return stats

    def load(self, path: str) -> Dict:
        with open(path) as f:
            stats = json.load(f)
        logger.info(f"Loaded channel stats from {path}")
        return stats


# ─────────────────────────────────────────────────────────────────────────────
# NaN imputation strategies
# ─────────────────────────────────────────────────────────────────────────────

def impute_nan(
    data: np.ndarray,
    strategy: str = "channel_median",
    valid_range: Optional[Tuple] = None,
) -> np.ndarray:
    """
    Replace NaN pixels in a (C, H, W) array.

    Strategies:
        'channel_median'   : replace with per-channel median (fast, robust)
        'channel_mean'     : replace with per-channel mean
        'zero'             : fill with 0 (use ONLY after normalisation)
        'inpaint'          : OpenCV inpainting (slow, best quality for large gaps)

    For training data, 'channel_median' is recommended.
    For very sparse NaN patterns (<5%), any strategy works.
    """
    out  = data.copy()
    C, H, W = out.shape
    nan_fraction = np.isnan(out).mean()

    if nan_fraction == 0.0:
        return out

    logger.debug(f"NaN imputation: {100*nan_fraction:.1f}% missing, strategy={strategy}")

    for c in range(C):
        ch = out[c]
        nan_mask = np.isnan(ch)
        if not nan_mask.any():
            continue

        if strategy == "channel_median":
            fill = np.nanmedian(ch)
        elif strategy == "channel_mean":
            fill = np.nanmean(ch)
        elif strategy == "zero":
            fill = 0.0
        elif strategy == "inpaint":
            fill = _inpaint_channel(ch, nan_mask)
            out[c][nan_mask] = fill[nan_mask]
            continue
        else:
            raise ValueError(f"Unknown imputation strategy: {strategy}")

        out[c][nan_mask] = fill

    return out


def _inpaint_channel(ch: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """OpenCV-based inpainting for a single channel. Requires opencv-python."""
    try:
        import cv2
        # OpenCV inpaint needs uint8
        ch_norm = ((ch - np.nanmin(ch)) / (np.nanmax(ch) - np.nanmin(ch) + 1e-8) * 255).astype(np.uint8)
        mask_u8 = mask.astype(np.uint8) * 255
        inpainted = cv2.inpaint(ch_norm, mask_u8, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
        # Scale back
        result = inpainted.astype(np.float32) / 255.0
        result = result * (np.nanmax(ch) - np.nanmin(ch)) + np.nanmin(ch)
        return result
    except ImportError:
        logger.warning("opencv-python not installed, falling back to median imputation")
        return np.full_like(ch, np.nanmedian(ch))


# ─────────────────────────────────────────────────────────────────────────────
# Main preprocessor
# ─────────────────────────────────────────────────────────────────────────────

class INSATPreprocessor:
    """
    Full preprocessing pipeline for a reprojected INSAT frame.

    Steps:
        1. Physical range clip (from config)
        2. NaN imputation
        3. Z-score normalisation using dataset statistics
        4. Shape validation
    """

    def __init__(
        self,
        stats:           Optional[Dict] = None,
        impute_strategy: str            = "channel_median",
        channels:        List[str]      = ACTIVE_CHANNELS,
    ):
        self.channels        = channels
        self.impute_strategy = impute_strategy
        # Use provided stats, else fall back to config defaults
        self.stats = stats or CHANNEL_NORM_STATS

    # ── normalisation ─────────────────────────────────────────────────────────

    def normalize(self, data: np.ndarray, channels: List[str]) -> np.ndarray:
        """Z-score normalise each channel using dataset statistics."""
        out = data.copy()
        for c_idx, ch in enumerate(channels):
            if ch not in self.stats:
                logger.warning(f"No stats for channel {ch}, skipping normalisation")
                continue
            mean = self.stats[ch]["mean"]
            std  = self.stats[ch]["std"]
            out[c_idx] = (out[c_idx] - mean) / (std + 1e-8)
        return out

    def denormalize(self, data: np.ndarray, channels: List[str]) -> np.ndarray:
        """Reverse z-score normalisation to recover physical values."""
        out = data.copy()
        for c_idx, ch in enumerate(channels):
            if ch not in self.stats:
                continue
            mean = self.stats[ch]["mean"]
            std  = self.stats[ch]["std"]
            out[c_idx] = out[c_idx] * (std + 1e-8) + mean
        return out

    # ── quality check ─────────────────────────────────────────────────────────

    def quality_check(self, data: np.ndarray, channels: List[str]) -> Dict:
        """
        Run basic quality checks on a frame.

        Returns dict with pass/fail flags and per-channel statistics.
        """
        report = {"pass": True, "channels": {}}
        for c_idx, ch in enumerate(channels):
            arr   = data[c_idx]
            nan_p = np.isnan(arr).mean()
            vmin, vmax = CHANNEL_VALID_RANGE.get(ch, (-np.inf, np.inf))

            # After clip+fill, values outside [vmin-5σ, vmax+5σ] are suspicious
            mean_v = np.nanmean(arr)
            std_v  = np.nanstd(arr)

            report["channels"][ch] = {
                "nan_fraction":  round(float(nan_p), 4),
                "min":           round(float(np.nanmin(arr)), 3),
                "max":           round(float(np.nanmax(arr)), 3),
                "mean":          round(float(mean_v), 3),
                "std":           round(float(std_v), 3),
            }

            # Flag frames with >50% NaN as failed
            if nan_p > 0.5:
                report["pass"]   = False
                report["reason"] = f"Channel {ch} has {100*nan_p:.0f}% NaN"

        return report

    # ── main process method ───────────────────────────────────────────────────

    def process(self, reprojected_frame: Dict) -> Tuple[np.ndarray, Dict]:
        """
        Full preprocessing pipeline for one frame.

        Parameters
        ----------
        reprojected_frame : dict from INSATGeoref.reproject_frame()

        Returns
        -------
        norm_data : np.ndarray (C, H, W) — normalised float32
        report    : dict with quality check results
        """
        data     = reprojected_frame["data"].copy()   # (C, H, W)
        channels = reprojected_frame["channels"]

        # Step 1: Physical range clip
        for c_idx, ch in enumerate(channels):
            if ch in CHANNEL_VALID_RANGE:
                vmin, vmax = CHANNEL_VALID_RANGE[ch]
                data[c_idx] = np.clip(data[c_idx], vmin, vmax)

        # Step 2: Quality check on raw data
        report = self.quality_check(data, channels)
        if not report["pass"]:
            logger.warning(f"Frame failed QC: {report.get('reason', 'unknown')}")

        # Step 3: NaN imputation
        data = impute_nan(data, strategy=self.impute_strategy)

        # Step 4: Z-score normalisation
        norm_data = self.normalize(data, channels)

        return norm_data, report


# ─────────────────────────────────────────────────────────────────────────────
# Batch statistics computation (run once on training split)
# ─────────────────────────────────────────────────────────────────────────────

def compute_dataset_stats(
    processed_files: List[str],
    save_path:       str = os.path.join(PROCESSED_DIR, "channel_stats.json"),
    channels:        List[str] = ACTIVE_CHANNELS,
) -> Dict:
    """
    Compute mean/std across the entire training dataset.
    Run this ONCE before training. Saves stats to JSON.

    Parameters
    ----------
    processed_files : list of .npy file paths (raw, unnormalised)
    save_path       : where to save the computed stats JSON
    channels        : channel names in axis-0 order of each .npy file

    Usage:
        from preprocess import compute_dataset_stats
        stats = compute_dataset_stats(train_npy_files)
    """
    accumulator = ChannelStatsAccumulator(channels=channels)

    for fpath in tqdm(processed_files, desc="Computing stats"):
        try:
            arr = np.load(fpath)   # (C, H, W)
            accumulator.update(arr, channels)
        except Exception as e:
            logger.warning(f"Skipping {fpath}: {e}")

    stats = accumulator.save(save_path)

    print("\nDataset channel statistics:")
    for ch, s in stats.items():
        print(f"  {ch:5s}: mean={s['mean']:8.3f}  std={s['std']:8.3f}  "
              f"n_pixels={s['n_pixels']:,}")
    return stats
