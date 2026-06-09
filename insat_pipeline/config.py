"""
config.py — Central configuration for the INSAT data pipeline.
All paths, constants, and hyperparameters live here.
"""

import os
from dataclasses import dataclass, field
from typing import List, Tuple

# ─────────────────────────────────────────────
# Directory structure
# ─────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_DIR        = os.path.join(BASE_DIR, "data")
RAW_DIR         = os.path.join(DATA_DIR, "raw")          # downloaded HDF5 files from MOSDAC
PROCESSED_DIR   = os.path.join(DATA_DIR, "processed")    # normalised .npy arrays
SEQUENCES_DIR   = os.path.join(DATA_DIR, "sequences")    # ready-to-train sequence files
OUTPUTS_DIR     = os.path.join(BASE_DIR, "outputs")
LOGS_DIR        = os.path.join(BASE_DIR, "logs")

for _dir in [RAW_DIR, PROCESSED_DIR, SEQUENCES_DIR, OUTPUTS_DIR, LOGS_DIR]:
    os.makedirs(_dir, exist_ok=True)


# ─────────────────────────────────────────────
# INSAT-3DR/3DS channel specifications
# ─────────────────────────────────────────────
# Actual HDF5 dataset keys confirmed from ASIA_MER L1C product inspection
# Shape in file: (1, 1616, 1737) — leading dim squeezed out in reader
CHANNEL_NAMES = {
    "VIS":   "VIS_RADIANCE",    # Visible          0.65 µm  — radiance W/m2/sr/um
    "SWIR":  "SWIR_RADIANCE",   # Shortwave IR      1.6  µm  — radiance W/m2/sr/um
    "TIR1":  "TIR1_RADIANCE",   # Thermal IR 1     10.8  µm  — radiance W/m2/sr/um
    "TIR2":  "TIR2_RADIANCE",   # Thermal IR 2     12.0  µm  — radiance W/m2/sr/um
    "WV":    "WV_RADIANCE",     # Water Vapor       6.8  µm  — radiance W/m2/sr/um
    # MIR_RADIANCE not present in ASIA_MER product — excluded
}

# Channels used for model training (4-channel input)
ACTIVE_CHANNELS: List[str] = ["VIS", "SWIR", "TIR1", "WV"]

# Physical valid range per channel — calibrated from actual data inspection:
#   VIS:  min=0.1  max=27.0  mean=8.8   (W/m2/sr/um)
#   SWIR: min=0.0  max=3.3   mean=1.1
#   TIR1: min=0.0  max=1.0   mean=0.7
#   WV:   min=0.0  max=0.3   mean=0.15
# Upper bounds set to 2x observed max for safety headroom
CHANNEL_VALID_RANGE = {
    "VIS":   (0.0,  55.0),    # radiance — 2x observed max of 27.0
    "SWIR":  (0.0,   7.0),    # radiance — 2x observed max of 3.3
    "TIR1":  (0.0,   2.0),    # radiance — 2x observed max of 1.0
    "TIR2":  (0.0,   2.0),    # radiance — same family as TIR1
    "WV":    (0.0,   0.6),    # radiance — 2x observed max of 0.3
}

# Per-channel normalisation statistics — computed from full 296-file dataset
# (1 May 2026 to 7 May 2026, 201,280,000 pixels per channel)
# Re-run pipeline.py --compute_stats if dataset grows.
CHANNEL_NORM_STATS = {
    "VIS":   {"mean": 8.826, "std": 5.134},
    "SWIR":  {"mean": 1.068, "std": 0.537},
    "TIR1":  {"mean": 0.671, "std": 0.174},
    "WV":    {"mean": 0.152, "std": 0.039},
}


# ─────────────────────────────────────────────
# Geographic domain — Indian subcontinent
# ─────────────────────────────────────────────
DOMAIN = {
    "lat_min":  6.0,    # N
    "lat_max": 38.0,    # N
    "lon_min": 66.0,    # E
    "lon_max": 100.0,   # E
}

# Output grid resolution after reprojection (degrees per pixel)
TARGET_RESOLUTION = 0.04   # ~4.4 km at equator


# ─────────────────────────────────────────────
# Sequence / model config
# ─────────────────────────────────────────────
@dataclass
class SequenceConfig:
    n_input_frames:  int   = 4      # number of past frames fed as conditioning
    n_target_frames: int   = 2      # number of future frames to predict
    frame_interval:  int   = 30     # minutes between frames
    patch_size:      int   = 256    # spatial crop size (pixels)
    patch_stride:    int   = 128    # stride for patch extraction (50% overlap)
    channels:        List  = field(default_factory=lambda: ACTIVE_CHANNELS)
    image_size:      Tuple = (256, 256)


# ─────────────────────────────────────────────
# Train / val / test split
#
# Your dataset: 7 days only (1-7 May 2026, 296 frames at 30-min intervals)
# Split by DAY-OF-MONTH to avoid temporal leakage:
#   Train : May 1-5  (days 1-5)  -> ~240 frames -> ~234 sequences
#   Val   : May 6    (day 6)     -> ~48  frames -> ~42  sequences
#   Test  : May 7    (day 7)     -> ~48  frames -> ~42  sequences
#
# When you get more months of data, set USE_DAY_SPLIT = False
# and the pipeline falls back to SPLIT_MONTHS automatically.
# ─────────────────────────────────────────────

# Set True  -> split by day-of-month (for single-month datasets like yours)
# Set False -> split by month number (for multi-month datasets)
USE_DAY_SPLIT = True

SPLIT_DAYS = {
    "train": list(range(1, 6)),    # 1st-5th of month  (~71% of data)
    "val":   [6],                  # 6th               (~14% of data)
    "test":  [7],                  # 7th               (~14% of data)
}

SPLIT_MONTHS = {
    "train": list(range(1, 10)),   # Jan-Sep  (used when data spans multiple months)
    "val":   [10],                 # Oct
    "test":  [11, 12],             # Nov-Dec
}

SEQ_CFG = SequenceConfig()