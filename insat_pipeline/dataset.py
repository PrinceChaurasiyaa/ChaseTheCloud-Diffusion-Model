"""
dataset.py — Sequence builder and PyTorch Dataset for INSAT cloud motion prediction.

Builds temporal sequences of the form:
    Input  : [t-3, t-2, t-1, t]   (n_input_frames past frames)
    Target : [t+1, t+2]            (n_target_frames future frames)

Each sequence is a pair of numpy arrays:
    input_seq  : (n_input_frames  × C, H, W)  — channels concatenated along axis 0
    target_seq : (n_target_frames × C, H, W)

Usage:
    # Build the sequence index (run once)
    builder  = SequenceBuilder(processed_files)
    seqs     = builder.build(split="train")

    # Use in training
    dataset  = INSATSequenceDataset(seqs, augment=True)
    loader   = DataLoader(dataset, batch_size=4, shuffle=True)
"""

import logging
import os
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from config import (
    ACTIVE_CHANNELS,
    PROCESSED_DIR,
    SEQUENCES_DIR,
    SEQ_CFG,
    SPLIT_MONTHS,
    SPLIT_DAYS,
    USE_DAY_SPLIT,
    SequenceConfig,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Filename -> timestamp helper
# ─────────────────────────────────────────────────────────────────────────────

def fname_to_datetime(fpath: str) -> Optional[datetime]:
    """
    Extract datetime from a processed .npy filename.
    Expected format: YYYYMMDD_HHMM.npy  (set by the pipeline's save step)
    """
    stem = Path(fpath).stem            # e.g. "20230101_0000"
    try:
        return datetime.strptime(stem, "%Y%m%d_%H%M")
    except ValueError:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Sequence index builder
# ─────────────────────────────────────────────────────────────────────────────

class SequenceBuilder:
    """
    Scans a directory of processed .npy files and builds a list of
    valid (input_files, target_files) sequence tuples.

    A sequence is valid only if all required timestamps exist on disk
    with no gaps larger than frame_interval minutes.

    Parameters
    ----------
    processed_dir : path containing processed .npy files
    cfg           : SequenceConfig (n_input_frames, n_target_frames, etc.)
    """

    def __init__(
        self,
        processed_dir: str          = PROCESSED_DIR,
        cfg:           SequenceConfig = SEQ_CFG,
    ):
        self.cfg           = cfg
        self.processed_dir = processed_dir
        self.interval      = timedelta(minutes=cfg.frame_interval)

        # Build a timestamp -> filepath index
        all_files = sorted(Path(processed_dir).glob("*.npy"))
        self.ts_index: Dict[datetime, str] = {}

        for fpath in all_files:
            dt = fname_to_datetime(str(fpath))
            if dt is not None:
                self.ts_index[dt] = str(fpath)

        logger.info(f"SequenceBuilder: indexed {len(self.ts_index)} frames from {processed_dir}")

    def _get_sequence(self, anchor_dt: datetime) -> Optional[Tuple[List[str], List[str]]]:
        """
        Given an anchor timestamp (= last input frame), find all required
        input and target files.  Returns None if any frame is missing.
        """
        n_in  = self.cfg.n_input_frames
        n_tgt = self.cfg.n_target_frames

        # Input frames: anchor - (n_in-1)*interval  ...  anchor
        input_dts = [anchor_dt - (n_in - 1 - i) * self.interval for i in range(n_in)]
        # Target frames: anchor + 1*interval  ...  anchor + n_tgt*interval
        target_dts = [anchor_dt + (i + 1) * self.interval for i in range(n_tgt)]

        all_dts = input_dts + target_dts
        files   = []
        for dt in all_dts:
            if dt not in self.ts_index:
                return None
            files.append(self.ts_index[dt])

        input_files  = files[:n_in]
        target_files = files[n_in:]
        return input_files, target_files

    def build(self, split: str = "train") -> List[Tuple[List[str], List[str]]]:
        """
        Build all valid sequences for a given split.

        Parameters
        ----------
        split : "train" | "val" | "test"

        Returns
        -------
        List of (input_file_list, target_file_list) tuples.
        """
        # Choose split strategy from config:
        #   USE_DAY_SPLIT=True  -> day-of-month  (your 7-day dataset)
        #   USE_DAY_SPLIT=False -> month number   (future multi-month dataset)
        if USE_DAY_SPLIT:
            allowed = SPLIT_DAYS[split]
            split_label = f"days-of-month {allowed}"
        else:
            allowed = SPLIT_MONTHS[split]
            split_label = f"months {allowed}"

        sequences = []

        # Anchor = last input frame — iterate over all available timestamps
        for anchor_dt in sorted(self.ts_index.keys()):
            if USE_DAY_SPLIT:
                if anchor_dt.day not in allowed:
                    continue
            else:
                if anchor_dt.month not in allowed:
                    continue

            result = self._get_sequence(anchor_dt)
            if result is not None:
                sequences.append(result)

        logger.info(
            f"Built {len(sequences)} sequences for split='{split}' ({split_label})"
        )
        return sequences

    def save_index(self, sequences: List, split: str):
        """Save sequence file lists to a .txt index for fast reload."""
        out_path = os.path.join(SEQUENCES_DIR, f"{split}_index.txt")
        with open(out_path, "w") as f:
            for in_files, tgt_files in sequences:
                in_str  = ",".join(in_files)
                tgt_str = ",".join(tgt_files)
                f.write(f"{in_str}|{tgt_str}\n")
        logger.info(f"Saved {split} index: {out_path}")

    @staticmethod
    def load_index(split: str) -> List[Tuple[List[str], List[str]]]:
        """Load a previously saved sequence index."""
        idx_path = os.path.join(SEQUENCES_DIR, f"{split}_index.txt")
        sequences = []
        with open(idx_path) as f:
            for line in f:
                in_str, tgt_str = line.strip().split("|")
                sequences.append((in_str.split(","), tgt_str.split(",")))
        logger.info(f"Loaded {len(sequences)} sequences from {idx_path}")
        return sequences


# ─────────────────────────────────────────────────────────────────────────────
# Augmentations
# ─────────────────────────────────────────────────────────────────────────────

class TemporalAugmenter:
    """
    Spatial augmentations applied consistently across all frames in a sequence.
    Temporal augmentations (e.g., frame reversal) are deliberately excluded
    because cloud motion has physical directionality.
    """

    def __init__(self, p_flip: float = 0.5, p_rot: float = 0.5):
        self.p_flip = p_flip
        self.p_rot  = p_rot

    def __call__(
        self,
        input_seq:  np.ndarray,   # (T_in * C, H, W)
        target_seq: np.ndarray,   # (T_tgt * C, H, W)
    ) -> Tuple[np.ndarray, np.ndarray]:
        # Horizontal flip (left-right)
        if random.random() < self.p_flip:
            input_seq  = input_seq[:, :, ::-1].copy()
            target_seq = target_seq[:, :, ::-1].copy()

        # 90° rotation (multiples)
        if random.random() < self.p_rot:
            k = random.choice([1, 2, 3])
            input_seq  = np.rot90(input_seq,  k=k, axes=(1, 2)).copy()
            target_seq = np.rot90(target_seq, k=k, axes=(1, 2)).copy()

        return input_seq, target_seq


# ─────────────────────────────────────────────────────────────────────────────
# Patch extractor
# ─────────────────────────────────────────────────────────────────────────────

def extract_random_patch(
    data:       np.ndarray,
    patch_size: int,
) -> np.ndarray:
    """
    Extract a random spatial patch from (C, H, W) data.
    Returns (C, patch_size, patch_size).
    """
    _, H, W = data.shape
    if H < patch_size or W < patch_size:
        # Resize up if domain is smaller than patch size
        from scipy.ndimage import zoom
        zh = patch_size / H
        zw = patch_size / W
        return zoom(data, (1, zh, zw), order=1).astype(np.float32)

    top  = random.randint(0, H - patch_size)
    left = random.randint(0, W - patch_size)
    return data[:, top:top + patch_size, left:left + patch_size]


def extract_patch_at(
    data: np.ndarray, patch_size: int, top: int, left: int
) -> np.ndarray:
    """Extract a patch at a fixed position — for consistent input/target cropping."""
    return data[:, top:top + patch_size, left:left + patch_size]


# ─────────────────────────────────────────────────────────────────────────────
# PyTorch Dataset
# ─────────────────────────────────────────────────────────────────────────────

class INSATSequenceDataset(Dataset):
    """
    PyTorch Dataset for INSAT cloud motion prediction.

    Each item returns:
        input_tensor  : (n_input_frames × C, H, W)  float32 tensor
        target_tensor : (n_target_frames × C, H, W) float32 tensor
        meta          : dict with sequence metadata

    Parameters
    ----------
    sequences  : list of (input_files, target_files) from SequenceBuilder
    cfg        : SequenceConfig
    augment    : apply random spatial augmentations
    patch_size : spatial crop size (pixels); 0 = use full reprojected image
    """

    def __init__(
        self,
        sequences:  List[Tuple[List[str], List[str]]],
        cfg:        SequenceConfig = SEQ_CFG,
        augment:    bool           = True,
        patch_size: int            = 256,
    ):
        self.sequences  = sequences
        self.cfg        = cfg
        self.augment    = augment
        self.patch_size = patch_size
        self.augmenter  = TemporalAugmenter() if augment else None

        logger.info(
            f"INSATSequenceDataset: {len(sequences)} sequences, "
            f"augment={augment}, patch_size={patch_size}"
        )

    def __len__(self) -> int:
        return len(self.sequences)

    def _load_frame(self, fpath: str) -> np.ndarray:
        """Load a processed .npy file -> (C, H, W) float32."""
        return np.load(fpath).astype(np.float32)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        input_files, target_files = self.sequences[idx]

        # Load all input frames and stack: (T_in, C, H, W)
        input_frames  = [self._load_frame(f) for f in input_files]
        target_frames = [self._load_frame(f) for f in target_files]

        # Stack along channel dim: (T*C, H, W)
        input_seq  = np.concatenate(input_frames,  axis=0)
        target_seq = np.concatenate(target_frames, axis=0)

        # Extract spatial patch at the SAME location for input + target
        if self.patch_size > 0:
            _, H, W = input_seq.shape
            ps   = self.patch_size
            top  = random.randint(0, max(0, H - ps))
            left = random.randint(0, max(0, W - ps))
            input_seq  = extract_patch_at(input_seq,  ps, top, left)
            target_seq = extract_patch_at(target_seq, ps, top, left)

        # Augmentation (same transform applied to both)
        if self.augmenter is not None:
            input_seq, target_seq = self.augmenter(input_seq, target_seq)

        # Metadata
        meta = {
            "input_files":  input_files,
            "target_files": target_files,
            "idx":          idx,
        }

        return (
            torch.from_numpy(input_seq),
            torch.from_numpy(target_seq),
            meta,
        )


# ─────────────────────────────────────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────────────────────────────────────

def build_dataloaders(
    batch_size:  int  = 4,
    num_workers: int  = 4,
    patch_size:  int  = 256,
    pin_memory:  bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build train / val / test DataLoaders.

    Assumes sequence indices have been built and saved via SequenceBuilder.

    Returns
    -------
    train_loader, val_loader, test_loader
    """
    train_seqs = SequenceBuilder.load_index("train")
    val_seqs   = SequenceBuilder.load_index("val")
    test_seqs  = SequenceBuilder.load_index("test")

    train_ds = INSATSequenceDataset(train_seqs, augment=True,  patch_size=patch_size)
    val_ds   = INSATSequenceDataset(val_seqs,   augment=False, patch_size=patch_size)
    test_ds  = INSATSequenceDataset(test_seqs,  augment=False, patch_size=patch_size)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds, batch_size=1, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
    )

    logger.info(
        f"DataLoaders: train={len(train_ds)}, "
        f"val={len(val_ds)}, test={len(test_ds)} sequences"
    )
    return train_loader, val_loader, test_loader