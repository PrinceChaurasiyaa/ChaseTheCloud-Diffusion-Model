"""
visualize.py — Plotting and sanity-check utilities for the INSAT pipeline.

Used during development to verify:
  - Raw channel values look physically sensible
  - Reprojected grids align correctly with India's geography
  - Normalised distributions are zero-centred
  - Sequence pairs (input->target) make temporal sense

Usage:
    from visualize import plot_frame, plot_sequence, plot_channel_histograms
"""

import logging
import os
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Color maps per channel (physically intuitive)
# ─────────────────────────────────────────────────────────────────────────────

CHANNEL_CMAPS = {
    "VIS":   "gray",            # brightness -> white = cloud tops
    "SWIR":  "gray",
    "MIR":   "inferno_r",       # temperature -> cold cloud tops = bright
    "TIR1":  "RdBu_r",          # thermal IR — cold tops bright
    "TIR2":  "RdBu_r",
    "WV":    "Blues",            # water vapour — blue = moist
}

CHANNEL_LABELS = {
    "VIS":   "Visible (Albedo %)",
    "SWIR":  "SWIR (Albedo %)",
    "MIR":   "MIR Brightness Temp (K)",
    "TIR1":  "TIR1 Brightness Temp (K)",
    "TIR2":  "TIR2 Brightness Temp (K)",
    "WV":    "WV Brightness Temp (K)",
}


# ─────────────────────────────────────────────────────────────────────────────
# Single frame plot
# ─────────────────────────────────────────────────────────────────────────────

def plot_frame(
    frame:      Dict,
    save_path:  Optional[str] = None,
    title:      Optional[str] = None,
    figsize_per_channel: tuple = (4, 4),
):
    """
    Plot all channels in a frame dict side by side.

    Parameters
    ----------
    frame : dict with 'data' (C,H,W), 'channels', 'lat_grid', 'lon_grid'
    """
    data     = frame["data"]      # (C, H, W)
    channels = frame["channels"]
    C        = len(channels)

    lat = frame.get("lat_grid", np.linspace(6, 38, data.shape[1]))
    lon = frame.get("lon_grid", np.linspace(66, 100, data.shape[2]))

    fig, axes = plt.subplots(
        1, C,
        figsize=(figsize_per_channel[0] * C, figsize_per_channel[1]),
        squeeze=False,
    )

    for c_idx, ch in enumerate(channels):
        ax  = axes[0, c_idx]
        img = data[c_idx]
        cmap = CHANNEL_CMAPS.get(ch, "viridis")

        # Invert TIR/WV so cold cloud tops appear bright (meteorological convention)
        if ch in ("TIR1", "TIR2", "MIR", "WV"):
            img_plot = np.nanmax(img) - img
        else:
            img_plot = img

        im = ax.imshow(
            img_plot,
            extent=[lon.min(), lon.max(), lat.min(), lat.max()],
            origin="upper",
            cmap=cmap,
            interpolation="nearest",
        )
        ax.set_title(f"{ch}\n{CHANNEL_LABELS.get(ch, ch)}", fontsize=9)
        ax.set_xlabel("Longitude (°E)", fontsize=7)
        ax.set_ylabel("Latitude (°N)", fontsize=7)
        ax.tick_params(labelsize=7)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    dt = frame.get("metadata", {}).get("datetime", "")
    sup_title = title or f"INSAT Frame — {dt}"
    fig.suptitle(sup_title, fontsize=11, y=1.02)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved frame plot: {save_path}")

    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Sequence plot (input -> target)
# ─────────────────────────────────────────────────────────────────────────────

def plot_sequence(
    input_tensor:  np.ndarray,   # (T_in * C, H, W)
    target_tensor: np.ndarray,   # (T_tgt * C, H, W)
    n_channels:    int           = 4,
    channel_names: List[str]     = None,
    save_path:     Optional[str] = None,
):
    """
    Plot a full input -> target sequence for a single training example.
    Shows the first channel (VIS) across all time steps.
    """
    channel_names = channel_names or ["VIS", "SWIR", "TIR1", "WV"][:n_channels]

    T_in  = input_tensor.shape[0]  // n_channels
    T_tgt = target_tensor.shape[0] // n_channels

    total_steps = T_in + T_tgt
    fig, axes   = plt.subplots(
        1, total_steps,
        figsize=(3 * total_steps, 3.5),
    )

    for t in range(T_in):
        ax  = axes[t]
        img = input_tensor[t * n_channels]   # VIS channel of this timestep
        ax.imshow(img, cmap="gray", aspect="auto")
        ax.set_title(f"Input t-{T_in - 1 - t}", fontsize=9, color="#2266aa")
        ax.axis("off")

    for t in range(T_tgt):
        ax  = axes[T_in + t]
        img = target_tensor[t * n_channels]  # VIS channel
        ax.imshow(img, cmap="gray", aspect="auto")
        ax.set_title(f"Target t+{t + 1}", fontsize=9, color="#aa4422")
        ax.axis("off")

    # Divider between input and target
    fig.patches.extend([
        plt.Rectangle(
            (T_in / total_steps - 0.005, 0), 0.01, 1,
            fill=True, color="#888888", alpha=0.3,
            transform=fig.transFigure, clip_on=False,
        )
    ])

    plt.suptitle(
        "Sequence: Blue = conditioning input | Red = prediction target",
        fontsize=10, y=1.01,
    )
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved sequence plot: {save_path}")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Channel histogram (distribution check)
# ─────────────────────────────────────────────────────────────────────────────

def plot_channel_histograms(
    data:         np.ndarray,      # (C, H, W) — one frame or mean of many
    channels:     List[str],
    normalised:   bool        = False,
    save_path:    Optional[str] = None,
):
    """
    Plot per-channel value histograms for a sanity check.

    After normalisation, each histogram should be approximately N(0,1).
    """
    C = len(channels)
    fig, axes = plt.subplots(1, C, figsize=(4 * C, 3.5), squeeze=False)

    for c_idx, ch in enumerate(channels):
        ax   = axes[0, c_idx]
        vals = data[c_idx].ravel()
        vals = vals[~np.isnan(vals)]

        ax.hist(vals, bins=80, color="#3a7abf", alpha=0.7, edgecolor="none")
        ax.set_title(f"{ch}", fontsize=10)
        ax.set_xlabel("Value (normalised)" if normalised else "Physical value", fontsize=8)
        ax.set_ylabel("Count", fontsize=8)
        ax.tick_params(labelsize=7)

        mean_v = float(np.mean(vals))
        std_v  = float(np.std(vals))
        ax.axvline(mean_v, color="#e05a2b", linestyle="--", linewidth=1, label=f"μ={mean_v:.2f}")
        ax.axvline(mean_v + std_v, color="#e0a02b", linestyle=":", linewidth=1)
        ax.axvline(mean_v - std_v, color="#e0a02b", linestyle=":", linewidth=1, label=f"σ={std_v:.2f}")
        ax.legend(fontsize=7)

        if normalised:
            ax.axvline(0, color="black", linewidth=0.5)
            ax.set_xlim(-4, 4)

    plt.suptitle(
        "Channel value distributions" + (" (after normalisation)" if normalised else " (raw)"),
        fontsize=11,
    )
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved histogram plot: {save_path}")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# NaN coverage map
# ─────────────────────────────────────────────────────────────────────────────

def plot_nan_coverage(
    data:      np.ndarray,        # (C, H, W)
    channels:  List[str],
    lat_grid:  Optional[np.ndarray] = None,
    lon_grid:  Optional[np.ndarray] = None,
    save_path: Optional[str]        = None,
):
    """
    Show where NaN / missing data occurs per channel.
    Important for identifying INSAT-3D scan gaps and quality flag regions.
    """
    C = len(channels)
    fig, axes = plt.subplots(1, C, figsize=(4 * C, 3.5), squeeze=False)

    lat = lat_grid if lat_grid is not None else np.arange(data.shape[1])
    lon = lon_grid if lon_grid is not None else np.arange(data.shape[2])

    for c_idx, ch in enumerate(channels):
        ax       = axes[0, c_idx]
        nan_map  = np.isnan(data[c_idx]).astype(float)
        nan_frac = nan_map.mean()

        ax.imshow(
            nan_map,
            extent=[lon.min(), lon.max(), lat.min(), lat.max()],
            origin="upper",
            cmap="Reds",
            vmin=0, vmax=1,
        )
        ax.set_title(f"{ch}\n{100*nan_frac:.1f}% missing", fontsize=9)
        ax.set_xlabel("Lon", fontsize=7)
        ax.set_ylabel("Lat", fontsize=7)

    plt.suptitle("NaN / missing data coverage", fontsize=11)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved NaN coverage plot: {save_path}")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Quick sanity-check function (call after processing each file)
# ─────────────────────────────────────────────────────────────────────────────

def quick_sanity_check(reprojected_frame: Dict, out_dir: str = "outputs"):
    """
    Run all visual checks on a single processed frame and save to out_dir.
    Call this on the first few frames to verify your pipeline is working.
    """
    os.makedirs(out_dir, exist_ok=True)
    dt_str = reprojected_frame.get("metadata", {}).get("datetime", "unknown")
    if dt_str != "unknown":
        dt_str = dt_str.strftime("%Y%m%d_%H%M")

    # 1. Frame mosaic
    plot_frame(
        reprojected_frame,
        save_path=os.path.join(out_dir, f"frame_{dt_str}.png"),
        title=f"Reprojected frame — {dt_str}",
    )

    # 2. Channel histograms
    plot_channel_histograms(
        reprojected_frame["data"],
        channels=reprojected_frame["channels"],
        normalised=False,
        save_path=os.path.join(out_dir, f"hist_{dt_str}.png"),
    )

    # 3. NaN coverage
    plot_nan_coverage(
        reprojected_frame["data"],
        channels=reprojected_frame["channels"],
        lat_grid=reprojected_frame.get("lat_grid"),
        lon_grid=reprojected_frame.get("lon_grid"),
        save_path=os.path.join(out_dir, f"nan_{dt_str}.png"),
    )

    logger.info(f"Sanity check plots saved to {out_dir}/")
