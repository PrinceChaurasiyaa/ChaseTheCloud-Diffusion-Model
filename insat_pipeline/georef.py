"""
georef.py — Georeferencing and reprojection for INSAT satellite imagery.

Responsibilities:
  1. Reproject raw INSAT swath data to a uniform lat/lon grid
  2. Clip to the Indian subcontinent bounding box
  3. Resample all channels to a common spatial resolution

Why this matters:
  INSAT channels have different native resolutions (VIS ~1km, TIR ~4km, WV ~8km).
  For multi-channel model input, all channels must be on an IDENTICAL pixel grid.
  This module handles that alignment.

Usage:
    georef = INSATGeoref(domain=DOMAIN, resolution=TARGET_RESOLUTION)
    aligned = georef.reproject_frame(raw_frame)
"""

import logging
from typing import Dict, Tuple

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import zoom

from config import DOMAIN, TARGET_RESOLUTION

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Target grid builder
# ─────────────────────────────────────────────────────────────────────────────

def build_target_grid(
    domain: Dict       = DOMAIN,
    resolution: float  = TARGET_RESOLUTION,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build a uniform lat/lon grid for the target domain.

    Returns
    -------
    lat_grid : np.ndarray (H,)  — 1D latitude vector
    lon_grid : np.ndarray (W,)  — 1D longitude vector

    Grid shape: H = (lat_max - lat_min) / resolution
                W = (lon_max - lon_min) / resolution
    """
    lat_grid = np.arange(
        domain["lat_max"],
        domain["lat_min"],
        -resolution,
        dtype=np.float32,
    )
    lon_grid = np.arange(
        domain["lon_min"],
        domain["lon_max"],
        resolution,
        dtype=np.float32,
    )
    logger.info(
        f"Target grid: {len(lat_grid)}H x {len(lon_grid)}W "
        f"at {resolution}° (~{resolution*111:.1f} km)"
    )
    return lat_grid, lon_grid


# ─────────────────────────────────────────────────────────────────────────────
# Main georeferencing class
# ─────────────────────────────────────────────────────────────────────────────

class INSATGeoref:
    """
    Reprojects and clips INSAT frames to a uniform geographic grid.

    Parameters
    ----------
    domain     : dict  — lat/lon bounding box (from config.DOMAIN)
    resolution : float — output grid spacing in degrees
    """

    def __init__(
        self,
        domain:     Dict  = DOMAIN,
        resolution: float = TARGET_RESOLUTION,
    ):
        self.domain     = domain
        self.resolution = resolution
        self.lat_grid, self.lon_grid = build_target_grid(domain, resolution)
        self.H = len(self.lat_grid)
        self.W = len(self.lon_grid)
        logger.info(f"INSATGeoref initialised: output shape ({self.H}, {self.W})")

    # ── internal helpers ──────────────────────────────────────────────────────

    def _reproject_channel(
        self,
        data:     np.ndarray,   # (H_src, W_src) raw data
        lat_src:  np.ndarray,   # (H_src, W_src) or (H_src,)
        lon_src:  np.ndarray,   # (W_src,) or (H_src, W_src)
    ) -> np.ndarray:
        """
        Reproject a single channel from the source lat/lon grid to the
        uniform target grid using bilinear interpolation.

        Handles both:
          - Regular grids (1D lat/lon vectors) -> fast RegularGridInterpolator
          - Irregular swath grids (2D lat/lon) -> griddata scatter interpolation
        """
        # Detect grid type
        if lat_src.ndim == 1 and lon_src.ndim == 1:
            return self._reproject_regular(data, lat_src, lon_src)
        else:
            return self._reproject_irregular(data, lat_src, lon_src)

    def _reproject_regular(
        self,
        data:    np.ndarray,   # (H_src, W_src)
        lat_1d:  np.ndarray,   # (H_src,)  must be monotonic
        lon_1d:  np.ndarray,   # (W_src,)  must be monotonic
    ) -> np.ndarray:
        """Fast path: source data is already on a regular lat/lon grid."""

        # Ensure lat is descending (N->S) as required by RegularGridInterpolator
        if lat_1d[0] < lat_1d[-1]:
            lat_1d = lat_1d[::-1]
            data   = data[::-1, :]

        # Replace NaN with fill value for interpolation (restore after)
        nan_mask = np.isnan(data)
        fill_val = np.nanmedian(data) if not np.all(nan_mask) else 0.0
        data_filled = np.where(nan_mask, fill_val, data)

        interp = RegularGridInterpolator(
            (lat_1d, lon_1d),
            data_filled,
            method="linear",
            bounds_error=False,
            fill_value=np.nan,
        )

        # Build query points on target grid
        lon_mg, lat_mg = np.meshgrid(self.lon_grid, self.lat_grid)
        query_pts       = np.stack([lat_mg.ravel(), lon_mg.ravel()], axis=-1)

        result = interp(query_pts).reshape(self.H, self.W).astype(np.float32)
        return result

    def _reproject_irregular(
        self,
        data:    np.ndarray,   # (H_src, W_src)
        lat_2d:  np.ndarray,   # (H_src, W_src)
        lon_2d:  np.ndarray,   # (H_src, W_src)
    ) -> np.ndarray:
        """
        Slow path: source data is on a swath (irregular) grid.
        Uses scipy griddata with linear interpolation.
        Only called if the HDF5 file provides 2D lat/lon arrays.
        """
        from scipy.interpolate import griddata

        # Flatten source points, drop NaNs
        src_lat   = lat_2d.ravel()
        src_lon   = lon_2d.ravel()
        src_vals  = data.ravel()

        valid = (
            ~np.isnan(src_lat) & ~np.isnan(src_lon) & ~np.isnan(src_vals)
            & (src_lat >= self.domain["lat_min"]) & (src_lat <= self.domain["lat_max"])
            & (src_lon >= self.domain["lon_min"]) & (src_lon <= self.domain["lon_max"])
        )

        if valid.sum() < 10:
            logger.warning("Too few valid source points for reprojection — returning NaN array")
            return np.full((self.H, self.W), np.nan, dtype=np.float32)

        lon_mg, lat_mg = np.meshgrid(self.lon_grid, self.lat_grid)

        result = griddata(
            points=(src_lon[valid], src_lat[valid]),
            values=src_vals[valid],
            xi=(lon_mg, lat_mg),
            method="linear",
            fill_value=np.nan,
        ).astype(np.float32)

        return result

    # ── public API ────────────────────────────────────────────────────────────

    def reproject_frame(self, raw_frame: Dict) -> Dict:
        """
        Reproject all channels in a raw frame dict to the target grid.

        After the reader fix, raw_frame['lat'] and raw_frame['lon'] are
        2D arrays (H_src, W_src) converted from Mercator X/Y via pyproj.
        This method detects that and routes to the correct interpolation path.

        Parameters
        ----------
        raw_frame : dict as returned by INSATReader.read_frame()

        Returns
        -------
        dict with keys:
            'data'      : np.ndarray (C, H, W) on target grid
            'channels'  : list of channel names
            'lat_grid'  : 1D lat vector of target grid
            'lon_grid'  : 1D lon vector of target grid
            'metadata'  : pass-through from input
        """
        data     = raw_frame["data"]      # (C, H_src, W_src)
        lat_src  = raw_frame["lat"]       # (H_src, W_src) — 2D geographic grid
        lon_src  = raw_frame["lon"]       # (H_src, W_src)
        channels = raw_frame["channels"]

        logger.info(
            f"Reprojecting {len(channels)} channels, "
            f"source shape={data.shape[1:]}, target=({self.H},{self.W})"
        )

        # ── Determine if we can use the fast regular-grid path ────────────────
        # The Mercator->geographic transform produces a nearly-regular lat/lon
        # grid. Check if the lat column and lon row are monotonic — if yes,
        # we can use RegularGridInterpolator (much faster than griddata).
        use_2d = True
        lat_for_interp = lat_src
        lon_for_interp = lon_src

        if lat_src.ndim == 2:
            lat_col = lat_src[:, lat_src.shape[1] // 2]   # centre column
            lon_row = lon_src[lon_src.shape[0] // 2, :]   # centre row
            lat_mono = np.all(np.diff(lat_col) < 0) or np.all(np.diff(lat_col) > 0)
            lon_mono = np.all(np.diff(lon_row) > 0) or np.all(np.diff(lon_row) < 0)

            if lat_mono and lon_mono:
                # Close enough to regular — use 1D vectors for speed
                lat_for_interp = lat_col
                lon_for_interp = lon_row
                use_2d = False
                logger.info("Grid is regular — using fast RegularGridInterpolator path")
            else:
                logger.info("Grid is irregular — using griddata scatter path (slower)")

        reprojected = []
        for c_idx, ch_name in enumerate(channels):
            ch_data = data[c_idx]   # (H_src, W_src)
            if use_2d:
                out = self._reproject_irregular(ch_data, lat_for_interp, lon_for_interp)
            else:
                out = self._reproject_regular(ch_data, lat_for_interp, lon_for_interp)
            reprojected.append(out)
            logger.debug(f"  {ch_name}: reprojected, nan%={100*np.isnan(out).mean():.1f}")

        result_data = np.stack(reprojected, axis=0)   # (C, H, W)

        logger.info(
            f"Reprojection complete: output shape={result_data.shape}, "
            f"overall nan%={100*np.isnan(result_data).mean():.1f}%"
        )

        return {
            "data":     result_data,
            "channels": channels,
            "lat_grid": self.lat_grid,
            "lon_grid": self.lon_grid,
            "metadata": raw_frame["metadata"],
        }

    def resize_to_patch(self, data: np.ndarray, patch_size: int) -> np.ndarray:
        """
        Resize a (C, H, W) array to (C, patch_size, patch_size) using
        bilinear zoom. Used when the domain crop doesn't match patch_size exactly.
        """
        C, H, W = data.shape
        zoom_h = patch_size / H
        zoom_w = patch_size / W
        resized = zoom(data, (1, zoom_h, zoom_w), order=1)
        return resized.astype(np.float32)