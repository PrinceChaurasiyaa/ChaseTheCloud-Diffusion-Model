"""
insat_reader.py — Low-level HDF5 reader for INSAT-3DR/3DS Level-1C products.

INSAT-3DR HDF5 structure (typical):
  /
  ├── IMG_VIS        (H, W) float32  — visible channel
  ├── IMG_SWIR       (H, W) float32
  ├── IMG_TIR1       (H, W) float32
  ├── IMG_TIR2       (H, W) float32
  ├── IMG_WV         (H, W) float32
  ├── Latitude       (H, W) float32  — per-pixel lat
  ├── Longitude      (H, W) float32  — per-pixel lon
  └── (various attributes: time, satellite, calibration info)

Usage:
    reader = INSATReader("3RIMG_01JAN2023_0000_L1C_STD.h5")
    frame  = reader.read_frame(channels=["VIS", "TIR1", "WV"])
    meta   = reader.metadata
"""

import os
import logging
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np

from config import CHANNEL_NAMES, CHANNEL_VALID_RANGE, ACTIVE_CHANNELS

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Filename parser
# ─────────────────────────────────────────────────────────────────────────────

def parse_insat_filename(filename: str) -> Dict:
    """
    Parse metadata from INSAT-3DR/3DS ASIA_MER L1C filename.

    Actual format confirmed: 3RIMG_01MAY2026_0015_L1C_ASIA_MER_V01R00_B12346.h5
    Parts after split('_'):  ['3RIMG', '01MAY2026', '0015', 'L1C',
                               'ASIA', 'MER', 'V01R00', 'B12346']

    Returns dict with satellite, datetime, product_type, region.
    """
    basename = os.path.basename(filename).replace(".h5", "")
    parts    = basename.split("_")

    satellite_code = parts[0][:2]  # "3R" or "3S"
    satellite_map  = {"3R": "INSAT-3DR", "3S": "INSAT-3DS"}

    try:
        # parts[1] = "01MAY2026", parts[2] = "0015"
        dt_str = f"{parts[1]}_{parts[2]}"
        dt_obj = datetime.strptime(dt_str, "%d%b%Y_%H%M")
    except (ValueError, IndexError):
        logger.warning(f"Could not parse datetime from filename: {filename}")
        dt_obj = None

    return {
        "satellite":    satellite_map.get(satellite_code, "UNKNOWN"),
        "datetime":     dt_obj,
        "product_type": parts[3] if len(parts) > 3 else "UNKNOWN",   # "L1C"
        "region":       parts[4] if len(parts) > 4 else "UNKNOWN",   # "ASIA"
        "projection":   parts[5] if len(parts) > 5 else "UNKNOWN",   # "MER"
        "filename":     basename,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Core HDF5 reader
# ─────────────────────────────────────────────────────────────────────────────

class INSATReader:
    """
    Reads a single INSAT-3DR/3DS Level-1C HDF5 file.

    Parameters
    ----------
    filepath : str
        Path to the .h5 file downloaded from MOSDAC.
    channels : list of str, optional
        Which channels to load. Defaults to ACTIVE_CHANNELS from config.
    """

    def __init__(self, filepath: str, channels: Optional[List[str]] = None):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"INSAT file not found: {filepath}")

        self.filepath  = filepath
        self.channels  = channels or ACTIVE_CHANNELS
        self.metadata  = parse_insat_filename(filepath)
        self._h5       = None   # lazy-open

    # ── context manager ──────────────────────────────────────────────────────

    def __enter__(self):
        self._h5 = h5py.File(self.filepath, "r")
        return self

    def __exit__(self, *args):
        if self._h5:
            self._h5.close()
            self._h5 = None

    # ── internal helpers ─────────────────────────────────────────────────────

    def _open(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.filepath, "r")

    def _read_dataset(self, dataset_name: str) -> np.ndarray:
        """Read a named dataset from the open HDF5 file."""
        self._open()
        if dataset_name not in self._h5:
            raise KeyError(
                f"Dataset '{dataset_name}' not found in {self.filepath}.\n"
                f"Available keys: {list(self._h5.keys())}"
            )
        data = self._h5[dataset_name][:]
        return data.astype(np.float32)

    # ── public API ────────────────────────────────────────────────────────────

    def list_datasets(self) -> List[str]:
        """Return all dataset keys in the HDF5 file."""
        self._open()
        return list(self._h5.keys())

    def read_channel(self, channel: str) -> np.ndarray:
        """
        Read and return a single channel as float32 (H, W).

        Handles the ASIA_MER product shape (1, 1616, 1737) by squeezing
        the leading batch dimension to give (1616, 1737).

        Applies:
          1. Squeeze leading dim if shape is (1, H, W)
          2. Fill-value masking  (replaces fill/invalid values with NaN)
          3. Physical range clip (clips to valid_range from config)
        """
        dataset_name = CHANNEL_NAMES.get(channel)
        if dataset_name is None:
            raise ValueError(
                f"Unknown channel '{channel}'. "
                f"Valid options: {list(CHANNEL_NAMES.keys())}"
            )

        data = self._read_dataset(dataset_name)   # may be (1, H, W) or (H, W)

        # Squeeze leading batch dimension — confirmed shape (1, 1616, 1737)
        if data.ndim == 3 and data.shape[0] == 1:
            data = data[0]   # -> (H, W)
        elif data.ndim == 3:
            # Multiple time steps — take first
            logger.warning(f"Channel {channel} has {data.shape[0]} time steps, using first")
            data = data[0]

        # Mask fill values — INSAT RADIANCE uses -999.0 or very large negatives
        fill_mask = (data <= -999.0) | (data >= 1e6)
        data[fill_mask] = np.nan

        # Clip to physically valid radiance range
        vmin, vmax = CHANNEL_VALID_RANGE[channel]
        data = np.clip(data, vmin, vmax)

        logger.debug(
            f"Channel {channel}: shape={data.shape}, "
            f"min={np.nanmin(data):.4f}, max={np.nanmax(data):.4f}, "
            f"nan_pct={100*np.isnan(data).mean():.1f}%"
        )
        return data

    def read_latlon(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert X/Y Mercator projected coordinates -> geographic lat/lon.

        Confirmed HDF5 structure for ASIA_MER product:
          X : (1737,) float64  — easting  in metres, range ≈ ±3.47M m
          Y : (1616,) float64  — northing in metres, range ≈ -1.06M to +5.40M m

        The ASIA_MER product uses a Mercator projection centred on 74°E.
        Projection_Information contains only an integer flag (not a WKT string),
        so we hardcode the correct proj4 string for this product family.

        Returns
        -------
        lat : np.ndarray (H, W) in degrees North
        lon : np.ndarray (H, W) in degrees East
        """
        self._open()

        if "X" not in self._h5 or "Y" not in self._h5:
            raise KeyError(
                f"Expected 'X' and 'Y' datasets not found. "
                f"Available keys: {self.list_datasets()}"
            )

        x_1d = self._h5["X"][:].astype(np.float64)   # (1737,) eastings  metres
        y_1d = self._h5["Y"][:].astype(np.float64)   # (1616,) northings metres

        # Build 2D meshgrid: X varies along columns, Y along rows
        x_grid, y_grid = np.meshgrid(x_1d, y_1d)     # both (1616, 1737)

        # INSAT-3DR ASIA_MER Mercator projection — central meridian 74°E
        # Confirmed via MOSDAC product documentation for ASIA sector files
        try:
            from pyproj import CRS, Transformer
            src_crs = CRS.from_proj4(
                "+proj=merc +lon_0=74.0 +lat_ts=0.0 "
                "+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
            )
            dst_crs     = CRS.from_epsg(4326)   # WGS84 geographic
            transformer = Transformer.from_crs(src_crs, dst_crs, always_xy=True)

            # always_xy=True means input=(easting, northing), output=(lon, lat)
            lon_grid, lat_grid = transformer.transform(x_grid, y_grid)

            logger.info(
                f"Lat/lon range: lat=[{lat_grid.min():.2f}, {lat_grid.max():.2f}] "
                f"lon=[{lon_grid.min():.2f}, {lon_grid.max():.2f}]"
            )
            return lat_grid.astype(np.float32), lon_grid.astype(np.float32)

        except ImportError:
            logger.error(
                "pyproj not installed. Install with: pip install pyproj\n"
                "Returning raw X/Y as a fallback — reprojection will be incorrect."
            )
            return y_grid.astype(np.float32), x_grid.astype(np.float32)

    def read_frame(self, channels: Optional[List[str]] = None) -> Dict:
        """
        Read all requested channels and return a structured frame dict.

        Returns
        -------
        dict with keys:
            'data'     : np.ndarray (C, H, W) — stacked channels
            'channels' : list of channel names (matches axis 0 of data)
            'lat'      : np.ndarray (H, W)
            'lon'      : np.ndarray (H, W)
            'metadata' : dict from parse_insat_filename
        """
        channels  = channels or self.channels
        self._open()

        arrays = []
        loaded  = []

        for ch in channels:
            try:
                arr = self.read_channel(ch)
                arrays.append(arr)
                loaded.append(ch)
            except KeyError as e:
                logger.warning(f"Skipping channel {ch}: {e}")

        if not arrays:
            raise RuntimeError(f"No channels could be loaded from {self.filepath}")

        # Stack to (C, H, W)
        data = np.stack(arrays, axis=0)

        lat, lon = self.read_latlon()

        logger.info(
            f"Loaded frame: {self.metadata['datetime']} | "
            f"channels={loaded} | shape={data.shape}"
        )

        return {
            "data":     data,
            "channels": loaded,
            "lat":      lat,
            "lon":      lon,
            "metadata": self.metadata,
        }

    def get_timestamp(self) -> Optional[datetime]:
        """Return the timestamp parsed from the filename."""
        return self.metadata.get("datetime")

    def close(self):
        if self._h5:
            self._h5.close()
            self._h5 = None