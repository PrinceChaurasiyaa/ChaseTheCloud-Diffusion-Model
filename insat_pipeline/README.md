# INSAT Cloud Motion Prediction — Data Pipeline

Complete preprocessing pipeline for INSAT-3DR/3DS Level-1C satellite imagery,
preparing data for a Conditional Diffusion Model-based cloud motion forecasting system.

---

## Project Structure

```
insat_pipeline/
├── config.py          # All paths, constants, channel specs, sequence config
├── insat_reader.py    # Low-level HDF5 reader for INSAT .h5 files
├── georef.py          # Reprojection to uniform lat/lon grid
├── preprocess.py      # Normalisation, NaN handling, stats computation
├── dataset.py         # Sequence builder + PyTorch Dataset + DataLoader factory
├── pipeline.py        # Master orchestrator — run this end-to-end
├── visualize.py       # Sanity-check plotting utilities
├── requirements.txt
└── data/
    ├── raw/           ← put your MOSDAC .h5 files here
    ├── processed/     ← pipeline writes .npy files here
    └── sequences/     ← sequence index .txt files
```

---

## Step 0: Installation

```bash
# Create environment
conda create -n insat_pipeline python=3.10
conda activate insat_pipeline

# GDAL first (always via conda)
conda install -c conda-forge gdal

# Then pip packages
pip install -r requirements.txt
```

---

## Step 1: Get INSAT Data from MOSDAC

1. Register at https://mosdac.gov.in
2. Navigate to: Data -> INSAT-3DR -> Imager -> Level-1C Standard Products
3. Download .h5 files for your target period (recommend starting with 1 month)
4. Place all .h5 files in `data/raw/`

Expected filename format: `3RIMG_01JAN2023_0000_L1C_STD.h5`

---

## Step 2: Run the Pipeline

```bash
# Process everything end-to-end
python pipeline.py --all

# Or step by step:
python pipeline.py --process           # HDF5 -> .npy (clip + NaN fill)
python pipeline.py --compute_stats     # compute per-channel mean/std
python pipeline.py --normalize         # apply z-score normalisation
python pipeline.py --build_index       # build train/val/test sequence lists

# Check current pipeline state
python pipeline.py --summary
```

---

## Step 3: Verify the Pipeline

```python
from insat_reader import INSATReader
from georef import INSATGeoref
from visualize import quick_sanity_check

# Test with a single file
reader = INSATReader("data/raw/3RIMG_01JAN2023_0000_L1C_STD.h5")
raw    = reader.read_frame()

georef = INSATGeoref()
reprojected = georef.reproject_frame(raw)

# Produces frame mosaic, histograms, NaN coverage plots in outputs/
quick_sanity_check(reprojected, out_dir="outputs/sanity_check")
```

---

## Step 4: Use in Training

```python
from dataset import build_dataloaders

train_loader, val_loader, test_loader = build_dataloaders(
    batch_size=4,
    num_workers=4,
    patch_size=256,
)

for input_batch, target_batch, meta in train_loader:
    # input_batch  : (B, T_in * C, H, W)  = (4, 16, 256, 256)
    # target_batch : (B, T_tgt * C, H, W) = (4, 8,  256, 256)
    print(input_batch.shape, target_batch.shape)
    break
```

---

## Configuration

Edit `config.py` to change:

| Parameter | Default | Description |
|---|---|---|
| `ACTIVE_CHANNELS` | `["VIS","SWIR","TIR1","WV"]` | Which channels to use |
| `TARGET_RESOLUTION` | `0.04` | Output grid resolution (degrees) |
| `SEQ_CFG.n_input_frames` | `4` | Past frames fed to model |
| `SEQ_CFG.n_target_frames` | `2` | Future frames to predict |
| `SEQ_CFG.patch_size` | `256` | Spatial crop size |
| `SPLIT_MONTHS` | Train: 1–9, Val: 10, Test: 11–12 | Date-based splits |

---

## Important Notes

**Temporal split is mandatory.** Never use random shuffle for train/val/test.
Satellite sequences are temporally correlated — random splits cause severe data leakage.

**Compute stats on training split only.** The `--compute_stats` step uses only
January–September data. This prevents normalisation leakage from val/test periods.

**GDAL must be installed via conda**, not pip, for reliable geospatial reprojection.

**NaN handling:** INSAT-3DR has a scan gap at nadir (~0.1% of pixels).
VIS/SWIR channels are NaN at night (no solar illumination). The pipeline
imputes these with per-channel median values before training.

---

## Next Steps After Data Pipeline

Once your DataLoader is returning batches, the next module to build is
`model/unet.py` — the UNet backbone for the conditional diffusion model.

Ask: "Help me build the UNet backbone for the DDPM model"
