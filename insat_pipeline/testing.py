# import h5py

# file = r"data/raw/3RIMG_01MAY2026_0015_L1C_ASIA_MER_V01R00_B12346.h5"

# with h5py.File(file, "r") as f:
#     print(list(f.keys()))


# inspect.py — run this first, takes 10 seconds
import h5py, numpy as np

f = h5py.File(r"data/raw/3RIMG_01MAY2026_0015_L1C_ASIA_MER_V01R00_B12346.h5", "r")

print("=== KEYS ===")
for k in f.keys():
    d = f[k]
    if hasattr(d, 'shape'):
        print(f"  {k:30s} shape={d.shape}  dtype={d.dtype}")

print("\n=== X/Y ranges ===")
print("X:", f["X"][:].min(), "->", f["X"][:].max())
print("Y:", f["Y"][:].min(), "->", f["Y"][:].max())

print("\n=== Radiance ranges ===")
for ch in ["VIS_RADIANCE","SWIR_RADIANCE","TIR1_RADIANCE","WV_RADIANCE"]:
    d = f[ch][:]
    d = d[d > 0]   # exclude fill values
    print(f"  {ch}: min={d.min():.1f}  max={d.max():.1f}  mean={d.mean():.1f}")

print("\n=== Projection Info ===")
print(f["Projection_Information"][()])
f.close()