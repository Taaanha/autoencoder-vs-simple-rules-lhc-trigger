"""Lesson 1, step 1: look inside the files before modelling anything."""
from pathlib import Path

import h5py
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"

for path in sorted(DATA.glob("*.h5")):
    with h5py.File(path, "r") as f:
        print(f"\n== {path.name}")
        for key in f:
            print(f"   {key}: shape={f[key].shape} dtype={f[key].dtype}")
        for key in f:
            if "Names" in key or "Classes" in key:
                print(f"   {key} values: {f[key][()][:20]}")
        x = f["Particles"][:100_000]
    pt, code = x[:, :, 0], x[:, :, 3]
    present = pt > 0
    print(f"   type codes seen: {np.unique(code)}")
    print(f"   mean objects per event: {present.sum(1).mean():.2f}")
    for name, sl in [("MET", slice(0, 1)), ("electrons", slice(1, 5)),
                     ("muons", slice(5, 9)), ("jets", slice(9, 19))]:
        n = present[:, sl].sum(1)
        print(f"   {name:9s} mean count {n.mean():.3f}  "
              f"max pT {pt[:, sl].max():.1f}")
    print(f"   NaNs: {np.isnan(x).sum()}  eta range: "
          f"[{x[:, :, 1].min():.2f}, {x[:, :, 1].max():.2f}]  phi range: "
          f"[{x[:, :, 2].min():.2f}, {x[:, :, 2].max():.2f}]")
    print("   first event (non-empty rows: pT, eta, phi, type):")
    for row in x[0][x[0][:, 0] > 0]:
        print("     ", np.round(row, 3))
