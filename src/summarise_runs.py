"""Combine results/ae_d<size>_s<seed>.txt files: mean and spread over seeds."""
import re
import sys

import numpy as np

from common import ROOT

DOORWAY = int(sys.argv[1]) if len(sys.argv) > 1 else 3
LINE = re.compile(r"^\s+(.+?->.+?)\s{2,}([\d.]+)%\s+([\d.]+)%")

runs = sorted((ROOT / "results").glob(f"ae_d{DOORWAY}_s*.txt"))
table = {}  # (fpr, signal) -> list of (simple, autoencoder), one per run
for path in runs:
    fpr = None
    for line in path.read_text().splitlines():
        if line.startswith("FPR"):
            fpr = line.split()[1]
        elif fpr and (m := LINE.match(line)):
            table.setdefault((fpr, m[1].strip()), []).append((float(m[2]), float(m[3])))

print(f"doorway={DOORWAY}, {len(runs)} runs, validation data, efficiencies in %")
print(f"{'FPR':7s} {'signal':15s} {'simple':>7s} {'AE mean':>8s} {'AE std':>7s} "
      f"{'AE min':>7s} {'AE max':>7s} {'AE wins':>8s}")
for (fpr, signal), values in table.items():
    assert len(values) == len(runs), "a run is incomplete"
    simple, ae = np.array(values).T
    print(f"{fpr:7s} {signal:15s} {simple[0]:7.2f} {ae.mean():8.2f} {ae.std(ddof=1):7.2f} "
          f"{ae.min():7.2f} {ae.max():7.2f} {(ae > simple).sum():5d}/{len(ae)}")
