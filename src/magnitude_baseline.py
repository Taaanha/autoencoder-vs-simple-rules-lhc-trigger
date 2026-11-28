"""No-AI guard: mean of the squared inputs the autoencoder sees (VALIDATION data).

This equals the autoencoder's score if its copy were always all zeros.
"pT only" repeats it without the angles.
"""
import numpy as np

from common import BACKGROUND, ROOT, SIGNALS, background_split, load
from scores import efficiency, threshold_at_fpr
from train_autoencoder import to_inputs


def formulas(events):
    x = to_inputs(events).numpy()
    return {"all 57 inputs": (x ** 2).mean(axis=1),
            "pT only": (x[:, 0::3] ** 2).mean(axis=1)}


def autoencoder_means(doorway):
    """(fpr, signal) -> (mean, min, max) efficiency from the 5-seed summary file."""
    out = {}
    for line in (ROOT / "results" / f"summary_d{doorway}.txt").read_text().splitlines()[2:]:
        p = line.split()
        fpr, name = float(p[0]), " ".join(p[1:-6])
        out[(fpr, name)] = (float(p[-5]), float(p[-3]), float(p[-2]))
    return out


raw = load(BACKGROUND)
background = formulas(raw[background_split(len(raw))["val"]])
del raw
signals = {name: formulas(load(f)) for name, f in SIGNALS.items()}
ae = autoencoder_means(3)

print("validation data, efficiencies in %  (autoencoder: size 3, 5 runs)")
print(f"{'FPR':7s} {'signal':15s} " + " ".join(f"{k:>14s}" for k in background)
      + f" {'AE mean':>8s} {'AE min':>7s} {'AE max':>7s}")
for fpr in (1e-2, 1e-3, 1e-4):
    limit = {k: threshold_at_fpr(v, fpr) for k, v in background.items()}
    for name, s in signals.items():
        cells = " ".join(f"{100 * efficiency(s[k], limit[k]):14.2f}" for k in background)
        mean, low, high = ae[(fpr, name)]
        print(f"{fpr:<7g} {name:15s} {cells} {mean:8.2f} {low:7.2f} {high:7.2f}")
