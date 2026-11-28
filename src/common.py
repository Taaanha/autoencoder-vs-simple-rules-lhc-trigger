"""Shared loading code and the one train/validation/test split used everywhere."""
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

BACKGROUND = "background_for_training.h5"
SIGNALS = {
    "A -> 4l": "Ato4l_lepFilter_13TeV.h5",
    "LQ -> b tau": "leptoquark_LOWMASS_lepFilter_13TeV.h5",
    "h0 -> tau tau": "hToTauTau_13TeV_PU20.h5",
    "h+ -> tau nu": "hChToTauNu_13TeV_PU20.h5",
}
SPLIT_SEED = 2026


def load(filename):
    """Return an (events, 19 objects, [pT, eta, phi, type]) float32 array."""
    with h5py.File(DATA / filename, "r") as f:
        d = f["Particles"]
        out = np.empty(d.shape, dtype=np.float32)
        # Read in chunks so we never hold a full float64 copy (RAM is limited).
        for start in range(0, len(out), 500_000):
            out[start:start + 500_000] = d[start:start + 500_000]
    return out


def background_split(n_events):
    """50% train, 25% validation, 25% test. The test part is for final numbers only."""
    order = np.random.default_rng(SPLIT_SEED).permutation(n_events)
    a, b = n_events // 2, 3 * n_events // 4
    return {"train": order[:a], "val": order[a:b], "test": order[b:]}


def event_features(x):
    """Simple per-event numbers a human can understand."""
    pt = x[:, :, 0]
    return {
        "MET [GeV]": pt[:, 0],
        "Sum of lepton and jet pT [GeV]": pt[:, 1:].sum(axis=1),
        "Leading lepton pT [GeV]": pt[:, 1:9].max(axis=1),
        "Number of jets": (pt[:, 9:] > 0).sum(axis=1),
    }
