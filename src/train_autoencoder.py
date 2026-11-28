"""Train an autoencoder on ordinary events, then compare it with the simple guard.

Usage:  python src/train_autoencoder.py [doorway_size] [seed]
Only training and validation background are used. The test part stays untouched.
"""
import sys
import time

import numpy as np
import torch
from torch import nn

from common import BACKGROUND, ROOT, SIGNALS, background_split, event_features, load
from scores import efficiency, threshold_at_fpr

DOORWAY = int(sys.argv[1]) if len(sys.argv) > 1 else 3
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0
EPOCHS, BATCH = 10, 1024
SUM_PT = "Sum of lepton and jet pT [GeV]"


def to_inputs(events):
    """19 objects x (pT, eta, phi) -> 57 numbers of similar size.

    pT spans a huge range, so we take log(1 + pT). Empty slots stay exactly 0.
    """
    x = np.empty((len(events), 19, 3), dtype=np.float32)
    x[:, :, 0] = np.log1p(events[:, :, 0]) / 5.0
    x[:, :, 1] = events[:, :, 1] / 4.0
    x[:, :, 2] = events[:, :, 2] / np.pi
    return torch.from_numpy(x.reshape(len(events), 57))


def build_model(doorway):
    return nn.Sequential(
        # encoder: squeeze
        nn.Linear(57, 32), nn.ReLU(),
        nn.Linear(32, 16), nn.ReLU(),
        nn.Linear(16, doorway),
        # decoder: rebuild
        nn.Linear(doorway, 16), nn.ReLU(),
        nn.Linear(16, 32), nn.ReLU(),
        nn.Linear(32, 57),
    )


@torch.no_grad()
def scores_for(model, inputs):
    """Anomaly score of every event: mean squared error across its 57 numbers."""
    return np.concatenate([
        ((part - model(part)) ** 2).mean(dim=1).numpy()
        for part in inputs.split(100_000)
    ])


def main():
    torch.manual_seed(SEED)
    raw = load(BACKGROUND)
    split = background_split(len(raw))
    train = to_inputs(raw[split["train"]])
    val_events = raw[split["val"]]
    del raw
    val = to_inputs(val_events)

    model = build_model(DOORWAY)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(1, EPOCHS + 1):
        start, total = time.time(), 0.0
        for rows in torch.randperm(len(train)).split(BATCH):
            batch = train[rows]
            error = ((batch - model(batch)) ** 2).mean()
            optimiser.zero_grad()
            error.backward()    # which way should each setting move?
            optimiser.step()    # nudge the settings that way
            total += error.item() * len(batch)
        print(f"epoch {epoch:2d}  training error {total / len(train):.5f}  "
              f"validation error {scores_for(model, val).mean():.5f}  "
              f"({time.time() - start:.0f}s)", flush=True)

    (ROOT / "models").mkdir(exist_ok=True)
    torch.save(model.state_dict(), ROOT / "models" / f"ae_d{DOORWAY}_s{SEED}.pt")

    background = {"simple": event_features(val_events)[SUM_PT],
                  "autoencoder": scores_for(model, val)}
    signals = {}
    for name, filename in SIGNALS.items():
        events = load(filename)
        signals[name] = {"simple": event_features(events)[SUM_PT],
                         "autoencoder": scores_for(model, to_inputs(events))}

    print(f"\ndoorway={DOORWAY} seed={SEED}  (validation data)")
    for fpr in (1e-2, 1e-3, 1e-4):
        print(f"\nFPR {fpr:g}   {'signal':15s} {'simple':>8s} {'autoencoder':>12s}")
        limit = {k: threshold_at_fpr(v, fpr) for k, v in background.items()}
        for name, s in signals.items():
            print(f"{'':11s}{name:15s} {efficiency(s['simple'], limit['simple']):8.2%} "
                  f"{efficiency(s['autoencoder'], limit['autoencoder']):12.2%}")


if __name__ == "__main__":
    main()
