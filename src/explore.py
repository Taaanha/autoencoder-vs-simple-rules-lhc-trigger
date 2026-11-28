"""Lesson 1, step 2: how do signals differ from ordinary events?

Uses only the TRAINING part of the background.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import BACKGROUND, ROOT, SIGNALS, background_split, event_features, load

x = load(BACKGROUND)
train = x[background_split(len(x))["train"]]
del x
samples = {"Background (train)": train}
samples.update({name: load(f) for name, f in SIGNALS.items()})
features = {name: event_features(a) for name, a in samples.items()}

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
colors = ["black", "#0072B2", "#E69F00", "#009E73", "#CC79A7"]
for ax, key in zip(axes.flat, features["Background (train)"]):
    if key == "Number of jets":
        bins = np.arange(-0.5, 11.5)
    else:
        bins = np.linspace(0, 800 if key.startswith("Sum") else 300, 60)
    for (name, f), color in zip(features.items(), colors):
        values = np.clip(f[key], bins[0], bins[-1] - 1e-3)  # overflow in last bin
        weights = np.full(len(values), 1 / len(values))
        ax.hist(values, bins=bins, weights=weights, histtype="step",
                label=name, color=color, linewidth=2 if name.startswith("Back") else 1.3)
    ax.set(yscale="log", xlabel=key, ylabel="Fraction of events")
axes[0, 0].legend(fontsize=8)
fig.suptitle("Event features (last bin includes overflow)")
fig.tight_layout()
(ROOT / "figures").mkdir(exist_ok=True)
fig.savefig(ROOT / "figures" / "lesson1_features.png", dpi=150)

print(f"{'sample':20s} {'events':>9s} " + " ".join(f"{k[:14]:>15s}" for k in features["Background (train)"])
      + "   (medians; jets = mean)")
for name, f in features.items():
    cells = [np.mean(v) if k == "Number of jets" else np.median(v) for k, v in f.items()]
    print(f"{name:20s} {len(samples[name]):9d} " + " ".join(f"{c:15.2f}" for c in cells))

lead = features["Background (train)"]["Leading lepton pT [GeV]"]
print(f"\nBackground: smallest leading-lepton pT = {lead.min():.2f} GeV, "
      f"fraction above 23 GeV = {(lead > 23).mean():.4f}")

# Is a lepton also stored as a jet? Compare directions of every lepton/jet pair.
for name, a in samples.items():
    a = a[:200_000]
    lep, jet = a[:, 1:9, None, :], a[:, None, 9:, :]
    deta = lep[..., 1] - jet[..., 1]
    dphi = np.angle(np.exp(1j * (lep[..., 2] - jet[..., 2])))
    both = (lep[..., 0] > 0) & (jet[..., 0] > 0)
    close = both & (np.hypot(deta, dphi) < 0.4)
    has_lep = lep[..., 0].reshape(len(a), -1).max(1) > 0
    print(f"{name:20s} events with a lepton overlapping a jet (dR<0.4): "
          f"{close.any(axis=(1, 2))[has_lep].mean():.1%}")
