"""Jet-count guard with exact false positive rate (VALIDATION data).

Counts are whole numbers, so many events tie. We keep everything above a cut,
plus a random fraction p of the events exactly at the cut, with p chosen so the
background rate equals the target. We compute the expected efficiency directly.
"""
import numpy as np

from common import BACKGROUND, ROOT, SIGNALS, background_split, event_features, load

JETS = "Number of jets"


def cut_with_ties(background, fpr):
    """Return (cut, p): keep count > cut, and a fraction p of count == cut."""
    for cut in np.unique(background)[::-1]:  # from the highest count downwards
        above = np.mean(background > cut)
        at = np.mean(background == cut)
        if above + at >= fpr:
            return cut, (fpr - above) / at
    raise ValueError("fpr must be at most 1")


def efficiency_with_ties(counts, cut, p):
    return np.mean(counts > cut) + p * np.mean(counts == cut)


def autoencoder_means(doorway):
    out = {}
    for line in (ROOT / "results" / f"summary_d{doorway}.txt").read_text().splitlines()[2:]:
        q = line.split()
        out[(float(q[0]), " ".join(q[1:-6]))] = (float(q[-5]), float(q[-3]), float(q[-2]))
    return out


if __name__ == "__main__":
    # Self-check: the 100-event example from the lesson.
    toy = np.array([0] * 95 + [3] * 4 + [4])
    cut, p = cut_with_ties(toy, 0.03)
    assert cut == 3 and np.isclose(p, 0.5)
    assert np.isclose(efficiency_with_ties(toy, cut, p), 0.03)

    raw = load(BACKGROUND)
    background = event_features(raw[background_split(len(raw))["val"]])[JETS]
    del raw
    signals = {n: event_features(load(f))[JETS] for n, f in SIGNALS.items()}
    ae = autoencoder_means(3)

    print("validation data, efficiencies in %  (autoencoder: size 3, 5 runs)")
    print(f"{'FPR':7s} {'signal':15s} {'jet count':>10s} {'AE mean':>8s} {'AE min':>7s} "
          f"{'AE max':>7s}  verdict")
    for fpr in (1e-2, 1e-3, 1e-4):
        cut, p = cut_with_ties(background, fpr)
        actual = efficiency_with_ties(background, cut, p)
        for name, counts in signals.items():
            eff = 100 * efficiency_with_ties(counts, cut, p)
            mean, low, high = ae[(fpr, name)]
            verdict = "AE ahead" if eff < low else "count ahead" if eff > high else "within AE range"
            print(f"{fpr:<7g} {name:15s} {eff:10.2f} {mean:8.2f} {low:7.2f} {high:7.2f}  {verdict}")
        print(f"        keep jets > {cut}, plus {p:.1%} of events with exactly {cut}; "
              f"background rate {actual:.6f}")
