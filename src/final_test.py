"""Runs PROTOCOL.md. Set the environment variable SPLIT to "val" (rehearsal) or "test".

The test run refuses to start if its results already exist.
"""
import os

import numpy as np
import torch

from common import BACKGROUND, ROOT, SIGNALS, background_split, event_features, load
from jet_count_baseline import efficiency_with_ties
from quantise import quantised_scorer
from train_autoencoder import build_model, scores_for, to_inputs

SPLIT = os.environ.get("SPLIT", "val")
RATES = (1e-2, 1e-3, 1e-4)
SIZES, SEEDS = (1, 3, 8, 16), range(5)
BITS = (32, 16, 12, 10, 8, 6, 4, 2)
RESAMPLES, BOOT_SEED = 200, 7


def cut_with_ties(background, rate):
    """Same rule as jet_count_baseline.cut_with_ties, but fast for continuous
    scores and counting events as whole numbers (see PROTOCOL.md, Deviations)."""
    values, counts = np.unique(background, return_counts=True)
    values, counts = values[::-1], counts[::-1]  # highest first
    kept = np.cumsum(counts)
    target = rate * len(background)
    i = np.searchsorted(kept, target * (1 - 1e-12))
    return values[i], (target - (kept[i] - counts[i])) / counts[i]


def simple_scores(events, inputs):
    f = event_features(events)
    total, met = f["Sum of lepton and jet pT [GeV]"], f["MET [GeV]"]
    x = inputs.numpy()
    return {"sum pT": total, "MET": met, "sum+MET": total + met,
            "squared inputs": (x ** 2).mean(axis=1),
            "squared pT inputs": (x[:, 0::3] ** 2).mean(axis=1),
            "jet count": f["Number of jets"]}


class Ranked:
    """A score list sorted once, so weighted (resampled) results are fast."""

    def __init__(self, scores):
        self.order = np.argsort(-scores, kind="stable")
        self.negated = -scores[self.order]  # ascending

    def totals(self, weights):
        return np.concatenate([[0.0], np.cumsum(weights[self.order], dtype=np.float64)])


def weighted_efficiency(background, signal, bg_weights, sig_weights, rate):
    bg = background.totals(bg_weights)
    target = rate * bg[-1]
    i = np.searchsorted(bg[1:], target * (1 - 1e-12))
    cut = background.negated[i]
    first = np.searchsorted(background.negated, cut, "left")
    last = np.searchsorted(background.negated, cut, "right")
    p = (target - bg[first]) / (bg[last] - bg[first])
    s = signal.totals(sig_weights)
    a = np.searchsorted(signal.negated, cut, "left")
    b = np.searchsorted(signal.negated, cut, "right")
    return (s[a] + p * (s[b] - s[a])) / s[-1]


def main():
    out = ROOT / "results" / f"final_{SPLIT}"
    if SPLIT == "test" and out.exists():
        raise SystemExit("Test results already exist. The protocol allows one run.")

    raw = load(BACKGROUND)
    split = background_split(len(raw))
    calibration = to_inputs(raw[split["train"][:100_000]])
    events = {"background": raw[split[SPLIT]]}
    del raw
    events.update({name: load(f) for name, f in SIGNALS.items()})
    inputs = {k: to_inputs(v) for k, v in events.items()}

    simple = {k: simple_scores(events[k], inputs[k]) for k in events}
    del events
    guards = list(simple["background"])

    def model_for(size, seed):
        m = build_model(size)
        m.load_state_dict(torch.load(ROOT / "models" / f"ae_d{size}_s{seed}.pt",
                                     weights_only=True))
        return m

    def evaluate(scores, rate, name):
        cut, p = cut_with_ties(scores["background"], rate)
        return efficiency_with_ties(scores[name], cut, p)

    rows = ["guard,size,bits,seed,rate,signal,efficiency"]

    def record(scores, guard, size="", bits="", seed=""):
        for rate in RATES:
            cut, p = cut_with_ties(scores["background"], rate)
            actual = efficiency_with_ties(scores["background"], cut, p)
            assert np.isclose(actual, rate, rtol=1e-6), (guard, rate, actual)
            for name in SIGNALS:
                eff = efficiency_with_ties(scores[name], cut, p)
                rows.append(f"{guard},{size},{bits},{seed},{rate},{name},{eff}")

    for g in guards:
        record({k: simple[k][g] for k in simple}, g)
    primary = {}  # seed -> scores of the size-3, 32-bit model
    for size in SIZES:
        for seed in SEEDS:
            model = model_for(size, seed)
            scores = {k: scores_for(model, v) for k, v in inputs.items()}
            record(scores, "autoencoder", size, 32, seed)
            if size == 3:
                primary[seed] = scores
        print(f"size {size} done", flush=True)
    for seed in SEEDS:
        model = model_for(3, seed)
        for bits in BITS:
            score = quantised_scorer(model, calibration, None if bits == 32 else bits)
            record({k: score(v) for k, v in inputs.items()}, "quantised", 3, bits, seed)
        print(f"bits seed {seed} done", flush=True)

    # Bootstrap: resample events, same resample for every guard.
    all_scores = {g: {k: simple[k][g] for k in simple} for g in guards}
    all_scores.update(primary)
    ranked = {g: {k: Ranked(np.asarray(v)) for k, v in s.items()} for g, s in all_scores.items()}
    rng = np.random.default_rng(BOOT_SEED)
    sizes = {k: len(v) for k, v in inputs.items()}

    # Check the fast weighted calculation against the plain one (all weights 1).
    ones = {k: np.ones(n) for k, n in sizes.items()}
    for g, s in all_scores.items():
        for rate in RATES:
            for name in SIGNALS:
                fast = weighted_efficiency(ranked[g]["background"], ranked[g][name],
                                           ones["background"], ones[name], rate)
                assert abs(fast - evaluate(s, rate, name)) < 1e-6, (g, rate, name)

    differences = {(g, r, n): [] for g in guards for r in RATES for n in SIGNALS}
    for rep in range(RESAMPLES):
        w = {k: np.bincount(rng.integers(0, n, n), minlength=n) for k, n in sizes.items()}
        for rate in RATES:
            for name in SIGNALS:
                eff = {g: weighted_efficiency(r["background"], r[name], w["background"],
                                              w[name], rate) for g, r in ranked.items()}
                ae = np.mean([eff[s] for s in SEEDS])
                for g in guards:
                    differences[(g, rate, name)].append(ae - eff[g])
        if (rep + 1) % 50 == 0:
            print(f"resample {rep + 1}/{RESAMPLES}", flush=True)

    verdicts = ["rate,signal,guard,guard_eff,ae_mean,ae_min,ae_max,diff_low,diff_high,verdict"]
    for (g, rate, name), d in differences.items():
        simple_eff = evaluate(all_scores[g], rate, name)
        ae = np.array([evaluate(primary[s], rate, name) for s in SEEDS])
        low, high = np.percentile(d, [2.5, 97.5])
        if low > 0 and (ae > simple_eff).all():
            verdict = "ahead"
        elif high < 0 and (ae < simple_eff).all():
            verdict = "behind"
        else:
            verdict = "no clear difference"
        verdicts.append(f"{rate},{name},{g},{simple_eff},{ae.mean()},{ae.min()},{ae.max()},"
                        f"{low},{high},{verdict}")

    out.mkdir()
    (out / "all_results.csv").write_text("\n".join(rows) + "\n")
    (out / "verdicts.csv").write_text("\n".join(verdicts) + "\n")

    table = [v.split(",") for v in verdicts[1:]]
    print(f"\nPrimary model (size 3) vs each simple guard, split = {SPLIT}")
    for g in guards:
        mine = [t[-1] for t in table if t[2] == g]
        print(f"  {g:18s} ahead {mine.count('ahead'):2d}  behind {mine.count('behind'):2d}  "
              f"no clear difference {mine.count('no clear difference'):2d}")
    print("\nAgainst the best simple guard per case (favours the simple side)")
    print(f"{'rate':7s} {'signal':15s} {'best guard':18s} {'it':>7s} {'AE':>7s} "
          f"{'95% interval of AE - guard':>28s}  verdict")
    count = {}
    for rate in RATES:
        for name in SIGNALS:
            t = max((t for t in table if float(t[0]) == rate and t[1] == name),
                    key=lambda t: float(t[3]))
            count[t[-1]] = count.get(t[-1], 0) + 1
            print(f"{rate:<7g} {name:15s} {t[2]:18s} {100 * float(t[3]):7.2f} "
                  f"{100 * float(t[4]):7.2f} [{100 * float(t[7]):+10.3f}, "
                  f"{100 * float(t[8]):+10.3f}]  {t[-1]}")
    print(count)

    print("\nBits (size 3), mean efficiency in % over 5 seeds")
    q = [r.split(",") for r in rows if r.startswith("quantised")]
    for rate in RATES:
        print(f"rate {rate:g}  " + "".join(f"{b:>8d}" for b in BITS))
        for name in SIGNALS:
            print(f"  {name:15s}" + "".join(
                f"{100 * np.mean([float(r[6]) for r in q if int(r[2]) == b and float(r[4]) == rate and r[5] == name]):8.2f}"
                for b in BITS))
    print("\nSizes, mean efficiency in % over 5 seeds")
    a = [r.split(",") for r in rows if r.startswith("autoencoder")]
    for rate in RATES:
        print(f"rate {rate:g}  " + "".join(f"{s:>8d}" for s in SIZES))
        for name in SIGNALS:
            print(f"  {name:15s}" + "".join(
                f"{100 * np.mean([float(r[6]) for r in a if int(r[1]) == s and float(r[4]) == rate and r[5] == name]):8.2f}"
                for s in SIZES))


if __name__ == "__main__":
    main()
