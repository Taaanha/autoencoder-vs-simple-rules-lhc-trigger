"""Simple (non-AI) guards on VALIDATION data: MET alone, sum pT, and sum + MET."""
from common import BACKGROUND, SIGNALS, background_split, event_features, load
from scores import efficiency, threshold_at_fpr


def guard_scores(events):
    f = event_features(events)
    total = f["Sum of lepton and jet pT [GeV]"]
    met = f["MET [GeV]"]
    return {"sum": total, "MET": met, "sum+MET": total + met}


raw = load(BACKGROUND)
background = guard_scores(raw[background_split(len(raw))["val"]])
del raw
signals = {name: guard_scores(load(f)) for name, f in SIGNALS.items()}

print("validation data, efficiencies in %")
print(f"{'FPR':7s} {'signal':15s} " + " ".join(f"{g:>8s}" for g in background))
for fpr in (1e-2, 1e-3, 1e-4):
    limit = {g: threshold_at_fpr(v, fpr) for g, v in background.items()}
    for name, s in signals.items():
        print(f"{fpr:<7g} {name:15s} "
              + " ".join(f"{100 * efficiency(s[g], limit[g]):8.2f}" for g in background))
    print("        thresholds (GeV): " + ", ".join(f"{g} {t:.0f}" for g, t in limit.items()))
