"""Article figures, drawn from the saved test results (nothing is recomputed)."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import ROOT, SIGNALS

OUT = ROOT / "article" / "figures"
SIMPLE, AE = "#eb6834", "#2a78d6"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
NAMES = list(SIGNALS)
LABELS = {"A -> 4l": r"A $\to$ 4$\ell$", "LQ -> b tau": r"LQ $\to$ b$\tau$",
          "h0 -> tau tau": r"h$^0 \to \tau\tau$", "h+ -> tau nu": r"h$^+ \to \tau\nu$"}

plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False})


def read(name):
    with open(ROOT / "results" / "final_test" / name, newline="") as f:
        return list(csv.DictReader(f))


def comparison():
    verdicts = read("verdicts.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    x, width = np.arange(len(NAMES)), 0.36
    for ax, rate in zip(axes, ("0.01", "0.001", "0.0001")):
        # best simple guard for each signal
        best = [max((v for v in verdicts if v["rate"] == rate and v["signal"] == n),
                    key=lambda v: float(v["guard_eff"])) for n in NAMES]
        simple = 100 * np.array([float(b["guard_eff"]) for b in best])
        mean, low, high = (100 * np.array([float(b[k]) for b in best])
                           for k in ("ae_mean", "ae_min", "ae_max"))
        bars = [ax.bar(x - width / 2 - 0.01, simple, width, color=SIMPLE,
                       label="Best simple rule"),
                ax.bar(x + width / 2 + 0.01, mean, width, color=AE,
                       label="Autoencoder (mean; line = range of 5 runs)")]
        ax.errorbar(x + width / 2 + 0.01, mean, yerr=[mean - low, high - mean],
                    fmt="none", ecolor=INK, elinewidth=1, capsize=2)
        digits = 1 if rate != "0.0001" else 2
        top = max(simple.max(), high.max())
        for xs, values, tops in ((x - width / 2 - 0.01, simple, simple),
                                 (x + width / 2 + 0.01, mean, high)):
            for xi, v, t in zip(xs, values, tops):
                ax.text(xi, t + top * 0.015, f"{v:.{digits}f}", ha="center",
                        va="bottom", fontsize=7, color=MUTED)
        ax.set_title(f"False positive rate {rate}", fontsize=9)
        ax.set_xticks(x, [LABELS[n] for n in NAMES], fontsize=8)
        ax.set_ylim(0, top * 1.14)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Signal events caught (%)")
    fig.legend(handles=bars, loc="lower center", ncol=2, frameon=False)
    fig.text(0.5, 0.97, "Each panel has its own vertical scale", ha="center",
             color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(OUT / "fig1_autoencoder_vs_simple.png", dpi=200)


def bits():
    rows = [r for r in read("all_results.csv") if r["guard"] == "quantised"
            and r["rate"] == "0.01"]
    widths = [32, 16, 12, 10, 8, 6, 4, 2]
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5), sharex=True, sharey=True)
    x = np.arange(len(widths))
    for ax, name in zip(axes.flat, NAMES):
        values = np.array([[100 * float(r["efficiency"]) for r in rows
                            if r["signal"] == name and int(r["bits"]) == b]
                           for b in widths])
        assert values.shape == (8, 5), values.shape
        mean = values.mean(axis=1)
        ax.fill_between(x, values.min(axis=1), values.max(axis=1), color=AE,
                        alpha=0.18, linewidth=0)
        ax.plot(x, mean, color=AE, linewidth=2, marker="o", markersize=5)
        for i in (0, 4, 5, 6, 7):  # 32, 8, 6, 4, 2 bits
            offset, align = ((6, 2), "left") if i == 5 else ((0, 7), "center")
            ax.annotate(f"{mean[i]:.1f}", (i, mean[i]), xytext=offset,
                        textcoords="offset points", ha=align, fontsize=7, color=MUTED)
        ax.set_title(LABELS[name], fontsize=10)
        ax.set_xticks(x, widths)
        ax.set_ylim(0, 56)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    fig.supxlabel("Bits per number (fewer to the right)", fontsize=9, color=MUTED)
    fig.supylabel("Signal events caught (%)", fontsize=9, color=MUTED)
    fig.suptitle("False positive rate 0.01. Line: mean of 5 runs; band: lowest to highest",
                 fontsize=9, color=MUTED)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_bits.png", dpi=200)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    comparison()
    bits()
    print("saved to", OUT)
