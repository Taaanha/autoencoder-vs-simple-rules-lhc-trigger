"""Post-training quantization of the trained autoencoders (VALIDATION data).

Every weight, bias, input and layer output is rounded to a signed grid of `bits`
bits: levels -(2^(bits-1) - 1) ... +(2^(bits-1) - 1), times one step size per
tensor. Step sizes come from the largest absolute value in the weights, or, for
inputs and layer outputs, in a fixed sample of TRAINING events. Values beyond
that range are clipped. The final mean squared error is computed in full
precision. This imitates low precision in software; it is not an FPGA design.
"""
import copy
import sys

import numpy as np
import torch
from torch import nn

from common import BACKGROUND, ROOT, SIGNALS, background_split, load
from scores import efficiency, threshold_at_fpr
from train_autoencoder import build_model, to_inputs

DOORWAY = int(sys.argv[1]) if len(sys.argv) > 1 else 3
SEEDS = range(5)
BITS = [None, 16, 12, 10, 8, 6, 4, 2]  # None = original 32-bit floating point
RATES = (1e-2, 1e-3, 1e-4)
CALIBRATION_EVENTS = 100_000


def round_to_grid(x, largest, bits):
    levels = 2 ** (bits - 1) - 1
    step = largest / levels
    return torch.clamp(torch.round(x / step), -levels, levels) * step


@torch.no_grad()
def quantised_scorer(model, calibration, bits):
    """Return a function: inputs -> anomaly scores, at the requested precision."""
    model = copy.deepcopy(model)
    if bits is not None:
        for p in model.parameters():
            p.copy_(round_to_grid(p, p.abs().max(), bits))

    # Largest value seen at the input and after each stage, on training events.
    layers = list(model)
    stages, i = [], 0
    while i < len(layers):  # a stage is Linear, plus its ReLU if it has one
        n = 2 if i + 1 < len(layers) and isinstance(layers[i + 1], nn.ReLU) else 1
        stages.append(nn.Sequential(*layers[i:i + n]))
        i += n

    ranges = [calibration.abs().max()]
    x = calibration if bits is None else round_to_grid(calibration, ranges[0], bits)
    for stage in stages:
        x = stage(x)
        ranges.append(x.abs().max())
        if bits is not None:
            x = round_to_grid(x, ranges[-1], bits)

    @torch.no_grad()
    def score(inputs):
        out = []
        for part in inputs.split(100_000):
            if bits is not None:
                part = round_to_grid(part, ranges[0], bits)
            y = part
            for stage, largest in zip(stages, ranges[1:]):
                y = stage(y)
                if bits is not None:
                    y = round_to_grid(y, largest, bits)
            out.append(((part - y) ** 2).mean(dim=1).numpy())
        return np.concatenate(out)

    return score


def main():
    raw = load(BACKGROUND)
    split = background_split(len(raw))
    calibration = to_inputs(raw[split["train"][:CALIBRATION_EVENTS]])
    val = to_inputs(raw[split["val"]])
    del raw
    signals = {name: to_inputs(load(f)) for name, f in SIGNALS.items()}

    rows = ["bits,seed,target_fpr,actual_fpr,signal,efficiency"]
    for seed in SEEDS:
        model = build_model(DOORWAY)
        model.load_state_dict(torch.load(ROOT / "models" / f"ae_d{DOORWAY}_s{seed}.pt",
                                         weights_only=True))
        for bits in BITS:
            score = quantised_scorer(model, calibration, bits)
            background = score(val)
            signal_scores = {name: score(x) for name, x in signals.items()}
            for rate in RATES:
                limit = threshold_at_fpr(background, rate)
                actual = efficiency(background, limit)  # differs if scores tie
                for name, s in signal_scores.items():
                    rows.append(f"{bits or 32},{seed},{rate},{actual},{name},"
                                f"{efficiency(s, limit)}")
        print(f"seed {seed} done", flush=True)
    out = ROOT / "results" / f"quant_d{DOORWAY}.csv"
    out.write_text("\n".join(rows) + "\n")

    table = {}
    for row in rows[1:]:
        bits, _, rate, actual, name, eff = row.split(",")
        table.setdefault((float(rate), name, int(bits)), []).append(
            (100 * float(eff), float(actual)))
    widths = [b or 32 for b in BITS]
    for rate in RATES:
        print(f"\nFPR {rate:g}: signal caught in %, mean (std) over {len(SEEDS)} seeds")
        print(f"{'bits':15s}" + "".join(f"{b:>14d}" for b in widths))
        for name in SIGNALS:
            cells = ""
            for b in widths:
                e = np.array(table[(rate, name, b)])[:, 0]
                cells += f"{e.mean():8.2f} ({e.std(ddof=1):.2f})"
            print(f"{name:15s}" + cells)
        actual = [np.mean([a for _, a in table[(rate, "A -> 4l", b)]]) for b in widths]
        print(f"{'actual FPR':15s}" + "".join(f"{a:14.6f}" for a in actual))


if __name__ == "__main__":
    main()
