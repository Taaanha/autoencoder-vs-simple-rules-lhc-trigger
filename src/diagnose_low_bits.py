"""Does a low-bit model still react to its input? And what are the ranges?"""
import numpy as np
import torch

from common import BACKGROUND, ROOT, background_split, load
from quantise import quantised_scorer, round_to_grid
from train_autoencoder import build_model, to_inputs

raw = load(BACKGROUND)
split = background_split(len(raw))
calibration = to_inputs(raw[split["train"][:100_000]])
val = to_inputs(raw[split["val"][:100_000]])
del raw

largest = calibration.abs().max()
print(f"largest input value: {largest:.3f}; typical non-zero input: "
      f"{calibration[calibration != 0].abs().median():.3f}")
for seed in range(5):
    model = build_model(3)
    model.load_state_dict(torch.load(ROOT / "models" / f"ae_d3_s{seed}.pt", weights_only=True))
    for bits in (8, 6, 4, 2):
        score = quantised_scorer(model, calibration, bits)(val)
        x = round_to_grid(val, largest, bits)
        # If the model output were all zeros, the score would be exactly this:
        no_model = (x ** 2).mean(dim=1).numpy()
        print(f"seed {seed} bits {bits}: inputs rounded to zero "
              f"{(x[val != 0] == 0).float().mean():6.1%}  "
              f"score == 'zero output' score for {np.isclose(score, no_model).mean():6.1%} of events"
              f"  correlation {np.corrcoef(score, no_model)[0, 1]:.3f}")
