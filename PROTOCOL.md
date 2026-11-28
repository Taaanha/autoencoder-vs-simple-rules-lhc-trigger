# Test protocol (frozen 2026-11-28, before any score was computed on test background)

## Data
- Background: the `test` part of `background_split(4_000_000)` in `src/common.py`
  (1,000,000 events, seed 2026).
- Signals: all events of the four signal files.
- Limitation: only the background is unseen. All signal events were already used
  on validation, and guards were added after seeing those results.

- Early on, before the split existed, `src/inspect_data.py` printed basic ranges
  and object counts for the first 100,000 rows of each file, which include some
  rows later assigned to test. No guard scores were involved.

## Guards (no additions or changes)
Simple (6):
1. Sum of lepton and jet pT
2. MET
3. Sum + MET
4. Mean of the squared 57 autoencoder inputs
5. Same, pT inputs only
6. Number of jets

Autoencoders: saved models in `models/`, doorway sizes 1, 3, 8, 16, seeds 0-4.
No retraining. **Primary model: size 3, 32-bit.**
Quantization: size 3 only, 32, 16, 12, 10, 8, 6, 4, 2 bits, exactly as in
`src/quantise.py` (ranges from the first 100,000 training events).

## Measurement
- False positive rates: 0.01, 0.001, 0.0001.
- Thresholds are set on test background so every guard has the same rate.
- Ties (all guards): keep scores above the cut plus the fraction of tied events
  needed to hit the rate exactly (`cut_with_ties` in `src/jet_count_baseline.py`).
  This differs from the validation quantization run, which used a strict cut.

## Uncertainty
- Training luck: mean, minimum and maximum over the five seeds.
- Limited events: 200 bootstrap resamples of background and signal events
  (random seed 7). The threshold is recomputed each time. The same resample is
  used for all guards, giving a 95% percentile interval for each difference
  (mean autoencoder efficiency minus simple-guard efficiency).

## Verdict rule (primary model against each simple guard)
- "ahead": the 95% interval is above zero AND all five seeds beat the guard.
- "behind": the interval is below zero AND all five seeds lose to the guard.
- otherwise: "no clear difference".

## Reporting
- Report every guard, signal and rate, whatever the outcome.
- Primary result: size 3 against each guard separately.
- Secondary: against the best simple guard per case, labelled as favouring the
  simple side, because the best guard is chosen using the signal.
- Many comparisons are made and no multiple-comparison correction is applied.
- Run once. Any bug fix after the first run is written below with its reason and
  the results before and after.

## Deviations
1. 2026-11-28, **before the test run**. The validation rehearsal stopped on its
   self-check: when the target number of background events fell exactly on a
   boundary, rounding made the plain and bootstrap calculations place the cut on
   different sides of the gap between two neighbouring background scores. Both
   gave the correct background rate but slightly different signal efficiencies.
   The original function was also very slow on continuous scores.
   `src/final_test.py` now uses its own `cut_with_ties` with the same rule,
   counting whole events. The frozen file is unchanged. No test results existed.
