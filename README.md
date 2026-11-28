# How much does a small autoencoder add to simple rules in a simulated LHC trigger?

A student project report: [article/article.md](article/article.md). It is not
peer reviewed and is not affiliated with or endorsed by CERN.

Author: Tanha Ahmed Bhuiyan, Noakhali Science and Technology University

## Summary
A small autoencoder trained only on background was compared with six simple rules
on a public simulated dataset, at equal false positive rates. Against the best
simple rule chosen for each signal and rate (12 cases), it was ahead in 5, behind
in 5 and unclear in 2. See the article for the method and limitations.

## Contents
| Path | What it is |
|---|---|
| `article/` | report and figures |
| `src/` | code |
| `models/` | the 20 trained models (4 sizes x 5 seeds) |
| `results/` | saved outputs, including `final_test/` |
| `PROTOCOL.md` | test rules, written before test background was scored, with one deviation |
| `protocol_fingerprints.sha256` | hashes of the frozen files |

## Data (not included)
"Unsupervised New Physics detection at 40 MHz" datasets, E. Govorkova et al.,
arXiv:2107.02157, licence CC BY 4.0. Put these five files in a folder named `data/`:

| File | Zenodo record |
|---|---|
| `background_for_training.h5` | https://zenodo.org/records/5046389 |
| `leptoquark_LOWMASS_lepFilter_13TeV.h5` | https://zenodo.org/records/5055454 |
| `Ato4l_lepFilter_13TeV.h5` | https://zenodo.org/records/5046446 |
| `hToTauTau_13TeV_PU20.h5` | https://zenodo.org/records/5061633 |
| `hChToTauNu_13TeV_PU20.h5` | https://zenodo.org/records/5061688 |

## Setup (Windows PowerShell, Python 3.13)
```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python -m pip install numpy h5py matplotlib
```
Exact versions used are listed in `requirements-lock.txt`. The work ran on a
laptop CPU with 8 GB of RAM.

## Running
Redraw the figures from the saved results (no data needed):
```powershell
.\.venv\Scripts\python src\make_figures.py
```
Train one model (doorway size 3, seed 0). This overwrites the saved model:
```powershell
.\.venv\Scripts\python src\train_autoencoder.py 3 0
```
Repeat the evaluation on validation data. Output goes to `results/final_val`,
which must be moved or deleted first:
```powershell
.\.venv\Scripts\python src\final_test.py
```
Setting the environment variable `SPLIT` to `test` evaluates the test split. The
script refuses while `results/final_test` exists, because the protocol allowed one
run; any later run is a reproduction, not a new blind test.

These instructions have not been tried on a fresh copy of this folder.

## Notes on the fingerprints
`PROTOCOL.md` was edited after fingerprinting to record the deviation, so its hash
in `protocol_fingerprints.sha256` no longer matches. The hash of the version used
for the test run is in `results/final_test_script.sha256`. The other listed code
files and models are unchanged.


