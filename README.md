# Resampling and Generative Augmentation for Severe-Crash Detection

Code for a controlled comparison of class-imbalance treatments for predicting severe traffic crashes
(fatal or incapacitating injury) from police crash records of the City of Chicago, 2018–2026.

The study asks two questions:

1. Does any rebalancing method improve the ranking of severe crashes under a temporal split and a
   metric suited to rare events (precision-recall AUC)?
2. If synthetic crash records are made more realistic, does their usefulness for detection increase?

## Methods compared

| Group | Methods |
|---|---|
| Baselines | no augmentation; class weighting; random undersampling of the majority class |
| Interpolation | SMOTE-NC (with and without undersampling); ADASYN |
| Generative | CTGAN; CTGAN with consistency constraints (valid categorical codes, beat-consistent coordinates, coordinates drawn from all or only from severe crashes in the beat); TVAE |
| Settings | synthetic share after augmentation r ∈ {0.03, 0.1, 0.25}; positive-only train-synthetic, test-real (TSTR) |

Classifiers: XGBoost, LightGBM and logistic regression with fixed hyperparameters; three random seeds;
three training-set sizes (100%, 10% and 2% of the training period). Synthetic-data quality is measured
with total variation distance, Kolmogorov–Smirnov statistics, mutual-information differences,
a classifier two-sample test, and plausibility checks (invalid categorical codes, coordinates far from
the reported police beat).

## Data

Traffic Crashes – Crashes, City of Chicago Data Portal, dataset
[`85ca-t3if`](https://data.cityofchicago.org/Transportation/Traffic-Crashes-Crashes/85ca-t3if).
The notebooks download the full export on the first run and cache it as Parquet in the working directory.
Fields that are recorded only after the crash is investigated (damage, contributing causes) and all
outcome fields are excluded from the features.

## Repository layout

```
notebooks/
  01_baselines_resampling.ipynb       baselines, class weighting, undersampling, SMOTE-NC
  02_ctgan.ipynb                      CTGAN trained on positives
  03_ctgan_diagnostics.ipynb          diagnostics of CTGAN output (invalid codes, geography, C2ST)
  04_ctgan_constrained_adasyn.ipynb   constrained CTGAN, ADASYN, synthetic-data quality for all generators
  05_tvae.ipynb                       TVAE trained on positives
  06_results_viewer.ipynb             tables and figures from saved results
  07_random_split_check.ipynb         robustness check with a stratified random instead of a temporal split
  08_robustness_checks.ipynb          moderate class weights and native categorical handling in XGBoost
analysis/
  bootstrap_seedavg.py                seed-averaged paired bootstrap of PR-AUC differences
scripts/
  check_env.py                        environment check
```

Notebook comments and progress messages are in Russian; code, file names and result tables are in English.

## Setup

```bash
conda create -n crash-aug python=3.11 -y
conda activate crash-aug
# PyTorch with CUDA: use the command from https://pytorch.org/get-started/locally/
pip install -r requirements.txt
python scripts/check_env.py
```

The notebooks also run in Google Colab (a T4 GPU is enough); there they store data and results on
Google Drive. Locally they use `./work` or the directory given in the `WORKDIR` environment variable.

## Reproducing the experiments

Run the notebooks in order with **Run All**; each one resumes from saved results, so an interrupted run
can be restarted.

1. `01_baselines_resampling.ipynb` with `TARGET_MODE = "severe"`, then with `TARGET_MODE = "fatal"`
2. `02_ctgan.ipynb`
3. `05_tvae.ipynb`
4. `04_ctgan_constrained_adasyn.ipynb` (also computes synthetic-data quality for CTGAN and TVAE)
5. `03_ctgan_diagnostics.ipynb`, `06_results_viewer.ipynb`, `07_random_split_check.ipynb` and `08_robustness_checks.ipynb`
6. Statistical comparison:

```bash
python analysis/bootstrap_seedavg.py --workdir work --target severe --n-boot 1000 --jobs 4
python analysis/bootstrap_seedavg.py --workdir work --target fatal  --n-boot 1000 --jobs 4
```

Results are written to `work/results/<experiment>/` (`results.csv`, `fidelity.csv`, test-set predictions
for the full training set).

## Author

Beknur Amanzhan, School of Software Engineering, Astana IT University, Astana, Kazakhstan
(ORCID [0009-0007-6444-5243](https://orcid.org/0009-0007-6444-5243)).

## License

MIT License (see `LICENSE`). The crash data are published by the City of Chicago under the terms of its
data portal.
