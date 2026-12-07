# Bootstrap results

Seed-averaged paired bootstrap of test PR-AUC differences (1,000 resamples of the test set; the same resamples
for every comparison), produced by `analysis/bootstrap_seedavg.py`.

| File | Contents |
|---|---|
| `severe_seedavg_1000.csv` | severe target: every method vs. no augmentation (all configurations of the paper's Table II), SMOTE-NC after undersampling vs. undersampling, constrained vs. naive CTGAN, TVAE vs. CTGAN, severe-only coordinates vs. constrained CTGAN |
| `fatal_seedavg_1000.csv` | fatal target: every method vs. no augmentation |
| `severe_robustness_seedavg_1000.csv` | moderate class weights and native categorical handling in XGBoost |
| `brier_severe.csv` | Brier score and mean predicted probability for every model, method and seed (full training set) |

Columns: `model`, `A`, `B` (difference is A − B), `n_seeds`, `delta` (mean over seeds on the full test set),
`ci_low`, `ci_high` (95% percentile interval), `significant` (interval excludes zero). Intervals are not
adjusted for multiple comparisons.
