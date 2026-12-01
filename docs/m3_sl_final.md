# M3 — Supervised Learning Validation Report

**Status:** validation and one-shot test complete; final comparison in `docs/final_report.md`.
**Selected model:** HistGradientBoosting, feature set F4, `learning_rate=0.12`, `max_iter=300`.
**Target:** vehicle count 300 s ahead, one value per direction (north/south/east/west).  
**Protocol:** chronological train/validation/test split; no shuffling; preprocessing fit on training data only. Results below are validation-only unless stated. The test split (`3005–3300 s`) was evaluated once after model selection: MAE **1.6917**, RMSE **3.4851**, R² **0.9328**, MAPE **19.00%**.

## 1. Data and splits

- Dataset: `data/processed/sl_dataset.csv`.
- Train: through 1800 s.
- Validation: 2105–2700 s.
- Test: 3005–3300 s, reserved.
- Embargo: 300 s.
- Validation runs: 20 (`5 scenarios × 4 seeds`), 1,920 rows per scenario.
- Metrics: MAE, RMSE, R², MAPE. Confidence intervals use run-level bootstrap over the 20 validation runs.

## 2. Candidate comparison

Validation, F4, seed 42, default configuration:

| Model | MAE | RMSE | R² | MAPE |
|---|---:|---:|---:|---:|
| Ridge | 2.7974 | 4.8260 | **0.8749** | — |
| Decision Tree | 2.7802 | 6.4054 | 0.7795 | — |
| Random Forest | 2.6536 | 6.2929 | 0.7872 | — |
| **HistGradientBoosting** | **2.6297** | **5.9836** | 0.8076 | — |
| XGBoost | 2.6699 | 6.0937 | 0.8005 | — |
| Persistence | 4.9831 | 6.7020 | 0.7587 | — |

HGB has the best MAE and RMSE. Ridge has a higher R² because its errors are more evenly distributed relative to variance, but its absolute errors are worse. Persistence is a weak baseline, especially on MAE.

## 3. Top-two tuning

HGB and Random Forest were selected for tuning on validation.

| Model | Configuration | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| HGB | default, lr 0.08 | 2.6297 | 5.9836 | 0.8076 |
| **HGB** | **tuned, lr 0.12** | **2.5798** | **5.7665** | **0.8213** |
| RF | default | 2.6536 | 6.2929 | 0.7872 |
| RF | tuned | 2.6523 | 6.2876 | 0.7876 |

Best HGB parameters: `learning_rate=0.12`, `max_iter=300`; other HGB settings unchanged (`max_leaf_nodes=10`, `early_stopping=false`).  
Best RF parameters: `max_depth=16`, `min_samples_leaf=1`, `n_estimators=300`. RF tuning produced only a negligible improvement.

### 3.1 Search-strategy comparison (exhaustive grid vs randomised)

Both searches use the same frozen train/validation splits, the same
time-block CV folds and the same seed. Randomised search draws from the
`random_search:` distributions in `configs/sl.yaml`
(`python -m src.supervised.train --search random --n-iter N`).

| Model | Grid MAE | Random MAE | ΔMAE | Δ% | Grid fit (s) | Random fit (s) | Random draws |
|---|---:|---:|---:|---:|---:|---:|---:|
| HistGradientBoosting | **2.5798** | 2.6807 | +0.1009 | +3.91% | 10.6 | 80.1 | 30 |
| Random Forest | **2.6523** | 2.6604 | +0.0081 | +0.31% | 210.8 | 293.1 | 20 |

Randomised search did **not** beat exhaustive grid search here. Both grids are
small (6 HGB combinations, 18 RF combinations over three time-block folds), so
exhaustive search was cheap and covered the space completely; spending more
wall-clock time on 20–30 random draws was strictly worse. The random runs also
explored different regions (HGB `learning_rate≈0.081`, `max_iter=369`,
`max_leaf_nodes=23`; RF `max_depth=14`, `n_estimators=366`) and still scored
worse on validation.

The implementation is retained because randomised search is the appropriate
tool when the space grows (more hyperparameters, wider ranges); at the current
scale the exhaustive grid remains the justified choice. The frozen selected
model was **not** changed after this comparison, because the one-shot test
split had already been consumed once for the selected HGB pipeline.

## 4. Ensemble / blend experiment

A simple average and a validation-weighted blend of tuned HGB and Random Forest were evaluated.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Tuned HGB | 2.5798 | **5.7665** | **0.8213** |
| Simple HGB+RF blend | 2.5564 | 6.0049 | 0.8063 |
| Weighted HGB+RF blend (0.6/0.4) | **2.5512** | 5.9530 | 0.8096 |

Run-level paired bootstrap, MAE difference vs tuned HGB:

- Simple blend: **−0.0235 [−0.0736, +0.0365]**
- Weighted blend: **−0.0286 [−0.0631, +0.0132]**
- Random Forest: **+0.0738 [−0.0878, +0.2796]**

Both blend confidence intervals include zero. The blend gives a small MAE reduction but a worse RMSE and R². HGB remains the selected model; the blend is documented as a non-significant alternative.

## 5. Feature-set ablation

HGB with tuned `learning_rate=0.12`, validation:

| Feature set | MAE | RMSE | R² |
|---|---:|---:|---:|
| F0 — current counts | 5.2163 | 7.9522 | 0.6602 |
| F1 — + lags/rolling | 2.6641 | 6.0914 | 0.8006 |
| F2 — + queue/speed | 2.6645 | 6.0779 | 0.8015 |
| F3 — + signal state | 2.6610 | 6.0860 | 0.8010 |
| **F4 — + directional imbalance** | **2.5798** | **5.7665** | **0.8213** |

F0 is worse than persistence (MAE 4.9831). F1 gives the large improvement; F2 and F3 add essentially nothing; F4 is best on all three metrics. The result supports F4, with lags/rolling counts as the essential feature group.

### 5.1 Automated ablation driver

The table above is reproduced in one command by
`src/analysis/feature_ablation.py`, which loops F0–F4 through the same
training harness and writes the metrics, a delta table and a bar chart:

| Feature set | HGB MAE | ΔMAE vs previous | ΔMAE vs F0 | Δ% vs F0 | Persistence MAE |
|---|---:|---:|---:|---:|---:|
| F0 | 5.2163 | — | — | — | 4.9831 |
| F1 | 2.6641 | −2.5522 | −2.5522 | −48.93% | 4.9831 |
| F2 | 2.6645 | +0.0004 | −2.5518 | −48.92% | 4.9831 |
| F3 | 2.6610 | −0.0035 | −2.5553 | −48.99% | 4.9831 |
| F4 | **2.5798** | −0.0812 | −2.6365 | −50.54% | 4.9831 |

Artifacts: `results/sl/ablation/feature_ablation.{csv,md,json,png}` and the
per-feature-set records under `results/sl/ablation/metrics/`. The test split is
not touched: the driver trains only on the frozen train split and scores the
frozen validation split.

## 6. Diagnostics

### 6.1 Per-direction validation metrics

Tuned HGB / Random Forest:

| Direction | HGB MAE | HGB RMSE | HGB R² | RF MAE | RF RMSE | RF R² |
|---|---:|---:|---:|---:|---:|---:|
| east | 2.1627 | 5.1762 | 0.4989 | 2.2263 | 5.8045 | 0.3698 |
| north | 3.8745 | 7.2832 | 0.8879 | 3.8879 | 7.5087 | 0.8808 |
| south | 2.0532 | 5.0967 | 0.5915 | 2.2128 | 5.8101 | 0.4691 |
| west | 2.2289 | 5.2150 | 0.4130 | 2.2875 | 5.8799 | 0.2538 |

North is the hardest direction by MAE. East and west have low R² because their counts are smaller and noisier.

### 6.2 Per-scenario validation metrics

Tuned HGB / Random Forest:

| Scenario | HGB MAE | HGB RMSE | HGB R² | RF MAE | RF RMSE | RF R² |
|---|---:|---:|---:|---:|---:|---:|
| low | 0.5816 | 0.7359 | 0.8262 | 0.4469 | 0.6008 | 0.8841 |
| medium | 0.5913 | 0.7601 | 0.9339 | 0.5595 | 0.7254 | 0.9398 |
| high | 0.9783 | 1.2575 | 0.8461 | 0.8378 | 1.0915 | 0.8841 |
| uneven | 2.6669 | 5.0729 | 0.9602 | 2.4701 | 4.8379 | 0.9638 |
| changing | 8.0809 | 11.7400 | **−1.1325** | 8.9538 | 13.1347 | **−1.6693** |

`changing` is the clear failure mode for both models: MAE about 8 and negative R². RF is better on low/high/uneven MAE; HGB is better on medium/changing and on overall RMSE/R².

### 6.3 Permutation importance

Negative-MAE increase, validation:

| Rank | HGB feature | Importance | RF feature | Importance |
|---:|---|---:|---|---:|
| 1 | `count_lag_12` | 6.0636 ± 0.0783 | `count_lag_12` | 4.8571 ± 0.0437 |
| 2 | `count_roll_mean_36` | 1.9075 ± 0.0465 | `count_roll_mean_36` | 3.6715 ± 0.0892 |
| 3 | `count_roll_mean_60` | 0.8558 ± 0.0172 | `count_roll_mean_60` | 0.9233 ± 0.0165 |
| 4 | `count_roll_std_36` | 0.2735 ± 0.0080 | `count_lag_3` | 0.1155 ± 0.0026 |
| 5 | `count_lag_36` | 0.2215 ± 0.0067 | `time_in_phase` | 0.1004 ± 0.0035 |

The 12-step lag dominates both models. RF relies more heavily on the 36-step rolling mean; HGB also uses rolling variability. Partial-dependence and ICE plots are under `results/sl/diagnostics/F4/plots/` (`partial_dependence_hist_gradient_boosting.png` and `partial_dependence_random_forest.png`).

### 6.4 Cross-distribution robustness

Validation MAE after training on a scenario subset:

| Training subset | low | medium | high | uneven | changing |
|---|---:|---:|---:|---:|---:|
| all (HGB / RF) | 0.582 / 0.447 | 0.591 / 0.559 | 0.978 / 0.838 | 2.667 / 2.470 | 8.081 / 8.954 |
| high+uneven+changing (HGB / RF) | 1.307 / 1.252 | 0.740 / 0.851 | 0.934 / 0.819 | 2.667 / 2.488 | 7.922 / 8.999 |
| low+medium (HGB / RF) | 0.493 / 0.437 | 0.590 / 0.568 | 2.948 / 2.277 | 14.015 / 13.424 | 10.860 / 9.572 |
| without uneven (HGB / RF) | — | — | — | 13.508 / 12.736 | — |
| without changing (HGB / RF) | — | — | — | — | 8.637 / 8.973 |

Key findings:

- Training only on low/medium degrades high, uneven and changing substantially.
- Removing `uneven` from training causes a large uneven degradation (MAE about 13).
- `changing` remains difficult even with all-scenario training.
- RF is slightly better in-distribution on MAE, but HGB remains the stronger overall model on RMSE/R².

## 7. Selection

Selected pipeline:

- Model: `hist_gradient_boosting`
- Feature set: `F4`
- `learning_rate=0.12`
- `max_iter=300`
- `max_leaf_nodes=10`
- `early_stopping=false`
- Predictor: `models/sl/F4/hist_gradient_boosting/predictor.joblib`

Rationale: best single-model MAE/RMSE/R² after tuning; the blend’s MAE gain is not statistically robust and comes with worse RMSE/R²; HGB is simpler to freeze and deploy than a two-model blend.

## 8. Limitations

- `changing` performance is poor and should be reported honestly; the model is not reliable during sudden demand changes.
- The test split was evaluated once after model selection; final metrics are in the header and `docs/final_report.md`.
- HGB vs blend differences are small and within run-level uncertainty.
- Cross-distribution results show that low/medium-only training does not transfer well to high/uneven/changing.
- East/west R² is unstable because those directions have low counts and low variance.
- MAPE is inflated in low-count conditions; MAE/RMSE are the primary selection metrics.

## 9. Reproduce

```powershell
# Candidate comparison
.venv\Scripts\python.exe -m src.supervised.train --models ridge decision_tree random_forest hist_gradient_boosting xgboost persistence --feature-set F4 --seed 42

# Top-two tuning
.venv\Scripts\python.exe -m src.supervised.train --models hist_gradient_boosting random_forest --feature-set F4 --seed 42 --tune --output-dir results/sl/tuning --no-save

# Search-strategy comparison (optional; does not change the frozen model)
.venv\Scripts\python.exe -m src.supervised.train --models hist_gradient_boosting --feature-set F4 --seed 42 --tune --search random --n-iter 30 --output-dir results/sl/tuning_random --no-save
.venv\Scripts\python.exe -m src.supervised.train --models random_forest --feature-set F4 --seed 42 --tune --search random --n-iter 20 --output-dir results/sl/tuning_random --no-save
.venv\Scripts\python.exe -m src.analysis.search_comparison

# Automated F0-F4 feature ablation
.venv\Scripts\python.exe -m src.analysis.feature_ablation

# Blends
.venv\Scripts\python.exe -m src.supervised.blend --models hist_gradient_boosting random_forest --feature-set F4 --name blend_hgb_rf
.venv\Scripts\python.exe -m src.supervised.blend --models hist_gradient_boosting random_forest --feature-set F4 --name blend_hgb_rf_weighted --optimize-weights --weight-steps 11

# Run-level bootstrap
.venv\Scripts\python.exe -m src.analysis.sl_bootstrap --feature-set F4 --models hist_gradient_boosting random_forest blend_hgb_rf blend_hgb_rf_weighted --n-boot 2000

# Diagnostics
.venv\Scripts\python.exe -m src.analysis.sl_diagnostics --feature-set F4 --models hist_gradient_boosting random_forest --n-repeats 5 --max-features 5 --max-importance-rows 2000 --max-ice-rows 500
```

Artifacts are under `results/sl/metrics`, `results/sl/tuning`, `results/sl/bootstrap`, and `results/sl/diagnostics`. Results and predictors are gitignored.

## 10. Next

M3 is frozen. The selected predictor was used unchanged in M5, and the SL test split was evaluated once after model selection. Final project results are in `docs/final_report.md`.
