# M3 — Supervised Learning Validation Report

**Status:** validation and one-shot test complete; final comparison in `docs/final_report.md`.
**Selected model:** XGBoost, feature set F4, `learning_rate=0.05`, `max_depth=4`, `n_estimators=200`.
**Target:** vehicle count 300 s ahead, one value per direction (north/south/east/west).  
**Protocol:** chronological train/validation/test split; no shuffling; preprocessing fit on training data only. Results below are validation-only unless stated. The test split (`3005–3300 s`) was evaluated once after model selection: MAE **4.2972**, RMSE **6.1386**, R² **0.8203**, MAPE **68.46%**.

## 1. Data and splits

- Dataset: `data/processed/sl_dataset.csv` (Poisson demand, SIM-1).
- Raw observations: 20 runs (`5 scenarios × 4 seeds`), 57,600 rows, all manifest rows `status=ok`.
- Modelling rows: 38,400 (1,920 per run).
- Train: through 1800 s (24,000 rows).
- Validation: 2105–2700 s (9,600 rows).
- Test: 3005–3300 s, reserved (4,800 rows).
- Embargo: 300 s.
- Metrics: MAE, RMSE, R², MAPE. Confidence intervals use run-level bootstrap over the 20 validation runs.
- Missingness: 231 retained rows (0.6%) have `mean_speed = NaN` because the approach was empty, plus 2 `speed_roll_mean_12` values carried from those gaps (233 missing cells in total). The raw collection has 465 empty-approach samples (0.81% of 57,600); the rest fall in warm-up, embargo or target-undefined rows that are dropped. Empty approaches are flagged with `no_vehicles = 1`. Vehicle count and queue length of zero remain valid observations.

## 2. Candidate comparison

Validation, F4, seed 42:

| Model | Configuration | MAE | RMSE | R² | MAPE |
|---|---|---:|---:|---:|---:|
| Ridge | default | 5.0173 | 7.0570 | **0.7957** | 52.16 |
| Decision Tree | default | 5.5890 | 8.1907 | 0.7248 | 56.38 |
| Random Forest | default | 5.0453 | 7.3175 | 0.7803 | 51.10 |
| HistGradientBoosting | lr 0.05, max_iter 300 | 4.8877 | 6.8950 | 0.8050 | 49.55 |
| **XGBoost** | **tuned** | **4.8690** | **6.8956** | **0.8049** | **49.17** |
| Persistence | latest count | 6.1915 | 8.3032 | 0.7172 | 67.65 |

XGBoost and HGB have the best MAE and RMSE and are statistically indistinguishable in the paired bootstrap (§4). Ridge has a similar R² because its errors are more evenly distributed relative to variance, but its absolute errors are worse. Persistence is clearly the weakest model, so the ML models do add value beyond a naive forecast.

## 3. Top-two tuning

HGB and XGBoost were selected for tuning on validation.

| Model | Configuration | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| HGB | default, lr 0.05 | 4.8876 | 6.9019 | 0.8046 |
| **HGB** | **tuned, lr 0.05** | **4.8877** | **6.8950** | **0.8050** |
| XGBoost | default | 4.9328 | 6.9777 | 0.8003 |
| **XGBoost** | **tuned, lr 0.05, depth 4, 200 trees** | **4.8690** | **6.8956** | **0.8049** |

Best HGB parameters: `learning_rate=0.05`, `max_iter=300`; other HGB settings unchanged (`max_leaf_nodes=10`, `early_stopping=false`).  
Best XGBoost parameters: `learning_rate=0.05`, `max_depth=4`, `n_estimators=200`; `min_child_weight=50` and `subsample=0.6` from the lane-C configuration. Tuning improved XGBoost by 0.0638 MAE; HGB was already at its best setting.

### 3.1 Search-strategy comparison (exhaustive grid vs randomised)

Both searches use the same frozen train/validation splits, the same
time-block CV folds and the same seed. Randomised search draws from the
`random_search:` distributions in `configs/sl.yaml`
(`python -m src.supervised.train --search random --n-iter N`).

| Model | Grid MAE | Random MAE | ΔMAE | Δ% | Grid fit (s) | Random fit (s) | Random draws |
|---|---:|---:|---:|---:|---:|---:|---:|
| HistGradientBoosting | **4.8877** | 4.8923 | +0.0046 | +0.09% | 10.4 | 97.9 | 30 |
| XGBoost | **4.8690** | 4.9258 | +0.0568 | +1.17% | 14.0 | 77.8 | 30 |

Randomised search did **not** beat exhaustive grid search here. Both grids are
small (6 HGB combinations and 18 XGBoost combinations over three time-block
folds), so exhaustive search was cheap and covered the space completely;
spending more wall-clock time on 30 random draws was strictly worse. The random
runs also explored different regions (HGB `learning_rate≈0.035`,
`max_iter=430`, `max_leaf_nodes=16`; XGBoost `learning_rate≈0.032`,
`max_depth=6`, `n_estimators=220`) and still scored worse on validation.

The implementation is retained because randomised search is the appropriate
tool when the space grows (more hyperparameters, wider ranges); at the current
scale the exhaustive grid remains the justified choice. The selected model was
not changed after this comparison, because the one-shot test split had already
been consumed once for the selected pipeline.

## 4. Ensemble / blend experiment

A simple average and a validation-weighted blend of tuned HGB and XGBoost were evaluated.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Tuned HGB | 4.8877 | 6.8950 | 0.8050 |
| **Tuned XGBoost** | 4.8690 | 6.8956 | **0.8049** |
| Simple HGB+XGB blend | 4.8644 | **6.8755** | 0.8061 |
| Weighted HGB+XGB blend (0.3/0.7) | **4.8633** | 6.8788 | 0.8059 |

Run-level paired bootstrap, MAE difference vs tuned XGBoost:

- Simple blend: **−0.0046 [−0.0354, +0.0293]**
- Weighted blend: **−0.0058 [−0.0239, +0.0137]**
- Tuned HGB: **+0.0187 [−0.0437, +0.0937]**
- Random Forest: **+0.1763 [+0.0345, +0.3220]**

Both blend confidence intervals include zero. The blend gives a 0.005 MAE reduction (0.1%) with no meaningful RMSE/R² change, so it is not a statistically or practically significant improvement. XGBoost remains the selected single model; the blend is documented as a rejected alternative.

## 5. Feature-set ablation

XGBoost, default configuration (untuned), validation:

| Feature set | MAE | RMSE | R² |
|---|---:|---:|---:|
| F0 — current counts | 5.9669 | 8.1688 | 0.7263 |
| F1 — + lags/rolling | 5.0830 | 7.2736 | 0.7830 |
| F2 — + queue/speed | 4.9296 | 7.0689 | 0.7950 |
| F3 — + signal state | **4.9084** | 7.0396 | 0.7967 |
| F4 — + directional imbalance | 4.9328 | **6.9777** | **0.8003** |

Persistence MAE is 6.1915 for every feature set. F0 is slightly worse than persistence, confirming that instantaneous counts alone are not enough.

`src/analysis/feature_ablation.py` reproduces the table in one command and writes a delta table and bar chart:

| Feature set | XGB MAE | ΔMAE vs previous | ΔMAE vs F0 | Δ% vs F0 |
|---|---:|---:|---:|---:|
| F0 | 5.9669 | — | — | — |
| F1 | 5.0830 | −0.8839 | −0.8839 | −14.81% |
| F2 | 4.9296 | −0.1534 | −1.0373 | −17.38% |
| F3 | **4.9084** | −0.0212 | −1.0585 | −17.74% |
| F4 | 4.9328 | +0.0244 | −1.0341 | −17.33% |

Lagged and rolling counts produce almost all of the gain. Queue/speed and signal features add small improvements. On the untuned model, the directional-imbalance block does **not** improve MAE (+0.0244), although it gives the best RMSE/R² and the tuned F4 model (4.8690) is the best result in the study. F4 is retained because (i) it was the pre-registered feature set, (ii) the F3–F4 MAE difference is within run-level uncertainty, and (iii) the imbalance features are the only representation of relative approach load, which matters for the control task even when the aggregate forecast error is unchanged. This is reported as a weak, not a strong, justification.

Artifacts: `results/sl/ablation/feature_ablation.{csv,md,json,png}` and the per-feature-set records under `results/sl/ablation/metrics/`. The test split is not touched: the driver trains only on the frozen train split and scores the frozen validation split.

## 6. Diagnostics

### 6.1 Per-direction validation metrics

| Direction | XGB MAE | XGB RMSE | XGB R² | HGB MAE | HGB RMSE | HGB R² |
|---|---:|---:|---:|---:|---:|---:|
| east | 5.0638 | 7.6545 | 0.7527 | 5.0459 | 7.6482 | 0.7531 |
| north | 5.7574 | 7.9928 | 0.8584 | 5.7120 | 7.8677 | 0.8628 |
| south | 3.6045 | 5.0303 | 0.6848 | 3.5866 | 5.0130 | 0.6870 |
| west | 5.0505 | 6.5129 | 0.4594 | 5.2063 | 6.6810 | 0.4311 |

North is the hardest direction by MAE. West has the lowest R² because its counts are smaller and more variable. XGBoost is better on west and medium/high demand; HGB is marginally better on north, south and `changing`.

### 6.2 Per-scenario validation metrics

| Scenario | XGB MAE | XGB RMSE | XGB R² | HGB MAE | HGB RMSE | HGB R² |
|---|---:|---:|---:|---:|---:|---:|
| low | 2.1177 | 2.6404 | 0.1638 | 2.1117 | 2.6382 | 0.1652 |
| medium | 3.3415 | 4.3412 | 0.1659 | 3.4058 | 4.4200 | 0.1354 |
| high | 5.7841 | 7.5691 | 0.6939 | 6.0103 | 7.7942 | 0.6754 |
| uneven | 3.6470 | 4.8737 | 0.9624 | 3.5505 | 4.7023 | 0.9650 |
| changing | 9.4548 | 11.4405 | **−0.0613** | 9.3602 | 11.3289 | **−0.0407** |

`changing` is the clear failure mode for both models: MAE about 9.4 and R² near zero. Low/medium R² are also low because Poisson demand makes between-run variance large relative to the residual variance; MAE/RMSE remain the meaningful comparison metrics there.

### 6.3 Permutation importance

Negative-MAE increase, validation:

| Rank | XGB feature | Importance | HGB feature | Importance |
|---:|---|---:|---|---:|
| 1 | `count_lag_12` | 4.1482 ± 0.1404 | `count_lag_12` | 3.9309 ± 0.1322 |
| 2 | `count_roll_mean_36` | 1.1858 ± 0.0864 | `count_roll_mean_60` | 1.3964 ± 0.0710 |
| 3 | `count_roll_mean_60` | 1.1281 ± 0.0556 | `count_roll_mean_36` | 0.9523 ± 0.0722 |
| 4 | `count_range` | 0.6822 ± 0.0183 | `count_share` | 0.5393 ± 0.0197 |
| 5 | `count_total` | 0.5098 ± 0.0709 | `count_total` | 0.4364 ± 0.0766 |

The 60 s lag (12 steps) dominates both models. Rolling means are next, and the cross-direction imbalance features (`count_range`, `count_share`, `count_total`) contribute more than queue length, mean speed or the signal one-hots. Partial-dependence and ICE plots are under `results/sl/diagnostics/F4/plots/` (`partial_dependence_xgboost.png` and `partial_dependence_hist_gradient_boosting.png`).

### 6.4 Cross-distribution robustness

Validation MAE for XGBoost after training on a scenario subset:

| Training subset | low | medium | high | uneven | changing |
|---|---:|---:|---:|---:|---:|
| all | 2.114 | 3.405 | 6.169 | 3.579 | 9.397 |
| low+medium | 2.028 | 3.541 | 10.851 | 16.582 | 14.511 |
| high+uneven+changing | 3.197 | 4.722 | 6.183 | 3.519 | 9.415 |
| without low | 3.114 | 3.428 | 6.110 | 3.581 | 9.373 |
| without medium | 2.109 | 4.657 | 6.179 | 3.566 | 9.296 |
| without high | 2.135 | 3.360 | 5.437 | 3.391 | 12.042 |
| without uneven | 2.142 | 3.536 | 6.503 | 5.780 | 8.913 |
| without changing | 2.018 | 3.435 | 6.173 | 3.464 | 9.408 |

HGB shows the same pattern within 0.2 MAE. Key findings:

- Training only on low/medium degrades high (+75.9%), uneven (+363%) and changing (+54%) relative to all-scenario training. This is the strongest evidence that the model does not generalise across demand distributions.
- Removing `uneven` from training causes a large uneven degradation (3.579 → 5.780, +61.5%).
- Removing `low`, `medium` or `high` degrades the held-out scenario by roughly 36–51%, but the effect is much smaller than the low+medium subset failure.
- Removing `high` does not hurt high-demand accuracy (5.437 vs 6.169); the other scenarios still contain high counts, so this is not evidence that high demand is easy.
- `changing` stays at about 9.4 whether or not `changing` is in the training set; the step change is not predictable from pre-change history at a 300 s horizon.

### 6.5 Worst errors

The 25 largest XGBoost errors all occur in `changing_seed42`, in the north and east approaches, at simulation times 2105–2350 s. The scenario steps demand up at 1800 s; the 300 s-ahead target crosses that step, and the model underpredicts by 25–29 vehicles (queue up to 32 vehicles at the worst points). HGB shows the same failure with a similar magnitude. This is the expected structural limitation of a 5-minute-ahead forecaster: it cannot see a future demand change that is not yet visible in the input window.

## 7. Selection

Selected pipeline:

- Model: `xgboost`
- Feature set: `F4`
- `learning_rate=0.05`
- `max_depth=4`
- `n_estimators=200`
- `min_child_weight=50`
- `subsample=0.6`
- Predictor: `models/sl/F4/xgboost/predictor.joblib`

Rationale: best single-model validation MAE (4.8690), with HGB statistically indistinguishable (+0.0187, CI includes zero) and the blend not significant. XGBoost is also better than HGB on medium and high demand, which are the conditions where forecast quality matters most for control. The blend’s 0.1% MAE gain does not justify doubling inference cost and complexity.

## 8. Limitations

- `changing` performance is poor and is reported honestly; the model is not reliable during sudden demand changes.
- The test split was evaluated once after model selection; final metrics are in the header and `docs/final_report.md`. No further SL selection may use it.
- HGB vs XGBoost differences are small and within run-level uncertainty; the selection is a point-estimate preference, not a proven superiority.
- The F4 feature-set advantage is weak on untuned models; F3 is marginally better there. F4 is retained for pre-registration and interpretability reasons, and its tuned score is the best overall.
- Cross-distribution results show that low/medium-only training does not transfer well to high/uneven/changing.
- Low/medium R² is unstable because Poisson demand creates large between-run variance; MAE/RMSE are the primary selection metrics.
- MAPE is inflated in low-count conditions; MAE/RMSE are the primary selection metrics.
- Only four seeds per scenario are available, so bootstrap intervals reflect run-level variability but not a full population of demand realisations.

## 9. Reproduce

```powershell
# Candidate comparison
.venv\Scripts\python.exe -m src.supervised.train --models ridge decision_tree random_forest hist_gradient_boosting xgboost persistence --feature-set F4 --seed 42

# Top-two tuning
.venv\Scripts\python.exe -m src.supervised.train --models hist_gradient_boosting xgboost --feature-set F4 --seed 42 --tune --output-dir results/sl/tuning --no-save

# Search-strategy comparison (optional; does not change the selected model)
.venv\Scripts\python.exe -m src.supervised.train --models hist_gradient_boosting --feature-set F4 --seed 42 --tune --search random --n-iter 30 --output-dir results/sl/tuning_random --no-save
.venv\Scripts\python.exe -m src.supervised.train --models xgboost --feature-set F4 --seed 42 --tune --search random --n-iter 30 --output-dir results/sl/tuning_random --no-save
.venv\Scripts\python.exe -m src.analysis.search_comparison

# Automated F0-F4 feature ablation
.venv\Scripts\python.exe -m src.analysis.feature_ablation

# Blends
.venv\Scripts\python.exe -m src.supervised.blend --models hist_gradient_boosting xgboost --feature-set F4 --name blend_hgb_xgb
.venv\Scripts\python.exe -m src.supervised.blend --models hist_gradient_boosting xgboost --feature-set F4 --name blend_hgb_xgb_weighted --optimize-weights --weight-steps 11

# Run-level bootstrap
.venv\Scripts\python.exe -m src.analysis.sl_bootstrap --feature-set F4 --models hist_gradient_boosting xgboost blend_hgb_xgb blend_hgb_xgb_weighted --n-boot 2000

# Diagnostics
.venv\Scripts\python.exe -m src.analysis.sl_diagnostics --feature-set F4 --models hist_gradient_boosting xgboost --n-repeats 5 --max-features 5 --max-importance-rows 2000 --max-ice-rows 500
```

Artifacts are under `results/sl/metrics`, `results/sl/tuning`, `results/sl/tuning_random`, `results/sl/ablation`, `results/sl/bootstrap`, and `results/sl/diagnostics`. Results and predictors are gitignored.

## 10. Next

M3 is frozen. The selected XGBoost/F4 predictor is used unchanged in M5, and the SL test split was evaluated once after model selection. Final project results are in `docs/final_report.md`.
