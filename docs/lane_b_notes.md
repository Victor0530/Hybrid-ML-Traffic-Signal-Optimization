# Lane B – Supervised Learning Notes

> **Historical record.** These notes describe validation work on the
> superseded deterministic-demand dataset. Current SL results are in
> `docs/m3_sl_final.md`.

## 1. Overview

Lane B is responsible for developing and evaluating two supervised learning models for traffic vehicle-count prediction:

- Decision Tree Regressor
- Random Forest Regressor

The target is to predict vehicle count 300 seconds ahead for four traffic directions: North, South, East and West.

The evaluation uses the F4 feature set.

## 2. Environment

| Component | Version / Status |
|---|---|
| Python | 3.11.9 |
| Virtual Environment | `.venv` |
| SUMO | 1.28.0 |
| TraCI | 1.28.0 |
| Operating System | Windows |
| Git Branch | `lane-b` |
| Contract Tag | `contract-v2` |

Dependencies were installed successfully, and `pip check` reported no broken requirements.

## 3. Reproduction

The project reproduction process was completed successfully.

Command:

```powershell
python -m experiments.reproduce
```

Results:
- 61 tests passed during the reproduction process.
- Data generation completed successfully.
- Raw data, fixed-time baseline, processed data and EDA outputs were generated.

## 4. Model Configuration

### Decision Tree

Baseline parameters:
- `max_depth = 12`
- `min_samples_leaf = 5`

Tuning grid:
- `max_depth = [6, 12, 18, null]`
- `min_samples_leaf = [1, 5, 20]`

Selected parameters remained:
- `max_depth = 12`
- `min_samples_leaf = 5`

### Random Forest

Baseline parameters:
- `n_estimators = 300`
- `max_depth = 16`
- `min_samples_leaf = 2`

Tuning grid:
- `n_estimators = [200, 300]`
- `max_depth = [12, 16, null]`
- `min_samples_leaf = [1, 2, 4]`

Selected parameters:
- `n_estimators = 300`
- `max_depth = 16`
- `min_samples_leaf = 1`

## 5. Overall Validation Results

Validation dataset: 9,600 rows.

| Model | MAE | RMSE | R² | MAPE |
|---|---:|---:|---:|---:|
| Decision Tree | 2.7802 | 6.4054 | 0.7795 | 26.08% |
| Random Forest | 2.6523 | 6.2876 | 0.7876 | 24.85% |

Random Forest achieved slightly better results across all four validation metrics.

Hyperparameter tuning results:

| Model | Tuned MAE | Tuned RMSE | Tuned R² | Tuning Runtime |
|---|---:|---:|---:|---:|
| Decision Tree | 2.7802 | 6.4054 | 0.7795 | 4.914s |
| Random Forest | 2.6523 | 6.2876 | 0.7876 | 122.1s |

Random Forest showed only a small improvement after tuning, while requiring substantially more tuning time.

## 6. Per-Direction Evaluation

Each direction contains 2,400 validation rows.

| Direction | Decision Tree MAE | Random Forest MAE |
|---|---:|---:|
| East | 2.3032 | 2.2270 |
| North | 4.1432 | 3.8776 |
| South | 2.3074 | 2.2168 |
| West | 2.3670 | 2.2880 |

Random Forest achieved lower MAE across all four directions.

North had the highest MAE for both models, while West had the lowest R² values.

## 7. Per-Scenario Evaluation

Each scenario contains 1,920 validation rows.

| Scenario | Decision Tree MAE | Random Forest MAE |
|---|---:|---:|
| Changing | 9.0228 | 8.9598 |
| High | 0.9555 | 0.8383 |
| Low | 0.5451 | 0.4461 |
| Medium | 0.6395 | 0.5610 |
| Uneven | 2.7382 | 2.4565 |

Random Forest performed better across all five scenarios.

However, both models struggled with the Changing scenario:

- Decision Tree R²: -1.6959
- Random Forest R²: -1.6693

The negative R2 values indicate that both models performed worse than a baseline that predicts the mean vehicle count for this scenario. Random Forest provided only a small improvement.

## 8. Overfitting Observation

The training and validation metrics show a noticeable performance gap.

| Model | Train MAE | Validation MAE |
|---|---:|---:|
| Decision Tree | 0.7960 | 2.7802 |
| Random Forest | 0.4992 | 2.6523 |

Both models show signs of overfitting, with a larger gap for Random Forest.

Further investigation may be needed to understand why the models struggle with changing traffic conditions.

## 9. Evaluation Implementation

The evaluation module was extended in:

`src/supervised/evaluate.py`

Additional evaluation outputs:
- Overall regression metrics
- Per-direction regression metrics
- Per-scenario regression metrics

The results are saved as JSON files under:

`results/sl/metrics/F4/`

Files:
- `decision_tree_validation.json`
- `random_forest_validation.json`

Additional unit tests were added to `tests/test_evaluation_metrics.py` to verify:
- Grouped metric calculations
- Missing grouping-column handling
- Mismatched input-length handling

## 10. Verification

The following checks were completed:

| Check | Result |
|---|---|
| Python compilation | Passed |
| Git diff whitespace check | Passed |
| Targeted evaluation tests | 10 passed |
| Full project test suite | 64 passed |

Full test command:

```powershell
python -m pytest -q
```

Result:

```text
64 passed in 10.15s
```

## 11. Limitations and Notes

1. All reported model comparisons use the validation split.
2. The test split was not used for model selection; the project-wide final test was later run once (see `docs/final_report.md`).
3. Both models perform poorly on the Changing scenario.
4. Random Forest provides modest overall improvements but requires more tuning time.
5. The observed training-validation gap suggests potential overfitting.

Final test evaluation should only be performed after the team completes model selection.
