# Reproduce the Project

This guide rebuilds the simulation data, the selected models and the final
held-out comparison from a clean checkout. Commands are shown for Windows
PowerShell from the repository root; the Python entry points are
platform-independent.

The project has three underlying stages:

1. **Data preparation** — route generation, the 20 SUMO runs, the fixed-time
   baseline, the supervised-learning dataset and the EDA.
2. **Model training** — the selected supervised predictor, the selected DQN
   policy and the selected hybrid policy. Selected training artifacts are
   tracked in Git for inspection.
3. **Final evaluation** — the once-only supervised test split and the four
   controllers on the reserved held-out seeds, followed by aggregation, figures
   and tests.

`experiments.full_pipeline` runs those stages in order and adds a final
verification step. The individual entry points remain available when only one
part needs to be rerun. The final seeds are never used for model selection.

---

## 1. Prerequisites

- **Python 3.11.9** (the version used for the reported results; the code
  requires Python 3.10 or newer).
- **Eclipse SUMO 1.28.0**, with `SUMO_HOME` set and `sumo` on `PATH`.
- **Git**.
- About 2 GB of free disk space for the virtual environment, raw runs, models
  and results.

The Python packages `traci` and `sumolib` must match the installed SUMO release.
They are pinned in `requirements.txt`.

### One-time setup

```powershell
git clone https://github.com/Victor0530/Hybrid-ML-Traffic-Signal-Optimization.git
cd Hybrid-ML-Traffic-Signal-Optimization

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check that SUMO is visible before running anything expensive:

```powershell
sumo --version
echo $env:SUMO_HOME
```

If `sumo` is not found, install SUMO 1.28.0, add `%SUMO_HOME%\bin` to `PATH`,
and open a new terminal so the environment change is visible.

### Run the entire project

After setup, the complete pipeline is one command:

```powershell
# Show every stage and command without executing or writing anything
python -m experiments.full_pipeline --dry-run

# Run the full pipeline
python -m experiments.full_pipeline
```

The stages are:

| Stage | What it does |
|---|---|
| `check` | Checks Python, packages, SUMO, the network, the final config and the model artifacts |
| `data` | Runs `prepare_data` with `--skip-tests` |
| `train-sl` | Trains XGBoost/F4 and saves the selected predictor |
| `train-rl` | Trains DQN S0 seed 1042, or installs an existing checkpoint, at `models/rl/final_rl_only` |
| `train-hybrid` | Trains S0P DQN hybrid seed 1042 using the selected predictor |
| `final` | Runs the final held-out evaluation and aggregation with `--skip-tests` |
| `verify` | Runs the hermetic and integration test suites and checks the final outputs |

Existing valid raw runs, model artifacts and final results are reused by
default, so the wrapper is safe to rerun; the data stage still refreshes the
fixed-time baseline, dataset and EDA from those runs. Useful variants:

```powershell
# Use already-trained artifacts and run data prep, final evaluation and tests
python -m experiments.full_pipeline --skip-training

# Rerun a contiguous range
python -m experiments.full_pipeline --from-stage data --to-stage train-rl

# Run only the final checks (requires the final outputs to exist)
python -m experiments.full_pipeline --stage verify

# Run only the default test suite in the verification stage
python -m experiments.full_pipeline --stage verify --skip-integration
```

`--overwrite` rebuilds data, retrains the selected artifacts and reruns the
controller evaluations. It cannot be combined with `--skip-training`. The
supervised test split is still protected: if it has already been evaluated,
`run_final_evaluation` refuses to rerun it. Start from a clean `results/`
directory when deliberately repeating the entire final evaluation.
`--overwrite` retrains RL-only with the post-5-Dec transition-label fix, so it
will not reproduce the reported RL-only checkpoint exactly.

Each pipeline run writes a log and a machine-readable manifest under
`results/pipeline/<UTC timestamp>/`. The full run takes several hours on the
development workstation: the two selected models alone take roughly 2 hours 40
minutes, and data preparation plus the final evaluation add further SUMO time.
`--dry-run`, `--stage check` and `--skip-training` are cheap.

---

## 2. Prepare the data

Check the Python environment, required packages, SUMO and the network without
writing any generated files:

```powershell
python -m experiments.prepare_data --check-only
```

Then run the full preparation:

```powershell
python -m experiments.prepare_data
```

The script performs these steps in order and stops on the first real failure:

1. checks Python, packages, SUMO and the SUMO network;
2. generates one route file per scenario–seed pair;
3. collects 20 SUMO runs (5 scenarios × seeds 42–45), skipping valid existing
   CSVs;
4. runs the fixed-time baseline analysis;
5. rebuilds the supervised-learning dataset, chronological splits, feature map
   and audit;
6. runs the EDA tables and figures;
7. runs the default test suite.

A clean run should report:

```text
Rows: 38,400 | runs: 20 | missing cells: 0
...
320 passed, 9 deselected
```

The 20 simulations are the slow part. Later runs skip valid existing CSVs and
finish much faster. A raw CSV is considered invalid if its manifest row is
missing, its hash does not match the current config/route/network, or the run is
incomplete. Fix the cause first; use `--overwrite` only when you intend to
replace the run.

Useful variants:

```powershell
# Data already exists: rebuild the baseline, dataset, EDA and tests only
python -m experiments.prepare_data --skip-routes --skip-collection

# Re-run one scenario with one seed
python -m experiments.prepare_data --scenarios medium --seeds 42

# Force re-simulation of every selected run
python -m experiments.prepare_data --overwrite

# Skip stages you do not need
python -m experiments.prepare_data --skip-collection --skip-baseline --skip-tests
```

`prepare_data` does **not** train models. The next section does.

---

## 3. Train the selected models

The selected model artifacts are tracked in Git, except the 141 MB Random
Forest binary. The final evaluation configuration expects these exact paths:

- `models/sl/F4/xgboost/predictor.joblib`
- `models/rl/final_rl_only`
- `models/rl/hybrid/hybrid_dqn_s0_predictions/medium_seed1042`

The commands below reproduce them.

### 3.1 Selected supervised predictor — XGBoost/F4

XGBoost on feature set F4 was selected on validation MAE after a grid search.
The `--tune` flag runs the configured grid on the training split only.

```powershell
python -m src.supervised.train --models xgboost --feature-set F4 --tune
```

Outputs:

```text
models/sl/F4/xgboost/predictor.joblib
results/sl/metrics/F4/xgboost.json
results/sl/metrics/F4/summary.csv
```

The selected model's validation MAE is 4.8690. The supervised test split is
evaluated once by `run_final_evaluation`, not by this command.

### 3.2 Selected RL-only policy — DQN S0, seed 1042

Train the DQN with state S0 on the `medium` scenario:

```powershell
python -m src.reinforcement.train `
  --agent dqn `
  --scenario medium `
  --seed 1042 `
  --episodes 200 `
  --duration 3600 `
  --state S0
```

The default output directories are used, so the checkpoint is written to:

```text
models/rl/dqn/medium_seed1042/checkpoint.pt
```

The final configuration expects the selected checkpoint at
`models/rl/final_rl_only`. Install it under that name:

```powershell
Remove-Item -Recurse -Force models\rl\final_rl_only -ErrorAction SilentlyContinue
Copy-Item -Recurse models\rl\dqn\medium_seed1042 models\rl\final_rl_only
```

### 3.3 Selected hybrid policy — S0P DQN, seed 1042

The hybrid needs the selected supervised predictor from §3.1. It appends the
four SL predictions to the S0 state to form S0P and keeps the predictor frozen.
It does not include the raw time-in-phase scalar.

```powershell
python -m src.reinforcement.train `
  --agent hybrid_dqn_s0_predictions `
  --scenario medium `
  --seed 1042 `
  --episodes 200 `
  --duration 3600 `
  --output-dir results\rl\hybrid_s0_predictions `
  --save-dir models\rl\hybrid
```

This writes the path the final configuration expects:

```text
models/rl/hybrid/hybrid_dqn_s0_predictions/medium_seed1042/checkpoint.pt
models/rl/hybrid/hybrid_dqn_s0_predictions/medium_seed1042/predictor.joblib
```

The predictor copy makes the checkpoint self-contained and lets the hybrid
refuse to start if the feature set, feature order, prediction horizon or
sampling interval no longer match the runtime feature builder.

### Training cost

Approximate wall-clock times on the development workstation:

| Artifact | Time |
|---|---:|
| Selected DQN S0, seed 1042 | about 25 minutes |
| Selected S0P DQN hybrid, seed 1042 | about 1 hour 29 minutes |
| Both selected models | about 1 hour 54 minutes |
| Full three-seed DQN and S0P hybrid families | over 6 hours |

Individual training commands restart from scratch when re-run. The
`experiments.full_pipeline` wrapper is resumable at the artifact level: it skips
existing data, checkpoints and results unless `--overwrite` is passed, and each
run records its actions in `results/pipeline/<UTC timestamp>/`. Checkpoints are
saved at the end of training by default. Keep the selected checkpoint
directories; do not commit them.

### Optional validation-only models

The report also contains validation-only comparisons for Ridge, Decision Tree,
Random Forest, HistGradientBoosting and tabular Q-Learning. They are not needed
to reproduce the final four-controller table. Representative commands:

```powershell
# Train the other supervised candidates on F4
python -m src.supervised.train --models ridge decision_tree random_forest hist_gradient_boosting --feature-set F4

# Train one Q-Learning seed (validation comparison only)
python -m src.reinforcement.train --agent q_learning --scenario medium --seed 42 --episodes 200 --duration 3600
```

Do not use the reserved final seeds for these comparisons.

---

## 4. Run the final held-out evaluation

Check the configuration and the three required model artifacts first:

```powershell
python -m experiments.run_final_evaluation --check-only
```

Then run the complete final evaluation:

```powershell
python -m experiments.run_final_evaluation --stage all
```

The stages are:

| Stage | What it does |
|---|---|
| `sl-test` | Evaluates the supervised predictor on the once-only test split |
| `final-fixed` | Evaluates fixed-time control on the held-out seeds |
| `final-actuated` | Evaluates actuated control on the held-out seeds |
| `final-rl` | Evaluates the selected RL-only DQN |
| `final-hybrid` | Evaluates the selected hybrid |
| `aggregate` | Builds the summary, per-scenario, per-cell and paired tables and the figures |
| `tests` | Runs the default test suite |

The final seeds are `7000–7003` in `configs/final.yaml`. They are never used
for tuning or model selection. The earlier `6000–6003` S1P result is archived
under `results/final_before_state_redesign/` and must not be pooled with the
new table. The supervised test split is also evaluated
exactly once: if its metrics file already exists, the stage is skipped, and
`--overwrite` refuses to rerun it rather than silently violating the test-once
contract.

Useful variants:

```powershell
# Rebuild only the tables and figures from saved per-cell results
python -m experiments.run_final_evaluation --stage aggregate

# Rerun one controller stage
python -m experiments.run_final_evaluation --stage final-rl --overwrite

# Skip the final test invocation when tests were already run
python -m experiments.run_final_evaluation --stage all --skip-tests
```

### Expected final table

The reported per-cell means over 5 scenarios × 4 held-out seeds are:

| Controller | Queue (veh) | Waiting (s) | Travel time (s) | Throughput (veh/h) |
|---|---:|---:|---:|---:|
| Fixed | 22.101 | 459.197 | 129.633 | 1,975.9 |
| Actuated | 17.402 | 365.688 | 120.212 | 1,995.6 |
| S0 DQN RL-only | 15.731 | 329.565 | 115.786 | 1,998.4 |
| S0P DQN hybrid | 15.218 | 320.238 | 114.626 | 1,997.6 |

All three adaptive controllers improve substantially on fixed time. The S0P
hybrid is numerically best on queue, waiting and travel; RL-only is 0.8 veh/h
higher on throughput. The hybrid's advantage over RL-only is small and does not
survive Bonferroni correction. See `docs/final_report.md` and `results/final/final_paired.csv` for the
paired bootstrap and Wilcoxon results.

---

## 5. Tests

Run the default hermetic suite:

```powershell
python -m pytest -q
```

Expected result:

```text
320 passed, 9 deselected
```

The default suite does not need SUMO, generated routes or trained models. The
integration tests are opt-in:

```powershell
python -m pytest -q -m integration
```

Expected result when the canonical seed-42 routes and data exist:

```text
9 passed, 320 deselected
```

The integration tests skip cleanly when their generated prerequisites are
absent. `experiments/prepare_data` generates those prerequisites as part of its
normal run.

---

## 6. Where the outputs go

| Output | Location | Tracked in Git? |
|---|---|---|
| Raw run CSVs and manifest | `data/raw/` | Yes |
| Route files | `sumo/routes/generated/` | Yes |
| Fixed-time baseline tables and figures | `results/fixed_time_baseline/` | Yes |
| Processed dataset and splits | `data/processed/` | Yes |
| EDA tables and figures | `results/sl/eda/` | Yes |
| Supervised metrics, tuning, ablation and diagnostics | `results/sl/` | Yes |
| Trained supervised predictors | `models/sl/` | Yes (except the 141 MB Random Forest binary) |
| RL and hybrid checkpoints, logs and validation analyses | `models/rl/`, `results/rl/` | Yes |
| Final comparison tables, figures and per-cell results | `results/final/` | Yes |
| Final run metadata | `results/final/final_evaluation_metadata.json` | Yes |
| Code, configs and reports | `src/`, `configs/`, `docs/` | Yes |

Each `TrafficEnvironment` owns the route file it generates and removes it in
`close()`, including after a failed SUMO start. Those evaluation-time routes
therefore do not accumulate across runs. Routes produced by `prepare_data` are
the canonical generated inputs for the 20 data runs and remain under
`sumo/routes/generated/`; they are tracked in Git for inspection.

Do not commit raw data, generated routes, model checkpoints or results. They are
reproducible with the commands above and are excluded by `.gitignore`.

---

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `No module named traci` or `No module named yaml` | Activate the virtual environment and reinstall `requirements.txt`. |
| `SUMO could not be found` | Install SUMO 1.28.0, set `SUMO_HOME`, add `%SUMO_HOME%\bin` to `PATH`, and reopen the terminal. |
| `Missing SUMO network file` | Run from the repository root; the network lives in `sumo/network/`. |
| `Missing SL predictor` | Run the XGBoost/F4 training command in §3.1. |
| `Missing rl_only checkpoint` | Train DQN S0 seed 1042 and install it as `models/rl/final_rl_only` (§3.2). |
| `Missing hybrid checkpoint` | Run the S0P DQN seed-1042 training command (§3.3). |
| `configuration changed`, `route changed` or `network changed` | The code or network changed since the raw run was collected. Use `--overwrite` only if you intend to recollect. |
| Integration tests are skipped | Generate the canonical seed-42 data with `python -m experiments.prepare_data`, or run only the default suite. |
| Port already in use or TraCI connection error | Another SUMO run is using the default port. Run one simulation process at a time. |
| `run_final_evaluation --overwrite` still skips `sl-test` | This is intentional. The supervised test split is evaluated once; use a separate clean results directory only if you are deliberately restarting the whole final evaluation. |

---

## 8. Reproducibility notes

- The final seeds `7000–7003` were used once. Do not rerun them to choose a
  model or tune a parameter. The earlier `6000–6003` S1P result is retained as
  pre-redesign evidence, not as a second final table.
- The supervised test split is guarded by the evaluation pipeline and is not
  used for model selection.
- The 20 data runs use seeds `42–45`; they are development and validation data,
  not the final held-out set.
- Raw runs carry config, route and network hashes. Reusing a CSV from a
  different SUMO version or configuration is detected rather than silently
  accepted.
- The paired bootstrap uses 10,000 resamples. Aggregate tables can be rebuilt
  from the saved per-cell results; figure byte-identity is not claimed.
- The reported results were produced with SUMO 1.28.0 and Python 3.11.9. Minor
  SUMO-version differences can change individual vehicle trajectories.
