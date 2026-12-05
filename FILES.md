# Project Files and Folders

Living reference for the **Hybrid SL + RL Adaptive Traffic Signal Optimisation** project.

This document is ordered by milestone so it can grow with the project. Use it with
[`RUNBOOK.md`](RUNBOOK.md): this file explains **what each file is for**, while the
runbook explains **how to run and reproduce it**.

**Status:** all milestones are complete (M1–M6); every path listed below exists
in the delivered repository.

**Last updated:** 2026-12-05, after the audit close-out (M1–M6 complete).

---

## Milestone status

| Milestone | Goal | Status |
|---|---|---|
| **M1** | Environment and SUMO simulation work | ✅ Complete |
| **M2** | Reproducible traffic dataset and fixed-time baseline | ✅ Complete |
| **M3** | Supervised-learning pipeline | ✅ Complete - XGBoost/F4 selected and test-evaluated once |
| **M4** | RL-only signal controller | ✅ Complete - S0/S1 ablation and S0 seed 1042 selected |
| **M5** | Hybrid SL + RL controller | ✅ Complete - S2 trained, validated, traced and reported |
| **M6** | Final comparison and report | ✅ Complete - one-shot test, aggregation, report and release |

Final evidence: [`docs/final_report.md`](docs/final_report.md).

---

## Repository tree

```text
Adaptive Traffic Signal Optimisation System/
├── .venv/                          # ✅ local Python 3.11 environment (gitignored)
├── .gitignore                      # ✅ Git exclusions
├── requirements.txt                # ✅ pinned Python dependencies
├── README.md                       # ✅ project overview
├── PLAN.md                         # ✅ detailed technical specification
├── FILES.md                        # ✅ this file
├── RUNBOOK.md                      # ✅ run/reproduce guide
├── AssignmentSpec.md               # ✅ local reference only (gitignored)
├── docs/
│   ├── contract_v1.md              # ✅ frozen shared SL/RL interfaces
│   ├── fixed_time_baseline.md      # ✅ M2 fixed-time baseline report
│   ├── supervised_learning_dataset.md # ✅ M3 dataset/feature/split methodology
│   ├── sl_eda.md                   # ✅ M3 exploratory-analysis report
│   ├── m3_sl_final.md              # ✅ M3 final SL results
│   ├── m4_rl_final.md              # ✅ M4 RL results and Q-Learning comparison
│   ├── m5_hybrid_final.md          # ✅ M5 hybrid results
│   ├── final_report.md             # ✅ M6 technical report
│   ├── assignment_report.md        # ✅ assignment-template report source
│   ├── audit_2026-12-05.md         # ✅ close-out audit status note
│   ├── figures/                    # ✅ architecture/workflow diagrams
│   ├── issues_found.md             # ✅ cross-lane code review
│   ├── lane_a_notes.md             # ✅ lane A hand-back notes
│   ├── lane_b_notes.md             # ✅ lane B hand-back notes
│   ├── lane_c_notes.md             # ✅ lane C hand-back notes
│   ├── lane_d_notes.md             # ✅ lane D hand-back notes
│   ├── reproduce.md                # ✅ one-command teammate quickstart
│   └── Junction Deadlock Report.html # ✅ lane A deadlock investigation
│
├── configs/
│   ├── traffic_scenarios.yaml      # ✅ demand + simulation settings
│   ├── sl.yaml                     # ✅ SL paths, splits, feature sets, model grids
│   ├── rl.yaml                     # ✅ frozen RL environment/action/reward config
│   ├── rl_agents.yaml              # ✅ per-agent hyperparameters
│   ├── q_learning_sweep.yaml       # ✅ Q-Learning variant sweep (historical)
│   └── final.yaml                  # ✅ reserved seeds and final controllers
│
├── data/                           # generated, gitignored
│   ├── raw/                        # ✅ 20 observation CSVs + run_manifest.csv
│   └── processed/                  # ✅ SL dataset, splits, feature map, audit
│
├── sumo/
│   ├── network/
│   │   ├── intersection.nod.xml    # ✅ junction and edge-end nodes
│   │   ├── intersection.edg.xml    # ✅ road geometry and lanes
│   │   ├── intersection.con.xml    # ✅ lane-to-lane connections
│   │   ├── build_network.py        # ✅ netconvert wrapper
│   │   ├── intersection.net.xml    # ✅ generated SUMO network
│   │   └── intersection.sumocfg    # ✅ demo simulation config
│   └── routes/
│       ├── medium.rou.xml          # ✅ static demo traffic
│       └── generated/              # ✅ 5 canonical scenario routes (gitignored)
│
├── src/
│   ├── __init__.py
│   ├── simulation/                 # ✅ SUMO setup and data collection
│   │   ├── sumo_binary.py
│   │   ├── check_connection.py
│   │   ├── scenario_generator.py
│   │   └── data_collector.py
│   ├── preprocessing/              # ✅ dataset, features, target and splits
│   │   ├── features.py
│   │   └── build_dataset.py
│   ├── supervised/                 # ✅ SL candidates, tuning, predictor, blend
│   │   ├── registry.py
│   │   ├── train.py
│   │   ├── pipeline.py
│   │   ├── predictor.py
│   │   ├── data.py
│   │   ├── baselines.py
│   │   ├── evaluate.py
│   │   ├── blend.py
│   │   └── blending.py
│   ├── reinforcement/              # ✅ env, agents, training, hybrid
│   │   ├── environment.py
│   │   ├── controllers.py
│   │   ├── q_learning.py
│   │   ├── dqn.py
│   │   ├── hybrid.py
│   │   ├── agents.py
│   │   ├── train.py
│   │   └── evaluate.py
│   ├── evaluation/                 # ✅ metrics and final aggregation
│   │   ├── metrics.py
│   │   └── aggregate_results.py
│   ├── analysis/                   # ✅ EDA, diagnostics, statistics, ablations
│   │   ├── characterise_baseline.py
│   │   ├── explore_sl_dataset.py
│   │   ├── sl_diagnostics.py
│   │   ├── sl_bootstrap.py
│   │   ├── ridge_robustness.py
│   │   ├── ridge_report.py
│   │   ├── feature_ablation.py
│   │   ├── search_comparison.py
│   │   ├── rl_diagnostics.py
│   │   ├── rl_analysis.py
│   │   ├── rl_learning_curves.py
│   │   ├── rl_state_ablation.py
│   │   └── q_learning_sweep.py
│   └── utils/                      # ✅ config loading and seeding
│       ├── config.py
│       └── reproducibility.py
│
├── experiments/
│   ├── reproduce.py                # ✅ data pipeline, dataset and EDA stages
│   └── run_all.py                  # ✅ SL test, final controllers, aggregation
│
├── notebooks/
│   └── 01_eda.ipynb                # ✅ EDA walkthrough
│
├── models/                         # ✅ trained models (gitignored)
├── results/                        # ✅ generated outputs (gitignored)
└── tests/                          # ✅ 233 automated tests (224 hermetic + 9 integration)
```

No folders are planned-only; the tree matches the delivered repository.

---

## M1 — Environment and simulation

**Goal:** build a valid four-way SUMO intersection and prove Python can control it
through TraCI.

### Files

| Path | Status | What it is | Output / notes |
|---|---|---|---|
| `requirements.txt` | ✅ | Pinned Python dependencies for the whole project: `traci`, `sumolib`, NumPy, pandas, scikit-learn, Matplotlib, Seaborn, PyYAML, pytest. Optional extras are commented out. | Installed into `.venv` with `pip install -r requirements.txt`. |
| `.venv/` | ✅ | Local Python 3.11 environment. | Gitignored. Recreate with `python -m venv .venv`. |
| `configs/traffic_scenarios.yaml` | ✅ | Single source of truth for simulation duration, sampling interval, prediction horizon, turning split, and all five demand scenarios. | Read by `scenario_generator.py` and `data_collector.py`. |
| `sumo/network/intersection.nod.xml` | ✅ | Five nodes: central junction `C` (type `traffic_light`) and `N`, `S`, `E`, `W` edge ends at ±500 m. | Input to `netconvert`. |
| `sumo/network/intersection.edg.xml` | ✅ | Eight edges (`north_in/out`, `south_in/out`, `east_in/out`, `west_in/out`), two lanes per direction, **500 m node-to-node spacing** (489.60 m drivable lane length), 13.89 m/s speed limit. | Input to `netconvert`. |
| `sumo/network/intersection.con.xml` | ✅ | Twelve lane-to-lane movements: lane 0 handles straight/right, lane 1 handles the protected left. | Input to `netconvert`. |
| `sumo/network/build_network.py` | ✅ | Locates `netconvert` on PATH with a `%SUMO_HOME%\bin` fallback, then compiles the three plain-XML files into `intersection.net.xml` using relative paths and `cwd=sumo/network`. | Prints the command and `Built .../intersection.net.xml`; keeps the net XML portable. |
| `sumo/network/intersection.net.xml` | ✅ generated | Compiled network containing the junction, lane connections, and an 8-phase, 90 s fixed-time traffic-light program (`C`). | Used by `intersection.sumocfg` and every TraCI run. |
| `sumo/network/intersection.sumocfg` | ✅ | Demo SUMO config: 1-hour run, 1 s steps, 300 s teleport timeout, statistics enabled. | Uses `sumo/routes/medium.rou.xml`. |
| `sumo/routes/medium.rou.xml` | ✅ | Static medium-demand demo traffic: 12 routes and 12 flows, 600 veh/h per approach split 70 % straight / 15 % left / 15 % right. | Used by the demo config and `check_connection.py`. |
| `src/simulation/sumo_binary.py` | ✅ | `resolve_sumo_binary(name)` locates `sumo.exe`/`sumo-gui.exe`/`netconvert.exe` on PATH, falls back to `%SUMO_HOME%\bin`, appends `.exe` only on Windows, and raises a clear error if missing. `get_sumo_version(binary)` reads the actual binary version. | Prevents stale-PATH failures and records the correct SUMO version. |
| `src/simulation/check_connection.py` | ✅ | Minimal TraCI smoke test. Runs the medium scenario, passes `--end` to SUMO, and prints the signal phase, red/yellow/green state, and approach counts once per simulated minute. | Console table; no data files. |
| `src/__init__.py`, `src/simulation/__init__.py` | ✅ | Package markers so `python -m src.simulation...` works from the project root. | — |

### M1 outputs

- A valid network with **4 approaches × 2 lanes**, **12 turning movements**, and a
  fixed-time signal program.
- A repeatable TraCI connection test that prints, for example:

```text
  time  phase         state    north_in    south_in     east_in     west_in
    60      4  rrrGGgrrrGGg          10          10           6           5
```

- The generated `intersection.net.xml` is **not** gitignored, so it can be committed
  for convenience. It can always be rebuilt with `build_network.py`.

---

## M2 — Data collection and fixed-time baseline

**Goal:** generate a reproducible dataset that the supervised-learning and RL
phases can consume.

### Files

| Path | Status | What it is | Output / notes |
|---|---|---|---|
| `src/simulation/scenario_generator.py` | ✅ | Converts the YAML scenario definitions into SUMO route files. Builds 12 routes; under `arrival_process: poisson` each run seed draws independent exponential headways (SIM-1) and a missing seed raises `ValueError`, while `deterministic` (selected explicitly) restores one fixed-headway flow per direction/movement/demand phase (3 phases for `changing`). | Writes `sumo/routes/generated/{scenario}_seed{seed}.rou.xml` (Poisson) or `{scenario}.rou.xml` (deterministic). |
| `sumo/routes/generated/` | ✅ generated | Per-seed Poisson route files for the five scenarios (one per scenario/seed pair); the legacy shared `{scenario}.rou.xml` files remain only for inspection/tests. | Gitignored; regenerate with `experiments/reproduce.py`. |
| `src/simulation/data_collector.py` | ✅ | Launches SUMO through TraCI, steps the simulation, samples every 5 s, tracks per-approach departures/arrivals, writes one CSV per run, and updates the manifest atomically. Validates existing CSVs and records config/route/network hashes. Non-default durations get a `_d{duration}` suffix. | Writes `data/raw/{run_id}.csv` and `run_manifest.csv`. |
| `data/raw/` | ✅ generated | Observation data for **5 scenarios × 4 seeds = 20 runs**, 17 columns per row. | Gitignored; one CSV per run. |
| `data/raw/run_manifest.csv` | ✅ generated | One row per run: status, timestamps, duration, hashes, SUMO version, loaded/departed/arrived/running totals, teleports, unmapped arrivals, error. | 20 `ok` rows in the current dataset. |
| `src/analysis/characterise_baseline.py` | ✅ | Fixed-time baseline analysis. Bins observations into 5-minute windows, computes queue/wait/speed/throughput per approach, flags saturation/recovery, and writes tables and plots. | `results/fixed_time_baseline/` plus console summary. |
| `results/fixed_time_baseline/` | ✅ generated | `baseline_summary.csv`, `baseline_timeseries.csv`, `data_quality_summary.csv`, and five PNG plots. | Gitignored. |
| `docs/fixed_time_baseline.md` | ✅ | Written M2 report: TLS phases, data quality, scenario results, build-up/recovery/saturation/starvation, and RL design implications. | Tracked by Git. |

### Current dataset at a glance

| Scenario | Demand (veh/h per approach) | Runs | Observation rows |
|---|---|---:|---:|
| `low` | 300 on all approaches | 4 | 11,520 |
| `medium` | 600 on all approaches | 4 | 11,520 |
| `high` | 700 on all approaches | 4 | 11,520 |
| `uneven` | N 800, S 250, E 250, W 600 | 4 | 11,520 |
| `changing` | 400 → 800 at 1,800 s → 400 at 2,700 s | 4 | 11,520 |
| **Total** | — | **20** | **57,600** |

Each run contains **720 timestamps** (5 s to 3600 s) × **4 approaches** =
**2,880 rows**. Seeding: 42, 43, 44, 45.

The `high` scenario is near capacity but stable (last-10-minute queue 4.1–4.6
vehicles/approach). The `uneven` scenario deliberately keeps north at 800
veh/h, so north is the asymmetric stress case (last-10-minute queue 37.7
vehicles/approach). The `changing` scenario peaks at 800 veh/h and then
recovers when demand drops back to 400.

### M2 outputs

- 20 observation CSVs with 17 columns:

```text
run_id, scenario, seed, simulation_time, direction, vehicle_count,
mean_speed, queue_length, waiting_time, occupancy,
traffic_light_phase, phase_duration, time_in_phase,
no_vehicles, sensor_missing, departed_count, arrived_count
```

`departed_count` and `arrived_count` are per approach over the preceding 5 s
sampling interval. `mean_speed` is blank when `vehicle_count == 0` or the speed
is invalid; `occupancy` is a fraction from 0 to 1; `waiting_time` is the sum of
current vehicle waiting times on the approach.

- `data/raw/run_manifest.csv` with columns:

```text
run_id, scenario, seed, status, started_at, finished_at,
simulation_end, duration, sampling_interval, prediction_horizon,
route_file, config_hash, route_hash, network_hash, sumo_version,
loaded_total, departed_total, arrived_total, running_total,
teleports, arrived_unmapped, error
```

- Every run currently has `status=ok` and **0 teleports**.
- Data-quality checks: 465 empty-approach samples (0.81%) with missing
  `mean_speed`, 0 sensor-missing rows, 0 duplicate keys and 0 unmapped arrivals.
  `mean_speed` ranges 0.000–15.625 m/s and `occupancy` ranges 0.000–0.408.
- The empty-approach branch is exercised by the canonical dataset (465 samples,
  0.81%): the row is kept with `mean_speed = NaN` and `no_vehicles = 1`. The
  sensor-missing branch is not exercised. The tutor confirmed that a simulated
  sensor-loss experiment is not required for complete SUMO output; the report
  justifies the policy (§5) and every model pipeline carries a train-only
  median imputer with missingness indicators.

### M2 baseline summary

Fixed-time results, averaged over four seeds:

| Scenario | Queue mean | Queue last 10 min | Waiting mean (s) | Speed mean (m/s) | Throughput (veh/h/approach) |
|---|---:|---:|---:|---:|---:|
| low | 1.41–1.58 | 1.28–1.68 | 26.4–29.3 | 9.58–9.75 | 284.3–307.5 |
| medium | 3.63–4.57 | 4.05–6.65 | 68.1–91.2 | 7.70–8.24 | 571.0–597.8 |
| high | 6.72–12.56 | 6.17–13.38 | 140.4–257.3 | 5.42–6.59 | 652.3–686.5 |
| uneven (north) | 23.30 | 34.29 | 460.4 | 3.14 | 686.0 |
| changing | 4.19–5.43 | 1.79–4.30 | 86.0–109.0 | 7.63–8.12 | 483.3–499.3 |

Only uneven-north is flagged as ending saturated. High is stable, and changing
recovers after the demand drops. Full tables, plots, and the RL design
implications are in [`docs/fixed_time_baseline.md`](docs/fixed_time_baseline.md).

---

## M3 — Supervised learning (complete)

**Goal:** predict traffic volume five minutes ahead from current and past
observations.

The dataset, features, splits, EDA, candidate comparison, tuning, blend test,
feature ablation, diagnostics and one-shot test evaluation are complete.
XGBoost on F4 was selected: validation MAE 4.8690, test MAE
4.2972, RMSE 6.1386, R² 0.8203. Full methodology is in
[`docs/supervised_learning_dataset.md`](docs/supervised_learning_dataset.md);
final results are in [`docs/m3_sl_final.md`](docs/m3_sl_final.md).

| Path | Status | Purpose | Output |
|---|---|---|---|
| `src/preprocessing/` | ✅ | Load and audit the raw CSVs, validate timestamp continuity, build causal lag/rolling/cross-direction features, construct the 5-minute-ahead target, and assign chronological splits with an embargo. | `sl_dataset.csv`, split files, feature map, audit. |
| `data/processed/` | ✅ generated | Processed dataset (38,400 rows), chronological split files, feature map and audit. | Gitignored; rebuild with `build_dataset.py`. |
| `src/supervised/` | ✅ complete | Frozen splits, train-only preprocessing, candidate registry, `[N, S, E, W]` prediction API, grid/randomised tuning, blending and test evaluation. | Metrics JSON/summary CSV, `predictor.joblib`. |
| `src/utils/` | ✅ | Shared helpers: config loading and `set_global_seed` reproducibility. | Imported by the harnesses. |
| `configs/sl.yaml` | ✅ | Dataset paths, split boundaries, warm-up, feature-set default, model parameters, tuning grids and random-search distributions. | Read by `build_dataset.py` and `train.py`. |
| `src/analysis/explore_sl_dataset.py` | ✅ | Descriptive EDA: target distributions, feature correlations, within-run autocorrelation, split shift and report figures. | `results/sl/eda/` tables and plots. |
| `src/analysis/feature_ablation.py` | ✅ | Runs F0–F4 on the same splits and writes deltas, Markdown and a chart. | `results/sl/ablation/`. |
| `src/analysis/search_comparison.py` | ✅ | Compares grid and randomised tuning records. | `results/sl/tuning_random/search_comparison.*`. |
| `src/analysis/sl_diagnostics.py` | ✅ | Permutation/impurity importance, PDP/ICE, worst errors and cross-distribution tests. | `results/sl/diagnostics/F4/`. |
| `src/analysis/sl_bootstrap.py` | ✅ | Run-level bootstrap confidence intervals for SL metrics. | `results/sl/bootstrap/`. |
| `models/sl/` | ✅ | Trained model artifacts (`F4/<model>/predictor.joblib`). | `.joblib` files (gitignored). |
| `results/sl/` | ✅ | EDA, metrics, tuning, ablation, diagnostics and bootstrap outputs. | Figures and CSV/JSON metrics (gitignored). |
| `notebooks/01_eda.ipynb` | ✅ | Notebook wrapper around `explore_sl_dataset.py`. | Notebook. |
| `tests/` | ✅ | Contract, feature, leakage, split, EDA, tuning/ablation and shared-harness tests (233 across M1–M6; 9 are integration tests that need generated data or SUMO). | `pytest` results. |

The M3 row counts, split boundaries, feature definitions, audit results and
design rules are documented once in
[`docs/supervised_learning_dataset.md`](docs/supervised_learning_dataset.md).
The frozen SL data, preprocessing, registry and prediction interfaces are in
[`docs/contract_v1.md`](docs/contract_v1.md).
This file is only a milestone-ordered map of paths, not a methodology duplicate.

---

## M4 — Reinforcement learning (complete)

**Goal:** train RL signal controllers in SUMO and compare them with fixed-time
control.

The environment, safe action rules, observation vectors, fixed-time controller
and shared metrics are frozen in [`docs/contract_v1.md`](docs/contract_v1.md).
DQN, Double DQN and tabular Q-Learning were trained for three seeds; the S0/S1
ablation selected DQN S0 seed 1042. Results are in
[`docs/m4_rl_final.md`](docs/m4_rl_final.md).

| Path | Status | Purpose | Output |
|---|---|---|---|
| `src/reinforcement/environment.py` | ✅ | TraCI environment with `reset`/`step`, automatic yellow and protected-left clearance, min/max green, max red and the fixed-time controller. | Environment used by all agents. |
| `src/reinforcement/q_learning.py` | ✅ | Tabular TD(0) Q-Learning with relative queue encoding and hold/switch actions. | `checkpoint.npz`. |
| `src/reinforcement/dqn.py` | ✅ | DQN and Double DQN with replay buffer, target network and checkpointing. | `checkpoint.pt`. |
| `src/reinforcement/agents.py` | ✅ | Registry for `q_learning`, `dqn`, `double_dqn` and `hybrid_dqn`. | Agent constructors. |
| `src/reinforcement/train.py`, `evaluate.py` | ✅ | Shared training and greedy evaluation harnesses. | Training logs, eval CSV/JSON. |
| `configs/rl.yaml` | ✅ | Frozen decision interval, green limits, action mapping, reward weights and evaluation seeds. | Read by training/evaluation. |
| `configs/rl_agents.yaml` | ✅ | Per-agent hyperparameters with documented precedence over `rl.yaml`. | Read by the RL harness. |
| `configs/q_learning_sweep.yaml` | ✅ | Historical Q-Learning variant sweep (21 variants). | Used for the selected QL recipe. |
| `src/evaluation/metrics.py` | ✅ | Shared regression and traffic metrics for SL, RL and final comparisons. | Metric dictionaries and tables. |
| `models/rl/` | ✅ | Checkpoints per agent/scenario/seed. | `.npz`/`.pt` files (gitignored). |
| `results/rl/` | ✅ | Training logs, evaluation CSV/JSON, learning curves, diagnostics and ablation. | Figures and tables (gitignored). |

### M4 design rules preserved

- State `S0`/`S1`: counts, queues, speeds, signal phase, and (S1) elapsed phase time; `S2` adds four SL predictions.
- Action: select one of the two through-green phases (`{0, 4}`); yellow and protected-left clearance are inserted automatically by the environment.
- Reward: `-(alpha × total_queue + beta × total_waiting_time)`.
- Train **without** SL predictions first; this is the RL-only baseline.
- Use multiple seeds and report mean ± spread.

---

## M5 — Hybrid SL + RL (complete)

**Goal:** add frozen SL predictions to the RL state and retrain the agent.

| Path | Status | Purpose | Output |
|---|---|---|---|
| `src/reinforcement/hybrid.py` | ✅ | S2 history, interpolation, F4 feature build and predictor wrapper; registered as `hybrid_dqn`. | Hybrid agent code. |
| `configs/rl_agents.yaml` | ✅ | `hybrid_dqn` block: S2, predictor path and DQN hyperparameters. | Read by train/evaluate. |
| `models/rl/hybrid/` | ✅ | Hybrid checkpoints plus predictor copies. | Model files (gitignored). |
| `results/rl/hybrid/`, `results/rl/hybrid_eval/` | ✅ | Training curves, validation and diagnostics. | Figures and tables (gitignored). |
| `docs/m5_hybrid_final.md` | ✅ | Hybrid design, validation, diagnostics and limitations. | Written report. |

### M5 design rules preserved

- Uses the **best tuned SL model** and trains a new hybrid agent.
- Retrains the hybrid agent; predictions are not appended to an already-trained
  RL policy without retraining.
- Keeps the SL model frozen during hybrid training.
- Never feeds future ground-truth counts into the state.

---

## M6 — Final evaluation and reporting (complete)

**Goal:** compare fixed-time, RL-only, and hybrid controllers under identical
conditions and produce report-ready evidence.

| Path | Status | Purpose | Output |
|---|---|---|---|
| `src/evaluation/aggregate_results.py` | ✅ | Overall/per-scenario tables, paired bootstrap tests, Markdown and figures. | Comparison tables and figures. |
| `experiments/run_all.py` | ✅ | One-command runner for SL test, controllers, aggregation and tests. | Complete experiment outputs. |
| `configs/final.yaml` | ✅ | Held-out scenarios, seeds, duration, controllers and aggregate settings. | Read by the final runner. |
| `results/final/` | ✅ | Final comparison tables, confidence intervals, statistical tests, and figures. | Report-ready artifacts (gitignored). |
| `docs/final_report.md` | ✅ | Technical report and held-out comparison. | Written report. |
| `docs/assignment_report.md` | ✅ | Assignment-ready report following the BMDS2114 template: cover, abstract, eight sections, references and appendices. | Markdown source for Word/PDF migration. |
| `docs/figures/` | ✅ | System architecture and experimental workflow diagrams used in the assignment report. | PNG figures. |

### M6 comparison matrix to preserve

| System | Description |
|---|---|
| Fixed-time | The 90 s TLS program currently generated by `netconvert`. |
| RL-only | Best tuned RL agent using current observations only. |
| Hybrid | Best tuned RL agent using observations + frozen SL predictions. |

Evaluate on the five scenarios with matched seeds and durations. Report mean and
spread, not just a single run.

---

## Shared and supporting files

| Path | Status | Purpose |
|---|---|---|
| `.gitignore` | ✅ | Keeps the venv, caches, generated data, models, results, and generated routes out of Git. Ignores Markdown except `PLAN.md`, `README.md`, `FILES.md`, `RUNBOOK.md`, and `docs/*.md`. |
| `README.md` | ✅ | High-level project overview, workflow, scope, and setup summary. Cross-links this file and `RUNBOOK.md`. |
| `PLAN.md` | ✅ | Detailed assignment specification: phases, data rules, SL/RL/hybrid design, evaluation, and milestones. |
| `AssignmentSpec.md` | ✅ local only | Original assignment brief, kept as a local reference. It is intentionally ignored by `.gitignore` and is **not** part of the tracked submission. Stored as UTF-16, so some tools may display it as binary. |
| `FILES.md` | ✅ | This file. |
| `RUNBOOK.md` | ✅ | Command-by-command run and reproduction guide. |
| `docs/fixed_time_baseline.md` | ✅ | Fixed-time M2 baseline report: TLS phases, data quality, scenario results, saturation/recovery, and RL implications. Tracked by Git. |
| `docs/supervised_learning_dataset.md` | ✅ | M3 dataset report: long-format design, target, F0-F4 definitions, chronological splits and embargo, row accounting, audit, tests, limitations, and report-section map. Tracked by Git. |
| `docs/sl_eda.md` | ✅ | M3 EDA report: target distributions, feature correlations, autocorrelation, phase summary, split shift and modelling implications. Tracked by Git. |
| `docs/reproduce.md` | ✅ | One-command quickstart: setup, `python -m experiments.reproduce`, `experiments.run_all`, outputs and common failures. Tracked by Git. |
| `docs/contract_v1.md` | ✅ | Frozen shared SL/RL contract: data/preprocessing/registry/prediction APIs, environment reset/step, S0-S2 states, action safety, reward, shared metrics, parallel lane rules and acceptance checks. Tracked by Git. |
| `docs/m3_sl_final.md` | ✅ | M3 final SL results: candidate comparison, tuning, blend, ablation, diagnostics and test evaluation. |
| `docs/m4_rl_final.md` | ✅ | M4 RL results: DQN/Double DQN, S0/S1 ablation, learning curves, diagnostics and the Q-Learning comparison. |
| `docs/m5_hybrid_final.md` | ✅ | M5 hybrid design, runtime prediction contract, validation, diagnostics and limitations. |
| `docs/final_report.md` | ✅ | M6 report: related work, method, results, statistics, discussion, references. |
| `docs/audit_2026-12-05.md` | ✅ | Close-out audit note: H1–H4, M1–M10 and L1–L7 status, with the L2–L7/M8 changes and verification counts. |
| `docs/issues_found.md` | ✅ | Cross-lane code review with issue status. |
| `docs/lane_a_notes.md` … `lane_d_notes.md` | ✅ | Per-lane hand-back notes and decisions. |
| `docs/Junction Deadlock Report.html` | ✅ | Lane A investigation of the 0↔4 deadlock, fixed by `clearance_path`. |
| `src/analysis/` | ✅ | Baseline, EDA, SL diagnostics/bootstrap/ablation/search-comparison and RL diagnostics/analysis/learning-curve/state-ablation/Q-Learning-sweep code. |
| `experiments/reproduce.py` | ✅ | Idempotent data-pipeline orchestrator: environment checks, routes, collection, baseline, dataset, EDA and tests. |
| `experiments/run_all.py` | ✅ | Config-driven M4–M6 runner with stage selection, skip/overwrite rules, metadata and loud failure. |
| `src/evaluation/` | ✅ | `metrics.py` provides the shared regression and traffic metrics; `aggregate_results.py` builds overall, per-scenario and paired tables plus figures. |
| `tests/` | ✅ | 233 automated tests covering route generation, schema validation, hashing, dataset construction, leakage, splits, EDA, metrics, SL/RL/hybrid contracts, tuning/ablation, test-split guards, shared harnesses and a real-SUMO signal-safety episode. The default run is hermetic (224 passed, 9 integration deselected); `pytest -m integration` runs the 9 data/SUMO tests (9 passed with the canonical seed-42 routes present). |
| `src/utils/` | ✅ | `config.py` (YAML loading/merging) and `reproducibility.py` (global seeding). |

---

## Generated artifacts and Git status

| Artifact | Created by | Git status | Expected quantity |
|---|---|---|---|
| `sumo/network/intersection.net.xml` | `build_network.py` | Not ignored; may be committed | 1 file |
| `sumo/routes/generated/*.rou.xml` | `scenario_generator.py` | Ignored | 5 files |
| `data/raw/*_seed*.csv` | `data_collector.py` | Ignored | 20 files, 2,880 rows each |
| `data/raw/run_manifest.csv` | `data_collector.py` | Ignored | 20 data rows |
| `results/fixed_time_baseline/baseline_summary.csv` | `characterise_baseline.py` | Ignored | 20 scenario/direction rows |
| `results/fixed_time_baseline/baseline_timeseries.csv` | `characterise_baseline.py` | Ignored | 5-min bins |
| `results/fixed_time_baseline/data_quality_summary.csv` | `characterise_baseline.py` | Ignored | 1 table |
| `results/fixed_time_baseline/*.png` | `characterise_baseline.py` | Ignored | 5 plots |
| `results/sl/eda/*.csv` | `explore_sl_dataset.py` | Ignored | 10 tables |
| `results/sl/eda/eda_summary.json` | `explore_sl_dataset.py` | Ignored | 1 summary |
| `results/sl/eda/*.png` | `explore_sl_dataset.py` | Ignored | 8 plots |
| `docs/fixed_time_baseline.md` | Written report | Tracked | 1 file |
| `docs/supervised_learning_dataset.md` | Written report | Tracked | 1 file |
| `docs/sl_eda.md` | Written report | Tracked | 1 file |
| `docs/reproduce.md` | Quickstart | Tracked | 1 file |
| `docs/contract_v1.md` | Contract report | Tracked | 1 file |
| `notebooks/01_eda.ipynb` | Notebook wrapper | Tracked | 1 file |
| `data/processed/sl_dataset.csv` | `build_dataset.py` | Ignored | 38,400 rows |
| `data/processed/splits/*.csv` | `build_dataset.py` | Ignored | 3 files (24,000 / 9,600 / 4,800 rows) |
| `data/processed/feature_columns.json` | `build_dataset.py` | Ignored | F0-F4 column lists |
| `data/processed/data_audit.json` | `build_dataset.py` | Ignored | 1 audit |
| `models/sl/F4/<model>/predictor.joblib` | `train.py` | Ignored | 8 candidates/blends |
| `results/sl/metrics/F4/*.json`, `summary.csv` | `train.py` | Ignored | 7 candidate records |
| `results/sl/tuning/F4/*.json` | `train.py --tune` | Ignored | 2 tuned models |
| `results/sl/tuning_random/F4/*` | `train.py --search random`, `search_comparison.py` | Ignored | 2 random records + comparison |
| `results/sl/ablation/*` | `feature_ablation.py` | Ignored | F0–F4 table, deltas, figure |
| `results/sl/diagnostics/F4/*` | `sl_diagnostics.py` | Ignored | importance, PDP/ICE, worst errors, cross-distribution |
| `results/sl/bootstrap/*` | `sl_bootstrap.py` | Ignored | confidence-interval tables |
| `models/rl/<agent>/<scenario>_seed<seed>/checkpoint.*` | `src.reinforcement.train` | Ignored | 3 seeds per agent |
| `results/rl/<agent>/<seed>/*` | `src.reinforcement.train` / `evaluate` | Ignored | curves, eval CSV/JSON |
| `results/rl/analysis/m4*`, `m5*` | RL analysis scripts | Ignored | paired tests, diagnostics, ablations |
| `results/final/*` | `experiments.run_all --stage aggregate` | Ignored | summary, per-scenario, paired tables, figures, metadata |
| `data/processed/*` | preprocessing scripts | Ignored | varies |
| `models/*` | training scripts | Ignored | varies |
| `results/*` (other) | analysis scripts | Ignored | varies |

All ignored artifacts can be recreated using the commands in
[`RUNBOOK.md`](RUNBOOK.md). The raw dataset is **not** committed, so a collaborator
must either run the collector or receive a copy of `data/raw/`.

---

## Where to add new files

| If you are adding... | Put it in... |
|---|---|
| A new demand scenario | `configs/traffic_scenarios.yaml` |
| A new SUMO network or TLS program | `sumo/network/` |
| A route-generation or collection script | `src/simulation/` |
| A baseline or dataset analysis script | `src/analysis/` |
| A written phase report | `docs/` |
| SL cleaning/feature code | `src/preprocessing/` |
| SL model code | `src/supervised/` |
| RL environment/agent code | `src/reinforcement/` |
| Hybrid integration code | `src/reinforcement/hybrid.py` |
| Final metrics/statistical tests | `src/evaluation/` |
| A full experiment entry point | `experiments/` |
| Tests | `tests/` |
| Generated outputs | `data/processed/`, `models/`, or `results/` |

When a new milestone is completed, update its **status badge** and file table here,
then add the exact commands and expected output to `RUNBOOK.md`.
