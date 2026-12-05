# Reproduce the Project — Teammate Quickstart

**Use this file if you only want to run the current system.** It is deliberately
short. `RUNBOOK.md`, `FILES.md` and the milestone reports are reference material,
not required reading before you start.

The current pipeline covers **M1–M6**: network and scenario generation, the
fixed-time baseline and raw data, the SL dataset and EDA, SL model selection,
RL state ablation, the hybrid SL+RL controller, and the final held-out
comparison. The consolidated results are in
[`final_report.md`](final_report.md); the milestone evidence is in
[`m3_sl_final.md`](m3_sl_final.md), [`m4_rl_final.md`](m4_rl_final.md) and
[`m5_hybrid_final.md`](m5_hybrid_final.md).

`experiments.reproduce` rebuilds the M1–M3 data and analysis. The trained
checkpoints, predictor and final result files are intentionally gitignored;
they are reproduced by the training commands in the milestone reports and the
final evaluation pipeline in `experiments/run_all.py`.

---

## 1. One-time setup (Windows PowerShell)

```powershell
git clone https://github.com/Victor0530/Hybrid-ML-Traffic-Signal-Optimization.git
cd Hybrid-ML-Traffic-Signal-Optimization

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install Eclipse SUMO **1.28.0** separately and make sure `SUMO_HOME` is set and
`sumo` is on `PATH`. The Python packages `traci`/`sumolib` must match the SUMO
release.

---

## 2. Reproduce everything with one command

With the virtual environment active, from the repository root:

```powershell
python -m experiments.reproduce
```

The script runs these stages in order and stops on the first real failure:

1. checks Python, packages, SUMO and the network;
2. generates the five route files from `configs/traffic_scenarios.yaml`;
3. collects 20 SUMO runs (5 scenarios × 4 seeds: 42–45), skipping valid
   existing CSVs;
4. runs the M2 fixed-time baseline analysis;
5. rebuilds the M3 dataset, splits, feature map and audit;
6. runs the M3 EDA tables and figures;
7. runs the test suite.

A clean run finishes with something close to:

```text
Rows: 38,400 | runs: 20 | missing cells: 0
...
224 passed, 9 deselected
Done in ...
```

The 20 simulations are the slow part. On a typical laptop the first full run is
several minutes; later runs skip the existing CSVs and finish in well under a
minute.

After the data, predictor and checkpoints exist, the final M4–M6 comparison is:

```powershell
python -m experiments.run_all --stage all
```

This runs fixed-time, RL-only S0 and hybrid S2 on the five scenarios with the
reserved test seeds `6000–6003`, aggregates the tables and figures, and runs the
test suite. The SL test split is guarded and is not rerun once evaluated.

---

## 3. Historical lane split (project complete)

Sections 1–2 bring your machine to the current state of the repository:
everything regenerated from scratch and the full test suite green. The work was
then split across four lanes, recorded in `docs/lane_*_notes.md`. This section
documents that split for reference; it is not a live onboarding step.

The lanes started from the `contract-v2` tag — it marks the frozen shared
contract (the §1 interfaces, the train/evaluate harnesses and the v2 review
fixes). Tags are immutable, so every lane began from byte-identical code:

```powershell
git fetch --tags
git checkout -b lane-a contract-v2   # historical example; lane-b/c/d likewise

# ... each lane worked and committed on its branch ...

git add <files>                     # never data/results/models (gitignored)
git commit -m "Lane A: ridge validation run"
git push -u origin lane-a           # branch published to the GitHub repo
```

| Lane | Scope | Files | Command used |
|---|---|---|---|
| A | SL: `ridge`; RL: Q-Learning | `models.ridge` block in `configs/sl.yaml`; `src/reinforcement/q_learning.py` + registration in `src/reinforcement/agents.py`; `q_learning:` block in `configs/rl_agents.yaml` | `python -m src.supervised.train --models ridge`, then smoke `python -m src.reinforcement.train --agent q_learning --scenario medium --episodes 2` |
| B | SL: `decision_tree`, `random_forest` | `models.decision_tree` / `models.random_forest` blocks in `configs/sl.yaml` | `python -m src.supervised.train --models decision_tree random_forest` |
| C | SL: `hist_gradient_boosting`, `xgboost` | `models.hist_gradient_boosting` / `models.xgboost` blocks in `configs/sl.yaml` | `python -m src.supervised.train --models hist_gradient_boosting xgboost` |
| D | RL: DQN, Double DQN; baselines, review (owner) | `src/reinforcement/dqn.py` + registration in `src/reinforcement/agents.py`; `dqn:` block in `configs/rl_agents.yaml`; baseline/review outputs | `python -m src.reinforcement.evaluate --agent fixed` (baseline) |

Each lane handed back its **pushed branch**, **one seeded command** that
reproduces its validation metrics, the **metrics JSON**, and short **notes**
(assumptions, deviations). Metrics and models are gitignored on purpose, so they
travelled outside Git. Each lane ran `python -m pytest -q` before hand-back.

Full rules — do not edit shared contract files, param changes only inside your
own `models.*` blocks, no test-set use,
no committed data or checkpoints — and the deliverable list are in
[`contract_v1.md`](contract_v1.md) §5. Why these models were chosen, and what
they were preferred over, is in [`contract_v1.md`](contract_v1.md) §8.

---

## 4. Useful variants

```powershell
# Check the environment only (no simulation, no writes)
python -m experiments.reproduce --check-only

# Data already exists: rebuild the baseline, dataset, EDA and tests only
python -m experiments.reproduce --skip-routes --skip-collection

# Re-run one scenario with one seed
python -m experiments.reproduce --scenarios medium --seeds 42

# Force re-simulation of every selected run
python -m experiments.reproduce --overwrite

# Skip stages you do not need
python -m experiments.reproduce --skip-collection --skip-baseline --skip-tests
```

If a raw CSV exists but its manifest row is missing, its hash does not match the
current config/route/network, or it is incomplete, the script reports it as
invalid. Fix the cause first; use `--overwrite` only when you intend to replace
the run.

---

## 5. Where the outputs go

| Output | Location | Tracked in Git? |
|---|---|---|
| Raw run CSVs and manifest | `data/raw/` | No (regenerated) |
| Route files | `sumo/routes/generated/` | No (regenerated) |
| Fixed-time baseline tables/figures | `results/fixed_time_baseline/` | No |
| Processed dataset and splits | `data/processed/` | No |
| EDA tables/figures | `results/sl/eda/` | No |
| SL metrics, tuning, ablation, diagnostics | `results/sl/` | No |
| Trained SL predictors | `models/sl/` | No |
| RL checkpoints, logs and analyses | `models/rl/`, `results/rl/` | No |
| Final comparison tables and figures | `results/final/` | No |
| Code, configs and reports | `src/`, `configs/`, `docs/` | Yes |

Everything ignored by Git is reproducible from the command above. Do not commit
raw data, generated routes, model checkpoints or results.

---

## 6. If something fails

| Symptom | Fix |
|---|---|
| `No module named traci` / `yaml` | Activate the virtual environment and reinstall `requirements.txt`. |
| `SUMO could not be found` | Install SUMO 1.28.0, set `SUMO_HOME`, add `%SUMO_HOME%\bin` to `PATH`, reopen the terminal. |
| `configuration changed` / `route changed` / `network changed` | The code or network changed since the raw run was collected. Re-run with `--overwrite` only if you intend to recollect. |
| `Missing SUMO network file` | You are in the wrong folder, or the repository is incomplete. Run from the repo root. |
| Port already in use / TraCI connection error | Another SUMO run is using the default port. Stop it, or run one process at a time. |
| Tests fail after changing shared code | Fix the test failure before collecting new data; do not commit generated outputs. |

---

## 7. Manual commands (if you prefer step by step)

```powershell
python -m src.simulation.scenario_generator --all
python -m src.simulation.data_collector --scenario medium --seed 42
python -m src.analysis.characterise_baseline
python -m src.preprocessing.build_dataset
python -m src.analysis.explore_sl_dataset
python -m pytest -q
```

To collect every run manually, call the collector once per scenario/seed, or use
the orchestrator above. Do not share generated CSVs between machines; rebuild
them so hashes and manifests stay consistent.

---

## 8. Where to read more

- Exact Windows setup, commands and troubleshooting:
  [`../RUNBOOK.md`](../RUNBOOK.md)
- Milestone-ordered file map:
  [`../FILES.md`](../FILES.md)
- Consolidated final report:
  [`final_report.md`](final_report.md)
- M3 SL model selection and test result:
  [`m3_sl_final.md`](m3_sl_final.md)
- M4 RL training, ablation and Q-Learning comparison:
  [`m4_rl_final.md`](m4_rl_final.md)
- M5 hybrid integration and state ablation:
  [`m5_hybrid_final.md`](m5_hybrid_final.md)
- M2 fixed-time baseline methodology:
  [`fixed_time_baseline.md`](fixed_time_baseline.md)
- M3 dataset, target, features and splits:
  [`supervised_learning_dataset.md`](supervised_learning_dataset.md)
- M3 EDA findings:
  [`sl_eda.md`](sl_eda.md)
- Shared SL/RL interface contract:
  [`contract_v1.md`](contract_v1.md)
- Assignment scope and milestones:
  [`../PLAN.md`](../PLAN.md)
