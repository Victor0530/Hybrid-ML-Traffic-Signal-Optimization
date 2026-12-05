# Lane A Hand-back Notes: Ridge (SL) and Q-Learning (RL)

> **Historical record.** These notes describe the lane's work before the SIM-1
> change to per-seed Poisson demand. The numbers below are therefore from the
> superseded deterministic-demand pipeline; current results are in
> `docs/m3_sl_final.md`, `docs/m4_rl_final.md` and `docs/final_report.md`.

Status: parallel-phase deliverable for lane A (contract_v1.md §5), plus the
pre-integration tuning and analysis that contract-v2 allows (parameter changes
inside lane A's own config blocks, owner-approved 2026-11-17; see DOC-2).
Validation only in this lane; the project-wide final test was later run once
after model freeze (see `docs/final_report.md`).

Owner: Evan Chong. Branch: `lane-a`, based on tag `contract-v2`. Environment:
Python 3.11.18, SUMO 1.28.0, packages from `requirements.txt`;
`python -m experiments.reproduce` reproduces the canonical data (38,400 rows).

All results below were produced on `contract-v2`. The Ridge numbers are
identical to the earlier contract-v1 run; contract-v2 now passes `--seed` to
Ridge's `random_state`, which does not change Ridge's deterministic fit.

Related: [`contract_v1.md`](contract_v1.md),
[`supervised_learning_dataset.md`](supervised_learning_dataset.md),
[`sl_eda.md`](sl_eda.md), [`fixed_time_baseline.md`](fixed_time_baseline.md).

---

## 1. SL candidate: `ridge`

### Reproduce

```powershell
foreach ($f in 'F0','F1','F2','F3','F4') { python -m src.supervised.train --models ridge persistence --feature-set $f --seed 42 }
```

Writes `results/sl/metrics/<F>/ridge.json`, `persistence.json` and
`summary.csv` per feature set, and `models/sl/<F>/ridge/predictor.joblib`
(all gitignored). Ridge is deterministic, so the seed only fixes the harness.

### Validation results (untuned, `alpha=1.0`, standardised features)

| Feature set | Columns | MAE | RMSE | R² | MAE vs persistence |
|---|---:|---:|---:|---:|---:|
| persistence (baseline) | – | 4.983 | 6.702 | 0.759 | – |
| F0 current state | 7 | 4.858 | 6.581 | 0.767 | −2.5% |
| F1 + count history | 19 | 2.945 | 5.678 | 0.827 | −40.9% |
| F2 + congestion | 26 | 2.914 | 5.826 | 0.818 | −41.5% |
| F3 + signal state | 36 | 2.897 | 5.808 | 0.819 | −41.9% |
| **F4 + cross-approach** | 41 | **2.797** | **4.826** | **0.875** | **−43.9%** |

### Observations

- F0 → F1 is the largest gain (MAE 4.86 → 2.95), consistent with the EDA:
  count history dominates (`count_lag_12`, r = 0.949).
- F1 → F2 → F3 lower MAE only slightly while RMSE rises (5.68 → 5.83).
  Congestion and phase features add little for a linear model and may
  amplify a few large errors; worth comparing with the tree models of lanes
  B and C.
- F4 cuts RMSE sharply (5.81 → 4.83): cross-approach totals and shares help
  with the large counts in `uneven` and `changing`.
- Ridge on F0 is close to persistence; persistence is identical across sets
  because it uses only `vehicle_count`.
- The F4 result matches the untuned sanity check in
  `supervised_learning_dataset.md` §9 (MAE 2.80, R² 0.875).
- Validation contains the `changing` peak (`sl_eda.md` §3.2), so these scores
  are conservative.

### Breakdown, uncertainty and coefficients (F4, validation)

```powershell
python -m src.analysis.ridge_report --feature-set F4 --resamples 2000 --seed 42
```

`src/analysis/ridge_report.py` refits Ridge and persistence exactly as the
harness does (overall MAE 2.797 matches) and writes the tables below to
`results/sl/ridge_report/F4/` (gitignored). It covers the contract §2.5
reporting rules that the shared harness does not.

**Run-level bootstrap.** 2,000 resamples of the 20 runs; whole runs are
resampled, never rows.

| Statistic | Point | 95% CI |
|---|---:|---:|
| Ridge MAE | 2.797 | [1.619, 4.217] |
| Ridge RMSE | 4.826 | [2.980, 6.374] |
| Ridge R² | 0.875 | [0.670, 0.952] |
| Persistence MAE | 4.983 | [4.043, 6.090] |
| Ridge − persistence MAE (paired) | −2.186 | [−2.742, −1.656] |

The paired difference excludes zero, so Ridge beats persistence reliably.
The wide interval on Ridge MAE itself comes from the `changing` runs (below).

**Per scenario and direction (Ridge MAE).**

| Scenario | north | south | east | west | all (R²) |
|---|---:|---:|---:|---:|---:|
| low | 1.18 | 1.14 | 1.10 | 1.16 | 1.15 (0.35) |
| medium | 0.89 | 0.79 | 0.84 | 0.65 | 0.79 (0.89) |
| high | 1.02 | 1.03 | 0.93 | 1.39 | 1.09 (0.82) |
| uneven | **7.02** | 0.98 | 1.13 | 0.88 | 2.50 (0.97) |
| changing | **8.86** | **8.11** | **8.41** | **8.44** | **8.46 (−0.44)** |

By direction over all scenarios: north 3.80, south 2.41, east 2.48, west
2.50. Persistence is worse in every cell; full tables are in
`scenario.csv`, `direction.csv` and `scenario_direction.csv`.

- Almost all error is in two places. The first is `changing`, whose
  validation block (2,105–2,700 s) sits inside the 800 veh/h peak while
  training mostly saw 400 veh/h (`sl_eda.md` §3.2). R² is negative there:
  Ridge does not anticipate the demand step. The second is uneven-north, the
  saturated approach whose queue keeps growing.
- On the stationary scenarios the MAE is about 1 vehicle (R² 0.82–0.89 for
  medium and high). Low has R² 0.35 only because its target variance is
  small.

**Top standardised coefficients** (`coefficients.csv` has all 41):
`count_roll_mean_12` +7.36, `count_lag_12` +4.57, `occupancy` −2.38,
`vehicle_count` +2.25, `queue_roll_mean_12` −1.76,
`waiting_roll_mean_12` +1.30, `count_lag_3` −1.17,
`speed_roll_mean_12` +1.07, `queue_length` +1.03, `count_lag_36` +0.96.
Recent count history dominates, matching the EDA correlations. Signs of the
correlated congestion terms (occupancy and queue negative, waiting positive)
partly cancel one another, so read them jointly, not one by one.

### Tuning `alpha` (PLAN §7.5)

`models.ridge.grid` searches `alpha` in {0.01, 0.1, 1, 10, 100, 1000}:

```powershell
foreach ($f in 'F0','F1','F2','F3','F4') { python -m src.supervised.train --models ridge --feature-set $f --seed 42 --tune }
```

| Feature set | CV-chosen `alpha` | Val MAE tuned | Val MAE `alpha=1` |
|---|---:|---:|---:|
| F0 | 0.01 | 4.858 | 4.858 |
| F1 | 100 | 2.949 | 2.945 |
| F2 | 10 | 2.923 | 2.914 |
| F3 | 10 | 2.912 | 2.897 |
| F4 | 1000 (grid edge) | 2.889 | **2.797** |

A direct validation curve (F4, `alpha` 0.01 → 1e5) is flat up to `alpha=1`
(MAE 2.797, RMSE 4.826) and only worsens after it (10: 2.807, 100: 2.852,
1e4: 3.153). The time-block CV on the train window prefers heavy shrinkage,
but that does not carry over to the validation window, which sits in the
`changing` peak. **Decision: keep `alpha=1.0` (untuned).** Ridge has no other
useful knob, so per PLAN §7.5 no further tuning is invented. The `--tune` run
overwrites `ridge.json`; re-run the untuned command above to restore the
hand-back JSON (the tuned rows stay in `summary.csv`).

### Prediction-error analysis (PLAN §7.8, F4, validation)

```powershell
python -m src.analysis.ridge_robustness --feature-set F4
```

Writes `results/sl/ridge_robustness/F4/` (gitignored). Residual =
prediction − truth.

| Condition | n | Ridge MAE | Ridge bias | Persistence MAE |
|---|---:|---:|---:|---:|
| normal | 8,036 | 1.62 | −0.14 | 3.86 |
| saturated (queue ≥ 90th pct) | 694 | **7.03** | +0.80 | **4.63** |
| sudden change (\|Δcount\| > 10 over 5 min) | 870 | 10.32 | **+6.17** | 15.68 |

- **Saturated approaches are the one place Ridge loses to persistence**
  (MAE 7.0 vs 4.6). The linear model extrapolates queue growth that a
  saturated approach cannot discharge.
- **uneven-north is biased, not noisy.** It over-predicts in 94% of rows
  (bias +6.9, MAE 7.0); the other uneven approaches have bias under ±1.
- **`changing` errors are timing errors.** In the 2,100 s block Ridge
  under-predicts by 7.7 (it does not foresee the rise). In the block ending at
  2,700 s it over-predicts by 19.3 (it does not foresee the drop). 17 of the
  25 worst errors are changing-north rows at 2,655–2,690 s, predicting about
  32 vehicles where 4–11 arrive.
- By demand level, Ridge under-predicts mid-high counts (16–30: bias −3.0)
  and over-predicts the highest (>30: +2.3). On low, medium and high every
  approach has |bias| < 0.9, with a mild over-prediction on `low` (+0.6 to
  +0.9). The validation split has no zero-count targets.
- **Proposed improvements:** a saturation indicator or a queue × occupancy
  interaction (or a tree model, lanes B/C) for saturated approaches; and
  explicit demand-trend features (count slope over 5–10 min), which F1–F4 do
  not include, for demand steps.

### Cross-distribution robustness (PLAN §7.11)

Same script. Ridge is refitted on the *train* rows of a subset of scenarios
(preprocessing refitted on that subset only) and scored on the validation
rows of each scenario. Reference = trained on all five.

| Trained on | low | medium | high | uneven | changing |
|---|---:|---:|---:|---:|---:|
| all five (reference) | 1.15 | 0.79 | 1.09 | 2.50 | 8.46 |
| low + medium | 0.71 | 0.71 | 1.01 | **12.38** | 8.66 |
| high + uneven + changing | **2.32** | 0.92 | 1.12 | 2.25 | 8.53 |
| all but uneven | 0.93 | 0.76 | 0.93 | **15.77** | 8.49 |
| all but low | **2.30** | 0.78 | 1.13 | 2.37 | 8.65 |
| all but high | 1.14 | 0.86 | 1.15 | 2.43 | 8.27 |
| all but medium | 1.12 | 0.92 | 1.12 | 2.39 | 8.35 |
| all but changing | 1.01 | 0.75 | 1.08 | 2.79 | 8.48 |

(Validation MAE; bold = largest degradation.)

- **Unseen `uneven` demand is the failure case:** MAE rises 5–6× (2.5 →
  12.4–15.8) when uneven is not in training. Only that scenario produces a
  saturated approach with an ever-growing queue, and nothing else teaches the
  model that regime.
- **Unseen low demand doubles the low MAE** (1.15 → 2.3); the model
  over-predicts small counts.
- **`changing` is about 8.5 whichever subset is used**, so its error comes
  from the temporal split (the validation window is in the 800 veh/h peak and
  no training row is), not from the scenario mix.
- High and medium transfer well; specialised models (low+medium on low and
  medium) are slightly *better* in-distribution than the pooled model, so
  pooling costs a little accuracy on calm scenarios.

---

## 2. RL agent: tabular Q-Learning

### Files

| File | Change |
|---|---|
| `src/reinforcement/q_learning.py` | New: `QLearningAgent` |
| `src/reinforcement/agents.py` | Registration at the end of the module |
| `configs/rl_agents.yaml` | New `q_learning:` block |
| `tests/test_q_learning.py` | New: 16 unit tests, no SUMO needed |
| `src/analysis/ridge_report.py` | New: Ridge breakdown, run-level bootstrap and coefficients (§1) |
| `src/analysis/rl_diagnostics.py` | New: PLAN §8.8 behaviour diagnostics |
| `tests/test_lane_a_analysis.py` | New: 5 tests for the two analysis scripts |
| `src/analysis/q_learning_sweep.py`, `configs/q_learning_sweep.yaml` | New: tuning sweep runner and its variants |
| `src/analysis/rl_analysis.py` | New: interpretability, recovery time, paired statistics |
| `src/analysis/ridge_robustness.py` | New: Ridge error analysis and cross-distribution robustness |
| `configs/sl.yaml` | `models.ridge.grid` added (lane A's own block) |
| `tests/test_lane_a_tuning.py` | New: 21 tests for `min_hold`, `max_red`, the relative state and the three new scripts |

### Design

**Selected configuration: `relative_hold30_red120`** (the current
`q_learning:` block): the axis-symmetric state with `min_hold: 30` and
`max_red: 120`. The symmetric state was chosen over the axis state
`wide_hold30` for reliability: it beats fixed-time in every scenario,
significantly, with a small spread across training seeds. The axis state has
the larger mean gain, but that gain comes almost entirely from `uneven` and
is not significant. The 120 s maximum-red guard was then added because it
reduces the starvation in the `changing` peak and makes the waiting-time
gain significant too (queue −2.05, p < 0.001, 18/20 cells; waiting −28 s,
p = 0.036). The evidence is in the "Iteration: axis-symmetric state" and
"Iteration: maximum-red guard" sections.

- **State (S1, axis-symmetric).** Queues summed per axis and expressed
  relative to the signal (`queue_mode: relative`): the *served* axis and the
  *waiting* axis, binned at `[2, 4, 7, 11, 16, 25, 40, 60]` (9 levels each;
  the hand-back version stopped at 25, which saturated under `high`); the
  phase's role inside its axis (through / yellow / protected left); and
  `time_in_phase` binned at `[10, 20, 40]` s. A north-south situation and its
  east-west mirror image share one Q-table entry. The time bin is what lets
  the agent hold a green: since contract-v2 every through-to-through switch
  costs 12 s of clearance (yellow 3 s + protected left 6 s + yellow 3 s), and
  S0 cannot tell a fresh green from one held for a minute.
  `queue_mode: axis` / `approach` and S0 remain available for the ablation;
  S2 is rejected because it belongs to the hybrid stage.
- **Actions.** `allowed_phases: [0, 4]`; in relative mode the two actions
  are *hold* and *switch*, translated to the through green of the served or
  the other axis. The environment already runs the protected-left flush on
  every switch, so choosing phases 2 or 6 directly only wastes 15 s
  decisions. This is an algorithm-specific adaptation (PLAN §8.5); the agent
  still returns contract phase numbers 0/4.
- **Learning inside `act()`.** `src.reinforcement.train` calls only
  `agent.act(observation)` and never passes the reward back. The agent
  recomputes the step reward from the new observation with the contract
  formula and the weights from the frozen `configs/rl.yaml` (`alpha=1.0`,
  `beta=0.1`), applies the TD update to the previous `(s, a)`, then chooses
  the next action. The last transition of each episode is dropped; episodes
  end on a time limit, so no transition is treated as terminal.
- **Executed-action credit.** The environment ignores a switch requested
  before `min_green` (5 s, read from `rl.yaml`) and keeps the current green.
  That happens on the first decision after every switch (time in phase 3 s).
  The TD update is credited to the executed "hold", not to the ignored
  request.
- **Exploration.** ε-greedy, ε from 1.0, multiplied by 0.99 per episode,
  floor 0.01; seeded tie-breaking. With `explore=False` and `epsilon=0` (set
  by the evaluator) the agent acts greedily, does not learn, and counts
  unseen states (`unseen_greedy_states`).
- **Minimum hold (tuned).** `min_hold: 30`: the agent keeps an allowed green
  for at least 30 s before it may request a switch, and the TD target of a
  forced hold bootstraps from the hold action only. It is an agent-side
  green-duration design parameter (PLAN §8.7); the environment, its
  `min_green: 5` and the reward are unchanged.
- **Maximum red (tuned).** `max_red: 120`: once the waiting axis has been
  red for 120 s, the next decision is forced to switch (it takes priority
  over `min_hold`). Also an agent-side rule; it bounds the longest red that
  the agent alone would allow (180 s observed without it).
- **Hyper-parameters.** `learning_rate=0.1` (the 0.001 in `rl.yaml` is meant
  for DQN), `gamma=0.95`; `gamma=0.99` was tried and did not help (tuning
  section below).
- **Checkpoint.** `models/rl/q_learning/<scenario>_seed<seed>/checkpoint.npz`
  holds the Q-table, config, ε and counters.

### Reproduce (selected configuration `relative_hold30_red120`, current `q_learning:` block)

```powershell
foreach ($s in 42, 542, 1042) {
  python -m src.reinforcement.train --agent q_learning --scenario medium --episodes 400 --duration 900 --seed $s
  python -m src.reinforcement.evaluate --agent q_learning --checkpoint models\rl\q_learning\medium_seed$s
}
python -m src.reinforcement.evaluate --agent fixed
```

Training seeds 42, 542 and 1042 are 500 apart, so their episode seeds
(`seed + 1000 + episode`, 400 episodes) never overlap. They give
independent training runs, unlike the earlier 42/43/44 (caveat below).
Expected all-run mean queue: 15.32 / 14.58 / 15.77. Training seed 42 is the
median run of the selected configuration. (Without the guard,
`relative_hold30`: 15.50 / 14.79 / 15.66, median seed 42. For the axis state `wide_hold30`,
the median run is training seed 1042; its diagnostics sections below use
that seed.)

The hand-back (pre-tuning) configuration is the `base` variant in
`configs/q_learning_sweep.yaml`. Its results are in the next section, kept
for the before/after comparison.

Training uses 900 s episodes (training seeds 1042+, disjoint from the
evaluation seeds), so the agent restarts from an empty junction more often.
Evaluation is greedy over the full 3,600 s on the default grid (5 scenarios
× seeds 42–45). Training takes about 12 minutes and each evaluation about
2 minutes. Runs are deterministic: repeating a configuration reproduced its
evaluation exactly.

### Hand-back results before tuning (contract-v2, mean total queue ± std across seeds 42–45)

| Scenario | Q-Learning | Fixed-time | Q-Learning per seed (42/43/44/45) |
|---|---:|---:|---|
| low | **3.5** ± 0.1 | 6.6 ± 0.1 | 3.4 / 3.6 / 3.4 / 3.6 |
| medium | 25.5 ± 0.5 | **13.8** ± 0.1 | 25.5 / 24.9 / 26.0 / 25.7 |
| high | 58.8 ± 8.1 | **17.6** ± 0.2 | 58.0 / 54.7 / 52.1 / 70.5 |
| uneven | 38.7 ± 0.2 | **29.2** ± 0.9 | 38.6 / 38.7 / 38.9 / 38.4 |
| changing | 23.3 ± 2.4 | **19.2** ± 0.4 | 26.3 / 21.3 / 24.2 / 21.3 |
| all 20 runs | 30.0 | 17.3 | |

Mean waiting total in seconds (Q-Learning vs fixed-time): low 42 vs 130,
medium 436 vs 275, high 1,191 vs 360, uneven 643 vs 578, changing 442 vs 417.
The cumulative reward is also worse than fixed-time everywhere except `low`,
so the gap comes from a weaker policy, not from a mismatch between the reward
and the queue metric.

Training curve (mean queue per block of 50 episodes, 900 s medium episodes):
21.0, 18.3, 17.1, 16.4, 16.9, 16.5, 16.5, 16.1. An 800-episode run gave the
same evaluation, so the agent has converged for this configuration.

### Interpretation

- Q-Learning beats fixed-time on `low` (3.5 vs 6.6 queue, 42 vs 130 s
  waiting) and is close on `changing`, but loses on `medium`, `high` and
  `uneven`.
- The environment is not the limit. A hand-coded rule, "serve the longer
  axis and hold each green at least 30 s" (actions 0/4 only), reaches about
  12.3 on medium, 16.7 on high and 21.6 on uneven (seeds 42–43), which beats
  fixed-time.
- Likely causes, to test in the tuning phase:
  - the top queue bin (25 or more per axis) saturates under `high`, so the
    agent cannot tell moderate from severe congestion;
  - training on `medium` only means `high` and `uneven` states are rarely
    seen;
  - `gamma=0.95` (a horizon of about 5 minutes) may undervalue the delayed
    payoff of holding a green.

### State-representation and design ablation (contract-v2, all scenarios × seeds 42–45)

Mean total queue across the 20 evaluation runs; every row uses the same
training settings (400 × 900 s medium episodes).

| Configuration | low | medium | high | uneven | changing | all |
|---|---:|---:|---:|---:|---:|---:|
| S0, axis, actions 0/2/4/6 | 12.7 | 78.7 | 95.1 | 55.2 | 58.4 | 60.0 |
| S1, approach, actions 0/2/4/6 | 16.9 | 82.2 | 136.8 | 102.6 | 64.0 | 80.5 |
| S1, axis, actions 0/2/4/6 | 17.4 | 38.0 | 82.9 | 49.7 | 42.9 | 46.2 |
| **S1, axis, actions 0/4, executed-action credit** | **3.5** | **25.5** | **58.8** | **38.7** | **23.3** | **30.0** |
| Fixed-time (reference) | 6.6 | 13.8 | 17.6 | 29.2 | 19.2 | 17.3 |

S1 helps once switching has a real cost (60.0 → 46.2). Axis sums beat
per-approach bins (46.2 vs 80.5). Restricting the actions and crediting the
executed action gives the largest single gain (46.2 → 30.0).

Earlier results on the contract-v1 environment were dominated by the v1
junction deadlock (§3) and are superseded.

**Repeated on the tuned configuration** (PLAN §8.9). The ablation above uses
the hand-back settings, so it was re-run with the tuned settings (bins to
60, `min_hold: 30`, actions 0/4) and three independent training seeds.
Only the state changes between rows.

```powershell
python -m src.analysis.q_learning_sweep --variants tuned_s0 tuned_s1_approach relative_hold30 --seeds 42 542 1042 --workers 9
```

| State (tuned settings) | low | medium | high | uneven | changing | all queue (± sd over seeds) | all waiting (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| S0, axis | 5.0 | 12.4 | 26.3 | 26.6 | 24.6 | 19.0 ± 6.1 | 801 |
| S1, approach | 7.5 | 12.6 | 21.5 | 32.4 | 18.3 | 18.5 ± 1.3 | 524 |
| **S1, axis (`wide_hold30`)** | 7.4 | 12.6 | 20.1 | 13.1 | 18.3 | **14.3 ± 1.6** | **308** |
| S1, relative (axis-symmetric, below) | 6.0 | 12.4 | 17.4 | 22.6 | 18.2 | 15.3 ± **0.5** | 328 |
| Fixed-time (reference) | 6.6 | 13.8 | 17.6 | 29.2 | 19.2 | 17.3 | 352 |

- **S1 adds value with the tuned settings too.** S0 is worse on average
  (19.0 vs 14.3) and unstable: training seed 42 gave 26.0, the others about
  15.5. Waiting under S0 reaches 1,612 s on `high` and 1,600 s on
  `changing`. Even with an enforced 30 s hold, the agent needs to know how
  long the current green has run.
- Axis sums still beat per-approach queues (14.3 vs 18.5). The per-approach
  table is larger and is visited too sparsely in 400 episodes, which shows
  most on `uneven` (32.4).

### Training-seed variance of the hand-back agent

Hand-back (`base`) configuration with `--seed 43` and `--seed 44`. Their evaluations were written
to `results/rl/seed43/` and `results/rl/seed44/` via `--output-dir`.

| Scenario | seed 42 | seed 43 | seed 44 | mean ± std | Fixed-time |
|---|---:|---:|---:|---:|---:|
| low | 3.5 | 5.4 | 4.9 | 4.6 ± 1.0 | 6.6 |
| medium | 25.5 | 28.4 | 26.7 | 26.9 ± 1.5 | 13.8 |
| high | 58.8 | 68.1 | 58.9 | 61.9 ± 5.3 | 17.6 |
| uneven | 38.7 | 41.5 | 41.0 | 40.4 ± 1.5 | 29.2 |
| changing | 23.3 | 23.4 | 23.8 | 23.5 ± 0.3 | 19.2 |
| all 20 runs | 30.0 | 33.4 | 31.1 | 31.5 ± 1.7 | 17.3 |

Learning curves (mean queue per 50-episode block) agree closely: block means
20.7, 18.2, 17.2, 16.6, 16.8, 16.5, 16.4, 16.2 with a standard deviation of
at most 0.5 across seeds. The ranking against fixed-time is the same for
every training seed.

Caveat: the harness derives episode seeds as `seed + 1000 + episode`, so
training seeds 42, 43 and 44 replay largely overlapping episode lists (shifted
by one or two). The variance above therefore mostly reflects the agent's own
RNG, which is seeded from the same value, rather than fully independent
training data.

### Behaviour diagnostics of the hand-back agent (PLAN §8.8)

```powershell
python -m src.analysis.rl_diagnostics --agent fixed
python -m src.analysis.rl_diagnostics --agent q_learning --checkpoint models\rl\q_learning\medium_seed42
```

`src/analysis/rl_diagnostics.py` replays greedy episodes on the full
evaluation grid and samples the same 15 s decision points the agent sees.
Results are written to `results/rl/diagnostics/<agent>/`. Mean over seeds
42–45:

| Metric | Agent | low | medium | high | uneven | changing |
|---|---|---:|---:|---:|---:|---:|
| Axis switches per hour | Q-Learning | 111 | 116 | 95 | 115 | 110 |
| | Fixed-time | 79 | 79 | 79 | 79 | 79 |
| Mean axis green (s) | Q-Learning | 32 | 31 | 38 | 31 | 33 |
| | Fixed-time | 45 | 45 | 45 | 45 | 45 |
| Wasted-green share | Q-Learning | 0.73 | 0.35 | 0.15 | 0.21 | 0.40 |
| | Fixed-time | 0.75 | 0.67 | 0.53 | 0.42 | 0.54 |
| Longest axis red (s) | Q-Learning | 68 | 45 | 86 | 60 | 79 |
| | Fixed-time | 60 | 60 | 60 | 60 | 60 |
| Max waiting, worst approach (s) | Q-Learning | 186 | 506 | 2,385 | 2,963 (N) | 1,648 |
| | Fixed-time | 199 | 350 | 439 | 2,531 (N) | 919 |
| Reward terms, queue / waiting | Q-Learning | 3.5 / 4.1 | 25.4 / 43.5 | 58.6 / 118.6 | 38.5 / 64.0 | 23.2 / 44.0 |
| | Fixed-time | 6.5 / 13.0 | 13.7 / 27.4 | 17.5 / 35.9 | 29.1 / 57.5 | 19.1 / 41.5 |

- **Phase chatter is the main inefficiency.** Q-Learning changes axis 95–116
  times an hour, against 79 for fixed-time, and holds a green for about 31 s,
  against 45 s. Each change costs 12 s of clearance, so about a third of the
  hour goes to clearance. This matches the hand-coded "hold at least 30 s"
  rule beating fixed-time.
- **The agent is responsive.** Its wasted-green share is well below
  fixed-time on medium, high, uneven and changing, because it serves the axis
  that is actually queuing. Fixed-time cannot.
- **No minor-approach starvation, but high demand builds up.** The longest
  red on an axis stays at 45–86 s. Under `high`, however, queues and waiting
  build up on every approach (worst approach 2,385 s, against 439 s for
  fixed-time), which is what pushes the high result down.
- **Reward balance.** The waiting term is about 1.2–2.2 times the queue term
  for both controllers. It weighs more but does not swamp the queue term.
- The wasted-green and red-time figures are sampled at 15 s decisions, so
  they resolve whole decision steps, not individual seconds.

### Tuning sweep (PLAN §8.7)

```powershell
python -m src.analysis.q_learning_sweep --variants base wide_bins gamma99 hold20 hold30 mixed wide_hold30 wide_hold30_g99 wide_hold30_mixed wide_hold30_g99_mixed --seeds 42 --workers 10
python -m src.analysis.q_learning_sweep --variants wide_hold30 hold30 wide_hold20 wide_hold45 --seeds 42 542 1042 --workers 12
```

`src/analysis/q_learning_sweep.py` overrides the `q_learning` block per
variant (`configs/q_learning_sweep.yaml`). It trains single-scenario
variants with the shared `src.reinforcement.train.train` and multi-scenario
variants with a round-robin copy of the same loop. Every checkpoint is
evaluated with the shared `evaluate` on the validation grid. The sweep's
`base` reproduced the hand-back result exactly (29.96). Outputs go to
`results/rl/q_learning_sweep/` and `models/rl/q_learning_sweep/`
(gitignored). Each job takes about 14 minutes; the jobs run in parallel.

**Stage 1, one training seed (42).** Mean total queue on the validation
grid:

| Variant | low | medium | high | uneven | changing | all |
|---|---:|---:|---:|---:|---:|---:|
| base (hand-back) | 3.5 | 25.5 | 58.8 | 38.7 | 23.3 | 30.0 |
| gamma99 | 3.5 | 25.5 | 58.8 | 38.7 | 23.3 | 30.0 |
| wide_bins | 4.1 | 28.2 | 66.9 | 38.9 | 25.3 | 32.7 |
| mixed (train on all 5 scenarios) | 3.2 | 35.5 | 106.2 | 51.5 | 38.5 | 47.0 |
| hold20 | 7.2 | 12.7 | 22.7 | 20.2 | 18.0 | 16.2 |
| hold30 | 7.7 | 12.7 | 21.1 | 21.8 | 19.1 | 16.5 |
| **wide_hold30** | 6.7 | 12.4 | 17.0 | 12.0 | 18.0 | **13.2** |
| wide_hold30_g99 | 6.4 | 14.2 | 23.9 | 21.9 | 17.8 | 16.8 |
| wide_hold30_mixed | 8.4 | 13.5 | 22.1 | 22.8 | 24.3 | 18.2 |
| wide_hold30_g99_mixed | 6.3 | 12.7 | 21.0 | 22.8 | 17.8 | 16.1 |
| Fixed-time | 6.6 | 13.8 | 17.6 | 29.2 | 19.2 | 17.3 |

- **The minimum hold is the decisive factor** (30.0 → 16.2–16.5 on its
  own). It removes the phase chatter found in the diagnostics.
- Wider queue bins help only once the agent holds greens (16.5 → 13.2).
  Without a hold they make things slightly worse.
- `gamma=0.99` leaves the greedy policy identical without a hold (the
  Q-values differ but not their argmax) and hurts with one.
- Round-robin training on all five scenarios never helped. With 400
  episodes each scenario gets only 80, and `high`/`changing` episodes are
  noisier to learn from.

**Stage 2, three independent training seeds (42 / 542 / 1042).** All-run
mean ± std across training seeds:

| Variant | Queue | Waiting (s) | Travel time (s) | Throughput (veh/h) |
|---|---:|---:|---:|---:|
| **wide_hold30** | **14.3 ± 1.6** | **308 ± 68** | **112.9** | **2,006** |
| hold30 | 16.0 ± 1.9 | 371 ± 73 | 118.5 | 2,002 |
| wide_hold45 | 17.2 ± 2.0 | 508 ± 139 | 119.2 | 2,002 |
| wide_hold20 | 17.4 ± 0.4 | 410 ± 55 | 121.0 | 1,998 |
| Fixed-time | 17.3 | 352 | 119.1 | 1,991 |

`wide_hold30` per training seed: 13.2 / 16.2 / 13.5. **Chosen
configuration: `wide_hold30`**, now in `configs/rl_agents.yaml`. Its
3-seed mean per scenario is low 7.4, medium 12.6, high 20.1, uneven 13.1,
changing 18.3.

### Axis-state agent (`wide_hold30`) vs fixed-time: paired statistics (PLAN §10.6)

```powershell
python -m src.analysis.rl_analysis paired --a <q_learning eval.csv> --b <fixed eval.csv> --label <name>
```

Matched (scenario, evaluation seed) cells, 20 in all. The difference is
tuned minus fixed-time, with a 95% bootstrap CI over cells and a Wilcoxon
signed-rank test. Per scenario n = 4, where the smallest possible
two-sided p is 0.125, so per-scenario rows are descriptive.

| Tuned agent | Queue diff [95% CI] | p | Waiting diff (s) [95% CI] | p | Cells better (queue) |
|---|---|---:|---|---:|---:|
| training seed 42 | −4.07 [−7.35, −1.45] | 0.001 | −90 [−154, −37] | 0.002 | 17/20 |
| training seed 542 | −1.10 [−4.80, +2.23] | 0.99 | +35 [−50, +113] | 0.45 | 11/20 |
| training seed 1042 | −3.78 [−6.76, −1.35] | <0.001 | −76 [−137, −22] | 0.011 | 17/20 |
| mean of the 3 seeds | −2.98 [−6.19, −0.32] | 0.31 | −44 [−110, +13] | 0.84 | 12/20 |
| hand-back (for contrast) | +12.69 [+6.27, +20.17] | <0.001 | +199 [+65, +360] | 0.008 | 4/20 |

Per scenario (mean of the 3 training seeds, queue diff):

| Scenario | Queue diff | Waiting diff (s) | Travel diff (s) | Verdict |
|---|---:|---:|---:|---|
| low | +0.84 | +76 | +7.2 | fixed-time better |
| medium | −1.13 | −55 | +0.6 | tuned better on queue/waiting |
| high | +2.46 | +45 | +6.2 | fixed-time better (seed 542: +8.9) |
| uneven | **−16.13** | **−305** | **−46.0** | tuned much better |
| changing | −0.95 | +21 | +0.8 | about equal |

- The tuning turned a significantly *worse* agent (+12.7 queue) into one
  that beats fixed-time overall: −3.0 queue, CI excluding 0. Throughput is
  higher in 14/20 cells (+14.5 veh/h, p = 0.03).
- **The gain is concentrated in `uneven`.** Two training seeds are also
  slightly better on medium, high and changing. Seed 542 learned a weaker
  policy that loses on `high` and `low`, which is why the 3-seed Wilcoxon
  test is not significant.
- On `low` the 30 s hold costs waiting time (fixed-time switches more often
  than needed but keeps every red short). A hold that depends on demand,
  or shorter holds at low demand, would be the next thing to try.

### Behaviour diagnostics of the axis-state agent `wide_hold30` (training seed 1042)

```powershell
python -m src.analysis.rl_diagnostics --agent q_learning --checkpoint models\rl\q_learning\medium_seed1042 --output-dir results/rl/diagnostics/tuned
```

| Metric | Agent | low | medium | high | uneven | changing |
|---|---|---:|---:|---:|---:|---:|
| Axis switches per hour | Tuned | 62 | 78 | 79 | 73 | 71 |
| | Hand-back | 111 | 116 | 95 | 115 | 110 |
| | Fixed-time | 79 | 79 | 79 | 79 | 79 |
| Mean axis green (s) | Tuned | 57 | 46 | 45 | 49 | 50 |
| | Fixed-time | 45 | 45 | 45 | 45 | 45 |
| Wasted-green share | Tuned | 0.73 | 0.65 | 0.54 | 0.57 | 0.53 |
| | Fixed-time | 0.75 | 0.67 | 0.53 | 0.42 | 0.54 |
| Longest axis red (s) | Tuned | 135 | 124 | 83 | 105 | 128 |
| | Fixed-time | 60 | 60 | 60 | 60 | 60 |
| Max waiting, worst approach (s) | Tuned | 711 | 572 | 307 | 690 (N) | 1,216 |
| | Fixed-time | 199 | 350 | 439 | 2,531 (N) | 919 |
| Reward terms, queue / waiting | Tuned | 6.8 / 17.0 | 12.7 / 22.5 | 16.7 / 30.6 | 13.2 / 26.6 | 17.8 / 40.9 |

- **Chatter is gone.** 62–79 switches an hour (hand-back 95–116) and greens
  of 45–57 s, the same rhythm as fixed-time.
- **The price is responsiveness and occasional long reds.** Wasted green
  is now close to fixed-time; the hand-back agent's low wasted green came
  from switching constantly. The longest axis red reaches 83–135 s against
  60 s for fixed-time, and the worst-approach waiting peak is higher on low,
  medium and changing. That is the starvation risk to watch.
- On `uneven` the agent serves the saturated north approach far better
  (peak waiting 690 s vs 2,531 s), which is where its overall gain comes
  from.
- Reward balance: the waiting term is 1.8–2.5 times the queue term. It
  weighs more but does not swamp it (see the sensitivity below).

### Interpretability of the axis-state agent `wide_hold30` (PLAN §7.7, training seed 1042)

```powershell
python -m src.analysis.rl_analysis trace --agent q_learning --checkpoint models\rl\q_learning\medium_seed1042 --label q_learning_tuned
```

P(switch axis) on a through green, by imbalance (served-axis queue minus
other-axis queue) and time in phase:

| Imbalance \ time in phase | < 30 s | 30–45 s | 45–60 s | ≥ 60 s |
|---|---:|---:|---:|---:|
| ≤ −15 (other axis much longer) | 0 (hold) | 0.98 | 0.89 | 0.60 |
| −15 to −5 | 0 | 0.71 | 0.86 | 0.91 |
| −5 to 0 | 0 | 0.28 | 0.50 | – |
| > 0 (served axis longer) | 0 | – | – | – |

The policy reads as a sensible rule: hold for 30 s, then switch with a
probability that grows with how much longer the other axis's queue is and
how long the current green has run. After 30 s of green the served axis is
practically never the longer one, which is why those cells are empty.

Perturbation test: one input at a time is replaced by its value at a
random other decision, and we count how often the greedy axis changes
(all scenarios):

| Input swapped | Action-change rate |
|---|---:|
| phase | 0.40 |
| time in phase | 0.31 |
| E+W queue | 0.10 |
| **N+S queue** | **0.01** |

The policy depends heavily on phase and time in phase (partly the
hard-coded 30 s hold). **It barely looks at the N+S queue**, and the same
holds in every scenario (0.001–0.019). Training only on symmetric `medium`
demand let it learn an asymmetric shortcut: the E+W queue predicts when to
switch well enough. This is a concrete weakness and a reason the agent may
not generalise to an unseen imbalance pattern (for example south-heavy).
Proposed fix: an axis-symmetric state (served-axis queue, other-axis queue
instead of N+S, E+W), which halves the table and forces both axes to be
used. That iteration is the next section.

### Iteration: axis-symmetric ("relative") state

`queue_mode: relative` in `src/reinforcement/q_learning.py`. The state
becomes (served-axis queue level, waiting-axis queue level, phase role
inside its axis — through / yellow / protected left — and time-in-phase
level), and the two actions become *hold* and *switch*, translated back to
the contract phases 0/4. A north-south situation and its east-west mirror
image now share one Q-table entry. Algorithm, reward, bins, `min_hold` and
training are identical to `wide_hold30`; only the representation changes.
Variant `relative_hold30`, training seeds 42/542/1042.

**Did it fix the asymmetry?** Perturbation test, training seed 42 (median):

| Input swapped | `wide_hold30` (axis) | `relative_hold30` |
|---|---:|---:|
| phase | 0.40 | 0.40 |
| time in phase | 0.31 | 0.33 |
| E+W queue | 0.10 | 0.08 |
| **N+S queue** | **0.01** | **0.08** |

Yes. The policy now reacts to both queues about equally, in every
scenario (N+S 0.05–0.10, E+W 0.06–0.10).

**Traffic outcome.** Mean of the 3 training seeds vs fixed-time, paired over
the 20 validation cells:

| Agent | Queue diff [95% CI] | Wilcoxon p | Cells better | Waiting diff (s) [95% CI] | Seed spread (queue sd) |
|---|---|---:|---:|---|---:|
| `wide_hold30` (axis) | −2.98 [−6.19, −0.32] | 0.31 | 12/20 | −44 [−110, +13] | 1.6 |
| `relative_hold30` | −1.96 [−3.12, −0.93] | **0.001** | **17/20** | −24 [−62, +19] | **0.5** |

| Scenario (queue diff vs fixed) | low | medium | high | uneven | changing |
|---|---:|---:|---:|---:|---:|
| `wide_hold30` | +0.84 | −1.13 | +2.46 | −16.13 | −0.95 |
| `relative_hold30` | **−0.53** | −1.41 | **−0.21** | −6.66 | −0.97 |

- **`relative` beats fixed-time on queue in every scenario** and gives
  a significant improvement (p = 0.001, 17/20 cells). Its three training
  seeds agree closely (15.5 / 14.8 / 15.7). The axis agent wins more on
  average, but almost entirely through `uneven`; it loses on `low` and
  `high`, and depends on the training seed (13.2 / 16.2 / 13.5).
- **The trade-off is `uneven`** (22.6 vs 13.1 queue). The symmetric state
  cannot tell *which* axis is which, so it cannot learn "north is always
  heavy". The axis agent's big `uneven` win came from exactly that
  asymmetry, the same property that made it ignore the N+S queue elsewhere.
- Weak points of the relative agent (training seed 42): mean waiting on
  `changing` is higher than fixed-time (+94 s, not significant). Recovery
  after the 2,700 s drop is 315–660 s (fixed-time 285–330 s). After 30 s
  it sometimes switches away from the longer queue (P(switch) 0.64–0.67
  when the served axis is 5+ vehicles longer): residual inefficiencies.
- **Interpretation for the report:** the representation decides *what kind*
  of controller is learned. The axis state gives a specialist that exploits
  a demand pattern it has seen. The symmetric state gives a generalist that
  is consistently, if modestly, better than fixed-time and treats both
  roads alike.
**Behaviour diagnostics of the selected agent** (training seed 42, mean
over evaluation seeds 42–45):

```powershell
python -m src.analysis.rl_diagnostics --agent q_learning --checkpoint models\rl\q_learning_sweep\relative_hold30_seed42\q_learning\medium_seed42 --output-dir results/rl/diagnostics/relative
```

| Metric | Agent | low | medium | high | uneven | changing |
|---|---|---:|---:|---:|---:|---:|
| Axis switches per hour | Relative | 73 | 79 | 78 | 76 | 73 |
| | Fixed-time | 79 | 79 | 79 | 79 | 79 |
| Mean axis green (s) | Relative | 49 | 45 | 45 | 47 | 49 |
| Wasted-green share | Relative | 0.71 | 0.66 | 0.54 | 0.41 | 0.52 |
| | Fixed-time | 0.75 | 0.67 | 0.53 | 0.42 | 0.54 |
| Longest axis red (s) | Relative | 98 | 60 | 79 | 116 | **195** |
| | Fixed-time | 60 | 60 | 60 | 60 | 60 |
| Max waiting, worst approach (s) | Relative | 275 | 231 | 389 | 1,294 (N) | **5,516** |
| | Fixed-time | 199 | 350 | 439 | 2,531 (N) | 919 |
| Reward terms, queue / waiting | Relative | 5.4 / 9.2 | 12.3 / 20.8 | 16.6 / 30.8 | 23.0 / 45.7 | 19.9 / 69.6 |

- Rhythm and wasted green are almost identical to fixed-time: the gain
  comes from *when* it switches, not from switching more.
- Peak waiting on the worst approach is lower than fixed-time on medium,
  high and uneven.
- **Starvation during the `changing` peak is the selected agent's main
  weakness.** One axis can be held red for up to 195 s, and the worst
  approach's summed waiting peaks at about 5,500 s (fixed-time 919 s). It is
  the same episode-level weakness as its slow recovery (below). The mean
  queue on `changing` is still slightly below fixed-time, so this is about
  fairness and peaks, not the average. A maximum-red guard (force a
  switch when the waiting axis has been red for N seconds), or the S2
  demand forecast, are the obvious remedies for the next stage.

- **Selection: the relative state** (later combined with `max_red: 120`,
  next section). The choice weighs reliability and
  generalisation over average gain: it improves on fixed-time in all five
  scenarios, the gain is significant, it does not depend on the training
  seed, and it uses both roads. Mean waiting is slightly higher than the
  axis agent's (328 vs 308 s), but that gap comes from `uneven` (+180 s) and
  `changing` (+73 s). Averaged over the four scenarios other than `uneven`,
  the relative agent waits less (297 vs 317 s).

### Iteration: maximum-red guard (`max_red`)

Motivated by the selected agent's starvation in the `changing` peak (one
axis red for up to 195 s, worst-approach waiting peak about 5,500 s). New
agent parameter `max_red` (seconds, default 0 = off): once the waiting axis
has been red for `max_red` seconds, the next decision is forced to switch,
provided the current green is past the contract `min_green`. The guard takes
priority over `min_hold`, and the forced switch is credited and bootstrapped
like the forced hold. Decisions are 15 s apart and clearance takes up to
12 s, so the realised red can exceed `max_red` by about 27 s. Everything else
is `relative_hold30`; training seeds 42/542/1042.

```powershell
python -m src.analysis.q_learning_sweep --variants relative_hold30_red90 relative_hold30_red120 relative_hold30_red150 --seeds 42 542 1042 --workers 9
python -m src.analysis.rl_diagnostics --agent q_learning --checkpoint <checkpoint> --scenarios changing high --output-dir results/rl/diagnostics/maxred/<variant>_seed<seed>
```

**Averages** (mean of 3 training seeds; paired vs fixed-time over 20 cells):

| Variant | All queue | Queue diff vs fixed [95% CI], p, cells | All waiting (s) | Waiting diff vs fixed [95% CI], p |
|---|---:|---|---:|---|
| no guard (`relative_hold30`) | 15.3 | −1.96 [−3.12, −0.93], 0.001, 17/20 | 328 | −24 [−62, +19], 0.07 |
| `max_red` 90 | 15.4 | −1.83 [−4.38, +0.33], 0.96, 10/20 | 363 | +11 [−53, +68], 0.73 |
| **`max_red` 120** | 15.2 | **−2.05 [−3.19, −1.06], <0.001, 18/20** | **324** | **−28 [−51, −5], 0.036** |
| `max_red` 150 | 15.0 | −2.24 [−4.58, −0.30], 0.26, 14/20 | 334 | −19 [−68, +26], 0.73 |

| Queue by scenario | low | medium | high | uneven | changing |
|---|---:|---:|---:|---:|---:|
| no guard | 6.0 | 12.4 | 17.4 | 22.6 | 18.2 |
| `max_red` 90 | 8.3 | 12.5 | 20.1 | 17.1 | 19.3 |
| **`max_red` 120** | 6.6 | 12.5 | 17.3 | 22.6 | **17.2** |
| `max_red` 150 | 8.1 | 12.5 | 18.1 | 17.5 | 19.0 |
| Fixed-time | 6.6 | 13.8 | 17.6 | 29.2 | 19.2 |

**Starvation in `changing`** (decision-sampled; mean / worst over 3 training
seeds × 4 evaluation seeds):

| Variant | Longest axis red, mean / max (s) | Worst-approach waiting peak, mean / max (s) | Recovery after 2,700 s, mean (s) | Peak queue, mean of max |
|---|---|---|---:|---:|
| no guard | 101 / 180 | 2,250 / 6,913 | 408 | 100 |
| `max_red` 90 | 105 / 105 | 2,152 / 3,709 | – | – |
| **`max_red` 120** | 101 / **135** | 1,869 / 5,426 | **341** | **81** |
| `max_red` 150 | 109 / 135 | 1,296 / 2,772 | – | – |
| Fixed-time | 60 / 60 | 919 (mean) | 319 | 70 |

- **`max_red: 120` is the best setting and is part of the selected
  configuration.** It is the only variant that
  improves on the unguarded agent on both averages: queue −2.05 and waiting
  −28 s against fixed-time are both now significant (p < 0.001 and 0.036).
  It beats or ties fixed-time on queue in every scenario (low 6.6 = 6.6). On
  `changing` it closes most of the gap: queue 17.2 (−2.0 vs fixed, 4/4
  cells), waiting equal to fixed-time (was +94 s), recovery 341 s (was 408 s;
  fixed-time 319 s), and a lower backlog peak.
- **The guard caps the red but not the waiting peak.** The longest red falls
  as designed (max 180 → 135 s, or 105 s with 90). The worst-approach
  waiting peak is a sum over all queued vehicles, so it depends on how big
  the queue gets, not only on one long red. It fell on average with
  every guard, but not monotonically. Fixed-time remains the fairest
  controller in the worst case; the RL agents trade some worst-case fairness
  for lower averages.
- **A tight guard (90 s) hurts:** it interrupts useful long greens under
  `high` (queue 20.1) and `low`, and loses significance. A loose guard
  (150 s) behaves like an unstable mix. The guard has to sit above the
  agent's normal cycle (green about 45–50 s + 12 s clearance per axis) and
  below the starvation tail.
- The guard is an agent-side rule like `min_hold`: the contract, the
  environment and the reward are unchanged.

### Recovery after the demand drop (PLAN §7.11 / §10.2)

Same `trace` command; `changing` drops from 800 to 400 veh/h at 2,700 s.
Baseline = the controller's own mean total queue over 1,200–1,800 s;
recovered = the 60 s rolling mean is back at or below baseline × 1.1 + 1.

| Controller | Baseline queue | Peak queue (1,800–2,700 s) | Mean queue in peak | Recovery time (s), seeds 42/43/44/45 | Mean |
|---|---:|---:|---:|---|---:|
| **Selected `relative_hold30`** (training seed 42) | 7.5 | 73–115 | 39.6 | 540 / 660 / 345 / 315 | 465 |
| Axis state `wide_hold30` (training seed 1042) | 8.2 | 68–89 | 37.8 | 300 / 315 / 315 / 345 | 319 |
| Fixed-time | 9.4 | 69–70 | 40.1 | 285 / 330 / 330 / 330 | 319 |

```powershell
python -m src.analysis.rl_analysis trace --agent q_learning --checkpoint models\rl\q_learning_sweep\relative_hold30_seed42\q_learning\medium_seed42 --label q_learning_relative
```

The axis agent and fixed-time both take about 5 minutes to clear the peak
backlog. **The selected relative agent recovers more slowly and less
predictably** (315–660 s, mean 465 s). It runs the lowest queue before the
peak (7.5), but builds a higher peak (up to 115) on two seeds. This is its
main weakness and should be stated in the report. None of the controllers
has any notion of the demand change; the S2 state, with SL predictions, is
exactly the hybrid-stage test of whether foresight shortens recovery.

### Reward-weight sensitivity (PLAN §8.8, `wide_hold30`, training seeds 42/542/1042)

```powershell
python -m src.analysis.q_learning_sweep --variants wide_hold30_queue_only wide_hold30_beta03 wide_hold30_waiting_only --seeds 42 542 1042 --workers 9
```

The agent learns from the weights shown. The environment, the reported
reward and every traffic metric keep the frozen definition (α = 1, β = 0.1),
so the rows compare traffic outcomes, not rewards. Mean of three training
seeds:

| Learning reward | low | medium | high | uneven | changing | all queue (± sd) | all waiting (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **α=1, β=0.1 (contract)** | 7.4 | 12.6 | 20.1 | 13.1 | 18.3 | **14.3 ± 1.6** | **308** |
| α=0, β=0.1 (waiting only) | 8.8 | 12.5 | 20.2 | 18.7 | 22.7 | 16.6 ± 0.5 | 418 |
| α=1, β=0.3 | 9.2 | 13.7 | 23.6 | 21.0 | 23.5 | 18.2 ± 2.7 | 488 |
| α=1, β=0 (queue only) | 8.5 | 17.1 | 56.0 | 19.9 | 26.7 | 25.6 ± 4.4 | 1,659 |

- The contract weights are the best of the four on queue *and* waiting,
  and this holds for the 3-seed means. The single-seed run had suggested
  the same ranking.
- **Dropping the waiting term is harmful:** the queue-only agent lets
  waiting explode under `high` (5,876 s mean waiting total against 406 s),
  so β is what prevents starvation. A larger β (0.3) or a waiting-only
  reward is also worse, so the balance matters.
- The contract weights give the lowest queue for every training seed
  (13.2 / 16.2 / 13.5, against waiting-only 17.1 / 16.7 / 16.0), so the
  conclusion does not rest on one lucky seed. The margin over waiting-only
  is small for seed 542 (16.2 vs 16.7).

### Not done yet (needs integration or a later stage)

- Final evaluation on held-out test scenarios/seeds, once the RL algorithm
  is selected against lane D's DQN / Double DQN.
- The S2 (hybrid) state, which needs the selected SL model and the online
  feature buffer (HYB-1).
- Design follow-ups the analysis points to, not run: a demand-dependent
  hold, and more independent training seeds.

---

## 3. Contract issues found and their status

Lane A reported these to the owner with evidence
(<https://claude.ai/artifact/WVemZ1Cc6q1mdPJJdoiczU>, English / 中文; also
committed upstream as `docs/Junction Deadlock Report.html`). All four are
resolved in `contract-v2`:

| Issue | Status in contract-v2 |
|---|---|
| Junction deadlock: switching 0 ↔ 4 skipped the protected-left clearance (2/6), trapping left-turners inside the junction until SUMO teleported them after 300 s | Fixed: `left_clearance_seconds: 6` and the 0 → 1 → 2 → 3 → 4 clearance walk |
| `contract_v1.md` §3.2 listed actions 0–3, but `env.step()` accepts phase numbers 0/2/4/6 | Fixed in the doc; the agent returns phase numbers |
| Registering an agent in `agents.py` broke `test_registry_starts_empty…` | Fixed: test renamed and no longer asserts an empty registry |
| Parallel runs of one scenario corrupted the shared route file | Fixed: each environment instance writes its own route file |

Lane A changes no shared file other than the registration lines in
`agents.py`, its own `q_learning:` block in `configs/rl_agents.yaml` and its
own `models.ridge` block in `configs/sl.yaml`. Everything else is a new
lane A file.

Deviation to note: `min_hold` is an agent-side constraint, not an
environment change. Lane D's agents and the fixed-time baseline still run
with the contract `min_green: 5`. If the integration compares controllers,
it should state that the tuned Q-Learning enforces its own 30 s minimum
green.

Assumptions: `rl.yaml` training defaults that apply to DQN (batch size,
replay size, target update) are ignored by this agent. The reward weights are
read from the frozen `rl.yaml`, so agent and environment rewards always match.

## 4. Verification

```powershell
python -m pytest -q
```

Expected on `lane-a` (contract-v2 base): 103 passed, which is the 61
contract-v2 tests plus the 16 Q-Learning tests, the 5 analysis tests and
the 21 tuning/analysis tests in `tests/test_lane_a_tuning.py`.
