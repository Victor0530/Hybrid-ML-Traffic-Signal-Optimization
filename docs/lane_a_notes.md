# Lane A Hand-back Notes: Ridge (SL) and Q-Learning (RL)

Status: parallel-phase deliverable for lane A (contract_v1.md §5). Validation-only for
SL and untuned, as the contract requires. No test-split use.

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
for %f in (F0 F1 F2 F3 F4) do python -m src.supervised.train --models ridge persistence --feature-set %f --seed 42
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

### Not done yet

- No `grid` was added to `models.ridge` because the parallel phase forbids
  tuning.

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

### Design

- **State (S1).** Queues summed per axis, N+S and E+W (`queue_mode: axis`),
  binned at `[2, 4, 7, 11, 16, 25]` (7 levels each); the current phase (0–7);
  and `time_in_phase` binned at `[10, 20, 40]` s. The time bin is what lets
  the agent hold a green: since contract-v2 every through-to-through switch
  costs 12 s of clearance (yellow 3 s + protected left 6 s + yellow 3 s), and
  S0 cannot tell a fresh green from one held for a minute.
  `queue_mode: approach` and S0 remain available for the ablation; S2 is
  rejected because it belongs to the hybrid stage.
- **Actions.** `allowed_phases: [0, 4]`, so each decision is "hold or switch
  axis". The environment already runs the protected-left flush on every
  switch, so choosing phases 2 or 6 directly only wastes 15 s decisions.
  This is an algorithm-specific adaptation (PLAN §8.5); the agent still
  returns contract phase numbers.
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
- **Hyper-parameters.** `learning_rate=0.1` (the 0.001 in `rl.yaml` is meant
  for DQN), `gamma=0.95`. Not tuned.
- **Checkpoint.** `models/rl/q_learning/<scenario>_seed<seed>/checkpoint.npz`
  holds the Q-table, config, ε and counters.

### Reproduce

```powershell
python -m src.reinforcement.train --agent q_learning --scenario medium --episodes 400 --duration 900 --seed 42
python -m src.reinforcement.evaluate --agent q_learning --checkpoint models\rl\q_learning\medium_seed42
python -m src.reinforcement.evaluate --agent fixed
```

Training uses 900 s episodes (training seeds 1042+, disjoint from the
evaluation seeds), so the agent restarts from an empty junction more often.
Evaluation is greedy over the full 3,600 s on the default grid (5 scenarios
× seeds 42–45). Training takes about 12 minutes and each evaluation about
2 minutes. Runs are deterministic: repeating a configuration reproduced its
evaluation exactly.

### Results on contract-v2 (mean total queue ± std across seeds 42–45)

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

### Training-seed variance

Same command with `--seed 43` and `--seed 44`. Their evaluations were written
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

### Behaviour diagnostics (PLAN §8.8)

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

### Not done yet

- Tuning (queue bins, gamma, training scenarios, a switching penalty), which
  the parallel phase forbids. The diagnostics point to longer holds as the
  first thing to try.
- Training seeds that give independent episode lists (see the caveat above).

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
`agents.py` and its own `q_learning:` block in `configs/rl_agents.yaml`.

Assumptions: `rl.yaml` training defaults that apply to DQN (batch size,
replay size, target update) are ignored by this agent. The reward weights are
read from the frozen `rl.yaml`, so agent and environment rewards always match.

## 4. Verification

```powershell
python -m pytest -q
```

Expected on `lane-a` (contract-v2 base): 82 passed, which is the 61
contract-v2 tests plus the 16 Q-Learning tests and the 5 analysis tests.
