# Lane A Hand-back Notes: Ridge (SL) and Q-Learning (RL)

Status: parallel-phase deliverable for contract-v1 lane A. Validation-only for
SL and untuned, as the contract requires. No test-split use.

Owner: Evan Chong. Branch: `lane-a`, based on tag `contract-v2`. Environment:
Python 3.11.18, SUMO 1.28.0, packages from `requirements.txt`;
`python -m experiments.reproduce` reproduces the canonical data (38,400 rows).

> **Re-run pending.** The Q-Learning results in §2 were measured on the
> contract-v1 environment, before contract-v2 added the protected-left
> clearance and moved training seeds to 1042+. They show the agent working
> but are dominated by the v1 junction deadlock. Re-run the §2 commands on
> contract-v2 before using them. The SL results in §1 are unaffected by the
> RL changes, but contract-v2 now passes `--seed` to Ridge's `random_state`.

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

### Not done yet

- Per-direction and per-scenario breakdown and run-level bootstrap CIs
  (contract §2.5). The shared harness reports overall metrics only; this
  needs a separate lane analysis script.
- Ridge coefficient ranking for the interpretability section (PLAN §7.7).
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
| `tests/test_q_learning.py` | New: 13 unit tests, no SUMO needed |

### Design

- **State.** Queues are summed per axis, N+S and E+W (`queue_mode: axis`),
  and binned at `[2, 4, 7, 11, 16, 25]` (7 levels each), plus the current
  phase (0–7). That gives at most 392 S0 states. `queue_mode: approach`
  (per-direction bins) and S1 (adds a `time_in_phase` bin) are supported.
  S2 is rejected because it belongs to the hybrid stage.
- **Learning inside `act()`.** `src.reinforcement.train` calls only
  `agent.act(observation)` and never passes the reward back. The agent
  therefore recomputes the step reward from the new observation with the
  contract formula and the weights from the frozen `configs/rl.yaml`
  (`alpha=1.0`, `beta=0.1`). It then applies the TD update to the previous
  `(s, a)` and chooses the next action. The last transition of each episode
  is dropped. Episodes end on a time limit, so no transition is treated as
  terminal.
- **Actions.** The agent returns phase numbers from `GREEN_PHASES`
  (0, 2, 4, 6), because `env.step()` validates phase numbers (see §3).
- **Exploration.** ε-greedy with ε from 1.0, multiplied by 0.99 per episode,
  floor 0.01. Ties are broken at random with a seeded RNG. With
  `explore=False` (set by the evaluator) the agent acts greedily, does not
  learn, and counts visits to unseen states (`unseen_greedy_states`).
- **Hyper-parameters.** `learning_rate=0.1` (rl.yaml's 0.001 is meant for
  DQN), `gamma=0.95`.
- **Checkpoint.** `models/rl/q_learning/<scenario>_seed<seed>/checkpoint.npz`
  stores the Q-table, the config, ε and the counters.

### Reproduce

```powershell
python -m src.reinforcement.train --agent q_learning --scenario medium --episodes 400 --duration 900 --seed 42
python -m src.reinforcement.evaluate --agent q_learning --checkpoint models\rl\q_learning\medium_seed42
python -m src.reinforcement.evaluate --agent fixed
```

Training uses 900 s episodes, so the agent restarts from an empty junction
more often and collects more non-deadlocked experience. Evaluation uses the
full 3,600 s on the default grid (5 scenarios × seeds 42–45). Training takes
about 12 minutes and each evaluation about 2 minutes. A repeat run
reproduced the medium evaluation exactly.

### Results on the contract-v1 environment (greedy evaluation, mean total queue ± std across seeds)

| Scenario | Q-Learning | Fixed-time | Q-Learning per seed (42/43/44/45) |
|---|---:|---:|---|
| low | **4.9** ± 0.2 | 6.6 ± 0.1 | 4.8 / 4.7 / 4.9 / 5.3 |
| uneven | **6.2** ± 0.3 | 29.2 ± 0.9 | 6.1 / 6.1 / 6.7 / 6.0 |
| medium | 100.3 ± 64.1 | **13.8** ± 0.1 | 98.4 / 107.4 / 188.2 / 7.3 |
| high | 129.3 ± 82.7 | **17.6** ± 0.2 | 265.4 / 48.4 / 82.2 / 121.4 |
| changing | 45.1 ± 22.7 | **19.2** ± 0.4 | 9.7 / 71.4 / 56.2 / 43.3 |
| all 20 runs | 57.2 ± 69.3 | 17.3 ± 7.4 | |

Training curve (mean queue per block of 50 episodes, 900 s episodes):
88.1, 61.2, 49.7, 50.5, 65.5, 64.2, 56.1, 38.5.

### Interpretation

- The agent learns adaptive control. On `uneven` it cuts the queue 4.7×
  versus fixed-time by shifting green toward the north approach, the case
  `fixed_time_baseline.md` §6 identified as RL's opportunity.
- Every losing cell is a junction deadlock, not a poor policy. Runs that
  avoid the deadlock beat fixed-time in the same scenario (medium seed 45:
  7.3 vs 13.8; changing seed 42: 9.7 vs 19.2). The cause is in the shared
  environment (§3) and also defeats hand-coded policies.

### Configurations tried (medium, seeds 42–45, mean total queue)

| Configuration | Mean queue |
|---|---:|
| Per-approach bins `[1,4,10,20]`, S0, 200 × 3,600 s episodes, ε decay 0.98 | 153.9 |
| Axis bins, S0, 400 × 900 s episodes, ε decay 0.99 (**selected**) | 100.3 |
| Axis bins, S1, 400 × 900 s episodes, ε decay 0.99 | 195.0 |

A per-approach run with the selected schedule did not finish because of the
parallel-run route-file race described in §3.

### Not done yet

- Multi-seed training (one training seed so far), learning-curve variance and
  §8.8 diagnostics (phase chatter, wasted green, starvation).
- S0/S1 ablation under the selected settings on all scenarios.
- Tuning, which the parallel phase forbids and which is unlikely to help
  before the deadlock is fixed.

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

Expected on `lane-a` (contract-v2 base): 74 passed, which is the 61
contract-v2 tests plus the 13 Q-Learning tests.
