# S0P + DDQN Hybrid Pivot Plan

**Status:** planning only. No implementation, training, or evaluation has started.

**Branch:** `pivot/s0p-ddqn-hybrid`, created from clean `main` at `a5c6477`.

**Submission deadline:** Friday 11:00 pm.

---

## 1. Decision summary

Pivot only as a **staged validation pilot with a hard gate**. Do not rewrite the final
report, demo or final results until the pilot passes.

The experiment is worth running because:

- S1 is significantly worse than S0 on travel and queue.
- S2 (the current hybrid) is S1 plus predictions, so it inherited the suspect
  `time_in_phase` feature.
- The project never tested the obvious cell: **S0 plus predictions**.
- DDQN is a smaller, second-order effect than the state-design question.

If S0P does not beat S0 under DQN, stop. S0P + DDQN is unlikely to rescue a state
that failed under DQN.

---

## 2. State naming

| Name | Contents | Inputs | Notes |
|---|---|---:|---|
| S0 | counts, queues, speeds, phase one-hot | 20 | current RL-only state |
| S1 | S0 + raw `time_in_phase` | 21 | existing ablation |
| S0P | S0 + four SL-predicted approach counts | 24 | new clean prediction state |
| S1P | S1 + four SL-predicted approach counts | 25 | current S2, renamed |

Rules:

- Make `S1P` the canonical 25-value state. `S2` is only a legacy input alias.
- Translate the alias at the boundary:

  ```python
  STATE_ALIASES = {"S2": "S1P"}

  def canonical_state(state: str) -> str:
      key = state.upper()
      return STATE_ALIASES.get(key, key)
  ```

- Canonicalise in `observation_size`, `Observation.as_vector`,
  `DQNAgent.__init__` and `HybridDQNAgent.load`.
- New checkpoints save `state: S1P`; old checkpoints whose metadata says
  `state: S2` still load and are normalised to `S1P`.
- Do **not** show `S2` in the UI; display `S1 + predictions`.
- Display names: `S0`, `S1`, `S0 + predictions`, `S1 + predictions`.
- The predictor still uses `time_in_phase` internally to build its F4 features.
  S0P removes the raw time scalar only from the RL policy input.
- Safety guards (`min_green`, `min_hold`, `max_red`) still read
  `observation.time_in_phase`; S0P does not lose those constraints.

---

## 3. Phase 0 — protect the current submission

Before any code change:

1. Tag the current clean baseline:

   ```powershell
   git tag submission-baseline-a5c6477 a5c6477
   ```

2. Keep `main` untouched.
3. Do all pivot work on `pivot/s0p-ddqn-hybrid`.
4. If the pilot fails, keep the current report, demo and final results unchanged.
5. Do not delete the current final checkpoints or result snapshots.

The current final table remains the fallback:

- fixed: 23.3246 / 487.5119 / 132.8920 / 1,975.2
- actuated: 17.1227 / 358.9885 / 119.2726 / 1,996.0
- RL-only DQN S0: 16.4719 / 345.6304 / 117.2191 / 1,995.3
- hybrid DQN S2: 17.3879 / 360.1242 / 120.5465 / 1,994.0

---

## 4. Phase 1 — code and tests only

Estimated: a few hours. Commit and freeze before any training.

### 4.1 `src/reinforcement/environment.py`

- Add `S0P: 24` to `STATE_SIZES`.
- Add an `as_vector` branch for `S0P`:
  - base vector (counts, queues, speeds, phase one-hot);
  - plus four predictions;
  - require predictions and the correct length.
- Make `S1P` canonical and keep `S2` as an input alias:
  - add `STATE_ALIASES = {"S2": "S1P"}` and `canonical_state()`;
  - `STATE_SIZES` has `S1P: 25`, not a separate `S2` entry;
  - `observation_size()` and `Observation.as_vector()` canonicalise first, so
    `as_vector("S2")` and `as_vector("S1P")` return the same 25 values;
  - the `S1P` branch is the old S2 vector: S1 plus four predictions.
- Update docstrings and state validation.
- Do not remove the `S2` parsing path until the pivot gate has passed and all
  old checkpoints are no longer needed.

### 4.2 `src/reinforcement/dqn.py`

- Add `S0P` and `S1P` to `SUPPORTED_STATES`; keep `S2` as an accepted alias.
- `DQNAgent.__init__` stores the canonical state, so
  `DQNAgent(state="S2").state == "S1P"`.
- Replace the hardcoded `if self.state == "S2"` prediction branch with a
  prediction-state set containing `S0P` and `S1P` (and `S2` if it still reaches
  the encoder before canonicalisation).
- Keep action guards unchanged.
- Confirm `DoubleDQNAgent` still only changes the training target.

### 4.3 `src/reinforcement/hybrid.py`

- Parameterise the hybrid state instead of hardcoding `params["state"] = "S2"`.
- Preserve the existing `HybridDQNAgent` behaviour for old S2 checkpoints.
- In `load()`, canonicalise checkpoint metadata before validation, so an old
  `state: S2` checkpoint becomes `S1P` in memory.
- In `save()`, write the canonical `S1P` state for new checkpoints.
- Add:
  - `HybridS0PDQNAgent` — S0P with the DQN target.
  - `HybridS0PDoubleDQNAgent` — S0P with `double = True`.
  - `HybridS1PDoubleDQNAgent` — old S2 plus the Double DQN target.
- Reuse the existing predictor loading, history, `_predict`, save and load paths.
- Keep `S2` as a legacy alias for loading the old baseline only.

### 4.4 `src/reinforcement/agents.py`

Register the new agent names:

- `hybrid_dqn_s0p`
- `hybrid_double_dqn_s0p`
- `hybrid_double_dqn_s1p`

Do not rename existing registrations.

### 4.5 `configs/rl_agents.yaml`

Add blocks using the existing hybrid recipe:

```yaml
hybrid_dqn_s0p:
  state: S0P
  predictor_path: models/sl/F4/xgboost/predictor.joblib
  hidden_sizes: [128, 128]
  # same epsilon, replay, batch, target-update and guard values

hybrid_double_dqn_s0p:
  state: S0P
  double: true
  # same remaining recipe

hybrid_double_dqn_s1p:
  state: S1P
  double: true
  # same remaining recipe
```

Verify the actual config schema before editing; do not duplicate keys already
defined by a shared default.

### 4.6 Tests

Add or extend:

- `tests/test_environment.py`
  - S0P vector has 24 values.
  - S0P equals S0 followed by the four predictions.
  - S0P excludes `time_in_phase`.
  - missing or wrong-length predictions raise.
  - `as_vector("S2") == as_vector("S1P")` and both have 25 values.
- `tests/test_dqn.py`
  - S0P encode passes predictions into the vector.
  - `DQNAgent(state="S2").state == "S1P"`.
  - unsupported states still raise.
- `tests/test_hybrid.py`
  - S0P hybrid loads and validates the predictor.
  - save/load round-trip preserves state and predictor.
  - a new save writes `state: S1P`, not `S2`.
  - old S2 checkpoint still loads through the legacy path.
  - `HybridS0PDoubleDQNAgent` sets `double = True`.
- Agent registry test
  - new factories create the expected class and state.
- CLI smoke test
  - training and evaluation parsers accept the new agent names.

### 4.7 Phase 1 acceptance

- `pytest -q` passes.
- No existing checkpoint or agent behaviour breaks.
- Old `S2` checkpoints load and are normalised to `S1P`.
- New checkpoints save `state: S1P`.
- No training has started.
- Commit, for example:

  ```text
  Add S0P state and Double DQN hybrid agents
  ```

---

## 4a. Teammate quickstart

This is the hand-off for the three training workers. Work only from
`pivot/s0p-ddqn-hybrid`; do not work from `main`, and do not rewrite the
reports, demo or final config during the pilot.

### 4a.1 Get the branch

```powershell
git clone https://github.com/Victor0530/Hybrid-ML-Traffic-Signal-Optimization.git
cd "Hybrid-ML-Traffic-Signal-Optimization"
git fetch origin
git switch --track origin/pivot/s0p-ddqn-hybrid
git branch --show-current
git log --oneline -3
```

The branch must be `pivot/s0p-ddqn-hybrid`, and the log must include:

```text
6e33628 Name pilot output directories
2f9135f Implement S0P state and hybrid agent variants
b60ff33 Add S0P hybrid pivot plan
```

If the repository already exists:

```powershell
git fetch origin
git switch pivot/s0p-ddqn-hybrid
git pull
```

Do not merge `main` into the pilot branch.

### 4a.2 Environment and predictor

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On Windows, install SUMO separately; the `eclipse-sumo` package in
`requirements.txt` is Linux-only. Use the same SUMO version on every worker,
preferably 1.28.0.

Copy the gitignored predictor:

```text
models/sl/F4/xgboost/predictor.joblib
```

It is about 0.31 MB and is required by all three hybrid agents.

### 4a.3 Preflight

```powershell
sumo --version
python -c "import traci, sumolib; print('SUMO packages OK')"
python -m pytest tests\test_hybrid_agent.py tests\test_dqn.py tests\test_reinforcement_contract.py -q
python -c "from src.reinforcement.agents import available_agents; print(available_agents())"
```

The agent list must include:

```text
hybrid_dqn_s0p
hybrid_double_dqn_s0p
hybrid_double_dqn_s1p
```

Run one short smoke test before a full run:

```powershell
python -m src.reinforcement.train `
  --agent hybrid_dqn_s0p `
  --scenario medium `
  --seed 42 `
  --episodes 1 `
  --duration 300 `
  --save-dir models/rl/_smoke `
  --output-dir results/rl/state_pilot/smoke
```

If it writes a checkpoint, delete `models/rl/_smoke` and continue.

### 4a.4 Worker split

| Worker | Agent | Training seeds |
|---|---|---|
| A | `hybrid_dqn_s0p` | 42, 542, 1042 |
| B | `hybrid_double_dqn_s0p` | 42, 542, 1042 |
| C | `hybrid_double_dqn_s1p` | 42, 542, 1042 |

If only two workers are available, run A and B and skip C. One worker = one
machine; do not run three SUMO jobs on one laptop.

### 4a.5 Train

```powershell
$agent = "hybrid_dqn_s0p"   # change for B/C

foreach ($seed in 42, 542, 1042) {
    python -m src.reinforcement.train `
        --agent $agent `
        --scenario medium `
        --seed $seed `
        --episodes 200 `
        --duration 3600 `
        --save-dir models/rl `
        --output-dir results/rl/state_pilot/train
}
```

Checkpoints:

```text
models/rl/<agent>/medium_seed42/
models/rl/<agent>/medium_seed542/
models/rl/<agent>/medium_seed1042/
```

Each hybrid checkpoint directory contains `checkpoint.pt` and
`predictor.joblib`.

### 4a.6 Evaluate

```powershell
foreach ($seed in 42, 542, 1042) {
    python -m src.reinforcement.evaluate `
        --agent $agent `
        --checkpoint "models/rl/$agent/medium_seed$seed" `
        --scenarios low medium high uneven changing `
        --seeds 42 43 44 45 `
        --duration 3600 `
        --output-dir "results/rl/state_pilot/eval/$agent/seed$seed"
}
```

This is 20 validation cells per checkpoint and 60 episodes per model across the
three training seeds.

### 4a.7 Send back

Zip and send:

```text
models/rl/<agent>/medium_seed42|542|1042/
results/rl/state_pilot/train/<agent>/
results/rl/state_pilot/eval/<agent>/
```

Preserve the seed directories. Include `checkpoint.pt` and
`predictor.joblib` from every hybrid checkpoint directory.

Do not commit `models/` or `results/`.

### 4a.8 Guardrails

- Same commit, predictor and SUMO version on every worker.
- Training seeds: `42, 542, 1042`; evaluation seeds: `42, 43, 44, 45`.
- Never use held-out seeds `6000–6003`.
- Do not edit reports, the demo or `configs/final.yaml` before the gate.
- Do not start Phase 4 or a fresh holdout until the Wednesday-noon gate passes.

---

## 5. Phase 2 — validation pilot

### 5.1 Models and purpose

Three new models × three seeds = nine training runs.

| Agent | State | Target | Purpose |
|---|---|---|---|
| `hybrid_dqn_s0p` | S0P | DQN | Clean S0 + prediction test; highest priority |
| `hybrid_double_dqn_s0p` | S0P | Double DQN | Does DDQN add anything on the better state? |
| `hybrid_double_dqn_s1p` | S1P | Double DQN | Control: does DDQN fix the old hybrid? |

Existing baselines, no retraining required:

- DQN S0 RL-only.
- Double DQN S0 RL-only.
- DQN S1.
- Hybrid DQN S2 (current hybrid).

Training seeds: `42`, `542`, `1042`.

Never use held-out seeds `6000–6003`.

### 5.2 Training

Use the existing training entry point; verify exact flags with `--help` before
launching.

```powershell
python -m src.reinforcement.train `
  --agent hybrid_dqn_s0p `
  --scenario medium `
  --seed 42 `
  --episodes 200 `
  --duration 3600 `
  --save-dir models/rl
```

Repeat for each agent and seed. Write logs and checkpoints under a clearly named
pivot directory, not over the current selected models.

Cost estimate:

- one agent, three seeds: roughly 5–7 hours;
- nine runs total;
- one laptop will not run nine SUMO jobs efficiently;
- distribute by model across teammates, or run two to three concurrent jobs;
- parallel wall-clock is roughly 6–8 hours if three machines are available.

### 5.3 Validation

Evaluate each checkpoint on the standard validation grid:

- scenarios: `low`, `medium`, `high`, `uneven`, `changing`
- seeds: `42`, `43`, `44`, `45`
- 20 cells per checkpoint
- 60 episodes per model across three training seeds

```powershell
python -m src.reinforcement.evaluate `
  --agent hybrid_dqn_s0p `
  --checkpoint <checkpoint-directory> `
  --scenarios low medium high uneven changing `
  --seeds 42 43 44 45 `
  --duration 3600 `
  --output-dir results/rl/state_pilot/eval/hybrid_dqn_s0p
```

Pilot artifacts use one root, `results/rl/state_pilot/`: `train/` for training
logs, `eval/<agent>/` for per-seed evaluations, and `gate/` for the aggregated
gate output. This keeps pilot evidence separate from the final results.

Aggregate the three seed means exactly as the existing RL validation table does.
Do not compare a single lucky seed.

---

## 6. Phase 3 — hard gate

Gate time: **Wednesday noon**.

Predefine the decision before seeing results.

### 6.1 Primary test

`hybrid_dqn_s0p` versus DQN S0 on **travel time**.

Pass only if:

- S0P has the lower mean travel time;
- the paired 95% CI excludes zero;
- S0P wins on a majority of the 20 cells (target at least 12/20);
- queue and waiting are not materially worse.

Suggested material-regression guard:

- queue no worse than +0.5 vehicles;
- waiting no worse than +5 seconds;
- no statistically significant harm on either.

### 6.2 DDQN test

Use `hybrid_double_dqn_s0p` only if it beats `hybrid_dqn_s0p` under the same
paired rule:

- lower travel mean;
- paired 95% CI excludes zero;
- wins a majority of cells.

If DDQN does not beat DQN on S0P, keep the simpler S0P DQN.

### 6.3 Control test

Compare `hybrid_double_dqn_s1p` with the existing Hybrid DQN S2.

- If DDQN does not improve the old hybrid either, the DDQN route is not
  promising.
- This is a diagnostic, not a selection path.

### 6.4 Stop rule

Stop the pivot if `hybrid_dqn_s0p` does not beat DQN S0.

Do not promote S0P DDQN on the hope that it rescues a state that failed under
DQN. That would be an unprespecified multiple-comparison decision.

If the gate fails:

- keep the current final models and results;
- add S0P as a limitation/future-work note only;
- do not rewrite the demo or reports around a losing model.

---

## 7. Phase 4 — only if the gate passes

1. Freeze exactly one new hybrid model. No further model shopping.
2. Choose one fresh held-out seed set: `7000–7003`.
3. If the new hybrid uses DDQN, use **Double DQN S0** as the RL-only comparator,
   not DQN S0. The comparison must be target-rule-matched.
4. Rerun all four controllers on the fresh held-out set:
   fixed, actuated, RL-only, new hybrid.
5. Update:
   - `configs/final.yaml` controller names, states and checkpoint paths;
   - `results/final/final_summary.csv`, paired comparisons and figures;
   - demo checkpoints, replays, official table and negative-result callout;
   - `demo/assets/MANIFEST.json`;
   - README, assignment report, technical report, abstract and conclusion.
6. Run the full hermetic suite, integration suite, demo tests, manifest check,
   link/UTF-8 checks and a browser smoke test.
7. Freeze Thursday night; final verification Friday; submit by 11:00 pm.
8. After all new artifacts use `S1P`, remove the `S2` alias from new code
   paths, or keep it only in the legacy checkpoint loader. If the pilot fails,
   do not merge the alias into `main`; the branch remains an experimental
   record.

The new holdout is a **confirmation set**, not another selection round. If the
new model loses there, report it honestly. Do not try another holdout until it
wins.

---

## 8. Timeline

| When | Work |
|---|---|
| Monday night | Phase 0 tag, branch, S0P/DDQN code and tests, commit |
| Tuesday | Launch nine training runs; validate as checkpoints finish |
| Wednesday noon | Hard gate; stop or proceed |
| Wednesday afternoon | If pass: freeze model and run fresh held-out |
| Thursday | Update final results, demo assets, reports; full validation |
| Friday | Final checks and submission by 11:00 pm |

If the gate fails on Wednesday, the current submission is already intact.

---

## 9. Risks and guardrails

- **S0P may not help.** The S1 result is suggestive, not proof that removing
  `time_in_phase` recovers the loss.
- **DDQN is second-order.** Its validation gain over DQN S0 is about 0.6 s
  travel, compared with the ~3.6 s S1 penalty.
- **Parallel SUMO is CPU-bound.** Nine simultaneous jobs on one laptop will
  thrash. Distribute across machines or run two to three at a time.
- **New holdout adds multiple-comparison risk.** Use one fresh set only, and
  disclose that it is a second holdout.
- **Do not reuse `6000–6003`.** They are consumed.
- **Do not rewrite reports before the gate.** The current report must remain
  submittable if the pilot fails.
- **Do not change S2 in place.** Keep legacy checkpoints and configs loadable.

---

## 10. Deliverables if the pivot passes

- S0P/S1P state implementation and tests.
- One selected hybrid checkpoint and three-seed validation evidence.
- Matched RL-only comparator if DDQN is used.
- Fresh held-out final table and paired statistics.
- Updated demo with the new controller and replays.
- Updated README, assignment report and technical report.
- A short limitations note explaining the design iteration and the second
  holdout.

If the pivot fails, the only deliverable from this branch is the S0P
implementation and a documented negative/limitation result; the current final
submission remains unchanged.
