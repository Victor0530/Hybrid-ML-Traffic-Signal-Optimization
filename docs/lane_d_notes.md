# Lane D notes — DQN and Double DQN

Branch `lane-d` (from tag `contract-v2`) · owner lane: RL agents, baselines,
review and integration. Test split is not involved.

## 1. Deliverables

| Item | Path |
|---|---|
| DQN and Double DQN agents | `src/reinforcement/dqn.py` |
| Registration lines | `src/reinforcement/agents.py` (appended) |
| Per-agent configuration | `configs/rl_agents.yaml` (`dqn:`, `double_dqn:`) |
| Unit tests | `tests/test_dqn.py` |
| Fixed-time baseline | `results/rl/fixed/eval_20261125T025157Z.{csv,json}` (gitignored) |
| DQN evaluation | `results/rl/dqn/eval_20261125T035910Z.{csv,json}` (gitignored) |
| Double DQN evaluation | `results/rl/double_dqn/eval_20261125T040145Z.{csv,json}` (gitignored) |
| This note | `docs/lane_d_notes.md` |

Shared/frozen files were not edited: `src/reinforcement/environment.py`,
`src/reinforcement/evaluate.py`, `src/reinforcement/train.py` and
`configs/rl.yaml` are untouched.

## 2. Fixed-time baseline (required first command)

```powershell
python -m src.reinforcement.evaluate --agent fixed
```

Default evaluation grid: scenarios `low, medium, high, uneven, changing` ×
seeds `42, 43, 44, 45`; one 3,600 s episode per cell (20 runs). Mean ± sample
standard deviation:

| Scenario | Mean queue | Mean waiting (s) | Throughput (veh/h) |
|---|---:|---:|---:|
| low | 6.551 ± 0.084 | 130.297 ± 2.289 | 1170.0 ± 2.2 |
| medium | 13.770 ± 0.160 | 275.002 ± 4.544 | 2331.3 ± 1.7 |
| high | 17.609 ± 0.216 | 360.481 ± 3.719 | 2718.0 ± 2.2 |
| uneven | 29.222 ± 1.010 | 577.846 ± 39.384 | 1774.8 ± 3.0 |
| changing | 19.211 ± 0.450 | 416.585 ± 12.537 | 1961.8 ± 1.7 |
| **all 20** | **17.273 ± 7.607** | **352.042 ± 153.308** | **1991.2 ± 536.3** |

Total reward (all 20 runs): −12,594.465 ± 5,498.078. This run is the
reference for every RL comparison below.

## 3. Agent design

### 3.1 Online learning inside `act`

The shared harness only calls `agent.act(observation)`; it never passes the
reward or next state back. Like lane A's tabular agent, DQN therefore learns
inside `act`: it encodes the new observation, recomputes the contract reward
`r = -(alpha * total_queue + beta * total_waiting)`, stores
`(s, a, r, s', done=False)` and takes one gradient step before choosing the
next action. The last transition of an episode has no following `act` call
and is dropped by `reset()`; episodes truncate rather than terminate, so no
transition is marked terminal.

### 3.2 State and actions

- State `S1` from the frozen observation contract: four approach counts,
  queues and speeds, phase one-hot, and time in phase (21 values). `S2`
  needs four SL predictions and is reserved for M5; it is rejected at
  construction.
- Actions are green phase numbers. Both agents use `allowed_phases: [0, 4]`,
  i.e. hold or switch between the two through greens. This avoids spending
  12 s of clearance on a protected-left phase that serves little traffic in
  these scenarios. The environment still runs the native protected-left
  flush when switching axes.
- `min_hold: 30` keeps an allowed green for at least 30 s; `max_red: 120`
  forces a switch once the waiting axis has been red for 120 s. Both are
  agent-side green-duration constraints, not reward changes. They mirror the
  lane A tuning so the DQN/Q-learning comparison is not dominated by phase
  chatter or one-axis starvation. `min_green` (5 s) and `max_green` (60 s)
  remain enforced by the frozen environment.

### 3.3 Network and update rule

- Online and target MLPs: `21 -> 128 -> 128 -> 2`, ReLU; one output per
  allowed action.
- Replay buffer 10,000 transitions; uniform batches of 64; Adam with learning
  rate 0.001; Huber loss; gradient norm clipped at 10.
- Target network copied from the online network every 500 gradient updates.
- DQN target: `y = r + gamma * max_a' Q_target(s', a')`.
- Double DQN target: `a* = argmax_a' Q_online(s', a*)`, then
  `y = r + gamma * Q_target(s', a*)`. No extra hyper-parameter is introduced.
- `gamma = 0.95`. Epsilon is 1.0 at the start and decays multiplicatively by
  0.98 once per episode to a floor of 0.05. Per-step decay would collapse
  exploration within the first episode (240 decisions).
- Evaluation forces `explore=False` and `epsilon=0`; in that mode no
  transitions are stored and no gradients are taken.

### 3.4 Checkpoints

`save(directory)` writes `checkpoint.pt` containing online/target weights,
optimiser state, the agent configuration, epsilon and counters.
`load(file_or_directory)` reconstructs the same class (`DQNAgent` or
`DoubleDQNAgent`) from that file. Checkpoints live under `models/rl/` and are
gitignored, as required.

## 4. Reproduce

```powershell
# Train both agents on the default medium scenario, seed 42
python -m src.reinforcement.train --agent dqn --scenario medium --seed 42 --episodes 200 --duration 3600
python -m src.reinforcement.train --agent double_dqn --scenario medium --seed 42 --episodes 200 --duration 3600

# Greedy evaluation on the full default grid (5 scenarios x seeds 42-45)
python -m src.reinforcement.evaluate --agent dqn --checkpoint models/rl/dqn/medium_seed42
python -m src.reinforcement.evaluate --agent double_dqn --checkpoint models/rl/double_dqn/medium_seed42

# Baseline
python -m src.reinforcement.evaluate --agent fixed
```

Training takes roughly 40 minutes per agent when both run concurrently on
this CPU-only machine (about 12–13 s per 3,600 s episode); each full
20-cell evaluation takes roughly 1.5–2 minutes. Use the repository virtual
environment (`.venv\Scripts\python.exe` on Windows), which has torch
2.15.0+cpu and SUMO 1.28.0.

## 5. Results

### 5.1 Training

Both agents were trained on `medium`, seed 42, for 200 episodes of 3,600 s
(240 decisions per episode). Training logs are in
`results/rl/dqn/train_medium_seed42_20261125T030318Z.{csv,json}` and
`results/rl/double_dqn/train_medium_seed42_20261125T030318Z.{csv,json}`.

DQN's training-episode mean queue fell from 18.13 at episode 1 to 12.41 at
episode 140 and 12.56 at episode 200; episode reward improved from −16,379.5
to −8,147.0. Double DQN reached a queue of 12.37 at episode 140 and 12.46 at
episode 200 (reward −8,175.9). The two curves are nearly identical for the
first ~50 episodes and then separate slightly. Both reach the epsilon floor
of 0.05 around episode 150, and the curve is effectively flat after episode
140.

### 5.2 Greedy evaluation — DQN

Checkpoint `models/rl/dqn/medium_seed42`, evaluated over the full default
grid (5 scenarios × 4 seeds, one 3,600 s episode per cell):

| Scenario | Mean queue | Mean waiting (s) | Throughput (veh/h) |
|---|---:|---:|---:|
| low | 4.953 ± 0.092 | 75.42 ± 1.74 | 1170.2 ± 1.7 |
| medium | 12.361 ± 0.127 | 209.18 ± 3.14 | 2334.8 ± 2.2 |
| high | 16.349 ± 0.601 | 298.94 ± 16.12 | 2719.5 ± 2.1 |
| uneven | 19.720 ± 0.347 | 395.30 ± 6.84 | 1827.8 ± 0.5 |
| changing | 17.718 ± 0.412 | 357.11 ± 11.92 | 1963.5 ± 1.3 |
| **all 20** | **14.220 ± 5.368** | **267.19 ± 117.87** | **2003.2 ± 533.0** |

All-run travel time is 114.87 ± 14.02 s and total reward is
−9,825.4 ± 4,110.9. Against the fixed-time baseline this is −17.7% queue,
−24.1% waiting, −3.6% travel time and +0.6% throughput; reward is 22.0% less
negative. All 20 scenario/seed cells improve both queue and waiting.

### 5.3 Greedy evaluation — Double DQN

Checkpoint `models/rl/double_dqn/medium_seed42`, same grid:

| Scenario | Mean queue | Mean waiting (s) | Throughput (veh/h) |
|---|---:|---:|---:|
| low | 5.020 ± 0.053 | 76.79 ± 0.70 | 1170.0 ± 2.9 |
| medium | 12.361 ± 0.127 | 209.18 ± 3.14 | 2334.8 ± 2.2 |
| high | 16.349 ± 0.601 | 298.94 ± 16.12 | 2719.5 ± 2.1 |
| uneven | 23.658 ± 0.701 | 468.62 ± 24.39 | 1813.2 ± 2.2 |
| changing | 17.718 ± 0.412 | 357.11 ± 11.92 | 1963.5 ± 1.3 |
| **all 20** | **15.021 ± 6.350** | **282.13 ± 136.82** | **2000.2 ± 534.1** |

All-run travel time is 117.82 ± 19.16 s and total reward is
−10,376.1 ± 4,802.1. Against fixed time this is −13.0% queue, −19.9%
waiting, −1.1% travel time and +0.5% throughput; reward is 17.6% less
negative. All 20 cells improve queue and waiting. The Double DQN checkpoint
is identical to DQN on medium, high and changing, slightly worse on low, and
materially worse on uneven (queue 23.66 vs 19.72; waiting 468.6 vs 395.3).

### 5.4 Combined comparison

Mean ± sample standard deviation over the same 20 runs:

| Agent | Queue | Waiting (s) | Throughput (veh/h) | Travel time (s) | Reward |
|---|---:|---:|---:|---:|---:|
| Fixed time | 17.273 ± 7.607 | 352.04 ± 153.31 | 1991.2 ± 536.3 | 119.14 ± 21.93 | −12,594.5 ± 5,498.1 |
| DQN | 14.220 ± 5.368 | 267.19 ± 117.87 | 2003.2 ± 533.0 | 114.87 ± 14.02 | −9,825.4 ± 4,110.9 |
| Double DQN | 15.021 ± 6.350 | 282.13 ± 136.82 | 2000.2 ± 534.1 | 117.82 ± 19.16 | −10,376.1 ± 4,802.1 |

## 6. Interpretation

Both learned policies beat fixed time on every evaluated cell for queue and
waiting, and both reduce mean travel time while throughput stays essentially
flat. The flat throughput is expected: all scenarios eventually serve their
demand, so the signal plan changes delay rather than the number of arrivals.
The fixed 90 s plan over-serves the light scenarios and allocates green
poorly under uneven demand. DQN cuts the all-run queue by 17.7% and waiting
by 24.1% (travel time −3.6%); Double DQN cuts them by 13.0% and 19.9%
(travel time −1.1%). The largest gains are under `uneven` (DQN queue −32.5%,
waiting −31.6%) and `low` (queue −24.4%, waiting −42.1%), which is consistent
with adaptive axis allocation and gapping out when the side street is empty.
`high` is closest to capacity and shows the smallest gain (queue −7.2%,
waiting −17.1%).

DQN is the stronger of the two checkpoints: all-run queue and waiting are
5.6% lower than Double DQN, with identical results on medium, high and
changing and a small advantage on low. Almost the whole difference comes
from `uneven`. Although Double DQN's final *training* queue was marginally
lower (12.46 vs 12.56), that did not transfer to the full evaluation grid.
With only two discrete actions, a 10k replay buffer and one training seed,
the Double DQN correction has little room to help; the result is best read
as "no benefit at this scale", not as evidence that Double DQN is generally
worse. For the lane hand-back, the DQN checkpoint is the preferred
single-seed representative; Double DQN remains the documented comparison.

Against lane A's tuned tabular Q-learning (`relative_hold30_red120`, all-run
queue 15.2 and waiting 324 s on the same grid), DQN is better on both
all-run metrics and on four of the five scenario queue means; Q-learning is
slightly better only on `changing` (17.2 vs 17.7 queue). Lane A used three
training seeds and 400 × 900 s episodes, while this DQN used one seed and
200 × 3,600 s episodes, so this is a promising result rather than a
controlled algorithm comparison. The shared action abstraction
(`[0, 4]`, `min_hold: 30`, `max_red: 120`) means the policies are compared
under the same green-duration constraints.

The main limitation is that only one training seed was run. The per-cell
standard deviations above measure SUMO seed noise under a fixed checkpoint,
not training variance; a multi-seed DQN study is needed before claiming a
robust advantage over Q-learning. A second question is how much of the gain
a classical responsive controller would capture. The deferred actuated
baseline is the right next comparison: if queue-actuated control closes most
of the gap to DQN, the case for RL is weaker than the fixed-time comparison
alone suggests.

## 7. Assumptions, deviations and limitations

1. **Actuated baseline deferred.** The contract lists fixed-time and actuated
   baselines. No actuated controller or detectors exist in the frozen repo,
   and adding them would require a shared-file change while the other lanes
   are still active. The fixed-time baseline is complete; a queue-actuated
   SUMO baseline is planned for the owner/integration phase and will be
   recorded here and in the contract addendum. This is a known deviation from
   the "fixed-time/actuated baseline" wording, not a silently dropped result.
2. **Learning inside `act`.** This is forced by the harness interface: the
   trainer does not expose the transition. The reward is recomputed from the
   next observation using the frozen formula; the environment's own reward
   field is not available to the agent.
3. **Action abstraction shared with lane A.** `allowed_phases: [0, 4]`,
   `min_hold: 30` and `max_red: 120` are lane A's selected design choices.
   Applying them to DQN keeps the comparison about the learning algorithm
   (function approximation vs a Q-table) rather than about action masks and
   clearance waste. DQN is still standard DQN/Double DQN; no target-rule or
   reward change was made.
4. **One training seed** (42) is used for the hand-back runs. Lane A reports
   three training seeds; multi-seed DQN training and S0/S1 ablation are
   natural follow-ups during integration, not blockers for the module and
   baseline deliverables.
5. **Training scenario is medium only**, matching the shared harness and lane
   A. Evaluation covers all five demand scenarios, including distribution
   shift (`high`, `uneven`, `changing`).
6. **Results and models are gitignored**, so the JSON/CSV/checkpoint files
   are hand-back artifacts rather than committed files. The commands above
   regenerate them deterministically.

## 8. Verification

```powershell
python -m pytest -q
```

`83 passed` on branch `lane-d`: the 61 contract-v2 tests plus 22 DQN tests in
`tests/test_dqn.py`. The DQN tests cover registration, S0/S1 encodings, S2
rejection, reward and action validation, replay/learning, min-hold and
max-red guards, epsilon decay, greedy evaluation, Double DQN target
arithmetic, target synchronisation and checkpoint round-trips.

## 9. Owner review and integration notes

Lane A (`origin/lane-a`) adds `q_learning.py`, its registration, a
`q_learning:` block, analysis tools and tests. Lane C (`origin/lane-c`)
changes `configs/sl.yaml` and adds `docs/lane_c_notes.md`. Lane B
(`origin/lane-b`) is present remotely and adds SL evaluation/notes.
Expected integration conflicts are therefore confined to `agents.py`,
`configs/rl_agents.yaml` and `configs/sl.yaml`; frozen RL modules were not
touched by Lane D. Review and merge are the remaining owner duties after the
lane hand-back.
