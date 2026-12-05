# Lane D notes — DQN and Double DQN

> **Historical record.** These notes describe the lane's work before the SIM-1
> change to per-seed Poisson demand. Current RL results are in
> `docs/m4_rl_final.md` and the final comparison in `docs/final_report.md`.
>
> **Final selections (current).** The final RL-only checkpoint is
> `models/rl/final_rl_only` (DQN S0, training seed 1042); the final hybrid
> checkpoint is `models/rl/hybrid/hybrid_dqn/medium_seed1042` (S2). The reserved
> final test seeds are **6000–6003**. The numbers below are historical working
> notes, not the final reported values.

Branch `lane-d` (from tag `contract-v2`) · owner lane: RL agents, baselines,
review and integration. The validation/test split is defined in §4.1.

## 1. Deliverables

| Item | Path |
|---|---|
| DQN and Double DQN agents | `src/reinforcement/dqn.py` |
| Registration lines | `src/reinforcement/agents.py` (appended) |
| Per-agent configuration | `configs/rl_agents.yaml` (`dqn:`, `double_dqn:`) |
| Unit tests | `tests/test_dqn.py` |
| Fixed-time baseline | `results/rl/fixed/eval_20261125T025157Z.{csv,json}` (gitignored) |
| DQN validation (three seeds) | `results/rl/dqn/eval_*.{csv,json}` (gitignored) |
| Double DQN validation (three seeds) | `results/rl/double_dqn/eval_*.{csv,json}` (gitignored) |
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
# Train both agents on medium for the three training-run seeds
foreach ($seed in 42, 542, 1042) {
    python -m src.reinforcement.train --agent dqn --scenario medium --seed $seed --episodes 200 --duration 3600
    python -m src.reinforcement.train --agent double_dqn --scenario medium --seed $seed --episodes 200 --duration 3600
}

# Greedy evaluation on the full validation grid (5 scenarios x seeds 42-45)
foreach ($seed in 42, 542, 1042) {
    python -m src.reinforcement.evaluate --agent dqn --checkpoint models/rl/dqn/medium_seed$seed
    python -m src.reinforcement.evaluate --agent double_dqn --checkpoint models/rl/double_dqn/medium_seed$seed
}

# Baseline
python -m src.reinforcement.evaluate --agent fixed
```

Each training run is 200 episodes of 3,600 s and takes roughly 40 minutes
per seed-pair when both agents run concurrently on this CPU-only machine
(about 12–13 s per 3,600 s episode). The three-seed study is therefore about
two hours if the seed-pairs are run one after another. Each full 20-cell
evaluation takes roughly 1.5–2 minutes. Use the repository virtual
environment (`.venv\Scripts\python.exe` on Windows), which has torch
2.15.0+cpu and SUMO 1.28.0.

### 4.1 Validation and test protocol

The default 5-scenario × 4-seed grid is the **validation** grid. It has already
been used to compare DQN and Double DQN, so it is not a clean final test set.
Results on this grid are reported as validation results.

The multi-seed follow-up uses training-run seeds `42`, `542` and `1042`. The
trainer adds `1000 + episode` to each run seed, so 200 episodes produce the
disjoint episode-seed windows:

| Training run seed | Episode seeds |
|---:|---:|
| 42 | 1042–1241 |
| 542 | 1542–1741 |
| 1042 | 2042–2241 |

These windows do not overlap the validation seeds `42–45`. Each checkpoint is
evaluated separately on the full validation grid; the report gives per-seed
means and the mean ± sample standard deviation across the three training
checkpoints. Evaluation rows from different checkpoints are not pooled as if
they were independent training samples.

**Final-test status (historical note):** this lane's validation results were
produced before the project-wide final test. The final test used the five
standard scenarios with seeds `5000–5003`, evaluated once after model freeze;
no new demand scenario was added. See `docs/final_report.md` for the final
comparison. The paragraph below records the original reservation rationale.

## 5. Results

### 5.1 Training

Both agents were trained on `medium` with three training-run seeds, `42`,
`542` and `1042`, for 200 episodes of 3,600 s (240 decisions per episode).
The run seed is a label: the trainer adds `1000 + episode`, so the actual
episode windows are `1042–1241`, `1542–1741` and `2042–2241`. Training logs
are in `results/rl/{dqn,double_dqn}/train_medium_seed{42,542,1042}_*.{csv,json}`
and checkpoints in `models/rl/{dqn,double_dqn}/medium_seed{42,542,1042}/`.

| Training seed | DQN final queue | DQN final reward | Double DQN final queue | Double DQN final reward |
|---:|---:|---:|---:|---:|
| 42 | 12.5625 | −8,147.0 | 12.4625 | −8,175.9 |
| 542 | 12.6875 | −8,298.1 | 12.6875 | −8,298.1 |
| 1042 | 12.7625 | −8,396.7 | 12.7625 | −8,396.7 |
| **mean ± std** | **12.671 ± 0.101** | **−8,280.6 ± 125.8** | **12.638 ± 0.156** | **−8,290.2 ± 110.6** |

DQN's training-episode mean queue fell from 18.13 at episode 1 to 12.56 at
episode 200 for seed 42, from 23.38 to 12.69 for seed 542, and from 20.59 to
12.76 for seed 1042. All runs reach the epsilon floor of 0.05 around episode
150 and are effectively flat after episode 140.

For seeds 542 and 1042 the Double DQN training curve is exactly identical to
DQN at every logged episode, including the final queue and reward. The
checkpoint hashes differ, so this is not a checkpoint-copy bug: the two
target rules produced different weights but did not change the selected
actions or traffic outcomes in those runs. Seed 42 is the exception, where
the curves separate after roughly episode 50. The evaluation below shows
that the weight differences can still produce different greedy actions on
unseen states, especially under `uneven` demand.

### 5.2 Greedy evaluation — DQN

Each of the three DQN checkpoints
(`models/rl/dqn/medium_seed{42,542,1042}`) was evaluated separately over the
full validation grid (5 scenarios × 4 seeds, one 3,600 s episode per cell).
The per-seed rows are checkpoint means over 20 runs; the final row is the
mean ± sample standard deviation across the three checkpoint means, not a
pooled 60-run standard deviation.

| Training seed | Queue | Waiting (s) | Throughput (veh/h) | Travel (s) | Reward |
|---:|---:|---:|---:|---:|---:|
| 42 | 14.220 | 267.188 | 2,003.15 | 114.872 | −9,825.37 |
| 542 | 14.679 | 270.559 | 2,000.35 | 117.292 | −10,016.27 |
| 1042 | 14.384 | 265.144 | 2,001.10 | 116.430 | −9,815.61 |
| **mean ± std** | **14.428 ± 0.232** | **267.631 ± 2.734** | **2,001.53 ± 1.45** | **116.198 ± 1.227** | **−9,885.75 ± 113.14** |

Mean ± sample standard deviation across the three training seeds, by scenario:

| Scenario | Queue | Waiting (s) | Throughput (veh/h) |
|---|---:|---:|---:|
| low | 4.850 ± 0.090 | 73.40 ± 1.75 | 1,171.4 ± 1.0 |
| medium | 12.407 ± 0.039 | 210.35 ± 1.02 | 2,333.6 ± 1.0 |
| high | 16.175 ± 0.151 | 293.07 ± 5.09 | 2,718.7 ± 0.7 |
| uneven | 21.320 ± 1.570 | 412.51 ± 20.14 | 1,820.7 ± 6.4 |
| changing | 17.386 ± 0.287 | 348.82 ± 7.17 | 1,963.3 ± 0.1 |

Against the fixed-time baseline, the three-seed DQN mean is −16.5% queue,
−24.0% waiting, −2.5% travel time and +0.5% throughput; reward is 21.5% less
negative. Every scenario mean improves on fixed time for queue and waiting.
The largest training-seed variance is under `uneven` (queue ±1.57, waiting
±20.1); the other four scenarios are stable, with queue standard deviations
between 0.04 and 0.29.

### 5.3 Greedy evaluation — Double DQN

The three Double DQN checkpoints were evaluated on the same validation grid:

| Training seed | Queue | Waiting (s) | Throughput (veh/h) | Travel (s) | Reward |
|---:|---:|---:|---:|---:|---:|
| 42 | 15.021 | 282.127 | 2,000.20 | 117.817 | −10,376.14 |
| 542 | 14.304 | 263.966 | 2,001.50 | 116.009 | −9,768.04 |
| 1042 | 14.321 | 264.280 | 2,001.30 | 116.086 | −9,779.77 |
| **mean ± std** | **14.549 ± 0.409** | **270.124 ± 10.396** | **2,001.00 ± 0.70** | **116.638 ± 1.022** | **−9,974.65 ± 347.75** |

Double DQN matches DQN exactly on `medium`, `high` and `changing` at every
training seed. It differs only on `low` (seed 42: queue 5.020 vs 4.953) and
`uneven` (seed 42: 23.658 vs 19.720; seed 542: 20.982 vs 22.857; seed 1042:
21.070 vs 21.384). Averaged across seeds, Double DQN is slightly worse on
`low` and `uneven`, and therefore slightly worse all-run:

| Scenario | DQN queue | Double DQN queue | DQN waiting (s) | Double DQN waiting (s) |
|---|---:|---:|---:|---:|
| low | 4.850 ± 0.090 | 4.872 ± 0.128 | 73.40 ± 1.75 | 73.85 ± 2.54 |
| uneven | 21.320 ± 1.570 | 21.903 ± 1.520 | 412.51 ± 20.14 | 424.52 ± 38.20 |

Against fixed time, the three-seed Double DQN mean is −15.8% queue, −23.3%
waiting, −2.1% travel time and +0.5% throughput; reward is 20.8% less
negative. Every scenario mean still improves on fixed time for queue and
waiting.

### 5.4 Combined comparison

| Agent | Queue | Waiting (s) | Throughput (veh/h) | Travel time (s) | Reward |
|---|---:|---:|---:|---:|---:|
| Fixed time | 17.273 ± 7.607 | 352.04 ± 153.31 | 1,991.2 ± 536.3 | 119.14 ± 21.93 | −12,594.5 ± 5,498.1 |
| DQN (3 seeds) | 14.428 ± 0.232 | 267.63 ± 2.73 | 2,001.5 ± 1.4 | 116.20 ± 1.23 | −9,885.8 ± 113.1 |
| Double DQN (3 seeds) | 14.549 ± 0.409 | 270.12 ± 10.40 | 2,001.0 ± 0.7 | 116.64 ± 1.02 | −9,974.6 ± 347.8 |

The fixed-time row's ± is SUMO-seed noise over 20 runs. The DQN and Double
DQN rows are mean ± sample standard deviation across the three checkpoint
means; each checkpoint was evaluated on all 20 validation cells.

Paired Double DQN − DQN differences (negative is better for queue and
waiting; positive is better for reward):

| Training seed | Δ queue | Δ waiting (s) | Δ reward |
|---:|---:|---:|---:|
| 42 | +0.801 | +14.94 | −550.77 |
| 542 | −0.375 | −6.59 | +248.24 |
| 1042 | −0.063 | −0.86 | +35.84 |
| **mean** | **+0.121** | **+2.49** | **−88.90** |

The paired mean favors DQN slightly, but the sign changes by seed and the
differences are small relative to the training-seed spread. The seed-42
Double DQN run is the main outlier.

## 6. Interpretation

Both learned policies beat fixed time on every scenario mean for queue and
waiting, and both reduce mean travel time while throughput stays essentially
flat. The flat throughput is expected: all scenarios eventually serve their
demand, so the signal plan changes delay rather than the number of arrivals.
The fixed 90 s plan over-serves the light scenarios and allocates green
poorly under uneven demand.

The three-seed DQN mean cuts the all-run queue by 16.5% and waiting by 24.0%
(travel time −2.5%) relative to fixed time; Double DQN cuts them by 15.8% and
23.3% (travel time −2.1%). The largest DQN gains are under `uneven` (queue
−27.0%, waiting −28.6%) and `low` (queue −26.0%, waiting −43.7%), consistent
with adaptive axis allocation and gapping out when the side street is empty.
`high` is closest to capacity and shows the smallest gain (queue −8.1%,
waiting −18.7%). `medium` and `changing` improve by roughly 9–10% queue and
16–24% waiting.

The multi-seed spread is small for DQN: all-run queue 14.428 ± 0.232,
waiting 267.63 ± 2.73 s, reward −9,885.75 ± 113.14. Almost all of that
variation comes from `uneven` (queue ±1.57, waiting ±20.1); low, medium,
high and changing are stable. This is the expected hard case: the policy has
to choose between a heavily loaded major approach and a lightly loaded one,
and different training seeds learn slightly different switching thresholds.

Double DQN does not show a consistent benefit. Its three-seed mean is
slightly worse than DQN (queue +0.121, waiting +2.49 s, reward −88.9), but
the paired difference changes sign: seed 42 is 0.801 queue worse, while seeds
542 and 1042 are 0.375 and 0.063 better. The training curves for seeds 542
and 1042 are exactly identical to DQN, yet the evaluation differs on
`uneven`, so the target-rule change alters weights without producing a
systematic policy improvement. With two discrete actions, a 10k replay buffer
and this budget, Double DQN has little room to help. The honest conclusion is
"no evidence of benefit at this scale", not "Double DQN is generally worse".
DQN remains the preferred Lane D representative; Double DQN is the documented
comparison.

Against Lane A's tuned tabular Q-learning (`relative_hold30_red120`, all-run
queue 15.2 and waiting 324 s on the same validation grid), the three-seed DQN
mean is better on both all-run metrics (14.43 and 267.6 s), and its
per-scenario queue means are lower on four of five scenarios; Q-learning is
slightly better only on `changing` (17.2 vs 17.4). The comparison is still
not compute-matched: Lane A used three seeds of 400 × 900 s (360k simulated
seconds per seed, 1.08M aggregate), while DQN used three seeds of
200 × 3,600 s (720k simulated seconds per seed, 2.16M aggregate). DQN
therefore saw twice the experience per policy and in aggregate. Both trained
on `medium` only, and both share the same action abstraction
(`[0, 4]`, `min_hold: 30`, `max_red: 120`), so the algorithm comparison is
fairer than the raw budget comparison suggests, but it is still not a
controlled compute match.

The main external limitation is that these are **validation** results used for
model selection. The project-wide final test was run once on the five standard
scenarios with seeds `5000–5003`; see `docs/final_report.md`. The per-cell
standard deviations in the per-seed rows measure SUMO seed noise under a fixed
checkpoint; the ± in the three-seed rows measures training variance and is the
relevant uncertainty for model selection.

A second question is how much of the gain a classical responsive controller
would capture. The deferred actuated baseline is the right next comparison:
if queue-actuated control closes most of the gap to DQN, the case for RL is
weaker than the fixed-time comparison alone suggests.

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
4. **Training-seed coverage.** The original hand-back used one seed (42). The
   follow-up adds seeds 542 and 1042, so the reported DQN and Double DQN
   means are across three checkpoints. This is still a small sample for
   estimating training variance. The S0/S1 ablation remains a follow-up; S1
   was chosen from Lane A's Q-learning ablation, not a DQN-specific ablation.
5. **Training scenario is medium only**, matching the shared harness and lane
   A. Evaluation covers all five demand scenarios, including distribution
   shift (`high`, `uneven`, `changing`).
6. **Validation used for model selection.** The 5-scenario × seeds 42–45 grid
   was used for selection. The project-wide final test used the five standard
   scenarios and seeds `5000–5003`; see `docs/final_report.md`.
7. **Results and models are gitignored**, so the JSON/CSV/checkpoint files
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
arithmetic, target synchronisation and checkpoint round-trips. The multi-seed
follow-up changed only documentation and generated checkpoints, so the test
count is unchanged.

## 9. Owner review and integration notes

Lane A (`origin/lane-a`) adds `q_learning.py`, its registration, a
`q_learning:` block, analysis tools and tests. Lane C (`origin/lane-c`)
changes `configs/sl.yaml` and adds `docs/lane_c_notes.md`. Lane B
(`origin/lane-b`) is present remotely and adds SL evaluation/notes.
Expected integration conflicts are therefore confined to `agents.py`,
`configs/rl_agents.yaml` and `configs/sl.yaml`; frozen RL modules were not
touched by Lane D. The multi-seed follow-up is documentation-only and adds no
new integration conflicts. Review and merge are the remaining owner duties
after the lane hand-back.
