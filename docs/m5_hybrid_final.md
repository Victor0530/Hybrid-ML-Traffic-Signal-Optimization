# M5 — Hybrid SL + RL controller report

**Status:** updated for the Poisson-demand pipeline (2026-12-05). The analysis
sections below retain the original deterministic-demand run as history; current
numbers are in the snapshot here and in `results/final/`.
**Selected hybrid checkpoint:** `hybrid_dqn`, state **S2**, training seed
**1042** (`models/rl/hybrid/hybrid_dqn/medium_seed1042/checkpoint.pt`), Poisson
validation queue **17.283** and waiting **349.934 s**.
**Protocol:** train on `medium` only, 200 episodes × 3,600 s, seeds 42 / 542 /
1042. Validate greedily on the grid (5 scenarios × seeds 42–45). The one-shot
held-out comparison used reserved seeds **6000–6003**.

**Current results:** S2 validation is statistically indistinguishable from S1
(queue +0.14, p = 0.258; waiting −11.1 s, p = 0.768). On the held-out test S2
records queue 17.388, waiting 360.124 s, travel 120.546 s and throughput
1,994.0 veh/h. It beats fixed time (queue −25.4%, waiting −26.1%) but is a
statistical dead heat with actuated (queue +0.27, p = 0.70; waiting +1.1 s,
p = 1.00). Against RL-only S0, the 10,000-resample paired differences are
queue +0.916 [+0.012, +1.865] (p = 0.090), waiting +14.494 [−6.369, +35.412]
(p = 0.181) and travel +3.327 [+0.627, +6.483] (p = 0.0385); the travel
difference is nominally significant but not robust to Bonferroni correction
(0.0385 × 6 ≈ 0.231). Recovery on `changing` is slower than RL-only (mean
510.0 s vs 412.5 s; all runs recover). Perturbation changes the greedy action
for phase 35.5%, time 31.9%, queues 3.3–4.3% and predictions 3.8%, so the policy
still relies mainly on signal state.

## 1. Hybrid design

S2 extends S1 with four SL-predicted future counts:

| State | Size | Contents |
|---|---:|---|
| S0 | 20 | four direction counts, queues and speeds + 8 phase one-hot values |
| S1 | 21 | S0 + time in phase |
| S2 | 25 | S1 + four 300 s-ahead SL count predictions |

The supervised component is the selected M3 model: XGBoost, feature set
**F4**, trained on the 5 s dataset. Its frozen test metrics are MAE **4.2972**,
RMSE **6.1386**, R² **0.8203**, MAPE **68.46%** (4,800 rows; evaluated once).

At runtime the hybrid wrapper:

1. keeps the last 300 s of observations at 5 s resolution (61 samples);
2. linearly interpolates each 15 s RL decision interval to 5 s rows;
3. builds the F4 feature frame and calls the frozen predictor for the four
   directions;
4. attaches the four non-negative predictions to the observation and delegates
   action selection to the DQN.

During the first 300 s the full lag/rolling history does not exist, so the
wrapper uses persistence (current counts) as the prediction. The DQN
architecture, reward, action space, exploration schedule, replay buffer and
training seeds are identical to the S1 runs. The hybrid is trained from
scratch; the predictor is frozen throughout.

### Runtime prediction contract

The wrapper rebuilds the F4 feature frame itself, so loading a mismatched
artifact would feed the DQN numbers that mean something else. `HybridDQNAgent`
verifies the contract at construction time and refuses to start unless:

- the predictor's feature names equal the canonical F4 order (41 columns);
- the declared feature set, when present, is `F4`;
- `horizon_seconds` is present and equals **300 s**;
- `sample_seconds` is present and equals **5 s**.

Every predictor saved by `src.supervised.train` writes both values from
`configs/traffic_scenarios.yaml`, so the SL dataset, the hybrid feature builder
and the agent cannot drift apart silently. The existing F4 artifacts (including
the three hybrid predictor copies) were re-saved with this metadata on
2026-12-01; no model was retrained or changed. A mismatch raises `ValueError`
with the offending path and value instead of producing predictions.

## 2. Training stability and convergence

Each run is 200 episodes on `medium`, 3,600 s per episode.

| State | Seed | Wall time (s) | Final queue | Final waiting (s) | Final reward |
|---|---:|---:|---:|---:|---:|
| S2 | 42 | 8,076.5 | 12.23 | 205.0 | −7,854.5 |
| S2 | 542 | 8,080.2 | 12.69 | 218.9 | −8,298.1 |
| S2 | 1042 | 8,052.6 | 12.76 | 222.2 | −8,396.7 |

Convergence is measured on the 20-episode rolling mean with a 5% band around
the final 50-episode level:

| State | Metric | Convergence episodes (42 / 542 / 1042) | Final cross-seed mean ± std |
|---|---|---:|---:|
| S2 | queue | 67 / 65 / 62 | 12.56 ± 0.02 |
| S2 | waiting | 114 / 101 / 108 | 217.62 ± 0.76 |
| S2 | reward | 103 / 97 / 105 | −8,237.57 ± 23.62 |

Queue converges around episode 62–67, then waiting/reward around episode
97–114. The training levels are close to S1 (queue 12.57, waiting 217.98,
reward −8,249.1). Seeds 542 and 1042 converge to the same late training
trajectory as S1; seed 42 differs. The validation comparison is the decision
criterion, not the training logs.

Figures: `results/rl/analysis/m5/learning_curves.csv` and
`results/rl/analysis/m5/convergence.csv`.

## 3. Greedy validation results

> **Historical note.** The tables, per-scenario prose and paired comparisons in
> this section are the pre-SIM-1 deterministic-demand validation snapshot
> retained for the M5 development trail. The current Poisson validation and the
> final held-out results are in `docs/assignment_report.md` and
> `results/final/`.

Overall means over the 20 validation cells (mean ± std across cells; each state
is averaged over the three training seeds per cell):

| Controller | Queue | Waiting (s) | Travel time (s) | Throughput (veh/h) | Reward |
|---|---:|---:|---:|---:|---:|
| Fixed time | 17.273 ± 7.607 | 352.042 ± 153.308 | 119.141 ± 21.930 | 1,991.150 ± 536.259 | −12,594.5 ± 5,498.1 |
| **RL-only S0** | **12.673 ± 4.473** | **235.485 ± 94.036** | **109.515 ± 7.853** | **2,007.117 ± 531.234** | **−8,693.1 ± 3,321.1** |
| RL-only S1 | 14.428 ± 5.720 | 267.631 ± 120.833 | 116.198 ± 16.751 | 2,001.533 ± 532.682 | −9,885.8 ± 4,267.6 |
| Hybrid S2 | 14.333 ± 5.664 | 265.989 ± 120.231 | 115.979 ± 16.578 | 2,001.433 ± 532.298 | −9,823.8 ± 4,239.7 |

The hybrid improves on fixed time by −17.0% queue and −24.4% waiting, but it is
essentially tied with S1 and clearly behind S0. The S2 advantage over S1 is
tiny: queue −0.094, waiting −1.641 s, travel −0.219 s, reward +62.0.

### Per-scenario means

Queue / waiting (s):

| Scenario | Fixed time | S0 | S1 | S2 |
|---|---:|---:|---:|---:|
| low | 6.551 / 130.297 | 5.164 / 83.726 | 4.850 / 73.397 | **4.798 / 72.384** |
| medium | 13.770 / 275.002 | **12.384 / 209.766** | 12.407 / 210.355 | 12.429 / 210.944 |
| high | 17.609 / 360.481 | 16.262 / 296.005 | 16.175 / 293.069 | **16.087 / 290.132** |
| uneven | 29.222 / 577.846 | **11.899 / 232.258** | 21.320 / 412.511 | 21.132 / 411.805 |
| changing | 19.211 / 416.585 | 17.655 / 355.668 | 17.386 / 348.822 | **17.221 / 344.680** |

S2 is slightly better than S1 on four scenarios, but the differences are small.
On `uneven`, S2 inherits the S1 collapse: queue 21.13 vs 11.90 for S0 and
waiting 411.8 s vs 232.3 s. The extra predictions do not fix the long
north-approach starvation.

### Paired comparisons

Paired bootstrap over the 20 matched validation cells (10,000 resamples),
A minus B. Negative queue/waiting/travel differences are better; positive
throughput/reward differences are better.

**S2 − S1:**

| Metric | Mean difference | 95% CI | Wilcoxon p |
|---|---:|---:|---:|
| Queue | −0.094 | [−0.189, −0.008] | 0.831 |
| Waiting | −1.641 | [−3.670, +0.455] | 0.394 |
| Travel time | −0.219 | [−0.433, −0.021] | 0.831 |
| Throughput | −0.100 | [−0.534, +0.350] | 0.394 |
| Reward | +61.995 | [−8.192, +131.671] | 0.097 |

Only queue and travel time have confidence intervals that exclude zero, and
both effects are negligible in practical terms. Waiting, throughput and reward
are not significant. S2 is not a meaningful improvement over S1.

**S2 − S0:**

| Metric | Mean difference | 95% CI | Wilcoxon p |
|---|---:|---:|---:|
| Queue | +1.661 | [+0.166, +3.524] | 0.898 |
| Waiting | +30.504 | [+1.389, +67.195] | 0.869 |
| Travel time | +6.465 | [+1.041, +13.348] | 0.812 |
| Throughput | −5.683 | [−10.700, −1.317] | 0.058 |
| Reward | −1,130.638 | [−2,451.742, −79.256] | 0.898 |

S2 is better on low/changing/high/medium but much worse on `uneven`. On
`uneven` alone, S2 − S0 is queue **+9.233** [+9.115, +9.351], waiting
**+179.547** [+175.520, +183.573], travel **+34.506** [+33.975, +34.860] and
reward **−6,524.950** [−6,649.917, −6,399.983]. S0 wins all four uneven cells.

## 4. Behaviour diagnostics

Greedy diagnostics over the same 5 × 4 grid. `wasted green` is the share of
decision points where the served axis has no queue while the other axis is
queuing. `max waiting` is the peak summed waiting time on the worst approach
(direction in parentheses).

| Scenario | Switches/h | Mean axis green (s) | Wasted green | Longest red (s) | Max waiting (s) |
|---|---:|---:|---:|---:|---:|
| low | 80.0 | 44.4 | 0.680 | 45 | 133.3 (east) |
| medium | 80.0 | 44.4 | 0.657 | 45 | 223.5 (north) |
| high | 80.0 | 44.4 | 0.537 | 45 | 291.8 (west) |
| uneven | 74.25 | 47.8 | 0.498 | **90** | **1,308.8 (north)** |
| changing | 80.0 | 44.4 | 0.511 | 45 | 816.0 (south) |

The hybrid matches S1 almost exactly on the symmetric scenarios: about 80
switches/h, 44.4 s mean green, and the same wasted-green profile. On `uneven`
it switches less often (74.25/h), allows a 90 s red, and starves the north
approach for **1,308.8 s**, worse than S1's 1,022.5 s and far worse than S0's
439.5 s. Aggregate queue/waiting on `uneven` is nevertheless close to S1
because the other approaches remain lightly loaded. This is the same
state/feature limitation seen in M4, not a predictor failure: the extra
predictions do not change the greedy phase choice enough to protect the
starved approach.

## 5. Recovery and interpretability

**Recovery after the demand drop (held-out final test).** The `changing`
scenario rises from 400 to 800 veh/h at 1,800 s and drops back to 400 veh/h at
2,700 s. Recovery time is the time after 2,700 s until the 60 s rolling queue
first returns to within 10% (+1 vehicle) of the controller's own 1,200–1,800 s
baseline.

| Controller | Mean recovery (s) | Recovered runs | Censored runs |
|---|---:|---:|---:|
| **RL-only S0** | **412.5** | 4/4 | 0 |
| Hybrid S2 | 510.0 | 4/4 | 0 |

The hybrid recovers about 97.5 s more slowly than RL-only S0. All runs recover,
so no observations are censored. Per-seed hybrid recovery is
465 / 705 / 675 / 195 s; RL-only S0 is 405 / 480 / 540 / 225 s. The earlier
deterministic validation recovery (fixed time 318.75 s, RL-only S0/S1 341.25 s,
hybrid 326.25 s) is historical and superseded by the held-out result.

**Greedy decision structure.** The perturbation test replaces one state input
at a time with a donor value from another decision. A high action-change rate
means the policy relies on that input.

| Swapped input | S0 change rate | S1 change rate | S2 change rate |
|---|---:|---:|---:|
| Phase | 0.337 | 0.354 | 0.351 |
| Time in phase | 0.271 | 0.356 | 0.351 |
| N+S queue | 0.015 | 0.018 | 0.017 |
| E+W queue | 0.028 | 0.023 | 0.018 |
| SL predictions | — | — | **0.010** |

Phase and elapsed phase time dominate the decision; queue inputs have only a
small marginal effect. The prediction-swap rate is only **1.0% overall** and
**3.6% on `uneven`**, so the four future counts rarely change the greedy action.
S0's 0.271 time sensitivity comes from the 30 s minimum-hold override, not from
its state vector. The prediction rows are saved in
`results/rl/analysis/m5_hybrid/perturbation_with_predictions.csv`.

The switch table has the same minimum-hold structure as S0/S1: P(switch) = 0 at
0–20 s when the served axis has the larger queue; when the served axis is
behind, the policy holds for 30 s and then switches with probability
0.97–1.00 at 30–45 s. The extra predictions do not alter that pattern.

## 6. Selection and limitations

**Selected hybrid controller:** DQN + S2, training seed **1042**
(`models/rl/hybrid/hybrid_dqn/medium_seed1042/checkpoint.pt`). It was retained
for the final held-out comparison after the M5 validation review; the checkpoint
and a copy of the predictor are saved together.

The hybrid is a valid required comparison, but the evidence does **not** show
that SL predictions improve the RL policy over S1. S2 is statistically
indistinguishable from S1 on waiting/reward/throughput and inherits the same
`uneven` disadvantage (a consistent degradation, not a collapse). The simpler
S0 controller remains the best RL-only model and is used as the RL-only finalist.

Limitations:

- One training scenario (`medium`) and one algorithm (DQN), as required for a
  controlled S0/S1/S2 comparison.
- The 300 s prediction horizon is much longer than the 15 s decision interval;
  scalar future counts may be too coarse to change the greedy phase choice.
- Predictions are used only through four count features; queue, waiting and
  uncertainty are not passed to the agent.
- The first 300 s of every episode uses persistence rather than the SL model.
- The `uneven` disadvantage is a state/feature limitation shared with S1, not a
  predictor failure.
- Per-scenario tests have only four cells and are descriptive; the 20-cell
  paired bootstrap is the main uncertainty statement.
- The three S1 training checkpoints are retained under `models/rl/ablation_s1/`
  for seeds 42, 542 and 1042, so the S1 validation table can be re-evaluated
  without retraining.
- Actuated control is included in the final four-controller comparison; within
  M5 it remains an optional extra.
- The held-out test scenarios and reserved seeds `6000–6003` were evaluated once
  after model freeze; final results are in `docs/final_report.md`.
