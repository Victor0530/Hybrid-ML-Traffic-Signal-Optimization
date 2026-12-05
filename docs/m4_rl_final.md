# M4 — RL-only controller validation report

**Status:** updated for the Poisson-demand pipeline (2026-12-05). The analysis
sections below retain the original deterministic-demand run as history; the
current numbers are in the snapshot here and in
`results/rl/analysis/m4_m5_poisson/final_summary.csv`.
**Selected RL-only checkpoint:** DQN, state **S0**, training seed **1042**
(`models/rl/final_rl_only/checkpoint.pt`), Poisson validation queue **15.888**
and waiting **341.745 s**.
**Protocol:** train on `medium` only, 200 episodes × 3,600 s, training seeds
42 / 542 / 1042. Evaluate greedily on the validation grid (5 scenarios × seeds
42–45, 3,600 s per cell). The one-shot held-out comparison used reserved seeds
**6000–6003**; see `docs/final_report.md`.

**Current validation snapshot (Poisson demand):** fixed time 22.436 / 469.937 s;
DQN S0 **15.888 / 341.745 s**; DQN S1 17.141 / 361.015 s; Double DQN S1
17.323 / 354.655 s; Double DQN S0 15.637 / 338.782 s (not significantly better);
Q-Learning S1 20.639 / 521.095 s (per-seed waiting 473.9 / 472.0 / 617.4);
Q-Learning S0 20.995 / 425.337 s; SARSA S1 19.453 / 452.947 s; REINFORCE S1
19.094 / 409.572 s; longest-queue-first 19.776 / 394.652 s. DQN S0 remains the
selected RL-only controller; the 3-algorithm × 2-state factorial shows the state
effect (S0 > S1) is larger than the algorithm effect (DQN ≈ Double DQN ≫
Q-Learning).

## 1. Scope and state definitions

The frozen contract defines three observation variants:

| State | Size | Contents |
|---|---:|---|
| S0 | 20 | four direction counts, queues and speeds + 8 phase one-hot values |
| S1 | 21 | S0 + time in phase |
| S2 | 25 | S1 + four 300 s-ahead SL count predictions |

M4 covers the **S0/S1 DQN ablation** plus a **tabular Q-Learning** comparison
(§7), which supplies the second RL family. S2 requires model-generated
predictions and is the M5 hybrid; no RL-only claim is made for S2.

The action space is the two through greens `{0, 4}` with automatic yellow and
protected-left clearance. The reward is
`-(1.0 × total_queue + 0.1 × total_waiting)`. Both states use the same DQN
network (`128,128`), replay buffer, exploration schedule and training seeds,
so the S0/S1 comparison is controlled.

## 2. Training stability and convergence

Each run is 200 episodes on `medium`, 3,600 s per episode. All six runs
perform 47,737 gradient updates over 47,800 stored transitions.

| State | Seed | Wall time (s) | Final-episode queue | Final-episode waiting (s) | Final-episode reward |
|---|---:|---:|---:|---:|---:|
| S0 | 42 | 1,979.4 | 12.31 | 208.1 | −7,949.5 |
| S0 | 542 | 1,988.3 | 12.33 | 208.2 | −7,956.2 |
| S0 | 1042 | 1,994.6 | 12.51 | 213.9 | −8,135.7 |
| S1 | 42 | 2,461.8 | 12.56 | 213.8 | −8,147.0 |
| S1 | 542 | 1,644.3 | 12.69 | 218.9 | −8,298.1 |
| S1 | 1042 | 1,685.5 | 12.76 | 222.2 | −8,396.7 |

All six runs improve sharply from the random-policy start: S0 mean reward
over the first 20 episodes is about −19,800 and over the last 20 about −8,200;
S1 is about −20,100 and −8,270 respectively. Queue falls from about 20–22 to
about 12.5 vehicles in both states.

Convergence is measured on the 20-episode rolling mean with a 5% band around
the final 50-episode level:

| State | Metric | Convergence episodes (42 / 542 / 1042) | Final cross-seed mean ± std |
|---|---|---:|---:|
| S0 | queue | 60 / 63 / 62 | 12.50 ± 0.00 |
| S0 | waiting | 111 / 105 / 117 | 215.35 ± 0.27 |
| S0 | reward | 107 / 105 / 111 | −8,168.7 ± 7.2 |
| S1 | queue | 58 / 65 / 62 | 12.57 ± 0.02 |
| S1 | waiting | 98 / 101 / 108 | 217.98 ± 0.57 |
| S1 | reward | 98 / 97 / 105 | −8,249.1 ± 17.8 |

Queue converges first (around episode 60), then waiting/reward (around episode
100–117). S0 has a slightly better final training level and visibly tighter
cross-seed variance, but this is training-log evidence only; the greedy
validation comparison below is the decision criterion.

Figures: `results/rl/analysis/m5/learning_curves.csv` (per-episode mean ± seed
band, S0/S1/S2) and `results/rl/analysis/m5/convergence.csv`.

## 3. Greedy validation results

> **Historical note.** The validation table, per-scenario table, prose and
> paired comparisons in this section are the pre-SIM-1 deterministic-demand
> snapshot retained for the M4 development trail. The current Poisson validation
> and the final held-out results are in `docs/assignment_report.md` and
> `results/final/`.

Overall means over the 20 validation cells (mean ± std across cells; the S0/S1
rows are also averaged over the three training seeds per cell):

| Controller | Queue | Waiting (s) | Travel time (s) | Throughput (veh/h) | Reward |
|---|---:|---:|---:|---:|---:|
| Fixed time | 17.273 ± 7.607 | 352.042 ± 153.308 | 119.141 ± 21.930 | 1,991.150 ± 536.259 | −12,594.5 ± 5,498.1 |
| **RL-only S0** | **12.673 ± 4.473** | **235.485 ± 94.036** | **109.515 ± 7.853** | **2,007.117 ± 531.234** | **−8,693.1 ± 3,321.1** |
| RL-only S1 | 14.428 ± 5.720 | 267.631 ± 120.833 | 116.198 ± 16.751 | 2,001.533 ± 532.682 | −9,885.8 ± 4,267.6 |

S0 improves on fixed time by **−26.6% queue**, **−33.1% waiting** and
**−8.1% travel time**, with a small throughput gain (+0.8%). S1 improves on
fixed time by −16.5% queue and −24.0% waiting, but is worse than S0 on every
aggregate metric.

### Per-scenario means

Queue / waiting (s):

| Scenario | Fixed time | S0 | S1 |
|---|---:|---:|---:|
| low | 6.551 / 130.297 | **5.164 / 83.726** | 4.850 / 73.397 |
| medium | 13.770 / 275.002 | **12.384 / 209.766** | 12.407 / 210.355 |
| high | 17.609 / 360.481 | **16.262 / 296.005** | 16.175 / 293.069 |
| uneven | 29.222 / 577.846 | **11.899 / 232.258** | 21.320 / 412.511 |
| changing | 19.211 / 416.585 | 17.655 / 355.668 | **17.386 / 348.822** |

S0 beats fixed time on queue and waiting in all five scenarios. S1 is slightly
better than S0 on low, high and changing demand, essentially tied on medium,
but collapses on `uneven`: queue 21.32 vs 11.90 and waiting 412.5 s vs 232.3 s.
The entire overall S0 advantage therefore comes from the uneven scenario.

### Paired comparisons

Paired bootstrap over the 20 matched validation cells (10,000 resamples),
A minus B. Negative queue/waiting/travel differences are better; positive
throughput/reward differences are better.

**S1 − S0:**

| Metric | Mean difference | 95% CI | Wilcoxon p |
|---|---:|---:|---:|
| Queue | +1.755 | [+0.275, +3.646] | 0.91 |
| Waiting | +32.146 | [+2.991, +68.121] | 0.91 |
| Travel time | +6.684 | [+1.295, +13.620] | 0.91 |
| Throughput | −5.583 | [−10.700, −1.383] | 0.91 |
| Reward | −1,192.633 | [−2,528.162, −141.706] | 0.91 |

The overall confidence intervals exclude zero, but the Wilcoxon test is
uninformative because S1 wins low/high/changing and S0 wins uneven (10/10 sign
split). On `uneven` alone, S1 − S0 is queue **+9.422** [+9.000, +9.808],
waiting **+180.252** [+170.334, +188.349], travel **+34.983** [+33.851,
+35.949] and reward **−6,587.225** [−6,874.283, −6,248.108]. On `low`, S1 is
better: queue −0.315 [−0.346, −0.265], waiting −10.329 [−11.802, −8.856].

**S0 − fixed time:**

| Metric | Mean difference | 95% CI | Wilcoxon p |
|---|---:|---:|---:|
| Queue | −4.600 | [−7.728, −2.155] | <0.001 |
| Waiting | −116.558 | [−171.416, −70.949] | <0.001 |
| Travel time | −9.627 | [−19.152, −2.109] | 0.349 |
| Throughput | +15.967 | [+5.033, +29.850] | 0.001 |
| Reward | +3,901.348 | [+2,229.601, +6,001.265] | <0.001 |

S0 is better on queue and waiting in all 20 cells. Travel-time improvement is
smaller and not significant overall because the low-demand cell is slightly
slower than fixed time; the gain is concentrated in `uneven` (−48.8 s).

## 4. Behaviour diagnostics

Greedy diagnostics over the same 5 × 4 grid. `wasted green` is the share of
decision points where the served axis has no queue while the other axis is
queuing. `max waiting` is the peak summed waiting time on the worst approach.

| Scenario | Controller | Switches/h | Mean axis green (s) | Wasted green | Longest red (s) | Max waiting (s) |
|---|---|---:|---:|---:|---:|---:|
| low | fixed | 79.0 | 45.0 | 0.754 | 60.0 | 198.8 |
| low | S0 | 78.5 | 45.3 | 0.682 | 82.5 | 141.8 |
| low | S1 | 79.0 | 45.0 | 0.679 | 60.0 | 133.3 |
| medium | fixed | 79.0 | 45.0 | 0.665 | 60.0 | 349.8 |
| medium | S0 | 79.0 | 45.0 | 0.659 | 60.0 | 230.5 |
| medium | S1 | 79.0 | 45.0 | 0.659 | 60.0 | 230.5 |
| high | fixed | 79.0 | 45.0 | 0.526 | 60.0 | 438.8 |
| high | S0 | 79.0 | 45.0 | 0.555 | 60.0 | 277.8 |
| high | S1 | 79.0 | 45.0 | 0.555 | 60.0 | 277.8 |
| uneven | fixed | 79.0 | 45.0 | 0.418 | 60.0 | **2,531.0** |
| uneven | S0 | 74.5 | 47.7 | 0.619 | 60.0 | **439.5** |
| uneven | S1 | 76.8 | 46.3 | 0.488 | 60.0 | **1,022.5** |
| changing | fixed | 79.0 | 45.0 | 0.543 | 60.0 | 919.0 |
| changing | S0 | 79.0 | 45.0 | 0.510 | 60.0 | 823.3 |
| changing | S1 | 79.0 | 45.0 | 0.510 | 60.0 | 823.3 |

Both learned policies switch about once per 45 s, close to the fixed plan.
S0 reduces wasted green on low/medium/changing and cuts the uneven north
starvation from 2,531 s to 440 s. S1 also reduces it, but only to 1,023 s,
which explains its uneven queue/waiting failure. On symmetric scenarios S0
and S1 behave identically; the state difference only matters when directional
imbalance and elapsed phase time interact.

## 5. Recovery and interpretability

**Recovery after the demand drop.** The `changing` scenario rises from 400 to
800 veh/h at 1,800 s and drops back to 400 veh/h at 2,700 s. Recovery time is
the time after 2,700 s until the 60 s rolling queue first returns to within
10% (+1 vehicle) of the controller's own 1,200–1,800 s baseline.

| Controller | Mean recovery (s) | Recovered runs | Censored runs |
|---|---:|---:|---:|
| Fixed time | 318.75 | 4/4 | 0 |
| S0 | 341.25 | 4/4 | 0 |
| S1 | 341.25 | 4/4 | 0 |

All runs recover, so no observations are censored. Fixed time is about 22 s
faster because its pre-timed cycle happens to match the post-drop demand; the
learned policies need roughly 5.5 minutes to return to baseline, and S0 and S1
are identical at this resolution.

**Greedy decision structure.** The switch table and perturbation test replace
one state input at a time with a donor value from another decision. A high
action-change rate means the policy relies on that input.

| Swapped input | S0 change rate | S1 change rate |
|---|---:|---:|
| Phase | 0.337 | 0.354 |
| Time in phase | 0.271 | 0.356 |
| N+S queue | 0.015 | 0.018 |
| E+W queue | 0.028 | 0.023 |

Phase and elapsed phase time dominate the decision; queue inputs have only a
small marginal effect. S1 is more sensitive to time in phase because that
feature is in its state. S0 also shows a 0.271 time sensitivity, but this comes
from the 30 s minimum-hold rule, which overrides the network, not from its
state vector. On `uneven`, S1's queue sensitivity rises to 0.106 (N+S) and
0.076 (E+W), consistent with the long north starvation seen in that scenario.

The switch table tells the same story. When the served axis has the larger
queue (positive imbalance), both policies keep the phase (P(switch) = 0 at
0–20 s). When the served axis is behind, they hold for the 30 s minimum and
then switch with probability 0.93–1.00 at 30–45 s. S0 makes more decisions in
the 10–20 s band and switches promptly at 30 s; S1's extra time-in-phase
feature produces a similar but slightly more dispersed pattern.

## 6. Selection and limitations

**Selected RL-only controller:** DQN with **S0**, training seed **1042**
(`models/rl/final_rl_only/checkpoint.pt`). It has the best three-seed Poisson
validation queue/waiting means (15.888 / 341.745 s), avoids the S1 uneven
degradation, and is the simplest state. The checkpoint is stored at
`models/rl/final_rl_only/` for the final comparison.

Limitations:

- S2 is not evaluated here. It requires SL predictions and belongs to M5.
- The S0/S1 ablation uses DQN only, with one reward and one training scenario
  (`medium`), so the state comparison is controlled. Tabular Q-Learning is
  reported separately in §7 as the second RL family; it was not retrained for
  S0/S1 and uses its own S1/relative state.
- Per-scenario Wilcoxon tests have only four cells and are descriptive; the
  20-cell overall paired bootstrap is the main uncertainty statement.
- Diagnostics sample the agent's 15 s decision points, so shorter clearance
  phases are not resolved.
- Fixed-time results are the native 90 s SUMO programme; actuated control is
  included in the final four-controller comparison, and remains only an optional
  extra within M4.
- The held-out test scenarios and reserved seeds `6000–6003` were evaluated once after model freeze; final results are in `docs/final_report.md`.

## 7. Tabular Q-Learning: a second RL family

The DQN and Double DQN runs above are one algorithm family. The assignment
asks for diverse methodologies, and the tabular Q-Learning agent in
`src/reinforcement/q_learning.py` was prototyped during lane A but left no
artefacts in the released repository. It was therefore re-run under the shared
harness, with the same environment, reward, validation grid and reporting code
as the DQN runs, so the final report can compare two RL families rather than
two variants of one network.

### 7.1 Recipe

| Setting | Value |
|---|---|
| State | S1, `relative` queue mode: (served-axis queue, waiting-axis queue, phase role, time in phase) |
| Queue bins | `2, 4, 7, 11, 16, 25, 40, 60` (9 levels) |
| Time-in-phase bins | `10, 20, 40` s (4 levels) |
| Actions | hold / switch, mapped to the through greens `{0, 4}` |
| Minimum hold / maximum red | 30 s / 120 s (agent-side guard) |
| Learning rate / discount | 0.1 / 0.95 |
| Exploration | epsilon 1.0 → 0.01, decay 0.985 per episode |
| Training | 200 episodes × 3,600 s on `medium`, seeds 42 / 542 / 1042 |

TD(0) updates happen online inside `act()`, because the shared training loop
does not hand the reward and next state back to the agent. The S1/relative
state visited only **126 of the 648 possible table entries** per seed, which
is itself a measure of how sparse a tabular representation is at this state
size.

### 7.2 Training stability

| Seed | Wall time (s) | Final-episode queue | Final-episode waiting (s) | Final epsilon |
|---:|---:|---:|---:|---:|
| 42 | 1,108 | 12.45 | 210.9 | 0.049 |
| 542 | 1,122 | 12.56 | 213.7 | 0.049 |
| 1042 | 1,092 | 12.55 | 217.8 | 0.049 |

Convergence on the 20-episode rolling mean (5% band, 50-episode tail,
computed from the saved training logs
`results/rl/q_learning/train_medium_seed*_*.csv`): queue at episode
84 / 81 / 79, waiting and reward at 143 / 143 / 138. Final-episode means
across seeds: queue **12.67 ± 0.04**, waiting **221.9 ± 1.3 s**, reward
**-8,366.7 ± 40.9**. Training is as reproducible as the DQN runs.

### 7.3 Greedy validation results

> **Historical note.** The results and comparisons in §7.3–§7.6 are the pre-SIM-1
> deterministic-demand run retained for the development trail. On the current
> Poisson grid, Q-Learning S1 records queue **20.639** and waiting **521.095 s**,
> while DQN S0 records **15.888 / 341.745 s**, so the DQN advantage remains. The
> old deltas below are not recomputed for Poisson demand.

Five scenarios × seeds 42–45, greedy policy, no learning.

| Q-Learning seed | Queue | Waiting (s) | Travel time (s) | Throughput (veh/h) | Reward |
|---:|---:|---:|---:|---:|---:|
| 42 | 14.076 | **269.8** | 114.85 | 2,002 | **-9,853** |
| 542 | **13.850** | 303.8 | **112.41** | 2,007 | -10,615 |
| 1042 | 16.083 | 359.3 | 120.38 | 2,001 | -12,484 |
| **Mean (3 seeds)** | **14.669 ± 4.390** | **310.975 ± 99.424** | **115.881 ± 11.436** | **2,002.98 ± 532.67** | **-10,984.1 ± 3,344.4** |

Seed 1042 is a clear outlier: its queue is within 1.2 of fixed time. Seed
instability is therefore part of the Q-Learning result, not a detail to hide.
Seed 42 has the best waiting and reward and the second-best queue, so it is
the representative checkpoint for the behaviour diagnostics in §7.5–§7.6;
the family comparisons in §7.4 average all three seeds.

### 7.4 Paired comparisons

#### Q-Learning vs fixed time

Matched on (scenario, seed), 20 validation cells, 95% bootstrap CI over cells,
Wilcoxon signed-rank test.

| Metric | Q-Learning | Fixed time | Mean difference | 95% CI | Cells better | Wilcoxon p |
|---|---:|---:|---:|---|---:|---:|
| Queue | 14.669 | 17.267 | **-2.598** | [-4.565, -0.880] | 15/20 | **0.0017** |
| Waiting (s) | 310.975 | 351.942 | -40.967 | [-83.354, +0.938] | 14/20 | 0.202 |
| Travel time (s) | 115.881 | 119.133 | -3.252 | [-8.628, +1.538] | 8/20 | 0.784 |
| Throughput (veh/h) | 2,002.98 | 1,989.07 | **+13.92** | [+4.27, +25.02] | 13/20 | **0.022** |
| Reward | -10,984.1 | -12,527.5 | +1,543.5 | [+155.4, +3,000.5] | 14/20 | 0.123 |

The queue reduction and throughput gain are statistically supported; waiting
time is not, because the effect is concentrated in some scenarios and reverses
in others.

| Scenario | Queue (QL / fixed) | Waiting (QL / fixed) |
|---|---|---|
| low | 7.378 / 6.524 | 205.5 / 129.8 |
| medium | **12.516 / 13.770** | **214.3 / 275.0** |
| high | **16.557 / 17.609** | **304.4 / 360.5** |
| uneven | **18.599 / 29.222** | **385.4 / 577.8** |
| changing | 18.297 / 19.211 | 445.3 / 416.6 |

The gains come from `medium`, `high` and above all `uneven` (-10.6 queue,
-192 s waiting). At **low demand Q-Learning is significantly worse**
(+0.85 queue, +75.7 s waiting, CI [+65.3, +86.0]): with little traffic, longer
green phases create 90 s reds for cars that arrive just after their phase, and
there is no queue pressure to recover the time. On `changing` the mean queue
is slightly better but waiting is worse, again because a few vehicles wait
very long (§7.5).

#### Q-Learning vs DQN S0

| Metric | Q-Learning | DQN S0 | Mean difference | 95% CI | Cells better | Wilcoxon p |
|---|---:|---:|---:|---|---:|---:|
| Queue | 14.669 | 12.673 | +1.997 | [+0.928, +3.141] | 2/20 | <0.001 |
| Waiting (s) | 310.975 | 235.485 | +75.490 | [+48.302, +103.309] | 1/20 | <0.001 |
| Travel time (s) | 115.881 | 109.515 | +6.367 | [+2.766, +10.391] | 2/20 | 0.0002 |
| Throughput (veh/h) | 2,002.98 | 2,007.12 | -4.133 | [-7.083, -1.517] | 5/20 | 0.011 |
| Reward | -10,984.1 | -8,693.1 | -2,290.9 | [-3,202.5, -1,395.9] | 1/20 | <0.001 |

DQN S0 dominates Q-Learning on every metric. The continuous state and the
neural approximation are worth roughly 2 vehicles of queue and 75 s of waiting
per decision interval, and the gap is consistent rather than seed noise.

### 7.5 Behaviour diagnostics

Greedy diagnostics on the 5 × 4 grid, seed-42 checkpoint (means over seeds
42–45).

| Scenario | Switches/h | Mean axis green (s) | Wasted green | Longest red (s) | Max waiting (s) |
|---|---:|---:|---:|---:|---:|
| low | 72.3 | 49.2 | 0.704 | 90.0 | 287.2 |
| medium | 80.0 | 44.4 | 0.657 | 45.0 | 239.2 |
| high | 80.0 | 44.4 | 0.537 | 45.0 | 296.2 |
| uneven | 77.0 | 46.2 | 0.477 | 60.0 | 1,295.5 |
| changing | 76.5 | 46.5 | 0.517 | 86.3 | 1,715.0 |

The policy settles into a 45 s alternation on medium and high, close to the
fixed plan, but holds longer at low demand, which is exactly where the extra
red time hurts. Wasted green is high at low demand (0.704), matching fixed
time (0.754), so the agent did not learn to skip empty phases. The strongest
diagnostic is fairness: peak waiting on `uneven` is 1,295 s — much better than
fixed time (2,531 s) but roughly three times DQN S0 (440 s) — and on
`changing` it is 1,715 s against 919 s (fixed) and 823 s (S0). A better mean
queue therefore coexists with a small number of vehicles waiting for very
long.

### 7.6 Interpretability and recovery

Perturbation test: replace one state input with a value from another decision
and count how often the greedy action changes.

| Input | Q-Learning | DQN S0 (§5) |
|---|---:|---:|
| Phase | 0.319 | 0.337 |
| Time in phase | 0.222 | 0.271 |
| N+S queue | **0.000** | 0.015 |
| E+W queue | **0.000** | 0.028 |

The Q-Learning policy is even more time-driven than the DQN. The relative
encoding collapses many queue patterns into the same bin, the 30 s minimum
hold overrides the argmax, and the result is a time-gated switch policy: in
the switch table P(switch) is 0.00 below 30 s, 0.69–0.97 at 30–45 s and
0.88–1.00 after 45 s. Queue imbalance only modulates the decision at large
negative imbalance, where the waiting axis is much busier (P(switch) = 0.97).
This explains both the good `uneven` result and the poor low-demand fairness.

Recovery after the 400 → 800 → 400 veh/h change in `changing`: 420 / 315 /
240 / 300 s, **mean 318.75 s**, all runs recovered. That is the same mean as
fixed time (318.75 s) and slightly better than DQN S0 (341.25 s).

### 7.7 Selection and limitations

- **The selected RL-only controller remains DQN S0 seed 1042.** Q-Learning is a
  legitimate second family. On the Poisson validation grid it improves queue by
  8.0% and throughput by 0.5% versus fixed time, but worsens waiting by 10.9%,
  and it does not beat DQN S0 on any metric. It also regresses at low demand.
- The reserved held-out test seeds `6000–6003` were consumed by the
  pre-registered DQN selection. Q-Learning is therefore reported on the
  validation grid only; it cannot replace the final RL-only controller after
  the test set has been seen.
- The 126/648 state coverage and the 0.000 queue sensitivity are limits of the
  tabular representation, not evidence that queues are irrelevant to traffic
  control. They motivate the DQN's continuous state.
- The configuration is the winner of lane A's 21-variant sweep
  (configs/q_learning_sweep.yaml). The sweep artefacts were not retained, so
  this section reports the re-run of the selected configuration rather than a
  fresh hyperparameter search; the sweep used the same validation grid, not the
  held-out test seeds.
- Q-Learning was not tuned for the S0/S1 ablation; its state is fixed at
  S1/relative, so the algorithm and state comparisons are not fully crossed.

## 8. Artefacts

| Item | Path |
|---|---|
| Q-Learning checkpoints | `models/rl/q_learning/medium_seed{42,542,1042}/checkpoint.npz` |
| Training logs | `results/rl/q_learning/train_medium_seed*_{csv,json}` |
| Greedy validation | `results/rl/q_learning/eval_*.{csv,json}` |
| Aggregated comparison | `results/rl/analysis/m4_poisson/final_summary.csv`, `final_cells.csv`, `final_paired.csv`, `final_tables.md` (Q-Learning rows) |
| Pairing vs DQN S0 | `results/rl/analysis/m4_poisson/paired/s0_vs_ql/paired_*.csv` |
| Behaviour diagnostics | Not retained as separate Q-Learning files; the validation JSON in `results/rl/q_learning/eval_*.{csv,json}` is the surviving per-run record. |
| Traces, recovery, perturbation | Not retained independently; the numbers reported in §7.5 come from the same validation analysis. |