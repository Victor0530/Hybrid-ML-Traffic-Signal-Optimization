# Adaptive Traffic Signal Optimisation System — Final Report

**Project:** Hybrid supervised learning + reinforcement learning for adaptive
traffic signal control at a single four-way SUMO intersection.

**Status:** Final held-out comparison run once on reserved seeds. Detailed
evidence is in the tables below and the saved outputs under `results/`.

> **Currency note.** This file is the long-form technical reference. The
> template-ready submission is [`docs/assignment_report.md`](assignment_report.md),
> and `results/final/` is the authoritative final results set. Some earlier
> validation tables in this file are retained as development evidence; where a
> table predates the final Poisson regeneration, that is stated in the text.

## 1. Overview

This project compares four controllers on the same four-way intersection and
demand scenarios:

1. a native 90 s fixed-time programme;
2. a classical actuated controller that extends green while an approach has
   queued vehicles and gaps out otherwise;
3. a DQN reinforcement-learning controller using current traffic state (S0);
4. a hybrid controller that adds frozen supervised-learning predictions of
   future approach counts to the RL state (S2).

The main finding is that **all three adaptive controllers substantially beat
fixed time, but they are statistically tied with each other overall.** On the
held-out test the RL-only S0 controller is numerically best (−29.4% queue and
−29.1% waiting versus fixed time), the actuated controller is close behind
(−26.6% and −26.4%) and the hybrid is −25.4% and −26.1%. The RL-only advantage
over actuated is not significant overall; it is concentrated on `medium` and
`uneven`, while actuated is better on `low` and `changing`. The four 300 s-ahead
predictions recover most of the S1 deficit but do not beat S0: hybrid is
nominally worse than RL-only on travel time (p≈0.038), not robust to
Bonferroni correction (0.038×6≈0.231). Fixed time remains the
weakest controller but is the best reference for low demand.

### 1.1 Team roles, task allocation and project plan

The project was delivered by four members working in parallel workstreams that
were merged into `main`. The allocation follows the recorded contributions and
the commit history.

| Member | Workstream | Main responsibilities |
|---|---|---|
| YY | A | Ridge baseline, tabular Q-Learning agent, hyperparameter and reward-weight sweeps, SL/RL robustness and diagnostic analyses |
| TT | C | HistGradientBoosting and XGBoost candidates, SL tuning on validation, cross-checks and review |
| BY | B | Decision Tree and Random Forest candidates, prediction and evaluation plumbing (per-direction and per-scenario scoring) |
| Victor | D | DQN and Double DQN agents, fixed-time baseline, state ablation, hybrid and final integration, final pipeline and documentation |

**Project plan.** The work followed six phases:

| Phase | Window | Delivered |
|---|---|---|
| Environment setup | 10–14 Nov | SUMO network, 90 s fixed-time programme, TraCI smoke test |
| Data generation | 14 Nov | Five scenarios × four seeds, 57,600 rows, fixed-time characterisation |
| Supervised learning | 15–28 Nov | Frozen split, EDA, candidate models, tuning, F0–F4 ablation, diagnostics, test-once evaluation |
| RL-only control | 22–29 Nov | Safe environment, DQN/Double DQN, S0/S1 ablation, 3 × 2 factorial with Q-Learning, DQN S0 seed 1042 selected |
| Hybrid control | 29 Nov | Frozen XGBoost/F4 predictions in S2, three-seed hybrid training, recovery and perturbation analysis |
| Final evaluation | 29–30 Nov | One-shot reserved-seed comparison, paired statistics, report and reproduction guide |

The work was reviewed before integration; the review issues that were found
were fixed before the final run.

## 2. Problem definition and research question

A fixed-time signal repeats a pre-programmed cycle regardless of demand. It is
simple and robust, but it allocates equal green time to equal phases even when
one approach is heavily loaded and another is nearly empty. The resulting
mismatch appears as long queues and waiting on the busy approach while green is
wasted elsewhere.

The research question is:

> Can a hybrid controller that combines short-horizon supervised forecasts with
> reinforcement learning reduce queueing and waiting relative to fixed-time
> control, and does adding forecast information improve on an RL-only state?

The project tests this with a controlled state-representation comparison:
S0 (current counts, queues, speeds and phase), S1 (S0 + time in phase), and S2
(S1 + four SL-predicted future counts). All learned controllers use the same
DQN architecture, reward, action space, training scenario and seeds.

## 3. Related work and design rationale

Fixed-time control is the standard baseline because it is deterministic,
auditable and independent of sensors (Webster, 1958; Papageorgiou et al., 2003).
Actuated control improves it by extending green when detectors show demand, but
it remains a local heuristic and can still waste green under directional
imbalance (Papageorgiou et al., 2003).

Reinforcement learning can learn a policy directly from simulated interaction,
and deep RL has been applied to signal control at both single intersections and
networks (Wei et al., 2018, 2021; Ault & Sharon, 2021). DQN is a
practical choice for a compact discrete action space and a small state vector
(Mnih et al., 2015). Its weaknesses are sample cost, sensitivity to reward
scaling and the difficulty of representing non-stationary demand; Double DQN
reduces the over-estimation bias of the standard target (van Hasselt et al.,
2016).

Short-horizon forecasting can supply information that the current state does
not contain (Vlahogianni et al., 2014). Gradient-boosted trees are strong
tabular forecasters and provide a frozen, deterministic component that is easy
to audit (Breiman, 2001; Ke et al., 2017; Chen & Guestrin, 2016). Prior work has
combined prediction with RL signal control, either by adding predicted flow to
the state or by using prediction inside a hierarchical controller (Agafonov &
Myasnikov, 2022; Abdoos & Bazzan, 2021). This project follows the first pattern:
a frozen XGBoost/F4 model predicts counts 300 s ahead, and the DQN
decides whether those predictions are useful.

## 4. System architecture

The simulation is a single four-way junction (`C`) with two incoming lanes per
approach, generated with `netconvert` and controlled through TraCI. The native
program is an eight-phase, 90 s cycle with 33 s through green per axis, 3 s
yellow, 6 s protected left and 3 s left yellow. There is no separate all-red
phase.

The observation pipeline samples every 5 s:

- per-direction vehicle count, queue length, mean speed, waiting time and
  occupancy;
- signal phase, phase duration and time in phase;
- departed/arrived counts for throughput.

The SL dataset uses the same observations. The RL environment samples a
decision every 15 s and exposes the S0/S1/S2 vectors defined by the frozen
contract. The hybrid wrapper maintains a 300 s, 5 s-resolution history,
interpolates each 15 s interval, builds F4 features, calls the frozen
predictor, and attaches four non-negative predictions to the S2 observation.

The action space is the two through-green phases `{0, 4}`. Yellow and protected
left clearance are handled automatically. A 30 s minimum hold and a 120 s
maximum red prevent rapid switching and starvation. The reward is

`-(1.0 × total_queue + 0.1 × total_waiting)`.

This is a cost, so returns are negative by design and a smaller loss (a less
negative return) is better; the sign is not an error indicator. The definition
is identical for every learned controller and is not rescaled between runs.

## 5. Simulation, scenarios and data

The canonical dataset contains 20 runs: five scenarios × four seeds (42–45),
one simulated hour per run, 5 s sampling and independent per-seed Poisson
arrivals. It has 57,600 observation rows (2,880 per run), no duplicate keys and
no unmapped arrivals.

The data-quality audit found 465 empty-approach samples (0.81% of raw rows) with
no meaningful `mean_speed`. They are structural, not sensor failures: the
collector converts SUMO's `-1` empty-lane sentinel to `NaN` and sets
`no_vehicles`, while `sensor_missing` stays zero. After lag and target
construction, 231 of the 38,400 modelling rows carry the flag and 233 feature
cells are missing (231 `mean_speed`, 2 `speed_roll_mean_12`). Rows are kept,
never dropped as outliers, and every model pipeline fits a train-only median
imputer with missingness indicators and reuses it at validation, test and hybrid
inference. Only structurally undefined rows are removed: 4,800 warm-up rows
without lag history and 4,800 end-of-run rows without a 300 s-ahead target.
Because SUMO sensor output is complete by construction, a simulated sensor-loss
robustness experiment was not required; the zero-vehicle case occurs naturally
and is handled as above.

| Scenario | Demand (veh/h/approach) | Purpose |
|---|---:|---|
| low | 300 | sanity / under-saturated |
| medium | 600 | training and normal demand |
| high | 700 | near-capacity stress (93–98% of demand served) |
| uneven | north 800, west 600, south/east 250 | asymmetric stress test |
| changing | 400 → 800 at 1,800 s → 400 at 2,700 s | step response and recovery |

The fixed-time baseline shows the expected pattern: low and medium remain
under-saturated, `high` fills to a near-capacity plateau (total queue ~40,
still serving 93–98% of demand), `uneven` builds a long north queue
(last-10-minute mean 34.3 vehicles), and `changing` recovers after the drop.
This makes `uneven` the key test of whether a controller can reallocate green,
`high` the test of operation near capacity, and `changing` the key test of
adaptation and recovery.

## 6. Supervised learning

The target is vehicle count 300 s ahead, one value per direction. The split is
chronological with a 300 s embargo:

- train: through 1,800 s;
- validation: 2,105–2,700 s;
- test: 3,005–3,300 s, evaluated once after model selection.

Preprocessing is fit on training data only, and every pipeline contains the
same train-fitted median imputer for the 231 empty-approach rows. Candidate
models were Ridge, Decision Tree, Random Forest, HistGradientBoosting, XGBoost,
k-NN, a small MLP and persistence; tree ensembles follow Breiman (2001), Ke et
al. (2017) and Chen and Guestrin (2016). K-NN and MLP were additional validation
comparisons and did not displace XGBoost.

On F4 validation, XGBoost had the best tuned MAE (4.8690), with HGB
statistically indistinguishable (4.8877). Ridge (5.0173), Decision Tree
(5.5890) and Random Forest (5.0453) trailed the boosted trees, and persistence
was clearly weaker (MAE 6.1915). The additional k-NN and MLP comparisons reached
MAE 5.1111 (RMSE 7.2928, R² 0.7818) and 5.6505 (RMSE 7.9524, R² 0.7406); both
were weaker than XGBoost and were not used to change the selected model.

Tuning selected XGBoost with `learning_rate=0.05`, `max_depth=4` and
`n_estimators=200`. Validation MAE **4.8690**, RMSE **6.8956**, R² **0.8049**.

Hyperparameters were searched with expanding-window, time-blocked
cross-validation on the training rows with a 300 s gap. Both exhaustive grid
search and a seeded randomised search were implemented. On the small grids used
here, grid search won for HGB (4.8877 versus 4.8923 for 30 random draws) and
XGBoost (4.8690 versus 4.9258 for 30 draws), so the grid-selected parameters
were kept; randomised search remains available for larger spaces.

The feature-set ablation (untuned XGBoost) was:

| Feature set | MAE | RMSE | R² |
|---|---:|---:|---:|
| F0 current counts | 5.9669 | 8.1688 | 0.7263 |
| F1 + lags/rolling | 5.0830 | 7.2736 | 0.7830 |
| F2 + queue/speed | 4.9296 | 7.0689 | 0.7950 |
| F3 + signal state | 4.9084 | 7.0396 | 0.7967 |
| **F4 + directional imbalance** | 4.9328 | 6.9777 | 0.8003 |

Lags and rolling counts again provide the large gain; queue/speed and signal
state add little. F3 was marginally better than F4 before tuning, so F4 was
retained because it was pre-registered, because tuned F4 (4.8690) was the best
result overall, and because the imbalance features aid interpretation. This is
a weak ablation justification, stated as such. The current-counts-only F0 model
(MAE 5.9669) beats persistence (6.1915), confirming that lagged history, not
the instantaneous count, carries the predictive information. The 12-step (60 s)
lag dominates permutation importance.

The HGB+XGB blend had a slightly lower MAE (4.8633 at 0.3/0.7 weights; 4.8644
equal-weight) but slightly worse RMSE and R². The paired MAE difference versus
XGBoost was −0.0058 with a 95% CI [−0.0239, +0.0137], so the blend was not
selected. Only HGB+XGB blends were tested; k-NN and MLP were not blended because
both were materially weaker on their own.

On the held-out test split, evaluated once, the selected XGBoost/F4 pipeline
achieved MAE **4.2972**, RMSE **6.1386**, R² **0.8203** and MAPE **68.46%**
(4,800 rows). MAPE is inflated by the many near-zero targets and is reported
for completeness rather than as a headline metric. The model is weakest on
`changing` (validation MAE about 9.45 and R² close to zero), which is reported
honestly rather than tuned away.

A cross-distribution check retrained **untuned** XGBoost (not the tuned selected
model) on scenario subsets under the same chronological protocol. Training on
all scenarios gave per-scenario validation MAE low 2.114, medium 3.405, high
6.169, uneven 3.579 and changing 9.397.
Training only on low+medium degraded sharply out of distribution: high 10.851
(+75.9%), uneven 16.582 (+363%) and changing 14.511 (+54%), while
in-distribution low/medium stayed at 2.028/3.541. Leaving `changing` out of
training barely changed its error (9.408), and leaving `uneven` out raised
uneven MAE from 3.579 to 5.780 (+61.5%) for the untuned model. The tuned
selected model is the one reported above. The model therefore generalises within
the demand levels it has seen but not to a busier or structurally different
regime, the expected limitation of a purely supervised predictor.

## 7. Reinforcement learning

The RL experiments use DQN (Mnih et al., 2015) with a 128×128 network, replay
buffer 10,000, batch 64, target update every 500 steps, discount 0.95, learning
rate 0.001 and epsilon decay 0.98 from 1.0 to 0.05. Training is 200 episodes of
3,600 s on `medium`, repeated for seeds 42, 542 and 1042. Evaluation is greedy on
the fixed validation grid (5 scenarios × seeds 42–45). Double DQN (van Hasselt
et al., 2016) was trained for three seeds on both S1 and S0. Double DQN S1 was
statistically indistinguishable from DQN S1 (queue 17.323 vs 17.141, waiting
354.655 s vs 361.015 s). Double DQN S0 was slightly better numerically than DQN
S0 (queue 15.637 vs 15.888, waiting 338.782 s vs 341.745 s), but the gain was
small and did not justify replacing the simpler selected DQN S0.

### Additional RL validation comparisons

The validation comparison also included S0 variants of Double DQN and
Q-Learning, plus SARSA, REINFORCE and longest-queue-first. All used the same 20
validation cells; learned agents are averaged over three training seeds, while
fixed-time and the deterministic heuristic have one 20-cell evaluation.

| Controller | Queue | Waiting (s) | Travel (s) | Throughput (veh/h) |
|---|---:|---:|---:|---:|
| Fixed time | 22.436 | 469.937 | 130.337 | 1,975.650 |
| DQN S0 | 15.888 | 341.745 | 116.165 | 1,995.383 |
| DQN S1 | 17.141 | 361.015 | 119.751 | 1,993.267 |
| Double DQN S0 | 15.637 | 338.782 | 115.528 | 1,995.683 |
| Double DQN S1 | 17.323 | 354.655 | 120.079 | 1,992.750 |
| Q-Learning S0 | 20.995 | 425.337 | 130.596 | 1,978.450 |
| Q-Learning S1 | 20.639 | 521.095 | 127.633 | 1,985.783 |
| SARSA S1 | 19.453 | 452.947 | 125.414 | 1,988.933 |
| REINFORCE S1 | 19.094 | 409.572 | 125.318 | 1,989.900 |
| Longest-queue-first | 19.776 | 394.652 | 127.874 | 1,987.400 |
| Hybrid S2 | 17.283 | 349.934 | 120.045 | 1,992.217 |

DQN S0 remains the selected RL-only controller. Double DQN S0 is a small
numerical improvement, not a replacement; the tabular, policy-gradient and
heuristic rows are validation-only evidence. Longest-queue-first is surprisingly
strong on waiting but is a non-learning rule and is not a final controller.

### State ablation

| State | Queue | Waiting (s) | Travel (s) | Throughput (veh/h) | Reward |
|---|---:|---:|---:|---:|---:|
| Fixed time | 22.436 | 469.937 | 130.337 | 1,975.650 | −16,663.2 |
| **S0** | **15.888** | **341.745** | **116.165** | **1,995.383** | **−12,015.0** |
| S1 | 17.141 | 361.015 | 119.751 | 1,993.267 | −12,778.3 |

S0 beats fixed time on queue and waiting in all 20 validation cells. S1 is
slightly better on low/high/changing and essentially tied on medium, but it
degrades on `uneven`: queue 16.84 vs 13.41 and waiting 351.3 s vs 293.1 s — a
degradation, not a collapse. The paired S1 − S0 difference is queue +1.755
[+0.275, +3.646] and waiting +32.146 [+2.991, +68.121]. The entire S0 advantage
is the uneven scenario.

Learning curves converge around episode 60 for queue and episode 100–117 for
waiting/reward. S0 has a slightly better final training level and tighter
cross-seed variance than S1. Behaviour diagnostics show both policies switch
about once per 45 s; S0 cuts the uneven north starvation from 2,531 s (fixed)
to 439.5 s, while S1 only reaches 1,022.5 s.

### Tabular Q-Learning comparison

A tabular Q-Learning agent was trained under the same environment, reward,
validation grid and reporting code, so the study compares two RL families rather
than two variants of one network. It used the S1 relative queue encoding,
hold/switch actions mapped to the through greens, a 30 s minimum hold and a
120 s maximum red. On the Poisson
validation grid it achieved queue 20.639, waiting 521.1 s, travel time 127.6 s
and throughput 1,985.8 veh/h. It did not beat fixed time overall (queue −1.80
[−4.28, +0.35], p = 0.622; waiting +51.2 s [−27.7, +136.4], p = 0.216), and it
was significantly worse than DQN S0 on every metric (queue +4.75, waiting
+179.3 s, both p < 0.001). It was worse than fixed time on `low`, `high` and
`changing`, better on `medium` and `uneven`, and remained the weakest trained
controller. Its waiting mean was also unstable across seeds (473.9, 472.0 and
617.4 s), a stability finding discussed in §11. The table has 648 entries and
the agent visits only a small fraction per seed, illustrating the
sample-efficiency limit that motivated the neural network. An S0 variant was
also checked (queue 20.995, waiting 425.337 s); it improved waiting over S1 but
remained far behind DQN S0.

The selected RL-only checkpoint is **S0, seed 1042**
(`models/rl/final_rl_only/checkpoint.pt`). Its own 20-cell Poisson validation
run records queue 15.448 and waiting 319.874 s; the S0 family mean across the
three training seeds is 15.888 / 341.745 s.

## 8. Hybrid integration

The hybrid uses the selected XGBoost/F4 predictor frozen and trains a new DQN
on S2. It is not a fine-tune of the RL-only checkpoint, so the comparison is
controlled. The predictor is copied alongside each checkpoint.

| State | Queue | Waiting (s) | Travel (s) | Throughput (veh/h) | Reward |
|---|---:|---:|---:|---:|---:|
| S0 | **15.888** | **341.745** | **116.165** | **1,995.383** | **−12,015.0** |
| S1 | 17.141 | 361.015 | 119.751 | 1,993.267 | −12,778.3 |
| S2 | 17.283 | 349.934 | 120.045 | 1,992.217 | −12,546.3 |

S2 improves on S1 for waiting (−11.1 s) but is slightly worse for queue
(+0.14) and travel (+0.29 s); none of the paired differences is significant
(queue p = 0.258, waiting p = 0.768, travel p = 0.196, reward p = 1.000). The
old S1 collapse on `uneven` is no longer present on Poisson demand: S2 records
queue 16.48 and waiting 346.8 s there. Predictions therefore change the policy
only marginally, and not enough to beat S0.

On the held-out `changing` scenario the hybrid recovers more slowly than
RL-only S0: mean recovery time 510.0 s (465, 705, 675 and 195 s across the four
seeds) versus 412.5 s (405, 480, 540 and 225 s). All runs recover, with no
censoring.

The perturbation test confirms the mechanism: phase and time-in-phase swaps
change the greedy action 35.5% and 31.9% of the time, queue swaps 3.3–4.3%,
and swapping the four SL predictions changes the action **3.8%**. That is
larger than the 1.0% seen under deterministic demand, but the network still
relies mainly on the signal state. The selected hybrid checkpoint is seed 1042.

## 9. Evaluation design

The final comparison uses the five standard scenarios and the reserved seeds
**6000–6003**, 3,600 s per cell, run once after all model selection was frozen.
No test cell is used for tuning. The SL test split was evaluated once with the
frozen predictor. The controllers are:

- fixed-time native programme;
- actuated control (10 s minimum green, 45 s maximum green, queue-based gap-out);
- RL-only DQN, S0, `models/rl/final_rl_only`;
- hybrid DQN, S2, `models/rl/hybrid/hybrid_dqn/medium_seed1042`.

The actuated 10 s minimum and 45 s maximum green are nominal bounds on the
15 s decision grid: an observed green can reach roughly 18 s or 48 s before
clearance is inserted. The agent-side `max_red: 120` guard is also a
non-binding fallback in this configuration. With `max_green: 60`, a 15 s
decision grid and at most 12 s of through-to-through clearance, the waiting
axis is red for at most about 87 s, so the guard never fires.

Metrics are mean queue, mean waiting, mean travel time, throughput and total
reward. Uncertainty is reported with a paired bootstrap over matched
(scenario, seed) cells; per-scenario tests are descriptive because there are
only four cells.

## 10. Final held-out results

The final run used the five standard scenarios and reserved seeds
`6000–6003` (20 cells per controller, 3,600 s per cell), run once after all
model selection was frozen. The SL test split had already been evaluated once
and was not rerun.

### Overall

| Controller | Queue | Waiting (s) | Travel time (s) | Throughput (veh/h) | Reward |
|---|---:|---:|---:|---:|---:|
| Fixed time | 23.325 ± 11.763 | 487.512 ± 250.690 | 132.892 ± 27.780 | 1,975.200 ± 529.711 | −17,298.2 ± 8,836.1 |
| Actuated | 17.123 ± 8.409 | 358.989 ± 212.470 | 119.273 ± 13.204 | 1,996.000 ± 531.294 | −12,725.2 ± 7,107.3 |
| Hybrid S2 | 17.388 ± 8.239 | 360.124 ± 190.481 | 120.546 ± 14.219 | 1,994.000 ± 531.024 | −12,816.1 ± 6,539.0 |
| **RL-only S0** | **16.472 ± 8.552** | **345.630 ± 205.020** | **117.219 ± 12.925** | **1,995.300 ± 529.274** | **−12,248.4 ± 6,963.1** |

RL-only S0 is numerically first (queue 16.47, waiting 345.6 s), followed by
actuated (17.12 / 359.0), hybrid S2 (17.39 / 360.1) and fixed time (23.33 /
487.5). All three adaptive controllers beat fixed time significantly: RL-only
queue −29.4% and waiting −29.1%; actuated −26.6% and −26.4%; hybrid −25.4% and
−26.1% (paired bootstrap, p ≤ 0.003; 17–20 of 20 cells on queue and waiting).

They are, however, statistically tied with each other overall. RL-only versus
actuated: queue −0.65 [−1.95, +0.57], p = 0.294; waiting −13.4 s [−38.3,
+10.4], p = 0.202. Hybrid versus actuated: queue +0.27 [−0.62, +1.17],
p = 0.701; waiting +1.1 s [−20.1, +22.2], p = 1.000. Hybrid versus RL-only:
travel time +3.33 s (p = 0.0385, nominally worse but not robust to
multiple-comparison correction), queue +0.92 (p = 0.090) and waiting +14.5 s
(p = 0.181, not significant).

The tie hides a clear scenario split. RL-only beats actuated on `medium`
(queue −2.55, waiting −58.9 s) and `uneven` (queue −4.86, waiting −73.9 s) in
all four cells, while actuated beats RL-only on `low` (queue +1.30, waiting
+39.8 s) and `changing` (queue +2.08, waiting +39.6 s); `high` is tied. The
research question is therefore answered negatively: supervised predictions do
not improve on RL-only, and the learned controller does not significantly
outperform a well-tuned conventional actuated controller overall.

### Per scenario (queue / waiting, s)

| Scenario | Fixed time | Actuated | Hybrid S2 | RL-only S0 |
|---|---:|---:|---:|---:|
| low | 6.565 / 128.865 | **3.791 / 43.826** | 5.056 / 82.970 | 5.094 / 83.640 |
| medium | 17.764 / 369.860 | 17.835 / 346.802 | 15.728 / 294.376 | **15.286 / 287.899** |
| high | 36.695 / 790.283 | 29.180 / 687.695 | **29.170 / 641.675** | 29.947 / 674.278 |
| uneven | 34.477 / 702.428 | 18.531 / 367.452 | 17.941 / 379.613 | **13.674 / 293.563** |
| changing | 21.123 / 446.123 | **16.276 / 349.168** | 19.045 / 401.988 | 18.358 / 388.773 |

The scenario split is not uniform. RL-only S0 wins queue and waiting on
`medium` and `uneven`; actuated wins `low` and `changing`; `high` is essentially
tied, with the hybrid narrowly best on queue and waiting. On `uneven`, RL-only
records 13.674 / 293.563, hybrid 17.941 / 379.613 and fixed time 34.477 /
702.428. The hybrid's uneven result is a consistent disadvantage, not a
collapse, and the per-scenario tests are descriptive because each has only four
cells.

### Paired comparisons

Paired bootstrap over the 20 matched test cells (10,000 resamples), A minus B.
Negative queue/waiting/travel differences favour A; positive throughput/reward
differences favour A. All six pairs are in `results/final/final_paired.csv`; the
three tables below cover the main research comparisons.

**RL-only S0 − fixed time:**

| Metric | Mean difference | 95% CI | A better cells | Wilcoxon p |
|---|---:|---:|---:|---:|
| Queue | −6.853 | [−10.370, −3.797] | 20/20 | <0.001 |
| Waiting | −141.881 | [−206.278, −84.308] | 20/20 | <0.001 |
| Travel time | −15.673 | [−26.438, −6.038] | 18/20 | <0.001 |
| Throughput | +20.1 | [+6.75, +36.0] | 17/20 | 0.00944 |
| Reward | +5,049.8 | [+2,929.9, +7,472.8] | 20/20 | <0.001 |

**Hybrid S2 − fixed time:**

| Metric | Mean difference | 95% CI | A better cells | Wilcoxon p |
|---|---:|---:|---:|---:|
| Queue | −5.937 | [−8.803, −3.383] | 19/20 | <0.001 |
| Waiting | −127.388 | [−178.752, −80.596] | 19/20 | <0.001 |
| Travel time | −12.346 | [−20.795, −4.806] | 16/20 | 0.00271 |
| Throughput | +18.8 | [+6.40, +33.25] | 17/20 | 0.0221 |
| Reward | +4,482.1 | [+2,750.2, +6,403.4] | 20/20 | <0.001 |

**Hybrid S2 − RL-only S0:**

| Metric | Mean difference | 95% CI | A better cells | Wilcoxon p |
|---|---:|---:|---:|---:|
| Queue | +0.916 | [+0.012, +1.865] | 6/20 | 0.0898 |
| Waiting | +14.494 | [−6.369, +35.412] | 6/20 | 0.1815 |
| Travel time | +3.327 | [+0.627, +6.483] | 5/20 | 0.0385 |
| Throughput | −1.300 | [−4.300, +1.300] | 8/20 | 0.5513 |
| Reward | −567.7 | [−1,317.9, +124.1] | 6/20 | 0.1187 |

The hybrid is worse than RL-only in direction on queue, waiting and travel, but
only the travel difference is nominally significant (p=0.0385). It does not
survive a Bonferroni correction across the six adaptive comparisons
(0.0385 × 6 = 0.231), so it should be described as suggestive, not definitive.
The queue and waiting differences are not significant. The honest conclusion is
that the forecast did not improve the learned policy, not that the hybrid is
catastrophically worse. Per-scenario comparisons have only four cells each and
are descriptive; the 20-cell overall tests are the main uncertainty statement.

## 11. Discussion

The validation evidence supports a clear answer to the research question. RL
can substantially improve on fixed-time control, but the benefit is not
uniform: S0 wins on queue and waiting overall, S1 wins some low/high/changing
cells, and S2 is worse on `uneven` but does not collapse. The hybrid's
residual disadvantage is not caused by the supervised model. It is a
state/feature limitation: time-in-phase and four future count predictions do not
give the agent a usable representation of which approach is starving, and the
scalar reward can trade a long north queue against several short queues
elsewhere.

The hybrid is therefore a negative result for the chosen S2 design, not a
failed implementation. The predictor is accurate on the held-out test
(MAE 4.30, R² 0.82), but its outputs change the greedy action only 3.8% of the
time. A 300 s horizon is also much longer than the 15 s decision interval, and
four scalar counts discard the queue/waiting information that would make the
forecast actionable.

The actuated controller is a strong conventional baseline: it matches RL-only
statistically overall, wins on `low` and `changing`, and loses on `medium` and
`uneven`. The RL-only S0 controller is the best numerical controller and the
appropriate RL-only finalist, but its advantage over actuated is not
significant. The hybrid remains a required comparison and is reported as
trained, not as a claimed improvement.

### Limitations and threats to validity

**Demand variability is simulated, not calibrated.** Since SIM-1, each run draws
independent Poisson arrivals from the scenario's hourly rate, so the four seeds
are genuine demand realisations rather than near-duplicates. The rates themselves remain engineering settings, not estimates from Malaysian
traffic counts. They were selected under the earlier deterministic arrivals, so
the 700 veh/h `high` rate now sits near capacity (93–98% of demand served) and
should be read as a stress case rather than a typical peak. Absolute queue and
waiting values should not be read as forecasts of a specific real junction. Matched seeds still
give paired comparisons, and the seeds used for the final test were generated
after model freeze.

**Some training artefacts were not retained.** The original Q-Learning sweep
checkpoints are absent, although the selected configuration is documented in
§7 and the re-run Q-Learning checkpoints are retained.
The S1 state-ablation checkpoints are now retained under
`models/rl/ablation_s1/`, so the S0/S1 table can be re-evaluated without
retraining.

**Tabular Q-Learning was unstable across seeds.** Its validation waiting was
473.9, 472.0 and 617.4 s for seeds 42, 542 and 1042, while queue was more stable
(20.07–22.17). A full 200-episode rerun of seed 1042 reproduced the same policy
and metrics exactly, so the spread is a genuine optimisation outcome, not a
machine-load or interruption artefact.

**The default test suite is hermetic.** `pytest -q` deselects nine tests marked
`integration`; those separately cover generated data and real SUMO, including a
full-episode signal-safety test. The default run passes without `data/processed/`
or a SUMO installation.

## 12. Conclusion and future work

The project delivered an end-to-end pipeline: simulation and scenario
generation, a 57,600-row observation dataset, a tuned XGBoost/F4 predictor,
DQN and tabular RL controllers, feature and state ablations, a hybrid S2
controller, behaviour diagnostics, recovery analysis, a reproducible final
evaluation and a resumable wrapper that runs the whole sequence.

The main conclusion is that **all three adaptive controllers beat fixed time,
but they are statistically tied with each other overall.** RL-only S0 is
numerically best (queue −29.4%, waiting −29.1%), actuated is close behind
(−26.6%/−26.4%), and the S2 hybrid does not improve on RL-only (−25.4%/−26.1%;
nominally worse travel time, p≈0.038, not robust to Bonferroni correction
(0.038×6≈0.231)). Future work should:

- add a fairness or max-queue term to the reward;
- give the hybrid explicit queue/waiting forecasts and uncertainty;
- use a shorter, decision-aligned prediction horizon;
- test a recurrent or history-aware policy;
- extend to multiple intersections and coordinated signals;
- tune actuated timings and evaluate robustness to sensor loss and
  distribution shift.

## 13. Reproducibility

```powershell
# Show the full-project plan without executing or writing anything
.venv\Scripts\python.exe -m experiments.full_pipeline --dry-run

# Data preparation, selected training, final evaluation and tests
.venv\Scripts\python.exe -m experiments.full_pipeline

# Reuse the selected models and run the remaining stages
.venv\Scripts\python.exe -m experiments.full_pipeline --skip-training

# Default hermetic suite
.venv\Scripts\python.exe -m pytest -q

# Opt-in integration suite (SUMO and generated data required)
.venv\Scripts\python.exe -m pytest -q -m integration

# Final one-shot comparison only (skips existing outputs; test split is guarded)
.venv\Scripts\python.exe -m experiments.run_final_evaluation --stage all

# Aggregate saved outputs only
.venv\Scripts\python.exe -m experiments.run_final_evaluation --stage aggregate
```

The wrapper calls the existing entry points rather than duplicating them. It
skips existing data, checkpoints and results unless `--overwrite` is passed, and
it never uses the reserved final seeds for model selection.

Key outputs:

- `results/final/final_summary.csv`
- `results/final/final_by_scenario.csv`
- `results/final/final_paired.csv`
- `results/final/final_tables.md`
- `results/final/final_overall.png`
- `results/final/final_by_scenario.png`
- `results/sl/metrics/F4/xgboost_test.json`
- `results/rl/analysis/hybrid/learning_curves.csv`

Configurations and checkpoints are in `configs/final.yaml` and `models/`.
Results, models and generated routes are gitignored; they are regenerated by
the commands above.

## 14. References

1. Abdoos, M., & Bazzan, A. L. C. (2021). Hierarchical traffic signal optimization using reinforcement learning and traffic prediction with long-short term memory. *Expert Systems with Applications*, 171, 114580. <https://doi.org/10.1016/j.eswa.2021.114580>
2. Agafonov, A. A., & Myasnikov, V. V. (2022). Hybrid prediction-based approach for traffic signal control problem. *Optical Memory and Neural Networks*, 31(3), 277–287. <https://doi.org/10.3103/S1060992X2203002X>
3. Ault, J., & Sharon, G. (2021). Reinforcement learning benchmarks for traffic signal control. *Proceedings of the NeurIPS 2021 Datasets and Benchmarks Track*.
4. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32. <https://doi.org/10.1023/A:1010933404324>
5. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794. <https://doi.org/10.1145/2939672.2939785>
6. Efron, B. (1979). Bootstrap methods: Another look at the jackknife. *The Annals of Statistics*, 7(1), 1–26. <https://doi.org/10.1214/aos/1176344552>
7. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems*, 30, 3146–3154.
8. López, P. A., Wiessner, E., Behrisch, M., Bieker-Walz, L., Erdmann, J., Flötteröd, Y.-P., et al. (2018). Microscopic traffic simulation using SUMO. *2018 21st International Conference on Intelligent Transportation Systems (ITSC)*, 2575–2582. <https://doi.org/10.1109/ITSC.2018.8569938>
9. Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518(7540), 529–533. <https://doi.org/10.1038/nature14236>
10. Papageorgiou, M., Kiakaki, C., Dinopoulou, V., Kotsialos, A., & Wang, Y. (2003). Review of road traffic control strategies. *Proceedings of the IEEE*, 91(12), 2043–2067. <https://doi.org/10.1109/JPROC.2003.819610>
11. Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *Advances in Neural Information Processing Systems*, 32, 8024–8035.
12. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
13. van Hasselt, H., Guez, A., & Silver, D. (2016). Deep reinforcement learning with double Q-learning. *Proceedings of the AAAI Conference on Artificial Intelligence*, 30(1), 2094–2100.
14. Vlahogianni, E. I., Karlaftis, M. G., & Golias, J. C. (2014). Short-term traffic forecasting: Where we are and where we're going. *Transportation Research Part C: Emerging Technologies*, 43, 3–19. <https://doi.org/10.1016/j.trc.2014.01.005>
15. Webster, F. V. (1958). *Traffic signal settings* (Road Research Technical Paper No. 39). HMSO.
16. Wei, H., Zheng, G., Gayah, V., & Li, Z. (2021). Recent advances in reinforcement learning for traffic signal control. *ACM SIGKDD Explorations Newsletter*, 22(2), 12–18. <https://doi.org/10.1145/3447556.3447565>
17. Wei, H., Zheng, G., Yao, H., & Li, Z. (2018). IntelliLight: A reinforcement learning approach for intelligent traffic light control. *Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, 2496–2505. <https://doi.org/10.1145/3219819.3220096>
18. Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics Bulletin*, 1(6), 80–83. <https://doi.org/10.2307/3001968>

**Software and documentation**

- Eclipse SUMO, version 1.28.0. <https://eclipse.dev/sumo/>
- TraCI documentation. <https://eclipse.dev/sumo/docs/TraCI/>
- scikit-learn documentation. <https://scikit-learn.org/>
- PyTorch documentation. <https://pytorch.org/>
