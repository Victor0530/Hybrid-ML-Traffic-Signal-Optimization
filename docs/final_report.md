# Adaptive Traffic Signal Optimisation System — Final Report

**Project:** Hybrid supervised learning + reinforcement learning for adaptive
traffic signal control at a single four-way SUMO intersection.

**Status:** M1–M6 complete; final held-out comparison run once on reserved
seeds. Detailed evidence is in `docs/m3_sl_final.md`, `docs/m4_rl_final.md`,
`docs/m5_hybrid_final.md`, `docs/fixed_time_baseline.md` and the saved outputs
under `results/`.

## 1. Overview

This project compares three controllers on the same four-way intersection and
demand scenarios:

1. a native 90 s fixed-time programme;
2. a DQN reinforcement-learning controller using current traffic state (S0);
3. a hybrid controller that adds frozen supervised-learning predictions of
   future approach counts to the RL state (S2).

The main finding is that the **RL-only S0 controller is the strongest
controller** on both validation and the held-out test. On the final test it
reduces queue by 29.5% and waiting by 36.8% relative to fixed time. The hybrid
is a valid and fully trained comparison, but its four 300 s-ahead count
predictions do not materially change the learned policy: S2 is statistically
indistinguishable from S1, and both inherit a severe failure on the asymmetric
`uneven` scenario. The fixed-time controller remains competitive on recovery
time and is the best reference for low demand.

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
auditable and independent of sensors. Actuated control improves it by extending
green when detectors show demand, but it remains a local heuristic and can
still waste green under directional imbalance.

Reinforcement learning can learn a policy directly from simulated interaction.
DQN is a practical choice for a compact discrete action space and a small
state vector. Its weaknesses are sample cost, sensitivity to reward scaling and
the difficulty of representing non-stationary demand.

Short-horizon forecasting can supply information that the current state does
not contain. Gradient-boosted trees are strong tabular forecasters and provide
a frozen, deterministic component that is easy to audit. The hybrid therefore
uses a frozen HistGradientBoosting model to predict counts 300 s ahead, and
lets the DQN decide whether those predictions are useful.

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

## 5. Simulation, scenarios and data

The canonical dataset contains 20 runs: five scenarios × four seeds (42–45),
one simulated hour per run, 5 s sampling. It has 57,600 observation rows
(2,880 per run), no missing values, no duplicate keys and no unmapped arrivals.

| Scenario | Demand (veh/h/approach) | Purpose |
|---|---:|---|
| low | 300 | sanity / under-saturated |
| medium | 600 | training and normal demand |
| high | 700 | near-capacity but stable |
| uneven | north 800, west 600, south/east 250 | asymmetric stress test |
| changing | 400 → 800 at 1,800 s → 400 at 2,700 s | step response and recovery |

The fixed-time baseline shows the expected pattern: low/medium/high remain
stable, `uneven` builds a long north queue (last-10-minute mean 37.7 vehicles),
and `changing` recovers after the drop. This makes `uneven` the key test of
whether a controller can reallocate green, and `changing` the key test of
adaptation and recovery.

## 6. Supervised learning

The target is vehicle count 300 s ahead, one value per direction. The split is
chronological with a 300 s embargo:

- train: through 1,800 s;
- validation: 2,105–2,700 s;
- test: 3,005–3,300 s, evaluated once after model selection.

Preprocessing is fit on training data only. Candidate models were Ridge,
Decision Tree, Random Forest, HistGradientBoosting, XGBoost and persistence.
On F4 validation, HGB had the best MAE (2.6297) and RMSE (5.9836); Ridge had a
higher R² but worse absolute errors, and persistence was clearly weaker
(MAE 4.9831).

Tuning selected HGB with `learning_rate=0.12`, `max_iter=300`,
`max_leaf_nodes=10` and `early_stopping=false`. Validation improved to MAE
**2.5798**, RMSE **5.7665**, R² **0.8213**.

The feature-set ablation was:

| Feature set | MAE | RMSE | R² |
|---|---:|---:|---:|
| F0 current counts | 5.2163 | 7.9522 | 0.6602 |
| F1 + lags/rolling | 2.6641 | 6.0914 | 0.8006 |
| F2 + queue/speed | 2.6645 | 6.0779 | 0.8015 |
| F3 + signal state | 2.6610 | 6.0860 | 0.8010 |
| **F4 + directional imbalance** | **2.5798** | **5.7665** | **0.8213** |

Lags and rolling counts provide the large gain; queue/speed and signal state
add little; cross-direction imbalance gives the final improvement. The 12-step
lag dominates permutation importance.

The HGB+RF blend had a slightly lower MAE (2.5512) but worse RMSE (5.9530) and
R² (0.8096). The paired MAE difference versus HGB was −0.0286 with a 95% CI
[−0.0631, +0.0132], so the blend was not selected.

On the held-out test split, evaluated once, the selected HGB/F4 pipeline
achieved MAE **1.6917**, RMSE **3.4851**, R² **0.9328** and MAPE **19.00%**
(4,800 rows). The model is weakest on `changing` (validation MAE about 8.08 and
negative R²), which is reported honestly rather than tuned away.

## 7. Reinforcement learning

The RL experiments use DQN with a 128×128 network, replay buffer 10,000, batch
64, target update every 500 steps, discount 0.95, learning rate 0.001 and
epsilon decay 0.98 from 1.0 to 0.05. Training is 200 episodes of 3,600 s on
`medium`, repeated for seeds 42, 542 and 1042. Evaluation is greedy on the fixed
validation grid (5 scenarios × seeds 42–45).

### State ablation

| State | Queue | Waiting (s) | Travel (s) | Throughput (veh/h) | Reward |
|---|---:|---:|---:|---:|---:|
| Fixed time | 17.273 | 352.042 | 119.141 | 1,991.150 | −12,594.5 |
| **S0** | **12.673** | **235.485** | **109.515** | **2,007.117** | **−8,693.1** |
| S1 | 14.428 | 267.631 | 116.198 | 2,001.533 | −9,885.8 |

S0 beats fixed time on queue and waiting in all 20 validation cells. S1 is
slightly better on low/high/changing and essentially tied on medium, but it
collapses on `uneven`: queue 21.32 vs 11.90 and waiting 412.5 s vs 232.3 s.
The paired S1 − S0 difference is queue +1.755 [+0.275, +3.646] and waiting
+32.146 [+2.991, +68.121]. The entire S0 advantage is the uneven scenario.

Learning curves converge around episode 60 for queue and episode 100–117 for
waiting/reward. S0 has a slightly better final training level and tighter
cross-seed variance than S1. Behaviour diagnostics show both policies switch
about once per 45 s; S0 cuts the uneven north starvation from 2,531 s (fixed)
to 439.5 s, while S1 only reaches 1,022.5 s.

The selected RL-only checkpoint is **S0, seed 542**
(`models/rl/final_rl_only/checkpoint.pt`), with validation queue 12.507 and
waiting 231.377.

## 8. Hybrid integration

The hybrid uses the selected HGB/F4 predictor frozen and trains a new DQN on
S2. It is not a fine-tune of the RL-only checkpoint, so the comparison is
controlled. The predictor is copied alongside each checkpoint.

| State | Queue | Waiting (s) | Travel (s) | Throughput (veh/h) | Reward |
|---|---:|---:|---:|---:|---:|
| S0 | **12.673** | **235.485** | **109.515** | **2,007.117** | **−8,693.1** |
| S1 | 14.428 | 267.631 | 116.198 | 2,001.533 | −9,885.8 |
| S2 | 14.333 | 265.989 | 115.979 | 2,001.433 | −9,823.8 |

S2 is slightly better than S1 on low, high, changing and medium, but the
differences are negligible. The paired S2 − S1 difference is queue −0.094
[−0.189, −0.008], waiting −1.641 [−3.670, +0.455], travel −0.219 [−0.433,
−0.021] and reward +61.995 [−8.192, +131.671]. Only queue and travel exclude
zero, and the practical effect is tiny. On `uneven`, S2 inherits the S1
collapse: queue 21.13 vs 11.90 and waiting 411.8 s vs 232.3 s.

The hybrid does recover slightly faster after the `changing` demand drop:
326.25 s vs 341.25 s for S0/S1 and 318.75 s for fixed time. All four hybrid
runs recover, with no censoring.

The perturbation test shows why S2 does not help: phase and time-in-phase swaps
change the greedy action 35.1% of the time, queue swaps 1.7–1.8%, and swapping
the four SL predictions changes the action only **1.0%** overall (3.6% on
`uneven`). The network relies on the signal state, not on the forecast. The
selected hybrid checkpoint is seed 42.

## 9. Evaluation design

The final comparison uses the five standard scenarios and the reserved seeds
**5000–5003**, 3,600 s per cell, run once after all model selection was frozen.
No test cell is used for tuning. The SL test split was evaluated once with the
frozen predictor. The controllers are:

- fixed-time native programme;
- RL-only DQN, S0, `models/rl/final_rl_only`;
- hybrid DQN, S2, `models/rl/hybrid/hybrid_dqn/medium_seed42`.

Metrics are mean queue, mean waiting, mean travel time, throughput and total
reward. Uncertainty is reported with a paired bootstrap over matched
(scenario, seed) cells; per-scenario tests are descriptive because there are
only four cells.

## 10. Final held-out results

The final run used the five standard scenarios and reserved seeds
`5000–5003` (20 cells per controller, 3,600 s per cell). It completed in
679.4 s. The SL test split had already been evaluated once and was not rerun.
The full test suite passed (**179 tests**).

### Overall

| Controller | Queue | Waiting (s) | Travel time (s) | Throughput (veh/h) | Reward |
|---|---:|---:|---:|---:|---:|
| Fixed time | 17.475 ± 7.929 | 357.919 ± 160.970 | 120.021 ± 23.550 | 1,991.000 ± 536.328 | −12,784.1 ± 5,759.8 |
| Hybrid S2 | 14.084 ± 5.242 | 266.144 ± 118.026 | 114.619 ± 13.626 | 2,003.650 ± 532.270 | −9,767.7 ± 4,081.3 |
| **RL-only S0** | **12.317 ± 4.443** | **226.252 ± 93.307** | **108.634 ± 7.489** | **2,008.700 ± 531.422** | **−8,386.1 ± 3,296.6** |

The held-out ranking matches validation: RL-only S0 first, hybrid S2 second,
fixed time third. Relative to fixed time, RL-only S0 reduces queue by **29.5%**,
waiting by **36.8%** and travel time by **9.5%**, with a **0.9%** throughput
gain. Hybrid S2 reduces queue by **19.4%** and waiting by **25.6%**, but is
behind RL-only S0 on every aggregate metric.

### Per scenario (queue / waiting, s)

| Scenario | Fixed time | Hybrid S2 | RL-only S0 |
|---|---:|---:|---:|
| low | 6.677 / 133.533 | 4.960 / 75.470 | **4.894 / 74.593** |
| medium | 13.865 / 277.663 | 12.409 / 210.256 | **12.409 / 210.237** |
| high | 17.470 / 358.545 | 16.190 / 292.512 | **16.077 / 289.540** |
| uneven | 30.317 / 606.206 | 19.325 / 400.103 | **11.113 / 213.528** |
| changing | 19.049 / 413.647 | 17.536 / 352.379 | **17.092 / 343.360** |

RL-only S0 wins queue and waiting in all five scenarios. The largest gain is
`uneven`: queue 11.11 vs 19.33 for the hybrid and 30.32 for fixed time, and
waiting 213.5 s vs 400.1 s and 606.2 s. The hybrid is close to S0 on low,
medium and high, but its `uneven` failure remains large.

### Paired comparisons

Paired bootstrap over the 20 matched test cells (10,000 resamples), A minus B.
Negative queue/waiting/travel differences favour A; positive throughput/reward
differences favour A.

**RL-only S0 − fixed time:**

| Metric | Mean difference | 95% CI | A better cells | Wilcoxon p |
|---|---:|---:|---:|---:|
| Queue | −5.159 | [−8.588, −2.389] | 20/20 | <0.001 |
| Waiting | −131.667 | [−194.873, −80.443] | 20/20 | <0.001 |
| Travel time | −11.387 | [−21.923, −2.868] | 15/20 | 0.021 |
| Throughput | +17.700 | [+6.050, +32.051] | 17/20 | 0.001 |
| Reward | +4,398.1 | [+2,509.5, +6,636.5] | 20/20 | <0.001 |

**Hybrid S2 − fixed time:**

| Metric | Mean difference | 95% CI | A better cells | Wilcoxon p |
|---|---:|---:|---:|---:|
| Queue | −3.391 | [−5.223, −1.887] | 20/20 | <0.001 |
| Waiting | −91.775 | [−120.284, −68.569] | 20/20 | <0.001 |
| Travel time | −5.402 | [−10.493, −1.139] | 11/20 | 0.294 |
| Throughput | +12.650 | [+4.300, +22.900] | 17/20 | <0.001 |
| Reward | +3,016.5 | [+2,107.6, +4,078.2] | 20/20 | <0.001 |

**Hybrid S2 − RL-only S0:**

| Metric | Mean difference | 95% CI | Wilcoxon p |
|---|---:|---:|---:|
| Queue | +1.767 | [+0.480, +3.337] | 0.020 |
| Waiting | +39.893 | [+10.675, +75.845] | 0.031 |
| Travel time | +5.985 | [+1.676, +11.310] | 0.020 |
| Throughput | −5.050 | [−9.250, −1.400] | 0.038 |
| Reward | −1,381.570 | [−2,612.171, −396.829] | 0.027 |

The hybrid is significantly worse than RL-only S0 overall. On `uneven` alone,
hybrid − S0 is queue **+8.212** [+7.858, +8.681], waiting **+186.575**
[+169.495, +209.322], travel **+28.083** [+26.918, +29.089] and reward
**−6,448.8** [−7,125.2, −5,950.4]. Per-scenario tests have only four cells and
are descriptive; the 20-cell overall tests are the main uncertainty statement.

The full tables and figures are in `results/final/final_tables.md`,
`final_paired.csv`, `final_overall.png` and `final_by_scenario.png`.


## 11. Discussion

The validation evidence supports a clear answer to the research question. RL
can substantially improve on fixed-time control, but the benefit is not
uniform: S0 wins on queue and waiting overall and in every validation cell,
while S1 and S2 fail on asymmetric demand. The failure is not caused by the
supervised model. It is a state/feature limitation: time-in-phase and four
future count predictions do not give the agent a usable representation of
which approach is starving, and the scalar reward can trade a long north queue
against several short queues elsewhere.

The hybrid is therefore a negative result for the chosen S2 design, not a
failed implementation. The predictor is accurate on the held-out test
(MAE 1.69, R² 0.93), but its outputs change the greedy action only 1% of the
time. A 300 s horizon is also much longer than the 15 s decision interval, and
four scalar counts discard the queue/waiting information that would make the
forecast actionable.

The fixed-time controller remains a strong baseline: it is competitive at low
demand and recovers slightly faster after the demand drop. The RL-only S0
controller is the best overall validation controller and the appropriate
RL-only finalist. The hybrid remains a required comparison and is reported as
trained, not as a claimed improvement.

## 12. Conclusion and future work

The project delivered an end-to-end pipeline: simulation and scenario
generation, a 57,600-row observation dataset, a tuned HGB/F4 predictor, a DQN
controller, a state ablation, a hybrid S2 controller, behaviour diagnostics,
recovery analysis and a reproducible final evaluation entry point.

The main conclusion is that **S0 RL-only is the strongest controller in this
study**, while the S2 hybrid does not improve on S1 and inherits its uneven
failure. Future work should:

- add a fairness or max-queue term to the reward;
- give the hybrid explicit queue/waiting forecasts and uncertainty;
- use a shorter, decision-aligned prediction horizon;
- test a recurrent or history-aware policy;
- add an actuated baseline and multiple intersections;
- evaluate robustness to sensor loss and distribution shift.

## 13. Reproducibility

```powershell
# Full test suite
.venv\Scripts\python.exe -m pytest -q

# Final one-shot comparison (skips existing outputs; test split is guarded)
.venv\Scripts\python.exe -m experiments.run_all --stage all

# Aggregate saved outputs only
.venv\Scripts\python.exe -m experiments.run_all --stage aggregate
```

Key outputs:

- `results/final/final_summary.csv`
- `results/final/final_by_scenario.csv`
- `results/final/final_paired.csv`
- `results/final/final_tables.md`
- `results/final/final_overall.png`
- `results/final/final_by_scenario.png`
- `results/sl/metrics/F4/hist_gradient_boosting_test.json`
- `results/rl/analysis/m5/learning_curves.csv`

Configurations and checkpoints are in `configs/final.yaml` and `models/`.
Results, models and generated routes are gitignored; they are regenerated by
the commands above.

## 14. References

- Eclipse SUMO documentation: <https://eclipse.dev/sumo/>
- TraCI documentation: <https://eclipse.dev/sumo/docs/TraCI/>
- scikit-learn: <https://scikit-learn.org/>
- PyTorch: <https://pytorch.org/>
- Gymnasium: <https://gymnasium.farama.org/>
