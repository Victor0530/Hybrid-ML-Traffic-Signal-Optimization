# Hybrid State Redesign: S0P DQN

This note documents why the hybrid controller's state representation was
revised, how the revised controller was validated, and how it performed on a
fresh held-out evaluation. It is a technical design record, not a second final
results section. The official controller comparison is in
[`final_report.md`](final_report.md).

## 1. Why the state was revisited

The original hybrid used state **S1P** (previously called **S2**): the S1 vector
plus four 300 s-ahead XGBoost/F4 predictions. On the validation grid, S1P was
worse than the simpler RL-only S0 controller:

| Controller | Queue | Waiting (s) | Travel (s) | Throughput (veh/h) |
|---|---:|---:|---:|---:|
| DQN S0 (RL-only) | 15.888 | 341.745 | 116.165 | 1,995.383 |
| DQN S1 | 17.141 | 361.015 | 119.751 | 1,993.267 |
| DQN S1P (old S2 hybrid) | 17.283 | 349.934 | 120.045 | 1,992.217 |

The S1 ablation added raw `time_in_phase` to the state. It was the main source
of the regression: S0 beat S1 significantly on queue and travel. S1P partly
recovered the loss by adding predictions, but it did not close the gap to S0.
That pattern suggested the hybrid design was being penalised by the time
feature, not by the forecast itself.

## 2. State definitions

| State | Size | Contents |
|---|---:|---|
| **S0** | 20 | Four approach counts, queues and mean speeds, plus the eight phase one-hot values. |
| **S1** | 21 | S0 plus raw `time_in_phase`. |
| **S0P** | 24 | S0 plus four 300 s-ahead predictions. No `time_in_phase`. |
| **S1P** | 25 | S1 plus four predictions. This is the old S2 vector. |

`S2` is retained only as a legacy input alias for old checkpoints and configs.
New checkpoints save `S1P`, and the code canonicalises `S2` to `S1P` on load.
The final hybrid uses **S0P**, so it receives current traffic and the four
forecasts but not the raw phase-elapsed scalar.

The predictor is unchanged: XGBoost/F4, 41 features, 300 s horizon, 5 s sampling.
The predictor itself still uses `time_in_phase` to build its F4 input row; S0P
only removes that scalar from the RL state vector.

## 3. Validation comparison

The comparison used the same 20 validation cells as the earlier state ablation:
five scenarios × seeds 42–45, 3,600 s per cell. Learned controllers were averaged
over three training seeds (42, 542, 1042); fixed time is a reference.

| State | Algorithm | Queue | Waiting (s) | Travel (s) | Throughput (veh/h) |
|---|---|---:|---:|---:|---:|
| S0 | DQN | 15.888 | 341.745 | 116.165 | 1,995.383 |
| S0 | Double DQN | 15.637 | 338.782 | 115.528 | 1,995.683 |
| **S0P** | **DQN** | **15.479** | **326.573** | **115.423** | **1,997.350** |
| S0P | Double DQN | 15.947 | 336.044 | 116.711 | 1,996.433 |
| S1 | DQN | 17.141 | 361.015 | 119.751 | 1,993.267 |
| S1 | Double DQN | 17.323 | 354.655 | 120.079 | 1,992.750 |
| S1P | DQN (old S2) | 17.283 | 349.934 | 120.045 | 1,992.217 |
| S1P | Double DQN | 16.358 | 346.445 | 117.887 | 1,995.567 |

S0P DQN was numerically best on every reported metric. It also beat the old S1P
DQN significantly on queue, travel, throughput and reward; the waiting
difference was nominal only. The improvement over S0 DQN, however, was not
statistically significant: travel −0.742 s (95% CI [−2.453, +0.567], p=0.812,
10/20 cells better), queue −0.409 (CI [−1.332, +0.217], p=0.869), waiting
−15.172 s (CI [−42.078, +2.217], p=0.452). S0P therefore removed the old hybrid
penalty and made the hybrid competitive with RL-only, but it did not establish a
robust advantage over RL-only on validation.

## 4. Double DQN decision

Double DQN was tested as a second target rule under the same protocol. On S0P it
was worse than S0P DQN on queue (+0.468, 95% CI [+0.119, +0.893]) and travel
(+1.288 s, CI [+0.476, +2.228]); waiting was +9.471 s (p=0.177). On S1P it
improved the old hybrid on travel and queue, but still trailed S0P DQN. On S0,
Double DQN and DQN were statistically tied (travel −0.637 s, CI [−1.729, +0.297]).
Double DQN adds a target-network forward pass and roughly 30% more training time
without a credible gain on the selected state, so the final controllers use DQN.
Double DQN results remain validation-only evidence.

## 5. Fresh held-out evaluation

After the state design was frozen, the four final controllers were evaluated on
a fresh holdout: five scenarios × seeds **7000–7003**, 3,600 s per cell, 20
matched cells per controller. The old `6000–6003` S1P result is retained as
pre-redesign evidence and is not mixed with these cells.

| Controller | Queue | Waiting (s) | Travel (s) | Throughput (veh/h) | Reward |
|---|---:|---:|---:|---:|---:|
| Fixed time | 22.101 | 459.197 | 129.633 | 1,975.90 | −16,324.975 |
| Actuated | 17.402 | 365.688 | 120.212 | 1,995.55 | −12,953.070 |
| **S0 DQN RL-only** | 15.731 | 329.565 | 115.786 | **1,998.35** | −11,685.015 |
| **S0P DQN hybrid** | **15.218** | **320.238** | **114.626** | 1,997.55 | **−11,337.960** |

All three adaptive controllers beat fixed time strongly. The hybrid is
numerically best on queue, waiting and travel; RL-only is 0.8 veh/h higher on
throughput.

Paired hybrid − RL-only comparisons over the 20 cells:

| Metric | Mean difference | 95% CI | Hybrid better | Wilcoxon p |
|---|---:|---:|---:|---:|
| Queue | −0.513 | [−0.956, −0.114] | 12/20 | 0.0395 |
| Waiting | −9.327 s | [−18.186, −0.261] | 13/20 | 0.0569 |
| Travel | −1.160 s | [−2.360, −0.199] | 11/20 | 0.0448 |
| Throughput | −0.800 | [−2.950, +1.300] | 7/20 | 0.5123 |
| Reward | +347.055 | [+69.931, +634.546] | 13/20 | 0.0395 |

Queue, travel and reward are nominally significant, but none survives a
Bonferroni correction across the six adaptive comparisons (0.05/6 = 0.00833).
The waiting interval excludes zero but the Wilcoxon test does not reach 0.05.
The defensible conclusion is that S0P removed the old hybrid deficit and is
numerically ahead, but the advantage over RL-only is small and not robust to
multiple-comparison correction.

## 6. Limitations

- The fresh holdout is a second, confirmatory holdout after a design revision.
  It was not pre-registered, and it is disclosed as such.
- The old `6000–6003` result remains part of the record; it is not replaced or
  hidden.
- The S0P comparison changes the state vector and retrains the hybrid. It
  isolates the time-feature removal better than the old S1P design, but it is
  still a joint state/training change.
- The 20-cell evaluation has limited power; per-scenario tests are descriptive.
- No further holdout should be run to obtain a more convenient result.

## 7. Reproduction

The final hybrid checkpoint is:

```text
models/rl/hybrid/hybrid_dqn_s0_predictions/medium_seed1042/
```

It contains `checkpoint.pt` and `predictor.joblib`. The final evaluation is
driven by `configs/final.yaml`; the final controller set is fixed, actuated,
S0 DQN RL-only and S0P DQN hybrid. The old result is archived under
`results/final_before_state_redesign/`.

The state-comparison artifacts remain under `results/rl/state_comparison/` and the
selected checkpoint directories. They are development evidence, not official
held-out results.
