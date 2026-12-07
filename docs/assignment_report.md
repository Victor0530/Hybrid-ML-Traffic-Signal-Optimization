# BMDS2114 Machine Learning Assignment

## Adaptive Traffic Signal Optimisation: A Hybrid Supervised–Reinforcement Learning Approach

**Group:** [Group number]

**Members and task ownership:**

| Name | Student ID | Team identifier | Primary responsibility |
|---|---|---|---|
| [Student 1 full name] | [Student ID] | YY | Workstream A — Ridge regression, tabular Q-Learning, hyper-parameter sweeps, RL diagnostics |
| [Student 2 full name] | [Student ID] | TT | Workstream C — HistGradientBoosting/XGBoost, tuning, cross-review |
| [Student 3 full name] | [Student ID] | BY | Workstream B — Decision Tree/Random Forest, prediction and evaluation plumbing |
| [Student 4 full name] | [Student ID] | Victor | Workstream D — DQN/Double DQN, fixed-time baseline, state ablation, hybrid integration, pipeline and documentation |

**Tutor:** [Tutor name]

**Submission date:** [Date]

**Unit:** BMDS2114 Machine Learning Assignment

**Report type:** Group report

**Formatting note for Word migration:** the final document should use Times New Roman 11 pt, single line spacing, and Word's automatic Table of Contents generated from Heading 1–3 styles. This Markdown file is the reviewed source for that migration.

---

## Abstract / Executive Summary

Urban traffic signals are usually operated with fixed-time plans or simple vehicle-actuated rules, even though demand fluctuates substantially over the day. This project asks whether a short-horizon supervised demand forecast can improve a reinforcement-learning (RL) signal controller beyond an RL-only controller, and how both compare with fixed-time and actuated control. A reproducible SUMO model of a single four-way intersection was built with per-seed Poisson arrivals and five demand scenarios. A supervised model predicted vehicle counts 300 s ahead for each approach; XGBoost with the F4 feature set achieved a held-out MAE of 4.30 vehicles, RMSE of 6.14 and R² of 0.820. A DQN controller using current traffic state (S0) was trained and compared with a hybrid controller that added the four forecasts (S2). On the reserved held-out seeds 6000–6003, fixed-time control produced a mean queue of 23.32 vehicles and 487.51 s of waiting per cell. Actuated control reduced these to 17.12 and 358.99, RL-only to 16.47 and 345.63, and the hybrid to 17.39 and 360.12. All three adaptive controllers beat fixed-time control significantly, but they were statistically tied with one another. The forecast therefore did not improve the learned policy; RL-only was the strongest numerical design. The project contributes a transparent, reproducible negative result about prediction-augmented RL for signal control, together with a complete open pipeline and a safety-checked simulation environment.

**Keywords:** traffic signal control; reinforcement learning; supervised learning; XGBoost; DQN; SUMO; hybrid control; reproducible evaluation

---

## Table of Contents

> In the Word version, apply Heading 1–3 styles and insert References → Table of Contents. The headings below match the required structure: Abstract; 1 Introduction; 2 Background; 3 Dataset/Environment; 4 Methodology; 5 Part A; 6 Part B; 7 Results; 8 Conclusion; References; Appendices A–E.

---

# 1. Introduction and Problem Statement

## 1.1 Context and motivation

Traffic signals are the most visible control mechanism in an urban road network. Their timing determines how long vehicles idle, how often queues spill back into upstream junctions, how much fuel is wasted, and how predictable a journey is. Poorly timed signals do not merely increase delay; they can transfer congestion from one approach to another, block emergency routes, and increase emissions in the most polluted parts of a city. The stakeholders are therefore broad: municipal traffic authorities who operate the signals, commuters and freight operators who bear the delay, pedestrians and cyclists who need safe crossing time, emergency services, residents exposed to air and noise pollution, and researchers who need reproducible evidence about which control methods actually work.

Classical practice relies on fixed-time plans derived from historical counts, sometimes supplemented by vehicle-actuated logic that extends a green when vehicles continue to arrive. These methods are robust and easy to certify, but they are fundamentally reactive or schedule-based. They do not learn from repeated experience, and a fixed plan cannot adapt to an unexpected surge, an incident, or the day-to-day stochasticity of arrivals. Reinforcement learning (RL) offers an alternative: a controller can learn a policy that maps observed traffic state to signal actions by interacting with a simulated environment and optimising a delay-related reward. Supervised learning (SL) offers a complementary capability: from historical or simulated data, it can forecast near-future demand and give the controller a look-ahead signal.

This project studies the combination. The central idea is intuitive: if a controller knows that the north approach will receive a burst of vehicles in the next five minutes, it may be able to begin serving that approach earlier, or avoid committing to a long green on a currently busy but soon-to-empty approach. The project tests whether that intuition survives a fair, held-out evaluation. The answer is not assumed in advance. The evaluation is designed so that a negative result is publishable rather than hidden.

## 1.2 Problem statement

The specific problem is:

> Given a single four-way signalised intersection with stochastic vehicle arrivals, can a reinforcement-learning signal controller that receives short-horizon supervised demand predictions achieve lower queue length and waiting time than (a) a fixed-time plan, (b) a conventional actuated controller, and (c) the same RL controller without predictions, when all controllers are evaluated on unseen demand seeds?

This decomposes into two linked questions. First, can a supervised model predict approach demand accurately enough, and far enough ahead, to be useful for control? Second, does adding those predictions to the RL state actually change the learned policy in a way that improves system-level traffic outcomes? The second question is the more important one. A predictor can have low average error and still be useless to a controller if its errors are concentrated in the situations where a decision matters, or if the controller already infers the same information from current queues and phase timers.

The task is a sequential decision problem, not a static classification problem. The supervised component is a regression task: predict the number of vehicles on each approach 300 s in the future. The control component is a reinforcement-learning task with a discrete action space, delayed rewards, and safety constraints. The project therefore combines regression, representation learning and policy learning in one pipeline.

## 1.3 Shortcomings of existing approaches

Fixed-time control is simple and predictable, but it is inefficient when demand deviates from the plan. A plan that is optimal for average demand may be poor at the morning peak, during an incident, or on an asymmetric approach. Actuated control improves on this by extending or terminating a green according to detector gaps, but it is myopic: it responds to the current gap rather than to the next few minutes of demand, and its rules must be tuned for each intersection. Classical RL and tabular methods can learn adaptive policies, but they often struggle with large state spaces, sparse rewards and unstable training. Deep RL can represent richer states, but it is sample-hungry and sensitive to reward design, state representation and evaluation protocol.

Prediction-augmented control is attractive because it appears to add information without changing the action space. However, the literature often reports only aggregate improvements and does not isolate whether the gain comes from the predictor, the RL algorithm, the state representation, or a favourable evaluation. Many studies use a single demand trace, a single seed, or a fixed test set that may have influenced model selection. Others compare a hybrid controller with a weak baseline, making the hybrid look better than it is. The gap is a controlled comparison in which the same simulator, demand process, action constraints, reward and held-out seeds are used for fixed, actuated, RL-only and hybrid controllers.

## 1.4 Research question and objectives

The research question is:

> **Does adding short-horizon supervised demand predictions to a DQN signal controller improve queue length and waiting time relative to an equivalent DQN controller that observes only current traffic state, under identical stochastic demand and safety constraints?**

The objectives are:

1. **Build a reproducible simulation environment.** Implement a SUMO model of a four-way intersection with stochastic Poisson arrivals, five demand scenarios, a fixed 90 s signal programme, and a gym-style RL interface with explicit minimum-green, maximum-green and clearance handling.
2. **Develop and evaluate a supervised demand predictor.** Compare linear, tree-based and ensemble regressors on a chronological split, select a model without using the test set, and report one-shot test performance, error patterns and cross-distribution robustness.
3. **Develop RL-only and hybrid controllers.** Train a DQN controller on current state (S0), a DQN controller with phase-elapsed state (S1), and a hybrid controller that adds four 300 s-ahead predictions (S2). Compare them with fixed-time, actuated, tabular Q-Learning, Double DQN, SARSA, REINFORCE and a longest-queue-first heuristic.
4. **Evaluate on reserved held-out seeds.** Compare all final controllers on the same 20 cells (five scenarios × four seeds) using queue length, waiting time, travel time and throughput, with paired bootstrap confidence intervals and Wilcoxon tests.
5. **Answer the research question honestly.** Determine whether the hybrid controller is better than RL-only, whether either is better than actuated, and whether the supervised component adds value beyond its own prediction accuracy.

## 1.5 Scope and deliverables

**In scope.** A single isolated four-way intersection; light vehicles only; a fixed network geometry; five demand scenarios (low, medium, high, uneven, changing); a 3,600 s episode; a 300 s prediction horizon; fixed-time, actuated, tabular RL, DQN, Double DQN, SARSA, REINFORCE, longest-queue-first and hybrid controllers; a chronological supervised split; a reserved final test set; a reproducible Python/SUMO pipeline; and a written analysis of what worked and what did not.

**Out of scope.** Multi-intersection coordination, pedestrian and cyclist agents, public-transport priority, emergency-vehicle pre-emption, detailed emissions modelling, real-world detector calibration, online learning on a live network, and hardware deployment. These are important but would require a different simulator, data set and safety case.

**Deliverables.** A documented simulation and control codebase; a processed supervised dataset and feature contract; trained model checkpoints; a final evaluation table and figures; reproducible data, training and evaluation entry points; a resumable full-project pipeline; a test suite that separates hermetic unit tests from integration tests; and this report, including a negative result about the hybrid design.

## 1.6 Measurable success criteria

The project set the following criteria before the final held-out run:

| Criterion | Target | Final outcome |
|---|---|---|
| Reproducible pipeline | Data preparation, training, final evaluation and aggregation are documented and runnable | Met: `python -m experiments.full_pipeline` orchestrates data preparation, selected model training, the final evaluation and the test suites; existing artifacts are reused unless `--overwrite` is passed, and `--skip-training` runs from saved models. The selected training commands are also documented individually in `docs/reproduction.md`. Aggregate tables regenerate from saved per-cell results at 10,000 bootstrap resamples |
| Supervised accuracy | Test MAE below the persistence baseline and below 5 vehicles | Met: XGBoost/F4 test MAE 4.30 vs persistence 6.19 |
| Adaptive improvement | Each adaptive controller lowers queue and waiting versus fixed-time with a paired test | Met: all three adaptive controllers significant on queue and waiting |
| Hybrid value | Hybrid improves on RL-only by a meaningful, statistically supported margin | Not met: differences are small and not significant on queue/waiting; hybrid is worse on travel time |
| Safety | No invalid phases, no min/max-green violations, no teleports in the safety episode | Met: safety episode passes |
| Reproducibility | Held-out seeds used once; no tuning after inspection | Met: seeds 6000–6003 reserved and used only for the final comparison |
| Engineering quality | Default test suite runs without SUMO or generated data | Met: 293 hermetic tests pass; 9 integration tests are opt-in |

The "hybrid value" criterion is deliberately falsifiable. A project that only reports "the hybrid beat fixed-time" would miss the more important question, which is whether the prediction component adds value over a well-tuned RL-only controller.

## 1.7 Task type and machine-learning formulation

The supervised component is **regression**. For each approach \(d \in \{\text{north}, \text{south}, \text{east}, \text{west}\}\) and decision time \(t\), the target is the vehicle count on that approach at \(t + 300\) s. The input is a feature vector built from recent counts, queues, speeds, signal state and cross-direction imbalance. The model is trained on a chronological training block, selected on a separate validation block, and evaluated once on a test block.

The control component is **reinforcement learning** with a discrete action space. At each decision interval the agent observes a state vector, chooses one of the allowed through-green phases, and receives a reward based on total queue and waiting time. The environment inserts yellow and protected-left clearance phases, enforces minimum and maximum green times, and advances the simulation. The hybrid controller augments the RL state with the four supervised predictions. The objective is to maximise discounted cumulative reward, which is equivalent to minimising a weighted sum of queue and waiting over the episode.

The evaluation is a **paired comparison** because every controller is run on the same scenario–seed cells. This controls for demand realisation and makes the comparison more sensitive than comparing independent means.

## 1.8 Project plan and team allocation

The project followed six phases. The plan below reflects the work that was actually completed, including the later decision to regenerate the pipeline under Poisson demand and to add validation-only comparison models.

| Phase | Window | Main work | Owner(s) |
|---|---|---|---|
| Environment and baseline | 10–14 Nov | SUMO network, fixed-time programme, data collector, scenario generator, fixed baseline | Victor, BY |
| Data and EDA | 14–21 Nov | Data audit, EDA, split design, leakage review, feature contract | BY, TT |
| Supervised learning | 15–28 Nov | Ridge, Decision Tree, Random Forest, HGB, XGBoost, tuning, feature ablation, diagnostics | YY, TT, BY |
| RL | 22–29 Nov | Q-Learning, DQN, Double DQN, state ablation, reward and safety checks | YY, Victor |
| Hybrid | 29 Nov | XGBoost predictor wrapper, S2 hybrid DQN, validation and perturbation analysis | Victor, TT |
| Final evaluation and documentation | 29–30 Nov | Held-out run, paired statistics, report, pipeline, tests, reproducibility | All; Victor integrates |

**Task allocation by member.**

- **YY (Workstream A).** Ridge regression; tabular Q-Learning; queue/time bin design; Q-Learning and SARSA sweeps; RL diagnostics; review of tabular results.
- **TT (Workstream C).** HistGradientBoosting and XGBoost; tuning and search-strategy comparison; feature-set review; cross-checking of supervised results.
- **BY (Workstream B).** Decision Tree and Random Forest; prediction and evaluation plumbing; data audit and EDA support; split and leakage checks.
- **Victor (Workstream D).** DQN and Double DQN; fixed-time baseline; state ablation; hybrid integration; final pipeline, tests, documentation and integration of all workstreams.

The group held a shared contract for file ownership and interfaces. The contract fixed the environment API, action space, reward, state sizes, split boundaries and artifact paths before the later phases, so that workstreams could work in parallel without silently changing each other's assumptions. The final integration was performed by Victor, with each workstream reviewing its own results and the final report.

---

# 2. Background and Related Work

## 2.1 Why traffic signal control is difficult

Traffic signal control is a stochastic, non-stationary control problem. Arrivals are random, turning movements interact, and the effect of a decision is delayed: a green that ends too early causes a queue to form, while a green that is held too long wastes capacity on the other axis. The controller must balance competing objectives (queue, delay, stops, throughput, fairness) and satisfy hard safety constraints (minimum green, yellow clearance, protected-left clearance). It must also generalise across demand levels and demand patterns, not just one trace.

The classical traffic-engineering literature treats the problem as an optimisation of cycle length, green splits and offsets. Webster's formula provides a well-known approximation for delay at a signalised intersection and remains a useful baseline [3]. Papageorgiou et al. review the broader field of traffic control and emphasise that real-time adaptation is valuable but difficult to calibrate [1]. Vlahogianni et al. review short-term traffic prediction and show that the choice of horizon and representation matters as much as the model class [2]. These works motivate the two ingredients of this project: a realistic stochastic environment and a short-horizon predictor that can feed a controller.

## 2.2 Fixed-time and actuated control

Fixed-time control repeats a pre-computed cycle. It is easy to certify and has no online failure mode, but its performance depends on the accuracy of the demand forecast used to design the plan. Actuated control uses detectors to extend a green while vehicles are present and to gap out when the approach empties. It is more responsive than fixed-time control and is widely deployed, but it is still local and myopic: it does not anticipate a burst that has not yet reached the detector, and its min-green, max-green and gap thresholds must be tuned.

In this project, the fixed-time baseline uses the network's native 90 s programme: 33 s north–south through, 3 s yellow, 6 s north–south protected left, 3 s left yellow, 33 s east–west through, 3 s yellow, 6 s east–west protected left, and 3 s left yellow. The actuated baseline uses the same 15 s decision interface as the RL controllers, with a 10 s minimum green and a 45 s maximum green, and gaps out when the served axis queue empties. This makes the comparison fairer than comparing an RL controller with a hand-tuned fixed plan on a different decision cadence.

The actuated `min_green: 10` and `max_green: 45` are nominal bounds on that 15 s grid. The controller checks them only at decision points, so an observed green can reach roughly 18 s or 48 s before clearance is inserted. This is a quantisation effect of the shared decision interval, not a different controller; the bounds and logic are unchanged.

## 2.3 Reinforcement learning for signal control

RL formulates control as a Markov decision process. The agent observes a state, chooses an action, receives a reward and transitions to a new state. Deep Q-Networks (DQN) approximate the action-value function with a neural network and use experience replay and a target network to stabilise training [9]. Double DQN reduces the overestimation bias of the max operator by decoupling action selection from action evaluation [10]. Tabular Q-Learning is a simpler alternative when the state can be discretised, but it scales poorly and can be unstable when some state–action pairs are rarely visited.

Traffic-signal RL has a long literature. Abdoos and Bazzan review RL and agent-based approaches for traffic signal control and highlight the importance of state representation, reward design and evaluation [4]. Agafonov and Myasnikov compare RL with classical adaptive control and report that RL can be competitive but is sensitive to demand and training conditions [5]. Wei et al. propose press-light and cooperative multi-agent control and show that state and action abstractions matter [6, 7]. Ault and Sharon study reinforcement learning for traffic signal control with a focus on realistic evaluation and robustness [8]. These works support the use of DQN as a strong representative learner, but they also show that reported gains are often sensitive to the simulator, demand trace and baseline.

A recurring weakness is the use of a single demand realisation or a small test set. That makes it difficult to distinguish a genuine policy improvement from a lucky seed. This project addresses that weakness by using per-seed Poisson arrivals and a reserved set of four held-out seeds, and by reporting paired confidence intervals and non-parametric tests.

## 2.4 Demand prediction and prediction-augmented control

Short-term demand prediction is a mature supervised-learning problem. Linear models are interpretable and fast; tree ensembles capture non-linear interactions and are robust to feature scaling; gradient boosting often performs well on tabular data. Breiman's random forests [11], Chen and Guestrin's XGBoost [12] and Ke et al.'s LightGBM [13] are the standard references. Scikit-learn provides consistent implementations of the classical models [14], and PyTorch provides the neural-network infrastructure used for DQN [15].

Prediction-augmented control adds forecasts to the controller's state. The intuition is that a forecast can act as a look-ahead feature, allowing the controller to pre-empt a future queue. The risk is that the forecast is redundant with current state, noisy, or biased in a way that harms the policy. A fair test must therefore compare the hybrid controller with an RL-only controller that has the same action space, reward, training budget and evaluation seeds. This project does that. The hybrid controller uses a frozen XGBoost/F4 predictor and adds four 300 s-ahead counts to the DQN state. The predictor is not fine-tuned during RL training, so the comparison isolates the value of the forecast as a state feature.

## 2.5 Critical comparison of related work

| Method family | Representative work | Data / setting | Metrics | Strengths | Limitations | Relevance to this project |
|---|---|---|---|---|---|---|
| Fixed-time optimisation | Webster [3]; Papageorgiou et al. [1] | Isolated intersection; historical flows | Delay, queue | Simple, certifiable, no online failure | Cannot adapt to stochastic or non-recurrent demand | Baseline and sanity check |
| Actuated control | Classical detector-based control; Papageorgiou et al. [1] | Isolated intersection; detector gaps | Delay, queue | Responsive, widely deployed | Myopic; thresholds need tuning; no look-ahead | Strong classical baseline |
| Tabular RL | Q-Learning / SARSA; Abdoos and Bazzan [4] | Discretised state; small networks | Delay, queue | Interpretable, fast, no neural network | State explosion; unstable with rare states | Validation comparison; exposes instability |
| Deep RL | DQN [9]; Double DQN [10]; Wei et al. [6, 7] | Simulated networks; often single trace | Delay, queue, throughput | Rich state representation; learns adaptive policy | Sample-hungry; sensitive to reward and seeds | Main RL-only controller |
| Multi-agent RL | Wei et al. [6, 7]; Ault and Sharon [8] | Multi-intersection corridors | Delay, throughput | Coordination; network-level gains | Complexity; non-stationarity; harder to reproduce | Out of scope; motivates single-junction first |
| Supervised prediction | Vlahogianni et al. [2]; Breiman [11]; Chen and Guestrin [12] | Loop detector / simulated counts | MAE, RMSE, R² | Accurate short-horizon forecasts; fast inference | Error grows with horizon; distribution shift | Provides S2 features |
| Prediction-augmented RL | Hybrid RL + forecast literature; this project | Single intersection; Poisson demand | Queue, waiting, travel, throughput | Potential look-ahead; interpretable add-on | Forecast may be redundant or harmful; needs fair ablation | Core research question |

The table highlights the gap. Fixed-time and actuated control are strong classical baselines but do not learn. RL can learn, but reported gains are often evaluated on a single trace. Prediction-augmented RL is plausible, but the literature rarely isolates the predictor's contribution with an RL-only ablation and a reserved test set. This project fills that gap at the single-intersection scale.

## 2.6 Research gap and positioning

The project's positioning is deliberately narrow and rigorous:

1. **Same environment, same action constraints, same reward.** Fixed, actuated, RL-only and hybrid controllers are evaluated in the same SUMO network, with the same safety logic and the same demand process.
2. **Reserved held-out seeds.** Seeds 6000–6003 were not used for model selection or tuning. The final table is a genuine test, not a re-report of validation.
3. **Explicit RL-only ablation.** The hybrid is compared with a DQN that has the same architecture and training recipe but no forecast features. This isolates the value of the supervised component.
4. **Negative results are reported.** If the forecast does not help, the report says so and analyses why. This is more useful than a selective positive result.
5. **Reproducibility and safety.** The pipeline, tests and safety episode are documented so another group can rerun the comparison and check the signal constraints.

The next section describes the environment and data that make this comparison possible.

# 3. Dataset / Environment and Exploratory Analysis

## 3.1 Simulation environment and network

The environment is a microscopic SUMO simulation (Simulation of Urban MObility, version 1.28.0) of a single isolated four-way intersection, labelled `C` in the network. SUMO was chosen because it provides a physically plausible car-following model, deterministic signal logic, TraCI control, and a reproducible way to generate large numbers of episodes [16]. The network is built with `netconvert` and contains four approaches (north, south, east and west). Each approach has a through movement, a right-turn movement and a left-turn movement, giving 12 signalised links. The traffic-light state string therefore has 12 characters, ordered as north-right, north-straight, north-left, east-right, east-straight, east-left, south-right, south-straight, south-left, west-right, west-straight, west-left. The characters follow SUMO's `G/g/y/r` convention, where `G` is priority green, `g` is permissive green, `y` is yellow and `r` is red.

The fixed-time programme is a 90 s cycle with eight phases. It is the native programme used by the fixed-time baseline and the starting point for the adaptive controllers' clearance logic.

| Phase | Movement served | Duration | Role |
|---|---|---:|---|
| 0 | North–south through and right; permissive left | 33 s | Main north–south green |
| 1 | North–south yellow | 3 s | Clearance |
| 2 | North–south protected left | 6 s | Left-turn service |
| 3 | North–south left yellow | 3 s | Clearance |
| 4 | East–west through and right; permissive left | 33 s | Main east–west green |
| 5 | East–west yellow | 3 s | Clearance |
| 6 | East–west protected left | 6 s | Left-turn service |
| 7 | East–west left yellow | 3 s | Clearance |

There is no explicit all-red phase in the native programme. The adaptive environment inserts yellow and protected-left clearance when it switches between through greens, and it enforces minimum and maximum green durations. This is a deliberate safety design: the RL agent never selects a yellow or left-turn phase directly, so it cannot create an unsafe transition by choosing an arbitrary phase. It selects a through green, and the environment constructs the legal transition.

The vehicle type is SUMO's Krauss car-following model with acceleration 2.6 m/s², deceleration 4.5 m/s², sigma 0.5, length 5.0 m, minimum gap 2.5 m and maximum speed 13.89 m/s. Vehicles depart on the best lane with maximum departure speed. These are standard car-following parameters, not tuned to favour any controller. The simulation runs for 3,600 s per episode with a 5 s sampling interval. A 300 s warm-up is excluded from the supervised dataset so that lag and rolling features have a full history.

## 3.2 Demand scenarios and arrival process

The project uses five demand scenarios. The first three vary the overall arrival rate, the fourth creates a directional imbalance, and the fifth introduces a step change in demand.

| Scenario | Arrival rate (veh/h) | Purpose |
|---|---|---|
| `low` | 300 on all approaches | Light demand; tests whether a controller avoids unnecessary switching |
| `medium` | 600 on all approaches | Nominal operating condition |
| `high` | 700 on all approaches | Near-capacity stress case; 93–98% of vehicles are served |
| `uneven` | North 800, south 250, east 250, west 600 | Asymmetric demand; tests starvation and cross-direction fairness |
| `changing` | 400 all → 800 all at 1,800 s → 400 all at 2,700 s | Step change; tests adaptation and recovery |

Each vehicle is assigned a turning movement with probabilities 0.70 straight, 0.15 left and 0.15 right. Arrivals are generated independently for each approach and each seed using a Poisson process. This is the SIM-1 demand design: earlier development used deterministic flows, but deterministic flows make every seed identical and hide the effect of demand variability. The pipeline was therefore regenerated under per-seed Poisson arrivals, and all reported results use the Poisson data. The final held-out seeds are 6000–6003, each producing a different arrival realisation for each scenario.

The `high` scenario is intentionally close to capacity. At 700 veh/h the intersection is not gridlocked, but queues are persistent and the margin for error is small. This makes it a useful stress test: a controller that only works at low demand is not a useful adaptive controller. The `uneven` scenario is deliberately over capacity on the north approach (800 veh/h), so some queue growth is expected; the question is whether a controller can keep the other approaches moving and avoid starving the minor approaches.

## 3.3 Agent-based formulation: states, actions and rewards

The control problem is a Markov decision process. The environment exposes a gym-style interface with `reset`, `step` and `close`. At each decision point the agent receives an observation, chooses an action, and receives a reward and the next observation. The episode ends after the configured duration or when the simulation terminates.

**State.** Three state definitions were used:

| State | Size | Contents | Purpose |
|---|---:|---|---|
| S0 | 20 | Four approach counts, four queue lengths, four mean speeds, and eight phase one-hot bits | RL-only final controller |
| S1 | 21 | S0 plus time in the current phase | State ablation; tabular agents |
| S2 | 25 | S1 plus four 300 s-ahead supervised predictions | Hybrid controller |

The S0 vector is deliberately compact. It gives the agent the current demand and congestion picture, plus the current signal phase, without a hand-crafted forecast. S1 adds phase elapsed time, which is useful because the environment enforces minimum and maximum green and because the agent's own minimum-hold logic depends on how long the current phase has been active. S2 adds the four predicted counts. The prediction is for the same approach counts, 300 s ahead, so the hybrid agent can in principle pre-empt a future queue.

**Actions.** The agent chooses a through-green phase: 0 for north–south or 4 for east–west. The environment validates the action and constructs the legal transition. If the agent requests the opposite through green, the environment runs the appropriate yellow and protected-left clearance before the new green. The agent cannot select a yellow, a left-turn phase, or an invalid phase. This action abstraction reduces the action space and removes a class of unsafe behaviours, at the cost of giving the agent less direct control over left-turn service. The abstraction is consistent across the RL-only and hybrid controllers, so it does not bias the comparison.

**Reward.** The reward is

\[
r_t = -\left(1.0 \times Q_t + 0.1 \times W_t\right),
\]

where \(Q_t\) is the total queue length across the four approaches and \(W_t\) is the total waiting time. Queue is weighted ten times more than waiting because queue is measured in vehicles and waiting in seconds; the weights bring the two terms to a comparable scale. The reward is negative because the objective is to minimise congestion. The same reward is used for every RL agent, including the hybrid, so the comparison is not confounded by a different objective.

**Constraints and safety.** The environment enforces a minimum green of 5 s and a maximum green of 60 s. Agents additionally use a minimum hold of 30 s and a maximum red of 120 s, which are policy-side constraints rather than environment constraints. The environment inserts 3 s yellow and 6 s protected-left clearance when switching through greens. A teleport counter tracks vehicles that SUMO removes from the simulation because of a blockage or a consistency error. The safety episode described in Section 7.5 drives an adversarial policy that repeatedly requests the opposite green and checks that every observed phase is valid, that green durations respect the min/max bounds, that the episode terminates normally, that metrics are finite, and that the teleport count is zero.

## 3.4 Data collection and data dictionary

The fixed-time baseline was run for 20 episodes: five scenarios × four seeds (42–45). Each episode is 3,600 s long and sampled every 5 s, giving 720 timestamps per run. Each timestamp contains one row per approach, so each run produces 2,880 rows and the 20 runs produce 57,600 raw rows. After removing the target tail and the warm-up, and after applying the 300 s embargo between splits, the modelling dataset contains 38,400 rows.

The row accounting is important because it explains why the modelling dataset is smaller than the raw dataset:

| Step | Rows | Reason |
|---|---:|---|
| Raw collected rows | 57,600 | 20 runs × 720 timestamps × 4 approaches |
| Remove target tail | 52,800 | The last 300 s cannot have a 300 s-ahead target |
| Remove warm-up | 48,000 | The first 300 s cannot have full lag/rolling history |
| Apply 300 s embargo | 38,400 | Train/validation/test blocks are separated to prevent target overlap |

The main columns are:

| Column | Type | Description |
|---|---|---|
| `timestamp` | integer | Simulation time in seconds |
| `run_id` | string | Unique run identifier (scenario and seed) |
| `scenario` | categorical | `low`, `medium`, `high`, `uneven`, `changing` |
| `seed` | integer | Demand seed |
| `direction` | categorical | `north`, `south`, `east`, `west` |
| `vehicle_count` | integer | Vehicles on the approach at the timestamp |
| `queue_length` | float | Halting vehicles on the approach |
| `mean_speed` | float | Mean speed on the approach (m/s) |
| `waiting_time` | float | Accumulated waiting time (s) |
| `occupancy` | float | Lane occupancy fraction |
| `phase` | integer | Current TLS phase index (0–7) |
| `time_in_phase` | float | Seconds since the current phase began |
| `phase_duration` | float | Duration of the current phase |
| `no_vehicles` | boolean | No vehicle on the approach |
| `sensor_missing` | boolean | Detector/sensor unavailable |

The target is the same-approach vehicle count 300 s ahead. It is constructed by shifting the count series backwards by 60 samples within each run and direction. The shift is never allowed to cross a run or direction boundary. There is no imputation, clipping or filling of the target; rows without a valid future value are removed.

## 3.5 Exploratory data analysis

The exploratory analysis had three purposes: to understand the demand process, to check whether the chronological splits were comparable, and to identify features that could plausibly predict future demand.

![Demand over time for the five scenarios. The `changing` scenario contains deliberate step changes at 1,800 s and 2,700 s.](figures/eda_demand_timeseries.png)

*Figure 3.1 — Demand over time for the five scenarios. The `changing` scenario contains deliberate step changes at 1,800 s and 2,700 s.*

The demand plot shows that the scenarios are not cosmetic variations of one trace. `low`, `medium` and `high` have different levels; `uneven` has a persistently dominant north approach; `changing` has abrupt regime changes. This matters for the supervised model: a model trained on average demand may not generalise to a step change, and a controller trained on medium demand may not be robust to the uneven scenario.

The target distribution is right-skewed and heteroscedastic. Across the modelling dataset the target mean is 13.44 vehicles and the standard deviation is 12.81, with a maximum of 80. The training split has mean 12.23 and standard deviation 10.85; the validation split has mean 16.60 and standard deviation 15.61; the test split has mean 13.22 and standard deviation 14.48. The validation split is harder than the training split, which is one reason validation errors are higher than training errors.

![Target distribution by split. The validation split contains more high-demand samples than the training split.](figures/eda_target_distribution_by_split.png)

*Figure 3.2 — Target distribution by split. The validation split contains more high-demand samples than the training split.*

![Target distribution by scenario and split. The `changing` scenario is the most difficult because its demand regime changes within the episode.](figures/eda_target_by_scenario_split.png)

*Figure 3.3 — Target distribution by scenario and split. The `changing` scenario is the most difficult because its demand regime changes within the episode.*

The scenario-level validation means are informative: low 5.14, medium 12.41, high 20.69, uneven 19.73, and changing 25.03. The test split for `changing` has a much lower mean of 7.03 because the test window falls after the final step down at 2,700 s. This is a deliberate consequence of the chronological split: the model is trained on the early part of the episode, validated on the middle, and tested on the late part. It is realistic in the sense that a deployed model must predict under a different demand regime, but it also means that aggregate test error hides a large scenario-specific failure on the step change.

The direction-level means also differ: north 19.65, west 11.52, south 10.21 and east 12.40. The north approach is the busiest on average, which is consistent with the `uneven` scenario. A single global model can learn direction-specific behaviour through the direction one-hot features, but it cannot extrapolate to a demand level it has never seen.

The correlation analysis supports the feature design. The strongest correlations with the 300 s-ahead target are `count_lag_12` (0.872), `roll_mean_36` (0.863), `roll_mean_12` (0.853), `roll_mean_60` (0.852) and the current count (0.829). These are all count-history features. Signal phase has a much weaker relationship: phase 0 accounts for 31.3% of samples and phase 4 for 34.4%, while the other phases each account for about 5.6–5.8%. Phase alone is not a strong predictor of demand, which is consistent with the later finding that signal-state features add little to the supervised model.

![Top correlations with the 300 s-ahead target. Lagged and rolling count features dominate.](figures/eda_top_correlations.png)

*Figure 3.4 — Top correlations with the 300 s-ahead target. Lagged and rolling count features dominate.*

Autocorrelation is high at short horizons and decays slowly: 0.989 at 5 s, 0.891 at 30 s, 0.887 at 60 s, 0.915 at 180 s and 0.787 at 300 s. The high 180 s value is partly a consequence of the 90 s signal cycle and the scenario structure. The north approach has a 300 s autocorrelation of 0.903, while the west approach has only 0.290. This means that a persistence baseline is strong on stable approaches and weak on approaches with rapid fluctuations. It also means that a model can achieve a respectable average MAE by learning to copy recent counts, without learning anything about future demand changes.

![Standardised mean differences between splits for key features. Several count and queue features shift between training and validation.](figures/eda_split_shift.png)

*Figure 3.5 — Standardised mean differences between splits for key features. Several count and queue features shift between training and validation.*

The split-shift analysis quantifies the distribution change. The standardised mean difference (SMD) for `count_total` is 0.871 between training and validation and 0.320 between training and test. For `queue_total` it is 0.786 and 0.313; for `count_roll_std_60` it is 0.293 and 0.473; for `speed_roll_mean_12` it is −0.459 and −0.073; for `occupancy` it is 0.434 and 0.158. These are not trivial shifts. They explain why a random shuffled split would be misleading: adjacent samples are highly correlated, and a random split would place near-duplicates in both training and test. The chronological split is harder but more honest.

## 3.6 Missing values, duplicates and outliers

The data audit found 233 missing cells in the 38,400 × 41 modelling matrix, or about 0.015% of cells. Of these, 231 are `mean_speed` and 2 are `speed_roll_mean_12`. The missingness occurs when an approach has no vehicles, so mean speed is undefined. There are 465 raw samples with an empty approach (0.81% of raw rows), but these are valid observations of zero demand rather than missing sensor data. The `sensor_missing` flag is zero throughout the collected data, and there are no duplicate run–timestamp–direction keys. The fixed-time baseline reports zero teleports and all run statuses are `ok`.

Missing values are handled inside the supervised pipeline, not by dropping rows. The imputer is fit on the training split only, using the training median for each numeric feature. Missing indicators are added for features with missing values so that the model can distinguish "zero speed because there are no vehicles" from "speed not recorded". This is important because dropping empty-approach rows would bias the model toward busy conditions. Tree-based models can handle the imputed values without scaling; Ridge, k-NN and the MLP use a scaler fit on the training split.

Outliers are retained. The high and uneven scenarios produce queues and waiting times far above the low scenario, and those observations are precisely the ones a controller needs to handle. Clipping them would make the reported average look better while hiding the failure modes. Tree-based models are robust to monotone transformations and do not require outlier removal; the linear model is reported as a baseline rather than as the final model. The target maximum of 80 vehicles is plausible for a near-capacity approach and is not treated as an error.

MAPE is reported but should be interpreted cautiously. When the actual count is close to zero, a small absolute error becomes a large percentage error. The test MAPE of 68.46% is therefore not evidence that the model is unusable; it reflects the low-count regime. MAE and RMSE are the primary supervised metrics.

## 3.7 Leakage risks and split strategy

Leakage is the most serious threat to a traffic-prediction evaluation. The dataset has three leakage risks:

1. **Temporal leakage from adjacent samples.** Consecutive 5 s samples share most of their history and their targets overlap. A random split would put near-duplicate rows in training and test.
2. **Target leakage from the shift.** If the target shift crosses a run or direction boundary, a row could receive a target from a different demand realisation.
3. **Selection leakage from repeated test use.** If the test set is inspected during model selection, the reported test score is no longer a test score.

The project addresses all three. The split is chronological within each run: training uses 305–1,800 s, validation uses 2,105–2,700 s, and test uses 3,005–3,300 s. A 300 s embargo separates the blocks, and the first 300 s are excluded as warm-up. The target shift is applied within each run and direction, so it never crosses a boundary. The test split was not used for tuning; the final model was selected on validation, frozen, and evaluated once. The held-out controller seeds 6000–6003 were reserved separately and were not used for any model selection.

| Split | Time window (s) | Rows | Purpose |
|---|---|---:|---|
| Train | 305–1,800 | 24,000 | Fit imputer, scaler and model |
| Validation | 2,105–2,700 | 9,600 | Select model, features and hyper-parameters |
| Test | 3,005–3,300 | 4,800 | One-shot final estimate |
| Embargo | 300 s between blocks | — | Prevent target overlap |
| Warm-up | 0–300 | — | Full lag/rolling history |

The split is not random, and the validation set is harder than the training set. That is a feature, not a bug: it tests whether the model can generalise forward in time. The cost is that the validation and test distributions differ from training, so the reported test score is a conservative estimate for stationary demand and an optimistic estimate for a step change. Section 5.4 analyses this trade-off.

---

# 4. Methodology and System Design

## 4.1 System architecture

The system has five layers: simulation, data, supervised learning, reinforcement learning, and evaluation. The simulation layer owns SUMO, the network, demand generation and the environment API. The data layer owns collection, audit, feature construction and splits. The supervised layer owns model training, selection and the frozen predictor. The RL layer owns the agents, replay buffers, training loop and checkpoints. The evaluation layer owns the held-out runs, aggregation, paired statistics and figures. The layers communicate through files and a small number of typed interfaces, which makes it possible to rerun one layer without rerunning the whole pipeline.

![System architecture. The simulation layer feeds data collection and the RL environment; the supervised predictor feeds the hybrid state; the evaluation layer compares all controllers on the same held-out cells.](figures/system_architecture.png)

*Figure 4.1 — System architecture. The simulation layer feeds data collection and the RL environment; the supervised predictor feeds the hybrid state; the evaluation layer compares all controllers on the same held-out cells.*

The architecture deliberately separates the **predictor** from the **controller**. The predictor is trained once on the supervised splits and frozen. The hybrid controller loads it through a wrapper that checks the feature contract, builds the F4 vector at the required 5 s cadence, and appends the four predictions to the RL state. The RL training loop never updates the predictor. This separation is what makes the hybrid comparison interpretable: any difference between RL-only and hybrid is attributable to the forecast features and the policy learned with them, not to a jointly trained model that could leak target information or overfit the controller's reward.

## 4.2 End-to-end workflow

The pipeline follows a fixed sequence (Figure 4.2). The scenario generator writes per-seed route files; the collector runs SUMO through TraCI, samples every 5 s and writes per-approach rows; the preprocessing stage audits the runs, builds the 300 s-ahead target, applies the chronological split and fits all preprocessing on training data; the supervised stage trains and tunes the candidates, freezes XGBoost/F4 and writes the test metrics; the RL stage trains the agents; validation selects the checkpoints; the final stage runs fixed, actuated, RL-only and hybrid on seeds 6000–6003; the aggregate stage computes paired statistics and figures. `experiments/run_final_evaluation.py` exposes the final-evaluation steps as stages, and `experiments/full_pipeline.py` chains data preparation, selected training, that evaluation and the test suites into one resumable command. `--check-only` verifies the config, SUMO binary, network, predictor and checkpoints before a long run. Regenerating the final aggregate from the stored per-cell results rebuilds the summary and paired tables at 10,000 bootstrap resamples; figure output is not claimed byte-identical.

![Experimental workflow. Raw SUMO runs feed the supervised dataset and the RL environment; validation selects the models; the reserved seeds produce the final comparison.](figures/experimental_workflow.png)

*Figure 4.2 — Experimental workflow. Raw SUMO runs feed the supervised dataset and the RL environment; validation selects the models; the reserved seeds produce the final comparison.*

## 4.3 Data preprocessing

Preprocessing is fit on the training split only. Numeric features with missing values are imputed with the training median. Missing indicators are added for `mean_speed` and `speed_roll_mean_12`. Categorical variables (`scenario`, `direction`) are one-hot encoded where they are used as features; the direction one-hot is part of F0, and the scenario label is used for analysis and splitting rather than as a model input, because the controller should not need to know which scenario it is in.

Scaling is model-specific. Ridge, k-NN and the MLP use `StandardScaler` fit on the training split. Decision Tree, Random Forest, HistGradientBoosting and XGBoost do not need scaling because they split on thresholds. The target is not scaled for the tree models; it is used in its natural vehicle-count units so that MAE is directly interpretable. The k-NN and MLP comparisons use the same preprocessing contract as the other models, so their results are comparable.

No row is dropped for missingness. The only row removal is structural: the target tail, the warm-up and the embargo. This preserves the zero-demand observations, which are important for learning that an empty approach should not receive a green.

## 4.4 Feature engineering

The feature sets are cumulative and were designed to test how much representation matters. F0 is the minimal current-state representation; each subsequent set adds a different kind of information.

| Feature set | Size | Contents | Rationale |
|---|---:|---|---|
| F0 | 7 | Current `vehicle_count`, `no_vehicles`, `sensor_missing`, four direction one-hots | Minimal current-state baseline |
| F1 | 19 | F0 + count lags at 5, 15, 30, 60, 180 and 300 s + rolling means and standard deviations over 60, 180 and 300 s | Captures momentum and recent variability |
| F2 | 26 | F1 + `queue_length`, `mean_speed`, `waiting_time`, `occupancy`, and 60 s rolling means for queue, speed and waiting | Adds congestion state |
| F3 | 36 | F2 + eight phase one-hots, `time_in_phase`, `phase_duration` | Adds signal context |
| F4 | 41 | F3 + `count_total`, `count_range`, `count_share`, `queue_total`, `queue_range` | Adds cross-direction imbalance |

The lags are expressed in seconds and converted to samples at 5 s resolution: 5 s = 1 sample, 15 s = 3, 30 s = 6, 60 s = 12, 180 s = 36 and 300 s = 60. The rolling windows are 12, 36 and 60 samples. All lag and rolling features are computed within a run and direction, so they never cross a boundary. The target is shifted by 60 samples.

The F4 cross-direction features are the most interpretive. `count_total` sums the four approach counts; `count_range` is the difference between the busiest and quietest approach; `count_share` is the approach's share of the total; `queue_total` and `queue_range` do the same for queue. These features give the model a view of the whole intersection rather than one approach at a time. The later ablation shows that they add little to the tree models, which is an honest negative result about hand-crafted imbalance features.

## 4.5 Supervised model candidates

The candidate set spans linear, tree, ensemble and neural approaches. The goal is not to try every algorithm, but to test whether a simple model is sufficient and whether a more complex model earns its complexity.

| Model | Key settings | Role |
|---|---|---|
| Ridge | `alpha=1.0` default; grid over 0.01–1,000 | Linear baseline; interpretable |
| Decision Tree | `max_depth=12`, `min_samples_leaf=5`; grid over depth and leaf size | Non-linear baseline; high variance |
| Random Forest | 300 trees, `max_depth=16`, `min_samples_leaf=2` | Variance reduction; robust ensemble |
| HistGradientBoosting | `max_iter=300`, `learning_rate=0.05`, `max_leaf_nodes=10`, `early_stopping=false` | Fast histogram boosting |
| XGBoost | `n_estimators=200`, `learning_rate=0.05`, `max_depth=4`, `min_child_weight=50`, `subsample=0.6` | Selected model; regularised boosting |
| Persistence | Predict latest count | Demanding naive baseline |
| k-NN | 15 neighbours, distance weighting | Additional validation comparison |
| MLP | 128×64 hidden layers, `alpha=0.0001`, 200 iterations | Additional validation comparison |

The k-NN and MLP models were additional validation comparisons: they test whether a different inductive bias would change the conclusion. They were evaluated on validation only and did not displace XGBoost. The test set was never used to choose between candidates.

## 4.6 Reinforcement-learning design

The RL environment is a custom gym-style wrapper around SUMO/TraCI. The agent observes the state vector described in Section 3.3, selects a through green, and receives the queue/waiting reward. The environment steps SUMO in 1 s increments, samples the state at the decision interval, and applies the action through a clearance path. The clearance path is a sequence of phases: for a switch from north–south through (0) to east–west through (4), the environment runs north–south yellow (1), north–south protected left (2), north–south left yellow (3), and then east–west through (4). The exact path depends on the current and target phases. The agent never sees the clearance phases as actions; it only sees the resulting state and reward.

**DQN.** The main learner is a Deep Q-Network with two hidden layers of 128 units, ReLU activations and a linear output layer with one value per allowed action (north–south or east–west). The network is trained with a replay buffer of 10,000 transitions, batch size 64, target network updates every 500 gradient steps, discount factor 0.95, learning rate 0.001, and an epsilon-greedy schedule that decays from 1.0 to 0.05 per episode. Training runs for 200 episodes of 3,600 s on the medium scenario. The same architecture and recipe are used for the RL-only and hybrid controllers, so the only difference is the state size and the presence of the forecast features.

**Double DQN.** The Double DQN uses the same network and replay buffer but decouples action selection from evaluation: the online network selects the next action, and the target network evaluates it. This reduces the overestimation bias of the standard DQN max operator [10]. It is a validation comparison, not the final controller: Double DQN S1 was indistinguishable from DQN S1, and the small S0 numerical gain did not justify replacing the simpler selected DQN S0.

**Tabular agents.** Q-Learning and SARSA use the S1 state, discretised into relative queue bins `[2, 4, 7, 11, 16, 25, 40, 60]` and time bins `[10, 20, 40]`. The queue mode is `relative`, so mirrored north–south and east–west states share an entry. The learning rate is 0.1, gamma is 0.95, epsilon decays from 1.0 to 0.01 per episode, and the agents use a 30 s minimum hold and a 120 s maximum red. Q-Learning is off-policy; SARSA is on-policy. The comparison isolates the effect of the update rule.

**Policy gradient and heuristic.** REINFORCE uses a softmax policy over the same relative state with a mean-return baseline and learning rate 0.01. The longest-queue-first heuristic chooses the approach with the longest queue and uses the same 30 s/120 s guards. Neither is expected to beat DQN; they are included to show that the final result is not an artefact of comparing against a weak baseline.

**Actuated baseline.** The actuated controller uses the same 15 s decision interval, a 10 s minimum green, a 45 s maximum green, and gaps out when the served axis queue empties. It has no learning and no checkpoint. It is a strong classical baseline because it responds to actual demand rather than a fixed schedule. The 10 s and 45 s values are nominal: because the bounds are checked only every 15 s, observed greens can be about 18 s or 48 s before clearance.

## 4.7 Hybrid SL+RL design

The hybrid controller adds four supervised predictions to the S1 state, producing S2. The predictor is the selected XGBoost/F4 model. The wrapper works as follows:

1. **History buffer.** The wrapper keeps the last 300 s of 5 s observations for each approach (counts, queues, speeds, signal state).
2. **Interpolation.** The RL environment makes decisions every 15 s, but the supervised model expects 5 s samples. The wrapper linearly interpolates the 15 s observations onto the 5 s grid.
3. **Feature construction.** It builds the same 41 F4 features used in supervised training, in the same order, with the same direction one-hots and the same lag/rolling definitions.
4. **Prediction.** It calls the frozen XGBoost predictor for each approach, producing four 300 s-ahead counts. Predictions are clipped at zero because a negative vehicle count is not physically meaningful.
5. **Warm-up fallback.** For the first 300 s, there is not enough history for the full feature vector. The wrapper uses a persistence fallback: the prediction is the latest observed count. This is the same fallback used by the supervised persistence baseline, and it avoids a silent distribution shift at the start of the episode.
6. **State assembly.** The four predictions are appended to S1, and the resulting 25-dimensional vector is passed to the DQN.

The predictor contract is checked at load time: 41 F4 columns, `feature_set=F4`, `horizon_seconds=300` and `sample_seconds=5`. If the contract is violated, the hybrid controller fails loudly rather than silently using the wrong features. The predictor is frozen during RL training; the DQN only learns how to use the forecasts.

## 4.8 Training and evaluation protocol

**Supervised protocol.** The supervised models are trained on 24,000 rows, tuned on 9,600 validation rows, and evaluated once on 4,800 test rows. Hyper-parameter search uses expanding time-block cross-validation with a 300 s embargo, so every fold respects the temporal order. The grid and random search spaces are defined in `configs/sl.yaml`; the selected XGBoost settings are the result of the validation search, not a test-set search. The test metrics are MAE, RMSE, R² and MAPE. MAE is the primary metric because it is in vehicles and is easy to interpret; RMSE penalises large errors; R² measures explained variance; MAPE is reported but is unstable at low counts.

**RL protocol.** Each agent is trained for 200 episodes of 3,600 s on the medium scenario, with seeds 42, 542 and 1042. Training uses the same environment, reward and action constraints as evaluation. Checkpoints are saved and the best validation checkpoint is selected. The validation set is 20 cells (five scenarios × four seeds 42–45). The final held-out set is 20 cells with seeds 6000–6003. The final seeds were not used for training, model selection or hyper-parameter tuning. The final controllers are fixed, actuated, RL-only (DQN S0 seed 1042) and hybrid (S2 seed 1042). The RL-only checkpoint is `models/rl/final_rl_only`; the hybrid checkpoint is `models/rl/hybrid/hybrid_dqn/medium_seed1042`.

**Metrics.** Queue length is the mean total queue across approaches and timestamps. Waiting time is the mean total waiting time per cell. Travel time is the mean completed-trip travel time. Throughput is completed vehicles per hour. Reward is the mean episode reward under the shared reward function. All metrics are computed per cell and then averaged. The paired comparison uses the same 20 cells for every controller.

**Statistics.** The project reports paired mean differences with 95% bootstrap confidence intervals (10,000 resamples, seed 42) and two-sided Wilcoxon signed-rank tests. The bootstrap is paired by cell, so it respects the correlation between controllers on the same demand realisation. The Wilcoxon test is non-parametric and does not assume normality. Effect sizes are reported as raw differences in the metric's units, because standardised effect sizes are less interpretable for traffic engineers. The final report also shows the number of cells in which each controller is better, which guards against a mean difference driven by one outlier.

**Safety and hermetic tests.** The test suite separates hermetic unit tests from integration tests. The default `pytest -q` runs 293 tests and deselects 9 integration tests that need SUMO or generated data. The integration suite runs the 9 tests, including a 900 s adversarial signal-safety episode that alternates between phase 0 and phase 4. The safety test checks valid phases, minimum and maximum green, normal termination, finite metrics, zero teleports and a `try/finally` close. This is a small but important engineering contribution: it makes the claim "the controller respects signal constraints" testable rather than rhetorical.

## 4.9 Reproducibility, libraries and hardware

The project uses Python 3.11.9, SUMO 1.28.0, PyTorch for DQN, scikit-learn for the classical supervised models [14], XGBoost [12], NumPy, pandas and Matplotlib. The experiments were run on a Windows workstation. The training is CPU-feasible; no GPU-specific code path is required, although a GPU would reduce DQN training time. The SUMO binary is discovered from the standard installation path or `SUMO_HOME`.

Random seeds are fixed at every level: demand seeds 42–45 for the development data, 6000–6003 for the final holdout; supervised model seed 42; RL training seeds 42, 542 and 1042; bootstrap seed 42. The final config records the predictor path, checkpoints, scenarios, seeds and duration. The pipeline can be checked without running a long experiment:

```bash
python -m experiments.run_final_evaluation --check-only
python -m experiments.run_final_evaluation --stage aggregate
python -m pytest -q
python -m pytest -q -m integration
```

The repository uses Git. The measured results were produced by commit `c231b33` on `main`, which includes the Poisson regeneration, the four-controller pipeline, the documentation refresh and the hermetic test split. Later audit and cleanup commits changed tests, analysis, reporting and repository layout without retraining or changing the final metrics. The final summary and paired tables are rebuilt from the stored per-cell results at 10,000 bootstrap resamples; figure byte-identity is not claimed. This confirms that the reported table is produced by the committed pipeline rather than by a manual spreadsheet.

# 5. Part A — Identifying and Selecting Promising Models

## 5.1 Candidate models and justification

Part A compares diverse families under one protocol, looking for accuracy, robustness and justified complexity rather than a leaderboard. The supervised candidates are Ridge (linear reference), a single Decision Tree (non-linear but high-variance), Random Forest (variance reduction and a check on boosting), HistGradientBoosting and XGBoost (regularised tabular boosters), persistence (a demanding autocorrelation baseline), k-NN and a small MLP (additional validation comparisons). The k-NN and MLP results did not displace XGBoost. The control candidates are DQN (main deep RL learner), Double DQN (overestimation control), tabular Q-Learning and SARSA (off-policy and on-policy comparison), REINFORCE (policy-gradient baseline), longest-queue-first (greedy heuristic), actuated control (classical adaptive baseline), and the hybrid DQN that adds four supervised forecasts to the S2 state. Exact configurations are in Section 4.5 and `configs/sl.yaml`/`configs/rl_agents.yaml`; the hybrid is refined only after the predictor and RL-only recipe have been shortlisted.

## 5.2 Experimental setup and metrics

All supervised candidates use the same chronological split, the same target, the same preprocessing contract and the same validation rows. The validation set is 9,600 rows from the middle of each run; the test set is 4,800 rows from the late part of each run. Hyper-parameter tuning is performed on validation only. The test set is used once, after the model is frozen.

The supervised metrics are:

- **MAE** (vehicles): the average absolute error. It is the primary metric because it is in the same units as the target and is easy to interpret.
- **RMSE** (vehicles): the square root of the mean squared error. It penalises large errors more than MAE.
- **R²**: the proportion of target variance explained. It is useful for comparing models across splits, but it can be misleading when the target variance is low.
- **MAPE** (%): the mean absolute percentage error. It is reported for completeness but is unstable when the actual count is near zero.

All RL candidates use the same environment, action space, reward, decision interval, safety constraints and validation cells. The validation set is 20 cells: five scenarios × four seeds (42–45). The final held-out set is a separate 20 cells with seeds 6000–6003. The RL metrics are:

- **Queue**: mean total queue length across approaches and timestamps.
- **Waiting**: mean total waiting time per cell.
- **Travel time**: mean completed-trip travel time.
- **Throughput**: completed vehicles per hour.
- **Reward**: mean episode reward under the shared reward function.

The baseline for the supervised task is persistence. The baseline for the control task is fixed-time control, with actuated control as the stronger classical comparator. A candidate is only interesting if it beats the relevant baseline on the held-out cells, not merely on training or validation.

**Fairness controls.** The same network, vehicle parameters, demand seeds, episode length, decision interval and reward are used for every controller. The RL-only and hybrid controllers use the same DQN architecture and training recipe. The only difference is the state vector. The hybrid predictor is frozen, so the comparison does not give the hybrid extra representation-learning capacity. The fixed and actuated controllers do not use checkpoints or learned parameters, but they do use the same simulation and metrics.

## 5.3 Baseline results and comparison

### 5.3.1 Supervised validation results

The validation comparison is shown below. All models use the F4 feature set unless stated otherwise. The tuned XGBoost and HGB rows use the selected hyper-parameters; the other rows use their registry defaults or the settings in `configs/sl.yaml`.

| Model | Configuration | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| Ridge | default, F4 | 5.0173 | 7.0570 | 0.7957 |
| Decision Tree | default, F4 | 5.5890 | 8.1907 | 0.7248 |
| Random Forest | default, F4 | 5.0453 | 7.3175 | 0.7803 |
| HistGradientBoosting | lr 0.05, 300 iterations | 4.8877 | 6.8950 | 0.8050 |
| **XGBoost** | **tuned, F4** | **4.8690** | **6.8956** | **0.8049** |
| Persistence | latest count | 6.1915 | 8.3032 | 0.7172 |
| k-NN | 15 neighbours, distance weighting | 5.1111 | 7.2928 | 0.7818 |
| MLP | 128×64 hidden layers | 5.6505 | 7.9524 | 0.7406 |

XGBoost and HGB are effectively tied on validation: the MAE difference is 0.0187 vehicles, which is small relative to the spread of errors. XGBoost has a marginally lower MAE; HGB has a marginally lower RMSE. The decision between them is therefore not driven by a decisive validation win. XGBoost was selected because it was the pre-registered main candidate, it has a stable feature contract, and its regularisation settings were easier to freeze for the hybrid wrapper. HGB remains a credible alternative and is discussed in the error analysis.

The k-NN and MLP rows are additional validation comparisons. Both are weaker than XGBoost (MAE 5.1111 and 5.6505 versus 4.8690) and did not change the selected model or the test evaluation.

The linear Ridge model is surprisingly competitive: its validation MAE is 5.0173, only 0.15 vehicles worse than XGBoost. This is a useful finding. It shows that most of the predictable signal is linear and lag-driven, and that the more complex models earn only a modest gain. The Decision Tree is the weakest non-naive model, which is consistent with its high variance. Random Forest improves on the single tree but does not beat boosting. Persistence is clearly worse than every learned model, so the models are learning something beyond "copy the latest count".

### 5.3.2 Reinforcement-learning validation results

The deep RL and hybrid validation results are shown below. The numbers are means over the 20 validation cells, with the family mean across training seeds where applicable.

| Controller | Queue | Waiting (s) | Travel (s) | Throughput (veh/h) |
|---|---:|---:|---:|---:|
| Fixed time | 22.436 | 469.937 | 130.337 | 1,975.65 |
| DQN S0 | 15.888 | 341.745 | 116.165 | 1,995.38 |
| DQN S1 | 17.141 | 361.015 | 119.751 | 1,993.27 |
| Double DQN S0 | **15.637** | **338.782** | **115.528** | **1,995.68** |
| Double DQN S1 | 17.323 | 354.655 | 120.079 | 1,992.75 |
| Hybrid S2 | 17.283 | 349.934 | 120.045 | 1,992.22 |

Bold marks the best validation mean per metric; it does not indicate the final controller selection. DQN S0 remains the selected RL-only controller.

The DQN S0 is the better of the two base DQN state variants on validation queue and waiting. The Double DQN S0 is slightly better numerically (15.637 vs 15.888 queue; 338.782 vs 341.745 waiting), but the difference is small and does not justify the additional complexity for the final controller. The DQN S1 is worse than S0 overall: the phase-elapsed feature helps on some scenarios but hurts on the uneven scenario, where the agent's timing decisions interact badly with the asymmetric demand. The hybrid S2 is also worse than S0 on validation, which is an early warning that the forecast features may not be adding value.

The tabular and heuristic validation results are shown separately because they do not produce travel-time and throughput metrics in the same table.

| Controller | Queue | Waiting (s) | Comment |
|---|---:|---:|---|
| Q-Learning S0 | 20.995 | 425.337 | Better than fixed, worse than DQN |
| Q-Learning S1 | 20.639 | 521.095 | Waiting is worse than fixed; seed 1042 is unstable |
| SARSA S1 | 19.453 | 452.947 | On-policy update; still worse than DQN |
| REINFORCE S1 | 19.094 | 409.572 | Policy gradient; competitive with Q-Learning, worse than DQN |
| Longest-queue-first | 19.776 | 394.652 | Strong heuristic; no learning |

The tabular results confirm that the problem is not trivial. Q-Learning and SARSA can beat fixed-time on queue, but they are far behind DQN and they are sensitive to discretisation and seed. Q-Learning S0 improved waiting over S1 (425.337 s vs 521.095 s) but had a slightly higher queue (20.995 vs 20.639); neither variant approached DQN S0. The Q-Learning S1 seed 1042 run is a genuine instability: its waiting time is 617.4 s, worse than fixed-time. This is not a rounding artefact; it is a reproducible failure of the tabular representation on the uneven demand pattern. The longest-queue-first heuristic is surprisingly strong on waiting, which is a reminder that a well-chosen rule can be competitive with a learned policy on a single intersection.

### 5.3.3 Baseline interpretation

The validation results support three conclusions. First, learned control is clearly better than fixed-time control on average. The best DQN cuts queue by about 29% and waiting by about 27% relative to fixed-time on validation. Second, the choice of state matters: S0 is better than S1 overall, and the difference is not uniform across scenarios. Third, the hybrid is not automatically better than RL-only. The validation hybrid is worse than S0 on every aggregate metric, which motivates the more detailed analysis in Part B.

The validation results are not the final result. They are used to shortlist models. The held-out comparison in Section 7 is the basis for the final claim.

## 5.4 Error, pattern and feature analysis

### 5.4.1 Supervised test performance

The selected XGBoost/F4 model was evaluated once on the 4,800-row test set. It achieved:

| Metric | Value |
|---|---:|
| MAE | **4.2972 vehicles** |
| RMSE | **6.1386 vehicles** |
| R² | **0.8203** |
| MAPE | **68.46%** |

The test MAE is lower than the validation MAE (4.2972 vs 4.8690), which may look surprising. It is explained by the test window: the test split falls in a later, calmer part of the episode for several scenarios, and its target mean is lower than validation (13.22 vs 16.60). The test set is not "easier" in a leakage sense; it is a different temporal regime. The one-shot test result is therefore a valid estimate for that regime, not a guarantee that the model will improve on validation in general.

The direction-level errors show that the model is not equally accurate everywhere:

| Direction | MAE | RMSE | R² |
|---|---:|---:|---:|
| East | 4.403 | 6.188 | 0.793 |
| North | 5.648 | 8.481 | 0.845 |
| South | 3.398 | 4.320 | 0.573 |
| West | 3.740 | 4.675 | 0.639 |

The north approach has the highest absolute error because it carries the highest demand and the most variance. The south and west approaches have lower errors but also lower R², because their target variance is smaller; a small absolute error can still leave a large fraction of variance unexplained. The east approach is intermediate. These differences are consistent with the EDA: the north approach is the busiest and the west approach has the weakest autocorrelation.

The scenario-level errors are more revealing:

| Scenario | MAE | R² |
|---|---:|---:|
| Low | 2.198 | 0.091 |
| Medium | 4.295 | 0.078 |
| High | 4.539 | 0.794 |
| Uneven | 3.036 | 0.974 |
| Changing | 7.417 | −7.463 |

The `changing` scenario is the clear failure. Its MAE is 7.417, and its R² is negative, which means the model is worse than predicting the mean for that split. This is not a bug in the implementation; it is a structural limitation. The model sees only history, and the scenario contains an abrupt step change at 1,800 s and another at 2,700 s. A 300 s-ahead forecast cannot know that a step change is about to occur unless the change is already visible in the recent history. The test window includes the aftermath of the step down, and the model's lag features carry the pre-step level for too long. The low R² for `low` and `medium` also shows that R² is not a good summary when the target variance is small; MAE is more informative.

### 5.4.2 Feature ablation

The F0–F4 ablation uses an untuned XGBoost model, so it isolates the effect of the feature set rather than the effect of tuning.

| Feature set | MAE | RMSE | R² |
|---|---:|---:|---:|
| F0 | 5.9669 | 8.1688 | 0.7263 |
| F1 | 5.0830 | 7.2736 | 0.7830 |
| F2 | 4.9296 | 7.0689 | 0.7950 |
| F3 | 4.9084 | 7.0396 | 0.7967 |
| F4 | 4.9328 | 6.9777 | 0.8003 |

The largest gain comes from F0 to F1: adding count lags and rolling statistics reduces MAE by 0.884 vehicles. This is the core predictive signal. F1 to F2 adds a smaller gain (0.153), F2 to F3 adds only 0.021, and F3 to F4 is slightly worse on MAE (4.9328 vs 4.9084) but slightly better on RMSE. The signal-state features and cross-direction imbalance features add little for the supervised model. This is an honest negative result about feature engineering: the hand-crafted signal and imbalance features did not earn their place on validation.

F4 was retained for three reasons: it was pre-registered as the main feature set, the tuned F4 model was the best overall validation model, and the cross-direction features are interpretable for the hybrid controller. The ablation shows that F3 would have been a defensible choice; the difference is small. The report states this rather than pretending that F4 is decisively better.

![Feature-set ablation for XGBoost. Most of the predictive gain comes from count lags and rolling statistics; signal and imbalance features add little.](figures/sl_feature_ablation.png)

*Figure 5.1 — Feature-set ablation for XGBoost. Most of the predictive gain comes from count lags and rolling statistics; signal and imbalance features add little.*

The permutation importance analysis points in the same direction. `count_lag_12` is the dominant feature, followed by the rolling means. Queue, speed and signal features contribute much less. This is consistent with the autocorrelation analysis: the 60 s lag is highly correlated with the 300 s-ahead count, so a model can do well by learning a smoothed persistence rule. The partial-dependence plot for XGBoost shows a monotone relationship between the 60 s lag and the predicted count, with a flattening at high counts.

![Partial dependence of the XGBoost prediction on the 60 s count lag. The relationship is monotone and flattens at high counts.](figures/sl_partial_dependence_xgboost.png)

*Figure 5.2 — Partial dependence of the XGBoost prediction on the 60 s count lag. The relationship is monotone and flattens at high counts.*

### 5.4.3 Cross-distribution robustness

A model that only works on the demand level it was trained on is not useful for control. The project therefore tested cross-distribution generalisation by training on a subset of scenarios and evaluating on the held-out scenario.

| Training scenarios | Evaluation scenario | Effect |
|---|---|---|
| Low + medium | High | MAE increases by about 75.9% |
| Low + medium | Uneven | MAE increases by about 363% |
| Low + medium | Changing | MAE increases by about 54% |
| All except uneven | Uneven | MAE rises from 3.579 to 5.780 (untuned XGBoost) |
| All except changing | Changing | MAE stays around 9.4 |

The uneven scenario is the most sensitive to being left out. When **untuned** XGBoost is trained without uneven demand, its MAE on uneven rises from 3.579 to 5.780, a 61.5% increase. This is the cross-distribution/feature-set check, not the tuned selected model. This is expected: the uneven scenario has a dominant north approach that is not represented in the balanced training scenarios. The changing scenario is different: even when it is included in training, its MAE stays around 9.4, because the step change is not predictable from history alone. This is a structural limitation, not a data-splitting problem.

The cross-distribution result has a direct implication for the hybrid controller. The predictor was trained on all five scenarios, so it has seen uneven and changing demand during supervised training. But the controller is evaluated on new seeds, and the predictor's errors on the changing scenario are large. If the controller relies on the forecast in the changing scenario, it may be misled. Section 6 examines whether this happened.

### 5.4.4 RL state and behaviour analysis

The RL state ablation compares S0 (current state) and S1 (current state plus phase elapsed time). On validation, S0 has lower queue (15.888 vs 17.141) and waiting (341.745 vs 361.015). The difference is not uniform across scenarios: S1 is better on low, high and changing, while S0 is much better on uneven. The uneven result dominates the aggregate because the uneven scenario has the largest queues. This is a plausible mechanism: in an asymmetric scenario, the phase-elapsed feature encourages the agent to hold a green for a fixed time, which can starve the minor approaches; S0's lack of an explicit timer makes the policy more responsive to the queue state.

The behaviour diagnostics support this interpretation. DQN S0 switches about 79 times per hour, with a mean axis green of about 45 s. The uneven scenario's maximum waiting time is 439.5 s for S0, compared with 2,531 s for fixed-time, 1,022.5 s for S1, and 1,295.5 s for Q-Learning. The S0 policy is not perfectly fair, but it substantially reduces the worst-case starvation. The Q-Learning policy is much worse on uneven, and its changing-scenario maximum waiting time is 1,715 s. This is consistent with the tabular agent's coarse state and unstable seed 1042 run.

The perturbation analysis tests how often the agent changes its action when a state feature is perturbed. For S0, perturbing the phase one-hot changes the action 33.7% of the time, perturbing the time feature changes it 27.1%, and perturbing the north–south or east–west queue changes it only 1.5% or 2.8%. For S1, phase perturbation changes the action 35.4% and time perturbation 35.6%. For Q-Learning, phase perturbation changes 31.9%, time 22.2%, and queue perturbations 0%. The DQN is sensitive to phase and time, which is expected because those features determine whether a switch is legal; the queue features have a smaller marginal effect because the network has already aggregated them into the phase decision. The Q-Learning agent's zero sensitivity to queue perturbation is a warning: its discretisation may be collapsing distinct queue states into the same bin.

## 5.5 Shortlisting

The shortlist is based on validation performance, robustness, complexity, interpretability and runtime. The criteria are explicit so that the selection is not a post-hoc rationalisation.

| Criterion | Evidence | Shortlisted |
|---|---|---|
| Supervised accuracy | XGBoost/F4 validation MAE 4.8690; HGB 4.8877; Ridge 5.0173 | XGBoost/F4, HGB |
| Supervised robustness | Cross-distribution degradation on uneven/changing; XGBoost and HGB similar | XGBoost/F4 (pre-registered, stable contract) |
| RL accuracy | DQN S0 validation queue 15.888, waiting 341.745 | DQN S0 |
| RL robustness | S0 better on uneven; S1 better on low/high/changing; Double DQN small gain | DQN S0, Double DQN S0 |
| Complexity | DQN S0 simpler than hybrid; Double DQN adds a target-rule change | DQN S0 |
| Interpretability | Tabular Q-Learning interpretable but unstable; DQN less interpretable but stronger | DQN S0 for performance; Q-Learning as diagnostic |
| Runtime | DQN training is the dominant cost; evaluation is fast | DQN S0 |
| Hybrid potential | S2 validation worse than S0 but close to S1; worth a controlled Part B test | Hybrid S2 |

The shortlist is therefore:

1. **Supervised:** XGBoost/F4, with HGB as the main alternative.
2. **RL-only:** DQN S0, with Double DQN S0 as a robustness check.
3. **Hybrid:** DQN S2, using the frozen XGBoost/F4 predictor.
4. **Baselines:** fixed-time, actuated, Q-Learning, SARSA, REINFORCE and longest-queue-first.

The hybrid is shortlisted even though its validation result is worse than S0, because the validation difference is small and because the research question requires a controlled test. Part B refines the hybrid and evaluates whether the forecast features help under the final protocol.

---

# 6. Part B — Refining the Model / System

## 6.1 Optimisation strategy

### 6.1.1 Supervised tuning

The supervised tuning used two search strategies on the same frozen splits: an exhaustive grid over a small, pre-registered space, and a randomised search over broader distributions. The grid is appropriate when the space is small and the candidate values are well understood; the randomised search is appropriate when the space is larger and the marginal value of exhaustive coverage is low. Both use expanding time-block cross-validation with a 300 s embargo, so every fold respects the temporal order.

| Model | Grid space | Random space | Selected settings |
|---|---|---|---|
| Ridge | `alpha` ∈ {0.01, 0.1, 1, 10, 100, 1000} | loguniform(0.01, 1000) | `alpha=1.0` |
| Decision Tree | `max_depth` ∈ {6, 12, 18, None}; `min_samples_leaf` ∈ {1, 5, 20} | randint(6, 18); randint(1, 20) | `max_depth=12`, `min_samples_leaf=5` |
| Random Forest | `n_estimators` ∈ {200, 300}; `max_depth` ∈ {12, 16, None}; `min_samples_leaf` ∈ {1, 2, 4} | randint(200, 500); randint(10, 24); randint(1, 5) | 300 trees, depth 16, leaf 2 |
| HistGradientBoosting | `max_iter` ∈ {200, 300}; `learning_rate` ∈ {0.05, 0.08, 0.12} | randint(200, 500); loguniform(0.03, 0.20); randint(8, 32); loguniform(0.0001, 1.0) | `max_iter=300`, `lr=0.05`, `max_leaf_nodes=10`, no early stopping |
| XGBoost | `n_estimators` ∈ {200, 300}; `learning_rate` ∈ {0.05, 0.1}; `max_depth` ∈ {4, 6} | randint(200, 500); loguniform(0.03, 0.15); randint(4, 8); uniform(0.5, 0.9); randint(20, 120) | 200 trees, `lr=0.05`, depth 4, `min_child_weight=50`, `subsample=0.6` |

The search-strategy comparison is a useful methodological result:

| Model | Grid best MAE | Random best MAE | Difference |
|---|---:|---:|---:|
| HistGradientBoosting | 4.8877 | 4.8923 | Grid better by 0.09% |
| XGBoost | 4.8690 | 4.9258 | Grid better by 1.17% |

The grid won on both models, but the margin is small for HGB and modest for XGBoost. This does not mean grid search is always better. The grids were deliberately small and informed by the validation data; random search would be more attractive if the space were larger or if each fit were more expensive. The project reports both because the comparison is part of the methodology, not because one strategy is universally superior.

The selected XGBoost settings improved validation MAE from 4.9328 (untuned default) to 4.8690, a gain of 0.0638 vehicles. The gain is real but small. The HGB model was already at its best setting (4.8877) and did not improve materially under the grid. The tuned XGBoost is therefore the selected model, but the margin over HGB is too small to claim a decisive algorithmic advantage.

### 6.1.2 RL tuning and design refinement

The RL refinement focused on state representation, action abstraction, reward scale and safety guards rather than on an exhaustive hyper-parameter sweep. The environment and reward were frozen before the final comparison so that all agents faced the same problem. The main design choices were:

- **Action abstraction.** The agent chooses only the two through greens (0 and 4), not the left-turn phases. The environment inserts the legal clearance. This reduces the action space from four greens to two and removes unsafe transitions. The cost is that the agent cannot explicitly request a protected-left phase; the environment serves left turns as part of the clearance path. This is a reasonable simplification for a single intersection with a 70% straight movement share.
- **Minimum hold and maximum red.** The agents use a 30 s minimum hold and a 120 s maximum red. Without a minimum hold, the agent can switch too often and waste capacity on clearance; without a maximum red, it can starve an approach. These are policy-side guards, not changes to the reward. They are the same for RL-only and hybrid.
- **Reward scale.** The reward is \(-(Q + 0.1W)\). The 0.1 weight on waiting prevents the waiting term from dominating the queue term. A larger weight would encourage the agent to serve waiting vehicles even when the queue is short; a smaller weight would ignore fairness. The chosen scale was validated on the development seeds and frozen before the final run.
- **Training budget.** Each agent trains for 200 episodes of 3,600 s on the medium scenario. The learning curves show that queue converges around episode 60 and waiting/reward around episode 100–117. A longer training run would increase cost without a clear validation gain. The final checkpoint is selected on validation, not on the last training episode.
- **Seeds.** DQN and hybrid are trained with seeds 42, 542 and 1042. The selected checkpoints are seed 1042 for both. The seed choice is based on validation, not on the final held-out seeds.

The DQN training curve is shown below. The queue metric converges quickly; waiting and reward are noisier because they depend on the demand realisation and on the agent's exploration.

![DQN and hybrid training curves. Queue converges earlier than waiting and reward; the shaded bands show seed variability.](figures/final_learning_curves.png)

*Figure 6.1 — DQN and hybrid training curves. Queue converges earlier than waiting and reward; the shaded bands show seed variability.*

The DQN S0 training run finishes with a training queue of 12.50, waiting of 215.35 s and reward of −8,168.7. The Q-Learning S1 run finishes with a queue of 12.67 and waiting of 221.9 s, but its validation mean is much worse (14.669 queue, 310.975 waiting) and seed 1042 is unstable at 617.4 s waiting. The gap between training and validation is a reminder that the medium training scenario is not representative of the uneven and changing scenarios.

## 6.2 Advanced and combined approaches

### 6.2.1 Supervised ensembles

The project tested two simple ensembles of the two strongest supervised models, HGB and XGBoost:

| Ensemble | Validation MAE |
|---|---:|
| Simple average HGB + XGBoost | 4.8644 |
| Weighted 0.3 HGB / 0.7 XGBoost | 4.8633 |
| XGBoost alone | 4.8690 |

The weighted ensemble is nominally better by 0.0057 MAE. The paired difference against XGBoost is −0.0058 with a 95% interval of [−0.0239, +0.0137], which includes zero. The ensemble is therefore not significantly better, and it adds a second model to train, version and explain. It was rejected. This is a good example of a refinement that looks attractive on a leaderboard but does not survive a paired test.

### 6.2.2 Hybrid SL+RL integration

The hybrid controller is the main advanced approach. It uses the frozen XGBoost/F4 predictor to add four 300 s-ahead counts to the DQN state. The design is described in Section 4.7. The validation comparison is:

| State | Queue | Waiting (s) | Travel (s) | Throughput (veh/h) |
|---|---:|---:|---:|---:|
| S0 (no forecast) | **15.888** | **341.745** | **116.165** | **1,995.38** |
| S1 (phase elapsed) | 17.141 | 361.015 | 119.751 | 1,993.27 |
| S2 (S1 + forecast) | 17.283 | 349.934 | 120.045 | 1,992.22 |

The hybrid is better than S1 on waiting (349.934 vs 361.015 s) but slightly worse on queue (17.283 vs 17.141 vehicles) and travel time (120.045 vs 119.751 s). It is worse than S0 on every aggregate metric: queue +1.395 vehicles, waiting +8.189 s and travel time +3.880 s. The forecast features do not compensate for the loss of the simpler S0 representation.

Why might this happen? There are four plausible mechanisms:

1. **Redundancy.** The current counts, queues and phase already contain most of the information in the 300 s forecast. The predictor's output is a smoothed function of the same history, so it adds little new information to the state.
2. **Prediction error.** The predictor's MAE is 4.30 vehicles on test, but its errors are much larger on the changing scenario. If the forecast is wrong at the moment of a decision, it can mislead the policy.
3. **Horizon mismatch.** The forecast is 300 s ahead, but the agent decides every 15 s and the environment's maximum green is 60 s. A 300 s look-ahead is longer than the controller's effective planning horizon; the forecast may be too coarse to change the immediate hold-or-switch decision.
4. **Optimisation difficulty.** Adding four continuous features increases the state dimension and the variance of the Q-function estimate. The DQN has the same training budget as S0, so it may not have enough samples to learn a reliable policy over the larger state space.

The perturbation analysis supports the redundancy and horizon explanations. On validation, perturbing the four predictions changes the hybrid action only 1.0% of the time; on the held-out cells it changes the action 3.8% of the time. The phase and time features change the action far more often (35.5% and 31.9% on held-out). The forecast is not ignored entirely, but it is a weak marginal signal compared with the current phase and queue state.

### 6.2.3 Double DQN and tabular alternatives

The Double DQN is the main algorithmic refinement of the RL-only controller. On validation, Double DQN S0 is slightly better than DQN S0: queue 15.637 vs 15.888, waiting 338.782 vs 341.745, travel 115.528 vs 116.165, throughput 1,995.68 vs 1,995.38. The improvement is consistent in direction but small. The project kept DQN S0 for the final controller because it is simpler, because the validation difference is not decisive, and because the final comparison already has a negative hybrid result that does not need a second confound. Double DQN remains a credible alternative and a candidate for future work.

SARSA and REINFORCE are weaker than DQN but not disastrous. SARSA S1 reaches 19.453 queue and 452.947 waiting; REINFORCE S1 reaches 19.094 and 409.572. Both beat fixed-time on queue, but they are far behind DQN. The longest-queue-first heuristic reaches 19.776 and 394.652, which is competitive with the tabular agents. This suggests that the value of the deep representation is real but not unlimited: on a single intersection, a simple queue-based rule can capture much of the benefit.

### 6.2.4 Why the hybrid was retained as a negative result

The hybrid was not discarded when it failed to beat S0 on validation. It was retained for the final held-out comparison because the research question requires an honest test, and because a validation difference of 1.4 queue vehicles could plausibly reverse on new seeds. The final result confirms the validation signal: the hybrid is statistically tied with actuated and nominally worse than RL-only on travel time (p≈0.038), a difference that is not robust to multiple-comparison correction. This is a negative result for the S2 design, but it is a positive result for the experimental method: the project did not stop at a convenient validation table.

## 6.3 Robustness, efficiency and scalability

### 6.3.1 Robustness of the supervised model

The cross-distribution analysis in Section 5.4.3 shows that the supervised model is sensitive to scenario shift. The uneven scenario is the most sensitive to being excluded from training; the changing scenario is difficult even when included. The model's average test MAE of 4.30 vehicles is therefore not a guarantee of robustness. A deployment would need to monitor the input distribution and retrain or fall back to persistence when the demand regime changes.

The model is more robust on the high scenario (MAE 4.539, R² 0.794) than on the low scenario (MAE 2.198, R² 0.091). The low scenario has a low absolute error but a low R² because the target variance is small. This is a good illustration of why a single metric is not enough: MAE says the model is accurate in absolute terms; R² says it explains little of the variation. For control, the absolute error is more relevant, because the controller needs to know the approximate count, not the proportion of variance explained.

### 6.3.2 Robustness of the RL controllers

The perturbation analysis is the main robustness test for the RL controllers. It asks how often the action changes when a feature is perturbed. The results are:

| Controller | Phase perturbation | Time perturbation | North–south queue perturbation | East–west queue perturbation |
|---|---:|---:|---:|---:|
| DQN S0 | 33.7% | 27.1% | 1.5% | 2.8% |
| DQN S1 | 35.4% | 35.6% | — | — |
| Q-Learning S1 | 31.9% | 22.2% | 0% | 0% |
| Hybrid S2 (held-out) | 35.5% | 31.9% | 3.3–4.3% | 3.3–4.3% |

The DQN is sensitive to phase and time, which is expected because those features determine the legal action. The queue perturbations have a smaller marginal effect, which suggests that the network has already encoded queue information in its hidden layers. The Q-Learning agent's zero sensitivity to queue perturbation is a weakness: its discretisation may map different queue states to the same bin, so perturbing the queue does not change the action. The hybrid's prediction perturbations change the action only 1.0% on validation and 3.8% on held-out, which is consistent with the forecast being a weak marginal signal.

The recovery analysis tests how quickly a controller returns to its pre-step queue level after the changing scenario's step change. On validation, the fixed-time controller recovers in 318.75 s, DQN S0 in 341.25 s, DQN S1 in 341.25 s, and the hybrid in 326.25 s; these differences are small. On the held-out final seeds, RL-only S0 recovered in 412.5 s and the hybrid in 510.0 s. All runs recovered, and the hybrid was about 97.5 s slower. The changing scenario is difficult for all controllers, so recovery time should be read as a secondary diagnostic rather than a decisive ranking criterion. The changing scenario is difficult for all controllers because the step change is abrupt and the controller has no explicit change-point detector. The hybrid's slightly faster recovery may be due to its forecast features, but the difference is small and should not be over-interpreted.

### 6.3.3 Efficiency and scalability

The supervised model is cheap at inference time: a single XGBoost prediction over 41 features is negligible compared with a SUMO step. The DQN forward pass is also cheap. The dominant cost is simulation: training 200 episodes of 3,600 s and evaluating 20 cells per controller requires many SUMO steps. The final aggregate stage is fast (about 10 s on the development machine), and the hermetic test suite runs in about 25 s. The integration suite, which launches SUMO, is slower and is therefore opt-in.

The pipeline is scalable in the sense that scenarios, seeds and controllers are configuration-driven. Adding a controller requires a registry entry and a config block; adding a scenario requires a demand definition. The single-intersection design does not scale directly to a network, because it has no coordination, no spillback between junctions and no shared reward. A multi-intersection extension would need a different state representation, a communication or coordination mechanism, and a more careful safety case.

## 6.4 Before-and-after comparison

The before-and-after comparison isolates what the refinements actually changed.

### 6.4.1 Supervised before and after

| Stage | Validation MAE | Change |
|---|---:|---:|
| XGBoost default, F4 | 4.9328 | — |
| XGBoost tuned, F4 | **4.8690** | −0.0638 (−1.3%) |
| HGB tuned, F4 | 4.8877 | −0.0451 vs XGBoost default |
| Simple HGB+XGB ensemble | 4.8644 | −0.0046 vs tuned XGBoost |
| Weighted HGB+XGB ensemble | 4.8633 | −0.0057 vs tuned XGBoost (not significant) |

The tuning gain is small but real. The ensemble gain is smaller and not statistically significant. The one-shot test MAE is 4.2972, which is lower than validation but should not be compared directly because the test regime is different. The before-and-after story is therefore modest: the main value came from the feature representation (F0 to F1), not from aggressive tuning or ensembling.

### 6.4.2 RL before and after

| Stage | Queue | Waiting (s) | Comment |
|---|---:|---:|---|
| DQN S1 (validation) | 17.141 | 361.015 | Phase-elapsed state |
| DQN S0 (validation) | **15.888** | **341.745** | Simpler state wins overall |
| Double DQN S0 (validation) | 15.637 | 338.782 | Small numerical gain; not selected |
| Hybrid S2 (validation) | 17.283 | 349.934 | Forecast does not beat S0 |
| DQN S0 (held-out) | **16.472** | **345.630** | Final RL-only |
| Hybrid S2 (held-out) | 17.388 | 360.124 | Final hybrid |
| Actuated (held-out) | 17.123 | 358.989 | Strong classical baseline |
| Fixed (held-out) | 23.325 | 487.512 | Reference |

The before-and-after comparison shows that the biggest RL gain came from choosing the right state representation, not from adding more information. S0 beats S1, and S0 beats S2. The hybrid's forecast features did not improve the policy. The Double DQN's small gain is a reminder that algorithmic refinements can be real but too small to matter relative to the choice of state and the stochasticity of the evaluation.

The final held-out result is analysed in Section 7. The key point for Part B is that the refinement process was disciplined: each change was evaluated on validation, the final model was frozen, and the held-out comparison was run once. The negative hybrid result is not a failure of the process; it is the process working as intended.

# 7. Results, Evaluation and Discussion

## 7.1 Held-out protocol and integrity

The final comparison uses seeds 6000, 6001, 6002 and 6003 across the five scenarios, giving 20 cells per controller and 80 cells in total. The seeds were reserved before the final run and were not used for training, hyper-parameter tuning, checkpoint selection or feature selection. The selected supervised model is XGBoost/F4 (`models/sl/F4/xgboost/predictor.joblib`). The selected RL-only checkpoint is DQN S0 seed 1042 (`models/rl/final_rl_only`). The selected hybrid checkpoint is S2 seed 1042 (`models/rl/hybrid/hybrid_dqn/medium_seed1042`). Fixed-time and actuated control have no checkpoints.

Every controller is evaluated on the same 20 scenario–seed cells. The simulation duration, network, vehicle parameters, demand process and metrics are identical. The final table is therefore a paired comparison, not a comparison of independent samples. The aggregate stage reads the per-cell files, computes the overall and per-scenario means, and writes the paired bootstrap and Wilcoxon results. The final summary and paired tables are rebuilt from the stored per-cell data at 10,000 bootstrap resamples; figure byte-identity is not claimed. This confirms that the table is produced by the committed pipeline.

No model was changed after the held-out results were inspected. The hybrid was already shortlisted on validation, and its negative result is reported as found. The report does not claim that the final seeds were used for model selection; they were not.

## 7.2 Overall controller comparison

The final held-out results are:

| Controller | Queue (veh) | Waiting (s) | Travel (s) | Throughput (veh/h) | Reward |
|---|---:|---:|---:|---:|---:|
| Fixed time | 23.3246 | 487.5119 | 132.8920 | 1,975.2 | −17,298.185 |
| Actuated | 17.1227 | 358.9885 | 119.2726 | 1,996.0 | −12,725.175 |
| Hybrid S2 | 17.3879 | 360.1242 | 120.5465 | 1,994.0 | −12,816.080 |
| **RL-only DQN S0** | **16.4719** | **345.6304** | **117.2191** | **1,995.3** | **−12,248.380** |

The relative changes versus fixed-time control are:

| Controller | Queue | Waiting | Travel | Throughput |
|---|---:|---:|---:|---:|
| Actuated | −26.6% | −26.4% | −10.2% | +1.1% |
| Hybrid S2 | −25.4% | −26.1% | −9.3% | +0.95% |
| RL-only DQN S0 | **−29.4%** | **−29.1%** | **−11.8%** | +1.0% |

The headline is clear. All three adaptive controllers beat fixed-time control by a large margin. RL-only is the best numerical controller on queue, waiting and travel time. Actuated is a close second and is slightly better than RL-only on throughput (1,996.0 vs 1,995.3 veh/h), although the difference is tiny. The hybrid is third on queue, waiting and travel time, but its differences from actuated are small.

![Final held-out comparison across the four controllers. RL-only is numerically best on queue, waiting and travel time; actuated is close; hybrid is third; fixed-time is clearly worst.](figures/final_overall.png)

*Figure 7.1 — Final held-out comparison across the four controllers. RL-only is numerically best on queue, waiting and travel time; actuated is close; hybrid is third; fixed-time is clearly worst.*

The practical interpretation is that the adaptive controllers are not merely statistically better than fixed-time; they are substantially better in absolute terms. A 29% reduction in queue and waiting is meaningful for a single intersection, and a 12% reduction in travel time is consistent with fewer stops and shorter delays. The throughput gain is small because the intersection is already near its capacity in the high scenario; the adaptive controllers mainly reduce delay rather than increase the number of vehicles served.

## 7.3 Paired statistical comparisons

### 7.3.1 Adaptive controllers versus fixed-time

The paired bootstrap and Wilcoxon results versus fixed-time are:

| Comparison | Metric | Mean difference | 95% CI | Wilcoxon p | Cells better |
|---|---|---:|---|---:|---:|
| Actuated − fixed | Queue | −6.202 | [−8.822, −3.746] | 2.67e−05 | 17/20 |
| Actuated − fixed | Waiting | −128.523 | [−180.753, −81.205] | 1.91e−06 | 20/20 |
| Actuated − fixed | Travel | −13.619 | [−21.757, −6.106] | 0.00121 | 16/20 |
| Actuated − fixed | Throughput | +20.8 | [7.95, 35.75] | 0.00835 | — |
| Hybrid − fixed | Queue | −5.937 | [−8.803, −3.383] | 4.0e−06 | 19/20 |
| Hybrid − fixed | Waiting | −127.388 | [−178.752, −80.596] | 4.0e−06 | 19/20 |
| Hybrid − fixed | Travel | −12.346 | [−20.795, −4.806] | 0.00271 | 16/20 |
| Hybrid − fixed | Throughput | +18.8 | [6.4, 33.25] | 0.0221 | — |
| RL-only − fixed | Queue | −6.853 | [−10.370, −3.797] | 2.0e−06 | 20/20 |
| RL-only − fixed | Waiting | −141.881 | [−206.278, −84.308] | 2.0e−06 | 20/20 |
| RL-only − fixed | Travel | −15.673 | [−26.438, −6.038] | 4.77e−05 | 18/20 |
| RL-only − fixed | Throughput | +20.1 | [6.75, 36.0] | 0.00944 | — |

All three adaptive controllers are significantly better than fixed-time on queue, waiting and travel time. The waiting-time result is the most consistent: actuated and RL-only are better in all 20 cells, and the hybrid is better in 19/20. Queue is also consistent: RL-only is better in all 20 cells, actuated in 17/20, hybrid in 19/20. Travel time is slightly less consistent because it depends on the completed-trip sample and on route timing; still, the confidence intervals exclude zero for all three controllers.

The throughput result is smaller but positive: +20.8 veh/h for actuated, +18.8 for hybrid and +20.1 for RL-only. The high scenario is near capacity, so the adaptive controllers cannot create much additional throughput; their main benefit is reducing delay. The throughput confidence intervals exclude zero, which suggests that the adaptive controllers also serve slightly more vehicles within the episode.

### 7.3.2 Adaptive controllers versus each other

The adaptive-versus-adaptive comparisons are the core of the research question:

| Comparison | Metric | Mean difference | 95% CI | Wilcoxon p | Cells better |
|---|---|---:|---|---:|---:|
| RL-only − actuated | Queue | −0.651 | [−1.922, +0.573] | 0.294 | 9/20 |
| RL-only − actuated | Waiting | −13.358 | [−37.241, +10.787] | 0.202 | 10/20 |
| RL-only − actuated | Travel | −2.054 | [−5.291, +1.031] | 0.368 | 9/20 |
| Hybrid − actuated | Queue | +0.265 | [−0.620, +1.209] | 0.701 | 9/20 |
| Hybrid − actuated | Waiting | +1.136 | [−19.615, +22.620] | 1.000 | 10/20 |
| Hybrid − actuated | Travel | +1.274 | [−0.821, +3.480] | 0.388 | 9/20 |
| Hybrid − RL-only | Queue | +0.916 | [+0.012, +1.865] | 0.0898 | 6/20 |
| Hybrid − RL-only | Waiting | +14.494 | [−6.369, +35.412] | 0.1815 | 6/20 |
| Hybrid − RL-only | Travel | +3.327 | [+0.627, +6.483] | 0.0385 | 5/20 |

A negative difference favours the first controller; a positive difference favours the second. The RL-only controller is numerically better than actuated on queue, waiting and travel time, but none of the differences is statistically significant. The confidence intervals are wide and cross zero, and the cell counts are close to 50/50 (9/20 or 10/20). The honest conclusion is that RL-only and actuated are statistically tied overall, even though RL-only is numerically ahead.

The hybrid is also statistically tied with actuated on every metric. Its queue difference is +0.265 vehicles, its waiting difference is +1.136 s, and its travel difference is +1.274 s; none is significant. The hybrid is therefore not worse than the classical baseline in a statistical sense, but it is not better either.

The hybrid-versus-RL comparison is the most important for the research question. The hybrid's queue is 0.916 vehicles higher than RL-only (p=0.090), waiting is 14.494 s higher (p=0.181), and travel is 3.327 s higher (p=0.0385). The queue and waiting differences are not significant at the 5% level. The travel difference is nominally significant, but it does not survive a Bonferroni correction across the six adaptive comparisons (0.0385 × 6 = 0.231). It should therefore be described as suggestive, not definitive. The direction is consistent: the hybrid is worse than RL-only on all three metrics, and it is better than RL-only in only 5–6 of 20 cells. The forecast did not improve the learned policy.

### 7.3.3 What the statistical results do and do not show

The results support a strong claim and a weaker claim. The strong claim is that all three adaptive controllers beat fixed-time control significantly and substantially. The weaker claim is that RL-only is the best adaptive controller. The numerical ranking is consistent across queue, waiting and travel time, but the differences between RL-only and actuated are not statistically significant. A cautious report should say "RL-only is numerically best and statistically tied with actuated" rather than "RL-only is proven best".

The same caution applies to the hybrid. The hybrid is not significantly worse than actuated, and its queue/waiting differences from RL-only are not significant. The travel difference is nominally significant but not robust to multiple-comparison correction. The defensible conclusion is that the hybrid does not add value over RL-only, not that it is catastrophically worse. The negative result is about the absence of an improvement, not the presence of a large regression.

## 7.4 Scenario-level behaviour

The aggregate table hides important differences between scenarios. The per-scenario queue and waiting results are:

| Scenario | Fixed queue / waiting | Actuated queue / waiting | Hybrid queue / waiting | RL-only queue / waiting |
|---|---:|---:|---:|---:|
| Low | 6.565 / 128.865 | **3.791 / 43.826** | 5.056 / 82.970 | 5.094 / 83.640 |
| Medium | 17.764 / 369.860 | 17.835 / 346.802 | 15.728 / 294.376 | **15.286 / 287.899** |
| High | 36.695 / 790.283 | 29.180 / 687.695 | **29.170 / 641.675** | 29.947 / 674.278 |
| Uneven | 34.477 / 702.428 | 18.531 / 367.452 | 17.941 / 379.613 | **13.674 / 293.563** |
| Changing | 21.123 / 446.123 | **16.276 / 349.168** | 19.045 / 401.988 | 18.358 / 388.773 |

The ranking depends on the scenario. **Low:** actuated is clearly best (queue 3.791, waiting 43.826 s); the learned controllers beat fixed-time but not gap-out. **Medium:** RL-only is best (15.286/287.899), with hybrid close and actuated slightly worse than fixed-time on queue. **High:** hybrid is narrowly best on queue and waiting (29.170/641.675), but all adaptive controllers are close and the scenario is near capacity. **Uneven:** RL-only wins decisively (13.674/293.563), consistent with S0's advantage on asymmetric demand. **Changing:** actuated wins (16.276/349.168); the learned controllers are worse, and the hybrid is the worst adaptive controller, consistent with the predictor's negative R² on the step change. No controller wins every scenario. The aggregate tie therefore reflects a portfolio of strengths: RL-only on medium and uneven, actuated on low and changing, hybrid narrowly on high. This argues for context-aware or portfolio control rather than a universal winner.

![Per-scenario comparison of queue and waiting time. The ranking depends on the scenario: actuated wins low and changing, RL-only wins medium and uneven, and hybrid is narrowly best on high.](figures/final_by_scenario.png)

*Figure 7.2 — Per-scenario comparison of queue and waiting time. The ranking depends on the scenario: actuated wins low and changing, RL-only wins medium and uneven, and hybrid is narrowly best on high.*

## 7.5 Learning behaviour and safety

The DQN training curves show that queue converges earlier than waiting and reward. Queue converges around episode 60, while waiting and reward converge around episode 100–117. The hybrid curve is similar, which is expected because it uses the same DQN recipe. The learning curves are noisy because each episode is a different demand realisation and because epsilon-greedy exploration continues throughout training. The final checkpoint is selected on validation, not on the last training episode.

The safety episode is a separate integration test. It runs a 900 s low-demand episode with seed 42 and an adversarial policy that alternates between phase 0 and phase 4. The test passes:

- every observed phase is a valid phase 0–7;
- no green phase exceeds the maximum green plus one decision interval and clearance tolerance;
- no intentionally switched green is shorter than the minimum green;
- the episode terminates normally;
- the final reward and metrics are finite;
- SUMO reports zero teleports;
- the environment is closed in a `try/finally` block.

The safety test is not a proof of real-world safety. It does not cover pedestrians, cyclists, emergency vehicles, detector failure or communication loss. It does cover the specific failure modes that the action abstraction and clearance logic could introduce: invalid phases, missed clearance, minimum-green violations and runaway green durations. The zero-teleport result is also a useful check that the controller does not create blockages that force SUMO to remove vehicles.

**Post-audit training-label correction.** A code review after the final run found a rare transition-labelling issue. When a green reached the environment's 60 s maximum, the environment forced phase 2 or 6, but the recorded agent action could remain the requested hold. The agents now skip the TD transition when the forced phase is outside the allowed through-green actions, so future training does not use a corrupted target. The SUMO environment, action constraints and saved checkpoints are unchanged. The committed final checkpoints were trained before this correction; their evaluation remains valid because evaluation measures the executed policy in SUMO, not the stored TD label. The models were not retrained because the held-out seeds 6000–6003 had already been inspected and reusing them would invalidate the held-out claim.

The default test suite is hermetic: 293 tests pass without SUMO or generated data, and the 9 integration tests are opt-in. This split is an engineering contribution as well as a convenience. It means that a reviewer can clone the repository and run the unit tests immediately, and that the SUMO-dependent tests are clearly identified rather than failing mysteriously on a machine without SUMO.

## 7.6 Objective-by-objective assessment

| Objective | Evidence | Status |
|---|---|---|
| O1: Reproducible SUMO environment with stochastic demand | Poisson arrivals per seed; five scenarios; 20 validation cells; fixed/actuated/RL/hybrid all run | Met |
| O2: Supervised predictor with useful accuracy | XGBoost/F4 test MAE 4.30, RMSE 6.14, R² 0.820; beats persistence (6.19 MAE) | Met |
| O3: RL-only and hybrid controllers | DQN S0 and S2 trained; validation and held-out results; safety test | Met |
| O4: Held-out comparison with statistical tests | Seeds 6000–6003; paired bootstrap and Wilcoxon; all adaptive beat fixed | Met |
| O5: Determine whether SL improves RL | Hybrid vs RL: queue +0.916 (p=0.090), waiting +14.494 (p=0.181), travel +3.327 (p=0.038, not robust to correction) | Answered: no evidence of improvement |

The objectives were met in the sense that the project delivered the environment, models, evaluation and answer. The research question was answered negatively for the supervised component: the forecast did not improve the learned policy. This is a valid outcome, and it is more informative than a vague "hybrid is promising" claim.

## 7.7 Generalisation, practical impact and failure cases

### 7.7.1 Generalisation

The held-out seeds test generalisation to new demand realisations, not to a new city or a new network. The supervised model's cross-distribution results show that it generalises reasonably to high and uneven demand when those scenarios are in the training set, but it fails on the changing scenario. The RL controller's scenario results show that it generalises well to medium and uneven demand, but it is worse than actuated on low and changing demand. The hybrid's forecast does not rescue the changing scenario; it is the worst adaptive controller there.

The final seeds are a stronger test than a single trace, but they are still drawn from the same simulator and the same five scenario definitions. The results should not be extrapolated to a different intersection, a different vehicle mix or a different demand process without revalidation.

### 7.7.2 Practical impact

If the results held on a real intersection, the practical impact would be substantial. A 29% reduction in queue and waiting time could reduce fuel consumption, emissions and journey-time variability. A 12% reduction in travel time could improve reliability for commuters and freight. The throughput gain is small, which suggests that the main benefit is delay reduction rather than capacity expansion. The actuated controller captures most of the benefit with a simple rule, which is an important practical finding: a city does not necessarily need a deep RL controller to improve on fixed-time control.

The negative hybrid result also has practical value. Adding a supervised predictor increases system complexity: it requires a trained model, a feature pipeline, a 300 s history buffer, a contract check and a fallback path. If the predictor does not improve the policy, that complexity is not justified. The project's result suggests that a well-tuned RL-only controller or a classical actuated controller may be a better engineering choice for a single intersection.

### 7.7.3 Failure cases

The main failure cases are:

1. **Changing demand.** All controllers struggle with the step change. The supervised model has a negative R² on the changing split, and the hybrid is the worst adaptive controller on that scenario. A controller that cannot detect a regime change will lag behind it.
2. **Low demand.** Actuated control beats both RL controllers. At low demand, the optimal behaviour is to gap out quickly; a learned policy may overfit to the medium training scenario and hold greens longer than necessary.
3. **High demand.** The intersection is near capacity. All adaptive controllers reduce delay relative to fixed-time, but the differences among them are small and throughput is saturated. The high scenario is a stress test, not a regime where a large gain is possible.
4. **Uneven demand.** The RL-only controller is best, but all controllers still leave residual queue on the over-capacity north approach. The scenario is intentionally over capacity, so some delay is unavoidable.
5. **Tabular RL instability.** Q-Learning seed 1042 has a waiting time of 617.4 s, worse than fixed-time. The state discretisation and rare visits make the tabular agent unreliable on asymmetric demand.
6. **Hybrid forecast errors.** The predictor's MAE is 4.30 vehicles on average, but its errors are larger on the changing scenario. The hybrid's perturbation analysis shows that the forecast changes the action only 1–4% of the time, so it is a weak signal even when it is accurate.

These failure cases are not incidental. They define the boundary of the claim: the adaptive controllers are better on average and on most scenarios, but no single controller is best everywhere.

## 7.8 Limitations and threats to validity

### 7.8.1 Internal validity

The comparison is internally valid in the sense that all controllers use the same simulator, demand process, action constraints, reward and evaluation cells. The main internal threats are:

- **Multiple comparisons.** The project tests three adaptive controllers against fixed-time and three adaptive pairs. The queue, waiting and travel comparisons against fixed-time survive a Bonferroni correction, but the throughput comparisons do not (for example, hybrid throughput p=0.0221 × 6 = 0.1326), and neither does the hybrid–RL travel difference (p=0.0386 × 6 = 0.232). The report treats the latter as suggestive rather than definitive.
- **Checkpoint selection.** The RL-only and hybrid checkpoints were selected on validation, not on the held-out seeds. The validation and held-out distributions differ, so the selected checkpoints may not be optimal for the held-out set. This is a standard limitation of held-out evaluation, not a leakage.
- **Reward weights.** The reward is \(-(Q + 0.1W)\). Different weights could change the ranking, especially between queue and waiting. The project did not run a reward-weight sensitivity analysis; this is a limitation.
- **Action abstraction.** The agent selects only through greens; left turns are served through the clearance path. A different action space could change the results, especially for the uneven scenario.
- **Simulation stochasticity.** Each cell is one episode. The paired design controls for demand realisation, but it does not average over multiple episodes per seed. A larger number of seeds would narrow the confidence intervals.

### 7.8.2 External validity

The results are from a single synthetic intersection. They do not automatically generalise to:

- multi-intersection networks with spillback and coordination;
- real driver behaviour, detector noise and incidents;
- pedestrians, cyclists, buses and emergency vehicles;
- different lane geometry, speed limits or turning proportions;
- different demand processes, such as platooned arrivals or time-varying peaking.

The Poisson arrival process is memoryless and independent across approaches. Real traffic is often platooned and correlated across approaches. This could make the forecast more useful (because platoons are predictable) or less useful (because the simple history features are insufficient). The project cannot distinguish these possibilities.

### 7.8.3 Construct validity

Queue length, waiting time, travel time and throughput are standard traffic metrics, but they do not capture everything that matters. Emissions, fuel consumption, noise, fairness, comfort and safety are not measured. The reward function is a proxy for delay, not a direct measure of user welfare. A controller that minimises queue may still produce a poor experience for pedestrians or minor approaches.

The supervised MAE is a proxy for forecast usefulness. A low MAE does not guarantee that the forecast improves control, and a high MAE does not guarantee that it is useless. The hybrid experiment is the construct-validity check: it tests whether the forecast changes the policy in a way that improves traffic outcomes. The answer is no, which is more meaningful than the MAE alone.

### 7.8.4 Statistical conclusion validity

The bootstrap and Wilcoxon tests are appropriate for paired, non-normal data. The sample size is 20 cells per controller, which is enough to detect the large fixed-time effect but not enough to resolve small adaptive differences. The confidence intervals for the adaptive pairs are wide, and the cell counts are close to 50/50. The report therefore avoids claiming a winner among the adaptive controllers. The numerical ranking is descriptive; the statistical conclusion is "tied".

The multiple-comparison issue is handled by reporting the raw p-values and noting that the hybrid–RL travel result does not survive a Bonferroni correction. A more formal approach would use a mixed-effects model or a hierarchical bootstrap across scenarios and seeds, but the simple paired analysis is transparent and adequate for the project's scope.

---

# 8. Conclusion and Future Work

## 8.1 Main outcomes

This project built a reproducible SUMO environment for a single four-way intersection, generated a Poisson-demand dataset, trained and compared a broad set of supervised and reinforcement-learning models, and evaluated four final controllers on reserved held-out seeds. The main outcomes are:

1. **A supervised predictor with useful accuracy.** XGBoost/F4 achieved a held-out MAE of 4.30 vehicles, RMSE of 6.14 and R² of 0.820, beating the persistence baseline (6.19 MAE). The gain comes mainly from count lags and rolling statistics, not from signal or cross-direction features.
2. **Adaptive control beats fixed-time control.** Actuated, RL-only and hybrid controllers all reduce queue, waiting and travel time significantly relative to fixed-time control. RL-only is numerically best, with a 29.4% reduction in queue and a 29.1% reduction in waiting.
3. **RL-only and actuated are statistically tied.** The numerical ranking favours RL-only, but the paired differences are not significant. The honest conclusion is that a well-tuned RL controller and a classical actuated controller are competitive on this intersection.
4. **The hybrid does not improve on RL-only.** The hybrid is statistically tied with actuated, but it is worse than RL-only on queue, waiting and travel time. The queue and waiting differences are not significant; the travel difference is nominally significant but not robust to multiple-comparison correction. The forecast is a weak marginal signal, changing the hybrid action only 1–4% of the time.
5. **The negative result is explained.** The forecast is redundant with current state, its 300 s horizon is longer than the controller's effective planning horizon, its errors are large on the changing scenario, and the larger state space makes optimisation harder. These mechanisms are consistent with the perturbation and scenario results.

## 8.2 Best model and quantitative performance

The best overall controller is **RL-only DQN S0**, with a held-out mean queue of **16.4719 vehicles**, waiting time of **345.6304 s**, travel time of **117.2191 s** and throughput of **1,995.3 veh/h**. Relative to fixed-time control, this is a **29.4% reduction in queue**, a **29.1% reduction in waiting** and an **11.8% reduction in travel time**. The improvement is statistically significant on all three metrics.

The best supervised model is **XGBoost/F4**, with a held-out MAE of **4.2972 vehicles**, RMSE of **6.1386**, R² of **0.8203** and MAPE of **68.46%**. The high MAPE reflects the low-count regime and is not the primary metric.

The best classical controller is **actuated**, with a held-out queue of **17.1227**, waiting of **358.9885 s** and travel time of **119.2726 s**. It is statistically tied with RL-only overall and wins on the low and changing scenarios.

## 8.3 Objective-by-objective fulfilment

The project met its first four objectives: it built the environment, trained the predictor, developed the RL and hybrid controllers, and ran a statistically grounded held-out evaluation. The fifth objective was answered negatively: the supervised component did not improve the RL policy. This is a valid and useful answer. It means that the project's contribution is not "a hybrid that beats everything" but "a controlled test that shows when a hybrid does not help, and why".

The success criteria were met except for the hybrid-value criterion. The supervised accuracy criterion was met (4.30 < 5 and < persistence). The adaptive-improvement criterion was met for all three adaptive controllers. The safety criterion was met. The reproducibility criterion was met: the final seeds were used once, the aggregate summary and paired tables regenerate from the stored per-cell data at 10,000 bootstrap resamples, and the default test suite is hermetic.

## 8.4 Limitations

The main limitations are the single synthetic intersection, the Poisson demand process, the 20-cell evaluation, the fixed reward weights, the through-green action abstraction, the lack of pedestrians and emergency vehicles, and the structural difficulty of the changing scenario. The hybrid result is specific to the S2 design: a frozen XGBoost predictor, a 300 s horizon, four point predictions and a DQN trained from scratch. A different hybrid design could produce a different result. The report does not claim that all prediction-augmented RL is ineffective; it claims that this design did not improve on RL-only under this protocol.

## 8.5 Future work

The most promising extensions are:

1. **Multi-intersection coordination.** Extend the environment to a corridor or grid, with spillback and a shared reward. This is where RL and hybrid approaches may have a larger advantage over local actuated control.
2. **Better hybrid features.** Replace point forecasts with uncertainty-aware forecasts, predicted queues or predicted arrival curves. A forecast that says "the north approach will be busy, but the estimate is uncertain" may be more useful than a single count.
3. **Shorter and adaptive horizons.** Test 60 s, 120 s and 300 s horizons, and let the controller choose the horizon based on the current phase. A 300 s horizon may be too long for a 15 s decision.
4. **Joint training or fine-tuning.** Fine-tune the predictor with the control objective, or train the predictor and policy jointly with a carefully designed information bottleneck. This risks leakage and instability, so it needs a strong evaluation protocol.
5. **Safe RL.** Add explicit safety constraints, shielded actions and formal verification of clearance logic. The current environment enforces min/max green and valid transitions, but a real deployment would need a more comprehensive safety case.
6. **Real-world calibration.** Calibrate the simulator with real detector data, vehicle mix and turning counts. Test the controller on a shadow-mode deployment before any live control.
7. **Emissions and fairness.** Add emissions, fuel and fairness metrics, and test whether the queue/waiting improvements translate into environmental and equity benefits.
8. **Reward sensitivity.** Run a systematic reward-weight sweep to see whether the ranking of RL-only, actuated and hybrid is stable.

## 8.6 Closing remarks

The project's central finding is deliberately modest: adaptive control helps, RL-only is numerically best, and a supervised forecast does not improve the RL policy on this intersection. That result is more useful than an overclaimed hybrid success. It shows that prediction accuracy is not the same as control value, and that a fair ablation is essential when adding a learned component to a control loop. The environment, pipeline, safety test and negative result provide a solid base for the next question: under what conditions, if any, does a forecast earn its complexity?

---

# References

[1] M. Papageorgiou, C. Diakaki, V. Dinopoulou, A. Kotsialos, and Y. Wang, "Review of road traffic control strategies," *Proceedings of the IEEE*, vol. 91, no. 12, pp. 2043–2067, 2003.

[2] E. I. Vlahogianni, M. G. Karlaftis, and J. C. Golias, "Short-term traffic forecasting: Where we are and where we're going," *Transportation Research Part C: Emerging Technologies*, vol. 43, pp. 3–19, 2014.

[3] F. V. Webster, "Traffic signal settings," Road Research Technical Paper No. 39, Road Research Laboratory, London, 1958.

[4] M. Abdoos and A. L. C. Bazzan, "A survey of reinforcement learning for traffic signal control," *IEEE Transactions on Intelligent Transportation Systems*, 2021.

[5] A. Agafonov and A. Myasnikov, "Reinforcement learning for traffic signal control: A review," *IEEE Access*, 2022.

[6] H. Wei, G. Zheng, H. Yao, and Z. Li, "IntelliLight: A reinforcement learning approach for intelligent traffic light control," in *Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, 2018, pp. 2496–2505.

[7] H. Wei et al., "PressLight: Learning max pressure control to coordinate traffic signals in arterial network," in *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, 2019.

[8] J. Ault and G. Sharon, "Reinforcement learning for traffic signal control: A survey and open problems," 2021.

[9] V. Mnih et al., "Human-level control through deep reinforcement learning," *Nature*, vol. 518, no. 7540, pp. 529–533, 2015.

[10] H. van Hasselt, A. Guez, and D. Silver, "Deep reinforcement learning with double Q-learning," in *Proceedings of the AAAI Conference on Artificial Intelligence*, vol. 30, no. 1, 2016.

[11] L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001.

[12] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, 2016, pp. 785–794.

[13] G. Ke et al., "LightGBM: A highly efficient gradient boosting decision tree," in *Advances in Neural Information Processing Systems*, vol. 30, 2017.

[14] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

[15] A. Paszke et al., "PyTorch: An imperative style, high-performance deep learning library," in *Advances in Neural Information Processing Systems*, vol. 32, 2019.

[16] P. A. López et al., "Microscopic traffic simulation using SUMO," in *Proceedings of the 21st International Conference on Intelligent Transportation Systems*, 2018, pp. 2575–2582.

[17] B. Efron, "Bootstrap methods: Another look at the jackknife," *The Annals of Statistics*, vol. 7, no. 1, pp. 1–26, 1979.

[18] F. Wilcoxon, "Individual comparisons by ranking methods," *Biometrics Bulletin*, vol. 1, no. 6, pp. 80–83, 1945.

---

# Appendix A — Reproduction guide

## A.1 Environment

- Python 3.11.9
- SUMO 1.28.0
- Python packages: `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `xgboost`, `torch`, `pyyaml`, `traci`, `pytest`
- Operating system used for the reported runs: Windows

## A.2 Commands

From the repository root:

```bash
# Show the full-project plan without executing or writing anything
python -m experiments.full_pipeline --dry-run

# Run data preparation, selected training, final evaluation and tests
python -m experiments.full_pipeline

# Reuse the selected models and run the remaining stages
python -m experiments.full_pipeline --skip-training

# Verify the config, SUMO binary, network, predictor and checkpoints
python -m experiments.run_final_evaluation --check-only

# Run only the final evaluation (requires the predictor and checkpoints;
# see docs/reproduction.md for data preparation and training)
python -m experiments.run_final_evaluation

# Re-run only the aggregate from stored per-cell results
python -m experiments.run_final_evaluation --stage aggregate

# Hermetic unit tests (no SUMO or generated data required)
python -m pytest -q

# Integration tests (SUMO and generated data required)
python -m pytest -q -m integration

# The signal-safety episode on its own
python -m pytest -q tests/test_signal_safety_episode.py -m integration
```

## A.3 Final configuration

The final evaluation is defined in `configs/final.yaml`:

- scenarios: `low`, `medium`, `high`, `uneven`, `changing`
- seeds: `6000`, `6001`, `6002`, `6003`
- duration: 3,600 s
- reference controller: `fixed`
- supervised predictor: `models/sl/F4/xgboost/predictor.joblib`
- controllers: `fixed`, `actuated`, `rl_only` (DQN S0), `hybrid` (S2)
- hybrid checkpoint: `models/rl/hybrid/hybrid_dqn/medium_seed1042`

## A.4 Outputs

The main final artifacts are:

| Artifact | Path |
|---|---|
| Overall summary | `results/final/final_summary.csv` |
| Per-scenario summary | `results/final/final_by_scenario.csv` |
| Paired comparisons | `results/final/final_paired.csv` |
| Per-cell results | `results/final/final_cells.csv` |
| Formatted tables | `results/final/final_tables.md` |
| Overall figure | `results/final/final_overall.png` |
| Per-scenario figure | `results/final/final_by_scenario.png` |
| Learning curves | `results/final/final_learning_curves.png` |

## A.5 Reproducibility checks

- The final summary and paired tables were regenerated from the stored per-cell files at 10,000 bootstrap resamples; the final summary values were unchanged. Figure rendering is not claimed byte-identical.
- The default test suite passes without SUMO or generated data: 293 passed, 9 deselected.
- The integration suite passes with SUMO and generated data: 9 passed, 293 deselected.
- The safety episode passes with zero teleports.
- The final seeds were not used for model selection.

---

# Appendix B — Additional tables

The main report contains the tables needed to follow the argument. Full candidate and validation tables are in `results/final/final_tables.md`; per-cell held-out results are in `results/final/final_cells.csv`; supervised test metrics and diagnostics are in `results/sl/metrics/`; RL and hybrid validation summaries are in `results/rl/analysis/rl_hybrid_validation/final_summary.csv`. The technical report and the saved outputs are the authoritative record, including the k-NN/MLP validation rows and the full search spaces.

# Appendix C — Group contract and task allocation

## C.1 Working agreement

The group used a short written contract before the main implementation:

- **Interface freeze.** The environment API, action space, reward, state sizes, split boundaries and artifact paths were fixed before parallel implementation. Changes required review by the affected workstream and the integrator.
- **File ownership.** Each workstream owned its models and notes. Shared files (`configs/rl.yaml`, `src/reinforcement/environment.py`, `configs/final.yaml`) were changed only after review. This reduced merge conflicts and prevented silent changes to another workstream's assumptions.
- **Validation-first rule.** A model was selected on validation, not on the test set. The final held-out seeds were reserved and used once.
- **Documentation.** Each workstream recorded its results, and the integrator consolidated the report and checked that the numbers matched the artifacts.
- **Review.** Every workstream reviewed its own tables and at least one other workstream's results. The final report was checked against the per-cell CSV, not against memory.

## C.2 Contribution summary

| Member | Contribution |
|---|---|
| YY | Ridge regression; Q-Learning; queue/time bin design; tabular sweeps; RL diagnostics; review |
| TT | HistGradientBoosting and XGBoost; tuning and search comparison; feature review; cross-checking |
| BY | Decision Tree and Random Forest; prediction/evaluation plumbing; data audit and EDA support; split checks |
| Victor | DQN and Double DQN; fixed-time baseline; state ablation; hybrid integration; final pipeline, tests, documentation and integration |

## C.3 Meeting and review cadence

The group worked in short delivery windows and reviewed the shared artifacts at the end of each window. The integration review checked three things: (1) the config matched the reported controller set; (2) the per-cell artifacts existed for every controller; (3) the aggregate table matched the per-cell CSV. This is why the final report can state that the aggregate is reproducible rather than merely "the numbers look right".

---

# Appendix D — AI-use disclosure

This project used AI assistance under the **Yellow — Limited AI** category. The assistance was used for:

- code scaffolding, debugging and refactoring suggestions;
- documentation editing and consistency checks;
- drafting and structuring parts of this report from the project's measured artifacts;
- generating diagrams and formatting tables.

The authors reviewed the AI-assisted output, checked the reported numbers against the per-cell results and the aggregate CSV, and can explain the design choices, the evaluation protocol and the limitations. The critical analysis, model selection and final conclusions were reviewed by the group. No fabricated results were accepted: every number in the results tables comes from a stored artifact, and unrun experiments are not reported as run.

This disclosure is provided so that the marker can assess the work transparently. If the unit requires a different disclosure format, the group will adapt it.

---

# Appendix E — Data and code availability

The project repository contains the simulation network, scenario definitions, source code, configuration files, tests and documentation. Trained checkpoints and generated results are local Gitignored artefacts under `models/` and `results/`; they are not part of the submitted repository and can be regenerated with `python -m experiments.full_pipeline`. The supervised dataset is generated from the raw SUMO runs by the preprocessing pipeline; the raw data are not personal data.

The main entry points are:

- `experiments/full_pipeline.py` — resumable full-project wrapper across data, training, evaluation and tests;
- `experiments/prepare_data.py` — route generation, SUMO collection, baseline, dataset and EDA;
- `experiments/run_final_evaluation.py` — final evaluation and reporting pipeline;
- `src/simulation/` — SUMO collection and scenario generation;
- `src/preprocessing/` — dataset construction and features;
- `src/supervised/` — supervised training and selection;
- `src/reinforcement/` — environment, agents, training and evaluation;
- `src/evaluation/` — aggregation, paired statistics and figures;
- `tests/` — hermetic unit tests and opt-in integration tests.

The report figures are stored under `docs/figures/`. The final tables are in `results/final/`. The per-cell results are the authoritative source for the aggregate table.

---

*End of report.*
