# Hybrid Supervised and Reinforcement Learning for Adaptive Traffic Signal Optimisation

A simulation-based machine learning project that investigates whether combining **Supervised Learning (SL)** and **Reinforcement Learning (RL)** can improve traffic signal control at a four-way intersection.

> **Project status:** Complete (M1–M6)
> **Assignment report:** [`docs/assignment_report.md`](docs/assignment_report.md)
> **Technical report:** [`docs/final_report.md`](docs/final_report.md)
> **Primary environment:** Eclipse SUMO  
> **Main implementation language:** Python

**Final result:** all three adaptive controllers beat fixed time, but they are
statistically tied overall. The RL-only S0 controller was numerically best
(queue −29.4%, waiting −29.1%), the actuated controller was close behind
(−26.6%, −26.4%), and the hybrid S2 controller (−25.4%, −26.1%) did not improve
on RL-only.

---

## 1. Project Overview

Traffic congestion is a common problem at road intersections. Traditional traffic lights often use fixed signal timings, which do not respond well when traffic volume changes between directions.

This project proposes an adaptive traffic signal control system that combines two machine learning approaches:

- **Supervised Learning (SL)** predicts short-term future traffic volume using traffic observations.
- **Reinforcement Learning (RL)** learns how to control traffic lights by interacting with a simulated road environment and receiving feedback.
- **Hybrid SL + RL** provides the RL agent with both current traffic conditions and SL predictions, allowing it to consider expected traffic when choosing signal actions.

The project used **Eclipse SUMO** to simulate a four-way intersection, generate traffic observations, and provide an interactive environment for training and testing traffic signal controllers.

## 2. Problem Statement

Fixed-time traffic signals operate according to predetermined schedules. When traffic demand changes, a fixed schedule may allocate too much green time to an approach with few vehicles while making busy approaches wait longer.

An RL controller can learn to adapt signal decisions based on current traffic conditions. However, a controller that only observes the current state may not anticipate traffic that is about to arrive.

This project investigates whether adding short-term traffic predictions from an SL model can help an RL controller make better traffic signal decisions.

## 3. Proposed Solution

The project developed and compared three traffic signal control approaches:

| Approach | Description |
|---|---|
| Fixed-time control | Uses predetermined traffic signal timings as a baseline. |
| RL-only control | Uses current traffic observations to make adaptive signal decisions. |
| Hybrid SL + RL control | Uses current traffic observations and SL-predicted future traffic as input to an RL controller. |

The main research question is:

**Does incorporating supervised traffic-volume predictions into a reinforcement learning traffic signal controller improve traffic performance compared with RL-only and fixed-time control?**

The hybrid approach was tested as a hypothesis; it was not assumed in advance that it would outperform the other approaches.

## 4. How the System Works

### 4.1 Overall workflow

```text
                  SUMO Traffic Simulation
                           |
                  Traffic Observations
                           |
             +-------------+-------------+
             |                           |
       Supervised Learning          RL Development
             |                           |
       Train and evaluate          Train and evaluate
       traffic predictors          RL controllers
             |                           |
       Select best SL              Select best RL
       model after tuning           algorithm after tuning
             |                           |
             +-------------+-------------+
                           |
                    Hybrid Integration
                           |
              Current traffic observations
                 + SL-predicted traffic
                           |
                Hybrid RL controller
                           |
                Traffic signal action
                           |
                  SUMO executes action
                           |
               Updated traffic conditions
                           |
                 Final system evaluation
```

### 4.2 Supervised Learning (SL)

The SL component predicts traffic volume **300 s ahead** (5 s sampling, 60 steps) from traffic observations collected in SUMO.

The final feature set (F4, 41 columns) contains:

- Current vehicle count, queue length, mean speed, waiting time and occupancy per approach.
- Count lags at 5, 15, 30, 60, 180 and 300 s.
- Rolling means and standard deviations of the count over 60, 180 and 300 s.
- Signal phase (one-hot) and time in phase.
- Derived directional-imbalance features (`count_total`, `count_range`, `count_share`, `queue_total`, `queue_range`).

The target is the vehicle count 300 s after each observation, built within each run so a target never crosses a run boundary. The dataset has 38,400 modelling rows (24,000 train / 9,600 validation / 4,800 test) built from 57,600 raw observations generated with independent per-seed Poisson arrivals, with chronological splits and a 300 s embargo. Of the 38,400 rows, 231 (0.6%) are empty-approach samples: their undefined mean speed is flagged `no_vehicles` and median-imputed from the training split only, rather than dropping the row.

Models compared: Ridge regression, Decision Tree, Random Forest, HistGradientBoosting, XGBoost, a persistence baseline, and a weighted HGB + XGBoost blend. Validation used expanding-window, time-blocked cross-validation with a 300 s gap. The top two candidates were tuned with grid search and, as the assignment's "smarter search" experiment, seeded randomised search. Grid search won on both (HGB 4.8877 vs 4.8923 MAE; XGBoost 4.8690 vs 4.9258), and randomised search remains available for larger search spaces.

The selected model is **XGBoost on F4** (`learning_rate=0.05`, `max_depth=4`, `n_estimators=200`):

| Metric | Validation | Held-out test (one evaluation) |
|---|---:|---:|
| MAE | 4.8690 | 4.2972 |
| RMSE | 6.8956 | 6.1386 |
| R² | 0.8049 | 0.8203 |

The weighted blend reached a slightly lower validation MAE (4.8633) but the paired difference was not significant (−0.0058, 95% CI [−0.0239, +0.0137]), so the simpler single model was kept.

The F0–F4 ablation explains the result: F0 (current counts only) scored 5.9669 MAE — slightly better than the persistence baseline at 6.1915 — while F1 (lags and rolling means) dropped to 5.0830. Queue/speed (F2, 4.9296) and signal features (F3, 4.9084) added a little; F4 scored 4.9328 untuned. F3 was marginally best untuned, but tuned F4 reaches 4.8690, and F4 is retained as the pre-registered feature set that also supports the imbalance analysis. Feature importance, partial dependence, error analysis and cross-distribution robustness are reported in [`docs/m3_sl_final.md`](docs/m3_sl_final.md).

### 4.3 Reinforcement Learning (RL)

The RL component learns to control the traffic lights through repeated interaction with SUMO.

In this project:

- **Agent:** the traffic signal controller.
- **Environment:** the SUMO simulation, wrapped with a `reset`/`step` interface.
- **State:** per-approach counts, queues and mean speeds, plus signal phase; S1 adds time in phase, and the hybrid S2 state adds four SL predictions.
- **Action:** one of the two through-green phases (`{0, 4}`). The environment inserts the appropriate yellow and protected-left clearance phases, so the agent cannot violate signal safety.
- **Reward:** `reward = -(1.0 * total_queue + 0.1 * total_waiting_time)` at each 15 s decision; both components are logged separately. A negative return is a cost convention, not an error.

Algorithms compared: tabular Q-Learning and DQN, with Double DQN as a second DQN variant. All were trained **without SL predictions** on the `medium` scenario for 200 episodes × 3,600 s across three seeds.

The state-representation ablation compared S0 (counts, queues, speeds, phase) with S1 (S0 plus time in phase). S0 performed better, and **DQN S0 seed 1042** was selected. On the Poisson validation grid it reduced queue by 29.2% and waiting by 27.3% versus fixed time. Q-Learning did not beat fixed time overall (queue −8.0%, waiting +10.9%) and was significantly worse than DQN S0 on every metric; Double DQN was indistinguishable from DQN S1, so the simpler DQN was kept.

RL evaluation also reports learning-curve stability and seed variance, phase-switch chatter, wasted green time, minor-approach starvation, recovery time and perturbation sensitivity. See [`docs/m4_rl_final.md`](docs/m4_rl_final.md).

### 4.4 Hybrid Supervised Learning + Reinforcement Learning

After independently developing and optimising the SL and RL components, the selected XGBoost/F4 predictor was integrated with DQN to form the hybrid controller.

The hybrid workflow is:

1. SUMO provides current traffic observations.
2. The frozen SL model predicts future traffic volume for the four approaches.
3. The four predictions are appended to the S1 state to form S2.
4. The hybrid RL agent uses current and predicted traffic information to select a signal action.
5. SUMO executes the action and returns updated observations and reward.

**Important:** the hybrid agent was trained from scratch on the expanded S2 state; the RL-only checkpoint was not reused unchanged. The predictor exposes a runtime contract (F4 feature order, 300 s horizon, 5 s sampling) and the hybrid refuses to start if a saved predictor does not match it.

The hybrid controller uses only model-generated predictions; future ground-truth counts are never supplied as input. On the held-out test it beat fixed time (queue −25.4%, waiting −26.1%) but did not improve on RL-only S0, and was statistically tied with actuated. See [`docs/m5_hybrid_final.md`](docs/m5_hybrid_final.md).

## 5. Role of SUMO

SUMO is not only used to generate the dataset. It has two major roles:

1. **Traffic data generation:** SUMO simulates traffic and provides observations used to build the SL dataset.
2. **RL environment:** SUMO provides the interactive environment in which RL agents learn and test traffic signal control.

SUMO is also used during hybrid integration and final evaluation.

Python communicates with SUMO through **TraCI (Traffic Control Interface)**. TraCI allows Python programs to retrieve traffic information and control traffic lights while the simulation is running.

The simulation scope is one four-way intersection with four incoming approaches:

- North
- South
- East
- West

## 6. Project Scope

### Included

- One simulated four-way intersection.
- Four incoming traffic approaches.
- SUMO-generated traffic observations.
- Short-term traffic-volume prediction.
- Multiple SL model experiments.
- Multiple RL algorithm experiments where feasible.
- Hyperparameter optimisation for selected models.
- Hybrid SL + RL integration.
- Comparison against fixed-time and RL-only control.
- Testing under different traffic demand conditions.

### Not included

To keep the project achievable, the implementation did not focus on:

- Multiple interconnected intersections.
- Multi-agent RL.
- Pedestrian signal control.
- Emergency vehicle priority.
- Real-world deployment on physical traffic lights.

These may be considered as future improvements if time and resources permit.

## 7. Traffic Scenarios and Evaluation

The system was tested on the five configured traffic conditions:

- Low demand (300 veh/h per approach).
- Medium demand (600 veh/h per approach).
- High demand (700 veh/h per approach; 800 gridlocked under the earlier deterministic demand, and 700 now serves 93–98% of demand — an intentional near-capacity stress case).
- Uneven demand (north 800, south/east 250, west 600 veh/h).
- Changing demand (400 → 800 at 1,800 s → 400 at 2,700 s).

The final comparison used the same network, demand files, 3,600 s duration and reserved test seeds `6000–6003` for every controller — 20 matched cells per controller:

| Controller | Purpose |
|---|---|
| Fixed-time | Traditional 90 s signal programme. |
| Actuated | Rule-based adaptive control (10 s min green, 45 s max, queue gap-out). |
| Optimised RL-only | DQN S0, using current observations only. |
| Hybrid SL + RL | DQN S2, using observations plus frozen XGBoost/F4 predictions. |

Held-out results (mean over the 20 matched cells):

| Controller | Queue | Waiting (s) | Travel (s) | Throughput (veh/h) |
|---|---:|---:|---:|---:|
| Fixed-time | 23.325 | 487.512 | 132.892 | 1,975.2 |
| Actuated | 17.123 | 358.989 | 119.273 | 1,996.0 |
| Hybrid SL + RL | 17.388 | 360.124 | 120.546 | 1,994.0 |
| RL-only | 16.472 | 345.630 | 117.219 | 1,995.3 |

### Evaluation metrics

| Metric | Desired direction | What it measures |
|---|---|---|
| Average waiting time | Lower is better | Time vehicles spend waiting. |
| Average queue length | Lower is better | Number of vehicles waiting in queues. |
| Average travel time | Lower is better | Time taken by vehicles to complete their trips. |
| Throughput | Higher is better | Vehicles that pass through the intersection per hour. |
| Cumulative reward | Higher is better | RL feedback accumulated during an episode; compare only under the same reward definition. |

All controllers used identical demand files, durations, network settings and matched seeds. Means, standard deviations and 95% bootstrap confidence intervals are reported, with paired Wilcoxon tests across matched (scenario, seed) cells. The three adaptive controllers beat fixed time significantly but are statistically tied with each other overall: RL-only is better on `medium` and `uneven`, actuated on `low` and `changing`, and hybrid is level with actuated.

The evaluation also reports recovery time after the demand change, SL performance under demand-distribution shift, and RL diagnostics (switch chatter, wasted green, minor-approach starvation). Final test scenarios and reserved seeds were kept separate from model selection and tuning. Full results are in [`docs/final_report.md`](docs/final_report.md).

## 8. Technologies and Tools

| Technology | Purpose |
|---|---|
| Python | Main programming language. |
| Eclipse SUMO | Traffic simulation environment. |
| TraCI | Python interface for interacting with SUMO. |
| Pandas | Dataset handling and preprocessing. |
| NumPy | Numerical operations. |
| Scikit-learn | SL models and evaluation. |
| XGBoost | Selected supervised model (XGBoost/F4) for 300 s-ahead demand prediction. |
| PyTorch | DQN and Double DQN implementations. |
| Matplotlib | Charts and result visualisation. |
| Git and GitHub | Version control and team collaboration. |

The critical comparison of fixed-time, actuated and RL-based control, and the rationale for choosing SUMO, TraCI, scikit-learn and PyTorch, is in [`docs/final_report.md`](docs/final_report.md) §3 and `PLAN.md` §4.1.

XGBoost/F4 is the selected SL model. Gymnasium and Streamlit were not used. The final stack is the one listed above.

## 9. Repository Structure

```text
Adaptive Traffic Signal Optimisation System/
├── README.md
├── PLAN.md
├── FILES.md                  # milestone-ordered file map
├── RUNBOOK.md                # exact commands and expected outputs
├── requirements.txt
├── .gitignore                # data/, models/ and results/ are Gitignored
│
├── configs/
│   ├── traffic_scenarios.yaml
│   ├── sl.yaml
│   ├── rl.yaml
│   ├── rl_agents.yaml
│   ├── q_learning_sweep.yaml
│   └── final.yaml            # reserved test seeds and final controllers
│
├── sumo/
│   ├── network/              # nod/edg/con/net/sumocfg + build_network.py
│   └── routes/               # medium.rou.xml + generated/<scenario>.rou.xml
│
├── data/                     # generated, Gitignored
│   ├── raw/                  # 20 observation CSVs + run_manifest.csv
│   └── processed/            # sl_dataset.csv, splits, feature_columns.json, audit
│
├── src/
│   ├── simulation/           # check_connection, scenario_generator, data_collector
│   ├── preprocessing/        # features.py (F0–F4, splits), build_dataset.py
│   ├── supervised/           # registry, train, pipeline, predictor, evaluate, blend
│   ├── reinforcement/        # environment, q_learning, dqn, hybrid, controllers, agents
│   ├── evaluation/           # metrics.py, aggregate_results.py
│   ├── analysis/             # EDA, SL diagnostics/bootstrap, RL analysis, ablations
│   └── utils/                # config loading and reproducibility helpers
│
├── experiments/
│   ├── reproduce.py          # M1–M3: check, routes, 20 runs, dataset, EDA, tests
│   └── run_all.py            # M4–M6: sl-test, final-fixed/rl/actuated/hybrid, aggregate, tests
│
├── notebooks/
│   └── 01_eda.ipynb
│
├── models/                   # generated, Gitignored
│   ├── sl/F4/                # selected predictor + candidate predictors
│   └── rl/                   # per-seed DQN/QL checkpoints + hybrid checkpoints
│
├── results/                  # generated, Gitignored
│   ├── fixed_time_baseline/
│   ├── sl/                   # metrics, tuning, ablation, diagnostics, bootstrap
│   ├── rl/                   # per-agent eval logs, analysis, diagnostics
│   └── final/                # held-out comparison tables, figures, metadata
│
├── tests/                    # 232 tests (223 hermetic + 9 integration)
└── docs/                     # contract, milestone reports, assignment report, notes
    ├── assignment_report.md  # BMDS2114 template-ready report source
    ├── final_report.md       # technical report / long-form analysis
    ├── figures/              # architecture and workflow diagrams
    └── ...
```

[`FILES.md`](FILES.md) is the authoritative file map; generated folders are not committed.

## 10. Getting Started

> **Want to run it?** Start with the one-command quickstart:
> [docs/reproduce.md](docs/reproduce.md).
>
> For exact Windows setup, commands, expected outputs and troubleshooting, see
> [RUNBOOK.md](RUNBOOK.md). For a milestone-ordered map of every file and folder,
> see [FILES.md](FILES.md). The template-ready submission is
> [docs/assignment_report.md](docs/assignment_report.md); the longer technical
> reference is [docs/final_report.md](docs/final_report.md). Results and methodology are in
> [docs/m3_sl_final.md](docs/m3_sl_final.md),
> [docs/m4_rl_final.md](docs/m4_rl_final.md) and
> [docs/m5_hybrid_final.md](docs/m5_hybrid_final.md). Dataset construction is in
> [docs/supervised_learning_dataset.md](docs/supervised_learning_dataset.md) and
> [docs/sl_eda.md](docs/sl_eda.md); the frozen interfaces are in
> [docs/contract_v1.md](docs/contract_v1.md); the fixed-time baseline is in
> [docs/fixed_time_baseline.md](docs/fixed_time_baseline.md).

### Prerequisites

Install the following software:

1. Python 3.11 (the version used for the final results).
2. Eclipse SUMO 1.28.0.
3. Git.
4. A Python IDE or editor, such as Visual Studio Code.

### Setup

1. Clone the project repository.
2. Create and activate a Python virtual environment.
3. Install the project's Python dependencies.
4. Confirm that SUMO is installed and accessible.
5. Confirm that Python can import and communicate with TraCI.
6. Verify the simulation with `python -m src.simulation.check_connection`.

Example commands:

```bash
git clone https://github.com/Victor0530/Hybrid-ML-Traffic-Signal-Optimization.git
cd Hybrid-ML-Traffic-Signal-Optimization

python -m venv .venv
```

Activate the virtual environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

SUMO is a separate application; installing the Python packages does not install SUMO itself. Follow the official SUMO installation instructions and the project's setup notes.

## 11. Team Collaboration

The project was delivered by four members working in parallel lanes on a frozen interface (`docs/contract_v1.md`):

| Member | Lane | Main contributions |
|---|---|---|
| YY | A | Ridge regression, tabular Q-Learning, Q-Learning sweep, SL/RL robustness and diagnostics |
| BY | B | Decision Tree and Random Forest, prediction and evaluation plumbing |
| TT | C | HistGradientBoosting and XGBoost, SL tuning, contract review |
| Victor | D | DQN and Double DQN, fixed-time baseline, state ablation, hybrid integration, final pipeline and documentation |

Each lane recorded decisions and hand-back notes in `docs/lane_*_notes.md`; the cross-lane review is `docs/issues_found.md`. Section 1.8 of the assignment report maps these roles to the assignment's task-allocation requirement. All members used the same repository, SUMO network and shared interfaces.

## 12. Development Roadmap

The project was developed in the following stages:

1. ✅ **Environment setup (complete):** Python, SUMO and TraCI verified; four-way intersection built.
2. ✅ **Traffic data generation (complete):** Scenarios configured, observations collected and dataset prepared.
3. ✅ **SL development (complete):** Candidate models compared; XGBoost/F4 selected and evaluated once on the test split.
4. ✅ **RL development (complete):** DQN, Double DQN and tabular Q-Learning trained; S0/S1 ablated; DQN S0 seed 1042 selected.
5. ✅ **Hybrid integration (complete):** Frozen SL predictions added to S2; hybrid trained and evaluated.
6. ✅ **Final evaluation (complete):** Fixed-time, RL-only and hybrid compared on reserved seeds.
7. ✅ **Reporting (complete):** Final report, reproduction guide and release tag prepared.

For the detailed methodology, experiment plan, implementation guidance and milestones, refer to **[PLAN.md](PLAN.md)**.

## 13. Experimental Guarantees

The final pipeline enforces the following:

- **Chronological splits.** SL data are split by simulation time with a 300 s embargo; no future observations leak into training.
- **Untouched test data.** The SL test split was evaluated once for the selected model; the final controllers used reserved seeds `6000–6003` once after model freeze.
- **Target alignment.** `tests/test_preprocessing.py` asserts that a t=300 s row targets t=600 s.
- **RL-only isolation.** RL-only agents were trained and evaluated without SL predictions.
- **Hybrid state.** The hybrid agent was trained from scratch with frozen SL predictions in its state; future ground truth is never supplied.
- **Signal safety.** The environment exposes only through-green actions and inserts yellow and protected-left clearance phases; minimum/maximum green and maximum red are enforced.
- **Matched comparison.** All controllers used the same network, demand files, duration and seeds.
- **Recorded runs.** Configurations, seeds, git HEAD and model checkpoints are saved with each run (`results/**/metadata`, `run_all_metadata.json`).
- **Honest reporting.** All tables and figures come from saved outputs; the hybrid did not outperform RL-only and this is reported.
- **Missing-data audit.** Poisson demand produced 465 empty-approach samples (0.81% of raw rows; 231 of 38,400 modelling rows). They are kept, flagged with `no_vehicles`, and median-imputed inside each train-fitted pipeline; duplicate keys and sensor-dropout rows are zero, and only warm-up/target-undefined rows were dropped (`PLAN.md` §6.5).
- **Statistics.** Bootstrap 95% confidence intervals and paired Wilcoxon tests are reported, not only point estimates.
- **Ablations.** Both the SL F0–F4 ablation and the RL S0/S1/S2 state ablation were run.
- **Distribution shift and recovery.** Cross-distribution SL evaluation and post-demand-change recovery time are reported.
- **Reproducible artefacts.** `python -m experiments.run_all --stage aggregate` regenerates the final aggregate tables from saved per-cell results at 10,000 bootstrap resamples. Figures are redrawn, but byte-identical figure output is not claimed.

## 14. Useful Resources

- [Eclipse SUMO](https://eclipse.dev/sumo/)
- [SUMO TraCI Documentation](https://eclipse.dev/sumo/docs/TraCI/)
- [SUMO Traffic Light Tutorial](https://eclipse.dev/sumo/docs/Tutorials/TraCI4Traffic_Lights.html)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [PyTorch Documentation](https://pytorch.org/)

## 15. Report Outline and Submission Checklist

The submission source is [`docs/assignment_report.md`](docs/assignment_report.md), written to the BMDS2114 template: cover page, project plan and task allocations, abstract, eight numbered sections, references and appendices. The longer technical reference is [`docs/final_report.md`](docs/final_report.md). The development outline remains in `PLAN.md` §17.1.

**Submission checklist:**

- [x] Team has 4 members and a unique title/solution with no duplication.
- [x] Report includes task allocations and each member's individual contribution.
- [x] Markdown report source written in clear English and structured against the template.
- [ ] Google Docs transfer, Word formatting (Times New Roman 11 pt, single spacing, automatic Table of Contents) and PDF export completed.
- [ ] One copy of the assessment rubric is submitted separately from the report.
- [x] The completed project is ready for the presentation/demo and Q&A in the practical class from week 7.

---

**Note:** This README introduces the project and helps team members understand its purpose and workflow. The official assignment brief and marking rubric remain the authority for submission requirements. Refer to `PLAN.md` for the detailed development plan.
