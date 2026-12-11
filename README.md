# Hybrid Supervised and Reinforcement Learning for Adaptive Traffic Signal Optimisation

A simulation-based machine learning project that investigates whether combining **Supervised Learning (SL)** and **Reinforcement Learning (RL)** can improve traffic signal control at a four-way intersection.

> **Technical report:** [`docs/final_report.md`](docs/final_report.md)
> **Reproduction guide:** [`docs/reproduction.md`](docs/reproduction.md)
> **Primary environment:** Eclipse SUMO  
> **Main implementation language:** Python

**Final result:** all three adaptive controllers beat fixed time. The redesigned
S0P DQN hybrid is numerically best on queue, waiting and travel; the S0 DQN
RL-only controller is 0.8 veh/h higher on throughput. The hybrid's advantage
over RL-only is small and does not survive correction for multiple comparisons,
so the defensible claim is “competitive and numerically ahead”, not “proven
better”.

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

Models compared: Ridge regression, Decision Tree, Random Forest, HistGradientBoosting, XGBoost, k-NN, a small MLP, a persistence baseline, and equal/weighted HGB + XGBoost blends. Validation used expanding-window, time-blocked cross-validation with a 300 s gap. The top two candidates were tuned with grid search and with a seeded randomised search. Grid search won on both (HGB 4.8877 vs 4.8923 MAE; XGBoost 4.8690 vs 4.9258), and randomised search remains available for larger search spaces. K-NN and MLP were additional validation comparisons and did not displace XGBoost.

The selected model is **XGBoost on F4** (`learning_rate=0.05`, `max_depth=4`, `n_estimators=200`):

| Metric | Validation | Held-out test (one evaluation) |
|---|---:|---:|
| MAE | 4.8690 | 4.2972 |
| RMSE | 6.8956 | 6.1386 |
| R² | 0.8049 | 0.8203 |

The weighted blend reached a slightly lower validation MAE (4.8633) but the paired difference was not significant (−0.0058, 95% CI [−0.0239, +0.0137]), so the simpler single model was kept. Only HGB + XGBoost blends were tested; k-NN and MLP were not blended because both were materially weaker on their own.

The F0–F4 ablation explains the result: F0 (current counts only) scored 5.9669 MAE — slightly better than the persistence baseline at 6.1915 — while F1 (lags and rolling means) dropped to 5.0830. Queue/speed (F2, 4.9296) and signal features (F3, 4.9084) added a little; F4 scored 4.9328 untuned. F3 was marginally best untuned, but tuned F4 reaches 4.8690, and F4 is retained as the pre-registered feature set that also supports the imbalance analysis. Feature importance, partial dependence, error analysis and cross-distribution robustness are reported in the supervised-learning sections of [`docs/final_report.md`](docs/final_report.md).

### 4.3 Reinforcement Learning (RL)

The RL component learns to control the traffic lights through repeated interaction with SUMO.

In this project:

- **Agent:** the traffic signal controller.
- **Environment:** the SUMO simulation, wrapped with a `reset`/`step` interface.
- **State:** per-approach counts, queues and mean speeds, plus signal phase (S0); S1 adds time in phase; S0P adds four SL predictions to S0 without time in phase; S1P is S1 plus predictions (the old S2 vector). The final hybrid uses S0P.
- **Action:** one of the two through-green phases (`{0, 4}`). The environment inserts the appropriate yellow and protected-left clearance phases, so the agent cannot violate signal safety.
- **Reward:** `reward = -(1.0 * total_queue + 0.1 * total_waiting_time)` at each 15 s decision; both components are logged separately. A negative return is a cost convention, not an error.

Algorithms compared: tabular Q-Learning (S0/S1), SARSA, DQN (S0/S1), Double DQN (S0/S1), REINFORCE and longest-queue-first. All learned agents were trained **without SL predictions** on the `medium` scenario for 200 episodes × 3,600 s across three seeds; longest-queue-first is a deterministic heuristic. These are validation comparisons, and **DQN S0** was selected as the RL-only controller.

The state-representation ablation compared S0 (counts, queues, speeds, phase) with S1 (S0 plus time in phase). S0 performed better, and **DQN S0 seed 1042** was selected. On the Poisson validation grid it reduced queue by 29.2% and waiting by 27.3% versus fixed time. Q-Learning S1 did not beat fixed time overall (queue −8.0%, waiting +10.9%) and was significantly worse than DQN S0; Double DQN S1 was indistinguishable from DQN S1. Double DQN S0 was slightly better numerically (queue 15.637 vs 15.888) but did not justify replacing the simpler selected DQN S0.

The hybrid state was then redesigned. **S0P** adds the four predictions directly to S0 and omits the raw time-in-phase scalar. On validation, S0P DQN reached 15.479 queue, 326.573 s waiting and 115.423 s travel, better than S0 DQN (15.888 / 341.745 / 116.165), but the paired difference was not statistically significant. S0P Double DQN was worse than S0P DQN on queue and travel, so DQN was retained. The old S1P (S2) design remains documented as validation evidence and as a pre-redesign holdout result.

RL evaluation also reports learning-curve stability and seed variance, phase-switch chatter, wasted green time, minor-approach starvation, recovery time and perturbation sensitivity. See the RL sections of [`docs/final_report.md`](docs/final_report.md).

### 4.4 Hybrid Supervised Learning + Reinforcement Learning

After independently developing and optimising the SL and RL components, the selected XGBoost/F4 predictor was integrated with DQN to form the hybrid controller.

The hybrid workflow is:

1. SUMO provides current traffic observations.
2. The frozen SL model predicts future traffic volume for the four approaches.
3. The four predictions are appended to the S0 state to form S0P; no raw time-in-phase scalar is added.
4. The hybrid RL agent uses current and predicted traffic information to select a signal action.
5. SUMO executes the action and returns updated observations and reward.

**Important:** the hybrid agent was trained from scratch on S0P; the RL-only checkpoint was not reused unchanged. The predictor exposes a runtime contract (F4 feature order, 300 s horizon, 5 s sampling) and the hybrid refuses to start if a saved predictor does not match it. The older S1P (S2) vector is retained as a legacy alias for old checkpoints and validation evidence.

The hybrid controller uses only model-generated predictions; future ground-truth counts are never supplied as input. On the fresh held-out seeds `7000–7003` it beat fixed time (queue −31.1%, waiting −30.3%) and was numerically best on queue, waiting and travel. Its advantage over RL-only is small and not robust after multiple-comparison correction. See the hybrid-state note [`docs/hybrid_state_redesign.md`](docs/hybrid_state_redesign.md) and the final results in [`docs/final_report.md`](docs/final_report.md).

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

The final comparison used the same network, demand files, 3,600 s duration and fresh held-out seeds `7000–7003` for every controller — 20 matched cells per controller:

| Controller | Purpose |
|---|---|
| Fixed-time | Traditional 90 s signal programme. |
| Actuated | Rule-based adaptive control (10 s min green, 45 s max, queue gap-out). |
| S0 DQN RL-only | DQN S0, using current observations only. |
| S0P DQN hybrid | DQN S0P, using current observations plus frozen XGBoost/F4 predictions, without time in phase. |

Held-out results (mean over the 20 matched cells):

| Controller | Queue | Waiting (s) | Travel (s) | Throughput (veh/h) |
|---|---:|---:|---:|---:|
| Fixed-time | 22.101 | 459.197 | 129.633 | 1,975.9 |
| Actuated | 17.402 | 365.688 | 120.212 | 1,995.6 |
| S0 DQN RL-only | 15.731 | 329.565 | 115.786 | **1,998.4** |
| S0P DQN hybrid | **15.218** | **320.238** | **114.626** | 1,997.6 |

All three adaptive controllers beat fixed time strongly. The hybrid is numerically best on queue, waiting and travel; RL-only is 0.8 veh/h higher on throughput. Paired hybrid − RL-only differences are queue −0.513 (95% CI [−0.956, −0.114], p=0.0395), waiting −9.327 s (CI [−18.186, −0.261], p=0.0569), travel −1.160 s (CI [−2.360, −0.199], p=0.0448), and throughput −0.800 (CI [−2.950, +1.300], p=0.5123). Queue, travel and reward are nominally significant but do not survive Bonferroni correction across six adaptive comparisons; the result is a small numerical advantage, not a proven win.

### Evaluation metrics

| Metric | Desired direction | What it measures |
|---|---|---|
| Average waiting time | Lower is better | Time vehicles spend waiting. |
| Average queue length | Lower is better | Number of vehicles waiting in queues. |
| Average travel time | Lower is better | Time taken by vehicles to complete their trips. |
| Throughput | Higher is better | Vehicles that pass through the intersection per hour. |
| Cumulative reward | Higher is better | RL feedback accumulated during an episode; compare only under the same reward definition. |

All controllers used identical demand files, durations, network settings and matched seeds. Means, standard deviations and 95% bootstrap confidence intervals are reported, with paired Wilcoxon tests across matched (scenario, seed) cells. The three adaptive controllers beat fixed time significantly. The hybrid is numerically best overall on queue, waiting and travel, while RL-only has slightly higher throughput; the hybrid–RL-only differences are small and do not survive Bonferroni correction. Per-scenario behaviour varies: actuated is strongest on `low` and `changing`, the hybrid wins `medium` and `high`, and `uneven` is split between RL-only (queue) and hybrid (waiting).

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
| Streamlit | Interactive demo app and navigation. |
| Plotly | Interactive 2.5D intersection and result charts. |
| Git and GitHub | Version control and team collaboration. |

The critical comparison of fixed-time, actuated and RL-based control, and the rationale for choosing SUMO, TraCI, scikit-learn and PyTorch, is in [`docs/final_report.md`](docs/final_report.md) §3.

XGBoost/F4 is the selected SL model. Gymnasium was not used. Streamlit and Plotly power the optional demo app; the core training and evaluation code does not import them.

## 9. Repository Structure

```text
Adaptive Traffic Signal Optimisation System/
├── README.md
├── requirements.txt
├── .gitignore                # artefacts tracked; oversized binaries ignored
├── pytest.ini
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
├── data/                     # generated data (tracked for review)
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
│   ├── prepare_data.py       # routes, SUMO runs, dataset, EDA, baseline, tests
│   ├── run_final_evaluation.py  # held-out comparison, aggregate, metadata, tests
│   └── full_pipeline.py      # resumable wrapper for data, training, final run and tests
│
├── notebooks/
│   └── 01_eda.ipynb
│
├── models/                   # trained checkpoints (tracked; RF excluded)
│   ├── sl/F4/                # selected predictor + candidate predictors
│   └── rl/                   # per-seed DQN/QL checkpoints + hybrid checkpoints
│
├── results/                  # evaluation outputs (tracked for review)
│   ├── fixed_time_baseline/
│   ├── sl/                   # metrics, tuning, ablation, diagnostics, bootstrap
│   ├── rl/                   # per-agent eval logs, analysis, diagnostics
│   └── final/                # held-out comparison tables, figures, metadata
│
├── demo/                     # Streamlit app, 3D signal nav, frozen demo assets
│   ├── app.py
│   ├── runner.py             # live SUMO episodes using the selected agents
│   ├── build_assets.py       # freeze result/forecast/checkpoint snapshots
│   ├── record_replays.py     # gzipped no-SUMO replay recordings
│   └── assets/               # committed curated demo inputs
│
├── tests/                    # 329 tests (320 hermetic + 9 integration)
└── docs/
    ├── final_report.md       # technical report / long-form analysis
    ├── hybrid_state_redesign.md  # S0P state comparison and DDQN decision
    ├── reproduction.md       # setup, data preparation, training and evaluation
    └── figures/              # architecture, workflow and result figures
```

Generated data, checkpoints and evaluation outputs are committed for inspection;
the 141 MB Random Forest predictor is the only excluded binary.

## 10. Getting Started

> **Want to run it?** Start with [`docs/reproduction.md`](docs/reproduction.md)
> for setup, data preparation, model training and the final evaluation.
>
> The longer technical reference is
> [`docs/final_report.md`](docs/final_report.md).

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

> **Downloading the ZIP on Windows?** The saved results tree is deeply nested.
> If Explorer reports `0x80010135: Path too long`, extract to a short root such
> as `C:\atso` rather than inside another deep folder, or use 7-Zip. The limit
> applies to the whole path, not to an individual filename. Windows' built-in
> `tar` also avoids the issue:
>
> ```powershell
> mkdir C:\atso
> tar -xf Hybrid-ML-Traffic-Signal-Optimization-main.zip -C C:\atso
> ```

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

After setup, the wrapper runs the entire project in order:

```powershell
# Show every stage and command without executing or writing anything
python -m experiments.full_pipeline --dry-run

# Run data preparation, selected training, final evaluation and tests
python -m experiments.full_pipeline
```

Existing valid raw runs, model checkpoints and final results are reused unless
`--overwrite` is passed; the data stage still refreshes the baseline, dataset
and EDA from those runs. Use
`python -m experiments.full_pipeline --skip-training` when the selected models
already exist. The individual entry points remain available, and
[`docs/reproduction.md`](docs/reproduction.md) documents every stage and its
cost.

SUMO is a separate application; installing the Python packages does not install SUMO itself. Follow the official SUMO installation instructions and the project's setup notes.

## 11. Interactive Demo App

The [`demo/`](demo/) folder contains a Streamlit app for exploring the project:

```powershell
streamlit run demo/app.py
```

It has six views, all reached from the 3D signal: four demo destinations plus
the Method and Data reference signs on the pole.

- **Live run** — fixed, actuated, RL-only or hybrid on a fresh demo seed, with a
  2.5D intersection drawn from SUMO lane geometry and live queue/waiting metrics.
- **Forecast** — a frozen XGBoost/F4 300 s-ahead prediction and the exact feature
  row the hybrid controller receives. In-page tabs separate the Diagnostic, the
  Feature row and the validation-only Model selection table.
- **Results** — the official held-out table, paired bootstrap intervals, the
  redesigned hybrid result, best-value highlighting and the archived
  pre-redesign note. In-page tabs separate Held-out results, Paired comparisons,
  Validation & selection (shortlist plus the full RL grid) and Downloads.
- **Method** — the S0/S1/S0P/S1P state definitions and the F0–F4 feature sets,
  reached from the Method sign on the pole.
- **Data** — the canonical 20-run dataset, its chronological split, the
  held-out evaluation scope and the saved artifacts behind the results.
- **Overview** — the project question and navigation.

The 3D traffic signal is the navigation: green → Live run, amber → Forecast,
red → Results, and the pole signs → Home, Method and Data. It sits centred
under the page title at one fixed size on every view; keyboard shortcuts `0`
home, `1` live, `2` forecast, `3` results, `4` method and `5` data mirror the
signs. If the custom component is unavailable, small text links
appear in its place. Home, Method and Data are the three signs mounted on the
pole; they are reference destinations, not extra lenses.

Live and replay episodes use seeds **9001–9004** only; the final held-out seeds
**7000–7003** and the archived pre-redesign seeds **6000–6003** are rejected in
code. Demo runs are illustrative and are never pooled with the official results. The committed [`demo/assets/`](demo/assets/)
contains the small frozen result tables, forecast predictions, selected
checkpoints and gzipped replays, so the Results/Forecast/replay paths work on a
clean clone without retraining. See [`demo/README.md`](demo/README.md) for the
asset build, replay recording and cloud notes.

## 12. Team Collaboration

The project was delivered by four members working in parallel workstreams on a shared interface:

| Member | Workstream | Main contributions |
|---|---|---|
| [@EvanChong05](https://github.com/EvanChong05) | A | Ridge regression, tabular Q-Learning, Q-Learning sweep, SL/RL robustness and diagnostics |
| [@Anvelyn](https://github.com/Anvelyn) | B | Decision Tree and Random Forest, prediction and evaluation plumbing |
| [@terrencetjh](https://github.com/terrencetjh) | C | HistGradientBoosting and XGBoost, SL tuning, contract review |
| [@Victor0530](https://github.com/Victor0530) | D | DQN and Double DQN, fixed-time baseline, state ablation, hybrid integration, final pipeline and documentation |

All members used the same repository, SUMO network and shared interfaces.

## 13. Project Phases

The work proceeded through environment setup, traffic-data generation, supervised-learning development, RL development, hybrid integration, final evaluation and reporting. The final state is the one described in this README. The technical report documents the methodology and the saved outputs, and [`docs/reproduction.md`](docs/reproduction.md) gives the commands needed to rebuild them.

## 14. Experimental Guarantees

The final evaluation pipeline enforces the following:

- **Chronological splits.** SL data are split by simulation time with a 300 s embargo; no future observations leak into training.
- **Untouched test data.** The SL test split was evaluated once for the selected model. The final controllers used fresh seeds `7000–7003`; the earlier `6000–6003` S1P result is archived as pre-redesign evidence and is not mixed with the new table.
- **Target alignment.** `tests/test_preprocessing.py` asserts that a t=300 s row targets t=600 s.
- **RL-only isolation.** RL-only agents were trained and evaluated without SL predictions.
- **Hybrid state.** The final hybrid was trained from scratch on S0P: current traffic plus four frozen SL predictions, without the raw time-in-phase scalar. Future ground truth is never supplied.
- **Signal safety.** The environment exposes only through-green actions and inserts yellow and protected-left clearance phases; minimum/maximum green and maximum red are enforced.
- **Matched comparison.** All controllers used the same network, demand files, duration and seeds.
- **Recorded runs.** Configurations, seeds, git HEAD and model checkpoints are saved with each run (`results/**/metadata`, `final_evaluation_metadata.json`).
- **Honest reporting.** All tables and figures come from saved outputs. The redesigned S0P hybrid is numerically ahead of RL-only but does not survive multiple-comparison correction; the earlier S1P hybrid was worse and is retained as pre-redesign evidence.
- **Missing-data audit.** Poisson demand produced 465 empty-approach samples (0.81% of raw rows; 231 of 38,400 modelling rows). They are kept, flagged with `no_vehicles`, and median-imputed inside each train-fitted pipeline; duplicate keys and sensor-dropout rows are zero, and only warm-up/target-undefined rows were dropped.
- **Statistics.** Bootstrap 95% confidence intervals and paired Wilcoxon tests are reported, not only point estimates.
- **Ablations.** The SL F0–F4 ablation and the RL S0/S1/S0P/S1P state comparison were run. The final hybrid uses S0P.
- **Distribution shift and recovery.** Cross-distribution SL evaluation and post-demand-change recovery time are reported.
- **Reproducible artefacts.** `python -m experiments.full_pipeline` runs data preparation, selected model training, the final evaluation and the test suites in a resumable order; `--dry-run` prints the plan and `--skip-training` reuses existing models. `python -m experiments.run_final_evaluation --stage aggregate` regenerates the final aggregate tables from saved per-cell results at 10,000 bootstrap resamples. Figures are redrawn, but byte-identical figure output is not claimed. The generated `data/`, `models/` and `results/` trees are tracked so the evidence can be inspected without rerunning SUMO; the 141 MB Random Forest predictor is the only excluded binary.

## 15. Useful Resources

- [Eclipse SUMO](https://eclipse.dev/sumo/)
- [SUMO TraCI Documentation](https://eclipse.dev/sumo/docs/TraCI/)
- [SUMO Traffic Light Tutorial](https://eclipse.dev/sumo/docs/Tutorials/TraCI4Traffic_Lights.html)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [PyTorch Documentation](https://pytorch.org/)
