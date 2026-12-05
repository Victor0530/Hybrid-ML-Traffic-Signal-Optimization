"""Lane A: RL interpretability, recovery time and paired statistics.

Three analyses the shared harness and ``rl_diagnostics`` do not cover:

* **Section 7.7 RL interpretability.** Greedy decision traces of a learned
  agent are summarised as the probability of switching axis conditioned on
  the queue imbalance (served axis minus waiting axis) and on time in phase.
  A perturbation test then replaces one state input at a time (N+S queue,
  E+W queue, phase, time in phase) with the value from a random other
  decision and counts how often the greedy action changes. A high change
  rate means the policy relies on that input.
* **Section 7.11 / 10.2 recovery time** in the ``changing`` scenario
  (400 -> 800 veh/h at 1,800 s, back to 400 at 2,700 s). The baseline is
  the controller's own mean total queue over 1,200-1,800 s. Recovery time is
  the time after 2,700 s until the 60 s rolling mean queue first returns to
  ``baseline * (1 + tolerance)`` (+1 vehicle, so a near-empty baseline is not
  impossible to reach). Runs that never recover are censored at the end of
  the episode and flagged.
* **Section 10.6 paired statistics.** Two evaluation CSVs from
  ``src.reinforcement.evaluate`` (same scenarios and seeds) are matched per
  (scenario, seed) cell. For each metric we report the mean paired
  difference, a 95% bootstrap CI over cells and a Wilcoxon signed-rank
  p-value, overall and per scenario. With 4 seeds per scenario the smallest
  attainable two-sided Wilcoxon p-value is 0.125, so per-scenario tests are
  descriptive; the 20-cell overall test is the main one.

All runs use the validation grid (rl.yaml evaluation seeds 42-45); nothing
here is a final test-scenario result.

Usage:
    python -m src.analysis.rl_analysis trace --agent fixed
    python -m src.analysis.rl_analysis trace --agent q_learning --checkpoint <dir>
    python -m src.analysis.rl_analysis paired --a <agent eval.csv> --b <fixed eval.csv>
"""

from __future__ import annotations

import argparse
import dataclasses
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.analysis.rl_diagnostics import axis_of
from src.reinforcement.agents import make_agent
from src.reinforcement.environment import Observation, TrafficEnvironment
from src.reinforcement.evaluate import _merged_params
from src.simulation.scenario_generator import DIRECTIONS
from src.utils import load_yaml, set_global_seed

PAIRED_METRICS = ("mean_queue_total", "mean_waiting_total", "mean_travel_time_s", "throughput_veh_per_h", "total_reward")
HIGHER_IS_BETTER = frozenset({"throughput_veh_per_h", "total_reward"})
PERTURBED_INPUTS = ("queue_ns", "queue_ew", "phase", "time_in_phase")


# ---------------------------------------------------------------------------
# Traces
# ---------------------------------------------------------------------------
def observation_row(observation: Observation) -> dict[str, Any]:
    row: dict[str, Any] = {
        "time": float(observation.simulation_time),
        "phase": int(observation.phase),
        "time_in_phase": float(observation.time_in_phase),
    }
    for index, direction in enumerate(DIRECTIONS):
        row[f"queue_{direction}"] = float(observation.queues[index])
        row[f"waiting_{direction}"] = float(observation.waiting[index])
        row[f"count_{direction}"] = float(observation.counts[index])
        row[f"speed_{direction}"] = float(observation.speeds[index])
        if observation.predictions is not None:
            row[f"prediction_{direction}"] = float(observation.predictions[index])
    return row


def row_observation(row: Mapping[str, Any]) -> Observation:
    """Rebuild an Observation from a trace row (inverse of observation_row)."""
    prediction_keys = [f"prediction_{direction}" for direction in DIRECTIONS]
    predictions = (
        tuple(float(row[key]) for key in prediction_keys)
        if all(key in row for key in prediction_keys)
        else None
    )
    return Observation(
        simulation_time=float(row["time"]),
        phase=int(row["phase"]),
        time_in_phase=float(row["time_in_phase"]),
        phase_duration=9999.0,
        counts=tuple(float(row[f"count_{d}"]) for d in DIRECTIONS),
        queues=tuple(float(row[f"queue_{d}"]) for d in DIRECTIONS),
        speeds=tuple(float(row[f"speed_{d}"]) for d in DIRECTIONS),
        waiting=tuple(float(row[f"waiting_{d}"]) for d in DIRECTIONS),
        predictions=predictions,
    )


def load_greedy_agent(agent_name: str, rl_config: Mapping[str, Any], agents_config: Mapping[str, Any], checkpoint: Path) -> Any:
    params = _merged_params(dict(rl_config), dict(agents_config), agent_name, None)
    agent = type(make_agent(agent_name, params)).load(Path(checkpoint))
    agent.explore = False
    if hasattr(agent, "epsilon"):
        agent.epsilon = 0.0
    return agent


def collect_traces(
    agent_name: str,
    rl_config: Mapping[str, Any],
    agents_config: Mapping[str, Any],
    checkpoint: Path | None,
    scenarios: list[str],
    seeds: list[int],
) -> pd.DataFrame:
    """One row per decision point: observation plus the action returned."""
    agent = None if agent_name == "fixed" else load_greedy_agent(agent_name, rl_config, agents_config, checkpoint)
    set_global_seed(int(seeds[0]))
    fixed = agent is None
    environment = TrafficEnvironment(config=dict(rl_config), scenario=scenarios[0], seed=seeds[0], fixed_time=fixed)
    rows: list[dict[str, Any]] = []
    try:
        for scenario in scenarios:
            for seed in seeds:
                observation = environment.reset(scenario=scenario, seed=seed, fixed_time=fixed)
                if agent is not None:
                    agent.reset()
                while True:
                    action = None if agent is None else agent.act(observation)
                    row = {"agent": agent_name, "scenario": scenario, "seed": seed,
                           **observation_row(observation), "action": action}
                    predictions = getattr(agent, "last_predictions", None) if agent is not None else None
                    if predictions is not None:
                        for index, direction in enumerate(DIRECTIONS):
                            row[f"prediction_{direction}"] = float(predictions[index])
                    rows.append(row)
                    result = environment.step(action)
                    observation = result.observation
                    if result.terminated or result.truncated:
                        break
    finally:
        environment.close()
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Recovery time
# ---------------------------------------------------------------------------
def total_queue(trace: pd.DataFrame) -> pd.Series:
    return trace[[f"queue_{d}" for d in DIRECTIONS]].sum(axis=1)


def recovery_time(
    trace: pd.DataFrame,
    change_end: float = 2700.0,
    baseline_window: tuple[float, float] = (1200.0, 1800.0),
    peak_window: tuple[float, float] = (1800.0, 2700.0),
    tolerance: float = 0.1,
    rolling_seconds: float = 60.0,
    decision_interval: float = 15.0,
) -> pd.DataFrame:
    """Recovery after the demand drop, one row per (agent, scenario, seed)."""
    rows: list[dict[str, Any]] = []
    window = max(1, int(round(rolling_seconds / decision_interval)))
    for (agent, scenario, seed), part in trace.groupby(["agent", "scenario", "seed"], sort=True):
        part = part.sort_values("time")
        queue = total_queue(part).to_numpy()
        times = part["time"].to_numpy()
        rolling = pd.Series(queue).rolling(window, min_periods=window).mean().to_numpy()
        in_base = (times >= baseline_window[0]) & (times < baseline_window[1])
        in_peak = (times >= peak_window[0]) & (times < peak_window[1])
        baseline = float(queue[in_base].mean()) if in_base.any() else float("nan")
        threshold = baseline * (1 + tolerance) + 1.0
        after = np.flatnonzero((times >= change_end) & (rolling <= threshold))
        recovered = after.size > 0
        end_time = float(times.max())
        rows.append(
            {
                "agent": agent,
                "scenario": scenario,
                "seed": seed,
                "baseline_queue": baseline,
                "threshold_queue": threshold,
                "peak_queue": float(queue[in_peak].max()) if in_peak.any() else float("nan"),
                "mean_peak_queue": float(queue[in_peak].mean()) if in_peak.any() else float("nan"),
                "recovered": bool(recovered),
                "recovery_s": float(times[after[0]] - change_end) if recovered else float(end_time - change_end),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Interpretability
# ---------------------------------------------------------------------------
def switch_table(trace: pd.DataFrame, imbalance_bins: list[float] | None = None) -> pd.DataFrame:
    """P(switch axis) conditioned on queue imbalance and time in phase.

    Only decisions taken on a through green (0 or 4) are used, so "switch"
    is unambiguous. Imbalance = served-axis queue minus other-axis queue.
    """
    edges = imbalance_bins or [-np.inf, -15, -5, 0, 5, 15, np.inf]
    rows = trace.loc[trace["phase"].isin([0, 4]) & trace["action"].notna()].copy()
    if rows.empty:
        return pd.DataFrame()
    ns = rows["queue_north"] + rows["queue_south"]
    ew = rows["queue_east"] + rows["queue_west"]
    served_ns = rows["phase"] == 0
    rows["imbalance"] = np.where(served_ns, ns - ew, ew - ns)
    rows["switch"] = [axis_of(int(a)) != axis_of(int(p)) for a, p in zip(rows["action"], rows["phase"])]
    rows["imbalance_bin"] = pd.cut(rows["imbalance"], edges).astype(str)
    rows["time_bin"] = pd.cut(rows["time_in_phase"], [0, 10, 20, 30, 45, 60, np.inf], right=False).astype(str)
    grouped = rows.groupby(["imbalance_bin", "time_bin"], observed=True)["switch"].agg(["mean", "size"])
    return grouped.rename(columns={"mean": "p_switch", "size": "n"}).reset_index()


def greedy_phase(agent: Any, observation: Observation) -> int | None:
    """Greedy phase without side effects (None for an unseen tabular state)."""
    if agent._must_hold(observation):
        return int(observation.phase)
    if hasattr(agent, "q_values"):
        values = agent.q_values(observation)
        return int(agent.allowed_phases[int(np.argmax(values))])
    values = agent.q_table.get(agent.discretise(observation))
    if values is None:
        return None
    return int(agent.phase_for(int(np.argmax(values)), observation))


def perturb(observation: Observation, donor: Observation, field: str) -> Observation:
    queues = list(observation.queues)
    if field == "queue_ns":
        queues[0], queues[1] = donor.queues[0], donor.queues[1]
        return dataclasses.replace(observation, queues=tuple(queues))
    if field == "queue_ew":
        queues[2], queues[3] = donor.queues[2], donor.queues[3]
        return dataclasses.replace(observation, queues=tuple(queues))
    if field == "phase":
        return dataclasses.replace(observation, phase=donor.phase)
    if field == "time_in_phase":
        return dataclasses.replace(observation, time_in_phase=donor.time_in_phase)
    if field == "predictions":
        return dataclasses.replace(observation, predictions=donor.predictions)
    raise ValueError(f"Unknown input {field!r}")


def perturbation_sensitivity(agent: Any, trace: pd.DataFrame, repeats: int = 5, seed: int = 42) -> pd.DataFrame:
    """Share of decisions whose greedy action changes when one input is swapped."""
    rng = np.random.default_rng(seed)
    observations = [row_observation(row) for row in trace.to_dict(orient="records")]
    base = [greedy_phase(agent, obs) for obs in observations]
    fields = list(PERTURBED_INPUTS)
    if any(obs.predictions is not None for obs in observations):
        fields.append("predictions")
    rows: list[dict[str, Any]] = []
    for scenario in sorted(trace["scenario"].unique()) + ["all"]:
        index = np.arange(len(observations)) if scenario == "all" else np.flatnonzero(trace["scenario"].to_numpy() == scenario)
        for field in fields:
            changed = compared = 0
            for _ in range(repeats):
                donors = rng.choice(index, size=index.size, replace=True)
                for i, j in zip(index, donors):
                    if base[i] is None:
                        continue
                    new = greedy_phase(agent, perturb(observations[i], observations[j], field))
                    if new is None:
                        continue
                    compared += 1
                    changed += int(axis_of(new) != axis_of(base[i]))
            rows.append({"scenario": scenario, "input": field, "action_change_rate": changed / max(compared, 1), "n": compared})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Paired statistics
# ---------------------------------------------------------------------------
def paired_comparison(a: pd.DataFrame, b: pd.DataFrame, resamples: int = 10_000, seed: int = 42) -> pd.DataFrame:
    """Paired A-minus-B differences over matched (scenario, seed) cells."""
    keys = ["scenario", "seed"]
    merged = a.merge(b, on=keys, suffixes=("_a", "_b"), validate="one_to_one")
    if merged.empty:
        raise ValueError("No matching (scenario, seed) cells between the two evaluations")
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    groups = [("all", merged)] + [(s, part) for s, part in merged.groupby("scenario", sort=False)]
    for scope, part in groups:
        for metric in PAIRED_METRICS:
            if f"{metric}_a" not in part:
                continue
            diff = (part[f"{metric}_a"].astype(float) - part[f"{metric}_b"].astype(float)).to_numpy()
            draws = rng.choice(diff, size=(resamples, diff.size), replace=True).mean(axis=1)
            nonzero = diff[diff != 0]
            p_value = float(wilcoxon(nonzero).pvalue) if nonzero.size >= 1 else 1.0
            rows.append(
                {
                    "scope": scope,
                    "metric": metric,
                    "n_cells": int(diff.size),
                    "mean_a": float(part[f"{metric}_a"].astype(float).mean()),
                    "mean_b": float(part[f"{metric}_b"].astype(float).mean()),
                    "mean_diff": float(diff.mean()),
                    "ci_low": float(np.percentile(draws, 2.5)),
                    "ci_high": float(np.percentile(draws, 97.5)),
                    "a_better_cells": int((diff > 0).sum() if metric in HIGHER_IS_BETTER else (diff < 0).sum()),
                    "wilcoxon_p": p_value,
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    trace = sub.add_parser("trace", help="greedy traces -> recovery, switch table, perturbation")
    trace.add_argument("--agent", required=True)
    trace.add_argument("--checkpoint", type=Path, default=None)
    trace.add_argument("--agents-config", type=Path, default=Path("configs/rl_agents.yaml"))
    trace.add_argument("--scenarios", nargs="+", default=None)
    trace.add_argument("--seeds", nargs="+", type=int, default=None)
    trace.add_argument("--label", default=None, help="output sub-folder (default: agent name)")
    paired = sub.add_parser("paired", help="paired statistics between two evaluation CSVs")
    paired.add_argument("--a", type=Path, required=True, help="evaluation CSV of controller A")
    paired.add_argument("--b", type=Path, required=True, help="evaluation CSV of controller B (reference)")
    paired.add_argument("--label", default="paired")
    paired.add_argument("--resamples", type=int, default=10_000)
    for command in (trace, paired):
        command.add_argument("--config", type=Path, default=Path("configs/rl.yaml"))
        command.add_argument("--output-dir", type=Path, default=Path("results/rl/analysis"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    pd.set_option("display.width", 160)
    out_dir = Path(args.output_dir) / (args.label or getattr(args, "agent", "paired"))
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    if args.command == "paired":
        table = paired_comparison(pd.read_csv(args.a), pd.read_csv(args.b), resamples=args.resamples)
        table.to_csv(out_dir / f"paired_{stamp}.csv", index=False)
        print(f"A = {args.a}\nB = {args.b}\n")
        print(table.round(3).to_string(index=False))
        print(f"\nWrote {out_dir}")
        return 0

    rl_config = load_yaml(args.config)
    evaluation = rl_config.get("evaluation") or {}
    scenarios = list(args.scenarios or evaluation.get("scenarios") or ["medium"])
    seeds = [int(s) for s in (args.seeds or evaluation.get("seeds") or [42])]
    agents_config = load_yaml(args.agents_config)
    trace = collect_traces(args.agent, rl_config, agents_config, args.checkpoint, scenarios, seeds)
    trace.to_csv(out_dir / f"trace_{stamp}.csv", index=False)

    if "changing" in scenarios:
        recovery = recovery_time(trace.loc[trace["scenario"] == "changing"])
        recovery.to_csv(out_dir / f"recovery_{stamp}.csv", index=False)
        print("== recovery after the 2,700 s demand drop (changing)")
        print(recovery.round(2).to_string(index=False))
    if args.agent != "fixed":
        switches = switch_table(trace)
        switches.to_csv(out_dir / f"switch_table_{stamp}.csv", index=False)
        agent = load_greedy_agent(args.agent, rl_config, agents_config, args.checkpoint)
        sensitivity = perturbation_sensitivity(agent, trace)
        sensitivity.to_csv(out_dir / f"perturbation_{stamp}.csv", index=False)
        print("\n== P(switch axis | imbalance, time in phase)")
        print(switches.pivot(index="imbalance_bin", columns="time_bin", values="p_switch").round(2).to_string())
        print("\n== greedy-action change rate when one input is swapped")
        print(sensitivity.pivot(index="input", columns="scenario", values="action_change_rate").round(3).to_string())
    print(f"\nWrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
