"""Lane A: RL behaviour diagnostics (PLAN section 8.8).

Runs greedy episodes of a learned agent, or of the fixed-time baseline, on
the frozen environment and summarises *how* the controller behaves, not just
how well:

* ``switches_per_hour``: changes of the served axis (north-south vs
  east-west); each costs 12 s of clearance in contract-v2;
* ``mean_axis_green_s``: average time an axis keeps the right of way;
* ``wasted_green_share``: share of decisions where the served axis has no
  queue while the other axis is queuing;
* ``longest_axis_red_s``: longest time either axis waits without being served
  (starvation);
* ``max_waiting_<direction>``: peak summed waiting time per approach;
* ``reward_queue_term`` / ``reward_waiting_term``: mean per-step size of the
  two reward components, to check that one does not dominate unnoticed.

Observations are sampled at decision points (every ``decision_interval``
seconds), the same view the agent has, so short phases inside an interval
are not resolved.

Usage:
    python -m src.analysis.rl_diagnostics --agent fixed
    python -m src.analysis.rl_diagnostics --agent q_learning --checkpoint models/rl/q_learning/medium_seed42
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from src.reinforcement.agents import make_agent
from src.reinforcement.environment import Observation, TrafficEnvironment
from src.reinforcement.evaluate import _merged_params
from src.simulation.scenario_generator import DIRECTIONS
from src.utils import load_yaml, set_global_seed

NORTH_SOUTH_PHASES = frozenset({0, 1, 2, 3})
EAST_WEST_PHASES = frozenset({4, 5, 6, 7})


def axis_of(phase: int) -> str:
    """Axis that holds the right of way (or is clearing) in ``phase``."""
    if phase in NORTH_SOUTH_PHASES:
        return "NS"
    if phase in EAST_WEST_PHASES:
        return "EW"
    raise ValueError(f"Unknown phase {phase!r}")


def episode_diagnostics(
    observations: Iterable[Observation],
    decision_interval: float,
    reward_alpha: float,
    reward_beta: float,
) -> dict[str, float]:
    """Summarise one episode from the observations seen at each decision."""
    records = list(observations)
    if not records:
        raise ValueError("observations must not be empty")

    axes = [axis_of(int(obs.phase)) for obs in records]
    switches = sum(1 for before, after in zip(axes, axes[1:]) if before != after)
    duration = max(float(records[-1].simulation_time) - float(records[0].simulation_time), decision_interval)

    wasted = 0
    longest_red = {"NS": 0.0, "EW": 0.0}
    red_run = {"NS": 0.0, "EW": 0.0}
    for obs, axis in zip(records, axes):
        north, south, east, west = (float(value) for value in obs.queues)
        served, other = (north + south, east + west) if axis == "NS" else (east + west, north + south)
        if served == 0 and other > 0:
            wasted += 1
        for name in ("NS", "EW"):
            red_run[name] = 0.0 if name == axis else red_run[name] + decision_interval
            longest_red[name] = max(longest_red[name], red_run[name])

    waiting = np.asarray([obs.waiting for obs in records], dtype=float)
    queues = np.asarray([obs.queues for obs in records], dtype=float)
    result: dict[str, float] = {
        "decisions": float(len(records)),
        "switches_per_hour": switches / duration * 3600.0,
        "mean_axis_green_s": duration / (switches + 1),
        "wasted_green_share": wasted / len(records),
        "longest_axis_red_s": max(longest_red.values()),
        "reward_queue_term": float(reward_alpha * queues.sum(axis=1).mean()),
        "reward_waiting_term": float(reward_beta * waiting.sum(axis=1).mean()),
    }
    for index, direction in enumerate(DIRECTIONS):
        result[f"max_waiting_{direction}"] = float(waiting[:, index].max())
    return result


def run_policy(
    agent_name: str,
    rl_config: Mapping[str, Any],
    agents_config: Mapping[str, Any],
    checkpoint: Path | None,
    scenarios: list[str],
    seeds: list[int],
) -> pd.DataFrame:
    agent: Any = None
    if agent_name != "fixed":
        if checkpoint is None:
            raise ValueError("--checkpoint is required for learned agents")
        params = _merged_params(dict(rl_config), dict(agents_config), agent_name, None)
        agent = type(make_agent(agent_name, params)).load(Path(checkpoint))
        agent.explore = False
        if hasattr(agent, "epsilon"):
            agent.epsilon = 0.0

    reward = rl_config.get("reward") or {}
    alpha, beta = float(reward.get("alpha", 1.0)), float(reward.get("beta", 0.1))
    set_global_seed(int(seeds[0]))
    environment = TrafficEnvironment(
        config=dict(rl_config), scenario=scenarios[0], seed=seeds[0], fixed_time=agent_name == "fixed"
    )
    rows: list[dict[str, Any]] = []
    try:
        for scenario in scenarios:
            for seed in seeds:
                observation = environment.reset(scenario=scenario, seed=seed, fixed_time=agent_name == "fixed")
                if agent is not None:
                    agent.reset()
                seen = [observation]
                while True:
                    action = None if agent is None else agent.act(observation)
                    result = environment.step(action)
                    observation = result.observation
                    seen.append(observation)
                    if result.terminated or result.truncated:
                        break
                stats = episode_diagnostics(seen, environment.decision_interval, alpha, beta)
                rows.append({"agent": agent_name, "scenario": scenario, "seed": seed, **stats})
    finally:
        environment.close()
    return pd.DataFrame(rows)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", required=True, help="'fixed' or a registered agent name")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=Path("configs/rl.yaml"))
    parser.add_argument("--agents-config", type=Path, default=Path("configs/rl_agents.yaml"))
    parser.add_argument("--scenarios", nargs="+", default=None, help="default: rl.yaml evaluation.scenarios")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="default: rl.yaml evaluation.seeds")
    parser.add_argument("--output-dir", type=Path, default=Path("results/rl/diagnostics"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rl_config = load_yaml(args.config)
    evaluation = rl_config.get("evaluation") or {}
    scenarios = list(args.scenarios or evaluation.get("scenarios") or ["medium"])
    seeds = [int(seed) for seed in (args.seeds or evaluation.get("seeds") or [42])]
    table = run_policy(args.agent, rl_config, load_yaml(args.agents_config), args.checkpoint, scenarios, seeds)

    out_dir = Path(args.output_dir) / args.agent
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    table.to_csv(out_dir / f"diagnostics_{stamp}.csv", index=False)
    summary = table.drop(columns=["agent", "seed"]).groupby("scenario", sort=False).mean().round(3)
    with (out_dir / f"diagnostics_{stamp}.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "agent": args.agent,
                "checkpoint": str(args.checkpoint) if args.checkpoint else None,
                "seeds": seeds,
                "per_scenario_mean": summary.to_dict(orient="index"),
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            },
            handle,
            indent=2,
        )
    pd.set_option("display.width", 160)
    print(f"{args.agent}: mean over seeds {seeds}")
    print(summary.T.to_string())
    print(f"Wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
