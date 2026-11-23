"""Lane A: Q-Learning tuning sweep (PLAN section 8.7).

Trains every variant listed in ``configs/q_learning_sweep.yaml`` for every
requested training seed, evaluates each checkpoint greedily on the shared
validation grid (``configs/rl.yaml`` evaluation block: 5 scenarios x seeds
42-45) and writes one comparison table.

Each variant is a set of overrides on the ``q_learning`` block of
``configs/rl_agents.yaml``; ``configs/rl_agents.yaml`` and the frozen
``configs/rl.yaml`` are never edited.

* Single-scenario variants are trained by the shared harness
  ``src.reinforcement.train.train`` itself, so a result here is reproduced
  exactly by ``python -m src.reinforcement.train`` with the same block.
* Multi-scenario variants (``train_scenarios`` with more than one entry) use
  :func:`train_rotating`, which mirrors the harness loop (episode seed
  ``seed + 1000 + episode``, ``agent.reset`` then ``act``/``step``) and only
  changes the scenario per episode, round-robin.
* Evaluation always goes through ``src.reinforcement.evaluate.evaluate``.

Training seeds should be spaced at least ``episodes`` apart (e.g. 42, 542,
1042 for 400 episodes) so their episode-seed lists are disjoint.

Usage:
    python -m src.analysis.q_learning_sweep --variants all --seeds 42 --workers 10
    python -m src.analysis.q_learning_sweep --variants tuned --seeds 42 542 1042
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from src.utils import deep_merge, load_yaml, set_global_seed

SWEEP_CONFIG = Path("configs/q_learning_sweep.yaml")
RL_CONFIG = Path("configs/rl.yaml")
AGENTS_CONFIG = Path("configs/rl_agents.yaml")
AGENT = "q_learning"
METRICS = ("mean_queue_total", "mean_waiting_total", "throughput_veh_per_h", "mean_travel_time_s", "total_reward")


def variant_agents_config(base: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """``rl_agents.yaml`` content with the q_learning block overridden."""
    merged = dict(base)
    merged[AGENT] = deep_merge(dict(base.get(AGENT) or {}), dict(overrides))
    return merged


def train_rotating(
    rl_config: dict[str, Any],
    agents_config: dict[str, Any],
    scenarios: list[str],
    seed: int,
    episodes: int,
    duration: int | None,
    save_dir: Path,
    log_path: Path,
) -> Path:
    """Harness-equivalent training loop that cycles the training scenario."""
    from src.reinforcement.agents import make_agent
    from src.reinforcement.environment import TrafficEnvironment
    from src.reinforcement.train import LOG_COLUMNS, resolve_config

    set_global_seed(seed)
    params = resolve_config(rl_config, agents_config, AGENT)
    params.setdefault("state", (rl_config.get("environment") or {}).get("state", "S0"))
    params["seed"] = seed
    agent = make_agent(AGENT, params)
    environment = TrafficEnvironment(config=rl_config, scenario=scenarios[0], seed=seed, duration=duration)
    rows: list[dict[str, Any]] = []
    try:
        for episode in range(episodes):
            scenario = scenarios[episode % len(scenarios)]
            episode_seed = seed + 1000 + episode
            observation = environment.reset(scenario=scenario, seed=episode_seed)
            agent.reset()
            total_reward, steps = 0.0, 0
            while True:
                result = environment.step(agent.act(observation))
                total_reward += result.reward
                steps += 1
                observation = result.observation
                if result.terminated or result.truncated:
                    break
            metrics = dict(result.info.get("episode_metrics") or {})
            rows.append(
                {
                    "episode": episode,
                    "seed": episode_seed,
                    "scenario": scenario,
                    "total_reward": round(total_reward, 4),
                    "steps": steps,
                    **{key: metrics.get(key, "") for key in LOG_COLUMNS if key in metrics},
                    "epsilon": round(float(agent.epsilon), 6),
                }
            )
        checkpoint = agent.save(save_dir)
    finally:
        environment.close()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(log_path, index=False)
    return checkpoint.parent


def run_one(name: str, spec: Mapping[str, Any], seed: int, out_root: Path, model_root: Path) -> dict[str, Any]:
    """Train and evaluate one (variant, training seed) pair; return a row."""
    from src.reinforcement.evaluate import evaluate
    from src.reinforcement.train import train

    started = time.perf_counter()
    rl_config = load_yaml(RL_CONFIG)
    agents_config = variant_agents_config(load_yaml(AGENTS_CONFIG), spec.get("params") or {})
    scenarios = list(spec.get("train_scenarios") or ["medium"])
    episodes = int(spec.get("episodes", 400))
    duration = spec.get("duration", 900)
    tag = f"{name}_seed{seed}"
    run_out = out_root / tag

    if len(scenarios) == 1:
        summary = train(
            AGENT,
            rl_config,
            agents_config,
            scenario=scenarios[0],
            seed=seed,
            episodes=episodes,
            duration=duration,
            output_dir=run_out,
            save_dir=model_root / tag,
        )
        checkpoint = Path(summary["checkpoint"]).parent
    else:
        checkpoint = train_rotating(
            rl_config,
            agents_config,
            scenarios,
            seed,
            episodes,
            duration,
            save_dir=model_root / tag / AGENT / f"mixed_seed{seed}",
            log_path=run_out / AGENT / f"train_mixed_seed{seed}.csv",
        )

    result = evaluate(
        AGENT, rl_config, agents_config, checkpoint=checkpoint, seeds=spec.get("eval_seeds"), output_dir=run_out
    )
    row: dict[str, Any] = {
        "variant": name,
        "train_seed": seed,
        "checkpoint": str(checkpoint),
        "eval_csv": result["csv"],
        "wall_minutes": round((time.perf_counter() - started) / 60, 1),
    }
    for scenario, stats in result["per_scenario"].items():
        for metric in METRICS:
            row[f"{scenario}__{metric}"] = stats[metric]["mean"]
    for metric in METRICS:
        row[f"all__{metric}"] = result["metrics"][metric]["mean"]
    return row


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=SWEEP_CONFIG)
    parser.add_argument("--variants", nargs="+", default=["all"], help="variant names, or 'all'")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=None, help="override every variant (smoke tests)")
    parser.add_argument("--duration", type=int, default=None, help="override training duration (smoke tests)")
    parser.add_argument("--eval-seeds", nargs="+", type=int, default=None, help="override rl.yaml evaluation seeds (smoke tests)")
    parser.add_argument("--output-dir", type=Path, default=Path("results/rl/q_learning_sweep"))
    parser.add_argument("--save-dir", type=Path, default=Path("models/rl/q_learning_sweep"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    variants: dict[str, Any] = dict(load_yaml(args.config).get("variants") or {})
    names = list(variants) if args.variants == ["all"] else args.variants
    unknown = [name for name in names if name not in variants]
    if unknown:
        raise SystemExit(f"Unknown variants {unknown}; choose from {list(variants)}")

    for name in names:
        spec = dict(variants[name] or {})
        if args.episodes is not None:
            spec["episodes"] = args.episodes
        if args.duration is not None:
            spec["duration"] = args.duration
        if args.eval_seeds is not None:
            spec["eval_seeds"] = args.eval_seeds
        variants[name] = spec

    jobs = [(name, seed) for name in names for seed in args.seeds]
    print(f"Running {len(jobs)} train+evaluate jobs on {args.workers} workers")
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(run_one, name, variants[name], seed, args.output_dir, args.save_dir): (name, seed)
            for name, seed in jobs
        }
        for future in as_completed(futures):
            name, seed = futures[future]
            row = future.result()
            rows.append(row)
            print(f"done {name} seed {seed}: all-run mean queue {row['all__mean_queue_total']:.2f} "
                  f"({row['wall_minutes']} min)", flush=True)

    table = pd.DataFrame(rows).sort_values(["variant", "train_seed"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    table.to_csv(args.output_dir / f"sweep_{stamp}.csv", index=False)
    with (args.output_dir / f"sweep_{stamp}.json").open("w", encoding="utf-8") as handle:
        json.dump({"variants": {name: variants[name] for name in names}, "seeds": args.seeds}, handle, indent=2)

    queue_columns = [column for column in table if column.endswith("__mean_queue_total")]
    view = table.groupby("variant")[queue_columns].mean().sort_values("all__mean_queue_total")
    view.columns = [column.split("__")[0] for column in view.columns]
    pd.set_option("display.width", 160)
    print("\nMean total queue (mean over training seeds):")
    print(view.round(2).to_string())
    print(f"\nWrote {args.output_dir / f'sweep_{stamp}.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
