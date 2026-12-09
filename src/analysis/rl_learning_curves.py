"""Multi-seed RL learning curves and convergence.

The training entry point writes one CSV per (agent, scenario, seed). This
module turns a directory of those logs into the learning-curve evidence
for:

* **learning curves**: per-episode metric smoothed with a rolling mean,
  averaged across training seeds with a spread band (mean +/- std);
* **convergence**: first episode after which the smoothed curve stays within
  a relative tolerance of the run's final level, plus the final-window mean
  and standard deviation across seeds;
* **variance**: spread of the final level across seeds, so a lucky single run
  cannot be mistaken for a stable policy.

Training logs do not store the training seed as a column (the ``seed`` column
is the per-episode environment seed), so it is parsed from the file name
``train_<scenario>_seed<seed>_<stamp>.csv``. When a seed has several logs the
newest file wins, matching the checkpoint that is normally kept.

Usage:
    python -m src.analysis.rl_learning_curves \
        --s0 results/rl/dqn --s1 results/rl/ablation_s1/dqn \
        --s0p results/rl/state_comparison/train/hybrid_dqn_s0p \
        --label-s0 "DQN S0" --label-s1 "DQN S1" \
        --label-s0p "S0P DQN hybrid" \
        --output-dir results/rl/analysis/hybrid
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

DEFAULT_METRICS = ("mean_queue_total", "mean_waiting_total", "total_reward")
SEED_PATTERN = re.compile(r"seed(\d+)")


def seed_from_path(path: Path) -> int:
    """Training seed parsed from ``train_<scenario>_seed<seed>_<stamp>.csv``."""
    match = SEED_PATTERN.search(Path(path).name)
    if match is None:
        raise ValueError(f"Cannot parse a training seed from {path}")
    return int(match.group(1))


def latest_per_seed(paths: Iterable[Path]) -> list[Path]:
    """Keep the newest log for each training seed (one run per seed)."""
    newest: dict[int, Path] = {}
    for path in paths:
        path = Path(path)
        seed = seed_from_path(path)
        current = newest.get(seed)
        if current is None or path.stat().st_mtime > current.stat().st_mtime:
            newest[seed] = path
    return [newest[seed] for seed in sorted(newest)]


def load_training_logs(directory: Path, state: str, pattern: str = "train_*.csv") -> pd.DataFrame:
    """Concatenate the newest log per seed from ``directory`` and tag the state."""
    paths = latest_per_seed(Path(directory).glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No training logs matching {pattern!r} in {directory}")
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        frame["training_seed"] = seed_from_path(path)
        frame["state"] = state
        frame["source"] = path.name
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def smoothed_curves(logs: pd.DataFrame, metric: str, window: int = 20) -> pd.DataFrame:
    """Mean and spread across seeds of the rolling-mean learning curve."""
    if window <= 0:
        raise ValueError("window must be positive")
    if metric not in logs:
        raise KeyError(f"{metric!r} is not a training-log column")
    frames = []
    for (state, seed), part in logs.groupby(["state", "training_seed"], sort=True):
        part = part.sort_values("episode")
        rolled = part[metric].rolling(window, min_periods=1).mean()
        frames.append(
            pd.DataFrame(
                {
                    "state": state,
                    "training_seed": seed,
                    "episode": part["episode"].to_numpy(),
                    "value": rolled.to_numpy(),
                }
            )
        )
    long = pd.concat(frames, ignore_index=True)
    summary = (
        long.groupby(["state", "episode"], sort=True)["value"]
        .agg(mean="mean", std="std", n="count")
        .reset_index()
    )
    summary["metric"] = metric
    return summary


def convergence_episode(
    values: Sequence[float],
    window: int = 20,
    tolerance: float = 0.05,
    tail: int = 50,
) -> int:
    """First episode after which the smoothed curve stays within tolerance.

    The reference level is the mean of the last ``tail`` raw values. The
    curve is smoothed with ``window``; convergence is one past the last
    smoothed point that lies outside ``reference * (1 +/- tolerance)``
    (with an absolute floor of one vehicle so a near-zero reference is not
    impossible to reach). Returns 0 when the curve is already inside the
    band at the first smoothed point.
    """
    values = np.asarray(list(values), dtype=float)
    if values.size == 0:
        raise ValueError("values must not be empty")
    if window <= 0:
        raise ValueError("window must be positive")
    reference = float(values[-tail:].mean())
    limit = abs(reference) * tolerance + 1.0
    smoothed = pd.Series(values).rolling(window, min_periods=1).mean().to_numpy()
    outside = np.flatnonzero(np.abs(smoothed - reference) > limit)
    return int(outside[-1] + 1) if outside.size else 0


def convergence_table(
    logs: pd.DataFrame,
    metrics: Sequence[str] = DEFAULT_METRICS,
    window: int = 20,
    tolerance: float = 0.05,
    tail: int = 50,
) -> pd.DataFrame:
    """One row per (state, metric, training seed) plus a final-level summary."""
    rows = []
    for (state, seed), part in logs.groupby(["state", "training_seed"], sort=True):
        part = part.sort_values("episode")
        for metric in metrics:
            if metric not in part:
                continue
            values = part[metric].to_numpy(dtype=float)
            final = values[-tail:]
            rows.append(
                {
                    "state": state,
                    "metric": metric,
                    "training_seed": seed,
                    "episodes": int(part["episode"].max()) + 1,
                    "convergence_episode": convergence_episode(values, window, tolerance, tail),
                    "final_mean": float(final.mean()),
                    "final_std": float(final.std(ddof=1)) if final.size > 1 else 0.0,
                }
            )
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    spread = (
        table.groupby(["state", "metric"], sort=True)["final_mean"]
        .agg(seed_mean="mean", seed_std="std")
        .reset_index()
    )
    return table.merge(spread, on=["state", "metric"], how="left")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s0", type=Path, default=None, help="directory of S0 training logs")
    parser.add_argument("--s1", type=Path, default=None, help="directory of S1 training logs")
    parser.add_argument(
        "--s0p",
        "--s2",
        dest="s0p",
        type=Path,
        default=None,
        help="directory of S0P hybrid training logs (--s2 is a legacy alias)",
    )
    parser.add_argument("--label-s0", default="S0", help="series label for --s0")
    parser.add_argument("--label-s1", default="S1", help="series label for --s1")
    parser.add_argument(
        "--label-s0p",
        "--label-s2",
        dest="label_s0p",
        default="S0P DQN hybrid",
        help="series label for --s0p (--label-s2 is a legacy alias)",
    )
    parser.add_argument("--pattern", default="train_*.csv")
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--tail", type=int, default=50)
    parser.add_argument("--output-dir", type=Path, default=Path("results/rl/analysis/rl_analysis"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.s0 is None and args.s1 is None and args.s0p is None:
        raise SystemExit("provide at least one of --s0, --s1, --s0p")
    logs = []
    if args.s0 is not None:
        logs.append(load_training_logs(args.s0, args.label_s0, args.pattern))
    if args.s1 is not None:
        logs.append(load_training_logs(args.s1, args.label_s1, args.pattern))
    if args.s0p is not None:
        logs.append(load_training_logs(args.s0p, args.label_s0p, args.pattern))
    combined = pd.concat(logs, ignore_index=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    curves = pd.concat(
        [smoothed_curves(combined, metric, args.window) for metric in DEFAULT_METRICS],
        ignore_index=True,
    )
    curves.to_csv(out_dir / "learning_curves.csv", index=False)
    table = convergence_table(combined, DEFAULT_METRICS, args.window, args.tolerance, args.tail)
    table.to_csv(out_dir / "convergence.csv", index=False)

    pd.set_option("display.width", 160)
    print("== convergence (episode after which the smoothed curve stays within tolerance)")
    print(table.round(2).to_string(index=False))
    print(f"\nWrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
