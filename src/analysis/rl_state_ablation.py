"""Aggregate the S0/S1/S2 state-representation ablation (PLAN section 8.9).

The ablation trains one agent per state and training seed, then evaluates each
checkpoint on the same scenario x evaluation-seed grid. This module turns those
evaluation CSVs into:

* one row per evaluation cell, averaged over training seeds;
* a state-level mean/std summary; and
* a scenario-level summary used in the M4 report.

Paired uncertainty is computed separately with
``python -m src.analysis.rl_analysis paired`` on the cell file.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

METRICS = (
    "mean_queue_total",
    "mean_waiting_total",
    "mean_travel_time_s",
    "throughput_veh_per_h",
    "total_reward",
)
STATES = ("S0", "S1", "S2")
TRAINING_SEED_PATTERN = re.compile(r"seed(\d+)")


def training_seed_from_path(path: Path) -> int:
    """Read the training seed from a directory such as ``seed542``."""
    match = TRAINING_SEED_PATTERN.search(str(path))
    if match is None:
        raise ValueError(f"No training seed in {path}")
    return int(match.group(1))


def load_state_evaluations(directory: Path | str, state: str) -> pd.DataFrame:
    """Load every ``eval_*.csv`` below ``directory`` and tag it with ``state``."""
    state = state.upper()
    if state not in STATES:
        raise ValueError(f"Unknown state {state!r}; choose from {STATES}")
    frames = []
    for path in sorted(Path(directory).rglob("eval_*.csv")):
        frame = pd.read_csv(path)
        missing = {"scenario", "seed", *METRICS} - set(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        frame["state"] = state
        frame["training_seed"] = training_seed_from_path(path)
        frame["source"] = str(path)
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"No eval_*.csv files below {directory}")
    return pd.concat(frames, ignore_index=True)


def cell_means(runs: pd.DataFrame) -> pd.DataFrame:
    """Average each scenario/evaluation-seed cell over training seeds."""
    required = {"state", "scenario", "seed", "training_seed", *METRICS}
    missing = required - set(runs.columns)
    if missing:
        raise ValueError(f"runs is missing columns: {sorted(missing)}")
    counts = (
        runs.groupby(["state", "scenario", "seed"], as_index=False)
        .size()
        .rename(columns={"size": "n_training_seeds"})
    )
    means = runs.groupby(["state", "scenario", "seed"], as_index=False)[list(METRICS)].mean()
    return means.merge(counts, on=["state", "scenario", "seed"], how="left")


def _aggregate(cells: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    summary = cells.groupby(keys)[list(METRICS)].agg(["mean", "std"]).reset_index()
    summary.columns = [
        "_".join(part for part in column if part) for column in summary.columns
    ]
    return summary


def state_summary(cells: pd.DataFrame) -> pd.DataFrame:
    """Mean/std across all evaluation cells for each state."""
    return _aggregate(cells, ["state"])


def scenario_summary(cells: pd.DataFrame) -> pd.DataFrame:
    """Mean/std across evaluation seeds for each state/scenario pair."""
    return _aggregate(cells, ["state", "scenario"])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s0", type=Path, required=True, help="root holding S0 eval CSVs")
    parser.add_argument("--s1", type=Path, required=True, help="root holding S1 eval CSVs")
    parser.add_argument(
        "--s2",
        type=Path,
        default=None,
        help="optional root holding S2/hybrid eval CSVs",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/rl/analysis/m4")
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    runs = pd.concat(
        [
            load_state_evaluations(args.s0, "S0"),
            load_state_evaluations(args.s1, "S1"),
            *(
                [load_state_evaluations(args.s2, "S2")]
                if args.s2 is not None
                else []
            ),
        ],
        ignore_index=True,
    )
    cells = cell_means(runs)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(args.output_dir / "state_ablation_runs.csv", index=False)
    cells.to_csv(args.output_dir / "state_ablation_cells.csv", index=False)
    state_summary(cells).to_csv(
        args.output_dir / "state_ablation_summary.csv", index=False
    )
    scenario_summary(cells).to_csv(
        args.output_dir / "state_ablation_scenarios.csv", index=False
    )
    print(f"Wrote state-ablation tables to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
