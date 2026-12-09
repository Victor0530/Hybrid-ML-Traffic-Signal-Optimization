"""Aggregate final controller evaluations into report tables and figures.

The module is deliberately independent of how a controller was trained: each
``--run label=path`` argument points at either one ``eval_*.csv`` file or a
directory containing one or more of them. Multiple files for the same
controller (for example three hybrid training seeds) are averaged per
``(scenario, seed)`` cell before the controller comparison, so every controller
contributes the same 20 validation/test cells.

Outputs (under ``--output-dir``):

* ``final_summary.csv`` -- overall mean/std per controller;
* ``final_by_scenario.csv`` -- mean/std per controller and scenario;
* ``final_cells.csv`` -- the cell-level table used for paired tests;
* ``final_paired.csv`` -- paired bootstrap/Wilcoxon comparisons for all controller pairs;
* ``final_tables.md`` -- the same tables in Markdown;
* ``final_overall.png``, ``final_by_scenario.png`` -- comparison figures;
* ``final_learning_curves.png`` when ``--learning-curves`` is supplied.

Usage::

    python -m src.evaluation.aggregate_results \
        --run fixed=results/final/fixed \
        --run rl_only=results/final/rl_only \
        --run hybrid=results/final/hybrid \
        --learning-curves results/rl/analysis/hybrid/learning_curves.csv \
        --output-dir results/final
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.analysis.rl_analysis import paired_comparison

METRICS = (
    "mean_queue_total",
    "mean_waiting_total",
    "mean_travel_time_s",
    "throughput_veh_per_h",
    "total_reward",
)
DISPLAY = {
    "mean_queue_total": "Queue (veh)",
    "mean_waiting_total": "Waiting (s)",
    "mean_travel_time_s": "Travel time (s)",
    "throughput_veh_per_h": "Throughput (veh/h)",
    "total_reward": "Reward",
}
CONTROLLER_DISPLAY = {
    "fixed": "Fixed time",
    "actuated": "Actuated",
    "rl_only": "S0 DQN RL-only",
    "hybrid": "S0P DQN hybrid",
}
CONTROLLER_ORDER = ("fixed", "actuated", "rl_only", "hybrid")
SCENARIO_ORDER = ("low", "medium", "high", "uneven", "changing")


def _order_key(name: str, order: tuple[str, ...]) -> tuple[int, str]:
    try:
        return (order.index(name), name)
    except ValueError:
        return (len(order), name)


SHORT = {
    "mean_queue_total": "queue",
    "mean_waiting_total": "waiting",
    "mean_travel_time_s": "travel",
    "throughput_veh_per_h": "throughput",
    "total_reward": "reward",
}
LOWER_IS_BETTER = {
    "mean_queue_total",
    "mean_waiting_total",
    "mean_travel_time_s",
}


def parse_run_spec(value: str) -> tuple[str, Path]:
    """Parse ``label=path`` into a controller label and a filesystem path."""
    label, separator, raw_path = value.partition("=")
    label = label.strip()
    if not separator or not label or not raw_path.strip():
        raise ValueError(f"Expected label=path, got {value!r}")
    return label, Path(raw_path)


def load_evaluations(path: Path) -> pd.DataFrame:
    """Load one eval CSV or every ``eval_*.csv`` below a directory."""
    path = Path(path)
    files = sorted(path.rglob("eval_*.csv")) if path.is_dir() else [path]
    if not files:
        raise FileNotFoundError(f"No eval_*.csv files below {path}")
    frames = []
    for file in files:
        frame = pd.read_csv(file)
        missing = {"scenario", "seed", *METRICS} - set(frame.columns)
        if missing:
            raise ValueError(f"{file} is missing columns: {sorted(missing)}")
        frame["source"] = str(file)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def load_runs(specs: Iterable[str]) -> pd.DataFrame:
    """Load and label all controller runs, then average duplicate cells."""
    frames = []
    for spec in specs:
        label, path = parse_run_spec(spec)
        frame = load_evaluations(path)
        frame["controller"] = label
        frames.append(frame)
    if not frames:
        raise ValueError("At least one --run is required")
    runs = pd.concat(frames, ignore_index=True)
    counts = (
        runs.groupby(["controller", "scenario", "seed"], as_index=False)
        .size()
        .rename(columns={"size": "n_runs"})
    )
    cells = runs.groupby(["controller", "scenario", "seed"], as_index=False)[
        list(METRICS)
    ].mean()
    return cells.merge(counts, on=["controller", "scenario", "seed"], how="left")


def _mean_std(cells: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    summary = cells.groupby(keys, as_index=False)[list(METRICS)].agg(["mean", "std"])
    summary.columns = [
        "_".join(part for part in column if part) for column in summary.columns
    ]
    return summary


def summary_table(cells: pd.DataFrame) -> pd.DataFrame:
    """Overall mean/std per controller across all cells."""
    return _mean_std(cells, ["controller"])


def scenario_table(cells: pd.DataFrame) -> pd.DataFrame:
    """Mean/std per controller and scenario across evaluation seeds."""
    return _mean_std(cells, ["controller", "scenario"])


def paired_table(
    cells: pd.DataFrame,
    reference: str = "fixed",
    resamples: int = 10_000,
    all_pairs: bool = True,
) -> pd.DataFrame:
    """Paired comparisons for every unordered controller pair (or one reference)."""
    controllers = sorted(set(cells["controller"]))
    if reference not in controllers:
        raise ValueError(f"Reference controller {reference!r} is not in the runs")

    if all_pairs:
        pairs = []
        for first, second in combinations(controllers, 2):
            if first == reference:
                first, second = second, first
            pairs.append((first, second))
    else:
        pairs = [(label, reference) for label in controllers if label != reference]

    rows = []
    for first, second in pairs:
        first_cells = cells[cells["controller"] == first]
        second_cells = cells[cells["controller"] == second]
        table = paired_comparison(first_cells, second_cells, resamples=resamples)
        table.insert(0, "controller", first)
        table.insert(1, "reference", second)
        rows.append(table)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def _number(metric: str, value: float) -> str:
    if not np.isfinite(value):
        return "n/a"
    if metric == "total_reward":
        return f"{value:,.1f}"
    return f"{value:,.3f}"


def _mean_std_text(metric: str, row: pd.Series) -> str:
    return (
        f"{_number(metric, row[f'{metric}_mean'])} ± "
        f"{_number(metric, row[f'{metric}_std'])}"
    )


def markdown_tables(
    summary: pd.DataFrame,
    scenarios: pd.DataFrame,
    paired: pd.DataFrame,
) -> str:
    """Render the core report tables as GitHub-flavoured Markdown."""
    lines = ["## Overall controller comparison", ""]
    lines.append(
        "| Controller | Queue | Waiting (s) | Travel time (s) | Throughput (veh/h) | Reward |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|")
    for _, row in summary.iterrows():
        lines.append(
            "| {controller} | {queue} | {waiting} | {travel} | {throughput} | {reward} |".format(
                controller=row["controller"],
                queue=_mean_std_text("mean_queue_total", row),
                waiting=_mean_std_text("mean_waiting_total", row),
                travel=_mean_std_text("mean_travel_time_s", row),
                throughput=_mean_std_text("throughput_veh_per_h", row),
                reward=_mean_std_text("total_reward", row),
            )
        )

    lines.extend(["", "## By scenario", ""])
    lines.append(
        "| Scenario | Controller | Queue | Waiting (s) | Travel time (s) | Throughput (veh/h) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|")
    for _, row in scenarios.sort_values(["scenario", "controller"]).iterrows():
        lines.append(
            "| {scenario} | {controller} | {queue} | {waiting} | {travel} | {throughput} |".format(
                scenario=row["scenario"],
                controller=row["controller"],
                queue=_mean_std_text("mean_queue_total", row),
                waiting=_mean_std_text("mean_waiting_total", row),
                travel=_mean_std_text("mean_travel_time_s", row),
                throughput=_mean_std_text("throughput_veh_per_h", row),
            )
        )

    if not paired.empty:
        lines.extend(["", "## Paired comparisons", ""])
        lines.append(
            "A minus B; negative queue/waiting/travel differences favour A, "
            "positive throughput/reward differences favour A."
        )
        lines.append("")
        lines.append(
            "| Comparison | Scope | Metric | Mean diff | 95% CI | A better cells | Wilcoxon p |"
        )
        lines.append("|---|---|---|---:|---:|---:|---:|")
        for _, row in paired.iterrows():
            metric = row["metric"]
            diff = _number(metric, float(row["mean_diff"]))
            ci = (
                f"[{_number(metric, float(row['ci_low']))}, "
                f"{_number(metric, float(row['ci_high']))}]"
            )
            lines.append(
                "| {controller} - {reference} | {scope} | {metric} | {diff} | {ci} | "
                "{better}/{n} | {p:.3f} |".format(
                    controller=row["controller"],
                    reference=row["reference"],
                    scope=row["scope"],
                    metric=SHORT.get(metric, metric),
                    diff=diff,
                    ci=ci,
                    better=int(row["a_better_cells"]),
                    n=int(row["n_cells"]),
                    p=float(row["wilcoxon_p"]),
                )
            )
    return "\n".join(lines) + "\n"


def plot_overall(summary: pd.DataFrame, path: Path) -> None:
    """Bar chart of the four traffic metrics with seed/cell spread."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = [
        "mean_queue_total",
        "mean_waiting_total",
        "mean_travel_time_s",
        "throughput_veh_per_h",
    ]
    summary = (
        summary.assign(
            _order=summary["controller"].map(
                lambda controller: _order_key(str(controller), CONTROLLER_ORDER)
            )
        )
        .sort_values("_order")
        .drop(columns="_order")
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(summary), 2)))
    for ax, metric in zip(axes.flat, metrics):
        values = summary[f"{metric}_mean"].to_numpy(dtype=float)
        errors = summary[f"{metric}_std"].to_numpy(dtype=float)
        labels = [
            CONTROLLER_DISPLAY.get(str(controller), str(controller))
            for controller in summary["controller"]
        ]
        ax.bar(
            labels,
            values,
            yerr=errors,
            capsize=4,
            color=colors[: len(summary)],
        )
        ax.set_title(DISPLAY[metric])
        ax.set_ylabel(DISPLAY[metric])
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_scenarios(scenarios: pd.DataFrame, path: Path) -> None:
    """Grouped queue and waiting bars by scenario and controller."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = ["mean_queue_total", "mean_waiting_total"]
    scenario_order = sorted(
        dict.fromkeys(scenarios["scenario"]),
        key=lambda name: _order_key(str(name), SCENARIO_ORDER),
    )
    controllers = sorted(
        dict.fromkeys(scenarios["controller"]),
        key=lambda name: _order_key(str(name), CONTROLLER_ORDER),
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    width = 0.8 / max(len(controllers), 1)
    x = np.arange(len(scenario_order))
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(controllers), 2)))
    for ax, metric in zip(axes, metrics):
        for index, controller in enumerate(controllers):
            part = scenarios[scenarios["controller"] == controller].set_index("scenario")
            values = [part.loc[name, f"{metric}_mean"] for name in scenario_order]
            errors = [part.loc[name, f"{metric}_std"] for name in scenario_order]
            ax.bar(
                x + (index - (len(controllers) - 1) / 2) * width,
                values,
                width,
                yerr=errors,
                capsize=3,
                label=CONTROLLER_DISPLAY.get(controller, controller),
                color=colors[index],
            )
        ax.set_xticks(x)
        ax.set_xticklabels(scenario_order, rotation=20)
        ax.set_title(DISPLAY[metric])
        ax.set_ylabel(DISPLAY[metric])
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_learning_curves(path: Path, output: Path) -> None:
    """Plot the three training curves with the cross-seed spread band."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves = pd.read_csv(path)
    metrics = list(dict.fromkeys(curves["metric"]))
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4))
    if len(metrics) == 1:
        axes = [axes]
    for ax, metric in zip(axes, metrics):
        part = curves[curves["metric"] == metric]
        for state, group in part.groupby("state", sort=True):
            group = group.sort_values("episode")
            ax.plot(group["episode"], group["mean"], label=state)
            if "std" in group:
                ax.fill_between(
                    group["episode"],
                    group["mean"] - group["std"].fillna(0),
                    group["mean"] + group["std"].fillna(0),
                    alpha=0.15,
                )
        ax.set_title(DISPLAY.get(metric, metric))
        ax.set_xlabel("Episode")
        ax.set_ylabel(DISPLAY.get(metric, metric))
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help="controller label and eval CSV/directory; repeat for each controller",
    )
    parser.add_argument(
        "--reference",
        default="fixed",
        help="reference controller for paired comparisons (default: fixed)",
    )
    parser.add_argument("--learning-curves", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("results/final"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cells = load_runs(args.run)
    summary = summary_table(cells)
    scenarios = scenario_table(cells)
    paired = paired_table(
        cells, reference=args.reference, resamples=10_000, all_pairs=True
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cells.to_csv(output_dir / "final_cells.csv", index=False)
    summary.to_csv(output_dir / "final_summary.csv", index=False)
    scenarios.to_csv(output_dir / "final_by_scenario.csv", index=False)
    if not paired.empty:
        paired.to_csv(output_dir / "final_paired.csv", index=False)
    (output_dir / "final_tables.md").write_text(
        markdown_tables(summary, scenarios, paired), encoding="utf-8"
    )

    plot_overall(summary, output_dir / "final_overall.png")
    plot_scenarios(scenarios, output_dir / "final_by_scenario.png")
    if args.learning_curves is not None and Path(args.learning_curves).is_file():
        plot_learning_curves(
            Path(args.learning_curves), output_dir / "final_learning_curves.png"
        )

    metadata = pd.DataFrame(
        {
            "generated_at": [datetime.now(timezone.utc).isoformat(timespec="seconds")],
            "runs": ["; ".join(args.run)],
            "reference": [args.reference],
            "n_cells": [int(cells.shape[0])],
        }
    )
    metadata.to_csv(output_dir / "final_metadata.csv", index=False)

    pd.set_option("display.width", 180)
    print("== overall")
    print(summary.round(3).to_string(index=False))
    print(f"\nWrote final tables and figures to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
