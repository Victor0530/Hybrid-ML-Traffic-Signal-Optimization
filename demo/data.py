"""Read the frozen demo assets.

The app reads only curated files under ``demo/assets`` at runtime.  The full
``results/``, ``models/`` and ``data/`` directories remain local and ignored by
Git, so a cloud deployment is reproducible from the repository alone.
"""

from __future__ import annotations

import gzip
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from demo.config import (
    CONTROLLERS,
    CONTROLLER_ORDER,
    FORECAST_FEATURES_PATH,
    FORECAST_METRICS_PATH,
    FORECAST_PREDICTIONS_PATH,
    MANIFEST_PATH,
    METRIC_DIRECTION,
    PAIRED_PATH,
    REPLAY_DIR,
    RL_SELECTION_BY_SCENARIO_PATH,
    RL_SELECTION_PAIRED_PATH,
    RL_SELECTION_PATH,
    SL_SELECTION_PATH,
    SUMMARY_PATH,
)


@lru_cache(maxsize=1)
def load_summary() -> pd.DataFrame:
    frame = pd.read_csv(SUMMARY_PATH)
    frame["controller"] = pd.Categorical(
        frame["controller"], categories=CONTROLLER_ORDER, ordered=True
    )
    return frame.sort_values("controller").reset_index(drop=True)


@lru_cache(maxsize=1)
def load_paired() -> pd.DataFrame:
    return pd.read_csv(PAIRED_PATH)


@lru_cache(maxsize=1)
def load_forecast_predictions() -> pd.DataFrame:
    frame = pd.read_csv(FORECAST_PREDICTIONS_PATH)
    for column in ("actual", "prediction", "error"):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


@lru_cache(maxsize=1)
def load_feature_sample() -> pd.DataFrame:
    return pd.read_csv(FORECAST_FEATURES_PATH)


@lru_cache(maxsize=1)
def load_forecast_metrics() -> dict[str, Any]:
    if not FORECAST_METRICS_PATH.is_file():
        return {}
    return json.loads(FORECAST_METRICS_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_sl_selection() -> pd.DataFrame:
    """Frozen F4 validation comparison of every SL candidate (no refitting)."""
    return pd.read_csv(SL_SELECTION_PATH)


@lru_cache(maxsize=1)
def load_rl_selection() -> pd.DataFrame:
    """Frozen 20-cell RL validation comparison (seeds 42-45, not held-out)."""
    return pd.read_csv(RL_SELECTION_PATH)


@lru_cache(maxsize=1)
def load_rl_selection_paired() -> pd.DataFrame:
    """Paired validation differences supporting the RL selection decision."""
    return pd.read_csv(RL_SELECTION_PAIRED_PATH)


@lru_cache(maxsize=1)
def load_rl_selection_by_scenario() -> pd.DataFrame:
    """Per-scenario validation means behind the RL selection decision."""
    return pd.read_csv(RL_SELECTION_BY_SCENARIO_PATH)


def rl_selection_scenario_value(controller: str, scenario: str, metric: str) -> float:
    frame = load_rl_selection_by_scenario()
    rows = frame.loc[
        (frame["controller"] == controller) & (frame["scenario"] == scenario)
    ]
    if rows.empty:
        raise KeyError(f"No validation row for {controller!r} on {scenario!r}")
    return float(rows.iloc[0][metric])


def rl_selection_paired_row(
    controller: str, reference: str, metric: str
) -> pd.Series | None:
    frame = load_rl_selection_paired()
    rows = frame.loc[
        (frame["controller"] == controller)
        & (frame["reference"] == reference)
        & (frame["metric"] == metric)
    ]
    return None if rows.empty else rows.iloc[0]


@lru_cache(maxsize=1)
def load_manifest() -> dict[str, Any]:
    if not MANIFEST_PATH.is_file():
        return {}
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def summary_row(controller: str) -> pd.Series:
    frame = load_summary()
    rows = frame.loc[frame["controller"].astype(str) == controller]
    if rows.empty:
        raise KeyError(f"No final summary row for {controller!r}")
    return rows.iloc[0]


def summary_value(controller: str, metric: str) -> float:
    return float(summary_row(controller)[f"{metric}_mean"])


def summary_std(controller: str, metric: str) -> float:
    return float(summary_row(controller)[f"{metric}_std"])


def paired_row(
    controller: str,
    reference: str,
    metric: str,
    scope: str = "all",
) -> pd.Series | None:
    frame = load_paired()
    rows = frame.loc[
        (frame["controller"] == controller)
        & (frame["reference"] == reference)
        & (frame["metric"] == metric)
        & (frame["scope"] == scope)
    ]
    return None if rows.empty else rows.iloc[0]


def percent_change(controller: str, reference: str, metric: str) -> float:
    base = summary_value(reference, metric)
    value = summary_value(controller, metric)
    if base == 0:
        return float("nan")
    return (value / base - 1.0) * 100.0


def fmt(value: float, digits: int = 1) -> str:
    if pd.isna(value):
        return "—"
    return f"{float(value):,.{digits}f}"


def fmt_signed(value: float, digits: int = 1, unit: str = "") -> str:
    if pd.isna(value):
        return "—"
    suffix = f" {unit}" if unit else ""
    return f"{float(value):+,.{digits}f}{suffix}"


def fmt_p(value: float) -> str:
    if pd.isna(value):
        return "—"
    if value < 1e-4:
        return "<0.0001"
    return f"{float(value):.4f}"


def replay_path(
    controller: str,
    scenario: str = "medium",
    seed: int = 9001,
    duration: int = 300,
) -> Path:
    base = REPLAY_DIR / f"{controller}_{scenario}_{seed}_{duration}"
    for suffix in (".json.gz", ".json"):
        candidate = Path(str(base) + suffix)
        if candidate.is_file():
            return candidate
    return Path(str(base) + ".json.gz")


def replay_available(
    controller: str,
    scenario: str = "medium",
    seed: int = 9001,
    duration: int = 300,
) -> bool:
    return replay_path(controller, scenario, seed, duration).is_file()


@lru_cache(maxsize=12)
def load_replay(
    controller: str,
    scenario: str = "medium",
    seed: int = 9001,
    duration: int = 300,
) -> dict[str, Any] | None:
    path = replay_path(controller, scenario, seed, duration)
    if not path.is_file():
        return None
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
    # Recordings are frozen artifacts and may predate a display-name change.
    # Always expose the current canonical controller label to the UI.
    spec = CONTROLLERS.get(controller)
    if spec is not None:
        payload["label"] = spec.label
        summary = payload.get("summary")
        if isinstance(summary, dict):
            summary["label"] = spec.label
    return payload


def controller_rows() -> list[dict[str, Any]]:
    """Return final summary rows ready for a compact display table."""
    rows: list[dict[str, Any]] = []
    for controller in CONTROLLER_ORDER:
        row = summary_row(controller)
        rows.append(
            {
                "Controller": row["controller"],
                "Travel time (s)": float(row["mean_travel_time_s_mean"]),
                "Queue (veh)": float(row["mean_queue_total_mean"]),
                "Waiting (s)": float(row["mean_waiting_total_mean"]),
                "Throughput (veh/h)": float(row["throughput_veh_per_h_mean"]),
            }
        )
    return rows


def comparison_count() -> int:
    """Number of controller pairs in the paired comparison table."""
    frame = load_paired()
    pairs = frame.loc[frame["scope"] == "all", ["controller", "reference"]].drop_duplicates()
    return max(len(pairs), 1)


def best_controllers(metric: str) -> list[str]:
    """Controllers sharing the best mean for a metric (ties included).

    Lower is better for travel time, queue and waiting; higher is better for
    throughput and reward. Uses the frozen official means only.
    """
    direction = METRIC_DIRECTION[metric]
    frame = load_summary()
    values = {
        str(row["controller"]): float(row[f"{metric}_mean"])
        for _, row in frame.iterrows()
    }
    if not values:
        return []
    target = min(values.values()) if direction == "lower" else max(values.values())
    return [key for key, value in values.items() if value == target]


def pair_lookup(
    controller: str, reference: str, metric: str, scope: str = "all"
) -> dict[str, Any] | None:
    """Return the paired comparison oriented as ``controller - reference``.

    The frozen table stores one direction per pair. When the user picks the
    opposite direction, the effect and CI are negated and the better-cell count
    is mirrored; the two-sided Wilcoxon p-value is unchanged.
    """
    row = paired_row(controller, reference, metric, scope)
    if row is not None:
        return {
            "controller": controller,
            "reference": reference,
            "metric": metric,
            "n_cells": int(row["n_cells"]),
            "mean_diff": float(row["mean_diff"]),
            "ci_low": float(row["ci_low"]),
            "ci_high": float(row["ci_high"]),
            "better_cells": int(row["a_better_cells"]),
            "wilcoxon_p": float(row["wilcoxon_p"]),
            "reversed": False,
        }
    row = paired_row(reference, controller, metric, scope)
    if row is None:
        return None
    n_cells = int(row["n_cells"])
    return {
        "controller": controller,
        "reference": reference,
        "metric": metric,
        "n_cells": n_cells,
        "mean_diff": -float(row["mean_diff"]),
        "ci_low": -float(row["ci_high"]),
        "ci_high": -float(row["ci_low"]),
        "better_cells": n_cells - int(row["a_better_cells"]),
        "wilcoxon_p": float(row["wilcoxon_p"]),
        "reversed": True,
    }


def replay_missing_reason(
    controller: str, scenario: str, seed: int, duration: int
) -> str:
    """Explain why the selected combination has no recording."""
    from demo.config import CONTROLLERS, REPLAY_COVERAGE_NOTE

    label = CONTROLLERS.get(controller)
    name = label.label if label is not None else controller
    return (
        f"No recording for {name} · {scenario} · seed {seed} · {duration} s. "
        f"{REPLAY_COVERAGE_NOTE} Run it live instead, or pick a recorded "
        "combination."
    )
