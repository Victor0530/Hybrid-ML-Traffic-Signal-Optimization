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
    CONTROLLER_ORDER,
    FORECAST_FEATURES_PATH,
    FORECAST_METRICS_PATH,
    FORECAST_PREDICTIONS_PATH,
    MANIFEST_PATH,
    PAIRED_PATH,
    REPLAY_DIR,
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
            return json.load(handle)
    return json.loads(path.read_text(encoding="utf-8"))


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
