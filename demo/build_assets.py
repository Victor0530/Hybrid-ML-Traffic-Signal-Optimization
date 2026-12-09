"""Freeze the small artifacts the Streamlit demo needs.

This script copies the official result tables and selected checkpoints into
``demo/assets`` and derives the forecast view's test predictions from the frozen
XGBoost/F4 model.  It does not retrain or reselect any model, and it never uses
a reserved held-out seed for a demo run.

Usage:
    python -m demo.build_assets
    python -m demo.build_assets --selection-only   # refresh model-selection snapshots
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from demo.config import (
    ASSETS_DIR,
    CHECKPOINT_DIR,
    DEMO_SEEDS,
    FORECAST_DIR,
    FORECAST_FEATURES_PATH,
    FORECAST_METRICS_PATH,
    FORECAST_PREDICTIONS_PATH,
    MANIFEST_PATH,
    MODEL_SELECTION_DIR,
    PAIRED_PATH,
    PROJECT_ROOT,
    RESULTS_DIR,
    RL_SELECTION_PAIRED_PATH,
    RL_SELECTION_PATH,
    RL_SELECTION_BY_SCENARIO_PATH,
    SL_SELECTION_PATH,
    SUMMARY_PATH,
)
from src.supervised.predictor import Predictor

SOURCE_RESULTS = PROJECT_ROOT / "results" / "final"
SOURCE_ARCHIVED_RESULTS = PROJECT_ROOT / "results" / "final_before_state_redesign"
SOURCE_TEST = PROJECT_ROOT / "data" / "processed" / "splits" / "test.csv"
SOURCE_XGBOOST = PROJECT_ROOT / "models" / "sl" / "F4" / "xgboost" / "predictor.joblib"
SOURCE_RL_ONLY = PROJECT_ROOT / "models" / "rl" / "final_rl_only" / "checkpoint.pt"
SOURCE_HYBRID = (
    PROJECT_ROOT
    / "models"
    / "rl"
    / "hybrid"
    / "hybrid_dqn_s0_predictions"
    / "medium_seed1042"
)
SOURCE_S0P_EVAL = (
    PROJECT_ROOT / "results" / "rl" / "state_comparison" / "eval" / "hybrid_dqn_s0p"
)

# Model-selection snapshots are copied from frozen validation outputs only.
# No model is refit and no reserved held-out seed is read or rerun.
SOURCE_SL_METRICS = PROJECT_ROOT / "results" / "sl" / "metrics" / "F4" / "summary.csv"
SOURCE_SL_ADDITIONAL = (
    PROJECT_ROOT / "results" / "sl" / "metrics_postfreeze" / "F4" / "summary.csv"
)
SOURCE_SL_BLEND = PROJECT_ROOT / "results" / "sl" / "metrics" / "blend_summary.csv"
SOURCE_SL_BOOTSTRAP = (
    PROJECT_ROOT
    / "results"
    / "sl"
    / "bootstrap"
    / "bootstrap_validation_F4_20261202T093944Z.json"
)
SOURCE_RL_VALIDATION = PROJECT_ROOT / "results" / "rl" / "analysis" / "rl_validation"
SOURCE_RL_BY_SCENARIO = SOURCE_RL_VALIDATION / "final_by_scenario.csv"
# Paired validation files that identify the pair by directory name instead of
# dedicated columns; the mapping below is explicit so nothing is guessed.
RL_PAIRED_DIRS = {
    "dqn_s0_vs_s1": ("dqn_s0", "dqn_s1"),
    "dqn_s0_vs_double": ("dqn_s0", "double_dqn"),
    "s0_vs_ql": ("dqn_s0", "q_learning"),
}
# Additional RL validation comparisons.  The core five rows come from
# final_summary.csv; these variants were evaluated separately and are averaged
# here across their stored 20-cell evaluation files (one file for the
# deterministic longest-queue-first heuristic, three for learned agents).
RL_EXTENDED_DIRS = {
    "double_dqn_s0": PROJECT_ROOT / "results" / "rl" / "double_dqn_s0" / "double_dqn",
    "q_learning_s0": PROJECT_ROOT / "results" / "rl" / "q_learning_s0" / "q_learning",
    "sarsa": PROJECT_ROOT / "results" / "rl" / "sarsa",
    "reinforce": PROJECT_ROOT / "results" / "rl" / "reinforce",
    "longest_queue_first": PROJECT_ROOT / "results" / "rl" / "longest_queue_first",
    "hybrid_s2": PROJECT_ROOT / "results" / "rl" / "hybrid_eval" / "hybrid_dqn",
    "s0p_dqn": SOURCE_S0P_EVAL,
}
# Selection roles for the extra validation rows.  Only the S0P hybrid is the
# currently selected hybrid; the legacy S1P (formerly S2) row is retained as
# the previous hybrid's measured validation evidence.
RL_EXTENDED_STATUS = {
    "s0p_dqn": "selected_hybrid",
    "hybrid_s2": "previous_hybrid",
}
RL_METRIC_KEYS = (
    "mean_queue_total",
    "mean_waiting_total",
    "mean_travel_time_s",
    "throughput_veh_per_h",
    "total_reward",
)


def _copy(source: Path, target: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"Missing source artifact: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metrics(actual: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    error = prediction - actual
    total = float(np.sum((actual - actual.mean()) ** 2))
    residual = float(np.sum(error**2))
    non_zero = actual != 0
    return {
        "n": int(actual.size),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "r2": float(1.0 - residual / total) if total > 0 else None,
        "mape": (
            float(np.mean(np.abs(error[non_zero] / actual[non_zero])) * 100.0)
            if np.any(non_zero)
            else None
        ),
    }


def _copy_results() -> None:
    _archive_old_results()
    _copy(SOURCE_RESULTS / "final_summary.csv", SUMMARY_PATH)
    _copy(SOURCE_RESULTS / "final_paired.csv", PAIRED_PATH)


def _archive_old_results() -> None:
    """Preserve the pre-redesign result snapshot before copying the new one."""
    archive_dir = RESULTS_DIR / "before_state_redesign"
    archive_dir.mkdir(parents=True, exist_ok=True)
    current = {
        "final_summary.csv": SUMMARY_PATH,
        "final_paired.csv": PAIRED_PATH,
    }
    for name, asset_path in current.items():
        destination = archive_dir / name
        if destination.is_file():
            continue
        archived_source = SOURCE_ARCHIVED_RESULTS / name
        new_source = SOURCE_RESULTS / name
        if archived_source.is_file():
            source = archived_source
        elif asset_path.is_file() and not _same_bytes(asset_path, new_source):
            # No repository archive is available, but the current demo snapshot
            # is not the new result, so it is safe to archive it.
            source = asset_path
        else:
            raise FileNotFoundError(
                "Cannot preserve the pre-redesign demo results: no "
                f"{archived_source} and no distinct {asset_path}"
            )
        shutil.copy2(source, destination)


def _same_bytes(left: Path, right: Path) -> bool:
    return left.is_file() and right.is_file() and _sha256(left) == _sha256(right)


def _copy_checkpoints() -> None:
    _copy(SOURCE_RL_ONLY, CHECKPOINT_DIR / "rl_only" / "checkpoint.pt")
    target = CHECKPOINT_DIR / "hybrid_s0_predictions"
    _copy(SOURCE_HYBRID / "checkpoint.pt", target / "checkpoint.pt")
    _copy(SOURCE_HYBRID / "predictor.joblib", target / "predictor.joblib")
    _copy(SOURCE_XGBOOST, CHECKPOINT_DIR / "sl" / "xgboost" / "predictor.joblib")


def _build_forecast() -> None:
    if not SOURCE_TEST.is_file():
        raise FileNotFoundError(f"Missing test split: {SOURCE_TEST}")
    if not SOURCE_XGBOOST.is_file():
        raise FileNotFoundError(f"Missing frozen predictor: {SOURCE_XGBOOST}")

    predictor = Predictor.load(SOURCE_XGBOOST)
    test = pd.read_csv(SOURCE_TEST)
    required = {"run_id", "scenario", "seed", "simulation_time", "direction", "target_vehicle_count"}
    missing = required - set(test.columns)
    if missing:
        raise ValueError(f"Test split is missing columns: {sorted(missing)}")

    predictions = predictor.predict_array(test)
    actual = pd.to_numeric(test["target_vehicle_count"], errors="coerce").to_numpy(dtype=float)
    output = test.loc[:, ["run_id", "scenario", "seed", "simulation_time", "direction"]].copy()
    output["actual"] = actual
    output["prediction"] = predictions
    output["error"] = output["prediction"] - output["actual"]
    output = output.sort_values(
        ["run_id", "simulation_time", "direction"], kind="stable"
    ).reset_index(drop=True)
    FORECAST_DIR.mkdir(parents=True, exist_ok=True)
    output.to_csv(FORECAST_PREDICTIONS_PATH, index=False, float_format="%.6f")

    sample = output.sample(n=min(120, len(output)), random_state=42).copy()
    feature_names = list(predictor.feature_names)
    feature_rows = test.loc[sample.index, ["run_id", "scenario", "seed", "simulation_time", "direction", *feature_names]].copy()
    feature_rows["actual"] = sample["actual"].to_numpy()
    feature_rows["prediction"] = sample["prediction"].to_numpy()
    feature_rows = feature_rows.sort_values(
        ["run_id", "simulation_time", "direction"], kind="stable"
    ).reset_index(drop=True)
    feature_rows.to_csv(FORECAST_FEATURES_PATH, index=False, float_format="%.6f")

    metrics = _metrics(actual, predictions)
    metrics.update(
        {
            "model": "XGBoost",
            "feature_set": "F4",
            "feature_count": len(feature_names),
            "horizon_seconds": 300,
            "sample_seconds": 5,
            "split": "test",
            "source": "frozen models/sl/F4/xgboost/predictor.joblib",
        }
    )
    FORECAST_METRICS_PATH.write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )


def _latest(directory: Path, pattern: str) -> Path:
    candidates = sorted(directory.glob(pattern))
    if not candidates:
        raise FileNotFoundError(f"No {pattern!r} under {directory}")
    return candidates[-1]


def _build_sl_selection() -> pd.DataFrame:
    """Copy the frozen F4 validation comparison into one tidy snapshot."""
    rows: list[dict[str, Any]] = []
    main = pd.read_csv(SOURCE_SL_METRICS)
    for record in main.to_dict("records"):
        tuned = bool(record["tuned"])
        selected = record["model"] == "xgboost" and tuned
        rows.append(
            {
                "model": record["model"],
                "feature_set": record["feature_set"],
                "variant": "tuned" if tuned else "untuned",
                "val_mae": float(record["val_mae"]),
                "val_rmse": float(record["val_rmse"]),
                "val_r2": float(record["val_r2"]),
                "status": "selected" if selected else "validation_only",
                "paired_mae_diff_vs_selected": None,
                "paired_ci_low": None,
                "paired_ci_high": None,
                "source": SOURCE_SL_METRICS.relative_to(PROJECT_ROOT).as_posix(),
            }
        )

    additional = pd.read_csv(SOURCE_SL_ADDITIONAL)
    for record in additional.to_dict("records"):
        rows.append(
            {
                "model": record["model"],
                "feature_set": record["feature_set"],
                "variant": "untuned (additional comparison)",
                "val_mae": float(record["val_mae"]),
                "val_rmse": float(record["val_rmse"]),
                "val_r2": float(record["val_r2"]),
                "status": "validation_only",
                "paired_mae_diff_vs_selected": None,
                "paired_ci_low": None,
                "paired_ci_high": None,
                "source": SOURCE_SL_ADDITIONAL.relative_to(PROJECT_ROOT).as_posix(),
            }
        )

    bootstrap = json.loads(SOURCE_SL_BOOTSTRAP.read_text(encoding="utf-8"))
    blends = pd.read_csv(SOURCE_SL_BLEND)
    for record in blends.to_dict("records"):
        weights = json.loads(record["weights"])
        variant = (
            "equal-weight (0.5/0.5)"
            if weights == [0.5, 0.5]
            else f"weighted ({weights[0]:g} HGB / {weights[1]:g} XGB)"
        )
        paired = bootstrap["paired_differences"].get(record["model"], {})
        point = float(paired.get("point", {}).get("mae", float("nan")))
        ci = paired.get("ci95", {}).get("mae", [float("nan"), float("nan")])
        rows.append(
            {
                "model": record["model"],
                "feature_set": record["feature_set"],
                "variant": variant,
                "val_mae": float(record["mae"]),
                "val_rmse": float(record["rmse"]),
                "val_r2": float(record["r2"]),
                "status": "blend_not_selected",
                "paired_mae_diff_vs_selected": point,
                "paired_ci_low": float(ci[0]),
                "paired_ci_high": float(ci[1]),
                "source": SOURCE_SL_BLEND.relative_to(PROJECT_ROOT).as_posix(),
            }
        )
    return pd.DataFrame(rows)


def _eval_metric_means(directory: Path) -> dict[str, float]:
    """Average one metric mean across all stored 20-cell evaluation files."""
    paths = sorted(directory.rglob("eval_*.json"))
    if not paths:
        raise FileNotFoundError(f"No eval_*.json under {directory}")
    values: dict[str, list[float]] = {key: [] for key in RL_METRIC_KEYS}
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        metrics = payload["metrics"]
        for key in RL_METRIC_KEYS:
            values[key].append(float(metrics[key]["mean"]))
    return {key: sum(items) / len(items) for key, items in values.items()}


def _build_rl_selection() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Copy the frozen 20-cell RL validation comparison (seeds 42-45)."""
    summary_source = SOURCE_RL_VALIDATION / "final_summary.csv"
    summary = pd.read_csv(summary_source)
    status = {
        "dqn_s0": "selected_rl_only",
        "fixed": "reference",
        "q_learning": "validation_only",
        "dqn_s1": "validation_only",
        "double_dqn": "validation_only",
    }
    rows: list[dict[str, Any]] = []
    for record in summary.to_dict("records"):
        controller = str(record["controller"])
        rows.append(
            {
                "controller": controller,
                "mean_queue_total": float(record["mean_queue_total_mean"]),
                "mean_waiting_total": float(record["mean_waiting_total_mean"]),
                "mean_travel_time_s": float(record["mean_travel_time_s_mean"]),
                "throughput_veh_per_h": float(record["throughput_veh_per_h_mean"]),
                "total_reward": float(record["total_reward_mean"]),
                "status": status.get(controller, "validation_only"),
                "source": summary_source.relative_to(PROJECT_ROOT).as_posix(),
            }
        )
    for controller, directory in RL_EXTENDED_DIRS.items():
        means = _eval_metric_means(directory)
        rows.append(
            {
                "controller": controller,
                "mean_queue_total": means["mean_queue_total"],
                "mean_waiting_total": means["mean_waiting_total"],
                "mean_travel_time_s": means["mean_travel_time_s"],
                "throughput_veh_per_h": means["throughput_veh_per_h"],
                "total_reward": means["total_reward"],
                "status": RL_EXTENDED_STATUS.get(controller, "validation_only"),
                "source": directory.relative_to(PROJECT_ROOT).as_posix(),
            }
        )
    selection = pd.DataFrame(rows)

    paired_rows: list[dict[str, Any]] = []
    paired_source = SOURCE_RL_VALIDATION / "final_paired.csv"
    paired = pd.read_csv(paired_source)
    for record in paired.loc[paired["scope"] == "all"].to_dict("records"):
        paired_rows.append(
            {
                "controller": record["controller"],
                "reference": record["reference"],
                "metric": record["metric"],
                "n_cells": int(record["n_cells"]),
                "mean_diff": float(record["mean_diff"]),
                "ci_low": float(record["ci_low"]),
                "ci_high": float(record["ci_high"]),
                "a_better_cells": int(record["a_better_cells"]),
                "wilcoxon_p": float(record["wilcoxon_p"]),
                "source": paired_source.relative_to(PROJECT_ROOT).as_posix(),
            }
        )
    for directory, (controller, reference) in RL_PAIRED_DIRS.items():
        path = _latest(SOURCE_RL_VALIDATION / "paired" / directory, "paired_*.csv")
        frame = pd.read_csv(path)
        for record in frame.loc[frame["scope"] == "all"].to_dict("records"):
            paired_rows.append(
                {
                    "controller": controller,
                    "reference": reference,
                    "metric": record["metric"],
                    "n_cells": int(record["n_cells"]),
                    "mean_diff": float(record["mean_diff"]),
                    "ci_low": float(record["ci_low"]),
                    "ci_high": float(record["ci_high"]),
                    "a_better_cells": int(record["a_better_cells"]),
                    "wilcoxon_p": float(record["wilcoxon_p"]),
                    "source": path.relative_to(PROJECT_ROOT).as_posix(),
                }
            )
    by_scenario_source = SOURCE_RL_BY_SCENARIO
    by_scenario = pd.read_csv(by_scenario_source)
    by_scenario_rows: list[dict[str, Any]] = []
    for record in by_scenario.to_dict("records"):
        by_scenario_rows.append(
            {
                "controller": record["controller"],
                "scenario": record["scenario"],
                "mean_queue_total": float(record["mean_queue_total_mean"]),
                "mean_waiting_total": float(record["mean_waiting_total_mean"]),
                "mean_travel_time_s": float(record["mean_travel_time_s_mean"]),
                "throughput_veh_per_h": float(record["throughput_veh_per_h_mean"]),
                "source": by_scenario_source.relative_to(PROJECT_ROOT).as_posix(),
            }
        )
    return selection, pd.DataFrame(paired_rows), pd.DataFrame(by_scenario_rows)


def _build_model_selection() -> None:
    for source in (
        SOURCE_SL_METRICS,
        SOURCE_SL_ADDITIONAL,
        SOURCE_SL_BLEND,
        SOURCE_SL_BOOTSTRAP,
        SOURCE_RL_VALIDATION / "final_summary.csv",
        SOURCE_RL_VALIDATION / "final_paired.csv",
        SOURCE_RL_BY_SCENARIO,
    ):
        if not source.is_file():
            raise FileNotFoundError(f"Missing frozen selection source: {source}")
    for directory in RL_EXTENDED_DIRS.values():
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing RL evaluation directory: {directory}")
    MODEL_SELECTION_DIR.mkdir(parents=True, exist_ok=True)
    sl = _build_sl_selection()
    rl, rl_paired, rl_by_scenario = _build_rl_selection()
    # Full precision: these are measured validation values, including tiny
    # Wilcoxon p-values that must not be rounded away.
    sl.to_csv(SL_SELECTION_PATH, index=False)
    rl.to_csv(RL_SELECTION_PATH, index=False)
    rl_paired.to_csv(RL_SELECTION_PAIRED_PATH, index=False)
    rl_by_scenario.to_csv(RL_SELECTION_BY_SCENARIO_PATH, index=False)


def _source_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001 - manifest remains useful outside git
        return "unknown"


def _write_manifest() -> None:
    files: list[dict[str, Any]] = []
    for path in sorted(ASSETS_DIR.rglob("*")):
        if not path.is_file() or path == MANIFEST_PATH:
            continue
        files.append(
            {
                "path": path.relative_to(ASSETS_DIR).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_commit": _source_commit(),
        "demo_seeds": list(DEMO_SEEDS),
        "reserved_seeds": [6000, 6001, 6002, 6003, 7000, 7001, 7002, 7003],
        "official_held_out_seeds": [7000, 7001, 7002, 7003],
        "archived_result_snapshot": "results/before_state_redesign",
        "note": (
            "Curated demo snapshots. Forecast predictions and official result "
            "tables are frozen; demo live/replay episodes are illustrative and "
            "are not held-out results. The official result uses held-out seeds "
            "7000-7003; the earlier 6000-6003 S1P/S2 snapshot is archived under "
            "results/before_state_redesign as pre-redesign evidence only. "
            "Model-selection snapshots are frozen validation comparisons (SL: F4 "
            "validation split; RL: 20 validation cells, seeds 42-45); they are "
            "not official held-out results."
        ),
        "model_selection_sources": [
            SOURCE_SL_METRICS.relative_to(PROJECT_ROOT).as_posix(),
            SOURCE_SL_ADDITIONAL.relative_to(PROJECT_ROOT).as_posix(),
            SOURCE_SL_BLEND.relative_to(PROJECT_ROOT).as_posix(),
            SOURCE_SL_BOOTSTRAP.relative_to(PROJECT_ROOT).as_posix(),
            (SOURCE_RL_VALIDATION / "final_summary.csv").relative_to(PROJECT_ROOT).as_posix(),
            (SOURCE_RL_VALIDATION / "final_paired.csv").relative_to(PROJECT_ROOT).as_posix(),
            SOURCE_RL_BY_SCENARIO.relative_to(PROJECT_ROOT).as_posix(),
            *(
                directory.relative_to(PROJECT_ROOT).as_posix()
                for directory in RL_EXTENDED_DIRS.values()
            ),
            *(
                (SOURCE_RL_VALIDATION / "paired" / directory).relative_to(PROJECT_ROOT).as_posix()
                for directory in RL_PAIRED_DIRS
            ),
        ],
        "files": files,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--selection-only",
        action="store_true",
        help=(
            "Only refresh demo/assets/model_selection/ from frozen validation "
            "outputs and rewrite the manifest; leave every other frozen asset "
            "byte-identical."
        ),
    )
    args = parser.parse_args(argv)
    if args.selection_only:
        _build_model_selection()
        _write_manifest()
        print(f"Wrote model-selection snapshots under {MODEL_SELECTION_DIR}")
        return 0
    if not SOURCE_RESULTS.is_dir():
        raise SystemExit(f"Missing final results directory: {SOURCE_RESULTS}")
    _copy_results()
    _copy_checkpoints()
    _build_forecast()
    _build_model_selection()
    _write_manifest()
    print(f"Wrote demo assets under {ASSETS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
