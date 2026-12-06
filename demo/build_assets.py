"""Freeze the small artifacts the Streamlit demo needs.

This script copies the official result tables and selected checkpoints into
``demo/assets`` and derives the forecast view's test predictions from the frozen
XGBoost/F4 model.  It does not retrain or reselect any model, and it never uses
a reserved held-out seed for a demo run.

Usage:
    python -m demo.build_assets
"""

from __future__ import annotations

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
    PAIRED_PATH,
    PROJECT_ROOT,
    SUMMARY_PATH,
)
from src.supervised.predictor import Predictor

SOURCE_RESULTS = PROJECT_ROOT / "results" / "final"
SOURCE_TEST = PROJECT_ROOT / "data" / "processed" / "splits" / "test.csv"
SOURCE_XGBOOST = PROJECT_ROOT / "models" / "sl" / "F4" / "xgboost" / "predictor.joblib"
SOURCE_RL_ONLY = PROJECT_ROOT / "models" / "rl" / "final_rl_only" / "checkpoint.pt"
SOURCE_HYBRID = (
    PROJECT_ROOT
    / "models"
    / "rl"
    / "hybrid"
    / "hybrid_dqn"
    / "medium_seed1042"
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
    _copy(SOURCE_RESULTS / "final_summary.csv", SUMMARY_PATH)
    _copy(SOURCE_RESULTS / "final_paired.csv", PAIRED_PATH)


def _copy_checkpoints() -> None:
    _copy(SOURCE_RL_ONLY, CHECKPOINT_DIR / "rl_only" / "checkpoint.pt")
    _copy(SOURCE_HYBRID / "checkpoint.pt", CHECKPOINT_DIR / "hybrid" / "checkpoint.pt")
    _copy(
        SOURCE_HYBRID / "predictor.joblib",
        CHECKPOINT_DIR / "hybrid" / "predictor.joblib",
    )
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
        "reserved_seeds": [6000, 6001, 6002, 6003],
        "note": (
            "Curated demo snapshots. Forecast predictions and official result "
            "tables are frozen; demo live/replay episodes are illustrative and "
            "are not held-out results."
        ),
        "files": files,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    if not SOURCE_RESULTS.is_dir():
        raise SystemExit(f"Missing final results directory: {SOURCE_RESULTS}")
    _copy_results()
    _copy_checkpoints()
    _build_forecast()
    _write_manifest()
    print(f"Wrote demo assets under {ASSETS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
