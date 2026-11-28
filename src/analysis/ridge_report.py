"""Lane A: breakdown, uncertainty and coefficients for the Ridge candidate.

Fills the reporting rules of contract_v1.md section 2.5 that the shared SL
harness does not cover:

* validation metrics per direction, per scenario and per scenario x direction,
  for Ridge and the persistence baseline;
* run-level bootstrap 95% confidence intervals (whole runs are resampled, never
  rows, because rows inside a run are autocorrelated), including the paired
  Ridge-minus-persistence MAE difference;
* standardised Ridge coefficients for the interpretability section.

Validation split only; the test split is never loaded into a metric.

Usage:
    python -m src.analysis.ridge_report
    python -m src.analysis.ridge_report --feature-set F1 --resamples 2000 --seed 42
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.metrics import regression_metrics
from src.supervised import fit_named_predictor, load_splits
from src.utils import set_global_seed

GROUPINGS: dict[str, list[str]] = {
    "direction": ["direction"],
    "scenario": ["scenario"],
    "scenario_direction": ["scenario", "direction"],
}


def grouped_metrics(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Regression metrics per group for every ``pred_<model>`` column."""
    models = [column.removeprefix("pred_") for column in frame if column.startswith("pred_")]
    rows: list[dict[str, Any]] = []
    for group, part in frame.groupby(keys, sort=True):
        labels = group if isinstance(group, tuple) else (group,)
        for model in models:
            metrics = regression_metrics(part["y"], part[f"pred_{model}"])
            rows.append({**dict(zip(keys, labels)), "model": model, "n": len(part), **metrics})
    return pd.DataFrame(rows)


def run_bootstrap(
    frame: pd.DataFrame,
    resamples: int,
    seed: int,
    run_column: str = "run_id",
) -> pd.DataFrame:
    """Percentile 95% CIs from resampling whole runs with replacement.

    ``frame`` needs ``y``, ``pred_ridge`` and ``pred_persistence`` columns. The
    paired ``mae_diff`` (Ridge minus persistence) is computed on the same
    resample, so its interval reflects the head-to-head comparison.
    """
    if resamples <= 0:
        raise ValueError("resamples must be positive")
    runs = frame[run_column].unique()
    by_run = {run: part for run, part in frame.groupby(run_column)}
    rng = np.random.default_rng(seed)
    records: list[dict[str, float]] = []
    for _ in range(resamples):
        sample = pd.concat([by_run[run] for run in rng.choice(runs, size=len(runs), replace=True)])
        ridge = regression_metrics(sample["y"], sample["pred_ridge"])
        persistence = regression_metrics(sample["y"], sample["pred_persistence"])
        records.append(
            {
                "ridge_mae": ridge["mae"],
                "ridge_rmse": ridge["rmse"],
                "ridge_r2": ridge["r2"],
                "persistence_mae": persistence["mae"],
                "mae_diff": ridge["mae"] - persistence["mae"],
            }
        )
    draws = pd.DataFrame(records)
    point_ridge = regression_metrics(frame["y"], frame["pred_ridge"])
    point_persistence = regression_metrics(frame["y"], frame["pred_persistence"])
    point = {
        "ridge_mae": point_ridge["mae"],
        "ridge_rmse": point_ridge["rmse"],
        "ridge_r2": point_ridge["r2"],
        "persistence_mae": point_persistence["mae"],
        "mae_diff": point_ridge["mae"] - point_persistence["mae"],
    }
    return pd.DataFrame(
        [
            {
                "statistic": name,
                "point": point[name],
                "ci_low": float(np.nanpercentile(draws[name], 2.5)),
                "ci_high": float(np.nanpercentile(draws[name], 97.5)),
            }
            for name in draws.columns
        ]
    )


def ridge_coefficients(predictor: Any) -> pd.DataFrame:
    """Standardised coefficients, largest magnitude first."""
    pipeline = predictor.pipeline
    names = pipeline.named_steps["preprocessor"].get_feature_names_out(list(predictor.feature_names))
    coef = np.asarray(pipeline.named_steps["model"].coef_, dtype=float).reshape(-1)
    table = pd.DataFrame({"feature": names, "coefficient": coef})
    table["abs_coefficient"] = table["coefficient"].abs()
    return table.sort_values("abs_coefficient", ascending=False, ignore_index=True)


def build_report(feature_set: str, resamples: int, seed: int) -> dict[str, Any]:
    set_global_seed(seed)
    splits = load_splits(feature_set=feature_set)
    train, validation = splits["train"], splits["validation"]

    ridge = fit_named_predictor("ridge", train.X, train.y, metadata={"feature_set": feature_set})
    persistence = fit_named_predictor("persistence", train.X, train.y)

    frame = validation.frame[["run_id", "scenario", "direction"]].copy()
    frame["y"] = validation.y.to_numpy()
    frame["pred_ridge"] = ridge.predict_array(validation.X)
    frame["pred_persistence"] = persistence.predict_array(validation.X)

    return {
        "overall": grouped_metrics(frame.assign(split="validation"), ["split"]),
        **{name: grouped_metrics(frame, keys) for name, keys in GROUPINGS.items()},
        "bootstrap": run_bootstrap(frame, resamples=resamples, seed=seed),
        "coefficients": ridge_coefficients(ridge),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-set", default="F4")
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("results/sl/ridge_report"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = build_report(args.feature_set, args.resamples, args.seed)
    out_dir = Path(args.output_dir) / args.feature_set
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in report.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)

    summary = {
        "feature_set": args.feature_set,
        "split": "validation",
        "resamples": args.resamples,
        "seed": args.seed,
        "bootstrap": report["bootstrap"].to_dict(orient="records"),
        "top_coefficients": report["coefficients"].head(10)[["feature", "coefficient"]].to_dict(orient="records"),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    pd.set_option("display.width", 140)
    columns = ["model", "n", "mae", "rmse", "r2"]
    for name in ("overall", "direction", "scenario"):
        table = report[name]
        keys = [column for column in table.columns if column not in ("model", "n", "mae", "rmse", "r2", "mape")]
        print(f"\n== {name} ({args.feature_set}, validation)")
        print(table[keys + columns].round(3).to_string(index=False))
    print(f"\n== run-level bootstrap 95% CI ({args.resamples} resamples of 20 runs)")
    print(report["bootstrap"].round(3).to_string(index=False))
    print("\n== top 10 standardised Ridge coefficients")
    print(report["coefficients"].head(10)[["feature", "coefficient"]].round(3).to_string(index=False))
    print(f"\nWrote {len(report)} tables and summary.json to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
