"""Run-level paired bootstrap for supervised traffic-count forecasts."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from src.preprocessing.features import load_sl_config
from src.supervised.data import load_splits
from src.supervised.predictor import Predictor

METRICS = ("mae", "rmse", "r2", "mape")


def _metric_values(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    truth = np.asarray(y_true, dtype=float)
    prediction = np.asarray(y_pred, dtype=float)
    if truth.ndim != 1 or prediction.ndim != 1:
        raise ValueError("truth and prediction must be one-dimensional")
    if len(truth) != len(prediction):
        raise ValueError("truth and prediction must have the same length")
    if len(truth) == 0:
        raise ValueError("cannot score an empty array")
    if not np.all(np.isfinite(truth)) or not np.all(np.isfinite(prediction)):
        raise ValueError("truth and prediction must be finite")

    error = prediction - truth
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(np.square(error))))
    ss_res = float(np.sum(np.square(error)))
    ss_tot = float(np.sum(np.square(truth - truth.mean())))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else float("nan")

    nonzero = truth != 0.0
    mape = (
        float(100.0 * np.mean(np.abs(error[nonzero] / truth[nonzero])))
        if np.any(nonzero)
        else float("nan")
    )
    return {"mae": mae, "rmse": rmse, "r2": r2, "mape": mape}


def _run_indices(run_ids: np.ndarray) -> list[np.ndarray]:
    values = np.asarray(run_ids)
    unique = np.unique(values)
    if len(unique) < 2:
        raise ValueError("run-level bootstrap needs at least two runs")
    return [np.flatnonzero(values == value) for value in unique]


def bootstrap_analysis(
    y_true: np.ndarray,
    predictions: Mapping[str, np.ndarray],
    run_ids: np.ndarray,
    reference: str | None = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Bootstrap complete runs and report paired model differences."""

    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    truth = np.asarray(y_true, dtype=float)
    runs = np.asarray(run_ids)
    if len(truth) != len(runs):
        raise ValueError("run_ids must match the number of observations")
    if not predictions:
        raise ValueError("at least one model is required")

    prepared = {
        name: np.asarray(values, dtype=float)
        for name, values in predictions.items()
    }
    predictions = prepared
    for name, values in predictions.items():
        if values.ndim != 1 or len(values) != len(truth):
            raise ValueError(
                f"predictions for {name!r} must have the same length"
            )

    if reference is None:
        reference = (
            "hist_gradient_boosting"
            if "hist_gradient_boosting" in predictions
            else next(iter(predictions))
        )
    if reference not in predictions:
        raise ValueError(f"reference model {reference!r} is not in predictions")

    run_groups = _run_indices(runs)
    n_runs = len(run_groups)
    point = {
        name: _metric_values(truth, values)
        for name, values in predictions.items()
    }

    rng = np.random.default_rng(seed)
    samples = {
        name: {metric: [] for metric in METRICS} for name in predictions
    }
    paired_samples = {
        name: {metric: [] for metric in METRICS}
        for name in predictions
        if name != reference
    }

    for _ in range(n_boot):
        chosen = rng.integers(0, n_runs, size=n_runs)
        indices = np.concatenate([run_groups[index] for index in chosen])
        current = {
            name: _metric_values(truth[indices], values[indices])
            for name, values in predictions.items()
        }
        for name, values in current.items():
            for metric in METRICS:
                samples[name][metric].append(values[metric])
        for name, values in current.items():
            if name == reference:
                continue
            for metric in METRICS:
                paired_samples[name][metric].append(
                    values[metric] - current[reference][metric]
                )

    models = {}
    for name, values in point.items():
        intervals = {}
        for metric in METRICS:
            sample = np.asarray(samples[name][metric], dtype=float)
            if np.any(np.isfinite(sample)):
                low, high = np.nanpercentile(sample, [2.5, 97.5])
                intervals[metric] = [float(low), float(high)]
            else:
                intervals[metric] = [float("nan"), float("nan")]
        models[name] = {"point": values, "ci95": intervals}

    paired = {}
    for name, values in point.items():
        if name == reference:
            continue
        intervals = {}
        for metric in METRICS:
            sample = np.asarray(paired_samples[name][metric], dtype=float)
            if np.any(np.isfinite(sample)):
                low, high = np.nanpercentile(sample, [2.5, 97.5])
                intervals[metric] = [float(low), float(high)]
            else:
                intervals[metric] = [float("nan"), float("nan")]
        paired[name] = {
            "reference": reference,
            "point": {
                metric: values[metric] - point[reference][metric]
                for metric in METRICS
            },
            "ci95": intervals,
        }

    return {
        "n_runs": n_runs,
        "n_boot": n_boot,
        "seed": seed,
        "reference": reference,
        "models": models,
        "paired_differences": paired,
    }


def discover_predictors(
    feature_set: str, predictor_dir: Path = Path("models/sl")
) -> list[str]:
    root = Path(predictor_dir) / feature_set
    if not root.is_dir():
        return []
    return sorted(path.parent.name for path in root.glob("*/predictor.joblib"))


def load_predictions(
    model_names: Sequence[str],
    feature_set: str,
    X: pd.DataFrame,
    predictor_dir: Path = Path("models/sl"),
) -> dict[str, np.ndarray]:
    predictions = {}
    for model_name in model_names:
        path = Path(predictor_dir) / feature_set / model_name / "predictor.joblib"
        if not path.is_file():
            raise FileNotFoundError(f"missing predictor: {path}")
        predictions[model_name] = Predictor.load(path).predict_array(X)
    return predictions


def write_outputs(result: dict, output_dir: Path, prefix: str) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{prefix}.json"
    json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    rows = []
    for model_name, payload in result["models"].items():
        for metric in METRICS:
            rows.append(
                {
                    "model": model_name,
                    "metric": metric,
                    "point": payload["point"][metric],
                    "ci_low": payload["ci95"][metric][0],
                    "ci_high": payload["ci95"][metric][1],
                }
            )
    for model_name, payload in result["paired_differences"].items():
        label = f"{model_name} - {payload['reference']}"
        for metric in METRICS:
            rows.append(
                {
                    "model": label,
                    "metric": metric,
                    "point": payload["point"][metric],
                    "ci_low": payload["ci95"][metric][0],
                    "ci_high": payload["ci95"][metric][1],
                }
            )
    csv_path = output_dir / f"{prefix}.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return json_path, csv_path


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run-level paired bootstrap for SL forecasts."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/sl.yaml"))
    parser.add_argument("--feature-set", default="F4")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument(
        "--split",
        choices=("train", "validation", "test"),
        default="validation",
    )
    parser.add_argument("--reference", default=None)
    parser.add_argument("--predictor-dir", type=Path, default=Path("models/sl"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/sl/bootstrap")
    )
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--allow-test-split",
        action="store_true",
        help="required to bootstrap the test split; use only after model selection",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    config = load_sl_config(args.config)
    splits = load_splits(config, args.feature_set)
    if args.split not in splits:
        raise SystemExit(f"unknown split: {args.split}")
    data = splits[args.split]
    if "run_id" not in data.frame.columns:
        raise SystemExit("dataset has no run_id column for run-level bootstrap")

    models = args.models or discover_predictors(
        args.feature_set, args.predictor_dir
    )
    if not models:
        raise SystemExit(
            f"no saved predictors under {args.predictor_dir / args.feature_set}"
        )
    if args.split == "test":
        if not args.allow_test_split:
            raise SystemExit(
                "Refusing to bootstrap the test split without "
                "--allow-test-split; the contract permits one test evaluation, "
                "after model selection."
            )
        print("NOTICE: test split requested and explicitly allowed.")

    predictions = load_predictions(
        models, args.feature_set, data.X, args.predictor_dir
    )
    result = bootstrap_analysis(
        data.y.to_numpy(dtype=float),
        predictions,
        data.frame["run_id"].to_numpy(),
        reference=args.reference,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    result.update(
        {
            "feature_set": args.feature_set,
            "split": args.split,
            "model_names": models,
            "n_rows": int(len(data.y)),
            "run_column": "run_id",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    prefix = f"bootstrap_{args.split}_{args.feature_set}_{timestamp}"
    json_path, csv_path = write_outputs(result, args.output_dir, prefix)

    print(
        f"run-level bootstrap: {result['n_runs']} runs, "
        f"{result['n_boot']} resamples"
    )
    for model_name, payload in result["models"].items():
        point = payload["point"]
        interval = payload["ci95"]
        print(
            f"{model_name:28s} MAE {point['mae']:.4f} "
            f"[{interval['mae'][0]:.4f}, {interval['mae'][1]:.4f}]  "
            f"RMSE {point['rmse']:.4f} "
            f"[{interval['rmse'][0]:.4f}, {interval['rmse'][1]:.4f}]"
        )
    for model_name, payload in result["paired_differences"].items():
        point = payload["point"]
        interval = payload["ci95"]
        print(
            f"{model_name} - {payload['reference']}: "
            f"MAE diff {point['mae']:+.4f} "
            f"[{interval['mae'][0]:+.4f}, {interval['mae'][1]:+.4f}]"
        )
    print(f"wrote {json_path}")
    print(f"wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
