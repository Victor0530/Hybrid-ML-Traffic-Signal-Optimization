"""Simple validation-time blends of tuned supervised predictors."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from src.evaluation.metrics import regression_metrics
from src.preprocessing.features import load_sl_config
from src.supervised.blending import AveragingPipeline, make_blend_predictor
from src.supervised.data import load_splits
from src.supervised.evaluate import grouped_regression_metrics
from src.supervised.predictor import Predictor

DEFAULT_MODELS = ("hist_gradient_boosting", "random_forest")


def load_predictors(
    model_names: Sequence[str],
    feature_set: str,
    predictor_dir: Path = Path("models/sl"),
) -> list[Predictor]:
    """Load saved component predictors for one feature set."""

    predictors = []
    for model_name in model_names:
        path = Path(predictor_dir) / feature_set / model_name / "predictor.joblib"
        if not path.is_file():
            raise FileNotFoundError(f"missing predictor: {path}")
        predictors.append(Predictor.load(path))
    return predictors


def select_blend_weights(
    predictors: Sequence[Predictor],
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    steps: int = 11,
) -> tuple[tuple[float, float], float]:
    """Grid-search a two-model validation blend weight on MAE."""

    if len(predictors) != 2:
        raise ValueError("weight search currently supports exactly two predictors")
    if steps < 2:
        raise ValueError("steps must be at least 2")
    if any(predictor.feature_names != predictors[0].feature_names for predictor in predictors):
        raise ValueError("all blend components must use the same feature columns")

    truth = np.asarray(y, dtype=float)
    predictions = np.vstack(
        [predictor.predict_array(X) for predictor in predictors]
    )

    best_weights = (1.0, 0.0)
    best_mae = float("inf")
    for index in range(steps):
        first = index / (steps - 1)
        weights = (first, 1.0 - first)
        blended = np.average(predictions, axis=0, weights=weights)
        mae = float(np.mean(np.abs(blended - truth)))
        if mae < best_mae:
            best_weights = weights
            best_mae = mae
    return best_weights, best_mae


def evaluate_blend(
    predictor: Predictor,
    config: dict,
    feature_set: str,
    model_name: str,
    split: str = "validation",
    seed: int = 42,
    output_dir: Path = Path("results/sl/metrics"),
    extra: dict | None = None,
) -> dict:
    """Score a blend on one split and write a normal SL metric record."""

    splits = load_splits(config, feature_set)
    if split not in splits:
        raise ValueError(f"unknown split: {split}")
    data = splits[split]

    truth = data.y.to_numpy(dtype=float)
    predictions = predictor.predict_array(data.X)
    record = {
        "model": model_name,
        "feature_set": feature_set,
        "split": split,
        "seed": seed,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "n_rows": int(len(truth)),
        "metrics": regression_metrics(truth, predictions),
        "by_direction": grouped_regression_metrics(
            data.frame, truth, predictions, "direction"
        ),
        "by_scenario": grouped_regression_metrics(
            data.frame, truth, predictions, "scenario"
        ),
    }
    if extra:
        record.update(extra)

    path = Path(output_dir) / feature_set / f"{model_name}_{split}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def append_blend_summary(record: dict, output_dir: Path) -> Path:
    """Append or replace one blend row in a small summary CSV."""

    path = Path(output_dir) / "blend_summary.csv"
    row = {
        "model": record["model"],
        "feature_set": record["feature_set"],
        "split": record["split"],
        "seed": record["seed"],
        "mae": record["metrics"]["mae"],
        "rmse": record["metrics"]["rmse"],
        "r2": record["metrics"]["r2"],
        "mape": record["metrics"]["mape"],
        "weights": json.dumps(record.get("weights")),
        "components": json.dumps(record.get("components")),
    }
    frame = pd.DataFrame([row])
    if path.exists():
        frame = pd.concat([pd.read_csv(path), frame], ignore_index=True)
        frame = frame.drop_duplicates(
            subset=["model", "feature_set", "split"], keep="last"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Blend two tuned supervised predictors on validation data."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/sl.yaml"))
    parser.add_argument("--feature-set", default="F4")
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--name", default=None)
    parser.add_argument("--weights", nargs="+", type=float, default=None)
    parser.add_argument("--optimize-weights", action="store_true")
    parser.add_argument("--weight-steps", type=int, default=11)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/sl/metrics")
    )
    parser.add_argument("--save-dir", type=Path, default=Path("models/sl"))
    parser.add_argument("--no-save", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.weights is not None and args.optimize_weights:
        raise SystemExit("--weights and --optimize-weights are mutually exclusive")

    config = load_sl_config(args.config)
    predictors = load_predictors(args.models, args.feature_set, args.save_dir)
    weights = args.weights

    if args.optimize_weights:
        validation = load_splits(config, args.feature_set)["validation"]
        weights, best_mae = select_blend_weights(
            predictors, validation.X, validation.y, args.weight_steps
        )
        print(
            f"best validation weights: "
            f"{weights[0]:.3f}/{weights[1]:.3f} (MAE {best_mae:.4f})"
        )

    name = args.name or "blend_" + "_".join(args.models)
    blend = make_blend_predictor(
        predictors,
        weights,
        metadata={
            "model": name,
            "feature_set": args.feature_set,
            "seed": args.seed,
            "models": list(args.models),
        },
    )

    save_path = None
    if not args.no_save:
        save_path = Path(args.save_dir) / args.feature_set / name / "predictor.joblib"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        blend.save(save_path)

    record = evaluate_blend(
        blend,
        config,
        args.feature_set,
        name,
        split="validation",
        seed=args.seed,
        output_dir=args.output_dir,
        extra={
            "components": list(args.models),
            "weights": list(blend.pipeline.weights),
            "predictor_path": str(save_path) if save_path else None,
        },
    )
    summary_path = append_blend_summary(record, args.output_dir)
    metrics = record["metrics"]
    print(
        f"{name}: validation MAE {metrics['mae']:.4f}, "
        f"RMSE {metrics['rmse']:.4f}, R2 {metrics['r2']:.4f}"
    )
    print(f"wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
