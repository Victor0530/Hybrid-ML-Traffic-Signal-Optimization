"""Validation diagnostics for the supervised traffic-count models.

Covers diagnostic analyses that are not part of the shared training harness:

* prediction-error analysis by direction, scenario, demand level, time block
  and traffic condition, including worst individual errors;
* feature importance (permutation importance and, where available, impurity
  importance) and partial-dependence / ICE summaries;
* cross-distribution robustness: refit a model on a subset of training
  scenarios and score every validation scenario.

Only the train and validation splits are used. The test split is never loaded
or scored.

Usage:
    python -m src.analysis.sl_diagnostics --feature-set F4
    python -m src.analysis.sl_diagnostics --feature-set F4 \
        --models hist_gradient_boosting random_forest --n-repeats 5
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import (
    PartialDependenceDisplay,
    partial_dependence,
    permutation_importance,
)

from src.analysis.ridge_report import grouped_metrics
from src.analysis.ridge_robustness import (
    CONTEXT_COLUMNS,
    SCENARIOS,
    SHIFT_EXPERIMENTS,
    add_conditions,
    residual_summary,
    worst_errors,
)
from src.evaluation.metrics import regression_metrics
from src.preprocessing.features import load_sl_config
from src.supervised.data import load_splits
from src.supervised.predictor import Predictor, fit_named_predictor
from src.utils import set_global_seed

DEFAULT_MODELS = ("hist_gradient_boosting", "random_forest")


def predictor_path(model: str, feature_set: str, predictor_dir: Path) -> Path:
    return predictor_dir / feature_set / model / "predictor.joblib"


def load_predictors(
    models: Iterable[str],
    feature_set: str,
    predictor_dir: Path,
) -> dict[str, Predictor]:
    predictors: dict[str, Predictor] = {}
    missing: list[Path] = []
    for model in models:
        path = predictor_path(model, feature_set, predictor_dir)
        if not path.exists():
            missing.append(path)
            continue
        predictors[model] = Predictor.load(path)
    if missing:
        raise FileNotFoundError(
            "Missing saved predictors:\n  "
            + "\n  ".join(str(path) for path in missing)
            + "\nTrain them first with src.supervised.train."
        )
    return predictors


def importance_table(
    model: str,
    features: Iterable[str],
    importance_mean: Iterable[float],
    importance_std: Iterable[float] | None = None,
) -> pd.DataFrame:
    """Build a ranked importance table from permutation or impurity values."""
    names = list(features)
    means = np.asarray(list(importance_mean), dtype=float)
    if len(names) != len(means):
        raise ValueError("features and importance values must have equal length")
    if importance_std is None:
        stds = np.zeros_like(means)
    else:
        stds = np.asarray(list(importance_std), dtype=float)
        if len(stds) != len(means):
            raise ValueError("importance_mean and importance_std must have equal length")
    table = pd.DataFrame(
        {
            "model": model,
            "feature": names,
            "importance_mean": means,
            "importance_std": stds,
        }
    )
    table["rank"] = table["importance_mean"].rank(ascending=False, method="min").astype(int)
    return table.sort_values(["rank", "feature"], ignore_index=True)


def top_features(table: pd.DataFrame, model: str, limit: int) -> list[str]:
    """Return the highest-ranked features for one model."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    subset = table.loc[table["model"] == model].sort_values("rank")
    return subset["feature"].head(limit).tolist()


def permutation_importance_table(
    model_name: str,
    predictor: Predictor,
    X: pd.DataFrame,
    y: pd.Series,
    n_repeats: int,
    seed: int,
) -> pd.DataFrame:
    """Permutation importance on validation rows using MAE as the score."""
    result = permutation_importance(
        predictor.pipeline,
        X,
        y,
        scoring="neg_mean_absolute_error",
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=1,
    )
    return importance_table(
        model_name,
        X.columns,
        result.importances_mean,
        result.importances_std,
    )


def impurity_importance_table(model_name: str, predictor: Predictor) -> pd.DataFrame:
    """Impurity importance for tree models, when the estimator exposes it."""
    model = predictor.pipeline.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        return pd.DataFrame()

    values = np.asarray(model.feature_importances_, dtype=float)
    names: list[str] = list(predictor.feature_names)
    if len(values) != len(names):
        try:
            names = list(
                predictor.pipeline.named_steps["preprocessor"].get_feature_names_out(
                    predictor.feature_names
                )
            )
        except Exception:
            return pd.DataFrame()
    if len(values) != len(names):
        return pd.DataFrame()
    return importance_table(model_name, names, values)


def partial_dependence_table(
    model_name: str,
    predictor: Predictor,
    X: pd.DataFrame,
    features: Iterable[str],
    grid_resolution: int = 20,
) -> pd.DataFrame:
    """Average partial dependence plus ICE quantiles for selected features."""
    # sklearn's partial_dependence rejects integer columns because they would
    # be implicitly rounded; the model pipeline consumes floats anyway.
    X = X.astype(float)
    rows: list[dict[str, Any]] = []
    for feature in features:
        if feature not in X.columns:
            raise ValueError(f"Unknown feature {feature!r}")
        feature_index = X.columns.get_loc(feature)
        result = partial_dependence(
            predictor.pipeline,
            X,
            [feature_index],
            kind="both",
            grid_resolution=grid_resolution,
            method="brute",
        )
        grid = np.asarray(result["grid_values"][0], dtype=float)
        average = np.asarray(result["average"][0], dtype=float)
        individual = np.asarray(result["individual"])
        if individual.ndim == 3:
            individual = individual[..., 0]
        quantiles = np.nanpercentile(individual, [10, 50, 90], axis=0)
        for index, value in enumerate(grid):
            rows.append(
                {
                    "model": model_name,
                    "feature": feature,
                    "grid_value": float(value),
                    "average": float(average[index]),
                    "ice_p10": float(quantiles[0, index]),
                    "ice_p50": float(quantiles[1, index]),
                    "ice_p90": float(quantiles[2, index]),
                }
            )
    return pd.DataFrame(rows)


def plot_partial_dependence(
    model_name: str,
    predictor: Predictor,
    X: pd.DataFrame,
    features: list[str],
    output_path: Path,
    seed: int,
) -> None:
    """Save a partial-dependence + ICE plot for the selected features."""
    if not features:
        return
    X = X.astype(float)
    feature_indices = [X.columns.get_loc(feature) for feature in features]
    display = PartialDependenceDisplay.from_estimator(
        predictor.pipeline,
        X,
        feature_indices,
        feature_names=list(X.columns),
        kind="both",
        subsample=min(200, len(X)),
        grid_resolution=20,
        random_state=seed,
    )
    display.figure_.suptitle(f"{model_name}: partial dependence and ICE")
    # Five panels in a 2x3 grid need more height and row padding: the default
    # layout lets the top-row x labels collide with the bottom row.
    display.figure_.set_size_inches(10.5, 7.2)
    display.figure_.tight_layout(h_pad=2.8, w_pad=1.4)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    display.figure_.savefig(output_path, dpi=150)
    plt.close(display.figure_)


def cross_distribution(
    splits: dict[str, Any],
    feature_set: str,
    models: Iterable[str],
    config: dict[str, Any],
    seed: int,
) -> pd.DataFrame:
    """Refit each model on scenario subsets and score every validation scenario."""
    train, validation = splits["train"], splits["validation"]
    rows: list[dict[str, Any]] = []
    for model_name in models:
        params = (config.get("models", {}).get(model_name, {}) or {}).get("params", {})
        for experiment, scenarios in SHIFT_EXPERIMENTS.items():
            mask = train.frame["scenario"].isin(scenarios).to_numpy()
            predictor = fit_named_predictor(
                model_name,
                train.X.loc[mask],
                train.y.loc[mask],
                params=params or None,
                metadata={"feature_set": feature_set, "experiment": experiment},
            )
            predictions = predictor.predict_array(validation.X)
            for scenario in SCENARIOS:
                target = (validation.frame["scenario"] == scenario).to_numpy()
                metrics = regression_metrics(
                    validation.y.to_numpy()[target],
                    predictions[target],
                )
                rows.append(
                    {
                        "model": model_name,
                        "experiment": experiment,
                        "train_scenarios": "+".join(scenarios),
                        "eval_scenario": scenario,
                        "in_training": scenario in scenarios,
                        "n_train": int(mask.sum()),
                        **metrics,
                    }
                )
    table = pd.DataFrame(rows)
    reference = table.loc[table["experiment"] == "all"][
        ["model", "eval_scenario", "mae"]
    ].rename(columns={"mae": "mae_reference"})
    table = table.merge(reference, on=["model", "eval_scenario"], how="left")
    table["mae_increase"] = table["mae"] - table["mae_reference"]
    table["mae_increase_pct"] = 100 * table["mae_increase"] / table["mae_reference"]
    return table


def build_diagnostics(
    feature_set: str,
    models: tuple[str, ...],
    seed: int,
    config_path: Path,
    predictor_dir: Path,
    n_repeats: int,
    max_features: int,
    max_importance_rows: int,
    max_ice_rows: int,
    skip_cross_distribution: bool,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any], dict[str, list[str]]]:
    set_global_seed(seed)
    config = load_sl_config(config_path)
    splits = load_splits(config, feature_set)
    predictors = load_predictors(models, feature_set, predictor_dir)
    validation = splits["validation"]

    frame = validation.frame[
        [column for column in CONTEXT_COLUMNS if column in validation.frame]
    ].copy()
    frame["y"] = validation.y.to_numpy()
    for model_name, predictor in predictors.items():
        frame[f"pred_{model_name}"] = predictor.predict_array(validation.X)
    frame = add_conditions(frame)

    tables: dict[str, pd.DataFrame] = {
        "metrics_by_direction": grouped_metrics(frame, ["direction"]),
        "metrics_by_scenario": grouped_metrics(frame, ["scenario"]),
        "metrics_by_scenario_direction": grouped_metrics(
            frame, ["scenario", "direction"]
        ),
        "residual_scenario_direction": residual_summary(
            frame, ["scenario", "direction"]
        ),
        "residual_demand_level": residual_summary(frame, ["demand_level"]),
        "residual_time_block": residual_summary(frame, ["scenario", "time_block"]),
        "residual_condition": residual_summary(frame, ["condition"]),
    }

    worst = []
    for model_name in models:
        table = worst_errors(frame, model=model_name, n=25)
        table.insert(0, "model", model_name)
        worst.append(table)
    tables["worst_errors"] = pd.concat(worst, ignore_index=True)

    importance_rows: list[pd.DataFrame] = []
    impurity_rows: list[pd.DataFrame] = []
    dependence_rows: list[pd.DataFrame] = []
    plots: dict[str, list[str]] = {}

    importance_sample = validation.X.sample(
        n=min(max_importance_rows, len(validation.X)),
        random_state=seed,
    )
    importance_target = validation.y.loc[importance_sample.index]
    ice_sample = validation.X.sample(
        n=min(max_ice_rows, len(validation.X)),
        random_state=seed,
    )

    for model_name, predictor in predictors.items():
        importance = permutation_importance_table(
            model_name,
            predictor,
            importance_sample,
            importance_target,
            n_repeats=n_repeats,
            seed=seed,
        )
        importance_rows.append(importance)
        top = top_features(importance, model_name, max_features)
        plots[model_name] = top

        impurity = impurity_importance_table(model_name, predictor)
        if not impurity.empty:
            impurity_rows.append(impurity)

        dependence = partial_dependence_table(
            model_name,
            predictor,
            ice_sample,
            top,
        )
        if not dependence.empty:
            dependence_rows.append(dependence)

    tables["permutation_importance"] = pd.concat(
        importance_rows, ignore_index=True
    )
    if impurity_rows:
        tables["impurity_importance"] = pd.concat(impurity_rows, ignore_index=True)
    if dependence_rows:
        tables["partial_dependence"] = pd.concat(dependence_rows, ignore_index=True)

    if not skip_cross_distribution:
        tables["cross_distribution"] = cross_distribution(
            splits,
            feature_set,
            models,
            config,
            seed,
        )

    summary = {
        "feature_set": feature_set,
        "models": list(models),
        "split": "validation",
        "seed": seed,
        "n_validation_rows": int(len(validation.X)),
        "n_importance_rows": int(len(importance_sample)),
        "n_ice_rows": int(len(ice_sample)),
        "n_repeats": n_repeats,
        "top_features": plots,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return tables, summary, plots


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/sl.yaml"))
    parser.add_argument("--feature-set", default="F4")
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--max-features", type=int, default=5)
    parser.add_argument("--max-importance-rows", type=int, default=2000)
    parser.add_argument("--max-ice-rows", type=int, default=500)
    parser.add_argument("--predictor-dir", type=Path, default=Path("models/sl"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/sl/diagnostics"))
    parser.add_argument("--skip-cross-distribution", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tables, summary, plots = build_diagnostics(
        feature_set=args.feature_set,
        models=tuple(args.models),
        seed=args.seed,
        config_path=args.config,
        predictor_dir=args.predictor_dir,
        n_repeats=args.n_repeats,
        max_features=args.max_features,
        max_importance_rows=args.max_importance_rows,
        max_ice_rows=args.max_ice_rows,
        skip_cross_distribution=args.skip_cross_distribution,
    )

    out_dir = Path(args.output_dir) / args.feature_set
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)

    plots_dir = out_dir / "plots"
    predictors = load_predictors(tuple(args.models), args.feature_set, args.predictor_dir)
    validation = load_splits(load_sl_config(args.config), args.feature_set)["validation"]
    ice_sample = validation.X.sample(
        n=min(args.max_ice_rows, len(validation.X)),
        random_state=args.seed,
    )
    for model_name, features in plots.items():
        plot_partial_dependence(
            model_name,
            predictors[model_name],
            ice_sample,
            features,
            plots_dir / f"partial_dependence_{model_name}.png",
            args.seed,
        )

    with (out_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    pd.set_option("display.width", 160)
    print(f"\n== permutation importance ({args.feature_set}, validation)")
    importance = tables["permutation_importance"]
    print(
        importance.loc[importance["rank"] <= args.max_features]
        .round(4)
        .to_string(index=False)
    )
    if "cross_distribution" in tables:
        shift = tables["cross_distribution"]
        print("\n== cross-distribution MAE (rows: model/training subset)")
        pivot = shift.pivot_table(
            index=["model", "experiment"],
            columns="eval_scenario",
            values="mae",
        )
        print(pivot[list(SCENARIOS)].round(3).to_string())
    print(f"\nWrote {len(tables)} tables and summary.json to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
