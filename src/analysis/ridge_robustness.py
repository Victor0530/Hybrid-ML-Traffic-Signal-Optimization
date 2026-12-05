"""Ridge prediction-error analysis and cross-distribution robustness.

Covers two analyses the shared harness and ``ridge_report`` do not:

* **Section 7.8 error analysis** (validation split): signed residuals
  (``prediction - truth``) for Ridge and persistence by scenario x direction,
  by demand level, by time inside the validation window and by traffic
  condition (empty approach, saturated approach, sudden 5-minute change),
  plus residual quantiles and the worst individual errors.
* **Section 7.11 cross-distribution robustness**: Ridge is refitted on the
  *train* rows of a subset of scenarios (preprocessing refitted on that
  subset only) and scored on the *validation* rows of every scenario. The
  degradation is the MAE increase against the in-distribution reference that
  is trained on all five scenarios.

Only the train and validation splits are used; the test split is never
scored.

Usage:
    python -m src.analysis.ridge_robustness --feature-set F4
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

SCENARIOS = ("low", "medium", "high", "uneven", "changing")

# Training subsets for cross-distribution robustness; "all" is the in-distribution reference.
SHIFT_EXPERIMENTS: dict[str, tuple[str, ...]] = {
    "all": SCENARIOS,
    "low_medium": ("low", "medium"),
    "high_uneven_changing": ("high", "uneven", "changing"),
    **{f"without_{held}": tuple(s for s in SCENARIOS if s != held) for held in SCENARIOS},
}

DEMAND_BINS = [-0.5, 0.5, 5.5, 15.5, 30.5, np.inf]
DEMAND_LABELS = ["0", "1-5", "6-15", "16-30", ">30"]

CONTEXT_COLUMNS = ["run_id", "scenario", "direction", "simulation_time", "vehicle_count", "queue_length"]


def residual_summary(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Signed-error statistics per group for every ``pred_<model>`` column."""
    models = [column.removeprefix("pred_") for column in frame if column.startswith("pred_")]
    rows: list[dict[str, Any]] = []
    for group, part in frame.groupby(keys, sort=True, observed=True):
        labels = group if isinstance(group, tuple) else (group,)
        for model in models:
            residual = part[f"pred_{model}"] - part["y"]
            rows.append(
                {
                    **dict(zip(keys, labels)),
                    "model": model,
                    "n": len(part),
                    "mae": float(residual.abs().mean()),
                    "bias": float(residual.mean()),
                    "over_share": float((residual > 0).mean()),
                    "under_share": float((residual < 0).mean()),
                    "p05": float(residual.quantile(0.05)),
                    "median": float(residual.median()),
                    "p95": float(residual.quantile(0.95)),
                    "max_abs": float(residual.abs().max()),
                }
            )
    return pd.DataFrame(rows)


def add_conditions(frame: pd.DataFrame, saturation_quantile: float = 0.9) -> pd.DataFrame:
    """Label each row with demand level, time block and traffic condition.

    * ``demand_level``: bin of the true future count;
    * ``time_block``: 5-minute block of ``simulation_time``;
    * ``condition``: ``empty`` (no vehicle on the approach now), ``saturated``
      (queue at or above the ``saturation_quantile`` of the frame),
      ``sudden_change`` (true count moves by more than 10 vehicles over the
      horizon) or ``normal``. The first matching label wins in that order of
      priority: sudden_change, saturated, empty.
    """
    out = frame.copy()
    out["demand_level"] = pd.cut(out["y"], DEMAND_BINS, labels=DEMAND_LABELS)
    out["time_block"] = (out["simulation_time"] // 300 * 300).astype(int)
    saturated_at = float(out["queue_length"].quantile(saturation_quantile))
    change = (out["y"] - out["vehicle_count"]).abs()
    condition = np.full(len(out), "normal", dtype=object)
    condition[(out["vehicle_count"] == 0).to_numpy()] = "empty"
    condition[(out["queue_length"] >= max(saturated_at, 1.0)).to_numpy()] = "saturated"
    condition[(change > 10).to_numpy()] = "sudden_change"
    out["condition"] = condition
    return out


def worst_errors(frame: pd.DataFrame, model: str = "ridge", n: int = 25) -> pd.DataFrame:
    residual = frame[f"pred_{model}"] - frame["y"]
    order = residual.abs().sort_values(ascending=False).index[:n]
    columns = [column for column in CONTEXT_COLUMNS if column in frame] + ["y", f"pred_{model}"]
    table = frame.loc[order, columns].copy()
    table["residual"] = residual.loc[order]
    return table.reset_index(drop=True)


def cross_distribution(splits: dict[str, Any], feature_set: str) -> pd.DataFrame:
    """Train Ridge on scenario subsets, score every validation scenario."""
    train, validation = splits["train"], splits["validation"]
    rows: list[dict[str, Any]] = []
    for experiment, scenarios in SHIFT_EXPERIMENTS.items():
        mask = train.frame["scenario"].isin(scenarios).to_numpy()
        predictor = fit_named_predictor(
            "ridge", train.X.loc[mask], train.y.loc[mask], metadata={"feature_set": feature_set}
        )
        predictions = predictor.predict_array(validation.X)
        for scenario in SCENARIOS:
            target = (validation.frame["scenario"] == scenario).to_numpy()
            metrics = regression_metrics(validation.y.to_numpy()[target], predictions[target])
            rows.append(
                {
                    "experiment": experiment,
                    "train_scenarios": "+".join(scenarios),
                    "eval_scenario": scenario,
                    "in_training": scenario in scenarios,
                    "n_train": int(mask.sum()),
                    **metrics,
                }
            )
    table = pd.DataFrame(rows)
    reference = table.loc[table["experiment"] == "all"].set_index("eval_scenario")
    table["mae_reference"] = table["eval_scenario"].map(reference["mae"])
    table["mae_increase"] = table["mae"] - table["mae_reference"]
    table["mae_increase_pct"] = 100 * table["mae_increase"] / table["mae_reference"]
    return table


def build(feature_set: str, seed: int) -> dict[str, pd.DataFrame]:
    set_global_seed(seed)
    splits = load_splits(feature_set=feature_set)
    train, validation = splits["train"], splits["validation"]
    ridge = fit_named_predictor("ridge", train.X, train.y, metadata={"feature_set": feature_set})
    persistence = fit_named_predictor("persistence", train.X, train.y)

    frame = validation.frame[[c for c in CONTEXT_COLUMNS if c in validation.frame]].copy()
    frame["y"] = validation.y.to_numpy()
    frame["pred_ridge"] = ridge.predict_array(validation.X)
    frame["pred_persistence"] = persistence.predict_array(validation.X)
    frame = add_conditions(frame)

    return {
        "residual_scenario_direction": residual_summary(frame, ["scenario", "direction"]),
        "residual_demand_level": residual_summary(frame, ["demand_level"]),
        "residual_time_block": residual_summary(frame, ["scenario", "time_block"]),
        "residual_condition": residual_summary(frame, ["condition"]),
        "worst_errors": worst_errors(frame),
        "cross_distribution": cross_distribution(splits, feature_set),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-set", default="F4")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("results/sl/ridge_robustness"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tables = build(args.feature_set, args.seed)
    out_dir = Path(args.output_dir) / args.feature_set
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)
    with (out_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "feature_set": args.feature_set,
                "split": "validation",
                "seed": args.seed,
                "tables": sorted(tables),
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            },
            handle,
            indent=2,
        )

    pd.set_option("display.width", 160)
    show = ["model", "n", "mae", "bias", "over_share", "p05", "p95", "max_abs"]
    for name in ("residual_condition", "residual_demand_level"):
        table = tables[name]
        keys = [c for c in table.columns if c not in show + ["under_share", "median"]]
        print(f"\n== {name}")
        print(table[keys + show].round(3).to_string(index=False))
    shift = tables["cross_distribution"]
    print("\n== cross-distribution Ridge MAE (rows: training subset, columns: validation scenario)")
    print(shift.pivot(index="experiment", columns="eval_scenario", values="mae")[list(SCENARIOS)].round(3).to_string())
    print(f"\nWrote {len(tables)} tables to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
