"""Automated F0--F4 feature-set ablation (PLAN section 7.9).

Runs the controlled feature-set ablation described in the plan: the same
model with the same frozen hyperparameters is trained on every feature set,
scored on the chronological validation split, and written to one
consolidated table. ``train_models`` is reused so feature construction,
train-only preprocessing and metrics stay identical to the main SL
pipeline; only the feature set changes between rows.

The test split is never touched. Feature selection is a model-selection
decision, so it must be made on validation data only. The single permitted
test evaluation is performed by ``experiments.run_all`` after the choice is
frozen.

Usage:
    python -m src.analysis.feature_ablation
    python -m src.analysis.feature_ablation --models hist_gradient_boosting persistence
    python -m src.analysis.feature_ablation --feature-sets F0 F1 F2
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from src.preprocessing.features import feature_columns, load_sl_config
from src.supervised.train import train_models

DEFAULT_FEATURE_SETS = ("F0", "F1", "F2", "F3", "F4")
DEFAULT_MODELS = ("hist_gradient_boosting", "persistence")
DEFAULT_OUTPUT = Path("results/sl/ablation")


def run_feature_ablation(
    config: dict[str, Any],
    feature_sets: Sequence[str] = DEFAULT_FEATURE_SETS,
    models: Sequence[str] = DEFAULT_MODELS,
    seed: int = 42,
    output_dir: Path = DEFAULT_OUTPUT,
    tune: bool = False,
) -> pd.DataFrame:
    """Train every model on every feature set and return the ablation table.

    All rows share the frozen chronological splits and the same seed. Tuning
    is disabled by default because the ablation isolates the effect of the
    feature set, not of the hyperparameters: every row must use the same
    fitted configuration.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    for feature_set in feature_sets:
        records.extend(
            train_models(
                config=config,
                feature_set=feature_set,
                model_names=list(models),
                seed=seed,
                tune=tune,
                output_dir=output_dir / "metrics",
                save_dir=None,
                save=False,
            )
        )

    counts = {name: len(feature_columns(name)) for name in feature_sets}
    rows = [
        {
            "feature_set": record["feature_set"],
            "n_features": counts[record["feature_set"]],
            "model": record["model"],
            "val_mae": record["validation"]["mae"],
            "val_rmse": record["validation"]["rmse"],
            "val_r2": record["validation"]["r2"],
            "val_mape": record["validation"]["mape"],
            "fit_seconds": record["fit_seconds"],
            "seed": record["seed"],
        }
        for record in records
    ]
    table = pd.DataFrame(rows)
    order = {name: index for index, name in enumerate(feature_sets)}
    table["_feature_order"] = table["feature_set"].map(order)
    table = table.sort_values(["_feature_order", "model"]).drop(
        columns="_feature_order"
    )

    # Incremental effect of each feature block, per model.
    deltas: list[dict[str, Any]] = []
    for model_name, group in table.groupby("model", sort=False):
        group = group.sort_values("feature_set", key=lambda s: s.map(order))
        baseline = group.iloc[0]
        previous: float | None = None
        for _, row in group.iterrows():
            deltas.append(
                {
                    "model": model_name,
                    "feature_set": row["feature_set"],
                    "val_mae": row["val_mae"],
                    "delta_mae_vs_previous": (
                        None if previous is None else row["val_mae"] - previous
                    ),
                    "delta_mae_vs_first": row["val_mae"] - baseline["val_mae"],
                    "delta_mae_pct_vs_first": (
                        (row["val_mae"] - baseline["val_mae"]) / baseline["val_mae"] * 100
                    ),
                }
            )
            previous = float(row["val_mae"])
    delta_table = pd.DataFrame(deltas)
    table = table.merge(
        delta_table[
            [
                "model",
                "feature_set",
                "delta_mae_vs_previous",
                "delta_mae_vs_first",
                "delta_mae_pct_vs_first",
            ]
        ],
        on=["model", "feature_set"],
        how="left",
    )

    table.round(6).to_csv(output_dir / "feature_ablation.csv", index=False)
    delta_table.round(6).to_csv(
        output_dir / "feature_ablation_deltas.csv", index=False
    )
    (output_dir / "feature_ablation.md").write_text(
        _render_markdown(table, delta_table, feature_sets), encoding="utf-8"
    )
    _plot(table, feature_sets, output_dir / "feature_ablation.png")
    (output_dir / "feature_ablation.json").write_text(
        json.dumps(
            {
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "feature_sets": list(feature_sets),
                "models": list(models),
                "seed": seed,
                "tune": tune,
                "split": "validation",
                "note": "Test split not used; ablation supports model selection.",
                "rows": table.round(6).to_dict(orient="records"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return table


def _render_markdown(
    table: pd.DataFrame, delta_table: pd.DataFrame, feature_sets: Sequence[str]
) -> str:
    models = list(dict.fromkeys(table["model"]))
    lines: list[str] = [
        "# F0--F4 feature-set ablation",
        "",
        "Controlled ablation on the frozen chronological validation split: the",
        "same model and hyperparameters are trained on each feature set. The",
        "test split was not used.",
        "",
    ]
    for metric, label in (
        ("val_mae", "Validation MAE"),
        ("val_rmse", "Validation RMSE"),
        ("val_r2", "Validation R²"),
    ):
        pivot = table.pivot(index="feature_set", columns="model", values=metric)
        pivot = pivot.reindex(list(feature_sets))
        header = "| Feature set | " + " | ".join(models) + " |"
        divider = "|---|" + "---|" * len(models)
        lines.extend([f"## {label}", "", header, divider])
        for feature_set, row in pivot.iterrows():
            cells = []
            for model_name in models:
                value = row.get(model_name)
                cells.append("" if pd.isna(value) else f"{value:.4f}")
            lines.append(f"| {feature_set} | " + " | ".join(cells) + " |")
        lines.append("")

    lines.extend(
        [
            "## Incremental effect (MAE)",
            "",
            "| Model | Feature set | MAE | Δ vs previous | Δ vs first | Δ % vs first |",
            "|---|---|---|---|---|---|",
        ]
    )
    for _, row in delta_table.iterrows():
        previous = row["delta_mae_vs_previous"]
        lines.append(
            "| {model} | {feature_set} | {mae:.4f} | {prev} | {first:+.4f} | "
            "{pct:+.2f}% |".format(
                model=row["model"],
                feature_set=row["feature_set"],
                mae=row["val_mae"],
                prev="—" if pd.isna(previous) else f"{previous:+.4f}",
                first=row["delta_mae_vs_first"],
                pct=row["delta_mae_pct_vs_first"],
            )
        )
    lines.append("")
    return "\n".join(lines)


def _plot(
    table: pd.DataFrame, feature_sets: Sequence[str], path: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(dict.fromkeys(table["model"]))
    pivot = table.pivot(index="feature_set", columns="model", values="val_mae")
    pivot = pivot.reindex(list(feature_sets))
    positions = range(len(pivot.index))
    width = 0.8 / max(len(models), 1)

    figure, axis = plt.subplots(figsize=(8, 4.5), dpi=150)
    for offset, model_name in enumerate(models):
        axis.bar(
            [p + offset * width for p in positions],
            pivot[model_name].to_numpy(),
            width=width,
            label=model_name,
        )
    axis.set_xticks([p + width * (len(models) - 1) / 2 for p in positions])
    axis.set_xticklabels(pivot.index)
    axis.set_xlabel("Feature set")
    axis.set_ylabel("Validation MAE (vehicles)")
    axis.set_title("F0–F4 feature-set ablation")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/sl.yaml"))
    parser.add_argument("--feature-sets", nargs="+", default=list(DEFAULT_FEATURE_SETS))
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--tune",
        action="store_true",
        help="tune each feature set separately (off by default: not a controlled ablation)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_sl_config(args.config)
    table = run_feature_ablation(
        config=config,
        feature_sets=args.feature_sets,
        models=args.models,
        seed=args.seed,
        output_dir=args.output_dir,
        tune=args.tune,
    )
    print("\nFeature-set ablation (validation MAE)")
    print(
        table.pivot(index="feature_set", columns="model", values="val_mae")
        .reindex(args.feature_sets)
        .round(4)
        .to_string()
    )
    print(f"\nWritten to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
