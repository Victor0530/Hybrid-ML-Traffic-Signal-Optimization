"""Compare exhaustive grid search with seeded randomised search (PLAN 7.5).

Reads the metrics records written by ``src.supervised.train`` for a grid run
and a randomised run of the same model and feature set, and writes one
comparison table. Both records come from the frozen train/validation splits;
the test split is not involved, because the comparison is a model-selection
diagnostic.

Usage:
    python -m src.analysis.search_comparison
    python -m src.analysis.search_comparison --models hist_gradient_boosting
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

DEFAULT_MODELS = ("hist_gradient_boosting", "random_forest")


def _load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing metrics record: {path}. Run the corresponding "
            "`python -m src.supervised.train ... --tune` command first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def compare_search(
    grid_dir: Path,
    random_dir: Path,
    feature_set: str = "F4",
    models: Sequence[str] = DEFAULT_MODELS,
    output_dir: Path = Path("results/sl/tuning_random"),
) -> pd.DataFrame:
    """Build the grid-versus-random comparison table from saved records."""
    rows: list[dict[str, Any]] = []
    for model in models:
        grid = _load(Path(grid_dir) / feature_set / f"{model}.json")
        randomised = _load(Path(random_dir) / feature_set / f"{model}.json")
        grid_metrics = grid["validation"]
        random_metrics = randomised["validation"]
        rows.append(
            {
                "model": model,
                "feature_set": feature_set,
                "grid_mae": grid_metrics["mae"],
                "random_mae": random_metrics["mae"],
                "delta_mae": random_metrics["mae"] - grid_metrics["mae"],
                "delta_mae_pct": (
                    (random_metrics["mae"] - grid_metrics["mae"])
                    / grid_metrics["mae"]
                    * 100
                ),
                "grid_rmse": grid_metrics["rmse"],
                "random_rmse": random_metrics["rmse"],
                "grid_r2": grid_metrics["r2"],
                "random_r2": random_metrics["r2"],
                "grid_fit_seconds": grid["fit_seconds"],
                "random_fit_seconds": randomised["fit_seconds"],
                "random_n_iter": randomised.get("n_iter"),
                "grid_best_params": json.dumps(grid.get("best_params"), sort_keys=True),
                "random_best_params": json.dumps(
                    randomised.get("best_params"), sort_keys=True
                ),
            }
        )

    table = pd.DataFrame(rows)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table.round(6).to_csv(output_dir / "search_comparison.csv", index=False)
    (output_dir / "search_comparison.md").write_text(
        _render_markdown(table), encoding="utf-8"
    )
    return table


def _render_markdown(table: pd.DataFrame) -> str:
    lines = [
        "# Grid versus randomised search",
        "",
        "Both runs use the frozen chronological train/validation splits; the",
        "test split is not used. Negative ΔMAE means randomised search was",
        "better.",
        "",
        "| Model | Grid MAE | Random MAE | ΔMAE | Δ% | Grid fit (s) | Random fit (s) | Random draws |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, row in table.iterrows():
        lines.append(
            "| {model} | {grid:.4f} | {random:.4f} | {delta:+.4f} | "
            "{pct:+.2f}% | {gfit:.1f} | {rfit:.1f} | {draws} |".format(
                model=row["model"],
                grid=row["grid_mae"],
                random=row["random_mae"],
                delta=row["delta_mae"],
                pct=row["delta_mae_pct"],
                gfit=row["grid_fit_seconds"],
                rfit=row["random_fit_seconds"],
                draws=row["random_n_iter"],
            )
        )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-dir", type=Path, default=Path("results/sl/tuning"))
    parser.add_argument(
        "--random-dir", type=Path, default=Path("results/sl/tuning_random")
    )
    parser.add_argument("--feature-set", default="F4")
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/sl/tuning_random")
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    table = compare_search(
        grid_dir=args.grid_dir,
        random_dir=args.random_dir,
        feature_set=args.feature_set,
        models=args.models,
        output_dir=args.output_dir,
    )
    print(table.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
