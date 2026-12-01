"""Tests for the tuning-search and feature-ablation utilities.

These tests are hermetic: they exercise the distribution parser and the
grid-versus-random table builder with synthetic records, so they need neither
the processed dataset nor SUMO.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.analysis.search_comparison import compare_search
from src.supervised.train import _parse_distribution, _random_space_for


def test_parse_distribution_passes_lists_through() -> None:
    values = ["a", "b", None]
    assert _parse_distribution(values) is values


def test_parse_distribution_draws_inside_documented_bounds() -> None:
    integer = _parse_distribution("randint(2, 4)")
    draws = {int(integer.rvs(random_state=seed)) for seed in range(200)}
    assert draws == {2, 3, 4}  # inclusive upper bound

    continuous = _parse_distribution("loguniform(0.01, 1.0)")
    samples = [float(continuous.rvs(random_state=seed)) for seed in range(200)]
    assert min(samples) >= 0.01
    assert max(samples) <= 1.0

    bounded = _parse_distribution("uniform(0.5, 0.9)")
    samples = [float(bounded.rvs(random_state=seed)) for seed in range(200)]
    assert min(samples) >= 0.5
    assert max(samples) <= 0.9


def test_parse_distribution_rejects_unknown_specs() -> None:
    with pytest.raises(ValueError):
        _parse_distribution("beta(1, 2)")
    with pytest.raises(ValueError):
        _parse_distribution("loguniform(1, 2")


def test_random_space_is_prefixed_for_pipeline_estimators() -> None:
    config = {"models": {"demo": {"random_search": {"alpha": "loguniform(0.1, 1.0)"}}}}
    space = _random_space_for("demo", config)
    assert set(space) == {"model__alpha"}


def test_random_space_is_empty_without_a_block() -> None:
    assert _random_space_for("demo", {"models": {"demo": {}}}) == {}


def _record(mae: float, rmse: float, r2: float, fit: float, **extra) -> dict:
    return {
        "validation": {"mae": mae, "rmse": rmse, "r2": r2},
        "fit_seconds": fit,
        **extra,
    }


def test_compare_search_builds_the_table_from_saved_records(tmp_path: Path) -> None:
    grid_dir = tmp_path / "grid" / "F4"
    random_dir = tmp_path / "rand" / "F4"
    grid_dir.mkdir(parents=True)
    random_dir.mkdir(parents=True)
    (grid_dir / "demo.json").write_text(
        json.dumps(_record(2.0, 3.0, 0.90, 10.0, best_params={"a": 1})),
        encoding="utf-8",
    )
    (random_dir / "demo.json").write_text(
        json.dumps(
            _record(2.5, 3.1, 0.80, 20.0, n_iter=30, best_params={"a": 2})
        ),
        encoding="utf-8",
    )

    table = compare_search(
        grid_dir=tmp_path / "grid",
        random_dir=tmp_path / "rand",
        feature_set="F4",
        models=["demo"],
        output_dir=tmp_path / "out",
    )
    assert table.loc[0, "delta_mae"] == pytest.approx(0.5)
    assert table.loc[0, "delta_mae_pct"] == pytest.approx(25.0)
    assert table.loc[0, "random_n_iter"] == 30
    assert (tmp_path / "out" / "search_comparison.csv").is_file()
    markdown = (tmp_path / "out" / "search_comparison.md").read_text(encoding="utf-8")
    assert "demo" in markdown
    assert "+0.5000" in markdown
