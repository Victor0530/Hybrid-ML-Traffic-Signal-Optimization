"""Tests for the supervised validation diagnostics helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor

from src.analysis.sl_diagnostics import (
    importance_table,
    load_predictors,
    partial_dependence_table,
    top_features,
)
from src.supervised.pipeline import build_model_pipeline
from src.supervised.predictor import Predictor


def test_importance_table_ranks_features() -> None:
    table = importance_table(
        "model",
        ["a", "b", "c"],
        [0.5, 2.0, 1.0],
        [0.1, 0.2, 0.3],
    )

    assert table["feature"].tolist() == ["b", "c", "a"]
    assert table["rank"].tolist() == [1, 2, 3]
    assert table["importance_std"].tolist() == [0.2, 0.3, 0.1]


def test_top_features_respects_limit_and_model() -> None:
    table = importance_table(
        "model",
        ["a", "b", "c"],
        [0.5, 2.0, 1.0],
    )
    assert top_features(table, "model", 2) == ["b", "c"]
    assert top_features(table, "other", 2) == []


def test_importance_table_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError):
        importance_table("model", ["a", "b"], [1.0])


def test_load_predictors_reports_missing(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="Missing saved predictors"):
        load_predictors(["missing"], "F4", tmp_path)


def test_partial_dependence_table_with_pipeline() -> None:
    rng = np.random.default_rng(42)
    X = pd.DataFrame(
        {
            "a": rng.normal(size=80),
            "b": rng.normal(size=80),
        }
    )
    y = pd.Series(2.0 * X["a"] - X["b"] + rng.normal(scale=0.1, size=80))
    pipeline = build_model_pipeline(
        RandomForestRegressor(n_estimators=5, random_state=42)
    )
    pipeline.fit(X, y)
    predictor = Predictor(pipeline, tuple(X.columns))

    table = partial_dependence_table(
        "rf",
        predictor,
        X,
        ["a"],
        grid_resolution=5,
    )

    assert table["model"].unique().tolist() == ["rf"]
    assert table["feature"].unique().tolist() == ["a"]
    assert len(table) == 5
    assert {"average", "ice_p10", "ice_p50", "ice_p90"} <= set(table.columns)
