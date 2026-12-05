"""Runtime contract tests for the frozen SL predictor used by the hybrid agent.

The hybrid wrapper rebuilds the F4 feature frame itself, so a predictor saved
with another feature set, another column order, another prediction horizon or
another sampling interval would silently receive meaningless inputs. These
tests pin the fail-fast checks in ``HybridDQNAgent._validate_predictor``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("traci")

from src.preprocessing.features import feature_columns
from src.reinforcement.hybrid import (
    FEATURE_SET,
    PREDICTION_HORIZON,
    SAMPLE_SECONDS,
    HybridDQNAgent,
)
from src.supervised.predictor import Predictor


class _ZeroPipeline:
    """Stand-in estimator: predictions are irrelevant to the contract tests."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.zeros(len(X), dtype=float)


def _write_predictor(
    directory: Path,
    *,
    feature_names: tuple[str, ...] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    contract = {
        "model": "hist_gradient_boosting",
        "feature_set": FEATURE_SET,
        "tuned": False,
        "horizon_seconds": PREDICTION_HORIZON,
        "sample_seconds": SAMPLE_SECONDS,
    }
    contract.update(metadata or {})
    predictor = Predictor(
        pipeline=_ZeroPipeline(),
        feature_names=tuple(feature_names or feature_columns(FEATURE_SET)),
        metadata=contract,
    )
    path = directory / "predictor.joblib"
    predictor.save(path)
    return path


def test_hybrid_agent_accepts_a_matching_predictor(tmp_path: Path) -> None:
    agent = HybridDQNAgent({"predictor_path": str(_write_predictor(tmp_path))})

    assert agent.predictor.metadata["horizon_seconds"] == PREDICTION_HORIZON
    assert agent.predictor.metadata["sample_seconds"] == SAMPLE_SECONDS
    assert tuple(agent.predictor.feature_names) == feature_columns(FEATURE_SET)


def test_hybrid_agent_rejects_reordered_features(tmp_path: Path) -> None:
    reordered = tuple(reversed(feature_columns(FEATURE_SET)))
    path = _write_predictor(tmp_path, feature_names=reordered)

    with pytest.raises(ValueError, match="feature contract"):
        HybridDQNAgent({"predictor_path": str(path)})


def test_hybrid_agent_rejects_a_different_feature_set(tmp_path: Path) -> None:
    path = _write_predictor(
        tmp_path,
        feature_names=feature_columns("F3"),
        metadata={"feature_set": "F3"},
    )

    with pytest.raises(ValueError, match="feature contract"):
        HybridDQNAgent({"predictor_path": str(path)})


def test_hybrid_agent_rejects_a_different_horizon(tmp_path: Path) -> None:
    path = _write_predictor(tmp_path, metadata={"horizon_seconds": 600})

    with pytest.raises(ValueError, match="horizon_seconds"):
        HybridDQNAgent({"predictor_path": str(path)})


def test_hybrid_agent_rejects_a_different_sample_interval(tmp_path: Path) -> None:
    path = _write_predictor(tmp_path, metadata={"sample_seconds": 10})

    with pytest.raises(ValueError, match="sample_seconds"):
        HybridDQNAgent({"predictor_path": str(path)})


def test_hybrid_agent_rejects_missing_contract_metadata(tmp_path: Path) -> None:
    path = tmp_path / "predictor.joblib"
    Predictor(
        pipeline=_ZeroPipeline(),
        feature_names=feature_columns(FEATURE_SET),
        metadata={"feature_set": FEATURE_SET},
    ).save(path)

    with pytest.raises(ValueError, match="missing"):
        HybridDQNAgent({"predictor_path": str(path)})
