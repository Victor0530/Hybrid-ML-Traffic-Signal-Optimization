"""Pickle-safe averaging pipeline used by validation-time SL blends."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from src.supervised.predictor import Predictor


class AveragingPipeline:
    """Average the predictions of two or more fitted predictors."""

    def __init__(
        self,
        predictors: Sequence[Predictor],
        weights: Sequence[float] | None = None,
    ) -> None:
        if len(predictors) < 2:
            raise ValueError("a blend needs at least two predictors")
        if weights is None:
            weights = tuple(1.0 / len(predictors) for _ in predictors)
        if len(weights) != len(predictors):
            raise ValueError("weights must match the number of predictors")

        cleaned = tuple(float(weight) for weight in weights)
        if any(not np.isfinite(weight) or weight < 0.0 for weight in cleaned):
            raise ValueError("weights must be finite and non-negative")
        total = sum(cleaned)
        if total <= 0.0:
            raise ValueError("weights must sum to a positive value")

        feature_names = predictors[0].feature_names
        if any(predictor.feature_names != feature_names for predictor in predictors):
            raise ValueError("all blend components must use the same feature columns")

        self.predictors = tuple(predictors)
        self.weights = tuple(weight / total for weight in cleaned)
        self.feature_names = feature_names

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        predictions = np.vstack(
            [predictor.predict_array(X) for predictor in self.predictors]
        )
        return np.average(predictions, axis=0, weights=self.weights)


def make_blend_predictor(
    predictors: Sequence[Predictor],
    weights: Sequence[float] | None = None,
    metadata: dict | None = None,
) -> Predictor:
    """Wrap an averaging pipeline in the normal Predictor interface."""

    pipeline = AveragingPipeline(predictors, weights)
    payload = {
        "kind": "blend",
        "components": [
            (predictor.metadata or {}).get("model", f"component_{index}")
            for index, predictor in enumerate(predictors)
        ],
        "weights": list(pipeline.weights),
    }
    if metadata:
        payload.update(metadata)
    return Predictor(pipeline, pipeline.feature_names, metadata=payload)
