import numpy as np
import pandas as pd
import pytest

from src.supervised.blend import (
    AveragingPipeline,
    make_blend_predictor,
    select_blend_weights,
)
from src.supervised.predictor import Predictor


class ConstantPipeline:
    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.value, dtype=float)


def constant_predictor(value: float, feature: str = "a") -> Predictor:
    return Predictor(
        ConstantPipeline(value),
        (feature,),
        metadata={"model": f"model_{value}"},
    )


def test_equal_average() -> None:
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    pipeline = AveragingPipeline(
        [constant_predictor(1.0), constant_predictor(3.0)]
    )
    assert pipeline.predict(X).tolist() == [2.0, 2.0, 2.0]


def test_weighted_average_and_normalisation() -> None:
    X = pd.DataFrame({"a": [1.0, 2.0]})
    pipeline = AveragingPipeline(
        [constant_predictor(1.0), constant_predictor(3.0)],
        weights=[1.0, 3.0],
    )
    assert pipeline.weights == (0.25, 0.75)
    assert pipeline.predict(X).tolist() == [2.5, 2.5]


def test_rejects_bad_weights() -> None:
    predictors = [constant_predictor(1.0), constant_predictor(3.0)]
    with pytest.raises(ValueError, match="weights"):
        AveragingPipeline(predictors, weights=[1.0])
    with pytest.raises(ValueError, match="non-negative"):
        AveragingPipeline(predictors, weights=[-1.0, 2.0])
    with pytest.raises(ValueError, match="positive"):
        AveragingPipeline(predictors, weights=[0.0, 0.0])


def test_rejects_feature_mismatch() -> None:
    with pytest.raises(ValueError, match="same feature"):
        AveragingPipeline(
            [constant_predictor(1.0, "a"), constant_predictor(2.0, "b")]
        )


def test_make_blend_predictor_metadata_and_prediction() -> None:
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    blend = make_blend_predictor(
        [constant_predictor(1.0), constant_predictor(3.0)],
        weights=[0.25, 0.75],
        metadata={"model": "blend_test"},
    )
    assert blend.feature_names == ("a",)
    assert blend.metadata["kind"] == "blend"
    assert blend.metadata["weights"] == [0.25, 0.75]
    assert blend.metadata["model"] == "blend_test"
    assert blend.predict_array(X).tolist() == [2.5, 2.5, 2.5]


def test_select_blend_weights_prefers_better_component() -> None:
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    y = pd.Series([3.0, 3.0, 3.0])
    weights, mae = select_blend_weights(
        [constant_predictor(1.0), constant_predictor(3.0)],
        X,
        y,
        steps=5,
    )
    assert weights == (0.0, 1.0)
    assert mae == pytest.approx(0.0)


def test_select_blend_weights_requires_two_predictors() -> None:
    with pytest.raises(ValueError, match="two predictors"):
        select_blend_weights(
            [constant_predictor(1.0)],
            pd.DataFrame({"a": [1.0]}),
            pd.Series([1.0]),
        )


def test_blend_save_load_round_trip(tmp_path) -> None:
    X = pd.DataFrame({"a": [1.0, 2.0]})
    blend = make_blend_predictor(
        [constant_predictor(1.0), constant_predictor(3.0)],
        weights=[0.25, 0.75],
    )
    path = tmp_path / "blend.joblib"
    blend.save(path)
    restored = Predictor.load(path)
    assert restored.predict_array(X).tolist() == blend.predict_array(X).tolist()
    assert restored.metadata["weights"] == [0.25, 0.75]
