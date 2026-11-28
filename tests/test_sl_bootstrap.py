import numpy as np
import pytest

from src.analysis.sl_bootstrap import _metric_values, bootstrap_analysis


def test_metric_values_perfect_prediction() -> None:
    values = _metric_values(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))
    assert values["mae"] == pytest.approx(0.0)
    assert values["rmse"] == pytest.approx(0.0)
    assert values["r2"] == pytest.approx(1.0)
    assert values["mape"] == pytest.approx(0.0)


def test_metric_values_zero_variance_r2_is_nan() -> None:
    values = _metric_values(np.array([2.0, 2.0, 2.0]), np.array([2.0, 2.0, 2.0]))
    assert np.isnan(values["r2"])


def test_run_level_bootstrap_perfect_and_shifted_models() -> None:
    rng = np.random.default_rng(7)
    runs = np.repeat(np.arange(20), 5)
    truth = rng.normal(size=len(runs))
    predictions = {
        "good": truth.copy(),
        "bad": truth + 2.0,
    }

    result = bootstrap_analysis(
        truth,
        predictions,
        runs,
        reference="good",
        n_boot=100,
        seed=42,
    )

    assert result["n_runs"] == 20
    assert result["n_boot"] == 100
    assert result["models"]["good"]["point"]["mae"] == pytest.approx(0.0)
    assert result["models"]["bad"]["point"]["mae"] == pytest.approx(2.0)
    assert result["models"]["good"]["ci95"]["mae"] == [0.0, 0.0]
    assert result["models"]["bad"]["ci95"]["mae"] == [2.0, 2.0]
    assert result["paired_differences"]["bad"]["point"]["mae"] == pytest.approx(2.0)
    assert result["paired_differences"]["bad"]["ci95"]["mae"] == [2.0, 2.0]


def test_bootstrap_confidence_interval_contains_point_estimate() -> None:
    rng = np.random.default_rng(11)
    runs = np.repeat(np.arange(20), 8)
    truth = rng.normal(size=len(runs))
    predictions = {
        "a": truth + rng.normal(scale=0.5, size=len(runs)),
        "b": truth + rng.normal(scale=1.0, size=len(runs)),
    }

    result = bootstrap_analysis(
        truth,
        predictions,
        runs,
        reference="a",
        n_boot=200,
        seed=3,
    )

    for payload in result["models"].values():
        for metric in ("mae", "rmse"):
            low, high = payload["ci95"][metric]
            assert low <= payload["point"][metric] <= high


def test_bootstrap_is_deterministic() -> None:
    runs = np.repeat(np.arange(10), 3)
    truth = np.arange(30, dtype=float)
    predictions = {"a": truth + 1.0, "b": truth - 1.0}

    first = bootstrap_analysis(truth, predictions, runs, n_boot=50, seed=9)
    second = bootstrap_analysis(truth, predictions, runs, n_boot=50, seed=9)
    assert first == second


def test_bootstrap_rejects_missing_reference() -> None:
    runs = np.repeat(np.arange(5), 2)
    truth = np.arange(10, dtype=float)
    predictions = {"a": truth}
    with pytest.raises(ValueError, match="reference"):
        bootstrap_analysis(truth, predictions, runs, reference="missing")


def test_bootstrap_rejects_bad_lengths_and_n_boot() -> None:
    runs = np.repeat(np.arange(5), 2)
    truth = np.arange(10, dtype=float)
    with pytest.raises(ValueError, match="same length"):
        bootstrap_analysis(
            truth,
            {"a": np.zeros(9)},
            runs,
            n_boot=10,
        )
    with pytest.raises(ValueError, match="n_boot"):
        bootstrap_analysis(truth, {"a": truth}, runs, n_boot=0)


def test_bootstrap_requires_two_runs() -> None:
    with pytest.raises(ValueError, match="two runs"):
        bootstrap_analysis(
            np.arange(4, dtype=float),
            {"a": np.zeros(4)},
            np.zeros(4),
            n_boot=10,
        )
