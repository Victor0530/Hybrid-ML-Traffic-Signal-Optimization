"""Unit tests for the M5 hybrid SL + RL wrapper (no SUMO needed)."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("traci")

from src.preprocessing.features import DIRECTIONS, FEATURE_SET_COLUMNS
from src.reinforcement.environment import Observation
from src.reinforcement.hybrid import (
    HISTORY_SAMPLES,
    HybridDQNAgent,
    _interpolate,
    build_prediction_window,
)


def observation(
    simulation_time: float,
    *,
    phase: int = 0,
    time_in_phase: float = 0.0,
    counts=(1.0, 2.0, 3.0, 4.0),
    queues=(1.0, 2.0, 3.0, 4.0),
    speeds=(10.0, 9.0, 8.0, 7.0),
    waiting=(1.0, 2.0, 3.0, 4.0),
    occupancy=(5.0, 6.0, 7.0, 8.0),
) -> Observation:
    return Observation(
        simulation_time=simulation_time,
        phase=phase,
        time_in_phase=time_in_phase,
        phase_duration=9999.0,
        counts=counts,
        queues=queues,
        speeds=speeds,
        waiting=waiting,
        occupancy=occupancy,
    )


class StubPredictor:
    """Minimal stand-in so tests never depend on a trained artifact."""

    feature_names = tuple(FEATURE_SET_COLUMNS["F4"])
    metadata = {
        "model": "stub",
        "feature_set": "F4",
        "horizon_seconds": 300,
        "sample_seconds": 5,
    }

    def predict(self, window):
        assert sorted(window["direction"]) == sorted(DIRECTIONS)
        return {direction: 10.0 + index for index, direction in enumerate(DIRECTIONS)}

    def save(self, path: Path) -> None:
        Path(path).write_text("stub", encoding="utf-8")


def stub_agent(tmp_path, monkeypatch) -> HybridDQNAgent:
    predictor_path = tmp_path / "predictor.joblib"
    predictor_path.write_text("stub", encoding="utf-8")
    monkeypatch.setattr(
        "src.reinforcement.hybrid.Predictor.load", lambda path: StubPredictor()
    )
    return HybridDQNAgent(
        {
            "state": "S1",
            "predictor_path": str(predictor_path),
            "hidden_sizes": [8],
            "batch_size": 2,
            "replay_size": 10,
            "epsilon_start": 0.0,
            "epsilon_end": 0.0,
            "seed": 1,
        }
    )


def test_interpolate_blends_fields_and_respects_phase_start() -> None:
    previous = observation(0.0, phase=0, time_in_phase=0.0, counts=(0, 0, 0, 0))
    current = observation(15.0, phase=4, time_in_phase=5.0, counts=(10, 20, 30, 40))

    before = _interpolate(previous, current, 5.0)
    assert before.phase == 0
    assert before.time_in_phase == pytest.approx(5.0)
    assert before.counts == pytest.approx((10 / 3, 20 / 3, 10.0, 40 / 3))

    after = _interpolate(previous, current, 10.0)
    assert after.phase == 4
    assert after.time_in_phase == pytest.approx(0.0)
    assert after.counts == pytest.approx((20 / 3, 40 / 3, 20.0, 80 / 3))


def test_build_prediction_window_has_one_row_per_direction() -> None:
    samples = [
        observation(5.0 * index, counts=(index, index + 1, index + 2, index + 3))
        for index in range(HISTORY_SAMPLES)
    ]
    window = build_prediction_window(samples, FEATURE_SET_COLUMNS["F4"])
    assert len(window) == len(DIRECTIONS)
    assert sorted(window["direction"]) == sorted(DIRECTIONS)
    assert set(FEATURE_SET_COLUMNS["F4"]).issubset(window.columns)


def test_hybrid_warms_up_with_persistence_then_uses_predictions(tmp_path, monkeypatch) -> None:
    agent = stub_agent(tmp_path, monkeypatch)
    assert agent.state == "S2"
    assert agent.input_dim == 25

    for index in range(20):
        obs = observation(15.0 * index, counts=(1.0, 2.0, 3.0, 4.0))
        vector = agent.prediction_vector(obs)
        assert vector.tolist() == [1.0, 2.0, 3.0, 4.0]

    obs = observation(300.0, counts=(1.0, 2.0, 3.0, 4.0))
    assert agent.prediction_vector(obs).tolist() == [10.0, 11.0, 12.0, 13.0]


def test_hybrid_act_encodes_s2_and_resets_history(tmp_path, monkeypatch) -> None:
    agent = stub_agent(tmp_path, monkeypatch)
    agent.reset()
    assert agent.act(observation(0.0)) in (0, 2, 4, 6)
    assert agent._previous is not None
    assert agent._previous[0].shape == (25,)
    assert len(agent._samples) == 1
    agent.reset()
    assert agent._samples == []


def test_hybrid_save_copies_predictor_and_loads(tmp_path, monkeypatch) -> None:
    agent = stub_agent(tmp_path, monkeypatch)
    agent.reset()
    checkpoint = agent.save(tmp_path / "checkpoint")
    assert checkpoint.name == "checkpoint.pt"
    assert (tmp_path / "checkpoint" / "predictor.joblib").is_file()

    restored = HybridDQNAgent.load(tmp_path / "checkpoint")
    assert restored.state == "S2"
    assert restored.input_dim == 25


def test_hybrid_requires_a_predictor_file(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        HybridDQNAgent({"predictor_path": str(tmp_path / "missing.joblib")})
