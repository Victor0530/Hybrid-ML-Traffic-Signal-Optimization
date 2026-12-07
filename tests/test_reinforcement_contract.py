"""Contract tests for the RL observation, action and fixed-time interfaces."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("traci")

from src.reinforcement.controllers import FIXED_TIME_PLAN, FixedTimeController
from src.reinforcement.environment import (
    GREEN_PHASES,
    STATE_ALIASES,
    STATE_SIZES,
    Observation,
    TrafficEnvironment,
    canonical_state,
    clearance_path,
    observation_size,
)


def sample_observation(phase: int = 0) -> Observation:
    return Observation(
        simulation_time=10.0,
        phase=phase,
        time_in_phase=5.0,
        phase_duration=15.0,
        counts=(4, 3, 2, 1),
        queues=(2, 1, 0, 1),
        speeds=(10.0, 11.0, 12.0, 13.0),
        waiting=(20.0, 10.0, 0.0, 5.0),
    )


def test_observation_vectors_have_documented_sizes() -> None:
    observation = sample_observation()

    assert STATE_SIZES == {"S0": 20, "S1": 21, "S0P": 24, "S1P": 25}
    assert "S2" not in STATE_SIZES
    assert STATE_ALIASES == {"S2": "S1P"}

    assert observation_size("S0") == 20
    assert observation_size("S1") == 21
    assert observation_size("S0P") == 24
    assert observation_size("S1P") == 25
    assert observation_size("S2") == 25
    assert canonical_state("s2") == "S1P"

    assert observation.as_vector("S0").shape == (20,)
    assert observation.as_vector("S1").shape == (21,)
    assert observation.as_vector("S0P", predictions=[1, 2, 3, 4]).shape == (24,)
    assert observation.as_vector("S1P", predictions=[1, 2, 3, 4]).shape == (25,)
    assert observation.as_vector("S2", predictions=[1, 2, 3, 4]).shape == (25,)


def test_prediction_states_append_the_prediction_block() -> None:
    observation = sample_observation()
    predictions = [1.0, 2.0, 3.0, 4.0]

    np.testing.assert_array_equal(
        observation.as_vector("S0P", predictions=predictions),
        np.concatenate([observation.as_vector("S0"), predictions]),
    )
    np.testing.assert_array_equal(
        observation.as_vector("S1P", predictions=predictions),
        np.concatenate([observation.as_vector("S1"), predictions]),
    )
    np.testing.assert_array_equal(
        observation.as_vector("S2", predictions=predictions),
        observation.as_vector("S1P", predictions=predictions),
    )


def test_s0p_excludes_time_in_phase() -> None:
    observation = sample_observation()
    predictions = [1.0, 2.0, 3.0, 4.0]

    later = replace(observation, time_in_phase=14.0)
    np.testing.assert_array_equal(
        observation.as_vector("S0P", predictions=predictions),
        later.as_vector("S0P", predictions=predictions),
    )
    assert not np.array_equal(
        observation.as_vector("S1P", predictions=predictions),
        later.as_vector("S1P", predictions=predictions),
    )


def test_prediction_states_require_one_prediction_per_direction() -> None:
    observation = sample_observation()

    for state in ("S0P", "S1P", "S2"):
        with pytest.raises(ValueError):
            observation.as_vector(state)
        with pytest.raises(ValueError):
            observation.as_vector(state, predictions=[1, 2, 3])
        with pytest.raises(ValueError):
            observation.as_vector(state, predictions=[1, 2, 3, 4, 5])


def test_phase_one_hot_is_in_the_expected_position() -> None:
    vector = sample_observation(phase=2).as_vector("S0")

    assert np.array_equal(vector[-8:], np.array([0, 0, 1, 0, 0, 0, 0, 0]))


def test_fixed_time_controller_follows_the_90_second_plan() -> None:
    controller = FixedTimeController()
    assert controller.cycle_seconds == pytest.approx(90.0)
    assert sum(item.duration for item in FIXED_TIME_PLAN) == pytest.approx(90.0)

    assert controller.phase_for_time(0) == 0
    assert controller.phase_for_time(32.9) == 0
    assert controller.phase_for_time(33.0) == 1
    assert controller.phase_for_time(36.0) == 2
    assert controller.phase_for_time(42.0) == 3
    assert controller.phase_for_time(45.0) == 4
    assert controller.phase_for_time(78.0) == 5
    assert controller.phase_for_time(81.0) == 6
    assert controller.phase_for_time(87.0) == 7
    assert controller.phase_for_time(90.0) == 0


def test_environment_exposes_a_small_safe_action_space() -> None:
    environment = TrafficEnvironment(scenario="medium", seed=42)

    try:
        assert environment.green_phases == GREEN_PHASES
        assert environment.green_to_yellow == {0: 1, 2: 3, 4: 5, 6: 7}
        assert environment.decision_interval == 15.0
        assert environment.yellow_seconds == 3.0
        assert environment.left_clearance_seconds == 6.0
        assert environment.through_green_phases == frozenset({0, 4})
        assert environment.validate_action(4) == 4
        with pytest.raises(ValueError):
            environment.validate_action(1)
    finally:
        environment.close()


def test_close_removes_generated_route_file(tmp_path) -> None:
    environment = TrafficEnvironment(scenario="medium", seed=42)
    route_path = tmp_path / "route.rou.xml"
    route_path.write_text("<routes/>", encoding="utf-8")
    environment._route_path = route_path

    environment.close()
    environment.close()

    assert not route_path.exists()


def test_clearance_path_flushes_protected_lefts_before_cross_traffic() -> None:
    """Contract v2: leaving a through green runs the native clearance path."""
    through = frozenset({0, 4})
    # Through -> non-adjacent: yellow, protected-left flush, left yellow.
    assert clearance_path(0, 4, through) == [1, 2, 3]
    assert clearance_path(0, 6, through) == [1, 2, 3]
    assert clearance_path(4, 0, through) == [5, 6, 7]
    # Through -> its own left phase: paired yellow only.
    assert clearance_path(0, 2, through) == [1]
    assert clearance_path(4, 6, through) == [5]
    # Left -> any green: left yellow only (no cross through inserted).
    assert clearance_path(2, 0, through) == [3]
    assert clearance_path(2, 6, through) == [3]
    assert clearance_path(6, 4, through) == [7]
    assert clearance_path(0, 0, through) == []
    with pytest.raises(ValueError):
        clearance_path(1, 4, through)


def test_environment_rejects_unknown_scenarios() -> None:
    with pytest.raises(ValueError):
        TrafficEnvironment(scenario="does_not_exist")
