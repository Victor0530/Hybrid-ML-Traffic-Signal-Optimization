"""Tests for the lane A analysis helpers (no SUMO, no dataset needed)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("traci")

from src.analysis.rl_analysis import greedy_phase, observation_row, perturb, row_observation
from src.analysis.rl_diagnostics import axis_of, episode_diagnostics
from src.analysis.ridge_report import grouped_metrics, run_bootstrap
from src.reinforcement.environment import Observation


def obs(time: float, phase: int, queues=(0, 0, 0, 0), waiting=(0.0, 0.0, 0.0, 0.0)) -> Observation:
    return Observation(
        simulation_time=time,
        phase=phase,
        time_in_phase=0.0,
        phase_duration=9999.0,
        counts=queues,
        queues=queues,
        speeds=(10.0, 10.0, 10.0, 10.0),
        waiting=waiting,
    )


def test_axis_of_groups_greens_and_their_clearance() -> None:
    assert [axis_of(p) for p in range(8)] == ["NS"] * 4 + ["EW"] * 4
    with pytest.raises(ValueError):
        axis_of(8)


def test_greedy_phase_uses_q_network_values() -> None:
    class NetworkAgent:
        allowed_phases = (0, 4)

        def _must_hold(self, observation: Observation) -> bool:
            return False

        def q_values(self, observation: Observation) -> np.ndarray:
            return np.array([0.25, 1.5])

    assert greedy_phase(NetworkAgent(), obs(0, 0)) == 4


def test_row_observation_restores_predictions_for_s2() -> None:
    row = {
        **observation_row(obs(0, 0)),
        "prediction_north": 1.0,
        "prediction_south": 2.0,
        "prediction_east": 3.0,
        "prediction_west": 4.0,
    }
    assert row_observation(row).predictions == (1.0, 2.0, 3.0, 4.0)


def test_perturb_replaces_predictions() -> None:
    observation = replace(obs(0, 0), predictions=(1.0, 2.0, 3.0, 4.0))
    donor = replace(obs(0, 0), predictions=(5.0, 6.0, 7.0, 8.0))
    assert perturb(observation, donor, "predictions").predictions == (5.0, 6.0, 7.0, 8.0)


def test_episode_diagnostics_counts_switches_waste_and_starvation() -> None:
    records = [
        obs(0, 0, queues=(1, 1, 0, 0)),
        obs(15, 0, queues=(0, 0, 3, 0)),  # NS green, NS empty, EW queuing: wasted
        obs(30, 4, queues=(2, 0, 1, 0)),  # switch to EW, EW still has a queue
        obs(45, 4, queues=(2, 0, 1, 0), waiting=(30.0, 0.0, 0.0, 0.0)),
        obs(60, 0, queues=(0, 0, 0, 0)),  # switch back
    ]
    stats = episode_diagnostics(records, decision_interval=15.0, reward_alpha=1.0, reward_beta=0.1)
    assert stats["decisions"] == 5
    assert stats["switches_per_hour"] == pytest.approx(2 / 60 * 3600)
    assert stats["mean_axis_green_s"] == pytest.approx(60 / 3)
    assert stats["wasted_green_share"] == pytest.approx(1 / 5)
    assert stats["longest_axis_red_s"] == pytest.approx(30.0)
    assert stats["max_waiting_north"] == 30.0
    assert stats["reward_queue_term"] == pytest.approx((2 + 3 + 3 + 3 + 0) / 5)
    assert stats["reward_waiting_term"] == pytest.approx(0.1 * 30 / 5)


def test_episode_diagnostics_rejects_empty_input() -> None:
    with pytest.raises(ValueError):
        episode_diagnostics([], 15.0, 1.0, 0.1)


def _frame() -> pd.DataFrame:
    rows = []
    for run in range(6):
        for step in range(10):
            truth = float(run + step)
            rows.append(
                {
                    "run_id": f"r{run}",
                    "scenario": "a" if run < 3 else "b",
                    "direction": "north" if step % 2 else "south",
                    "y": truth,
                    "pred_ridge": truth + 1.0,
                    "pred_persistence": truth + 3.0,
                }
            )
    return pd.DataFrame(rows)


def test_grouped_metrics_reports_each_model_per_group() -> None:
    table = grouped_metrics(_frame(), ["scenario"])
    assert set(table["model"]) == {"ridge", "persistence"}
    assert len(table) == 4
    ridge = table[table["model"] == "ridge"]
    assert ridge["mae"].tolist() == pytest.approx([1.0, 1.0])


def test_run_bootstrap_is_seeded_and_brackets_the_point() -> None:
    first = run_bootstrap(_frame(), resamples=200, seed=7)
    second = run_bootstrap(_frame(), resamples=200, seed=7)
    pd.testing.assert_frame_equal(first, second)
    diff = first.set_index("statistic").loc["mae_diff"]
    # Constant offsets: Ridge is always 2 better than persistence.
    assert diff["point"] == pytest.approx(-2.0)
    assert diff["ci_low"] == pytest.approx(-2.0)
    assert diff["ci_high"] == pytest.approx(-2.0)
    with pytest.raises(ValueError):
        run_bootstrap(_frame(), resamples=0, seed=1)
