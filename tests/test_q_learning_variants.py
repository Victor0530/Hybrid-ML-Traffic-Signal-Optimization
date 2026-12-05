"""Tests for Q-Learning tuning and analysis additions (no SUMO, no dataset needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("traci")

from src.analysis.q_learning_sweep import variant_agents_config
from src.analysis.ridge_robustness import add_conditions, residual_summary, worst_errors
from src.analysis.rl_analysis import (
    observation_row,
    paired_comparison,
    perturb,
    recovery_time,
    row_observation,
    switch_table,
)
from src.reinforcement.environment import Observation
from src.reinforcement.q_learning import QLearningAgent


def observation(phase=0, time_in_phase=3.0, queues=(1, 1, 8, 8), time=15.0) -> Observation:
    return Observation(
        simulation_time=time,
        phase=phase,
        time_in_phase=time_in_phase,
        phase_duration=9999.0,
        counts=tuple(float(q) for q in queues),
        queues=tuple(float(q) for q in queues),
        speeds=(5.0, 5.0, 5.0, 5.0),
        waiting=(0.0, 0.0, 10.0, 10.0),
    )


def agent(**overrides) -> QLearningAgent:
    params = {
        "state": "S1",
        "allowed_phases": [0, 4],
        "epsilon_start": 1.0,  # always explore: only a forced hold can fix the action
        "epsilon_end": 1.0,
        "min_hold": 30,
        "seed": 3,
    }
    params.update(overrides)
    return QLearningAgent(params)


# ---------------------------------------------------------------------------
# Q-Learning min_hold
# ---------------------------------------------------------------------------
def test_min_hold_forces_the_current_green_even_while_exploring() -> None:
    learner = agent()
    learner.reset()
    for _ in range(20):
        assert learner.act(observation(phase=0, time_in_phase=18.0)) == 0
        assert learner.act(observation(phase=4, time_in_phase=3.0)) == 4


def test_min_hold_releases_after_the_threshold() -> None:
    learner = agent()
    learner.reset()
    actions = {learner.act(observation(phase=0, time_in_phase=33.0)) for _ in range(50)}
    assert actions == {0, 4}


def test_min_hold_ignores_phases_outside_the_allowed_set() -> None:
    learner = agent()
    learner.reset()
    # Phase 2 (forced by max_green) is not an allowed phase: no hold applies.
    actions = {learner.act(observation(phase=2, time_in_phase=3.0)) for _ in range(50)}
    assert actions == {0, 4}


def test_forced_hold_bootstraps_from_the_hold_action_only() -> None:
    learner = agent(epsilon_start=0.0, epsilon_end=0.0, learning_rate=1.0, gamma=0.5)
    learner.reset()
    held = observation(phase=0, time_in_phase=18.0)
    state = learner.discretise(held)
    learner.q_table[state] = np.array([-10.0, 0.0])  # hold, switch (switch is illegal here)
    previous = (learner.discretise(observation(phase=4, time_in_phase=40.0)), 1)
    learner._previous = previous
    learner.act(held)
    reward = learner.reward(held)
    assert learner.q_table[previous[0]][1] == pytest.approx(reward + 0.5 * -10.0)


def test_min_hold_round_trips_and_validates(tmp_path) -> None:
    learner = agent(min_hold=20)
    learner.reset()
    learner.act(observation())
    restored = QLearningAgent.load(learner.save(tmp_path))
    assert restored.min_hold == 20
    assert QLearningAgent({}).min_hold == 0  # older checkpoints load with no hold
    with pytest.raises(ValueError):
        agent(min_hold=-1)


# ---------------------------------------------------------------------------
# Q-Learning relative (axis-symmetric) state
# ---------------------------------------------------------------------------
def relative_agent(**overrides) -> QLearningAgent:
    params = {"queue_mode": "relative", "queue_bins": [2, 4, 7, 11, 16, 25, 40, 60], "min_hold": 0}
    params.update(overrides)
    return agent(**params)


def test_relative_state_maps_mirrored_situations_to_one_key() -> None:
    learner = relative_agent()
    # NS green, NS queue 2, EW queue 16  vs  EW green, EW queue 2, NS queue 16.
    ns_served = observation(phase=0, time_in_phase=12.0, queues=(1, 1, 8, 8))
    ew_served = observation(phase=4, time_in_phase=12.0, queues=(8, 8, 1, 1))
    assert learner.discretise(ns_served) == learner.discretise(ew_served)
    # (served level, waiting level, phase role, time bin)
    assert learner.discretise(ns_served) == (1, 5, 0, 1)
    # The protected left of either axis has role 2.
    assert learner.discretise(observation(phase=6, queues=(8, 8, 1, 1)))[2] == 2


def test_relative_actions_translate_to_contract_phases() -> None:
    learner = relative_agent()
    ns, ew = observation(phase=0), observation(phase=4)
    assert (learner.phase_for(0, ns), learner.phase_for(1, ns)) == (0, 4)
    assert (learner.phase_for(0, ew), learner.phase_for(1, ew)) == (4, 0)
    assert learner.action_for(4, ew) == 0 and learner.action_for(0, ew) == 1
    # Mid-clearance on the NS left (phase 2): hold = NS through, switch = EW.
    assert learner.phase_for(1, observation(phase=2)) == 4


def test_relative_greedy_policy_is_shared_across_axes() -> None:
    learner = relative_agent(epsilon_start=0.0, epsilon_end=0.0)
    learner.explore = False
    ns_served = observation(phase=0, time_in_phase=40.0, queues=(0, 0, 9, 9))
    learner.q_table[learner.discretise(ns_served)] = np.array([-5.0, 0.0])  # switch is better
    ew_served = observation(phase=4, time_in_phase=40.0, queues=(9, 9, 0, 0))
    assert learner.act(ns_served) == 4
    assert learner.act(ew_served) == 0  # same entry, mirrored decision


def test_relative_executed_action_and_hold_use_hold_index() -> None:
    learner = relative_agent(min_hold=30)
    learner.reset()
    young = observation(phase=4, time_in_phase=3.0)
    assert learner.act(young) == 4
    assert learner._previous[1] == 0  # forced hold credited as "hold"
    early = relative_agent(epsilon_start=0.0, epsilon_end=0.0)
    early.q_table[early.discretise(young)] = np.array([-1.0, 0.0])  # wants to switch
    early.act(young)
    assert early._previous[1] == 0  # before min_green the env keeps the green


def test_relative_mode_requires_through_greens_and_round_trips(tmp_path) -> None:
    with pytest.raises(ValueError):
        QLearningAgent({"queue_mode": "relative", "allowed_phases": [0, 2, 4, 6]})
    learner = relative_agent()
    learner.reset()
    learner.act(observation())
    restored = QLearningAgent.load(learner.save(tmp_path))
    assert restored.queue_mode == "relative"
    assert restored.q_table.keys() == learner.q_table.keys()


# ---------------------------------------------------------------------------
# Q-Learning max_red
# ---------------------------------------------------------------------------
def test_max_red_forces_a_switch_once_the_waiting_axis_is_red_too_long() -> None:
    learner = relative_agent(epsilon_start=0.0, epsilon_end=0.0, max_red=90, min_hold=30)
    learner.reset()
    learner.explore = False
    # NS takes the right of way at t=0; greedy policy would always hold.
    for time, tip in [(0.0, 0.0), (15.0, 15.0), (30.0, 30.0), (75.0, 75.0)]:
        obs = observation(phase=0, time_in_phase=tip, time=time)
        learner.q_table[learner.discretise(obs)] = np.array([0.0, -9.0])
        assert learner.act(obs) == 0
    late = observation(phase=0, time_in_phase=90.0, time=90.0)
    learner.q_table[learner.discretise(late)] = np.array([0.0, -9.0])
    assert learner.waiting_red_seconds(late) == pytest.approx(90.0)
    assert learner.act(late) == 4  # forced, despite preferring hold


def test_max_red_clock_restarts_when_the_other_axis_is_served() -> None:
    learner = relative_agent(max_red=60)
    learner.reset()
    learner.act(observation(phase=0, time=0.0))
    learner.act(observation(phase=1, time=50.0))  # NS clearance: EW still red
    assert learner.waiting_red_seconds(observation(phase=2, time=56.0)) == pytest.approx(56.0)
    learner.act(observation(phase=4, time=62.0, time_in_phase=0.0))
    assert learner.waiting_red_seconds(observation(phase=4, time=80.0)) == pytest.approx(18.0)
    learner.reset()
    learner.act(observation(phase=4, time=500.0))
    assert learner.waiting_red_seconds(observation(phase=4, time=510.0)) == pytest.approx(10.0)


def test_max_red_waits_for_min_green_and_defaults_off(tmp_path) -> None:
    learner = relative_agent(max_red=30)
    learner.reset()
    learner.act(observation(phase=0, time=0.0))
    # Red for 40 s, but the current green is only 3 s old: env would ignore a switch.
    assert learner._forced_action(observation(phase=0, time=40.0, time_in_phase=3.0)) is None
    assert learner._forced_action(observation(phase=0, time=40.0, time_in_phase=10.0)) == 1
    assert QLearningAgent({}).max_red == 0
    assert QLearningAgent.load(learner.save(tmp_path)).max_red == 30
    with pytest.raises(ValueError):
        relative_agent(max_red=-5)


# ---------------------------------------------------------------------------
# Sweep config
# ---------------------------------------------------------------------------
def test_variant_overrides_only_the_q_learning_block() -> None:
    base = {"training": {"save_every": 0}, "q_learning": {"gamma": 0.95, "queue_bins": [1, 2]}}
    merged = variant_agents_config(base, {"gamma": 0.99})
    assert merged["q_learning"] == {"gamma": 0.99, "queue_bins": [1, 2]}
    assert merged["training"] == {"save_every": 0}
    assert base["q_learning"]["gamma"] == 0.95  # input untouched


# ---------------------------------------------------------------------------
# Ridge error analysis
# ---------------------------------------------------------------------------
def _sl_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "run_id": ["r1"] * 4,
            "scenario": ["a"] * 4,
            "direction": ["north", "north", "south", "south"],
            "simulation_time": [2100, 2400, 2100, 2400],
            "vehicle_count": [0, 10, 5, 30],
            "queue_length": [0, 1, 0, 20],
            "y": [2.0, 25.0, 6.0, 31.0],
            "pred_ridge": [3.0, 20.0, 6.0, 33.0],
            "pred_persistence": [0.0, 10.0, 5.0, 30.0],
        }
    )


def test_add_conditions_labels_rows_by_priority() -> None:
    labelled = add_conditions(_sl_frame(), saturation_quantile=0.75)
    assert labelled["condition"].tolist() == ["empty", "sudden_change", "normal", "saturated"]
    assert labelled["time_block"].tolist() == [2100, 2400, 2100, 2400]
    assert labelled["demand_level"].astype(str).tolist() == ["1-5", "16-30", "6-15", ">30"]


def test_residual_summary_reports_signed_bias() -> None:
    table = residual_summary(_sl_frame(), ["direction"]).set_index(["direction", "model"])
    assert table.loc[("north", "ridge"), "bias"] == pytest.approx((1.0 - 5.0) / 2)
    assert table.loc[("south", "ridge"), "over_share"] == pytest.approx(0.5)
    assert table.loc[("north", "persistence"), "mae"] == pytest.approx((2 + 15) / 2)
    worst = worst_errors(_sl_frame(), n=1)
    assert worst.loc[0, "residual"] == pytest.approx(-5.0)


# ---------------------------------------------------------------------------
# RL analysis
# ---------------------------------------------------------------------------
def test_observation_rows_round_trip() -> None:
    original = observation(phase=4, time_in_phase=21.0)
    assert row_observation(observation_row(original)) == original


def test_perturb_swaps_one_input_only() -> None:
    base, donor = observation(queues=(1, 2, 3, 4)), observation(phase=4, time_in_phase=50, queues=(9, 9, 9, 9))
    assert perturb(base, donor, "queue_ns").queues == (9, 9, 3, 4)
    assert perturb(base, donor, "queue_ew").queues == (1, 2, 9, 9)
    assert perturb(base, donor, "phase").phase == 4
    assert perturb(base, donor, "time_in_phase").time_in_phase == 50
    with pytest.raises(ValueError):
        perturb(base, donor, "speed")


def _trace(queue_after_drop: list[float]) -> pd.DataFrame:
    times = np.arange(1200, 2700 + 15 * len(queue_after_drop), 15.0)
    queue = [4.0 if t < 1800 else 40.0 for t in times if t < 2700] + queue_after_drop
    return pd.DataFrame(
        {
            "agent": "x",
            "scenario": "changing",
            "seed": 42,
            "time": times,
            "queue_north": queue,
            "queue_south": 0.0,
            "queue_east": 0.0,
            "queue_west": 0.0,
        }
    )


def test_recovery_time_uses_the_rolling_mean_and_censors() -> None:
    # Baseline 4 -> threshold 4 * 1.1 + 1 = 5.4; the 4-decision rolling mean
    # first drops to <= 5.4 once four low values are in the window.
    recovered = recovery_time(_trace([30, 10, 5, 5, 5, 5, 5, 5])).iloc[0]
    assert recovered["baseline_queue"] == pytest.approx(4.0)
    assert recovered["peak_queue"] == pytest.approx(40.0)
    assert recovered["recovered"]
    assert recovered["recovery_s"] == pytest.approx(75.0)
    censored = recovery_time(_trace([30, 30, 30, 30, 30])).iloc[0]
    assert not censored["recovered"]
    assert censored["recovery_s"] == pytest.approx(60.0)


def test_switch_table_measures_switching_against_imbalance() -> None:
    trace = pd.DataFrame(
        {
            "phase": [0, 0, 4, 4, 2],
            "time_in_phase": [35, 35, 35, 35, 3],
            "queue_north": [10, 0, 10, 0, 0],
            "queue_south": [10, 0, 10, 0, 0],
            "queue_east": [0, 20, 0, 20, 0],
            "queue_west": [0, 20, 0, 20, 0],
            "action": [0, 4, 0, 4, 0],
        }
    )
    table = switch_table(trace)
    assert table["n"].sum() == 4  # the phase-2 decision is excluded
    # Served axis much longer (+20): hold. Served axis much shorter (-20 or -40): switch.
    assert table.loc[table["imbalance_bin"] == "(15.0, inf]", "p_switch"].item() == 0.0
    assert table.loc[table["imbalance_bin"] == "(-inf, -15.0]", "p_switch"].item() == 1.0


def test_paired_comparison_matches_cells_and_reports_direction() -> None:
    a = pd.DataFrame({"scenario": ["s"] * 4, "seed": [1, 2, 3, 4], "mean_queue_total": [1.0, 2.0, 3.0, 4.0],
                      "throughput_veh_per_h": [10.0, 10.0, 10.0, 10.0]})
    b = a.assign(mean_queue_total=a["mean_queue_total"] + 2.0, throughput_veh_per_h=9.0)
    table = paired_comparison(a, b, resamples=200).set_index(["scope", "metric"])
    queue = table.loc[("all", "mean_queue_total")]
    assert queue["mean_diff"] == pytest.approx(-2.0)
    assert queue["ci_low"] == pytest.approx(-2.0) and queue["ci_high"] == pytest.approx(-2.0)
    assert queue["a_better_cells"] == 4
    assert table.loc[("all", "throughput_veh_per_h"), "a_better_cells"] == 4
    with pytest.raises(ValueError):
        paired_comparison(a, b.assign(seed=[9, 9, 9, 9]).iloc[:1])
