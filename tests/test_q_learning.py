"""Unit tests for the lane A tabular Q-Learning agent (no SUMO needed)."""

from __future__ import annotations

import random

import numpy as np
import pytest

pytest.importorskip("traci")

from src.reinforcement.agents import available_agents, make_agent
from src.reinforcement.environment import GREEN_PHASES, Observation
from src.reinforcement.q_learning import QLearningAgent
from src.reinforcement.sarsa import SarsaAgent


def observation(queues=(0, 2, 5, 25), phase=0, time_in_phase=12.0, waiting=(0.0, 10.0, 20.0, 30.0)):
    return Observation(
        simulation_time=15.0,
        phase=phase,
        time_in_phase=time_in_phase,
        phase_duration=9999.0,
        counts=(1, 3, 6, 26),
        queues=queues,
        speeds=(10.0, 8.0, 5.0, 1.0),
        waiting=waiting,
    )


def greedy_agent(**overrides) -> QLearningAgent:
    params = {
        "epsilon_start": 0.0,
        "epsilon_end": 0.0,
        "learning_rate": 0.5,
        "gamma": 0.9,
        "reward_alpha": 1.0,
        "reward_beta": 0.1,
    }
    params.update(overrides)
    return QLearningAgent(params)


def test_agent_is_registered() -> None:
    assert "q_learning" in available_agents()
    agent = make_agent("q_learning", {"state": "S0", "seed": 1})
    assert isinstance(agent, QLearningAgent)


def test_discretise_bins_queues_per_approach() -> None:
    agent = QLearningAgent({"queue_mode": "approach", "queue_bins": [1, 4, 10, 20]})
    # queues 0, 2, 5, 25 -> levels 0, 1, 2, 4; phase 0
    assert agent.discretise(observation()) == (0, 1, 2, 4, 0)


def test_discretise_sums_queues_per_axis() -> None:
    agent = QLearningAgent({"queue_mode": "axis", "queue_bins": [2, 4, 7, 11, 16, 25]})
    # N+S = 0+2 = 2 -> level 1; E+W = 5+25 = 30 -> level 6; phase 4
    assert agent.discretise(observation(phase=4)) == (1, 6, 4)


def test_unknown_queue_mode_is_rejected() -> None:
    with pytest.raises(ValueError):
        QLearningAgent({"queue_mode": "lane"})


@pytest.mark.parametrize("name", ["queue_bins", "time_bins"])
@pytest.mark.parametrize(
    ("values", "match"),
    [
        ([-1, 2, 4], "non-negative"),
        ([0, float("nan"), 4], "finite"),
        ([0, float("inf"), 4], "finite"),
        ([0, 2, 2], "strictly increasing"),
        ([0, 4, 2], "strictly increasing"),
    ],
)
def test_bin_edges_must_be_finite_non_negative_and_strictly_increasing(
    name: str, values: list[float], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        QLearningAgent({name: values})


def test_sarsa_inherits_bin_validation() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        SarsaAgent({"queue_bins": [-1, 2, 4]})


def test_s1_adds_time_in_phase_bin() -> None:
    agent = QLearningAgent(
        {"state": "S1", "queue_mode": "approach", "queue_bins": [1, 4, 10, 20], "time_bins": [10, 20, 40]}
    )
    assert agent.discretise(observation(time_in_phase=12.0)) == (0, 1, 2, 4, 0, 1)


def test_s2_is_rejected() -> None:
    with pytest.raises(ValueError):
        QLearningAgent({"state": "S2"})


def test_act_returns_a_green_phase_number() -> None:
    agent = QLearningAgent({"seed": 3})
    agent.reset()
    for _ in range(20):
        assert agent.act(observation()) in GREEN_PHASES


def test_allowed_phases_restrict_actions_and_table_width() -> None:
    agent = QLearningAgent({"allowed_phases": [0, 4], "seed": 5})
    agent.reset()
    for _ in range(30):
        assert agent.act(observation()) in (0, 4)
    assert all(values.shape == (2,) for values in agent.q_table.values())


def test_invalid_allowed_phases_are_rejected() -> None:
    with pytest.raises(ValueError):
        QLearningAgent({"allowed_phases": [0, 1]})  # 1 is a yellow phase
    with pytest.raises(ValueError):
        QLearningAgent({"allowed_phases": [0, 0]})


def test_switch_before_min_green_is_credited_as_hold() -> None:
    agent = greedy_agent(allowed_phases=[0, 4], min_green=5)
    # Phase 0 has run 3 s: a request for 4 is ignored by the environment.
    early = observation(phase=0, time_in_phase=3.0)
    assert agent._executed_action(early, 1) == 0
    # After min_green the request is executed as chosen.
    late = observation(phase=0, time_in_phase=12.0)
    assert agent._executed_action(late, 1) == 1
    # A phase outside allowed_phases (e.g. a forced left green) is left alone.
    forced = observation(phase=2, time_in_phase=3.0)
    assert agent._executed_action(forced, 1) == 1


def test_td_update_matches_formula() -> None:
    agent = greedy_agent()
    agent.reset()
    first = observation(queues=(0, 0, 0, 0), waiting=(0.0, 0.0, 0.0, 0.0))
    second = observation(queues=(2, 2, 2, 2), waiting=(10.0, 10.0, 10.0, 10.0))

    phase = agent.act(first)
    action = GREEN_PHASES.index(phase)
    agent.act(second)

    reward = -(1.0 * 8 + 0.1 * 40.0)  # -12
    expected = 0.5 * (reward + 0.9 * 0.0 - 0.0)
    q = agent.q_table[agent.discretise(first)]
    assert q[action] == pytest.approx(expected)
    assert agent.updates == 1


def test_reward_matches_environment_formula() -> None:
    agent = greedy_agent()
    obs = observation()
    assert agent.reward(obs) == pytest.approx(-(obs.total_queue + 0.1 * obs.total_waiting))


def test_reset_drops_pending_transition_and_decays_epsilon() -> None:
    agent = QLearningAgent({"epsilon_start": 1.0, "epsilon_end": 0.1, "epsilon_decay": 0.5})
    agent.reset()
    assert agent.epsilon == 1.0  # first episode is not decayed
    agent.act(observation())
    agent.reset()
    assert agent.epsilon == 0.5
    agent.act(observation())
    assert agent.updates == 0  # no update across the episode boundary
    for _ in range(10):
        agent.reset()
    assert agent.epsilon == 0.1


def test_greedy_evaluation_does_not_learn() -> None:
    agent = greedy_agent()
    agent.explore = False
    agent.reset()
    agent.act(observation())
    agent.act(observation(queues=(5, 5, 5, 5)))
    assert agent.updates == 0
    assert agent.q_table == {}
    assert agent.unseen_greedy_states == 2


def test_save_and_load_round_trip(tmp_path) -> None:
    agent = greedy_agent(state="S1", seed=7)
    agent.reset()
    for queues in [(0, 0, 0, 0), (3, 1, 0, 2), (12, 4, 1, 0), (25, 0, 0, 9)]:
        agent.act(observation(queues=queues))

    path = agent.save(tmp_path / "ckpt")
    assert path.name == "checkpoint.npz"

    restored = QLearningAgent.load(tmp_path / "ckpt")
    assert restored.config() == agent.config()
    assert restored.updates == agent.updates
    assert set(restored.q_table) == set(agent.q_table)
    for key, values in agent.q_table.items():
        np.testing.assert_allclose(restored.q_table[key], values)


def test_save_and_load_restores_rng_state(tmp_path) -> None:
    agent = QLearningAgent(
        {"seed": 11, "epsilon_start": 0.6, "epsilon_end": 0.1, "epsilon_decay": 0.9}
    )
    agent.reset()
    for queues in [(0, 0, 0, 0), (3, 1, 0, 2), (12, 4, 1, 0)]:
        agent.act(observation(queues=queues))

    agent.save(tmp_path)
    saved_state = agent._rng.bit_generator.state
    expected = agent._rng.random(5)
    expected_python = random.random()
    expected_numpy = np.random.random()
    restored = QLearningAgent.load(tmp_path)

    assert restored._rng.bit_generator.state == saved_state
    np.testing.assert_array_equal(restored._rng.random(5), expected)
    assert random.random() == expected_python
    assert np.random.random() == expected_numpy


def test_legacy_checkpoint_without_rng_state_still_loads(tmp_path) -> None:
    agent = QLearningAgent({"seed": 13})
    agent.reset()
    agent.act(observation())
    checkpoint = agent.save(tmp_path)

    with np.load(checkpoint, allow_pickle=False) as data:
        payload = {
            key: data[key]
            for key in data.files
            if key not in {"rng_state", "numpy_generator_state"}
        }
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    np.savez(legacy / "checkpoint.npz", **payload)

    restored = QLearningAgent.load(legacy)
    expected = np.random.default_rng(agent.seed)
    assert restored._rng.bit_generator.state == expected.bit_generator.state
    assert restored.updates == agent.updates


def test_empty_agent_saves_and_loads(tmp_path) -> None:
    QLearningAgent({}).save(tmp_path)
    restored = QLearningAgent.load(tmp_path)
    assert restored.q_table == {}
