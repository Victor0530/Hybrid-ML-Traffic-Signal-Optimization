"""Regression tests for max-green action labels (no SUMO needed).

The environment forces the next green once a green has run ``max_green``
seconds, ignoring the agent's request. For the through-green action space
``[0, 4]`` that forced phase is 2 or 6, which has no action index: recording
the requested hold as the action would corrupt the TD transition. These tests
pin the agent-side mirror of that rule and the resulting skip.
"""

from __future__ import annotations

import pytest

pytest.importorskip("traci")

from src.reinforcement.dqn import DQNAgent
from src.reinforcement.environment import GREEN_PHASES, Observation, load_rl_config
from src.reinforcement.q_learning import QLearningAgent
from src.reinforcement.sarsa import SarsaAgent

MAX_GREEN = 60.0


def observation(
    phase: int = 0,
    time_in_phase: float = 12.0,
    simulation_time: float = 15.0,
) -> Observation:
    return Observation(
        simulation_time=simulation_time,
        phase=phase,
        time_in_phase=time_in_phase,
        phase_duration=9999.0,
        counts=(1, 3, 6, 26),
        queues=(0, 2, 5, 25),
        speeds=(10.0, 8.0, 5.0, 1.0),
        waiting=(0.0, 10.0, 20.0, 30.0),
    )


def dqn_agent(**overrides) -> DQNAgent:
    params = {
        "state": "S0",
        "batch_size": 2,
        "replay_size": 10,
        "hidden_sizes": [8],
        "epsilon_start": 0.0,
        "epsilon_end": 0.0,
        "learning_rate": 0.001,
        "gamma": 0.9,
        "seed": 1,
        "reward_alpha": 1.0,
        "reward_beta": 0.1,
        "allowed_phases": [0, 4],
        "min_green": 5.0,
        "max_green": MAX_GREEN,
    }
    params.update(overrides)
    return DQNAgent(params)


def tabular_agent(agent_class=QLearningAgent, **overrides):
    params = {
        "state": "S1",
        "queue_mode": "relative",
        "allowed_phases": [0, 4],
        "learning_rate": 0.5,
        "gamma": 0.9,
        "epsilon_start": 0.0,
        "epsilon_end": 0.0,
        "seed": 1,
        "reward_alpha": 1.0,
        "reward_beta": 0.1,
        "min_green": 5.0,
        "max_green": MAX_GREEN,
    }
    params.update(overrides)
    return agent_class(params)


def test_agents_read_max_green_from_the_environment_contract() -> None:
    configured = float(load_rl_config()["environment"]["max_green"])
    assert configured == pytest.approx(MAX_GREEN)
    assert DQNAgent({}).max_green == pytest.approx(configured)
    assert QLearningAgent({}).max_green == pytest.approx(configured)


def test_dqn_hold_at_max_green_has_no_action_label() -> None:
    agent = dqn_agent()
    at_boundary = observation(phase=0, time_in_phase=MAX_GREEN)
    assert agent._executed_action(at_boundary, 0) is None

    ew_boundary = observation(phase=4, time_in_phase=MAX_GREEN)
    assert agent._executed_action(ew_boundary, 1) is None

    # One second earlier the hold is still executed and keeps its index.
    before = observation(phase=0, time_in_phase=MAX_GREEN - 1)
    assert agent._executed_action(before, 0) == 0
    ew_before = observation(phase=4, time_in_phase=MAX_GREEN - 1)
    assert agent._executed_action(ew_before, 1) == 1


def test_dqn_forced_phase_maps_to_an_action_when_all_greens_are_allowed() -> None:
    agent = dqn_agent(allowed_phases=list(GREEN_PHASES))
    at_boundary = observation(phase=0, time_in_phase=MAX_GREEN)
    index = agent._executed_action(at_boundary, 0)
    assert index == GREEN_PHASES.index(2)
    assert agent.allowed_phases[index] == 2

    ew_boundary = observation(phase=4, time_in_phase=MAX_GREEN)
    index = agent._executed_action(ew_boundary, 2)
    assert index == GREEN_PHASES.index(6)
    assert agent.allowed_phases[index] == 6

    # The forced sequence wraps from the last left green back to phase 0.
    wrap = observation(phase=6, time_in_phase=MAX_GREEN)
    assert agent._executed_action(wrap, 3) == GREEN_PHASES.index(0)


def test_q_learning_hold_at_max_green_has_no_action_label() -> None:
    agent = tabular_agent()
    # In relative mode action 0 is "hold the served axis" for either green.
    assert agent._executed_action(observation(phase=0, time_in_phase=MAX_GREEN), 0) is None
    assert agent._executed_action(observation(phase=4, time_in_phase=MAX_GREEN), 0) is None

    assert agent._executed_action(observation(phase=0, time_in_phase=MAX_GREEN - 1), 0) == 0
    assert agent._executed_action(observation(phase=4, time_in_phase=MAX_GREEN - 1), 0) == 0


def test_q_learning_forced_phase_maps_to_an_action_when_all_greens_are_allowed() -> None:
    agent = tabular_agent(queue_mode="axis", allowed_phases=list(GREEN_PHASES))
    at_boundary = observation(phase=0, time_in_phase=MAX_GREEN)
    index = agent._executed_action(at_boundary, 0)
    assert index == agent.allowed_phases.index(2)
    assert agent.phase_for(index, at_boundary) == 2


def test_dqn_act_does_not_store_a_false_hold_at_the_boundary(monkeypatch) -> None:
    agent = dqn_agent()
    agent.reset()
    monkeypatch.setattr(agent, "_select_action", lambda state: 0)

    assert agent.act(observation(phase=0, time_in_phase=MAX_GREEN)) == 0
    assert agent._previous is None
    assert agent.transitions == 0

    # The following decision has no pending pair, so it cannot learn from the
    # transition that was skipped.
    agent.act(observation(phase=0, time_in_phase=15.0))
    assert agent._previous is not None
    assert agent.transitions == 0
    assert agent.updates == 0


def test_q_learning_act_does_not_store_a_false_hold_at_the_boundary(monkeypatch) -> None:
    agent = tabular_agent()
    agent.reset()
    monkeypatch.setattr(agent, "_select_action", lambda state: 0)

    assert agent.act(observation(phase=0, time_in_phase=MAX_GREEN)) == 0
    assert agent._previous is None

    agent.act(observation(phase=0, time_in_phase=15.0))
    assert agent.updates == 0


def test_sarsa_skips_the_update_at_the_max_green_boundary(monkeypatch) -> None:
    agent = tabular_agent(SarsaAgent)
    agent.reset()
    monkeypatch.setattr(agent, "_select_action", lambda state: 0)

    # Establish a real pending pair below max_green (phase 4 held).
    assert agent.act(observation(phase=4, time_in_phase=15.0)) == 4
    assert agent._previous is not None
    assert agent.updates == 0

    # At the boundary the environment runs phase 6, not the requested hold:
    # SARSA has no next action to bootstrap from, so it drops the pending pair.
    assert agent.act(observation(phase=4, time_in_phase=MAX_GREEN)) == 4
    assert agent._previous is None
    assert agent.updates == 0

    # The skipped transition is not revived on the next decision.
    agent.act(observation(phase=4, time_in_phase=15.0))
    assert agent.updates == 0
