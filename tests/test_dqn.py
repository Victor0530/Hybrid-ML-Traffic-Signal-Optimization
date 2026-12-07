"""Unit tests for the DQN and Double DQN agents (no SUMO needed)."""

from __future__ import annotations

import random
from dataclasses import replace

import numpy as np
import pytest
import torch

pytest.importorskip("traci")

from src.reinforcement.agents import available_agents, make_agent
from src.reinforcement.dqn import DQNAgent, DoubleDQNAgent
from src.reinforcement.environment import GREEN_PHASES, Observation


def observation(
    queues=(0, 2, 5, 25),
    phase=0,
    time_in_phase=12.0,
    waiting=(0.0, 10.0, 20.0, 30.0),
    simulation_time=15.0,
):
    return Observation(
        simulation_time=simulation_time,
        phase=phase,
        time_in_phase=time_in_phase,
        phase_duration=9999.0,
        counts=(1, 3, 6, 26),
        queues=queues,
        speeds=(10.0, 8.0, 5.0, 1.0),
        waiting=waiting,
    )


def small_agent(agent_class=DQNAgent, **overrides):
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
    }
    params.update(overrides)
    return agent_class(params)


def test_agents_are_registered() -> None:
    assert "dqn" in available_agents()
    assert "double_dqn" in available_agents()
    assert "hybrid_dqn" in available_agents()
    assert isinstance(make_agent("dqn", {"state": "S0", "seed": 1}), DQNAgent)
    assert isinstance(make_agent("double_dqn", {"state": "S0", "seed": 1}), DoubleDQNAgent)


def test_double_dqn_uses_a_different_target_rule() -> None:
    assert DQNAgent.double is False
    assert DoubleDQNAgent.double is True
    assert DoubleDQNAgent.name == "double_dqn"


def test_s2_is_a_legacy_alias_for_s1p() -> None:
    agent = small_agent(state="S2")
    assert agent.state == "S1P"
    assert agent.input_dim == 25
    assert agent.encode(
        replace(observation(), predictions=(1.0, 2.0, 3.0, 4.0))
    ).shape == (25,)
    with pytest.raises(ValueError):
        agent.encode(observation())


def test_s0p_encode_uses_predictions_without_time_in_phase() -> None:
    agent = small_agent(state="S0P")
    assert agent.state == "S0P"
    assert agent.input_dim == 24

    obs = observation()
    predictions = (1.0, 2.0, 3.0, 4.0)
    encoded = agent.encode(replace(obs, predictions=predictions))
    assert encoded.shape == (24,)
    np.testing.assert_allclose(
        encoded,
        obs.as_vector("S0P", predictions=predictions),
    )
    with pytest.raises(ValueError):
        agent.encode(observation())

    s1p = small_agent(state="S1P")
    assert s1p.encode(replace(obs, predictions=predictions)).shape == (25,)
    with pytest.raises(ValueError):
        s1p.encode(observation())


def test_unsupported_states_are_rejected() -> None:
    with pytest.raises(ValueError):
        DQNAgent({"state": "S3"})


def test_encode_shapes_follow_the_contract() -> None:
    assert small_agent(state="S0").encode(observation()).shape == (20,)
    assert small_agent(state="S1").encode(observation()).shape == (21,)


def test_reward_matches_environment_formula() -> None:
    agent = small_agent()
    obs = observation()
    assert agent.reward(obs) == pytest.approx(-(obs.total_queue + 0.1 * obs.total_waiting))


def test_act_returns_a_green_phase_number() -> None:
    agent = small_agent(epsilon_start=0.0)
    agent.reset()
    for _ in range(20):
        assert agent.act(observation()) in GREEN_PHASES


def test_allowed_phases_restrict_the_action_set() -> None:
    agent = small_agent(allowed_phases=[0, 4])
    agent.reset()
    for _ in range(20):
        assert agent.act(observation()) in (0, 4)
    assert agent.n_actions == 2
    assert agent.online.net[-1].out_features == 2


def test_invalid_allowed_phases_are_rejected() -> None:
    with pytest.raises(ValueError):
        DQNAgent({"allowed_phases": [0, 1]})  # 1 is a yellow phase
    with pytest.raises(ValueError):
        DQNAgent({"allowed_phases": [0, 0]})


def test_sequence_records_transitions_and_updates_after_a_full_batch() -> None:
    agent = small_agent()
    agent.reset()
    agent.act(observation())
    assert agent.transitions == 0
    assert agent.updates == 0

    agent.act(observation(queues=(1, 1, 1, 1)))
    assert agent.transitions == 1
    assert agent.updates == 0

    agent.act(observation(queues=(2, 2, 2, 2)))
    assert agent.transitions == 2
    assert agent.updates == 1


def test_reset_drops_the_pending_transition() -> None:
    agent = small_agent()
    agent.reset()
    agent.act(observation())
    agent.reset()
    agent.act(observation())
    assert agent.transitions == 0
    assert agent.updates == 0


def test_epsilon_decays_once_per_episode_and_floors() -> None:
    agent = small_agent(
        epsilon_start=1.0,
        epsilon_end=0.2,
        epsilon_decay=0.5,
        batch_size=4,
        replay_size=10,
    )
    agent.reset()
    assert agent.epsilon == 1.0
    agent.reset()
    assert agent.epsilon == 0.5
    agent.reset()
    assert agent.epsilon == pytest.approx(0.25)
    agent.reset()
    assert agent.epsilon == 0.2
    agent.reset()
    assert agent.epsilon == 0.2


def test_greedy_evaluation_does_not_learn() -> None:
    agent = small_agent()
    agent.explore = False
    agent.reset()
    for _ in range(10):
        agent.act(observation())
    assert agent.transitions == 0
    assert agent.updates == 0
    assert agent._size == 0


def test_switch_before_min_green_is_credited_as_hold() -> None:
    agent = small_agent(allowed_phases=[0, 4], min_green=5.0)
    early = observation(phase=0, time_in_phase=3.0)
    assert agent._executed_action(early, 1) == 0
    late = observation(phase=0, time_in_phase=12.0)
    assert agent._executed_action(late, 1) == 1
    forced = observation(phase=2, time_in_phase=3.0)
    assert agent._executed_action(forced, 1) == 1


def test_min_hold_forces_a_hold_until_the_green_is_old_enough() -> None:
    agent = small_agent(allowed_phases=[0, 4], min_green=5.0, min_hold=30.0)
    assert agent._forced_action(observation(phase=0, time_in_phase=20.0)) == 0
    assert agent._forced_action(observation(phase=4, time_in_phase=29.9)) == 1
    assert agent._forced_action(observation(phase=0, time_in_phase=30.0)) is None


def test_max_red_forces_the_waiting_axis() -> None:
    agent = small_agent(allowed_phases=[0, 4], min_hold=30.0, max_red=120.0)
    agent._served_axis = "NS"
    agent._served_since = 0.0
    waiting = observation(phase=0, time_in_phase=150.0, simulation_time=150.0)
    assert agent.waiting_red_seconds(waiting) == pytest.approx(150.0)
    assert agent._forced_action(waiting) == 1

    # The reverse direction maps back to the north-south through green.
    agent._served_axis = "EW"
    agent._served_since = 0.0
    waiting = observation(phase=4, time_in_phase=150.0, simulation_time=150.0)
    assert agent._forced_action(waiting) == 0


def test_served_axis_tracking_restarts_on_an_axis_change() -> None:
    agent = small_agent()
    agent._track_served_axis(observation(phase=0, simulation_time=5.0))
    assert (agent._served_axis, agent._served_since) == ("NS", 5.0)
    agent._track_served_axis(observation(phase=2, simulation_time=25.0))
    assert (agent._served_axis, agent._served_since) == ("NS", 5.0)
    agent._track_served_axis(observation(phase=4, simulation_time=40.0))
    assert (agent._served_axis, agent._served_since) == ("EW", 40.0)


def test_negative_green_duration_constraints_are_rejected() -> None:
    with pytest.raises(ValueError):
        DQNAgent({"min_hold": -1})
    with pytest.raises(ValueError):
        DQNAgent({"max_red": -1})


def test_double_dqn_target_uses_online_argmax_and_target_value() -> None:
    agent = small_agent()
    # Zero every weight, then set only the output biases. With a zero input
    # the network returns its output bias.
    with torch.no_grad():
        for parameter in list(agent.online.parameters()) + list(agent.target.parameters()):
            parameter.zero_()
        agent.online.net[-1].bias.copy_(torch.tensor([0.0, 10.0, 0.0, 0.0]))
        agent.target.net[-1].bias.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]))

    next_states = torch.zeros(1, agent.input_dim)
    rewards = torch.tensor([5.0])
    dones = torch.tensor([0.0])

    single = agent.target_values(next_states, rewards, dones)
    # DQN: max target Q = 4 -> 5 + 0.9 * 4
    assert single.item() == pytest.approx(8.6, rel=1e-6)

    agent.double = True
    double = agent.target_values(next_states, rewards, dones)
    # Double DQN: online argmax = 1, target Q(s', 1) = 2 -> 5 + 0.9 * 2
    assert double.item() == pytest.approx(6.8, rel=1e-6)


def test_target_network_syncs_every_configured_number_of_updates() -> None:
    agent = small_agent(target_update_steps=2)
    agent.reset()
    for _ in range(4):
        agent.act(observation())
    assert agent.updates == 2
    for online, target in zip(agent.online.state_dict().values(), agent.target.state_dict().values()):
        assert torch.equal(online, target)


def test_save_and_load_round_trip(tmp_path) -> None:
    agent = small_agent(state="S1", seed=7)
    agent.reset()
    for queues in [(0, 0, 0, 0), (3, 1, 0, 2), (12, 4, 1, 0), (25, 0, 0, 9)]:
        agent.act(observation(queues=queues))

    path = agent.save(tmp_path / "ckpt")
    assert path.name == "checkpoint.pt"

    restored = DQNAgent.load(tmp_path / "ckpt")
    assert restored.config() == agent.config()
    assert restored.updates == agent.updates
    assert restored.transitions == agent.transitions
    assert restored.epsilon == pytest.approx(agent.epsilon)
    for online, target in zip(agent.online.state_dict().values(), restored.online.state_dict().values()):
        assert torch.equal(online, target)


def test_double_dqn_save_and_load_round_trip(tmp_path) -> None:
    agent = small_agent(DoubleDQNAgent, seed=3)
    agent.reset()
    for _ in range(4):
        agent.act(observation())
    agent.save(tmp_path)
    restored = DoubleDQNAgent.load(tmp_path)
    assert isinstance(restored, DoubleDQNAgent)
    assert restored.config() == agent.config()


def test_save_and_load_restores_rng_state(tmp_path) -> None:
    agent = small_agent(seed=11)
    agent.reset()
    for queues in [(0, 0, 0, 0), (3, 1, 0, 2), (12, 4, 1, 0)]:
        agent.act(observation(queues=queues))

    agent.save(tmp_path)
    saved_state = agent._rng.bit_generator.state
    expected_local = agent._rng.random(5)
    expected_python = random.random()
    expected_numpy = np.random.random()
    expected_torch = torch.rand(4)
    restored = DQNAgent.load(tmp_path)

    assert restored._rng.bit_generator.state == saved_state
    np.testing.assert_array_equal(restored._rng.random(5), expected_local)
    assert random.random() == expected_python
    assert np.random.random() == expected_numpy
    assert torch.equal(torch.rand(4), expected_torch)


def test_legacy_checkpoint_without_rng_state_still_loads(tmp_path) -> None:
    agent = small_agent(seed=13)
    agent.reset()
    agent.act(observation())
    checkpoint = agent.save(tmp_path)

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    payload.pop("rng_state", None)
    payload.pop("numpy_generator_state", None)
    legacy = tmp_path / "legacy.pt"
    torch.save(payload, legacy)

    restored = DQNAgent.load(legacy)
    expected = np.random.default_rng(agent.seed)
    assert restored._rng.bit_generator.state == expected.bit_generator.state
    assert restored.updates == agent.updates
    assert restored.transitions == agent.transitions


def test_empty_agent_saves_and_loads(tmp_path) -> None:
    DQNAgent({}).save(tmp_path)
    restored = DQNAgent.load(tmp_path)
    assert restored.updates == 0
    assert restored.transitions == 0
