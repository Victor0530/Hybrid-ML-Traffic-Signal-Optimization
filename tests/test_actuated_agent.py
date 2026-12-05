"""Hermetic tests for the classical actuated baseline (no SUMO needed)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Sequence

import pytest

pytest.importorskip("traci")

from src.reinforcement.actuated import ActuatedAgent
from src.reinforcement.agents import available_agents, make_agent


def observation(
    phase: int = 0,
    time_in_phase: float = 0.0,
    queues: Sequence[float] = (0, 0, 0, 0),
) -> SimpleNamespace:
    """Minimal observation with the fields ActuatedAgent reads."""
    return SimpleNamespace(
        simulation_time=float(time_in_phase),
        phase=phase,
        time_in_phase=float(time_in_phase),
        phase_duration=9999.0,
        counts=(0, 0, 0, 0),
        queues=tuple(float(value) for value in queues),
        speeds=(0.0, 0.0, 0.0, 0.0),
        waiting=(0.0, 0.0, 0.0, 0.0),
    )


def test_agent_is_registered() -> None:
    assert "actuated" in available_agents()
    agent = make_agent("actuated", {"min_green": 10, "max_green": 45})
    assert isinstance(agent, ActuatedAgent)


def test_holds_ns_before_min_green() -> None:
    agent = ActuatedAgent({"min_green": 10, "max_green": 45})
    agent.reset()

    # The EW queue is larger, but the served NS axis still has its minimum.
    assert agent.act(observation(phase=0, time_in_phase=5.0, queues=(1, 0, 5, 5))) == 0


def test_gaps_out_to_ew_when_served_axis_queue_empties() -> None:
    agent = ActuatedAgent({"min_green": 10, "max_green": 45})
    agent.reset()

    # Minimum served, NS approaches empty, EW has waiting vehicles -> gap out.
    assert agent.act(observation(phase=0, time_in_phase=15.0, queues=(0, 0, 2, 3))) == 4


def test_forces_switch_at_max_green_even_with_a_queue() -> None:
    agent = ActuatedAgent({"min_green": 10, "max_green": 45})
    agent.reset()

    assert agent.act(observation(phase=0, time_in_phase=45.0, queues=(5, 4, 0, 0))) == 4


def test_holds_when_both_axes_are_empty() -> None:
    agent = ActuatedAgent({"min_green": 10, "max_green": 45})
    agent.reset()

    # No demand anywhere: holding avoids chatter below max_green.
    assert agent.act(observation(phase=0, time_in_phase=20.0, queues=(0, 0, 0, 0))) == 0
    assert agent.act(observation(phase=0, time_in_phase=30.0, queues=(0, 0, 0, 0))) == 0


def test_returns_ew_green_and_holds_while_ew_queue_is_non_empty() -> None:
    agent = ActuatedAgent({"min_green": 10, "max_green": 45})
    agent.reset()

    assert agent.act(observation(phase=4, time_in_phase=20.0, queues=(0, 0, 3, 2))) == 4


def test_save_writes_marker_and_load_returns_a_fresh_agent(tmp_path) -> None:
    agent = ActuatedAgent({"min_green": 12, "max_green": 50})
    agent.save(tmp_path / "actuated")

    marker = tmp_path / "actuated" / "policy.json"
    payload = json.loads(marker.read_text(encoding="utf-8"))
    assert payload["agent"] == "actuated"
    assert payload["min_green"] == pytest.approx(12.0)
    assert payload["max_green"] == pytest.approx(50.0)

    loaded = ActuatedAgent.load(tmp_path / "actuated")
    assert isinstance(loaded, ActuatedAgent)
    assert loaded.min_green == pytest.approx(10.0)
    assert loaded.max_green == pytest.approx(45.0)


def test_rejects_inverted_green_bounds() -> None:
    with pytest.raises(ValueError):
        ActuatedAgent({"min_green": 60, "max_green": 45})
