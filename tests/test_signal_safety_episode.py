"""Full-episode signal-safety test against a real SUMO instance.

This is intentionally an integration test: it starts SUMO through the RL
environment, drives an adversarial through-green policy and checks the
phase-transition invariants that protect the junction from unsafe switches.
"""

from __future__ import annotations

import math

import pytest

traci = pytest.importorskip("traci")

from src.reinforcement.environment import GREEN_PHASES, TrafficEnvironment

SCENARIO = "low"
SEED = 42
DURATION = 900  # short enough for a routine integration run
PHASE_TOLERANCE = 1e-6
THROUGH_GREENS = (0, 4)


class OppositeThroughGreenPolicy:
    """Request phase 0, then phase 4, on every decision.

    The environment must insert the native yellow/protected-left clearance
    path between the two conflicting through greens; requesting them directly
    makes any unsafe or overlong green visible in the phase trace.
    """

    def __init__(self) -> None:
        self.step_index = 0

    def reset(self) -> None:
        self.step_index = 0

    def act(self, observation) -> int:
        action = THROUGH_GREENS[self.step_index % len(THROUGH_GREENS)]
        self.step_index += 1
        return action


def _green_runs(
    commands: list[tuple[float, int]], end_time: float
) -> list[tuple[int, float, float]]:
    """Return contiguous green intervals from the commanded phase trace."""
    runs: list[tuple[int, float, float]] = []
    for index, (start, phase) in enumerate(commands):
        end = commands[index + 1][0] if index + 1 < len(commands) else end_time
        if phase in GREEN_PHASES and end > start:
            runs.append((phase, start, end))
    return runs


@pytest.mark.integration
def test_full_episode_signal_safety(monkeypatch, sumo_available) -> None:
    commands: list[tuple[float, int]] = []
    original_set_phase = traci.trafficlight.setPhase

    def record_set_phase(tls_id, phase) -> None:
        commands.append((float(traci.simulation.getTime()), int(phase)))
        original_set_phase(tls_id, phase)

    monkeypatch.setattr(traci.trafficlight, "setPhase", record_set_phase)

    environment = TrafficEnvironment(
        scenario=SCENARIO,
        seed=SEED,
        duration=DURATION,
    )
    policy = OppositeThroughGreenPolicy()
    observations = []
    rewards = []
    final = None
    route_path = None
    try:
        observation = environment.reset()
        route_path = environment._route_path
        assert route_path is not None and route_path.exists()
        policy.reset()
        observations.append(observation)
        while True:
            result = environment.step(policy.act(observation))
            observations.append(result.observation)
            rewards.append(result.reward)
            final = result
            observation = result.observation
            if result.terminated or result.truncated:
                break
            # A correctly configured episode has DURATION / decision_interval
            # steps; this guard only prevents an infinite loop on a bug.
            if len(observations) > DURATION // int(environment.decision_interval) + 5:
                pytest.fail("episode did not terminate within its configured duration")
    finally:
        environment.close()

    assert final is not None
    assert final.terminated is True
    assert final.truncated is False
    assert final.info["simulation_time"] == pytest.approx(float(DURATION))
    assert environment._started is False
    assert route_path is not None
    assert not route_path.exists()
    assert len(commands) > 0

    # Every phase observed by the agent and every phase commanded internally
    # must be one of the eight phases in the native programme.
    assert all(0 <= observation.phase < 8 for observation in observations)
    assert all(0 <= phase < 8 for _, phase in commands)

    # No green may stay active beyond max_green plus the decision interval
    # (the environment can only force a switch at a decision boundary).
    max_allowed = (
        environment.max_green + environment.decision_interval + PHASE_TOLERANCE
    )
    green_runs = _green_runs(commands, float(DURATION))
    assert green_runs, "the episode never ran a green phase"
    # The adversarial policy must actually have forced both conflicting
    # through greens, not just stayed in the initial phase.
    assert {0, 4}.issubset({phase for phase, _, _ in green_runs})
    for phase, start, end in green_runs:
        assert end - start <= max_allowed, (
            f"green phase {phase} lasted {end - start:.1f}s "
            f"(max allowed {max_allowed:.1f}s)"
        )

    # A completed green that was intentionally left for another phase must
    # have received at least min_green. The final green is excluded because
    # the episode simply ends while it is still running.
    completed_runs = [run for run in green_runs if run[2] < DURATION - PHASE_TOLERANCE]
    for phase, start, end in completed_runs:
        assert end - start >= environment.min_green - PHASE_TOLERANCE, (
            f"green phase {phase} was switched after only "
            f"{end - start:.1f}s (min green {environment.min_green:.1f}s)"
        )

    # No junction gridlock or unsafe insertion: SUMO must not have teleported
    # any vehicle during the episode.
    assert final.info["teleports"] == 0
    assert environment._teleports == 0

    # Rewards and the aggregate episode metrics must be finite.
    assert all(math.isfinite(float(reward)) for reward in rewards)
    assert math.isfinite(float(sum(rewards)))
    metrics = final.info.get("episode_metrics")
    assert metrics, "the terminating step did not expose aggregate metrics"
    for name, value in metrics.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            assert math.isfinite(float(value)), f"non-finite episode metric {name}={value!r}"
