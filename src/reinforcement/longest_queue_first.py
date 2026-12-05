"""Longest-queue-first (LQF) heuristic traffic-signal controller.

This is a non-learning baseline on the same interface as the RL agents: every
15 s it may hold the current through green or switch to the other axis. The
axis with the longer total queue gets priority, subject to the same minimum
green and maximum red guards used by the tabular agents. It answers the
question "does RL beat a trivial greedy policy on the same observations?".

The controller has no trainable parameters; ``save`` writes a small marker so
the shared evaluation code can treat it like the other agents.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from src.reinforcement.environment import Observation
from src.reinforcement.q_learning import axis_of_phase

CHECKPOINT_NAME = "policy.json"


class LongestQueueFirstAgent:
    """Greedy axis controller with the shared safety guards."""

    name = "longest_queue_first"

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        settings = dict(config or {})
        self.min_hold = float(settings.get("min_hold", 30.0))
        self.max_red = float(settings.get("max_red", 120.0))
        self._served_axis: str | None = None
        self._served_since: float | None = None

    def reset(self) -> None:
        self._served_axis = None
        self._served_since = None

    def act(self, observation: Observation) -> int:
        axis = axis_of_phase(observation.phase)
        if self._served_axis != axis:
            self._served_axis = axis
            self._served_since = float(observation.simulation_time)

        north_south = float(observation.queues[0] + observation.queues[1])
        east_west = float(observation.queues[2] + observation.queues[3])
        target = axis

        if observation.time_in_phase >= self.min_hold:
            red_seconds = float(observation.simulation_time) - float(
                self._served_since or observation.simulation_time
            )
            if red_seconds >= self.max_red:
                target = "EW" if axis == "NS" else "NS"
            elif east_west > north_south:
                target = "EW"
            elif north_south > east_west:
                target = "NS"

        return 0 if target == "NS" else 4

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        (target / CHECKPOINT_NAME).write_text(
            json.dumps({"agent": self.name}), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "LongestQueueFirstAgent":
        return cls()
