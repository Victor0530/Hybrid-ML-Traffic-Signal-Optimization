"""Classical actuated traffic-signal baseline.

A hand-written, non-learning controller on the same interface as the RL
agents. At every 15 s decision it holds the served through green while that
axis still has queued vehicles and gaps out to the other through green once
the served axis queue empties, subject to ``min_green`` and ``max_green``
bounds. Gap-out is evaluated only at the 15 s decision interval, using queue
presence (halting vehicles on both approaches of the served axis) as the
detector call, so it adds no extra simulation steps. When both axes are empty
it holds to avoid chatter until ``max_green`` forces the switch.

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
# Through green per axis; phases 0-3 serve north-south, 4-7 east-west.
THROUGH_GREEN = {"NS": 0, "EW": 4}


class ActuatedAgent:
    """Classical gap-out controller with the shared min/max green guards."""

    name = "actuated"

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        settings = dict(config or {})
        self.min_green = float(settings.get("min_green", 10.0))
        self.max_green = float(settings.get("max_green", 45.0))
        if self.min_green < 0:
            raise ValueError("min_green must be non-negative")
        if self.max_green < self.min_green:
            raise ValueError("max_green must be >= min_green")
        # Diagnostics only: the rule itself is driven by the observation.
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

        elapsed = float(observation.time_in_phase)
        if elapsed < self.min_green:
            # Minimum green: hold the served axis regardless of demand.
            return THROUGH_GREEN[axis]

        other = "EW" if axis == "NS" else "NS"
        if elapsed >= self.max_green:
            # Maximum green: force the switch even if the served axis queues.
            return THROUGH_GREEN[other]

        if self._axis_queue(observation, axis) == 0:
            if self._axis_queue(observation, other) > 0:
                return THROUGH_GREEN[other]
            # Both axes empty: hold to avoid chatter until max_green.
        return THROUGH_GREEN[axis]

    @staticmethod
    def _axis_queue(observation: Observation, axis: str) -> float:
        queues = observation.queues
        if axis == "NS":
            return float(queues[0] + queues[1])
        return float(queues[2] + queues[3])

    def save(self, path: str | Path) -> None:
        # The baseline is stateless and hand-written, so the checkpoint is
        # only a marker; nothing here is learned.
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        (target / CHECKPOINT_NAME).write_text(
            json.dumps(
                {
                    "agent": self.name,
                    "min_green": self.min_green,
                    "max_green": self.max_green,
                }
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "ActuatedAgent":
        return cls()
