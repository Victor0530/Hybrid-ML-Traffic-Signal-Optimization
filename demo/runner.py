"""Live SUMO episodes for the Streamlit demo.

The runner is deliberately Streamlit-free.  It wraps the project's existing
``TrafficEnvironment`` and agents, exposes a small frame callback, and returns
the same aggregate traffic metrics used by the final evaluation.
"""

from __future__ import annotations

import time
from typing import Any, Callable

from demo.config import (
    CONTROLLERS,
    DEMO_SEEDS,
    DURATIONS,
    RESERVED_SEEDS,
    SCENARIOS,
    ControllerSpec,
)
from src.reinforcement.agents import make_agent
from src.reinforcement.environment import TrafficEnvironment

FrameCallback = Callable[[dict[str, Any]], None]


class DemoRunner:
    """One live controller episode on a demo seed."""

    def __init__(
        self,
        controller: str,
        scenario: str = "medium",
        seed: int = 9001,
        duration: int = 300,
        gui: bool = False,
    ) -> None:
        self.spec = _spec(controller)
        if scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario {scenario!r}; choose from {SCENARIOS}")
        if duration not in DURATIONS:
            raise ValueError(f"Demo duration must be one of {DURATIONS}, got {duration}")
        if seed in RESERVED_SEEDS:
            raise ValueError(
                f"Seed {seed} is a reserved held-out seed and cannot be used by the demo"
            )
        if seed not in DEMO_SEEDS:
            raise ValueError(
                f"Demo seeds are {DEMO_SEEDS}; got {seed}. "
                "Use a fresh seed outside the reserved held-out set."
            )
        self.scenario = scenario
        self.seed = int(seed)
        self.duration = int(duration)
        self.gui = bool(gui)
        self.environment: TrafficEnvironment | None = None
        self.agent: Any = None
        self._started = 0.0

    @property
    def label(self) -> str:
        return self.spec.label

    def available(self) -> bool:
        return self.spec.available()

    def run(self, frame_callback: FrameCallback | None = None) -> dict[str, Any]:
        """Run one episode and return its final aggregate metrics."""
        if not self.spec.available():
            raise FileNotFoundError(
                f"{self.spec.label} needs a checkpoint that is not present "
                f"({self.spec.checkpoint_rel}). Run demo/build_assets.py first."
            )
        self.agent = self._load_agent()
        environment = TrafficEnvironment(
            scenario=self.scenario,
            seed=self.seed,
            gui=self.gui,
            fixed_time=self.spec.fixed_time,
            duration=self.duration,
            frame_callback=frame_callback,
        )
        self.environment = environment
        self._started = time.monotonic()
        try:
            observation = environment.reset()
            if self.agent is not None:
                self.agent.reset()
            total_reward = 0.0
            steps = 0
            result = None
            while True:
                action = (
                    None
                    if self.agent is None or self.spec.fixed_time
                    else self.agent.act(observation)
                )
                result = environment.step(action)
                total_reward += float(result.reward)
                steps += 1
                observation = result.observation
                if result.terminated or result.truncated:
                    break
            metrics = dict(result.info.get("episode_metrics") or {}) if result else {}
        finally:
            environment.close()
            self.environment = None

        summary = {
            "controller": self.spec.key,
            "label": self.spec.label,
            "scenario": self.scenario,
            "seed": self.seed,
            "duration": self.duration,
            "mean_travel_time_s": metrics.get("mean_travel_time_s"),
            "mean_queue_total": metrics.get("mean_queue_total"),
            "mean_waiting_total": metrics.get("mean_waiting_total"),
            "throughput_veh_per_h": metrics.get("throughput_veh_per_h"),
            "arrived_vehicles": metrics.get("arrived_vehicles"),
            "total_reward": round(total_reward, 4),
            "steps": steps,
            "source": "live",
            "wall_seconds": round(time.monotonic() - self._started, 2),
        }
        return summary

    def _load_agent(self) -> Any:
        if self.spec.agent is None:
            return None
        params: dict[str, Any] = {}
        if self.spec.state:
            params["state"] = self.spec.state
        if self.spec.agent == "hybrid_dqn" and self.spec.predictor_path is not None:
            params["predictor_path"] = str(self.spec.predictor_path)
        agent = make_agent(self.spec.agent, params)
        checkpoint = self.spec.checkpoint_path
        if self.spec.agent == "actuated":
            return agent
        if checkpoint is None:
            raise FileNotFoundError(
                f"No checkpoint for {self.spec.label}; expected {self.spec.checkpoint_rel}"
            )
        agent = type(agent).load(checkpoint)
        if hasattr(agent, "explore"):
            agent.explore = False
        if hasattr(agent, "epsilon"):
            agent.epsilon = 0.0
        return agent


def _spec(controller: str) -> ControllerSpec:
    try:
        return CONTROLLERS[controller]
    except KeyError as exc:
        raise ValueError(
            f"Unknown controller {controller!r}; choose from {tuple(CONTROLLERS)}"
        ) from exc


def available_controllers() -> list[str]:
    return [key for key, spec in CONTROLLERS.items() if spec.available()]
