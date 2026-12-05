"""Tabular REINFORCE agent (Monte Carlo policy gradient).

The shared harness only calls ``agent.act(observation)`` and ``agent.reset()``;
it never hands the reward or the next state back to the agent. This agent
therefore accumulates one episode of ``(state, action, reward)`` transitions
and applies the policy-gradient update when the next episode starts.

The policy is a softmax over the same discretised state used by the tabular
Q-Learning agent, so the two algorithms differ only in the update rule:
Q-Learning is off-policy value-based TD(0), REINFORCE is on-policy Monte Carlo
policy gradient. Rewards are discounted, returns are standardised within the
episode (mean baseline, unit variance) to keep the tabular logits well scaled.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from src.reinforcement.q_learning import QLearningAgent

CHECKPOINT_NAME = "policy.json"


class ReinforceAgent(QLearningAgent):
    """Softmax policy-gradient agent over the shared tabular state."""

    name = "reinforce"

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        super().__init__(config)
        self.theta: dict[tuple[int, ...], np.ndarray] = {}
        self._trajectory: list[tuple[tuple[int, ...], int, float]] = []
        self._last: tuple[tuple[int, ...], int] | None = None

    # ------------------------------------------------------------------
    # Policy
    # ------------------------------------------------------------------
    def _probabilities(self, state: tuple[int, ...]) -> np.ndarray:
        logits = self.theta.get(state)
        if logits is None:
            logits = np.zeros(self.n_actions, dtype=float)
            self.theta[state] = logits
        shifted = logits - float(np.max(logits))
        weights = np.exp(shifted)
        return weights / weights.sum()

    def _select_action(self, state: tuple[int, ...]) -> int:
        probabilities = self._probabilities(state)
        if not self.explore:
            return int(np.argmax(probabilities))
        return int(self._rng.choice(self.n_actions, p=probabilities))

    # ------------------------------------------------------------------
    # Harness interface
    # ------------------------------------------------------------------
    def act(self, observation: Any) -> int:
        self._track_served_axis(observation)
        state = self.discretise(observation)
        if self._last is not None:
            self._trajectory.append(
                (self._last[0], self._last[1], self.reward(observation))
            )
        forced = self._forced_action(observation)
        if forced is not None:
            # Safety guards are not policy choices, so they are not credited.
            action = forced
            self._last = None
        else:
            action = self._select_action(state)
            self._last = (state, action)
        return self.phase_for(action, observation)

    def reset(self) -> None:
        if self._trajectory:
            self._apply_policy_gradient()
        self._trajectory = []
        self._last = None
        self._served_axis = None
        self._served_since = None
        self.episodes_seen += 1

    def _apply_policy_gradient(self) -> None:
        rewards = np.asarray([reward for _, _, reward in self._trajectory], dtype=float)
        returns = np.zeros_like(rewards)
        running = 0.0
        for index in range(len(rewards) - 1, -1, -1):
            running = rewards[index] + self.gamma * running
            returns[index] = running
        scale = float(returns.std())
        advantages = (returns - returns.mean()) / (scale + 1e-8)
        for (state, action, _), advantage in zip(self._trajectory, advantages):
            probabilities = self._probabilities(state)
            gradient = -probabilities
            gradient[action] += 1.0
            self.theta[state] = (
                self.theta[state] + self.learning_rate * float(advantage) * gradient
            )
        self.updates += 1

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": self.config(),
            "episodes_seen": self.episodes_seen,
            "updates": self.updates,
            "theta": {
                json.dumps(list(state)): value.tolist()
                for state, value in self.theta.items()
            },
        }
        (target / CHECKPOINT_NAME).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ReinforceAgent":
        payload = json.loads(
            (Path(path) / CHECKPOINT_NAME).read_text(encoding="utf-8")
        )
        agent = cls(payload["config"])
        agent.episodes_seen = int(payload["episodes_seen"])
        agent.updates = int(payload["updates"])
        agent.theta = {
            tuple(json.loads(key)): np.asarray(value, dtype=float)
            for key, value in payload["theta"].items()
        }
        agent.explore = False
        return agent
