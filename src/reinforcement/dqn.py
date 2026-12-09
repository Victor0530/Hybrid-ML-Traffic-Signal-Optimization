"""Deep Q-Network and Double DQN agents.

The two agents share one implementation. ``DQNAgent`` is the standard
off-policy DQN of Mnih et al. (2015); ``DoubleDQNAgent`` applies the Double
DQN target of van Hasselt et al. (2016), which decouples action selection
from action evaluation and reduces over-estimation.

How it fits the shared harness
------------------------------
``src.reinforcement.train`` only calls ``agent.act(observation)``; it never
passes the reward or the next state back. Like the tabular Q-Learning agent, the
DQN therefore learns **online inside ``act``**:

1. encode the new observation into ``s'`` with the shared
   :meth:`Observation.as_vector` representation (S0, S1, S0P or S1P; the hybrid
   wrapper supplies predictions for S0P and S1P);
2. recompute the step reward from ``s'`` with the frozen formula
   ``-(alpha * total_queue + beta * total_waiting)``;
3. append ``(s, a, r, s', done=False)`` to the replay buffer;
4. sample a batch and take one gradient step on the online network;
5. choose the next action epsilon-greedily and remember ``(s', a')``.

The final transition of an episode has no following ``act`` call and is
dropped by ``reset``. Episodes end on a time limit (truncation), so no
transition is ever treated as terminal. Evaluation forces ``explore=False``
and ``epsilon=0``; in that mode the agent does not write to the replay buffer
and does not update the network.

Targets
-------
DQN::

    y = r + gamma * max_a' Q_target(s', a')

Double DQN::

    a* = argmax_a' Q_online(s', a')
    y  = r + gamma * Q_target(s', a*)

Both agents use the same hyper-parameters, replay buffer, network shape and
checkpoint format, so switching between them only changes the target rule.

Actions are returned as green phase numbers (0, 2, 4, 6) because
``TrafficEnvironment.step`` validates phase numbers. ``allowed_phases`` can
restrict the action set (for example ``[0, 4]`` for hold-or-switch between the
through greens); the network output layer then has one unit per allowed
phase. When the environment would ignore a switch because the current green
is younger than ``min_green``, the agent records the executed hold instead of
the ignored request, matching the Q-Learning convention.

Two optional green-duration rules mirror the Q-Learning tuning and are enabled in
``configs/rl_agents.yaml``: ``min_hold`` keeps a green for at least that many
seconds (avoiding phase chatter and clearance waste), and ``max_red`` forces a
switch once the waiting axis has been red that long (avoiding starvation).
Both only constrain the legal action; the reward formula is unchanged.

Epsilon follows the repo convention: ``epsilon_decay`` is applied once per
episode (not per decision step), because 200 episodes x 240 decisions would
otherwise collapse exploration within the first few episodes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.reinforcement.environment import (
    GREEN_PHASES,
    Observation,
    canonical_state,
    load_rl_config,
    observation_size,
)
from src.utils.reproducibility import capture_rng_state, restore_rng_state

CHECKPOINT_NAME = "checkpoint.pt"
SUPPORTED_STATES = ("S0", "S1", "S0P", "S1P")
PREDICTION_STATES = frozenset({"S0P", "S1P"})

DEFAULTS: dict[str, Any] = {
    "state": "S0",
    "gamma": 0.95,
    "learning_rate": 0.001,
    "epsilon_start": 1.0,
    "epsilon_end": 0.05,
    "epsilon_decay": 0.99,  # multiplicative, applied once per episode
    "batch_size": 64,
    "replay_size": 10000,
    "target_update_steps": 500,
    "hidden_sizes": [128, 128],
    "allowed_phases": list(GREEN_PHASES),
    "min_green": 5.0,  # mirrors the frozen environment's minimum green
    "min_hold": 0.0,  # agent-side minimum green (seconds, 0 = off)
    "max_red": 0.0,  # agent-side maximum red for the waiting axis (0 = off)
    "reward_alpha": 1.0,
    "reward_beta": 0.1,
    "seed": 42,
}


class QNetwork(nn.Module):
    """Small fully connected Q-network: state vector -> one value per action."""

    def __init__(self, input_dim: int, hidden_sizes: list[int], n_actions: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = int(input_dim)
        for hidden in hidden_sizes:
            layers.extend([nn.Linear(width, int(hidden)), nn.ReLU()])
            width = int(hidden)
        layers.append(nn.Linear(width, int(n_actions)))
        self.net = nn.Sequential(*layers)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.net(states)


class DQNAgent:
    """Replay-buffer DQN over the shared RL observation contract."""

    name = "dqn"
    double = False

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        params = dict(DEFAULTS)
        params.update({key: value for key, value in dict(config or {}).items() if value is not None})

        self.state = canonical_state(str(params["state"]))
        if self.state not in SUPPORTED_STATES:
            raise ValueError(
                f"DQN supports states {SUPPORTED_STATES}, got {self.state!r}"
            )
        self.gamma = float(params["gamma"])
        self.learning_rate = float(params["learning_rate"])
        self.epsilon_start = float(params["epsilon_start"])
        self.epsilon_end = float(params["epsilon_end"])
        self.epsilon_decay = float(params["epsilon_decay"])
        self.batch_size = int(params["batch_size"])
        self.replay_size = int(params["replay_size"])
        self.target_update_steps = int(params["target_update_steps"])
        self.hidden_sizes = [int(value) for value in params["hidden_sizes"]]
        self.min_green = float(params["min_green"])
        self.min_hold = float(params["min_hold"])
        self.max_red = float(params["max_red"])
        self.seed = int(params["seed"])

        # Reward weights and the environment's green-duration cap default to
        # the frozen contract, so the agent optimises the reward the
        # environment reports and knows when a requested hold is overridden.
        contract = load_rl_config()
        reward = contract.get("reward") or {}
        environment = contract.get("environment") or {}
        self.reward_alpha = float(params.get("reward_alpha", reward.get("alpha", 1.0)))
        self.reward_beta = float(params.get("reward_beta", reward.get("beta", 0.1)))
        self.max_green = float(
            params.get("max_green", environment.get("max_green", 60.0))
        )

        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        if not 0.0 < self.learning_rate:
            raise ValueError("learning_rate must be positive")
        if not 0.0 <= self.epsilon_start <= 1.0 or not 0.0 <= self.epsilon_end <= 1.0:
            raise ValueError("epsilon_start and epsilon_end must be in [0, 1]")
        if not 0.0 < self.epsilon_decay <= 1.0:
            raise ValueError("epsilon_decay must be in (0, 1]")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.replay_size < self.batch_size:
            raise ValueError("replay_size must be at least batch_size")
        if self.target_update_steps <= 0:
            raise ValueError("target_update_steps must be positive")
        if not self.hidden_sizes or any(value <= 0 for value in self.hidden_sizes):
            raise ValueError("hidden_sizes must be a non-empty list of positive integers")
        if self.min_green < 0:
            raise ValueError("min_green must be non-negative")
        if self.min_hold < 0:
            raise ValueError("min_hold must be non-negative")
        if self.max_red < 0:
            raise ValueError("max_red must be non-negative")
        if self.max_green <= 0:
            raise ValueError("max_green must be positive")

        self.allowed_phases = tuple(int(phase) for phase in params["allowed_phases"])
        if not self.allowed_phases or len(set(self.allowed_phases)) != len(self.allowed_phases):
            raise ValueError("allowed_phases must be a non-empty list without duplicates")
        if any(phase not in GREEN_PHASES for phase in self.allowed_phases):
            raise ValueError(f"allowed_phases must be drawn from {GREEN_PHASES}")
        self.n_actions = len(self.allowed_phases)

        self.input_dim = observation_size(self.state)
        torch.manual_seed(self.seed)
        self.online = QNetwork(self.input_dim, self.hidden_sizes, self.n_actions)
        self.target = QNetwork(self.input_dim, self.hidden_sizes, self.n_actions)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        for parameter in self.target.parameters():
            parameter.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=self.learning_rate)

        # Pre-allocated replay buffer keeps training memory-bounded and makes
        # sampling a pure NumPy operation.
        self._states = np.zeros((self.replay_size, self.input_dim), dtype=np.float32)
        self._actions = np.zeros(self.replay_size, dtype=np.int64)
        self._rewards = np.zeros(self.replay_size, dtype=np.float32)
        self._next_states = np.zeros((self.replay_size, self.input_dim), dtype=np.float32)
        self._dones = np.zeros(self.replay_size, dtype=np.float32)
        self._position = 0
        self._size = 0

        self.epsilon = self.epsilon_start
        self.explore = True
        self.episodes_seen = 0
        self.updates = 0
        self.transitions = 0
        self._rng = np.random.default_rng(self.seed)
        self._previous: tuple[np.ndarray, int] | None = None
        self._served_axis: str | None = None
        self._served_since = 0.0

    # ------------------------------------------------------------------
    # Harness interface
    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Start an episode: drop the pending transition and decay epsilon."""
        self._previous = None
        self._served_axis = None
        if self.explore and self.episodes_seen > 0:
            self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        self.episodes_seen += 1

    def act(self, observation: Observation) -> int:
        """Learn from the previous decision, then return a green phase number."""
        self._track_served_axis(observation)
        state = self.encode(observation)
        if self.explore and self._previous is not None:
            previous_state, previous_action = self._previous
            self.remember(
                previous_state,
                previous_action,
                self.reward(observation),
                state,
            )
            self.learn()

        forced = self._forced_action(observation)
        if forced is not None:
            action = forced
        else:
            action = self._select_action(state)
        executed = self._executed_action(observation, action)
        # An unrepresentable forced phase has no honest action label; drop the
        # transition instead of storing the requested hold as if it ran.
        self._previous = None if executed is None else (state, executed)
        return self.allowed_phases[action]

    def save(self, path: str | Path) -> Path:
        """Write weights, optimiser, config and RNG state to ``checkpoint.pt``."""
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / CHECKPOINT_NAME
        torch.save(
            {
                "agent": self.name,
                "double": self.double,
                "online": self.online.state_dict(),
                "target": self.target.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "config": json.dumps(self.config()),
                "epsilon": self.epsilon,
                "episodes_seen": self.episodes_seen,
                "updates": self.updates,
                "transitions": self.transitions,
                # Global Python/NumPy/torch RNGs plus the agent's local
                # Generator. Optional on load for checkpoints written before
                # this field existed.
                "rng_state": capture_rng_state(),
                "numpy_generator_state": self._rng.bit_generator.state,
            },
            target,
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> "DQNAgent":
        """Restore an agent from a checkpoint file or the directory holding it."""
        target = Path(path)
        if target.is_dir():
            target = target / CHECKPOINT_NAME
        if not target.is_file():
            raise FileNotFoundError(f"No DQN checkpoint at {target}")
        payload = torch.load(target, map_location="cpu", weights_only=False)
        agent = cls(json.loads(str(payload["config"])))
        agent.online.load_state_dict(payload["online"])
        agent.target.load_state_dict(payload["target"])
        agent.optimizer.load_state_dict(payload["optimizer"])
        agent.epsilon = float(payload["epsilon"])
        agent.episodes_seen = int(payload["episodes_seen"])
        agent.updates = int(payload["updates"])
        agent.transitions = int(payload.get("transitions", 0))
        agent._restore_checkpoint_rng(payload)
        return agent

    def _restore_checkpoint_rng(self, payload: Mapping[str, Any]) -> None:
        """Restore optional RNG fields; old checkpoints keep seeded defaults."""
        restore_rng_state(payload.get("rng_state"))
        local_state = payload.get("numpy_generator_state")
        if local_state is not None:
            if isinstance(local_state, str):
                local_state = json.loads(local_state)
            self._rng.bit_generator.state = local_state

    # ------------------------------------------------------------------
    # DQN internals
    # ------------------------------------------------------------------
    def config(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "gamma": self.gamma,
            "learning_rate": self.learning_rate,
            "epsilon_start": self.epsilon_start,
            "epsilon_end": self.epsilon_end,
            "epsilon_decay": self.epsilon_decay,
            "batch_size": self.batch_size,
            "replay_size": self.replay_size,
            "target_update_steps": self.target_update_steps,
            "hidden_sizes": list(self.hidden_sizes),
            "allowed_phases": list(self.allowed_phases),
            "min_green": self.min_green,
            "min_hold": self.min_hold,
            "max_red": self.max_red,
            "max_green": self.max_green,
            "reward_alpha": self.reward_alpha,
            "reward_beta": self.reward_beta,
            "seed": self.seed,
        }

    def encode(self, observation: Observation) -> np.ndarray:
        """Return the S0/S1/S0P/S1P vector as a float32 array.

        S0P and S1P require four SL predictions on the observation; the hybrid
        wrapper attaches them before delegating here.
        """
        predictions = (
            observation.predictions if self.state in PREDICTION_STATES else None
        )
        return np.asarray(
            observation.as_vector(self.state, predictions=predictions),
            dtype=np.float32,
        )

    def reward(self, observation: Observation) -> float:
        """Same reward the environment reports for the step ending here."""
        return -(
            self.reward_alpha * observation.total_queue
            + self.reward_beta * observation.total_waiting
        )

    def remember(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
    ) -> None:
        """Append a non-terminal transition to the replay buffer."""
        index = self._position
        self._states[index] = state
        self._actions[index] = int(action)
        self._rewards[index] = float(reward)
        self._next_states[index] = next_state
        self._dones[index] = 0.0
        self._position = (index + 1) % self.replay_size
        self._size = min(self._size + 1, self.replay_size)
        self.transitions += 1

    def learn(self) -> float | None:
        """Take one gradient step when the buffer holds a full batch."""
        if self._size < self.batch_size:
            return None
        indices = self._rng.integers(0, self._size, size=self.batch_size)
        states = torch.from_numpy(self._states[indices])
        actions = torch.from_numpy(self._actions[indices])
        rewards = torch.from_numpy(self._rewards[indices])
        next_states = torch.from_numpy(self._next_states[indices])
        dones = torch.from_numpy(self._dones[indices])

        values = self.online(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            targets = self.target_values(next_states, rewards, dones)
        loss = F.smooth_l1_loss(values, targets)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), max_norm=10.0)
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.target_update_steps == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.detach())

    def target_values(
        self,
        next_states: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
    ) -> torch.Tensor:
        """Bootstrapped target for a batch of transitions."""
        if self.double:
            next_actions = self.online(next_states).argmax(dim=1, keepdim=True)
            next_values = self.target(next_states).gather(1, next_actions).squeeze(1)
        else:
            next_values = self.target(next_states).max(dim=1).values
        return rewards + self.gamma * next_values * (1.0 - dones)

    def q_values(self, observation: Observation) -> np.ndarray:
        """Return one Q-value per allowed phase for a single observation."""
        with torch.no_grad():
            state = torch.from_numpy(self.encode(observation)).unsqueeze(0)
            return self.online(state).squeeze(0).numpy()

    def _select_action(self, state: np.ndarray) -> int:
        if self.explore and self._rng.random() < self.epsilon:
            return int(self._rng.integers(self.n_actions))
        with torch.no_grad():
            values = self.online(torch.from_numpy(state).unsqueeze(0))
        return int(values.argmax(dim=1).item())

    def _track_served_axis(self, observation: Observation) -> None:
        """Remember when the currently served axis took the right of way.

        Phases 0-3 serve north-south (including clearance), 4-7 east-west, so
        the waiting axis has been red since this time.
        """
        axis = "NS" if int(observation.phase) < 4 else "EW"
        if axis != self._served_axis:
            self._served_axis = axis
            self._served_since = float(observation.simulation_time)

    def waiting_red_seconds(self, observation: Observation) -> float:
        """Seconds the waiting axis has been red, as seen at decision points."""
        return float(observation.simulation_time) - self._served_since

    def _must_hold(self, observation: Observation) -> bool:
        """True while the current allowed green is younger than ``min_hold``."""
        return (
            self.min_hold > 0
            and int(observation.phase) in self.allowed_phases
            and float(observation.time_in_phase) < self.min_hold
        )

    def _forced_action(self, observation: Observation) -> int | None:
        """Action imposed by an agent-side rule, or None for a free choice.

        ``max_red`` wins: once the waiting axis has been red for that long the
        agent switches to its through green, provided the current green has
        passed the environment's ``min_green``. ``min_hold`` then keeps an
        allowed green younger than that many seconds. The plain ``min_green``
        guard remains because the environment ignores earlier switches.
        """
        phase = int(observation.phase)
        if phase not in self.allowed_phases:
            return None
        if (
            self.max_red > 0
            and float(observation.time_in_phase) >= self.min_green
            and self.waiting_red_seconds(observation) >= self.max_red
        ):
            other = 4 if phase < 4 else 0
            if other in self.allowed_phases:
                return self.allowed_phases.index(other)
        if float(observation.time_in_phase) < self.min_green or self._must_hold(observation):
            return self.allowed_phases.index(phase)
        return None

    def _executed_action(self, observation: Observation, action: int) -> int | None:
        """Index of the action the environment will actually execute.

        The environment caps every green at ``max_green``: once the current
        green has run that long it ignores the request and advances to the
        next green in programme order. That forced phase is often not in
        ``allowed_phases`` (with the through-green policy, 0 -> 2 and
        4 -> 6). There is then no truthful action label: calling it a hold
        would pair the next state with an action the environment did not
        execute, so ``None`` asks the caller to drop the transition.
        Below ``max_green`` the earlier ``min_green`` rule still credits an
        ignored early switch to the green that was kept.
        """
        current = int(observation.phase)
        elapsed = float(observation.time_in_phase)
        if current in GREEN_PHASES and elapsed >= self.max_green:
            index = GREEN_PHASES.index(current)
            forced = GREEN_PHASES[(index + 1) % len(GREEN_PHASES)]
            if forced not in self.allowed_phases:
                return None
            return self.allowed_phases.index(forced)
        if (
            current in self.allowed_phases
            and self.allowed_phases[action] != current
            and elapsed < self.min_green
        ):
            return self.allowed_phases.index(current)
        return action


class DoubleDQNAgent(DQNAgent):
    """DQN with the decoupled Double DQN target."""

    name = "double_dqn"
    double = True
